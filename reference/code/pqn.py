import os
import copy 
import time
import jax
import jax.numpy as jnp
import numpy as np
from functools import partial
from typing import Any

import chex
import optax
import flax.linen as nn
from flax.training.train_state import TrainState
from gymnax.wrappers.purerl import LogWrapper
import gymnax
import wandb

from utils import run_test_envs, compute_gradient_variance, epsilon_greedy_policy
from networks import PQN

@chex.dataclass(frozen=True)
class Transition:
    obs: chex.Array
    action: chex.Array
    reward: chex.Array
    done: chex.Array
    next_obs: chex.Array
    q_val: chex.Array

class CustomTrainState(TrainState):
    timesteps: int = 0
    n_updates: int = 0
    grad_steps: int = 0

# def generate_epsilon_schedule(epsilon, length):
#     # Number of elements in the array
#     n = length
    
#     # Calculate the sections of the array
#     section1_end = n // 8  # 25% for epsilon = 0
#     section2_end = section1_end + n // 4  # 50% for epsilon
    
#     # Generate the epsilon values
#     epsilon_schedule = jnp.concatenate([
#         jnp.zeros(section1_end),  # 25% epsilon = 0
#         jnp.full(section2_end - section1_end, epsilon),  # 50% epsilon = current epsilon
#         jnp.linspace(epsilon, jnp.minimum(2 * epsilon, 1), n - section2_end)  # 25% from epsilon to 2*epsilon, capped at 1
#     ])
    
#     return epsilon_schedule

def generate_epsilon_schedule(epsilon, length):
    # Number of elements in the array
    n = length
    
    # Generate the epsilon values
    epsilon_schedule = jnp.linspace(epsilon / 2, jnp.minimum(1.5 * epsilon, 1), n)
    
    return epsilon_schedule

def make_train(config):

    config["NUM_UPDATES"] = (config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"])

    config["NUM_UPDATES_DECAY"] = (config["TOTAL_TIMESTEPS_DECAY"] // config["NUM_STEPS"] // config["NUM_ENVS"])

    assert (config["NUM_STEPS"] * config["NUM_ENVS"]) % config[
        "NUM_MINIBATCHES"
    ] == 0, "NUM_MINIBATCHES must divide NUM_STEPS*NUM_ENVS"

    env, env_params = gymnax.make(config["ENV_NAME"])
    env = LogWrapper(env)
    config["TEST_NUM_STEPS"] = env_params.max_steps_in_episode

    vmap_reset = lambda n_envs: lambda rng: jax.vmap(env.reset, in_axes=(0, None))(
        jax.random.split(rng, n_envs), env_params
    )
    vmap_step = lambda n_envs: lambda rng, env_state, action: jax.vmap(
        env.step, in_axes=(0, 0, 0, None)
    )(jax.random.split(rng, n_envs), env_state, action, env_params)

    # # epsilon-greedy exploration
    # def eps_greedy_exploration(rng, q_vals, eps):
    #     rng_a, rng_e = jax.random.split(ng)  # a key for sampling random actions and one for picking
    #     greedy_actions = jnp.argmax(q_vals, axis=-1)
    #     chosed_actions = jnp.where(
    #         jax.random.uniform(rng_e, greedy_actions.shape)
    #         < eps,  # pick the actions that should be random
    #         jax.random.randint(
    #             rng_a, shape=greedy_actions.shape, minval=0, maxval=q_vals.shape[-1]
    #         ),  # sample random actions,
    #         greedy_actions,
    #     )
    #     return chosed_actions
    
    def eps_greedy_exploration(rng, q_vals, eps):
        n_actions = env.action_space(env_params).n
        key, subkey = jax.random.split(rng)
        action_shape = q_vals.shape[:-1]
        
        def _random_action(rng):
            return  jax.random.randint(
                rng, shape=action_shape, minval=0, maxval=n_actions
                )
        
        def _greedy_action(rng):
            q_max = jnp.max(q_vals, axis=-1, keepdims=True)
            q_max_mask = jnp.equal(q_vals, q_max)
            p = jnp.divide(q_max_mask, q_max_mask.sum()) # may have a batch dimension, which we squeeze out in the next line
            choice = jax.random.choice(rng, jnp.arange(n_actions), p=p.squeeze()) # optionally could vmap to make this function work on batches
            return jnp.int32(choice)
        
        action = jax.lax.cond(
            jax.random.uniform(key, action_shape) < eps, # if p < epsilon
            _random_action, # select a random action given the key
            _greedy_action, # select the greedy action w.r.t Q-values
            operand=key, # use subkey as an argument for the above funcs
            )
        
        return action

    def train(rng):

        original_rng = rng[0]

        eps_scheduler = optax.linear_schedule(
            config["EPS_START"],
            config["EPS_FINISH"],
            (config["EPS_DECAY"]) * config["NUM_UPDATES_DECAY"],
        )

        lr_scheduler = optax.linear_schedule(
            init_value=config["LR"],
            end_value=1e-10,
            transition_steps=(config["NUM_UPDATES_DECAY"])
            * config["NUM_MINIBATCHES"]
            * config["NUM_EPOCHS"],
        )
        lr = lr_scheduler if config.get("LR_LINEAR_DECAY", False) else config["LR"]

        if config.get('MODEL', "PQN") == 'PQN':
            # INIT NETWORK AND OPTIMIZER
            network = PQN(
                action_dim=env.action_space(env_params).n,
                norm_type= 'layer_norm' if config["LAYER_NORM"] else None,
            )
        elif config["MODEL"] == "Medium_CNN":
            network = Medium_CNN(
                action_dim=env.action_space(env_params).n,
                norm_type=config["NORM_TYPE"],
            )

        def create_agent(rng):
            init_x = jnp.zeros((1, *env.observation_space(env_params).shape))
            params = network.init(rng, init_x)
            tx = optax.chain(
                optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                optax.radam(learning_rate=lr),
            )

            train_state = CustomTrainState.create(
                apply_fn=network.apply,
                params=params,
                tx=tx,
            )
            return train_state

        rng, _rng = jax.random.split(rng)
        train_state = create_agent(rng)
        batch_inference = jax.vmap(network.apply, in_axes=(None,0)) # batches over the first batch dimension of two

        # TRAINING LOOP
        def _update_step(runner_state, unused):

            train_state, expl_state, test_metrics, rng = runner_state

            # SAMPLE PHASE
            def _step_env(carry, _, eps_list):
                last_obs, env_state, rng = carry
                rng, rng_a, rng_s = jax.random.split(rng, 3)
                q_vals = network.apply(train_state.params, last_obs)

                # different eps for each env
                _rngs = jax.random.split(rng_a, config["NUM_ENVS"])
                new_action = jax.vmap(eps_greedy_exploration)(_rngs, q_vals, eps_list)

                new_obs, new_env_state, reward, new_done, info = vmap_step(config["NUM_ENVS"])(rng_s, env_state, new_action)

                transition = Transition(
                    obs=last_obs,
                    action=new_action,
                    reward=config.get("REW_SCALE", 1)*reward,
                    done=new_done,
                    next_obs=new_obs,
                    q_val=q_vals,
                )
                return (new_obs, new_env_state, rng), (transition, info)

            # step the env
            if config.get('EPS_RANGE', False):
                eps_list = generate_epsilon_schedule(eps_scheduler(train_state.n_updates), config["NUM_ENVS"])
            else:
                eps_list = jnp.full(config["NUM_ENVS"], eps_scheduler(train_state.n_updates))
            
            step_env_with_eps = lambda state, _: _step_env(state, _, eps_list)
            
            rng, _rng = jax.random.split(rng)
            (*expl_state, rng), (transitions, infos) = jax.lax.scan(
                step_env_with_eps,
                (*expl_state, _rng),
                None,
                config["NUM_STEPS"],
            )
            expl_state = tuple(expl_state)

            train_state = train_state.replace(
                timesteps=train_state.timesteps
                + config["NUM_STEPS"] * config["NUM_ENVS"]
            )  # update timesteps count

            last_q = network.apply(train_state.params, transitions.next_obs[-1],) # V(s') for last obs!
            last_q = jnp.max(last_q, axis=-1)
            last_q = last_q * (1 - transitions.done[-1])
            lambda_returns = transitions.reward[-1] + config["GAMMA"] * last_q # TD target for last obs

            def _get_target(lambda_returns_and_next_q, transition):
                lambda_returns, next_q = lambda_returns_and_next_q
                target_bootstrap = (
                    transition.reward + config["GAMMA"] * (1 - transition.done) * next_q
                )
                delta = lambda_returns - next_q
                lambda_returns = (
                    target_bootstrap + config["GAMMA"] * config["LAMBDA"] * delta
                )
                lambda_returns = (
                    1 - transition.done
                ) * lambda_returns + transition.done * transition.reward
                next_q = jnp.max(transition.q_val, axis=-1)
                return (lambda_returns, next_q), lambda_returns

            _, targets = jax.lax.scan(
                _get_target,
                (lambda_returns, last_q),
                jax.tree.map(lambda x: x[:-1], transitions),
                reverse=True,
            )
            lambda_targets = jnp.concatenate((targets, lambda_returns[np.newaxis]))

            # NETWORKS UPDATE
            def _learn_epoch(carry, _):
                train_state, rng = carry

                def _learn_phase(carry, minibatch_and_target):

                    train_state, rng = carry
                    minibatch, target = minibatch_and_target

                    def _loss_fn(params):
                        q_vals = network.apply(params,minibatch.obs,
                        )  # (batch_size*2, num_actions)

                        chosen_action_qvals = jnp.take_along_axis(
                            q_vals,
                            jnp.expand_dims(minibatch.action, axis=-1),
                            axis=-1,
                        ).squeeze(axis=-1)

                        loss = 0.5 * jnp.square(chosen_action_qvals - target).mean()

                        return loss, (chosen_action_qvals)

                    (loss, (qvals)), grads = jax.value_and_grad(
                        _loss_fn, has_aux=True
                    )(train_state.params)
                    train_state = train_state.apply_gradients(grads=grads)
                    train_state = train_state.replace(grad_steps=train_state.grad_steps + 1,)
                    return (train_state, rng), (loss, qvals, grads)

                def preprocess_transition(x, rng):
                    x = x.reshape(
                        -1, *x.shape[2:]
                    )  # num_steps*num_envs (batch_size), ...
                    x = jax.random.permutation(rng, x)  # shuffle the transitions
                    x = x.reshape(
                        config["NUM_MINIBATCHES"], -1, *x.shape[1:]
                    )  # num_mini_updates, batch_size/num_mini_updates, ...
                    return x

                rng, _rng = jax.random.split(rng)
                minibatches = jax.tree.map(
                    lambda x: preprocess_transition(x, _rng), transitions
                )  # num_actors*num_envs (batch_size), ...
                targets = jax.tree.map(
                    lambda x: preprocess_transition(x, _rng), lambda_targets
                )

                rng, _rng = jax.random.split(rng)
                (train_state, rng), (loss, qvals, grads) = jax.lax.scan(
                    _learn_phase, (train_state, rng), (minibatches, targets)
                )

                return (train_state, rng), (loss, qvals, grads)

            rng, _rng = jax.random.split(rng)
            (train_state, rng), (loss, qvals, grads) = jax.lax.scan(
                _learn_epoch, (train_state, rng), None, config["NUM_EPOCHS"]
            )

            train_state = train_state.replace(n_updates=train_state.n_updates + 1)
            grad_var, grad_mean = compute_gradient_variance(grads)
            
            # track Behavioral distribution vs next distribution
            updated_q = batch_inference(train_state.params, transitions.obs) # M x N x A
            b = epsilon_greedy_policy(transitions.q_val, eps_scheduler(train_state.n_updates-1))
            pi_prime = epsilon_greedy_policy(updated_q, 0.0) # M x N x A
            tv_distances = jnp.sum(jnp.abs(pi_prime - b),-1)/2
            v_diff = jnp.abs(updated_q - transitions.q_val).mean()
            v_diff_normalized = v_diff / (jnp.mean(jnp.abs(lambda_targets)) + 1e-8)
            
            greedy_action_before = jnp.argmax(transitions.q_val, axis=-1)
            greedy_action_after = jnp.argmax(updated_q, axis=-1)
            greedy_action_change_rate = jnp.mean(greedy_action_before != greedy_action_after)

            metrics = {
                "env_step": train_state.timesteps,
                "update_steps": train_state.n_updates,
                "env_frame": train_state.timesteps * env.observation_space(env_params).shape[-1],
                "grad_steps": train_state.grad_steps,
                "q_loss": loss.mean(),
                "qvals": qvals.mean(),
                "grad_mean": grad_mean,
                "grad_var": grad_var,
                "q_max": jnp.mean(jnp.max(qvals,axis=-1)),
                "tv_distance": tv_distances.mean(),
                "q_diff_normalized": v_diff_normalized,
                "greedy_action_change_rate": greedy_action_change_rate,
            }
            metrics.update({k: v.mean() for k, v in infos.items()})

            if config.get("TEST_DURING_TRAINING", False):
                rng, _rng = jax.random.split(rng)
                test_metrics = jax.lax.cond(
                    train_state.n_updates
                    % int(config["NUM_UPDATES"] * config["TEST_INTERVAL"])
                    == 0,
                    lambda _: get_test_metrics(train_state, _rng),
                    lambda _: test_metrics,
                    operand=None,
                )
                metrics.update({f"test_{k}": v for k, v in test_metrics.items()})
                # jax.debug.print("{b} | Test return was {a:.2f}", b=train_state.timesteps, a=metrics["test_returned_episode_returns"])
            
            runner_state = (train_state, tuple(expl_state), test_metrics, rng)

            return runner_state, metrics

        def get_test_metrics(train_state, rng):

            if not config.get("TEST_DURING_TRAINING", False):
                return None

            def pqn_select_action(train_state, obs, rng):
                q_vals = train_state.apply_fn(train_state.params, obs)
                eps = jnp.full(config["TEST_NUM_ENVS"], config["EPS_TEST"])
                action = jax.vmap(eps_greedy_exploration)(jax.random.split(rng, config["TEST_NUM_ENVS"]), q_vals, eps)
                return action
            
            rng, _rng = jax.random.split(rng)
            return run_test_envs(_rng, env, env_params, train_state, config['TEST_NUM_ENVS'], pqn_select_action)
            
        rng, _rng = jax.random.split(rng)
        test_metrics = get_test_metrics(train_state, _rng)

        rng, _rng = jax.random.split(rng)
        expl_state = vmap_reset(config["NUM_ENVS"])(_rng)

        # train
        rng, _rng = jax.random.split(rng)
        runner_state = (train_state, expl_state, test_metrics, _rng)

        runner_state, metrics = jax.lax.scan(
            _update_step, runner_state, None, config["NUM_UPDATES"]
        )

        return {"runner_state": runner_state, "metrics": metrics}

    return train


def train_and_evaluate(config, env_name, rng, run_dir):
    """Train and evaluate the model for a single environment."""
    config['ENV_NAME'] = env_name
    steps_per_pi = config["NUM_ENVS"] * config["NUM_STEPS"]

    out = jax.jit(make_train(config))(rng)

    # Save results and metrics
    env_dir = os.path.join(run_dir, env_name)
    os.makedirs(env_dir, exist_ok=True)
    save_results(out, config, env_name, env_dir)

    # Save a plot
    save_plot(env_dir, env_name, steps_per_pi, out['metrics']['test_returned_episode_returns'])

    out['metrics']['mean_test_return'] = jnp.mean(out['metrics']['test_returned_episode_returns'])
    out['metrics']['max_test_return'] = jnp.max(out['metrics']['test_returned_episode_returns'])
    print(f"Mean Test return on {env_name} is {out['metrics']['mean_test_return']:.2f}")
    print(f"Mean Test return on {env_name} is {out['metrics']['max_test_return']:.2f}")
    return out['metrics']


def train_and_evaluate_seeds(config, env_name, rng, run_dir, num_seeds):
    """Train and evaluate the model for a single environment."""
    config['ENV_NAME'] = env_name
    steps_per_pi = config["NUM_ENVS"] * config["NUM_STEPS"]
    rngs = jax.random.split(rng, num_seeds)
    outs = jax.jit(jax.vmap(make_train(config)))(rngs) # will be a pytree with num_seeds elements
    
    # Save results and metrics
    env_dir = os.path.join(run_dir, env_name)
    os.makedirs(env_dir, exist_ok=True)
    # save only the metrics, not the model.
    save_results(outs['metrics'], config, env_name, env_dir)

    # Save a plot
    save_plot(env_dir, env_name, steps_per_pi, jnp.mean(outs['metrics']['test_returned_episode_returns'],axis=0))

    outs['metrics']['mean_test_return'] = jnp.mean(outs['metrics']['test_returned_episode_returns'])
    outs['metrics']['max_test_return'] = jnp.max(outs['metrics']['test_returned_episode_returns'])
    print(f"Mean Test return on {env_name} is {outs['metrics']['mean_test_return']:.2f}")
    print(f"Max Test return on {env_name} is {outs['metrics']['max_test_return']:.2f}")
    return outs['metrics']


def tune(in_config, env_name):
    """Hyperparameter sweep with wandb."""
    alg_name = "PQN"
    project_name = f"{alg_name}_hyperparam_tuning"
    
    def wrapped_make_train():
        wandb.init(project=project_name)

        config = copy.deepcopy(in_config)
        for k, v in dict(wandb.config).items():
            config[k] = v

        print("running experiment with params:", config)

        rng = jax.random.PRNGKey(config["SEED"])
        rngs = jax.random.split(rng, config["NUM_SEEDS"])
        train_vjit = jax.jit(jax.vmap(make_train(config)))
        outs = jax.block_until_ready(train_vjit(rngs))
        metrics = outs['metrics']
        metrics['mean_test_return'] = jnp.mean(metrics['test_returned_episode_returns'])
        wandb.log(metrics)
        # end wrapped_make_train

    sweep_config = {
        "name": f"{alg_name}_{env_name}",
        "method": "grid",
        "metric": {
            "name": "mean_test_return",
            "goal": "maximize",
        },
        'parameters': {
            'LR': {'values': [5e-3, 5e-4, 5e-5, 5e-6]},
            'RESET_OPTIMIZER': {'values': [True, False]},
            'MAX_GRAD_NORM': {'values': [1, 10, 1000]},
            'NUM_MINIBATCHES': {'values': [32,64]},
            'NUM_EPOCHS': {'values': [2, 4, 6, 8] },
            'LAYER_NORM': {'values': [True, False] },
        },
    }

    sweep_id = wandb.sweep(sweep_config, project=project_name)
    wandb.agent(sweep_id, wrapped_make_train, count=1000)
    # end tune()


if __name__ == '__main__':
    import warnings; warnings.simplefilter('ignore')
    import argparse
    import os
    from datetime import datetime
    from utils import save_plot, save_results, load_config, load_config_dict

    parser = argparse.ArgumentParser(description="Run RL algorithm with config")
    parser.add_argument('--config', type=str, required=True, help="Path to config file")
    parser.add_argument('--envs', type=str, nargs='*', default=[], help="List of environment names to run")
    parser.add_argument('--seed', type=int, default = 0)
    parser.add_argument('--num-seeds', type=int, default = 1)
    parser.add_argument('--tune', action='store_true', help="Enable hyperparameter tuning")
    parser.add_argument('--project', type=str, default="pqn", help="Wandb project name")
    parser.add_argument('--wandb', action = 'store_true')
    parser.add_argument('--suffix', type=str, default = str(datetime.now().strftime("%Y%m%d_%H%M%S")))
    args = parser.parse_args()
    
    # Load config file using OmegaConf
    config_path = 'configs/pqn/' + args.config
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Config file {config_path} not found.")
    
    config = load_config_dict(config_path)
    config['ALG_NAME'] = 'PQN'
    config['CONFIG'] = args.config
    if args.wandb:
        config['WANDB_MODE'] = 'enabled'
        wandb.init(project=args.project, config=dict(config))
    else:
        config['WANDB_MODE'] = 'disabled'
    config["SEED"] = args.seed
    
    print("Loaded configuration:", config)

    # Generate a timestamp and create a main results directory
    run_dir = os.path.join("results", f"pqn/{args.suffix}")
    print(f"Saving all results to {run_dir}")

    envs_to_run = args.envs if args.envs else [config['ENV_NAME']]

    if args.tune:
        for env in envs_to_run:
            tune(config, env)
    
    else:
        # Run single execution
        for env_name in envs_to_run:
            rng = jax.random.PRNGKey(args.seed)
            if args.num_seeds==1:
                metrics = train_and_evaluate(config, env_name, rng, run_dir)
            elif args.num_seeds > 1:
                metrics = train_and_evaluate_seeds(config, env_name, rng, run_dir, args.num_seeds)
            
            if args.wandb: wandb.log({"env": env_name, **metrics})
    