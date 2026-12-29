# pqn.py
# Parallelised Q-Network (PQN) with modular discrete Q-critic losses shared from gymnax_q_critics.py:
#   - pqn / q_lambda      : Original PQN (off-policy Q(lambda) with max-action bootstrap)
#   - sarsa_lambda        : On-policy Expected SARSA(lambda) under pi_eps(a | s)
#   - e_0_v_aux           : 1-step Dirichlet E(0) debiased via state-only v_aux(s)
#   - e_0_dir_marg        : 1-step Dirichlet-Marginalized E(0) using exact sum_a pi_eps(a|s') Q(s',a)
#   - e_0_bilinear        : Bilinear E(0) using exact successor marginalization sum_a pi_eps(a|s') Q(s',a)
#   - e_lambda_v_aux      : Geometric-jump Dirichlet E(lambda) debiased via state-only v_aux(s)
from __future__ import annotations

import os
import sys
from typing import Any, NamedTuple, Optional

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

import distrax
import jax
import jax.numpy as jnp
import optax
from gymnax.environments import spaces

from gymnax_rl.algos.q_ppo import prepare_q_jump_transitions
from gymnax_rl.core.gymnax_critics import (
    calculate_gae,
    get_critic_target_lambda,
)
from gymnax_rl.core.gymnax_network import uses_aux_network
from gymnax_rl.core.gymnax_q_critics import extract_q_taken, get_q_critic_loss_fn
from gymnax_rl.core.gymnax_q_network import (
    initialize_pqn_network,
    initialize_pqn_train_state,
)
from gymnax_rl.core.gymnax_utils import merge_hparams, shuffle_and_batch
from gymnax_rl.core.gymnax_wrappers import make_env
from gymnax_rl.core.pqn_config import config as base_default_config

SAVE_DIR = "pqn"


def eps_greedy_probs(q_vals: jnp.ndarray, eps: jnp.ndarray | float) -> jnp.ndarray:
    """
    Computes exact epsilon-greedy action probabilities pi_eps(a | s) as a function of Q(s, .)
    with uniform tie-breaking over argmax actions.
    """
    n_actions = q_vals.shape[-1]
    q_max = jnp.max(q_vals, axis=-1, keepdims=True)
    is_max = (q_vals == q_max).astype(jnp.float32)
    greedy_probs = is_max / jnp.sum(is_max, axis=-1, keepdims=True)
    eps_arr = jnp.asarray(eps, dtype=jnp.float32)
    while eps_arr.ndim < q_vals.ndim:
        eps_arr = eps_arr[..., None]
    return (1.0 - eps_arr) * greedy_probs + (eps_arr / n_actions)


class PQNTransition(NamedTuple):
    done: jnp.ndarray
    action: jnp.ndarray
    value: jnp.ndarray          # Bootstrap state value: max_a Q (PQN) or sum_a pi_eps Q (SARSA / E)
    q_taken: jnp.ndarray        # Q(s_t, a_t)
    q_max: jnp.ndarray          # max_a Q(s_t, a)
    probs: jnp.ndarray          # pi_eps(. | s_t)
    reward: jnp.ndarray
    obs: jnp.ndarray
    next_obs: jnp.ndarray
    info: Any
    last_done: jnp.ndarray
    is_timeout: jnp.ndarray
    next_probs: Optional[jnp.ndarray] = None
    next_action: Optional[jnp.ndarray] = None
    targets: Optional[jnp.ndarray] = None
    next_targets: Optional[jnp.ndarray] = None
    next_reward: Optional[jnp.ndarray] = None
    next_next_obs: Optional[jnp.ndarray] = None
    next_true_terminal: Optional[jnp.ndarray] = None
    is_horizon: Optional[jnp.ndarray] = None
    aux_targets: Optional[jnp.ndarray] = None
    dest_obs: Optional[jnp.ndarray] = None
    dest_action: Optional[jnp.ndarray] = None
    dest_targets: Optional[jnp.ndarray] = None
    dest_reward: Optional[jnp.ndarray] = None
    dest_next_obs: Optional[jnp.ndarray] = None
    dest_true_terminal: Optional[jnp.ndarray] = None
    hit_true_terminal: Optional[jnp.ndarray] = None
    valid_jump: Optional[jnp.ndarray] = None


def _compute_pqn_runtime_metrics(
    train_state,
    network,
    traj_batch: PQNTransition,
    loss_info: dict,
    start_obs: jnp.ndarray,
    eps: jnp.ndarray,
) -> dict[str, jax.Array]:
    """Computes standardized runtime metrics for PQN (compatible with sweep_standard_runner)."""
    info = traj_batch.info
    if "returned_episode" in info and "returned_episode_returns" in info:
        done_mask = info["returned_episode"].astype(jnp.float32)
        n_done = jnp.sum(done_mask)
        has_done = n_done > 0

        returned_episode_returns = jnp.where(
            has_done,
            jnp.sum(info["returned_episode_returns"] * done_mask) / jnp.maximum(n_done, 1.0),
            info["returned_episode_returns"].mean(),
        )
        returned_discounted_episode_returns = jnp.where(
            has_done,
            jnp.sum(info["returned_discounted_episode_returns"] * done_mask) / jnp.maximum(n_done, 1.0),
            info["returned_discounted_episode_returns"].mean(),
        )
        returned_episode_lengths = jnp.where(
            has_done,
            jnp.sum(info["returned_episode_lengths"] * done_mask) / jnp.maximum(n_done, 1.0),
            info["returned_episode_lengths"].mean(),
        )
    else:
        returned_episode_returns = traj_batch.reward.sum(axis=0).mean()
        returned_discounted_episode_returns = returned_episode_returns
        returned_episode_lengths = jnp.array(traj_batch.obs.shape[0], dtype=jnp.float32)

    full_params = {"params": train_state.params}
    v_start_pred = network.apply(full_params, start_obs, method=network.value).mean()

    updated_q = network.apply(full_params, traj_batch.obs, method=network.q_values)
    greedy_before = jnp.argmax(traj_batch.probs, axis=-1)
    greedy_after = jnp.argmax(updated_q, axis=-1)
    greedy_action_change_rate = jnp.mean((greedy_before != greedy_after).astype(jnp.float32))

    value_loss = loss_info["val_loss"].mean()
    true_terminal = traj_batch.done & ~traj_batch.is_timeout

    metrics = {
        "returned_episode_returns": returned_episode_returns,
        "returned_discounted_episode_returns": returned_discounted_episode_returns,
        "returned_episode_lengths": returned_episode_lengths,
        "mean_rew": traj_batch.reward.mean(),
        "V_start": v_start_pred,
        "v_pred_start": v_start_pred,
        "v_pred": traj_batch.value.mean(),
        "q_pred": traj_batch.q_taken.mean(),
        "q_max": traj_batch.q_max.mean(),
        "value_loss": value_loss,
        "epsilon": eps,
        "greedy_action_change_rate": greedy_action_change_rate,
        "n_terminations": jnp.sum(true_terminal.astype(jnp.float32)),
        "n_truncations": jnp.sum(traj_batch.is_timeout.astype(jnp.float32)),
    }

    for k, v in loss_info.items():
        if k not in metrics:
            metrics[k] = v.mean()

    return metrics


def make_train(base_config: dict):
    """
    Factory creating the PQN training function with modular discrete Q-critic losses
    (Original PQN Q(lambda), Expected SARSA(lambda), E(0) v_aux, E(0) Dir-Marg, E(lambda) v_aux, etc.).
    """
    cfg = base_default_config.copy()
    cfg.update(base_config)
    config_copy = cfg

    batch_size = config_copy["NUM_STEPS"] * config_copy["NUM_ENVS"]
    config_copy["NUM_UPDATES"] = max(1, config_copy["TOTAL_TIMESTEPS"] // batch_size)

    env, env_params = make_env(config_copy)
    obs_shape = env.observation_space(env_params).shape
    act_space = env.action_space(env_params)
    if not isinstance(act_space, spaces.Discrete):
        raise ValueError(f"PQN requires Discrete action space, got {type(act_space)}")

    def train(rng, hparams=None):
        config = merge_hparams(config_copy, hparams)
        c_type = config["CRITIC_TYPE"].lower()
        if c_type in ("e_0", "e_0_q", "e_0_bilinear", "e_0_dir_marg", "e0", "e", "bsmc_double_pi", "bsmc_dir_marg"):
            config = {**config, "E_VARIANT": "naive"}

        if not config["LR_LINEAR_DECAY"]:
            config = {**config, "CRITIC_LR_END": config["CRITIC_LR"]}

        uses_aux = uses_aux_network(config)
        is_q_lambda = c_type in ("pqn", "q_lambda")
        needs_1step_e = c_type in (
            "e_0_v_aux", "e_0_dir_marg", "e_0", "e_0_q", "e_0_bilinear", "e0", "e",
            "bsmc", "bsmc_v_aux", "bsmc_double_pi", "bsmc_bilinear_v_aux", "bsmc_dir_marg",
        )
        needs_next_probs = c_type in (
            "e_0_dir_marg", "e_0", "e_0_q", "e_0_bilinear", "e0", "e",
            "bsmc_double_pi", "bsmc_dir_marg",
        )
        needs_1step_v_aux = uses_aux and needs_1step_e
        needs_jump = c_type in ("e_lambda", "e_lambda_q", "e_lambda_v_aux", "elambda", "e_geometric")
        critic_loss_fn = get_q_critic_loss_fn(c_type)

        mb_size = min(batch_size, config["MINIBATCH_SIZE"])
        config["MINIBATCH_SIZE"] = mb_size
        config["NUM_MINIBATCHES"] = max(1, batch_size // mb_size)

        target_lambda = get_critic_target_lambda(config)

        decay_steps = max(1, int(config["EPS_DECAY"] * config["NUM_UPDATES"]))
        eps_scheduler = optax.linear_schedule(
            init_value=config["EPS_START"],
            end_value=config["EPS_FINISH"],
            transition_steps=decay_steps,
        )

        rng, net_rng = jax.random.split(rng)
        network, network_params = initialize_pqn_network(
            net_rng, obs_shape, env, env_params, config
        )
        train_state = initialize_pqn_train_state(config, network, network_params)

        rng, reset_rng = jax.random.split(rng)
        reset_keys = jax.random.split(reset_rng, config["NUM_ENVS"])
        obsv, env_state = jax.vmap(env.reset, in_axes=(0, None))(reset_keys, env_params)
        start_obs = obsv
        last_true_terminal = jnp.zeros((config["NUM_ENVS"],), dtype=bool)

        def _update_step(runner_state, unused):
            train_state, env_state, last_obs, last_true_terminal, rng, update_idx = runner_state
            eps = eps_scheduler(update_idx)
            full_params = {"params": train_state.params}

            # 1. ROLLOUT COLLECTION under pi_eps(a | s)
            def _env_step(env_scan_state, unused):
                env_state, last_obs, last_true_terminal, rng = env_scan_state
                rng, act_rng, step_rng = jax.random.split(rng, 3)

                q_all = network.apply(full_params, last_obs, method=network.q_values)
                probs = eps_greedy_probs(q_all, eps)
                action = distrax.Categorical(probs=probs).sample(seed=act_rng)
                q_taken = extract_q_taken(q_all, action)
                q_max = jnp.max(q_all, axis=-1)
                v_pi = jnp.sum(probs * q_all, axis=-1)
                value = q_max if is_q_lambda else v_pi

                step_keys = jax.random.split(step_rng, config["NUM_ENVS"])
                obsv, env_state, reward, done, info = jax.vmap(
                    env.step, in_axes=(0, 0, 0, None)
                )(step_keys, env_state, action, env_params)

                next_obs = info["real_next_obs"]
                is_timeout = info["is_timeout"]
                true_terminal = done & ~is_timeout
                last_done = last_true_terminal

                transition = PQNTransition(
                    done=done,
                    action=action,
                    value=value,
                    q_taken=q_taken,
                    q_max=q_max,
                    probs=probs,
                    reward=reward,
                    obs=last_obs,
                    next_obs=next_obs,
                    info=info,
                    last_done=last_done,
                    is_timeout=is_timeout,
                )
                return (env_state, obsv, true_terminal, rng), transition

            (env_state, last_obs, last_true_terminal, rng), traj_batch = jax.lax.scan(
                _env_step,
                (env_state, last_obs, last_true_terminal, rng),
                None,
                config["NUM_STEPS"],
            )

            # 2. TARGET & BOOTSTRAP CALCULATION (via shared calculate_gae)
            last_q_all = network.apply(full_params, last_obs, method=network.q_values)
            last_probs = eps_greedy_probs(last_q_all, eps)

            timeout_q_all = network.apply(full_params, traj_batch.next_obs, method=network.q_values)
            timeout_probs = eps_greedy_probs(timeout_q_all, eps)

            if is_q_lambda:
                last_val = jnp.max(last_q_all, axis=-1)
                timeout_next_val = jnp.max(timeout_q_all, axis=-1)
            else:
                last_val = jnp.sum(last_probs * last_q_all, axis=-1)
                timeout_next_val = jnp.sum(timeout_probs * timeout_q_all, axis=-1)

            regular_next_val = jnp.concatenate([traj_batch.value[1:], last_val[None]], axis=0)
            next_value = jnp.where(traj_batch.is_timeout, timeout_next_val, regular_next_val)

            _, targets = calculate_gae(
                traj_batch,
                next_value,
                gamma=config["GAMMA"],
                gae_lambda=target_lambda,
            )

            replace_kwargs: dict[str, Any] = {"targets": targets}

            if needs_next_probs:
                regular_next_probs = jnp.concatenate([traj_batch.probs[1:], last_probs[None]], axis=0)
                replace_kwargs["next_probs"] = jnp.where(
                    traj_batch.is_timeout[..., None], timeout_probs, regular_next_probs
                )

            if needs_1step_e or needs_jump:
                rng, last_act_rng = jax.random.split(rng)
                last_action = distrax.Categorical(probs=last_probs).sample(seed=last_act_rng)
            else:
                last_action = None

            if needs_1step_e:
                true_terminal = traj_batch.done & ~traj_batch.is_timeout
                next_targets = jnp.roll(targets, shift=-1, axis=0)
                next_targets = next_targets.at[-1].set(last_val)
                next_targets = jnp.where(traj_batch.is_timeout, timeout_next_val, next_targets)
                next_targets = jnp.where(true_terminal, 0.0, next_targets)
                t_steps = config["NUM_STEPS"]
                replace_kwargs["next_action"] = jnp.concatenate(
                    [traj_batch.action[1:], last_action[None]], axis=0
                )
                replace_kwargs["next_targets"] = next_targets
                replace_kwargs["is_horizon"] = jnp.broadcast_to(
                    (jnp.arange(t_steps) == (t_steps - 1))[:, None],
                    true_terminal.shape,
                )
                if needs_1step_v_aux:
                    replace_kwargs["next_reward"] = jnp.roll(traj_batch.reward, shift=-1, axis=0)
                    replace_kwargs["next_next_obs"] = jnp.roll(traj_batch.next_obs, shift=-1, axis=0)
                    replace_kwargs["next_true_terminal"] = jnp.roll(true_terminal, shift=-1, axis=0)

            if uses_aux:
                v_aux_vals = network.apply(full_params, traj_batch.obs, method=network.v_aux)
                final_next_aux_val = network.apply(
                    full_params, traj_batch.next_obs[-1], method=network.v_aux
                )
                regular_aux_next = jnp.concatenate([v_aux_vals[1:], final_next_aux_val[None]], axis=0)
                timeout_aux_next = network.apply(
                    full_params, traj_batch.next_obs, method=network.v_aux
                )
                aux_next_value = jnp.where(traj_batch.is_timeout, timeout_aux_next, regular_aux_next)
                _, aux_targets = calculate_gae(
                    traj_batch._replace(value=v_aux_vals),
                    aux_next_value,
                    gamma=config["GAMMA"],
                    gae_lambda=config["AUX_LAMBDA"],
                )
                replace_kwargs["aux_targets"] = aux_targets

            traj_batch = traj_batch._replace(**replace_kwargs)

            if needs_jump:
                rng, jump_rng = jax.random.split(rng)
                traj_batch = prepare_q_jump_transitions(
                    traj_batch,
                    targets,
                    last_obs,
                    last_action,
                    gamma=config["GAMMA"],
                    lmbda=config["E_LAMBDA"],
                    rng=jump_rng,
                )

            # 3. Q-NETWORK UPDATE PHASE (reusing shared gymnax_q_critics losses)
            def _critic_epoch(critic_state, unused):
                def _critic_minibatch(train_state, traj_mb):
                    def _c_loss(critic_params):
                        return critic_loss_fn(
                            critic_params,
                            {},
                            network,
                            traj_mb,
                            traj_mb.targets,
                            config,
                        )
                    (_, aux), grads = jax.value_and_grad(_c_loss, has_aux=True)(train_state.params)
                    train_state = train_state.apply_gradients(grads=grads)
                    return train_state, aux

                train_state, critic_batch, rng = critic_state
                rng, mb_rng = jax.random.split(rng)
                minibatches = shuffle_and_batch(mb_rng, critic_batch, config["NUM_MINIBATCHES"])
                train_state, c_losses = jax.lax.scan(_critic_minibatch, train_state, minibatches)
                return (train_state, critic_batch, rng), c_losses

            rng, epoch_rng = jax.random.split(rng)
            (train_state, _, rng), c_loss_epochs = jax.lax.scan(
                _critic_epoch, (train_state, traj_batch, epoch_rng), None, config["CRITIC_EPOCHS"]
            )

            # 4. RUNTIME METRICS
            metric = _compute_pqn_runtime_metrics(
                train_state=train_state,
                network=network,
                traj_batch=traj_batch,
                loss_info=c_loss_epochs,
                start_obs=start_obs,
                eps=eps,
            )

            runner_state = (train_state, env_state, last_obs, last_true_terminal, rng, update_idx + 1)
            return runner_state, metric

        rng, _rng = jax.random.split(rng)
        runner_state = (train_state, env_state, obsv, last_true_terminal, _rng, 0)
        runner_state, metrics = jax.lax.scan(_update_step, runner_state, None, config["NUM_UPDATES"])
        return {"runner_state": runner_state, "metrics": metrics}

    return train


if __name__ == "__main__":
    from gymnax_rl.core.evaluator import run_experiment_main
    run_experiment_main(make_train, SAVE_DIR)
