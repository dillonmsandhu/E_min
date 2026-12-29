from brax_rl.core.brax_config import config as base_default_config
import os
import sys

# Ensure repository root is on sys.path
_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

import jax
import jax.numpy as jnp
from gymnax.wrappers.purerl import LogWrapper

from brax_rl.core.brax_utils import (
    Transition,
    scale_rms,
    shuffle_and_batch,
    shuffle_and_batch_trajectories,
)
from brax_rl.core.brax_wrappers import (
    BraxGymnaxWrapper,
    ClipAction,
    VecEnv,
    NormalizeVecObservation,
    NormalizeVecReward,
)
from brax_rl.core.brax_network import (
    ActorCritic,
    ActorCriticDualCritic,
    initialize_split_train_state,
)
from brax_rl.core.brax_critics import (
    get_critic_loss_fn,
    calculate_gae,
    calculate_targets,
    get_critic_target_lambda,
    prepare_critic_transitions,
    ppo_actor_loss_fn,
)
from core.contraction_diagnostics import (
    compute_contraction_diagnostics,
    resolve_diagnostic_lambda,
    update_diagnostic_ema,
)


def make_train(config):
    cfg = base_default_config.copy()
    cfg.update(config)
    config = cfg
    batch_size = config["NUM_STEPS"] * config["NUM_ENVS"]
    config["MAX_NUM_POLICIES"] = config["TOTAL_TIMESTEPS"] // batch_size
    config["NUM_UPDATES"] = config["TOTAL_TIMESTEPS"] // batch_size

    net_cfg = config.get("NETWORK_CONFIG", {})

    # Decoupled Actor settings
    actor_epochs = config.get("ACTOR_EPOCHS", net_cfg.get("NUM_EPOCHS", 4))
    actor_minibatch_size = config.get("ACTOR_MINIBATCH_SIZE", net_cfg.get("MINIBATCH_SIZE", 1024))
    actor_minibatch_size = min(batch_size, actor_minibatch_size)
    config["ACTOR_EPOCHS"] = actor_epochs
    config["ACTOR_MINIBATCH_SIZE"] = actor_minibatch_size
    config["ACTOR_NUM_MINIBATCHES"] = max(1, batch_size // actor_minibatch_size)

    # Decoupled Critic settings
    critic_epochs = config.get("CRITIC_EPOCHS", net_cfg.get("NUM_EPOCHS", 4))
    critic_minibatch_size = config.get("CRITIC_MINIBATCH_SIZE", net_cfg.get("MINIBATCH_SIZE", 1024))
    critic_minibatch_size = min(batch_size, critic_minibatch_size)
    config["CRITIC_EPOCHS"] = critic_epochs
    config["CRITIC_MINIBATCH_SIZE"] = critic_minibatch_size
    config["CRITIC_NUM_MINIBATCHES"] = max(1, batch_size // critic_minibatch_size)

    env, env_params = BraxGymnaxWrapper(config["ENV_NAME"]), None
    env = LogWrapper(env)
    env = ClipAction(env)
    env = VecEnv(env)
    if net_cfg.get("NORMALIZE_ENV", True):
        env = NormalizeVecObservation(env)
        env = NormalizeVecReward(env, config["GAMMA"])

    def train(rng):
        c_type = config.get("CRITIC_TYPE", "fitted").lower()
        e_variant = config.get("E_VARIANT", "naive").lower()
        critic_loss_fn = get_critic_loss_fn(c_type, split=True)
        actor_loss_fn = ppo_actor_loss_fn

        gae_lambda = config.get("ACTOR_GAE_LAMBDA", config["GAE_LAMBDA"])
        target_lambda = get_critic_target_lambda(config)
        is_tdrc = c_type in ("tdrc_0", "tdc_0", "tdrc_lambda", "tdc_lambda")
        uses_seq_minibatch = (
            c_type in (
                "tdrc_lambda", "tdc_lambda", "live_td_lambda",
                "e_lambda_exact", "pre_12_23_e_lambda_exact",
                "paper_e_lambda_exact", "paper_anchor_e_lambda_exact",
            )
            or bool(config.get("FORCE_TRAJ_MINIBATCH", False))
        )
        uses_aux = is_tdrc or (
            c_type in [
                "e_0", "e_0_v_aux", "pre_12_23_e_0", "pre_12_23_e_0_v_aux",
                "paper_e_0", "paper_e_0_v_aux",
                "paper_anchor_e_0", "paper_anchor_e_0_v_aux",
                "e0", "e", "sampled_e", "surgical_v_aux", "surgical",
                "e_lambda", "e_lambda_v_aux", "e_lambda_exact",
                "pre_12_23_e_lambda", "pre_12_23_e_lambda_v_aux", "pre_12_23_e_lambda_exact",
                "paper_e_lambda", "paper_e_lambda_v_aux", "paper_e_lambda_exact",
                "paper_anchor_e_lambda", "paper_anchor_e_lambda_v_aux", "paper_anchor_e_lambda_exact",
                "elambda", "e_geometric",
                "bsmc", "bsmc_v_aux",
            ]
            and e_variant in ["aux", "e_aux"]
        )

        # INIT NETWORK
        if uses_aux:
            network = ActorCriticDualCritic(
                action_dim=env.action_space(env_params).shape[0],
                activation=net_cfg.get("ACTIVATION", "tanh"),
                layer_norm=config.get("LAYER_NORM", False),
                shared_torso=config["SHARED_TORSO"],
                aux_stop_grad_torso=config["AUX_STOP_GRAD_TORSO"],
            )
        else:
            network = ActorCritic(
                action_dim=env.action_space(env_params).shape[0],
                activation=net_cfg.get("ACTIVATION", "tanh"),
                n_value_heads=config.get("NUM_VALUE_HEADS", 1),
                layer_norm=config.get("LAYER_NORM", False),
            )

        rng, _rng = jax.random.split(rng)
        init_x = jnp.zeros(env.observation_space(env_params).shape)
        network_params = network.init(_rng, init_x)

        # Independent TrainStates for Actor and Critic
        train_state = initialize_split_train_state(config, network, network_params)

        # INIT ENV
        rng, _rng = jax.random.split(rng)
        reset_rng = jax.random.split(_rng, config["NUM_ENVS"])
        obsv, env_state = env.reset(reset_rng, env_params)
        last_done = jnp.zeros(config["NUM_ENVS"], dtype=bool)
        steps_since_start = jnp.full(config["NUM_ENVS"], 10_000, dtype=jnp.int32)
        rot_gate_enabled = bool(config["ROT_GATE_ENABLED"])
        rot_gate_tau = float(config["ROT_GATE_TAU"])
        rot_gate_ema = float(config["ROT_GATE_EMA"])
        rot_probe_envs = int(config["ROT_PROBE_ENVS"])
        if rot_gate_enabled and not (0.0 < rot_gate_tau <= 1.0):
            raise ValueError(f"ROT_GATE_TAU must be in (0, 1], got {rot_gate_tau}")

        log_contraction_diag = bool(config["LOG_CONTRACTION_DIAGNOSTICS"])
        run_diag_probe = rot_gate_enabled or log_contraction_diag
        diag_probe_envs = rot_probe_envs if rot_gate_enabled else int(config["DIAG_PROBE_ENVS"])
        diag_ema = rot_gate_ema if rot_gate_enabled else float(config["DIAG_EMA"])
        diag_lambda = resolve_diagnostic_lambda(c_type, config)
        diag_alpha_ema_init = jnp.asarray(0.0, dtype=jnp.float32)
        diag_beta2_ema_init = jnp.asarray(0.0, dtype=jnp.float32)
        rot_omega_init = jnp.asarray(0.0, dtype=jnp.float32)

        # TRAIN LOOP
        def _update_step(runner_state, unused):
            train_state, env_state, last_obs, last_done, steps_since_start, rng, idx, diag_alpha_ema, diag_beta2_ema, rot_omega = runner_state

            # 1. COLLECT TRAJECTORIES
            def _env_step(env_scan_state, unused):
                train_state, env_state, last_obs, last_done, rng = env_scan_state

                # SELECT ACTION & VALUE
                rng, _rng = jax.random.split(rng)
                if uses_aux:
                    value, v_aux = network.apply(train_state.params, last_obs, method=network.both)
                    pi = network.apply(train_state.params, last_obs, method=network.policy)
                else:
                    pi, value = network.apply(train_state.params, last_obs)
                    v_aux = jnp.zeros_like(value)
                action = pi.sample(seed=_rng)
                log_prob = pi.log_prob(action)

                # STEP ENV
                rng, _rng = jax.random.split(rng)
                rng_step = jax.random.split(_rng, config["NUM_ENVS"])
                obsv, env_state, reward, done, info = env.step(rng_step, env_state, action, env_params)

                next_obs = info["real_next_obs"]
                is_timeout = info["is_timeout"]
                is_start = last_done

                transition = Transition(
                    done=done,
                    action=action,
                    value=value,
                    reward=reward,
                    log_prob=log_prob,
                    obs=last_obs,
                    next_obs=next_obs,
                    info=info,
                    is_start=is_start,
                    is_timeout=is_timeout,
                    v_aux=v_aux,
                )
                return (train_state, env_state, obsv, done, rng), transition

            env_step_state = (train_state, env_state, last_obs, last_done, rng)
            (_, env_state, last_obs, last_done, rng), traj_batch = jax.lax.scan(
                _env_step, env_step_state, None, config["NUM_STEPS"]
            )

            # 2. CALCULATE ADVANTAGES & TARGETS
            last_val_raw = network.apply(train_state.params, last_obs, method=network.value)
            regular_next_val = jnp.concatenate([traj_batch.value[1:], last_val_raw[None]], axis=0)
            timeout_next_val = network.apply(train_state.params, traj_batch.next_obs, method=network.value)
            if timeout_next_val.ndim > regular_next_val.ndim:
                timeout_next_val = timeout_next_val.squeeze(-1)
            next_value = jnp.where(traj_batch.is_timeout, timeout_next_val, regular_next_val)

            advantages, gae_targets = calculate_gae(
                traj_batch,
                next_value,
                gamma=config["GAMMA"],
                gae_lambda=gae_lambda,
            )
            if target_lambda == gae_lambda:
                targets = gae_targets
            else:
                targets = calculate_targets(
                    traj_batch,
                    next_value,
                    gamma=config["GAMMA"],
                    target_lambda=target_lambda,
                )

            # AUXILIARY TARGETS
            if uses_aux and not is_tdrc and e_variant == "aux":
                final_next_aux_val = network.apply(
                    train_state.params, traj_batch.next_obs[-1], method=network.v_aux
                )
                if final_next_aux_val.ndim > 1:
                    final_next_aux_val = final_next_aux_val.squeeze(-1)
                regular_aux_next = jnp.concatenate([traj_batch.v_aux[1:], final_next_aux_val[None]], axis=0)
                timeout_aux_next = network.apply(train_state.params, traj_batch.next_obs, method=network.v_aux)
                if timeout_aux_next.ndim > regular_aux_next.ndim:
                    timeout_aux_next = timeout_aux_next.squeeze(-1)
                aux_next_value = jnp.where(traj_batch.is_timeout, timeout_aux_next, regular_aux_next)
                aux_lambda = config.get("AUX_LAMBDA", 1.0)
                traj_batch_aux = traj_batch._replace(value=traj_batch.v_aux)
                _, aux_targets = calculate_gae(
                    traj_batch_aux,
                    aux_next_value,
                    gamma=config["GAMMA"],
                    gae_lambda=aux_lambda,
                )
            elif uses_aux and not is_tdrc and e_variant == "e_aux":
                aux_lambda = config.get("AUX_LAMBDA", 1.0)
                aux_targets = calculate_targets(
                    traj_batch,
                    next_value,
                    gamma=config["GAMMA"],
                    target_lambda=aux_lambda,
                )
            else:
                aux_targets = targets

            # Align next targets G_{t+1} matching ppo/sampled_E.py
            true_terminal = traj_batch.done & ~traj_batch.is_timeout
            last_val = jnp.where(true_terminal[-1], 0.0, next_value[-1])
            next_targets = jnp.roll(targets, shift=-1, axis=0)
            next_targets = next_targets.at[-1].set(last_val)
            next_targets = jnp.where(traj_batch.is_timeout, next_value, next_targets)
            next_targets = jnp.where(true_terminal, 0.0, next_targets)

            traj_batch = traj_batch._replace(
                next_value=next_value,
                targets=targets,
                next_targets=next_targets,
                aux_targets=aux_targets,
            )

            # 3. PREPARE CRITIC TRANSITIONS (e.g. geometric lookahead jumps & episodic start traces for E(lambda))
            rng, _rng = jax.random.split(rng)
            traj_batch, steps_since_start = prepare_critic_transitions(
                critic_type=c_type,
                traj_batch=traj_batch,
                targets=targets,
                last_val=last_val,
                gamma=config["GAMMA"],
                e_lambda=config.get("E_LAMBDA", 0.8),
                rng=_rng,
                steps_since_start=steps_since_start,
            )

            # 3b. ONLINE CONTRACTION DIAGNOSTICS & ROTATION-GATE MEASUREMENT
            if run_diag_probe:
                def _v_apply(c_params, x_flat):
                    full_p = {"params": {**train_state.actor.params, **c_params}}
                    return network.apply(full_p, x_flat, method=network.value)

                diag_out = compute_contraction_diagnostics(
                    critic_params=train_state.critic.params,
                    v_apply_fn=_v_apply,
                    traj_batch=traj_batch,
                    gamma=config["GAMMA"],
                    lmbda=diag_lambda,
                    n_probe_envs=diag_probe_envs,
                    uses_aux=uses_aux,
                )
                diag_alpha_ema, diag_beta2_ema, diag_beta_eff, diag_r_rot_c = update_diagnostic_ema(
                    diag_alpha_ema,
                    diag_beta2_ema,
                    diag_out["alpha_eff"],
                    diag_out["beta2_eff"],
                    idx,
                    ema_decay=diag_ema,
                )
                diag_alpha_eff = diag_out["alpha_eff"]
                diag_rho_c = diag_out["rho_c"]
                diag_env_ret_var = diag_out["env_ret_var"]
                diag_ret_var_ratio = diag_out["ret_var_ratio"]
                diag_v_r2 = diag_out["v_r2"]
                diag_v_rel_mse = diag_out["v_rel_mse"]
                diag_aux_r2 = diag_out["aux_r2"]
                diag_aux_vs_v = diag_out["aux_vs_v"]
                if rot_gate_enabled:
                    omega_target = jnp.maximum(0.0, (diag_r_rot_c - rot_gate_tau) / (diag_r_rot_c + rot_gate_tau))
                    rot_omega = rot_gate_ema * rot_omega + (1.0 - rot_gate_ema) * omega_target
                    critic_cfg = {**config, "ROT_OMEGA": rot_omega}
                else:
                    critic_cfg = config
            else:
                diag_alpha_eff = jnp.asarray(0.0, dtype=jnp.float32)
                diag_beta_eff = jnp.asarray(0.0, dtype=jnp.float32)
                diag_rho_c = jnp.asarray(0.0, dtype=jnp.float32)
                diag_r_rot_c = jnp.asarray(0.0, dtype=jnp.float32)
                diag_env_ret_var = jnp.asarray(0.0, dtype=jnp.float32)
                diag_ret_var_ratio = jnp.asarray(0.0, dtype=jnp.float32)
                diag_v_r2 = jnp.asarray(0.0, dtype=jnp.float32)
                diag_v_rel_mse = jnp.asarray(0.0, dtype=jnp.float32)
                diag_aux_r2 = jnp.asarray(jnp.nan, dtype=jnp.float32)
                diag_aux_vs_v = jnp.asarray(jnp.nan, dtype=jnp.float32)
                critic_cfg = config

            # 4. CRITIC UPDATE PHASE (Separate epochs, minibatches, optimizer)
            def _critic_epoch(critic_state, unused):
                def _critic_minibatch(train_state, mb):
                    traj_mb = mb

                    def _loss_fn(critic_params):
                        return critic_loss_fn(
                            critic_params,
                            train_state.actor.params,
                            network,
                            traj_mb,
                            traj_mb.targets,
                            critic_cfg,
                        )

                    (loss, aux), grads = jax.value_and_grad(_loss_fn, has_aux=True)(train_state.critic.params)
                    train_state = train_state.apply_critic_gradients(grads)
                    return train_state, aux

                train_state, critic_batch, rng = critic_state
                rng, _rng = jax.random.split(rng)
                if uses_seq_minibatch:
                    minibatches = shuffle_and_batch_trajectories(
                        _rng, critic_batch, config["CRITIC_NUM_MINIBATCHES"]
                    )
                else:
                    minibatches = shuffle_and_batch(
                        _rng, critic_batch, config["CRITIC_NUM_MINIBATCHES"]
                    )
                train_state, critic_metrics = jax.lax.scan(
                    _critic_minibatch, train_state, minibatches
                )
                return (train_state, critic_batch, rng), critic_metrics

            critic_batch = traj_batch
            rng, _rng = jax.random.split(rng)
            critic_state = (train_state, critic_batch, _rng)
            (train_state, _, rng), critic_loss_info = jax.lax.scan(
                _critic_epoch, critic_state, None, config["CRITIC_EPOCHS"]
            )

            # 5. ACTOR UPDATE PHASE (Separate epochs, minibatches, optimizer)
            def _actor_epoch(actor_state, unused):
                def _actor_minibatch(train_state, mb):
                    traj_mb, adv_mb = mb

                    def _loss_fn(actor_params):
                        return actor_loss_fn(
                            actor_params,
                            train_state.critic.params,
                            network,
                            traj_mb,
                            adv_mb,
                            config,
                        )

                    (loss, aux), grads = jax.value_and_grad(_loss_fn, has_aux=True)(train_state.actor.params)
                    train_state = train_state.apply_actor_gradients(grads)
                    return train_state, aux

                train_state, actor_batch, rng = actor_state
                rng, _rng = jax.random.split(rng)
                minibatches = shuffle_and_batch(_rng, actor_batch, config["ACTOR_NUM_MINIBATCHES"])
                train_state, actor_metrics = jax.lax.scan(
                    _actor_minibatch, train_state, minibatches
                )
                return (train_state, actor_batch, rng), actor_metrics

            actor_batch = (traj_batch, advantages)
            rng, _rng = jax.random.split(rng)
            actor_state = (train_state, actor_batch, _rng)
            (train_state, _, rng), actor_loss_info = jax.lax.scan(
                _actor_epoch, actor_state, None, config["ACTOR_EPOCHS"]
            )

            # 6. RUNTIME METRICS
            combined_loss_info = {**critic_loss_info, **actor_loss_info}
            metric = {
                "pi_idx": idx,
                "pi_num": idx,
                "advantage": advantages.mean(),
            }
            metric.update({k: v.mean() for k, v in combined_loss_info.items()})
            metric.update({
                k: v.mean() for k, v in traj_batch.info.items()
                if k not in ["real_next_obs", "obs_jump", "targets_jump", "valid_jump", "is_absorbing", "start_weight", "steps_since_start"]
                and hasattr(v, "mean") and v.ndim <= 2
            })
            if log_contraction_diag:
                metric["diag_rho_c"] = diag_rho_c
                metric["diag_r_rot_c"] = diag_r_rot_c
                metric["diag_env_ret_var"] = diag_env_ret_var
                metric["diag_ret_var_ratio"] = diag_ret_var_ratio
                metric["diag_v_r2"] = diag_v_r2
                metric["diag_v_rel_mse"] = diag_v_rel_mse
                metric["diag_aux_r2"] = diag_aux_r2
                metric["diag_aux_vs_v"] = diag_aux_vs_v
                metric["diag_alpha_eff"] = diag_alpha_eff
                metric["diag_beta_eff"] = diag_beta_eff
            if rot_gate_enabled:
                metric["rot_omega"] = rot_omega
                metric["rot_r_rot_ema"] = diag_r_rot_c
                metric["rot_alpha_eff"] = diag_alpha_eff
                metric["rot_beta_eff"] = diag_beta_eff
                metric["rot_rho_c"] = diag_rho_c

            runner_state = (
                train_state,
                env_state,
                last_obs,
                last_done,
                steps_since_start,
                rng,
                idx + 1,
                diag_alpha_ema,
                diag_beta2_ema,
                rot_omega,
            )
            return runner_state, metric

        rng, _rng = jax.random.split(rng)
        runner_state = (
            train_state,
            env_state,
            obsv,
            last_done,
            steps_since_start,
            _rng,
            1,
            diag_alpha_ema_init,
            diag_beta2_ema_init,
            rot_omega_init,
        )
        runner_state, metrics = jax.lax.scan(
            _update_step, runner_state, None, config["NUM_UPDATES"]
        )
        return {"runner_state": runner_state, "metrics": metrics}

    return train


if __name__ == "__main__":
    from brax_rl.core.evaluator import run_experiment_main
    run_experiment_main(make_train)
