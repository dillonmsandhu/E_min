"""Atari PPO actor and critic losses with EnvPool blank-screen / is_dummy masking."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from atari_rl.core.atari_utils import post_process_advantage


def _masked_mean(x: jax.Array, mask: jax.Array) -> jax.Array:
    m = mask.astype(jnp.float32)
    return jnp.sum(x * m) / jnp.maximum(jnp.sum(m), 1.0)


def calculate_gae(traj_batch, next_value: jax.Array, gamma: float, gae_lambda: float):
    """
    Computes GAE advantages and lambda-return targets with EnvPool dummy-step masking.
      - On `is_dummy=True`: obs is a blank/terminal frame and action was ignored by Reset().
        Forces delta=0, gae=0, targets=0, and severs backward propagation across the reset.
      - On `done=True` (valid step):
          * `true_terminal = done & ~is_timeout`: bootstrap_mask=0, boundary_mask=0.
          * `is_timeout`: bootstrap_mask=1, boundary_mask=0.
    """
    if next_value.ndim == 1:
        regular_next = jnp.concatenate([traj_batch.value[1:], next_value[None]], axis=0)
        next_val_arr = traj_batch.next_value if traj_batch.next_value is not None else regular_next
    else:
        next_val_arr = next_value

    def _get_advantages(gae, data):
        done, is_timeout, is_dummy, reward, value, next_val = data
        valid = (~is_dummy).astype(jnp.float32)
        true_terminal = done & ~is_timeout

        bootstrap_mask = (1.0 - true_terminal.astype(jnp.float32)) * valid
        boundary_mask = (1.0 - done.astype(jnp.float32)) * valid

        delta = (reward + gamma * next_val * bootstrap_mask - value) * valid
        gae = (delta + gamma * gae_lambda * boundary_mask * gae) * valid
        return gae, gae

    initial_accs = jnp.zeros_like(traj_batch.value[0])
    scan_data = (
        traj_batch.done,
        traj_batch.is_timeout,
        traj_batch.is_dummy,
        traj_batch.reward,
        traj_batch.value,
        next_val_arr,
    )
    _, advantages = jax.lax.scan(
        _get_advantages,
        initial_accs,
        scan_data,
        reverse=True,
        unroll=16,
    )
    valid_all = (~traj_batch.is_dummy).astype(jnp.float32)
    targets = (advantages + traj_batch.value) * valid_all
    return advantages, targets


def calculate_targets(traj_batch, next_value: jax.Array, gamma: float, target_lambda: float):
    """Computes value regression targets using generalized lambda-returns."""
    _, targets = calculate_gae(traj_batch, next_value, gamma=gamma, gae_lambda=target_lambda)
    return targets


def get_critic_target_lambda(config: dict) -> float:
    """Explicit fail-fast dispatch for the critic target lambda."""
    critic_type = config["CRITIC_TYPE"].lower()
    if critic_type in (
        "e_0", "e_0_q", "e0", "e", "e_0_basic", "e_basic", "e_0_biased", "e_biased",
        "e_0_v_aux", "e_0_bilinear", "e_0_dir_marg",
        "e_lambda", "e_lambda_q", "e_lambda_v_aux", "elambda", "e_geometric",
        "bsmc", "bsmc_v_aux", "bsmc_double_pi", "bsmc_bilinear_v_aux", "bsmc_dir_marg", "bsmc_dir_double",
        "sampled_e", "surgical_v_aux", "surgical",
        "e_inner", "e_bilinear", "e_double", "e_dirichlet_double", "e_dir_double", "double_e_dirichlet", "e_min",
    ):
        return float(config["RETURN_LAMBDA"])
    elif critic_type in ("td_0", "td", "td0", "classic_td", "sarsa_0", "msbe", "double_msbe", "mspbe", "double_mspbe", "online_td0", "semi_gradient_td0"):
        return float(config["TD_LAMBDA"])
    elif critic_type in ("mc", "sampled_mc"):
        return 1.0
    elif critic_type in ("fitted_td0",):
        return 0.0
    elif critic_type in ("fitted", "ppo", "pqn", "q_lambda", "sarsa", "sarsa_lambda", "td_lambda", "sampled_td_lambda"):
        return float(config["VALUE_LAMBDA"])
    else:
        raise ValueError(f"Unrecognized CRITIC_TYPE '{config['CRITIC_TYPE']}'.")


def ppo_value_loss(
    value,
    targets,
    valid_mask,
    value_old=None,
    vf_clip=None,
    value_head_agg: str = "sum",
):
    """Fitted Value Iteration MSE loss masked by valid_mask (~is_dummy)."""
    targets_exp = targets[..., None] if value.ndim > targets.ndim else targets
    value_losses = 0.5 * jnp.square(value - targets_exp)

    if vf_clip is not None and value_old is not None:
        if value_old.ndim < value.ndim:
            value_old = value_old[..., None]
        value_pred_clipped = value_old + jnp.clip(value - value_old, -vf_clip, vf_clip)
        value_losses_clipped = 0.5 * jnp.square(value_pred_clipped - targets_exp)
        max_losses = jnp.maximum(value_losses, value_losses_clipped)
    else:
        max_losses = value_losses

    m = valid_mask.astype(jnp.float32)
    if value.ndim > targets.ndim:
        m_exp = m[..., None]
        denom = jnp.maximum(jnp.sum(m), 1.0)
        loss_per_head = jnp.sum(max_losses * m_exp, axis=0) / denom
        return jnp.sum(loss_per_head) if value_head_agg == "sum" else jnp.mean(loss_per_head)
    return jnp.sum(max_losses * m) / jnp.maximum(jnp.sum(m), 1.0)


def td_0_value_loss(
    value,
    next_value,
    reward,
    done,
    is_timeout,
    is_dummy,
    gamma: float,
    vf_clip=None,
    value_old=None,
    value_head_agg: str = "sum",
):
    """
    Online 1-step TD(0) MSE loss masked by (~is_dummy):
        target = stop_gradient(reward + gamma * (1 - true_terminal) * next_value)
    At true_terminal (including blank next_obs), (1 - true_terminal) = 0 -> no bootstrap.
    At is_dummy, loss weight = 0 -> blank obs produces zero gradient.
    """
    valid = (~is_dummy).astype(jnp.float32)
    true_terminal = done & ~is_timeout

    if value.ndim > reward.ndim:
        r = reward[..., None]
        t_term = true_terminal[..., None].astype(jnp.float32)
        m = valid[..., None]
    else:
        r = reward
        t_term = true_terminal.astype(jnp.float32)
        m = valid

    td_target = jax.lax.stop_gradient(r + gamma * (1.0 - t_term) * next_value)
    delta = (td_target - value) * m
    value_losses = 0.5 * jnp.square(td_target - value)

    if vf_clip is not None and value_old is not None:
        if value_old.ndim < value.ndim:
            value_old = value_old[..., None]
        value_pred_clipped = value_old + jnp.clip(value - value_old, -vf_clip, vf_clip)
        value_losses_clipped = 0.5 * jnp.square(td_target - value_pred_clipped)
        value_losses = jnp.maximum(value_losses, value_losses_clipped)

    if value.ndim > reward.ndim:
        denom = jnp.maximum(jnp.sum(valid), 1.0)
        per_head = jnp.sum(value_losses * m, axis=0) / denom
        value_loss = jnp.sum(per_head) if value_head_agg == "sum" else jnp.mean(per_head)
    else:
        value_loss = jnp.sum(value_losses * valid) / jnp.maximum(jnp.sum(valid), 1.0)

    return value_loss, delta


def prepare_e_lambda_jump_pairs(
    traj_batch,
    returns: jax.Array,
    last_val: jax.Array,
    gamma: float,
    lmbda: float,
    rng: jax.Array,
    steps_since_start: jax.Array,
):
    """
    Pairs each source state s_t with geometric jump destination s_j = s_{min(t+m, T)},
    handling EnvPool next-step auto-reset (is_dummy / blank screen) cleanly:
      - Valid steps never jump across a `done` step; since `is_dummy[k]` holds iff `done[k-1]`,
        valid jumps never cross or land on a blank/dummy step.
      - `critic_mask = (~traj_batch.is_dummy).astype(jnp.float32)` excludes all dummy steps.
      - `steps_since_start` holds k unchanged on `is_dummy` steps so `k=0` (and `start_weight`)
        lands strictly on s'_0 after true termination + dummy step.
    """
    T, B = returns.shape[:2]
    gl = gamma * lmbda
    safe_gl = jnp.clip(gl, 1e-8, 1.0 - 1e-8)

    u = jax.random.uniform(rng, shape=(T, B))
    jumps = jnp.where(
        gl < 1e-6,
        jnp.zeros((T, B), dtype=jnp.int32),
        jnp.floor(jnp.log(jnp.clip(1.0 - u, 1e-8, 1.0)) / jnp.log(safe_gl)).astype(jnp.int32),
    )
    m = jnp.maximum(jumps, 0) + 1
    t_arr = jnp.arange(T)[:, None]
    j = jnp.minimum(t_arr + m, T)

    is_dummy = traj_batch.is_dummy
    is_timeout = traj_batch.is_timeout & ~is_dummy
    true_terminals = traj_batch.done & ~is_timeout & ~is_dummy

    term_cumsum = jnp.concatenate(
        [jnp.zeros((1, B), dtype=jnp.int32), jnp.cumsum(true_terminals.astype(jnp.int32), axis=0)],
        axis=0,
    )
    timeout_cumsum = jnp.concatenate(
        [jnp.zeros((1, B), dtype=jnp.int32), jnp.cumsum(is_timeout.astype(jnp.int32), axis=0)],
        axis=0,
    )

    hit_true_terminal = (jnp.take_along_axis(term_cumsum, j, axis=0) - term_cumsum[:T]) > 0
    hit_timeout = (jnp.take_along_axis(timeout_cumsum, j, axis=0) - timeout_cumsum[:T]) > 0
    hit_horizon = (t_arr + m > T)
    critic_mask = (~is_dummy).astype(jnp.float32)

    def scan_steps(k, step_flags):
        term, timeout, dummy = step_flags
        # On a dummy step, hold k unchanged so the next real step (s'_0) gets k=0 or k=10_000.
        k_next_valid = jnp.where(term, 0, jnp.where(timeout, 10_000, k + 1))
        k_next = jnp.where(dummy, k, k_next_valid)
        return k_next, k

    init_k = jnp.full((B,), 10_000, dtype=jnp.int32) if steps_since_start is None else steps_since_start
    final_steps_since_start, all_steps = jax.lax.scan(
        scan_steps, init_k, (true_terminals, is_timeout, is_dummy)
    )

    tilde_gamma = (gamma * (1.0 - lmbda)) / jnp.maximum(1.0 - gl, 1e-8)
    start_trace = jnp.where(
        gl < 1e-6,
        jnp.where(all_steps == 0, 1.0, 0.0),
        safe_gl ** all_steps,
    )
    start_weight = jnp.where(is_dummy, 0.0, 0.25 * tilde_gamma * start_trace)

    obs_ext = jnp.concatenate([traj_batch.obs, traj_batch.next_obs[-1][None]], axis=0)
    target_ext = jnp.concatenate([returns, last_val[None]], axis=0)

    j_expanded = j.reshape(j.shape + (1,) * (obs_ext.ndim - 2))
    j_expanded = jnp.broadcast_to(j_expanded, (T, B) + obs_ext.shape[2:])
    dest_obs = jnp.take_along_axis(obs_ext, j_expanded, axis=0)
    dest_target = jnp.take_along_axis(target_ext, j, axis=0)

    jump_batch = traj_batch._replace(
        dest_obs=dest_obs,
        dest_targets=dest_target,
        hit_true_terminal=hit_true_terminal,
        hit_timeout=hit_timeout,
        hit_horizon=hit_horizon,
        start_weight=start_weight,
        critic_mask=critic_mask,
    )
    return jump_batch, final_steps_since_start


def prepare_critic_transitions(
    critic_type: str,
    traj_batch,
    targets: jax.Array,
    last_val: jax.Array,
    gamma: float,
    e_lambda: float,
    rng: jax.Array,
    steps_since_start: jax.Array = None,
):
    """Attaches geometric jump pairs for E(lambda) critics before PyTree shuffling."""
    key = critic_type.lower()
    if key in ("e_lambda", "elambda", "e_geometric", "e_lambda_v_aux"):
        return prepare_e_lambda_jump_pairs(
            traj_batch=traj_batch,
            returns=targets,
            last_val=last_val,
            gamma=gamma,
            lmbda=e_lambda,
            rng=rng,
            steps_since_start=steps_since_start,
        )
    return traj_batch, steps_since_start


def ppo_actor_loss_fn(actor_params, critic_params, network, traj_batch, gae, config):
    """PPO clipped surrogate actor loss masked by (~is_dummy)."""
    full_params = {"params": {**actor_params, **critic_params}}
    pi = network.apply(full_params, traj_batch.obs, method=network.policy)
    log_prob = pi.log_prob(traj_batch.action)

    valid = (~traj_batch.is_dummy).astype(jnp.float32)
    entropy = _masked_mean(pi.entropy(), valid)
    ratio = jnp.exp(log_prob - traj_batch.log_prob)

    adv_norm = post_process_advantage(gae, config, weights=valid)
    surr1 = ratio * adv_norm
    clip_eps = float(config["CLIP_EPS"])
    surr2 = jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_norm
    actor_loss = -_masked_mean(jnp.minimum(surr1, surr2), valid)

    total_actor_loss = float(config["POLICY_COEFF"]) * actor_loss - float(config["ENT_COEF"]) * entropy
    return total_actor_loss, {"actor_loss": actor_loss, "entropy": entropy}


def ppo_critic_loss_fn(critic_params, actor_params, network, traj_batch, targets, config):
    """Fitted Value Iteration MSE critic loss (TD(lambda) / MC) masked by (~is_dummy)."""
    full_params = {"params": {**actor_params, **critic_params}}
    value = network.apply(full_params, traj_batch.obs, method=network.value)
    valid = (~traj_batch.is_dummy).astype(jnp.float32)

    value_loss = ppo_value_loss(
        value=value,
        targets=targets,
        valid_mask=valid,
        value_old=traj_batch.value,
        vf_clip=config["VF_CLIP"],
        value_head_agg=config["VALUE_HEAD_AGG"],
    )
    v_mean = value.mean(-1) if value.ndim > targets.ndim else value
    delta_mag = _masked_mean(jnp.abs(targets - v_mean), valid)
    scaled_loss = float(config["VF_COEF"]) * value_loss
    return scaled_loss, {"val_loss": value_loss, "delta_mag": delta_mag}


def mc_critic_loss_fn(critic_params, actor_params, network, traj_batch, targets, config):
    """Monte Carlo return regression critic loss."""
    return ppo_critic_loss_fn(critic_params, actor_params, network, traj_batch, targets, config)


def td_0_critic_loss_fn(critic_params, actor_params, network, traj_batch, targets, config):
    """Online 1-step TD(0) MSE critic loss masked by (~is_dummy)."""
    full_params = {"params": {**actor_params, **critic_params}}
    value = network.apply(full_params, traj_batch.obs, method=network.value)
    next_value = network.apply(full_params, traj_batch.next_obs, method=network.value)

    value_loss, delta = td_0_value_loss(
        value=value,
        next_value=next_value,
        reward=traj_batch.reward,
        done=traj_batch.done,
        is_timeout=traj_batch.is_timeout,
        is_dummy=traj_batch.is_dummy,
        gamma=float(config["GAMMA"]),
        vf_clip=config["VF_CLIP"],
        value_old=traj_batch.value,
        value_head_agg=config["VALUE_HEAD_AGG"],
    )
    valid = (~traj_batch.is_dummy).astype(jnp.float32)
    if delta.ndim > valid.ndim:
        delta_abs = jnp.abs(delta).mean(-1)
    else:
        delta_abs = jnp.abs(delta)
    scaled_loss = float(config["VF_COEF"]) * value_loss
    return scaled_loss, {"val_loss": value_loss, "delta_mag": _masked_mean(delta_abs, valid)}


def compute_aux_head_loss(v_aux, aux_targets, valid_mask, aux_coef: float = 1.0):
    """Pure MSE loss training the auxiliary head toward its (stop-gradient) targets, masked by valid_mask."""
    err = jax.lax.stop_gradient(aux_targets) - v_aux
    return aux_coef * _masked_mean(0.5 * jnp.square(err), valid_mask)


def e_aux_backward_surrogate(e_phi_src, e_phi_dst, v_dst):
    sg = jax.lax.stop_gradient
    d = sg(e_phi_src - e_phi_dst)
    return (sg(d - v_dst) + v_dst) ** 2


def e_lambda_geometric_critic_loss_fn(
    critic_params,
    actor_params,
    network,
    traj_batch,
    targets,
    config,
):
    """
    Geometric jumping E(lambda) MSE critic loss with v_aux and strict (~is_dummy) masking.
    """
    full_params = {"params": {**actor_params, **critic_params}}
    sg = jax.lax.stop_gradient

    gamma = float(config["GAMMA"])
    lmbda = float(config["E_LAMBDA"])
    variant = config["E_VARIANT"].lower()
    vf_coef = float(config["VF_COEF"])
    aux_coef = float(config["AUX_VF_COEF"])
    gl = gamma * lmbda

    c_mask = traj_batch.critic_mask.astype(jnp.float32)
    targets_i = targets if targets is not None else traj_batch.targets

    if variant == "aux":
        v_start, v_aux_start = network.apply(full_params, traj_batch.obs, method=network.both)
        v_jump, v_aux_jump = network.apply(full_params, traj_batch.dest_obs, method=network.both)

        e_start = targets_i - v_start
        e_jump = jnp.where(traj_batch.hit_true_terminal, 0.0, traj_batch.dest_targets - v_jump)
        e_aux_start = sg(v_aux_start) - v_start
        e_aux_jump = jnp.where(traj_batch.hit_true_terminal, 0.0, sg(v_aux_jump) - v_jump)
        rot_omega = float(config["ROT_OMEGA"])

        inner_diff_sq = (e_start - sg(e_jump)) ** 2 + rot_omega * (sg(e_aux_start) - e_aux_jump) ** 2
        aux_loss = compute_aux_head_loss(v_aux_start, traj_batch.aux_targets, c_mask, aux_coef=aux_coef)
    elif variant == "e_aux":
        v_start, e_phi_start = network.apply(full_params, traj_batch.obs, method=network.both)
        v_jump, e_phi_jump = network.apply(full_params, traj_batch.dest_obs, method=network.both)

        e_start = targets_i - v_start
        e_jump = jnp.where(traj_batch.hit_true_terminal, 0.0, traj_batch.dest_targets - v_jump)
        e_phi_jump = jnp.where(traj_batch.hit_true_terminal, 0.0, e_phi_jump)

        inner_diff_sq = (e_start - sg(e_jump)) ** 2 + e_aux_backward_surrogate(e_phi_start, e_phi_jump, v_jump)
        aux_loss = compute_aux_head_loss(
            e_phi_start, traj_batch.aux_targets - sg(v_start), c_mask, aux_coef=aux_coef
        )
    elif variant == "fwd":
        v_start = network.apply(full_params, traj_batch.obs, method=network.value)
        v_jump = network.apply(full_params, traj_batch.dest_obs, method=network.value)

        e_start = targets_i - v_start
        e_jump = jnp.where(traj_batch.hit_true_terminal, 0.0, traj_batch.dest_targets - v_jump)

        inner_diff_sq = (e_start - sg(e_jump)) ** 2
        aux_loss = jnp.asarray(0.0, dtype=jnp.float32)
    elif variant == "naive":
        v_start = network.apply(full_params, traj_batch.obs, method=network.value)
        v_jump = network.apply(full_params, traj_batch.dest_obs, method=network.value)

        e_start = targets_i - v_start
        e_jump = jnp.where(traj_batch.hit_true_terminal, 0.0, traj_batch.dest_targets - v_jump)

        inner_diff_sq = (e_start - e_jump) ** 2
        aux_loss = jnp.asarray(0.0, dtype=jnp.float32)
    else:
        raise ValueError(
            f"Unrecognized E_VARIANT '{config['E_VARIANT']}'. Expected one of ('aux', 'e_aux', 'fwd', 'naive')."
        )

    is_invalid = traj_batch.hit_timeout | traj_batch.hit_horizon
    diff_sq = jnp.where(
        traj_batch.hit_true_terminal | is_invalid,
        e_start ** 2,
        inner_diff_sq,
    )

    tilde_gamma = (gamma * (1.0 - lmbda)) / max(1.0 - gl, 1e-8)
    magnitude_weight = 0.5 * (1.0 - gamma) / max(1.0 - gl, 1e-8)
    dirichlet_weight = 0.25 * tilde_gamma

    n_crit = jnp.maximum(jnp.sum(c_mask), 1.0)
    magnitude_loss = magnitude_weight * (jnp.sum((e_start ** 2) * c_mask) / n_crit)
    dirichlet_loss = dirichlet_weight * (jnp.sum(diff_sq * c_mask) / n_crit)
    start_loss = jnp.sum(traj_batch.start_weight * (e_start ** 2) * c_mask) / n_crit

    value_loss = magnitude_loss + dirichlet_loss + start_loss
    total_loss = value_loss + aux_loss
    scaled_loss = vf_coef * total_loss

    aux_metrics = {
        "val_loss": total_loss,
        "value_loss": value_loss,
        "magnitude_loss": magnitude_loss,
        "dirichlet_loss": dirichlet_loss,
        "start_loss": start_loss,
        "aux_mc_loss": aux_loss,
        "delta_mag": _masked_mean(jnp.abs(e_start), c_mask),
    }
    return scaled_loss, aux_metrics


def _one_step_e_basic_critic_loss_fn(
    critic_params,
    actor_params,
    network,
    traj_batch,
    targets,
    config,
    weight_mc: float,
    weight_dir: float,
):
    """Shared 1-sample E(0) / BSMC critic loss without v_aux, masked by (~is_dummy)."""
    full_params = {"params": {**actor_params, **critic_params}}
    sg = jax.lax.stop_gradient
    v_i = network.apply(full_params, traj_batch.obs, method=network.value)
    v_j = network.apply(full_params, traj_batch.next_obs, method=network.value)

    valid = (~traj_batch.is_dummy).astype(jnp.float32)
    targets_i = targets if targets is not None else traj_batch.targets
    targets_j = traj_batch.next_targets
    is_timeout = traj_batch.is_timeout
    true_terminal = traj_batch.done & ~is_timeout

    gamma = float(config["GAMMA"])
    variant = config["E_VARIANT"].lower()
    vf_coef = float(config["VF_COEF"])

    e_i = targets_i - v_i
    e_j = jnp.where(true_terminal, 0.0, targets_j - v_j)

    if variant == "fwd":
        inner_diff_sq = (e_i - sg(e_j)) ** 2
    elif variant in ("naive", "aux"):
        inner_diff_sq = (e_i - e_j) ** 2
    else:
        raise ValueError(
            f"Unrecognized E_VARIANT '{config['E_VARIANT']}'. Expected one of ('aux', 'e_aux', 'fwd', 'naive')."
        )

    start_weight = weight_dir
    magnitude_loss = weight_mc * _masked_mean(e_i ** 2, valid)
    diff_sq = jnp.where(true_terminal | is_timeout, e_i ** 2, inner_diff_sq)
    laplacian_loss = weight_dir * _masked_mean(diff_sq, valid)
    start_anchor_loss = start_weight * _masked_mean(
        jnp.where(traj_batch.last_done, e_i ** 2, 0.0), valid
    )

    value_loss = magnitude_loss + laplacian_loss + start_anchor_loss
    scaled_loss = vf_coef * value_loss

    aux_info = {
        "val_loss": value_loss,
        "magnitude_loss": magnitude_loss,
        "dirichlet_loss": laplacian_loss,
        "start_anchor_loss": start_anchor_loss,
        "delta_mag": _masked_mean(jnp.abs(e_i), valid),
    }
    return scaled_loss, aux_info


def _one_step_e_critic_loss_fn(
    critic_params,
    actor_params,
    network,
    traj_batch,
    targets,
    config,
    weight_mc: float,
    weight_dir: float,
):
    """Shared online 1-step E(0) / BSMC critic loss with surgical v_aux and (~is_dummy) masking."""
    variant = config["E_VARIANT"].lower()
    if variant in ("naive", "fwd"):
        return _one_step_e_basic_critic_loss_fn(
            critic_params, actor_params, network, traj_batch, targets, config, weight_mc, weight_dir
        )
    elif variant not in ("aux", "e_aux"):
        raise ValueError(
            f"Unrecognized E_VARIANT '{config['E_VARIANT']}'. Expected one of ('aux', 'e_aux', 'fwd', 'naive')."
        )

    full_params = {"params": {**actor_params, **critic_params}}
    sg = jax.lax.stop_gradient

    v_i, aux_head_i = network.apply(full_params, traj_batch.obs, method=network.both)
    v_j, aux_head_j = network.apply(full_params, traj_batch.next_obs, method=network.both)

    valid = (~traj_batch.is_dummy).astype(jnp.float32)
    targets_i = targets if targets is not None else traj_batch.targets
    targets_j = traj_batch.next_targets
    aux_targets = traj_batch.aux_targets
    is_timeout = traj_batch.is_timeout
    true_terminal = traj_batch.done & ~is_timeout
    last_done = traj_batch.last_done

    gamma = float(config["GAMMA"])
    aux_coef = float(config["AUX_VF_COEF"])
    vf_coef = float(config["VF_COEF"])

    e_i = targets_i - v_i
    e_j = jnp.where(true_terminal, 0.0, targets_j - v_j)

    if variant == "aux":
        aux_mc_loss = compute_aux_head_loss(aux_head_i, aux_targets, valid, aux_coef=aux_coef)
        e_tilde_i = sg(aux_head_i) - v_i
        e_tilde_j = jnp.where(true_terminal, 0.0, sg(aux_head_j) - v_j)
        backward_sq = (sg(e_tilde_i) - e_tilde_j) ** 2
    else:
        aux_mc_loss = compute_aux_head_loss(aux_head_i, aux_targets - sg(v_i), valid, aux_coef=aux_coef)
        e_phi_j = jnp.where(true_terminal, 0.0, aux_head_j)
        backward_sq = e_aux_backward_surrogate(aux_head_i, e_phi_j, v_j)

    start_weight = weight_dir
    magnitude_loss = weight_mc * _masked_mean(e_i ** 2, valid)

    branch_v_i = (e_i - sg(e_j)) ** 2
    branch_v_j = jnp.where(true_terminal, 0.0, backward_sq)
    rot_omega = float(config["ROT_OMEGA"])
    diff_sq = jnp.where(
        true_terminal | is_timeout,
        e_i ** 2,
        branch_v_i + rot_omega * branch_v_j,
    )
    laplacian_loss = weight_dir * _masked_mean(diff_sq, valid)
    start_anchor_loss = start_weight * _masked_mean(jnp.where(last_done, e_i ** 2, 0.0), valid)

    value_loss = magnitude_loss + laplacian_loss + start_anchor_loss + aux_mc_loss
    scaled_loss = vf_coef * value_loss

    aux_info = {
        "val_loss": value_loss,
        "magnitude_loss": magnitude_loss,
        "dirichlet_loss": laplacian_loss,
        "start_anchor_loss": start_anchor_loss,
        "aux_loss": aux_mc_loss,
        "delta_mag": _masked_mean(jnp.abs(e_i), valid),
    }
    return scaled_loss, aux_info


def e_0_basic_critic_loss_fn(critic_params, actor_params, network, traj_batch, targets, config):
    """1-sample E(0) critic loss without v_aux."""
    gamma = float(config["GAMMA"])
    return _one_step_e_basic_critic_loss_fn(
        critic_params, actor_params, network, traj_batch, targets, config,
        weight_mc=0.5 * (1.0 - gamma), weight_dir=0.25 * gamma,
    )


def e_0_critic_loss_fn(critic_params, actor_params, network, traj_batch, targets, config):
    """Online surgical auxiliary E(0) critic loss matching E(lambda=0)."""
    gamma = float(config["GAMMA"])
    return _one_step_e_critic_loss_fn(
        critic_params, actor_params, network, traj_batch, targets, config,
        weight_mc=0.5 * (1.0 - gamma), weight_dir=0.25 * gamma,
    )


def bsmc_critic_loss_fn(critic_params, actor_params, network, traj_batch, targets, config):
    """1-step Bellman-Smoothed Monte Carlo (BSMC) critic loss with surgical v_aux."""
    gamma = float(config["GAMMA"])
    bsmc_lambda = float(config["BSMC_LAMBDA"])
    denom = max(1.0 - gamma * bsmc_lambda, 1e-8)
    weight_mc = 0.5 * (1.0 - gamma) / denom
    weight_dir = 0.25 * (gamma * (1.0 - bsmc_lambda)) / denom
    return _one_step_e_critic_loss_fn(
        critic_params, actor_params, network, traj_batch, targets, config,
        weight_mc=weight_mc, weight_dir=weight_dir,
    )


CRITIC_LOSS_FNS_SPLIT = {
    "fitted": ppo_critic_loss_fn,
    "ppo": ppo_critic_loss_fn,
    "td_lambda": ppo_critic_loss_fn,
    "sampled_td_lambda": ppo_critic_loss_fn,
    "fitted_td0": ppo_critic_loss_fn,
    "mc": mc_critic_loss_fn,
    "sampled_mc": mc_critic_loss_fn,
    "td_0": td_0_critic_loss_fn,
    "td": td_0_critic_loss_fn,
    "td0": td_0_critic_loss_fn,
    "online_td0": td_0_critic_loss_fn,
    "semi_gradient_td0": td_0_critic_loss_fn,
    "e_0": e_0_critic_loss_fn,
    "e0": e_0_critic_loss_fn,
    "e": e_0_critic_loss_fn,
    "e_0_v_aux": e_0_critic_loss_fn,
    "e_0_basic": e_0_basic_critic_loss_fn,
    "e_basic": e_0_basic_critic_loss_fn,
    "e_0_biased": e_0_basic_critic_loss_fn,
    "e_biased": e_0_basic_critic_loss_fn,
    "bsmc": bsmc_critic_loss_fn,
    "bsmc_v_aux": bsmc_critic_loss_fn,
    "e_lambda": e_lambda_geometric_critic_loss_fn,
    "elambda": e_lambda_geometric_critic_loss_fn,
    "e_lambda_v_aux": e_lambda_geometric_critic_loss_fn,
    "e_geometric": e_lambda_geometric_critic_loss_fn,
}


def get_critic_loss_fn(critic_type: str, split: bool = True):
    if not split:
        raise ValueError("atari_critics only supports split=True (DualTrainState).")
    key = critic_type.lower()
    if key not in CRITIC_LOSS_FNS_SPLIT:
        raise ValueError(
            f"Unsupported CRITIC_TYPE '{critic_type}'. Supported: {sorted(CRITIC_LOSS_FNS_SPLIT.keys())}"
        )
    return CRITIC_LOSS_FNS_SPLIT[key]
