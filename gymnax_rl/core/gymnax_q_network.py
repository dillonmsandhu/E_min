# gymnax_q_network.py
# Q-function Actor-Critic networks for:
# 1. Discrete action spaces (Q-PPO) with analytical marginalization: V(s) = sum_{a in A} pi(a | s) * Q(s, a)
# 2. Continuous action spaces (On-Policy DDPG) with deterministic actor mu(s) and state-action critic Q(s, a):
#    V(s) = Q(s, mu(s))
from __future__ import annotations
import jax
import jax.numpy as jnp
from flax import linen as nn
from flax.training.train_state import TrainState
from flax.linen.initializers import orthogonal, constant
import optax
import distrax
from typing import NamedTuple, Any
from gymnax.environments import spaces

from gymnax_rl.core.gymnax_network import (
    MLP,
    PQN_CNN,
    PolicyHead,
    DualTrainState,
    initialize_split_flax_train_state,
    make_warmup_linear_schedule,
    uses_aux_network,
)
from gymnax_rl.algos.sac import ContinuousQ


class DiscretePolicyHead(nn.Module):
    action_dim: int

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> distrax.Categorical:
        x = nn.relu(x)
        logits = nn.Dense(self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(x)
        return distrax.Categorical(logits=logits)


class MLP_Q_AC(nn.Module):
    """
    Discrete Actor-Critic architecture outputting Q(s, ·) in R^{|A|} and pi(· | s).
    Marginalized state value V(s) is computed analytically:
        V(s) = sum_{a} pi(a | s) * Q(s, a)
    """
    action_dim: int
    final_hidden_dim: int
    norm_type: str = "none"
    has_v_aux: bool = False

    def setup(self):
        self.actor_mlp = MLP(norm_type=self.norm_type, final_hidden_dim=self.final_hidden_dim)
        self.critic_mlp = MLP(norm_type=self.norm_type, final_hidden_dim=self.final_hidden_dim)
        self.actor_head = DiscretePolicyHead(self.action_dim)
        self.q_head = nn.Dense(self.action_dim, kernel_init=orthogonal(1.0), bias_init=constant(0.0))
        if self.has_v_aux:
            self.v_aux_mlp = MLP(norm_type=self.norm_type, final_hidden_dim=self.final_hidden_dim)
            self.v_aux_head = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))

    def __call__(self, x: jnp.ndarray):
        """Returns (pi, V(s), Q(s, ·)) where V(s) is marginalized value."""
        pi = self.policy(x)
        q = self.q_values(x)
        v = jnp.sum(pi.probs * q, axis=-1)
        if self.has_v_aux:
            _ = self.v_aux(x)
        return pi, v, q

    def policy(self, x: jnp.ndarray):
        phi_a = self.actor_mlp(x)
        return self.actor_head(phi_a)

    def q_values(self, x: jnp.ndarray):
        phi_c = self.critic_mlp(x)
        return self.q_head(phi_c)

    def v_aux(self, x: jnp.ndarray):
        if not self.has_v_aux:
            raise ValueError("v_aux called on MLP_Q_AC with has_v_aux=False.")
        phi_aux = self.v_aux_mlp(x)
        v = nn.relu(phi_aux)
        v = self.v_aux_head(v)
        return jnp.squeeze(v, axis=-1)

    def value(self, x: jnp.ndarray):
        """Analytical marginalization: V(s) = E_{a ~ pi}[Q(s, a)] = sum_a pi(a|s) Q(s, a)."""
        pi = self.policy(x)
        q = self.q_values(x)
        return jnp.sum(pi.probs * q, axis=-1)


class PQN_Q_AC(nn.Module):
    """CNN-based Q Actor-Critic for visual/grid observations (MinAtar)."""
    action_dim: int
    final_hidden_dim: int
    norm_type: str = "none"
    has_v_aux: bool = False

    def setup(self):
        from gymnax_rl.core.gymnax_network import PQN_CNN
        self.actor_cnn = PQN_CNN(norm_type=self.norm_type, final_hidden_dim=self.final_hidden_dim)
        self.critic_cnn = PQN_CNN(norm_type=self.norm_type, final_hidden_dim=self.final_hidden_dim)
        self.actor_head = DiscretePolicyHead(self.action_dim)
        self.q_head = nn.Dense(self.action_dim, kernel_init=orthogonal(1.0), bias_init=constant(0.0))
        if self.has_v_aux:
            self.v_aux_cnn = PQN_CNN(norm_type=self.norm_type, final_hidden_dim=self.final_hidden_dim)
            self.v_aux_head = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))

    def __call__(self, x: jnp.ndarray):
        pi = self.policy(x)
        q = self.q_values(x)
        v = jnp.sum(pi.probs * q, axis=-1)
        if self.has_v_aux:
            _ = self.v_aux(x)
        return pi, v, q

    def policy(self, x: jnp.ndarray):
        phi_a = self.actor_cnn(x)
        return self.actor_head(phi_a)

    def q_values(self, x: jnp.ndarray):
        phi_c = self.critic_cnn(x)
        return self.q_head(phi_c)

    def v_aux(self, x: jnp.ndarray):
        if not self.has_v_aux:
            raise ValueError("v_aux called on PQN_Q_AC with has_v_aux=False.")
        phi_aux = self.v_aux_cnn(x)
        v = nn.relu(phi_aux)
        v = self.v_aux_head(v)
        return jnp.squeeze(v, axis=-1)

    def value(self, x: jnp.ndarray):
        pi = self.policy(x)
        q = self.q_values(x)
        return jnp.sum(pi.probs * q, axis=-1)


# ==============================================================================
# Continuous On-Policy DDPG Networks (Deterministic Actor mu(s) + Critic Q(s, a))
# ==============================================================================

class ContinuousDDPGNetwork(nn.Module):
    """
    Continuous DDPG Actor-Critic network:
      - Actor: Deterministic policy mu(s) bounded to [action_low, action_high] via tanh.
               During rollout, policy(s) wraps mu(s) in N(mu(s), exploration_noise^2 I).
      - Critic: State-action value network Q(s, a) taking concatenated [s, a] as input.
      - Expected Value: V(s) = Q(s, mu(s)).
    """
    action_dim: int
    final_hidden_dim: int
    norm_type: str = "none"
    action_low: Any = -1.0
    action_high: Any = 1.0
    exploration_noise: float = 0.1

    def setup(self):
        self.actor_mlp = MLP(norm_type=self.norm_type, final_hidden_dim=self.final_hidden_dim)
        self.actor_head = nn.Dense(self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0))
        self.critic_mlp = MLP(norm_type=self.norm_type, final_hidden_dim=self.final_hidden_dim)
        self.q_head = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))

    def actor(self, x: jnp.ndarray) -> jnp.ndarray:
        """Deterministic target policy action mu(s) in [action_low, action_high]."""
        phi_a = self.actor_mlp(x)
        raw = self.actor_head(phi_a)
        if x.ndim == 1:
            raw = raw.squeeze(0)
        low = jnp.asarray(self.action_low, dtype=raw.dtype)
        high = jnp.asarray(self.action_high, dtype=raw.dtype)
        mid = 0.5 * (low + high)
        half_range = 0.5 * (high - low)
        return mid + half_range * jnp.tanh(raw)

    def policy(self, x: jnp.ndarray) -> distrax.MultivariateNormalDiag:
        """Exploration policy distribution N(mu(s), sigma_expl^2 I) for on-policy rollouts."""
        mu = self.actor(x)
        scale = jnp.full_like(mu, self.exploration_noise)
        return distrax.MultivariateNormalDiag(loc=mu, scale_diag=scale)

    def q_value(self, x: jnp.ndarray, a: jnp.ndarray) -> jnp.ndarray:
        """Evaluates scalar state-action value Q(s, a)."""
        if a.ndim == x.ndim - 1:
            a = a[..., None]
        sa = jnp.concatenate([x, a], axis=-1)
        phi_c = self.critic_mlp(sa)
        out = self.q_head(phi_c).squeeze(-1)
        if x.ndim == 1:
            out = out.squeeze(0)
        return out

    def value(self, x: jnp.ndarray) -> jnp.ndarray:
        """Target policy state value V(s) = Q(s, mu(s))."""
        mu = self.actor(x)
        return self.q_value(x, mu)

    def __call__(self, x: jnp.ndarray):
        """Returns (pi, V(s)) where V(s) = Q(s, mu(s))."""
        mu = self.actor(x)
        pi = distrax.MultivariateNormalDiag(loc=mu, scale_diag=jnp.full_like(mu, self.exploration_noise))
        v = self.q_value(x, mu)
        return pi, v


class ContinuousDDPGDualCritic(nn.Module):
    """
    Continuous DDPG Actor-Critic with dual critic heads (Q and Q_aux) for surgical E(0) and E(lambda).
    Supports shared or independent critic torsos taking [s, a] as input.
    """
    action_dim: int
    final_hidden_dim: int
    norm_type: str = "none"
    action_low: Any = -1.0
    action_high: Any = 1.0
    exploration_noise: float = 0.1
    shared_torso: bool = False

    def setup(self):
        self.actor_mlp = MLP(norm_type=self.norm_type, final_hidden_dim=self.final_hidden_dim)
        self.actor_head = nn.Dense(self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0))
        self.critic_mlp = MLP(norm_type=self.norm_type, final_hidden_dim=self.final_hidden_dim)
        self.q_head = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))
        if not self.shared_torso:
            self.aux_mlp = MLP(norm_type=self.norm_type, final_hidden_dim=self.final_hidden_dim)
        self.aux_head = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))

    def actor(self, x: jnp.ndarray) -> jnp.ndarray:
        phi_a = self.actor_mlp(x)
        raw = self.actor_head(phi_a)
        if x.ndim == 1:
            raw = raw.squeeze(0)
        low = jnp.asarray(self.action_low, dtype=raw.dtype)
        high = jnp.asarray(self.action_high, dtype=raw.dtype)
        mid = 0.5 * (low + high)
        half_range = 0.5 * (high - low)
        return mid + half_range * jnp.tanh(raw)

    def policy(self, x: jnp.ndarray) -> distrax.MultivariateNormalDiag:
        mu = self.actor(x)
        scale = jnp.full_like(mu, self.exploration_noise)
        return distrax.MultivariateNormalDiag(loc=mu, scale_diag=scale)

    def both_q(self, x: jnp.ndarray, a: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Returns (Q(s, a), Q_aux(s, a))."""
        if a.ndim == x.ndim - 1:
            a = a[..., None]
        sa = jnp.concatenate([x, a], axis=-1)
        phi_c = self.critic_mlp(sa)
        q = self.q_head(phi_c).squeeze(-1)
        phi_aux = phi_c if self.shared_torso else self.aux_mlp(sa)
        q_aux = self.aux_head(phi_aux).squeeze(-1)
        if x.ndim == 1:
            q = q.squeeze(0)
            q_aux = q_aux.squeeze(0)
        return q, q_aux

    def q_value(self, x: jnp.ndarray, a: jnp.ndarray) -> jnp.ndarray:
        q, _ = self.both_q(x, a)
        return q

    def q_aux(self, x: jnp.ndarray, a: jnp.ndarray) -> jnp.ndarray:
        _, q_aux = self.both_q(x, a)
        return q_aux

    def both(self, x: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Returns (V(s), V_aux(s)) = (Q(s, mu(s)), Q_aux(s, mu(s)))."""
        mu = self.actor(x)
        return self.both_q(x, mu)

    def value(self, x: jnp.ndarray) -> jnp.ndarray:
        v, _ = self.both(x)
        return v

    def v_aux(self, x: jnp.ndarray) -> jnp.ndarray:
        _, v_aux = self.both(x)
        return v_aux

    def __call__(self, x: jnp.ndarray):
        mu = self.actor(x)
        pi = distrax.MultivariateNormalDiag(loc=mu, scale_diag=jnp.full_like(mu, self.exploration_noise))
        v, _ = self.both_q(x, mu)
        return pi, v


class ContinuousMLP_Q_AC(nn.Module):
    """
    Continuous Actor-Critic architecture for Q-PPO:
      - Actor: Stochastic Gaussian policy pi(. | s) via PolicyHead(is_continuous=True)
      - Critic: State-action Q(s, a) reusing sac.ContinuousQ (or LayerNorm MLP)
    """
    action_dim: int
    final_hidden_dim: int
    norm_type: str = "none"
    action_low: Any = -1.0
    action_high: Any = 1.0
    has_v_aux: bool = False

    def setup(self):
        self.actor_mlp = MLP(norm_type=self.norm_type, final_hidden_dim=self.final_hidden_dim)
        self.actor_head = PolicyHead(self.action_dim, is_continuous=True)
        if self.norm_type == "none":
            self.critic_q = ContinuousQ(hidden_dims=(64, self.final_hidden_dim))
        else:
            self.critic_mlp = MLP(norm_type=self.norm_type, final_hidden_dim=self.final_hidden_dim)
            self.q_head = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))
        if self.has_v_aux:
            self.v_aux_mlp = MLP(norm_type=self.norm_type, final_hidden_dim=self.final_hidden_dim)
            self.v_aux_head = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))

    def policy(self, x: jnp.ndarray):
        phi_a = self.actor_mlp(x)
        return self.actor_head(phi_a)

    def q_value(self, x: jnp.ndarray, a: jnp.ndarray) -> jnp.ndarray:
        a = a.reshape(x.shape[:-1] + (-1,))
        low = jnp.asarray(self.action_low, dtype=a.dtype)
        high = jnp.asarray(self.action_high, dtype=a.dtype)
        a_clipped = jnp.clip(a, low, high)
        if self.norm_type == "none":
            return self.critic_q(x, a_clipped)
        sa = jnp.concatenate([x, a_clipped], axis=-1)
        phi_c = self.critic_mlp(sa)
        q = self.q_head(phi_c).squeeze(-1)
        if x.ndim == 1:
            q = q.squeeze(0)
        return q

    def v_aux(self, x: jnp.ndarray) -> jnp.ndarray:
        if not self.has_v_aux:
            raise ValueError("v_aux called on ContinuousMLP_Q_AC with has_v_aux=False.")
        phi_aux = self.v_aux_mlp(x)
        v = nn.relu(phi_aux)
        v = self.v_aux_head(v).squeeze(-1)
        if x.ndim == 1:
            v = v.squeeze(0)
        return v

    def value(self, x: jnp.ndarray) -> jnp.ndarray:
        """Deterministic-mean Q(s, mu(s)) for start-state / runtime metric logging."""
        pi = self.policy(x)
        loc = pi.loc[0] if x.ndim == 1 else pi.loc
        return self.q_value(x, loc)

    def __call__(self, x: jnp.ndarray):
        pi = self.policy(x)
        loc = pi.loc[0] if x.ndim == 1 else pi.loc
        v = self.q_value(x, loc)
        if self.has_v_aux:
            _ = self.v_aux(x)
        return pi, v


def initialize_q_actor_critic(rng, obs_shape, env, env_params, config):
    """Initializes Q-Actor-Critic for Discrete or Continuous Box action spaces (Q-PPO)."""
    import numpy as np
    with jax.ensure_compile_time_eval():
        act_space = env.action_space(env_params)

    k = config["k"]
    layer_norm = config["LAYER_NORM"]
    norm_type = "layer_norm" if layer_norm else "none"
    use_mlp = len(obs_shape) < 3
    has_v_aux = uses_aux_network(config)

    if isinstance(act_space, spaces.Discrete):
        action_dim = act_space.n
        if use_mlp:
            model = MLP_Q_AC(action_dim=action_dim, final_hidden_dim=k, norm_type=norm_type, has_v_aux=has_v_aux)
        else:
            model = PQN_Q_AC(action_dim=action_dim, final_hidden_dim=k, norm_type=norm_type, has_v_aux=has_v_aux)
    elif isinstance(act_space, spaces.Box):
        if not use_mlp:
            raise ValueError(f"Continuous Q-PPO supports vector observations only, got obs_shape={obs_shape}")
        with jax.ensure_compile_time_eval():
            action_dim = int(np.prod(act_space.shape)) if len(act_space.shape) > 0 else 1
            action_low = tuple(float(v) for v in np.broadcast_to(np.asarray(act_space.low), (action_dim,)).reshape(-1))
            action_high = tuple(float(v) for v in np.broadcast_to(np.asarray(act_space.high), (action_dim,)).reshape(-1))
        model = ContinuousMLP_Q_AC(
            action_dim=action_dim,
            final_hidden_dim=k,
            norm_type=norm_type,
            action_low=action_low,
            action_high=action_high,
            has_v_aux=has_v_aux,
        )
    else:
        raise ValueError(f"Q-PPO requires Discrete or Box action space, got {type(act_space)}")

    rng, init_rng = jax.random.split(rng)
    params = model.init(init_rng, jnp.zeros(obs_shape))
    return model, params


def initialize_ddpg_network(rng, obs_shape, env, env_params, config):
    """Initializes Continuous On-Policy DDPG network for Box action spaces."""
    import numpy as np
    with jax.ensure_compile_time_eval():
        act_space = env.action_space(env_params)
        if not isinstance(act_space, spaces.Box):
            raise ValueError(f"DDPG requires continuous Box action space, got {type(act_space)}")

        action_dim = act_space.shape[0] if len(act_space.shape) > 0 else 1
        action_low = tuple(float(v) for v in np.asarray(act_space.low).reshape(-1))
        action_high = tuple(float(v) for v in np.asarray(act_space.high).reshape(-1))

    k = config["k"]
    layer_norm = config["LAYER_NORM"]
    norm_type = "layer_norm" if layer_norm else "none"
    exploration_noise = config["EXPLORATION_NOISE"]
    uses_aux = uses_aux_network(config)
    shared_torso = config["SHARED_TORSO"]

    if uses_aux:
        model = ContinuousDDPGDualCritic(
            action_dim=action_dim,
            final_hidden_dim=k,
            norm_type=norm_type,
            action_low=action_low,
            action_high=action_high,
            exploration_noise=exploration_noise,
            shared_torso=shared_torso,
        )
    else:
        model = ContinuousDDPGNetwork(
            action_dim=action_dim,
            final_hidden_dim=k,
            norm_type=norm_type,
            action_low=action_low,
            action_high=action_high,
            exploration_noise=exploration_noise,
        )

    rng, init_rng = jax.random.split(rng)
    params = model.init(init_rng, jnp.zeros(obs_shape))
    return model, params


# ==============================================================================
# Pure Q-Networks for PQN (Discrete Action Spaces, No Actor)
# ==============================================================================

class MLP_QNet(nn.Module):
    """Pure Q-network (MLP) for discrete vector environments (e.g., CartPole) with optional v_aux."""
    action_dim: int
    final_hidden_dim: int
    norm_type: str = "layer_norm"
    has_v_aux: bool = False
    hidden_dim: int = 128

    def setup(self):
        self.critic_mlp = MLP(
            norm_type=self.norm_type,
            final_hidden_dim=self.final_hidden_dim,
            hidden_dim=self.hidden_dim,
        )
        self.q_head = nn.Dense(self.action_dim, kernel_init=orthogonal(1.0), bias_init=constant(0.0))
        if self.has_v_aux:
            self.v_aux_mlp = MLP(
                norm_type=self.norm_type,
                final_hidden_dim=self.final_hidden_dim,
                hidden_dim=self.hidden_dim,
            )
            self.v_aux_head = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        q = self.q_values(x)
        if self.has_v_aux:
            _ = self.v_aux(x)
        return q

    def q_values(self, x: jnp.ndarray) -> jnp.ndarray:
        phi = self.critic_mlp(x)
        q = self.q_head(phi)
        if x.ndim == 1:
            q = q.squeeze(0)
        return q

    def v_aux(self, x: jnp.ndarray) -> jnp.ndarray:
        if not self.has_v_aux:
            raise ValueError("v_aux called on MLP_QNet with has_v_aux=False.")
        phi_aux = self.v_aux_mlp(x)
        v = self.v_aux_head(phi_aux).squeeze(-1)
        if x.ndim == 1:
            v = v.squeeze(0)
        return v

    def value(self, x: jnp.ndarray) -> jnp.ndarray:
        return jnp.max(self.q_values(x), axis=-1)


class PQN_QNet(nn.Module):
    """Pure Q-network (PQN CNN) for visual/grid discrete environments (MinAtar) with optional v_aux."""
    action_dim: int
    final_hidden_dim: int
    norm_type: str = "layer_norm"
    has_v_aux: bool = False
    use_avg_pool: bool = False

    def setup(self):
        self.critic_cnn = PQN_CNN(
            norm_type=self.norm_type,
            final_hidden_dim=self.final_hidden_dim,
            use_avg_pool=self.use_avg_pool,
        )
        self.q_head = nn.Dense(self.action_dim, kernel_init=orthogonal(1.0), bias_init=constant(0.0))
        if self.has_v_aux:
            self.v_aux_cnn = PQN_CNN(
                norm_type=self.norm_type,
                final_hidden_dim=self.final_hidden_dim,
                use_avg_pool=self.use_avg_pool,
            )
            self.v_aux_head = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        q = self.q_values(x)
        if self.has_v_aux:
            _ = self.v_aux(x)
        return q

    def q_values(self, x: jnp.ndarray) -> jnp.ndarray:
        phi = self.critic_cnn(x)
        return self.q_head(phi)

    def v_aux(self, x: jnp.ndarray) -> jnp.ndarray:
        if not self.has_v_aux:
            raise ValueError("v_aux called on PQN_QNet with has_v_aux=False.")
        phi_aux = self.v_aux_cnn(x)
        return self.v_aux_head(phi_aux).squeeze(-1)

    def value(self, x: jnp.ndarray) -> jnp.ndarray:
        return jnp.max(self.q_values(x), axis=-1)


def initialize_pqn_network(rng, obs_shape, env, env_params, config):
    """Initializes a pure Q-network (MLP_QNet or PQN_QNet) for discrete Gymnax environments."""
    with jax.ensure_compile_time_eval():
        act_space = env.action_space(env_params)
        if not isinstance(act_space, spaces.Discrete):
            raise ValueError(f"PQN requires Discrete action space, got {type(act_space)}")
        action_dim = act_space.n

    k = config["k"]
    norm_type = "layer_norm" if config["LAYER_NORM"] else "none"
    has_v_aux = uses_aux_network(config)
    use_mlp = len(obs_shape) < 3

    if use_mlp:
        model = MLP_QNet(
            action_dim=action_dim,
            final_hidden_dim=k,
            norm_type=norm_type,
            has_v_aux=has_v_aux,
            hidden_dim=config["MLP_HIDDEN_DIM"],
        )
    else:
        model = PQN_QNet(
            action_dim=action_dim,
            final_hidden_dim=k,
            norm_type=norm_type,
            has_v_aux=has_v_aux,
            use_avg_pool=bool(config["CNN_AVG_POOL"]),
        )

    rng, init_rng = jax.random.split(rng)
    params = model.init(init_rng, jnp.zeros(obs_shape))
    return model, params


def _build_pqn_tx(optimizer_name: str, lr_schedule, max_grad_norm: float, weight_decay: float, adam_eps: float):
    opt_key = optimizer_name.lower()
    if opt_key == "radam":
        opt = optax.radam(learning_rate=lr_schedule, eps=adam_eps)
    elif opt_key == "adamw":
        opt = optax.adamw(learning_rate=lr_schedule, weight_decay=weight_decay, eps=adam_eps)
    elif opt_key == "adam":
        opt = optax.adam(learning_rate=lr_schedule, eps=adam_eps)
    else:
        raise ValueError(f"Unrecognized PQN OPTIMIZER '{optimizer_name}'. Expected 'radam', 'adamw', or 'adam'.")
    return optax.chain(optax.clip_by_global_norm(max_grad_norm), opt)


def initialize_pqn_train_state(config, network, params) -> TrainState:
    """
    Initializes TrainState for PQN storing inner critic params (matching DualTrainState.critic.params
    so shared losses in gymnax_q_critics.py work with actor_params={}).
    When uses_aux_network(config) is True, partitions params into 'critic' and 'critic_aux'
    with independent gradient clipping and optimizer states.
    """
    critic_params = params["params"] if "params" in params else params

    batch_size = config["NUM_STEPS"] * config["NUM_ENVS"]
    mb_size = min(batch_size, config["MINIBATCH_SIZE"])
    n_mb = max(1, batch_size // mb_size)
    critic_epochs = config["CRITIC_EPOCHS"]
    total_grad_steps = config["NUM_UPDATES"] * n_mb * critic_epochs

    critic_lr = config["CRITIC_LR"]
    critic_lr_end = config["CRITIC_LR_END"] if config["CRITIC_LR_END"] is not None else critic_lr
    warmup_ratio = config["WARMUP_RATIO"]
    max_grad_norm = config["MAX_GRAD_NORM"]
    weight_decay = config["WEIGHT_DECAY"]
    adam_eps = config["ADAM_EPS"]
    optimizer_name = config["OPTIMIZER"]

    lr_scheduler = make_warmup_linear_schedule(
        init_lr=critic_lr,
        end_lr=critic_lr_end,
        total_steps=total_grad_steps,
        warmup_ratio=warmup_ratio,
    )

    main_tx = _build_pqn_tx(optimizer_name, lr_scheduler, max_grad_norm, weight_decay, adam_eps)

    uses_aux = uses_aux_network(config)
    has_aux_params = any("aux" in k for k in critic_params)
    if uses_aux != has_aux_params:
        raise ValueError(
            f"Config/network mismatch: uses_aux_network(config)={uses_aux}, "
            f"but critic_params keys={list(critic_params.keys())}."
        )

    if uses_aux:
        aux_tx = _build_pqn_tx(optimizer_name, lr_scheduler, max_grad_norm, weight_decay, adam_eps)

        def param_labels(path, val):
            is_aux = any("aux" in getattr(p, "key", "") or "aux" in str(p) for p in path)
            return "critic_aux" if is_aux else "critic"

        tx = optax.multi_transform(
            {"critic": main_tx, "critic_aux": aux_tx},
            jax.tree_util.tree_map_with_path(param_labels, critic_params),
        )
    else:
        tx = main_tx

    return TrainState.create(
        apply_fn=network.apply,
        params=critic_params,
        tx=tx,
    )
