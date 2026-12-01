# Base configuration for Gymnax PQN (Parallelised Q-Network)
# Separate from PPO config; defaults match Gallici et al. (2024) for MinAtar.
config = {
    # Environment & Seeds
    "ENV_NAME": "Breakout-MinAtar",
    "N_SEEDS": 1,
    "SEED": 42,
    "GAMMA": 0.99,
    "NORMALIZE_OBS": False,

    # Network Architecture (PQN CNN with LayerNorm for MinAtar; auto-MLP for 1D obs)
    "NETWORK_TYPE": "cnn",
    "CNN_AVG_POOL": False,
    "k": 128,
    "MLP_HIDDEN_DIM": 128,
    "LAYER_NORM": True,

    # Optimization (PQN paper default: RAdam + linear LR decay to ~0)
    "OPTIMIZER": "radam",      # "radam", "adamw", "adam"
    "CRITIC_LR": 2.5e-4,
    "CRITIC_LR_END": 1e-10,
    "LR_LINEAR_DECAY": True,
    "WARMUP_RATIO": 0.0,
    "MAX_GRAD_NORM": 10.0,
    "WEIGHT_DECAY": 0.0,
    "ADAM_EPS": 1e-5,

    # Rollout & Update Schedule (PQN MinAtar paper default: 128 envs x 32 steps = 4096)
    "NUM_ENVS": 128,
    "NUM_STEPS": 32,
    "TOTAL_TIMESTEPS": 10_000_000,
    "CRITIC_EPOCHS": 4,
    "MINIBATCH_SIZE": 128,  # 4096 / 128 = 32 minibatches

    # Epsilon-Greedy Exploration Schedule (decays all the way to 0.0)
    "EPS_START": 1.0,
    "EPS_FINISH": 0.0,
    "EPS_DECAY": 0.2,          # Fraction of NUM_UPDATES over which eps decays linearly to EPS_FINISH

    # Critic & E-Minimization Hyperparameters
    "CRITIC_TYPE": "pqn",      # "pqn", "sarsa_lambda", "e_0_v_aux", "e_0_dir_marg", "e_0_bilinear", "e_lambda_v_aux", ...
    "E_VARIANT": "aux",        # "aux" (uses v_aux), "naive" (for non-aux critics)
    "VALUE_LAMBDA": 0.65,      # Lambda for PQN (Q(lambda)) and Expected SARSA(lambda)
    "RETURN_LAMBDA": 1.0,      # Return target lambda for E variants
    "E_LAMBDA": 0.8,           # Geometric jump lambda for E(lambda)
    "BSMC_LAMBDA": 0.8,        # Lambda for BSMC variants
    "AUX_LAMBDA": 1.0,         # Return target lambda for v_aux
    "AUX_VF_COEF": 1.0,
    "VF_COEF": 1.0,

    # Slurm & Metadata
    "SLURM_JOB_ID": None,
    "SLURM_ARRAY_JOB_ID": None,
    "SLURM_ARRAY_TASK_ID": None,
}
