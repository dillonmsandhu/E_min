#!/usr/bin/env python3
"""
scripts/gymnax/sweep_minatar_pqn/sweep_minatar_pqn.py

Standardized Gymnax MinAtar PQN sweep comparing:
  - pqn            : Original PQN (off-policy Q(λ))
  - sarsa_lambda   : On-policy Expected SARSA(λ)
  - e_0_v_aux      : 1-step Dirichlet E(0) (v_aux)
  - e_0_dir_marg   : 1-step Dirichlet-Marginalized E(0) (exact Q x pi marginalization, no v_aux)
  - e_lambda_v_aux : Geometric-jump Dirichlet E(λ) (v_aux)
"""

from __future__ import annotations

import argparse
import copy
import os
import sys

_script_dir = os.path.dirname(os.path.abspath(__file__))
_repo_root = os.path.abspath(os.path.join(_script_dir, "../../.."))
_scripts_dir = os.path.abspath(os.path.join(_script_dir, "../.."))

sys.path = [_repo_root, _scripts_dir, _script_dir] + [
    p for p in sys.path
    if not (os.path.exists(os.path.join(p, "fixed_policy")) or (p == "" and os.path.exists(os.path.join(os.getcwd(), "fixed_policy"))))
]

from gymnax_rl.algos.pqn import make_train as make_pqn_train
from gymnax_rl.core.pqn_config import config as pqn_base_config
from scripts.gymnax.sweep_v_ppo.sweep_v_ppo import get_env_default_timesteps
from scripts.sweep_standard_runner import run_standardized_sweep

METHOD_KEYS = [
    "pqn",
    "sarsa_lambda",
    "e_0_v_aux",
    "e_0_dir_marg",
    "e_lambda_v_aux",
]
SUITE_TITLE = "Gymnax MinAtar PQN"
REFERENCE_METHOD = "pqn"

DEFAULT_ENVS = [
    "Asterix-MinAtar",
    "Breakout-MinAtar",
    "Freeway-MinAtar",
    "SpaceInvaders-MinAtar",
]


def build_base_config(
    env_name: str,
    optimizer: str,
    num_envs: int,
    num_steps: int,
    minibatch_size: int,
    eps_start: float,
    eps_finish: float,
    eps_decay: float,
    aux_vf_coef: float,
) -> dict:
    cfg = copy.deepcopy(pqn_base_config)
    cfg["ENV_NAME"] = env_name
    cfg["OPTIMIZER"] = str(optimizer)
    cfg["NUM_ENVS"] = int(num_envs)
    cfg["NUM_STEPS"] = int(num_steps)
    cfg["MINIBATCH_SIZE"] = int(minibatch_size)
    cfg["EPS_START"] = float(eps_start)
    cfg["EPS_FINISH"] = float(eps_finish)
    cfg["EPS_DECAY"] = float(eps_decay)
    cfg["AUX_VF_COEF"] = float(aux_vf_coef)
    return cfg


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Standardized Gymnax MinAtar PQN Sweep")
    p.add_argument("--envs", nargs="+", default=DEFAULT_ENVS)
    p.add_argument("--critic_lrs", nargs="+", type=float, default=[1e-4, 2.5e-4, 1e-3])
    p.add_argument("--critic_epochs", nargs="+", type=int, default=[2, 4])
    p.add_argument("--lambdas", nargs="+", type=float, default=[0.4, 0.65, 0.8])
    p.add_argument("--default_critic_lr", type=float, default=2.5e-4)
    p.add_argument("--default_critic_epochs", type=int, default=4)
    p.add_argument("--default_lambda", type=float, default=0.65)
    p.add_argument("--optimizer", type=str, default="radam", choices=["radam", "adamw", "adam"])
    p.add_argument("--num_envs", type=int, default=128)
    p.add_argument("--num_steps", type=int, default=32)
    p.add_argument("--minibatch_size", type=int, default=128)
    p.add_argument("--eps_start", type=float, default=1.0)
    p.add_argument("--eps_finish", type=float, default=0.0)
    p.add_argument("--eps_decay", type=float, default=0.2)
    p.add_argument("--aux_vf_coef", type=float, default=1.0)
    p.add_argument("--total_timesteps", type=int, default=None)
    p.add_argument("--n_seeds", type=int, default=3)
    p.add_argument("--master_seed", type=int, default=42)
    p.add_argument("--metric_key", type=str, default="returned_episode_returns")
    p.add_argument("--out_dir", type=str, default="results/gymnax/sweep_minatar_pqn")
    p.add_argument("--load_existing", type=str, default=None)
    p.add_argument("--all_pairs", action="store_true")
    p.add_argument("--no_plots", action="store_true")
    return p


def run_sweep(args) -> dict:
    return run_standardized_sweep(
        envs=args.envs,
        method_keys=METHOD_KEYS,
        make_train_fn=make_pqn_train,
        build_base_config_fn=lambda env: build_base_config(
            env_name=env,
            optimizer=args.optimizer,
            num_envs=args.num_envs,
            num_steps=args.num_steps,
            minibatch_size=args.minibatch_size,
            eps_start=args.eps_start,
            eps_finish=args.eps_finish,
            eps_decay=args.eps_decay,
            aux_vf_coef=args.aux_vf_coef,
        ),
        get_timesteps_fn=lambda env: get_env_default_timesteps(env, args.total_timesteps),
        is_brax=False,
        is_v_ppo=False,
        suite_title=SUITE_TITLE,
        reference_method=REFERENCE_METHOD,
        out_dir=args.out_dir,
        n_seeds=args.n_seeds,
        master_seed=args.master_seed,
        critic_lrs=args.critic_lrs,
        critic_epochs_list=args.critic_epochs,
        lambdas=args.lambdas,
        default_critic_lr=args.default_critic_lr,
        default_critic_epochs=args.default_critic_epochs,
        default_lambda=args.default_lambda,
        metric_key=args.metric_key,
        load_existing=args.load_existing,
        generate_plots=not args.no_plots,
        all_pairs=args.all_pairs,
    )


def main():
    args = build_arg_parser().parse_args()
    run_sweep(args)


if __name__ == "__main__":
    main()
