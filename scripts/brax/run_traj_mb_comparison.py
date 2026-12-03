#!/usr/bin/env python3
"""
scripts/brax/run_traj_mb_comparison.py

Controlled Brax comparison where EVERY algorithm uses IDENTICAL full-trajectory
minibatching (`FORCE_TRAJ_MINIBATCH=True`, shuffling along the env axis via
`shuffle_and_batch_trajectories`) and a single shared λ (default 0.8) for both
actor GAE and critic λ-returns.

Methods compared:
  1. td_lambda      — Semi-gradient TD(λ) (trajectory-shuffled)
  2. tdrc_lambda    — TDRC(λ) (beta=1.0, exact reverse scan, trajectory-shuffled)
  3. tdc_lambda     — TDC(λ)  (beta=0.0, exact reverse scan, trajectory-shuffled)
  4. e_lambda_exact — E(λ) (v_aux, exact forward+reverse scan, trajectory-shuffled)
  5. e_lambda_geom  — E(λ) (v_aux, 1-sample geometric jump, trajectory-shuffled)
                      [pure ablation isolating geometric jump vs. exact scan]

Usage:
  # Run one env (used by SLURM array):
  python scripts/brax/run_traj_mb_comparison.py --env hopper --lam 0.8 --n_seeds 10

  # Consolidate all finished envs into a summary table & CSV:
  python scripts/brax/run_traj_mb_comparison.py --consolidate --lam 0.8
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import pickle
import sys
import time
from typing import Any

import numpy as np

_script_dir = os.path.dirname(os.path.abspath(__file__))
_repo_root = os.path.abspath(os.path.join(_script_dir, "../.."))
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

BRAX_ENVS = [
    "hopper",
    "halfcheetah",
    "walker2d",
    "ant",
    "humanoid",
    "inverted_pendulum",
    "inverted_double_pendulum",
    "pusher",
    "reacher",
    "swimmer",
]

ALL_METHODS = [
    "td_lambda",
    "tdrc_lambda",
    "tdc_lambda",
    "e_lambda_exact",
    "e_lambda_geom",
    "mc",
]


def build_method_config(
    base_cfg: dict[str, Any],
    method: str,
    lam: float,
    critic_lr: float,
    critic_epochs: int,
    max_grad_norm: float,
) -> dict[str, Any]:
    cfg = dict(base_cfg)
    cfg["FORCE_TRAJ_MINIBATCH"] = True
    cfg["GAE_LAMBDA"] = float(lam)
    cfg["ACTOR_GAE_LAMBDA"] = float(lam)
    cfg["CRITIC_LR"] = float(critic_lr)
    cfg["CRITIC_EPOCHS"] = int(critic_epochs)
    cfg["MAX_GRAD_NORM"] = float(max_grad_norm)
    cfg["VF_COEF"] = 0.5
    cfg["AUX_VF_COEF"] = 1.0
    cfg["RETURN_LAMBDA"] = 1.0
    cfg["AUX_LAMBDA"] = 1.0
    cfg["ROT_OMEGA"] = 1.0
    cfg["ENABLE_CONTRACTION_DIAG"] = False

    if method == "td_lambda":
        cfg["CRITIC_TYPE"] = "fitted"
        cfg["VALUE_LAMBDA"] = float(lam)
    elif method == "tdrc_lambda":
        cfg["CRITIC_TYPE"] = "tdrc_lambda"
        cfg["TDRC_LAMBDA"] = float(lam)
        cfg["TDRC_BETA"] = 1.0
    elif method == "tdc_lambda":
        cfg["CRITIC_TYPE"] = "tdc_lambda"
        cfg["TDRC_LAMBDA"] = float(lam)
        cfg["TDRC_BETA"] = 0.0
    elif method == "e_lambda_exact":
        cfg["CRITIC_TYPE"] = "e_lambda_exact"
        cfg["E_LAMBDA"] = float(lam)
        cfg["E_VARIANT"] = "aux"
    elif method == "e_lambda_geom":
        cfg["CRITIC_TYPE"] = "e_lambda"
        cfg["E_LAMBDA"] = float(lam)
        cfg["E_VARIANT"] = "aux"
    elif method == "mc":
        cfg["CRITIC_TYPE"] = "mc"
        cfg["VALUE_LAMBDA"] = 1.0
    else:
        raise ValueError(f"Unknown method '{method}'. Expected one of {ALL_METHODS}")

    return cfg


def run_env(args: argparse.Namespace) -> None:
    import jax
    from scripts.pipeline.suite_registry import get_suite_spec, load_suite_backend, run_candidate_chunked

    spec = get_suite_spec("brax")
    make_train_fn, build_cfg_fn, get_ts_fn = load_suite_backend("brax")

    env = args.env
    env_ts = int(get_ts_fn(env, args.total_timesteps))
    base_cfg = build_cfg_fn(env, spec, {})
    base_cfg["TOTAL_TIMESTEPS"] = env_ts

    # Ensure NUM_ENVS is divisible by CRITIC_NUM_MINIBATCHES for trajectory minibatching
    batch_size = int(base_cfg["NUM_ENVS"]) * int(base_cfg["NUM_STEPS"])
    mb_size = min(batch_size, int(base_cfg.get("CRITIC_MINIBATCH_SIZE", base_cfg["NETWORK_CONFIG"]["MINIBATCH_SIZE"])))
    n_mb = max(1, batch_size // mb_size)
    if int(base_cfg["NUM_ENVS"]) % n_mb != 0:
        raise ValueError(f"NUM_ENVS={base_cfg['NUM_ENVS']} not divisible by CRITIC_NUM_MINIBATCHES={n_mb}")

    seed_keys = jax.random.split(jax.random.PRNGKey(args.master_seed), args.n_seeds)
    out_dir = os.path.join(args.out_dir, f"lam{args.lam:g}_lr{args.critic_lr:g}")
    os.makedirs(out_dir, exist_ok=True)
    out_pkl = os.path.join(out_dir, f"{env}.pkl")

    results: dict[str, Any] = {}
    if (not args.overwrite) and os.path.exists(out_pkl):
        with open(out_pkl, "rb") as f:
            results = pickle.load(f).get("results", {})

    print(
        f"\n[Traj-MB Brax Comparison] env={env} | lam={args.lam:g} (actor & critic) "
        f"| clr={args.critic_lr:g}, cep={args.critic_epochs}, seeds={args.n_seeds}, ts={env_ts:,}"
    )

    for method in args.methods:
        if (not args.overwrite) and method in results:
            r = results[method]
            print(f"  [{method:16s}] [CACHED] AUC={r['auc_mean']:8.2f} ± {r['auc_std']:6.2f} | Fin={r['final_mean']:8.2f}")
            continue

        cfg = build_method_config(
            base_cfg=base_cfg,
            method=method,
            lam=args.lam,
            critic_lr=args.critic_lr,
            critic_epochs=args.critic_epochs,
            max_grad_norm=args.max_grad_norm,
        )
        t0 = time.perf_counter()
        res = run_candidate_chunked(
            make_train_fn=make_train_fn,
            cfg=cfg,
            seed_keys=seed_keys,
            metric_key="returned_episode_returns",
            seed_chunk_size=args.seed_chunk_size,
            uses_mjx_dynamic_cache=False,
        )
        elapsed = time.perf_counter() - t0
        res["method"] = method
        res["lam"] = float(args.lam)
        res["critic_lr"] = float(args.critic_lr)
        res["critic_epochs"] = int(args.critic_epochs)
        res["wall_seconds"] = elapsed
        results[method] = res
        print(
            f"  [{method:16s}] AUC={res['auc_mean']:8.2f} ± {res['auc_std']:6.2f} "
            f"| Fin={res['final_mean']:8.2f} ({res['train_time']:.1f}s train, {res['sps']:,.0f} SPS)"
        )
        with open(out_pkl, "wb") as f:
            pickle.dump(
                {
                    "env": env,
                    "lam": float(args.lam),
                    "critic_lr": float(args.critic_lr),
                    "critic_epochs": int(args.critic_epochs),
                    "n_seeds": int(args.n_seeds),
                    "master_seed": int(args.master_seed),
                    "results": results,
                },
                f,
            )


def _iqm(vals: list[float]) -> float:
    arr = np.sort(np.asarray(vals, dtype=np.float64))
    n = arr.size
    if n == 0:
        return float("nan")
    if n < 4:
        return float(arr.mean())
    lo, hi = int(np.floor(0.25 * n)), int(np.ceil(0.75 * n))
    return float(arr[lo:hi].mean())


def consolidate(args: argparse.Namespace) -> None:
    out_dir = os.path.join(args.out_dir, f"lam{args.lam:g}_lr{args.critic_lr:g}")
    pkls = sorted(glob.glob(os.path.join(out_dir, "*.pkl")))
    if not pkls:
        raise FileNotFoundError(f"No pickles found in {out_dir}")

    by_env: dict[str, dict[str, Any]] = {}
    for p in pkls:
        with open(p, "rb") as f:
            d = pickle.load(f)
        by_env[d["env"]] = d["results"]

    envs = sorted(by_env.keys())
    methods = [m for m in ALL_METHODS if any(m in by_env[e] for e in envs)]

    # Export CSV
    csv_path = os.path.join(out_dir, "summary.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["env", "method", "lam", "auc_mean", "auc_std", "final_mean", "final_std", "train_time", "sps"])
        for e in envs:
            for m in methods:
                if m not in by_env[e]:
                    continue
                r = by_env[e][m]
                w.writerow([
                    e, m, args.lam,
                    f"{r['auc_mean']:.4f}", f"{r['auc_std']:.4f}",
                    f"{r['final_mean']:.4f}", f"{r['final_std']:.4f}",
                    f"{r.get('train_time', float('nan')):.2f}",
                    f"{r.get('sps', float('nan')):.1f}",
                ])

    lines = [
        f"# Controlled Trajectory-Minibatch Brax Comparison (λ={args.lam:g}, clr={args.critic_lr:g}, cep={args.critic_epochs})",
        "",
        f"- **Envs ({len(envs)}):** `{', '.join(envs)}`",
        "- **Parity:** Identical `shuffle_and_batch_trajectories` across all 5 methods; shared actor & critic λ.",
        "",
        "## Summary Normalized vs. `td_lambda`",
        "",
        "| Method | AUC IQM | AUC Med | AUC Mean | W–L vs TD(λ) | Fin IQM |",
        "|:---|:---:|:---:|:---:|:---:|:---:|",
    ]
    for m in methods:
        ra, rf = [], []
        wins, losses = 0, 0
        for e in envs:
            if m not in by_env[e] or "td_lambda" not in by_env[e]:
                continue
            am, fm = float(by_env[e][m]["auc_mean"]), float(by_env[e][m]["final_mean"])
            ab, fb = float(by_env[e]["td_lambda"]["auc_mean"]), float(by_env[e]["td_lambda"]["final_mean"])
            ra.append(1.0 + (am - ab) / max(abs(ab), 1e-8))
            rf.append(1.0 + (fm - fb) / max(abs(fb), 1e-8))
            if am > ab:
                wins += 1
            elif am < ab:
                losses += 1
        lines.append(
            f"| `{m}` | {_iqm(ra):.3f} | {float(np.median(ra)):.3f} | {float(np.mean(ra)):.3f} | "
            f"{wins}W–{losses}L | {_iqm(rf):.3f} |"
        )

    # Direct E(λ) exact vs. geometric ablation
    if "e_lambda_exact" in methods and "e_lambda_geom" in methods:
        ab_ratios = []
        w_ex, l_ex = 0, 0
        for e in envs:
            if "e_lambda_exact" in by_env[e] and "e_lambda_geom" in by_env[e]:
                a_ex = float(by_env[e]["e_lambda_exact"]["auc_mean"])
                a_gm = float(by_env[e]["e_lambda_geom"]["auc_mean"])
                ab_ratios.append(1.0 + (a_ex - a_gm) / max(abs(a_gm), 1e-8))
                if a_ex > a_gm:
                    w_ex += 1
                elif a_ex < a_gm:
                    l_ex += 1
        lines.extend([
            "",
            "## Ablation: `e_lambda_exact` vs. `e_lambda_geom`",
            f"- **Exact / Geom AUC:** IQM = `{_iqm(ab_ratios):.3f}`, Med = `{float(np.median(ab_ratios)):.3f}`, "
            f"Mean = `{float(np.mean(ab_ratios)):.3f}` (**{w_ex}W–{l_ex}L**)",
        ])

    lines.extend(["", "## Per-Environment AUC", ""])
    lines.append("| Env | " + " | ".join(f"`{m}`" for m in methods) + " |")
    lines.append("|:---|" + "|".join(":---:" for _ in methods) + "|")
    for e in envs:
        vals = " | ".join(
            f"{by_env[e][m]['auc_mean']:.1f} ± {by_env[e][m]['auc_std']:.1f}" if m in by_env[e] else "—"
            for m in methods
        )
        lines.append(f"| `{e}` | {vals} |")

    md_path = os.path.join(out_dir, "summary.md")
    with open(md_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n[Saved] {csv_path}\n[Saved] {md_path}")


def main() -> None:
    p = argparse.ArgumentParser(description="Controlled trajectory-minibatch Brax comparison")
    p.add_argument("--env", type=str, default=None, choices=BRAX_ENVS)
    p.add_argument("--methods", nargs="+", default=ALL_METHODS, choices=ALL_METHODS)
    p.add_argument("--lam", type=float, default=0.8, help="Shared λ for both actor GAE and critic")
    p.add_argument("--critic_lr", type=float, default=1e-3)
    p.add_argument("--critic_epochs", type=int, default=4)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--n_seeds", type=int, default=10)
    p.add_argument("--seed_chunk_size", type=int, default=5)
    p.add_argument("--master_seed", type=int, default=1000)
    p.add_argument("--total_timesteps", type=int, default=None)
    p.add_argument("--out_dir", type=str, default="results/brax_traj_mb_comparison")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--consolidate", action="store_true")
    args = p.parse_args()

    if args.consolidate:
        consolidate(args)
    else:
        if not args.env:
            raise ValueError("Must provide --env or --consolidate")
        run_env(args)


if __name__ == "__main__":
    main()
