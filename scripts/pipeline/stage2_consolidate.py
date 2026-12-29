#!/usr/bin/env python3
"""
scripts/pipeline/stage2_consolidate.py

Stage 2 post-processing:
  1. Consolidates per-environment Stage 2 held-out pickles into a single flat directory:
       <out_root>/<suite>/stage2_eval/
         data/
           sweep_metrics_all.pkl           (consolidated global runs)
           sweep_metrics_per_lambda.pkl    (consolidated per-λ runs)
           summary_returns.csv
           best_configs.json
           cross_suite_summary.csv
         plots/
           (all-env global plots + diagnostics + per_lambda_head_to_head,
            per_lambda_wtl_vs_baseline, q3_elambda_vs_bsmc_matched_lambda)
         tables/
           (main tables + per_lambda_head_to_head_vs_baseline +
            q3_elambda_vs_bsmc_matched_lambda)
  2. Omits per-environment plots, pairwise plots (unless --all_pairs), and
     separate per_lambda/ folders (no redundant championship/head-to-head/learning
     curves on per-λ runs).
  3. Exports a clean, flat cross-suite CSV (`data/cross_suite_summary.csv`) so
     `compile_cross_suite.py` can plot all environments across all suites.
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import pickle
import sys
from typing import Any

import numpy as np

_script_dir = os.path.dirname(os.path.abspath(__file__))
_repo_root = os.path.abspath(os.path.join(_script_dir, "../.."))
_scripts_dir = os.path.abspath(os.path.join(_script_dir, ".."))
sys.path = [_repo_root, _scripts_dir, _script_dir] + [
    p for p in sys.path
    if not (
        os.path.exists(os.path.join(p, "fixed_policy"))
        or (p == "" and os.path.exists(os.path.join(os.getcwd(), "fixed_policy")))
    )
]

from scripts.pipeline.suite_registry import (
    DIAGNOSTIC_KEYS,
    SUITES,
    get_suite_spec,
)
from scripts.sweep_standard_plotting import (
    generate_per_lambda_suite,
    get_algo_meta,
    resolve_suite_algo_labels,
)
from scripts.sweep_standard_runner import _method_lambda_key, consolidate_standardized_sweep


def _diag_auc_mean(res: dict[str, Any], key: str) -> float:
    if key not in res:
        return float("nan")
    arr = np.asarray(res[key], dtype=np.float64)
    if arr.size == 0:
        return float("nan")
    finite = arr[np.isfinite(arr)]
    return float(finite.mean()) if finite.size > 0 else float("nan")


def _extract_lambda_val(method_key: str, res: dict[str, Any]) -> float:
    lkey = _method_lambda_key(method_key)
    if lkey is None:
        return 0.0
    params = res.get("params", {})
    if lkey in params and params[lkey] is not None:
        return float(params[lkey])
    return float("nan")


def _load_consolidated_pickle(pkl_path: str) -> dict[str, Any]:
    if not os.path.exists(pkl_path):
        return {}
    with open(pkl_path, "rb") as f:
        return pickle.load(f)


def _discover_stage2_pickles(stage2_root: str, mode: str) -> list[str]:
    """
    Discovers per-env Stage 2 pickles for `mode` in {"global", "per_lambda"}.
    Checks the flat layout (`data/per_env/*_<mode>.pkl`) first, then legacy
    (`<mode>/*/data/sweep_metrics_all.pkl`), then already-consolidated pickles.
    """
    if mode not in ("global", "per_lambda"):
        raise ValueError(f"Unsupported mode '{mode}'; expected 'global' or 'per_lambda'")

    # Merge legacy and flat per-env pickles by env name (preferring newer flat layout
    # whenever both exist for the same environment) so partial re-runs never drop envs.
    by_env: dict[str, str] = {}
    legacy_pkls = sorted(glob.glob(os.path.join(stage2_root, mode, "*", "data", "sweep_metrics_all.pkl")))
    for p in legacy_pkls:
        env_name = os.path.basename(os.path.dirname(os.path.dirname(p)))
        by_env[env_name] = p

    suffix = f"_{mode}.pkl"
    flat_pkls = sorted(glob.glob(os.path.join(stage2_root, "data", "per_env", f"*{suffix}")))
    # Group sharded per-algo pickles (<env>__<algo>_global.pkl) alongside full <env>_global.pkl
    sharded_pkls: list[str] = []
    for p in flat_pkls:
        fname = os.path.basename(p)
        stem = fname[: -len(suffix)]
        if "__" in stem:
            sharded_pkls.append(p)
        else:
            by_env[stem] = p

    if by_env or sharded_pkls:
        return [by_env[k] for k in sorted(by_env.keys())] + sharded_pkls

    if mode == "global":
        for candidate in (
            os.path.join(stage2_root, "data", "sweep_metrics_all.pkl"),
            os.path.join(stage2_root, "global", "data", "sweep_metrics_all.pkl"),
        ):
            if os.path.exists(candidate):
                return [candidate]
    else:
        for candidate in (
            os.path.join(stage2_root, "data", "sweep_metrics_per_lambda.pkl"),
            os.path.join(stage2_root, "per_lambda", "data", "sweep_metrics_all.pkl"),
        ):
            if os.path.exists(candidate):
                return [candidate]

    return []


def _discover_methods_from_pickles(pkls: list[str], fallback: list[str]) -> list[str]:
    found: list[str] = []
    for p in pkls:
        with open(p, "rb") as f:
            d = pickle.load(f)
        for m in d.get("method_keys", []):
            if m not in found:
                found.append(m)
    return found if found else list(fallback)


def _merge_pickles(pkls: list[str]) -> tuple[dict[str, Any], dict[str, int], dict[str, int]]:
    runs: dict[str, Any] = {}
    timesteps: dict[str, int] = {}
    batch_sizes: dict[str, int] = {}
    for pkl_path in pkls:
        with open(pkl_path, "rb") as f:
            d = pickle.load(f)
        for env, env_data in d.get("runs", {}).items():
            dst_env = runs.setdefault(env, {})
            for method, tag_dict in env_data.items():
                dst_env.setdefault(method, {}).update(tag_dict)
            if env in d.get("timesteps", {}):
                timesteps[env] = d["timesteps"][env]
            if env in d.get("batch_sizes", {}):
                batch_sizes[env] = d["batch_sizes"][env]
    return runs, timesteps, batch_sizes


def _extract_timing_metrics(
    res: dict[str, Any],
    n_seeds: int,
    env_timesteps: float | int | None = None,
) -> dict[str, float]:
    """
    Extracts wall-clock timing & SPS metrics from a Stage 2 result dict.
    Supports both new pickles (with separate compile_time / train_time / sps)
    and legacy pickles (which only recorded elapsed_time).
    """
    elapsed_time = float(res["elapsed_time"]) if "elapsed_time" in res and res["elapsed_time"] is not None else float("nan")
    compile_time = float(res["compile_time"]) if "compile_time" in res and res["compile_time"] is not None else float("nan")
    if "train_time" in res and res["train_time"] is not None:
        train_time = float(res["train_time"])
    else:
        train_time = elapsed_time

    denom_seeds = float(max(n_seeds, 1))
    elapsed_per_seed = elapsed_time / denom_seeds if np.isfinite(elapsed_time) else float("nan")
    train_per_seed = (
        float(res["train_time_per_seed"])
        if "train_time_per_seed" in res and res["train_time_per_seed"] is not None
        else (train_time / denom_seeds if np.isfinite(train_time) else float("nan"))
    )

    if "sps" in res and res["sps"] is not None and np.isfinite(float(res["sps"])):
        sps = float(res["sps"])
    else:
        ts = res.get("total_timesteps", env_timesteps)
        if ts is None and isinstance(res.get("config"), dict):
            ts = res["config"].get("TOTAL_TIMESTEPS")
        if ts is not None and np.isfinite(train_time) and train_time > 1e-8:
            sps = (float(ts) * denom_seeds) / train_time
        else:
            sps = float("nan")

    return {
        "elapsed_time": elapsed_time,
        "elapsed_time_per_seed": elapsed_per_seed,
        "compile_time": compile_time,
        "train_time": train_time,
        "train_time_per_seed": train_per_seed,
        "sps": sps,
    }


def export_cross_suite_csv(suite: str, stage2_root: str, reference_method: str = "td_lambda") -> str:
    global_pkl = os.path.join(stage2_root, "data", "sweep_metrics_all.pkl")
    if not os.path.exists(global_pkl):
        global_pkl = os.path.join(stage2_root, "global", "data", "sweep_metrics_all.pkl")

    per_lam_pkl = os.path.join(stage2_root, "data", "sweep_metrics_per_lambda.pkl")
    if not os.path.exists(per_lam_pkl):
        per_lam_pkl = os.path.join(stage2_root, "per_lambda", "data", "sweep_metrics_all.pkl")

    global_payload = _load_consolidated_pickle(global_pkl)
    per_lam_payload = _load_consolidated_pickle(per_lam_pkl)

    global_runs = global_payload.get("runs", {})
    per_lam_runs = per_lam_payload.get("runs", {})
    global_timesteps = global_payload.get("timesteps", {})
    per_lam_timesteps = per_lam_payload.get("timesteps", {})

    rows: list[dict[str, Any]] = []

    def _collect(runs_dict: dict[str, Any], timesteps_dict: dict[str, Any], mode: str) -> None:
        for env, env_data in sorted(runs_dict.items()):
            env_ts = timesteps_dict.get(env, global_timesteps.get(env))
            # Reference baselines for relative ratios
            ref_td_lam_auc = float("nan")
            ref_td_lam_fin = float("nan")
            if reference_method in global_runs.get(env, {}) and "global" in global_runs[env][reference_method]:
                ref_td_lam_auc = float(global_runs[env][reference_method]["global"]["auc_mean"])
                ref_td_lam_fin = float(global_runs[env][reference_method]["global"]["final_mean"])

            ref_td0_auc = float("nan")
            if "td_0" in global_runs.get(env, {}) and "global" in global_runs[env]["td_0"]:
                ref_td0_auc = float(global_runs[env]["td_0"]["global"]["auc_mean"])

            for method, tag_dict in sorted(env_data.items()):
                for tag, res in sorted(tag_dict.items()):
                    returns = np.asarray(res["returned_episode_returns"], dtype=np.float64)
                    n_seeds = int(returns.shape[0]) if returns.ndim >= 1 else 1
                    auc_mean = float(res["auc_mean"])
                    auc_std = float(res["auc_std"])
                    auc_sem = auc_std / max(np.sqrt(n_seeds), 1.0)
                    fin_mean = float(res["final_mean"])
                    fin_std = float(res["final_std"])
                    fin_sem = fin_std / max(np.sqrt(n_seeds), 1.0)
                    lmb = _extract_lambda_val(method, res)
                    timing = _extract_timing_metrics(res, n_seeds=n_seeds, env_timesteps=env_ts)

                    # Matched-lambda TD reference if in per_lambda mode
                    matched_td_auc = float("nan")
                    if mode == "per_lambda" and reference_method in env_data and tag in env_data[reference_method]:
                        matched_td_auc = float(env_data[reference_method][tag]["auc_mean"])

                    def _signed_ratio(val: float, ref: float) -> float:
                        if not (np.isfinite(val) and np.isfinite(ref)) or abs(ref) < 1e-8:
                            return float("nan")
                        # Handle negative-return envs (e.g., Reacher, Pusher, Acrobot, Pendulum)
                        # using standard sign-aware improvement ratio: 1 + (val - ref) / |ref|
                        return 1.0 + (val - ref) / abs(ref)

                    row: dict[str, Any] = {
                        "suite": suite,
                        "env": env,
                        "eval_mode": mode,
                        "method": method,
                        "tag": tag,
                        "lambda_val": lmb,
                        "n_seeds": n_seeds,
                        "auc_mean": auc_mean,
                        "auc_sem": auc_sem,
                        "final_mean": fin_mean,
                        "final_sem": fin_sem,
                        "rel_auc_vs_td_lambda": _signed_ratio(auc_mean, ref_td_lam_auc),
                        "rel_final_vs_td_lambda": _signed_ratio(fin_mean, ref_td_lam_fin),
                        "rel_auc_vs_td0": _signed_ratio(auc_mean, ref_td0_auc),
                        "rel_auc_vs_matched_td": _signed_ratio(auc_mean, matched_td_auc),
                        "elapsed_time": timing["elapsed_time"],
                        "elapsed_time_per_seed": timing["elapsed_time_per_seed"],
                        "compile_time": timing["compile_time"],
                        "train_time": timing["train_time"],
                        "train_time_per_seed": timing["train_time_per_seed"],
                        "sps": timing["sps"],
                        "critic_lr": res.get("params", {}).get("CRITIC_LR", float("nan")),
                        "critic_epochs": res.get("params", {}).get("CRITIC_EPOCHS", float("nan")),
                        "max_grad_norm": res.get("params", {}).get("MAX_GRAD_NORM", float("nan")),
                    }
                    for dk in DIAGNOSTIC_KEYS:
                        row[f"{dk}_mean"] = _diag_auc_mean(res, dk)
                    rows.append(row)

    _collect(global_runs, global_timesteps, "global")
    _collect(per_lam_runs, per_lam_timesteps, "per_lambda")

    out_data_dir = os.path.join(stage2_root, "data")
    os.makedirs(out_data_dir, exist_ok=True)
    csv_path = os.path.join(out_data_dir, "cross_suite_summary.csv")
    if rows:
        fieldnames = list(rows[0].keys())
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"[Cross-Suite CSV] Wrote {len(rows)} rows -> {csv_path}")
    else:
        print(f"[Warning] No rows found to write to {csv_path}")
    return csv_path


def generate_wallclock_plots(
    suite: str,
    stage2_root: str,
    suite_title: str,
    reference_method: str = "td_lambda",
) -> None:
    """
    Generates wall-clock compute-time figures from the consolidated global Stage 2 pickle:
      1. plots/learning_curves_wallclock.pdf — Return vs. compute time per seed (s) per env.
      2. plots/compute_sps_summary.pdf       — Mean SPS & relative compute time vs. reference.
    Works retroactively on legacy pickles (falling back to elapsed_time when train_time is absent).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    global_pkl = os.path.join(stage2_root, "data", "sweep_metrics_all.pkl")
    if not os.path.exists(global_pkl):
        global_pkl = os.path.join(stage2_root, "global", "data", "sweep_metrics_all.pkl")
    payload = _load_consolidated_pickle(global_pkl)
    global_runs = payload.get("runs", {})
    timesteps_dict = payload.get("timesteps", {})
    if not global_runs:
        return

    envs = sorted(global_runs.keys())
    method_order = [
        m for m in payload.get("method_keys", [])
        if any(m in global_runs[e] and "global" in global_runs[e][m] for e in envs)
    ]
    if not method_order:
        seen = []
        for e in envs:
            for m in global_runs[e]:
                if "global" in global_runs[e][m] and m not in seen:
                    seen.append(m)
        method_order = seen
    if not method_order:
        return

    plots_dir = os.path.join(stage2_root, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    global_tags = {
        (e, m): "global"
        for e in envs
        for m in method_order
        if m in global_runs[e] and "global" in global_runs[e][m]
    }
    label_map = resolve_suite_algo_labels(global_runs, envs, method_order, global_tags)
    ref_label = label_map.get(reference_method, get_algo_meta(reference_method)["label"])
    method_colors = {m: get_algo_meta(m)["color"] for m in method_order}

    # 1. Multi-panel Learning Curves vs. Wall-Clock Time per Seed
    n_envs = len(envs)
    n_cols = min(4, max(1, int(np.ceil(np.sqrt(n_envs)))))
    n_rows = int(np.ceil(n_envs / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.4 * n_cols, 3.4 * n_rows), squeeze=False)

    has_any_curve = False
    for idx, env in enumerate(envs):
        ax = axes[idx // n_cols][idx % n_cols]
        env_data = global_runs[env]
        env_ts = timesteps_dict.get(env)
        for m in method_order:
            if m not in env_data or "global" not in env_data[m]:
                continue
            res = env_data[m]["global"]
            ret = np.asarray(res["returned_episode_returns"], dtype=np.float64)
            if ret.ndim == 1:
                ret = ret[None, :]
            n_seeds, n_pts = ret.shape
            timing = _extract_timing_metrics(res, n_seeds=n_seeds, env_timesteps=env_ts)
            t_per_seed = timing["train_time_per_seed"]
            if not (np.isfinite(t_per_seed) and t_per_seed > 0):
                continue

            x_time = np.linspace(0.0, t_per_seed, n_pts)
            mean_y = ret.mean(axis=0)
            sem_y = ret.std(axis=0) / max(np.sqrt(n_seeds), 1.0)
            # Light rolling smooth for readability on dense update curves
            if n_pts >= 20:
                win = max(3, n_pts // 40)
                kernel = np.ones(win) / win
                mean_y = np.convolve(mean_y, kernel, mode="same")
                sem_y = np.convolve(sem_y, kernel, mode="same")

            ax.plot(x_time, mean_y, label=label_map[m], color=method_colors[m], linewidth=1.8)
            ax.fill_between(x_time, mean_y - sem_y, mean_y + sem_y, color=method_colors[m], alpha=0.15)
            has_any_curve = True

        ax.set_title(env, fontsize=10, fontweight="bold")
        ax.set_xlabel("Compute Time / Seed (s)", fontsize=9)
        ax.set_ylabel("Episodic Return", fontsize=9)
        ax.grid(True, alpha=0.25)

    for idx in range(n_envs, n_rows * n_cols):
        axes[idx // n_cols][idx % n_cols].axis("off")

    if has_any_curve:
        handles, labels = axes[0][0].get_legend_handles_labels()
        if handles:
            fig.legend(
                handles,
                labels,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.995),
                ncol=min(len(labels), 6),
                frameon=False,
                fontsize=9,
            )
        fig.suptitle(f"{suite_title} — Return vs. Wall-Clock Compute Time", fontsize=12, fontweight="bold", y=1.03)
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        wc_path = os.path.join(plots_dir, "learning_curves_wallclock.pdf")
        fig.savefig(wc_path, bbox_inches="tight")
        print(f"[Wall-Clock Plot] Saved -> {wc_path}")
    plt.close(fig)

    # 2. SPS & Relative Compute Overhead Summary
    mean_sps = []
    mean_rel_time = []
    valid_methods = []
    for m in method_order:
        sps_vals = []
        rel_t_vals = []
        for env in envs:
            if m not in global_runs[env] or "global" not in global_runs[env][m]:
                continue
            res = global_runs[env][m]["global"]
            ret = np.asarray(res["returned_episode_returns"], dtype=np.float64)
            n_seeds = int(ret.shape[0]) if ret.ndim >= 1 else 1
            timing = _extract_timing_metrics(res, n_seeds=n_seeds, env_timesteps=timesteps_dict.get(env))
            if np.isfinite(timing["sps"]):
                sps_vals.append(timing["sps"])
            if reference_method in global_runs[env] and "global" in global_runs[env][reference_method]:
                ref_res = global_runs[env][reference_method]["global"]
                ref_ret = np.asarray(ref_res["returned_episode_returns"], dtype=np.float64)
                ref_n = int(ref_ret.shape[0]) if ref_ret.ndim >= 1 else 1
                ref_t = _extract_timing_metrics(ref_res, n_seeds=ref_n, env_timesteps=timesteps_dict.get(env))
                if np.isfinite(timing["train_time_per_seed"]) and np.isfinite(ref_t["train_time_per_seed"]) and ref_t["train_time_per_seed"] > 1e-8:
                    rel_t_vals.append(timing["train_time_per_seed"] / ref_t["train_time_per_seed"])
        if sps_vals or rel_t_vals:
            valid_methods.append(m)
            mean_sps.append(float(np.mean(sps_vals)) if sps_vals else float("nan"))
            mean_rel_time.append(float(np.mean(rel_t_vals)) if rel_t_vals else float("nan"))

    if valid_methods:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
        x = np.arange(len(valid_methods))
        colors = [method_colors[m] for m in valid_methods]

        valid_labels = [label_map[m] for m in valid_methods]
        ax1.bar(x, mean_sps, color=colors, alpha=0.85)
        ax1.set_xticks(x)
        ax1.set_xticklabels(valid_labels, rotation=30, ha="right", fontsize=9)
        ax1.set_ylabel("Mean Throughput (Env Steps / Sec)", fontsize=9)
        ax1.set_title("Suite-Wide Throughput (SPS)", fontsize=10, fontweight="bold")
        ax1.grid(True, axis="y", alpha=0.25)

        ax2.bar(x, mean_rel_time, color=colors, alpha=0.85)
        ax2.axhline(1.0, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
        ax2.set_xticks(x)
        ax2.set_xticklabels(valid_labels, rotation=30, ha="right", fontsize=9)
        ax2.set_ylabel(f"Wall-Clock Time / {ref_label}", fontsize=9)
        ax2.set_title(f"Relative Compute Time vs. {ref_label}", fontsize=10, fontweight="bold")
        ax2.grid(True, axis="y", alpha=0.25)

        fig.suptitle(f"{suite_title} — Compute & Throughput Summary", fontsize=12, fontweight="bold")
        fig.tight_layout()
        sps_path = os.path.join(plots_dir, "compute_sps_summary.pdf")
        fig.savefig(sps_path, bbox_inches="tight")
        print(f"[Compute Plot] Saved -> {sps_path}")
        plt.close(fig)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage 2: Consolidate Held-Out Results & Export Cross-Suite CSV")
    p.add_argument("--suite", type=str, required=True, choices=sorted(SUITES.keys()))
    p.add_argument("--algos", nargs="+", default=None)
    p.add_argument("--out_root", type=str, default="results/pipeline")
    p.add_argument("--all_pairs", action="store_true", help="Also generate pairwise learning curves under plots/pairwise/")
    p.add_argument("--include_per_env_plots", action="store_true", help="Also generate per-env plots under plots/per_env/")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    spec = get_suite_spec(args.suite)
    stage2_root = os.path.join(args.out_root, args.suite, "stage2_eval")
    data_dir = os.path.join(stage2_root, "data")
    os.makedirs(data_dir, exist_ok=True)

    # 1. Global runs -> consolidated into stage2_eval/{data,plots,tables}
    global_pkls = _discover_stage2_pickles(stage2_root, "global")
    global_runs: dict[str, Any] = {}
    if global_pkls:
        global_methods = list(args.algos) if args.algos else [
            m for m in spec.stage2_algos if m in _discover_methods_from_pickles(global_pkls, list(spec.stage2_algos))
        ]
        print(f"\n[Consolidate Global | {args.suite}] {len(global_pkls)} pickles, methods={global_methods}")
        global_runs = consolidate_standardized_sweep(
            out_dir=stage2_root,
            method_keys=global_methods,
            suite_title=spec.title,
            reference_method=spec.reference_method,
            is_v_ppo=spec.is_v_ppo,
            save_dir=stage2_root,
            all_pairs=args.all_pairs,
            include_per_env_plots=args.include_per_env_plots,
            include_pairwise_plots=args.all_pairs,
            include_per_lambda_plots=False,
            env_pickles=global_pkls,
        )

    # 2. Per-λ runs -> save consolidated pickle + write ONLY per-λ plots/tables into main stage2_eval/{plots,tables}
    pl_pkls = _discover_stage2_pickles(stage2_root, "per_lambda")
    if pl_pkls:
        pl_default = [m for m in spec.stage2_algos if _method_lambda_key(m) is not None]
        pl_methods = _discover_methods_from_pickles(pl_pkls, pl_default)
        pl_runs, pl_timesteps, pl_batch_sizes = _merge_pickles(pl_pkls)
        if pl_runs:
            print(f"\n[Consolidate Per-λ | {args.suite}] {len(pl_pkls)} pickles, methods={pl_methods}")
            with open(os.path.join(data_dir, "sweep_metrics_per_lambda.pkl"), "wb") as f:
                pickle.dump(
                    {
                        "runs": pl_runs,
                        "timesteps": pl_timesteps,
                        "batch_sizes": pl_batch_sizes,
                        "method_keys": pl_methods,
                    },
                    f,
                )

            # Include 1-step (λ=0) global anchor points in per_lambda_head_to_head when available
            zero_methods = [m for m in ("td_0", "e_0_v_aux", "e_0_rot_gated", "tdc_0", "tdrc_0") if any(m in global_runs.get(e, {}) for e in pl_runs)]
            pl_runs_for_plot: dict[str, dict[str, Any]] = {}
            for env, env_data in pl_runs.items():
                merged = dict(env_data)
                for zm in zero_methods:
                    if zm in global_runs.get(env, {}):
                        merged[zm] = global_runs[env][zm]
                pl_runs_for_plot[env] = merged

            generate_per_lambda_suite(
                all_runs=pl_runs_for_plot,
                method_keys=pl_methods + zero_methods,
                out_dir=stage2_root,
                suite_title=spec.title,
                reference_method=spec.reference_method,
            )

    generate_wallclock_plots(
        suite=args.suite,
        stage2_root=stage2_root,
        suite_title=spec.title,
        reference_method=spec.reference_method,
    )
    export_cross_suite_csv(args.suite, stage2_root, reference_method=spec.reference_method)


if __name__ == "__main__":
    main()
