#!/usr/bin/env python3
"""
scripts/mjx/sweep_depth_scaling/run_depth_scaling.py

Depth-scaling experiment on MuJoCo Playground (default: Go1Handstand) using the
Wang et al. (2025, Fig. 2) residual MLP architecture:
  - Block size 4: 4 repeated units of (Dense(width) -> LayerNorm -> Swish) + residual skip
  - Depths: 4, 8, 16, 32, 64 (scaled jointly for actor and critic by default, or --critic_only)
  - Algorithms: td_lambda (TD(0.6)), e_lambda_v_aux (E(0.6) Geom), td_0, e_0_v_aux, mc
  - Hyperparameters loaded directly from `configs/tuned/mjx_locomotion/<algo>.json`

Usage:
  # Run a single (algo, depth) pair (used by SLURM array worker):
  python scripts/mjx/sweep_depth_scaling/run_depth_scaling.py \
      --env Go1Handstand --algo e_lambda_v_aux --depth 16

  # Consolidate all finished pickles and generate plots + MD/LaTeX tables:
  python scripts/mjx/sweep_depth_scaling/run_depth_scaling.py \
      --env Go1Handstand --plot_only
"""

from __future__ import annotations

import argparse
import glob
import os
import pickle
import sys
import time
from typing import Any

import numpy as np

_script_dir = os.path.dirname(os.path.abspath(__file__))
_repo_root = os.path.abspath(os.path.join(_script_dir, "../../.."))
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

DEFAULT_ALGOS: tuple[str, ...] = (
    "td_lambda",
    "e_lambda_v_aux",
    "td_0",
    "e_0_v_aux",
    "mc",
)
DEFAULT_DEPTHS: tuple[int, ...] = (4, 8, 16, 32, 64)

ALGO_PLOT_STYLE: dict[str, dict[str, str]] = {
    "td_lambda": {"label": "TD(0.6)", "color": "#2563EB", "marker": "s", "ls": "--"},
    "e_lambda_v_aux": {"label": "E(0.6) (Geom)", "color": "#7C3AED", "marker": "o", "ls": "-"},
    "td_0": {"label": "TD(0)", "color": "#0891B2", "marker": "^", "ls": ":"},
    "e_0_v_aux": {"label": "E(0)", "color": "#059669", "marker": "D", "ls": "-"},
    "mc": {"label": "MC (λ=1.0)", "color": "#64748B", "marker": "x", "ls": "-."},
}


def _pkl_path(out_root: str, env_name: str, algo: str, depth: int, width: int, critic_only: bool) -> str:
    mode_tag = "critic_only" if critic_only else "joint"
    data_dir = os.path.join(out_root, env_name, f"{mode_tag}_w{width}", "data")
    os.makedirs(data_dir, exist_ok=True)
    return os.path.join(data_dir, f"{algo}__d{depth}.pkl")


def run_single(args: argparse.Namespace) -> None:
    import jax
    from scripts.pipeline.suite_registry import get_suite_spec, load_suite_backend, load_tuned_config
    from scripts.sweep_standard_runner import _apply_params, run_method_config

    out_pkl = _pkl_path(args.out_root, args.env, args.algo, args.depth, args.width, args.critic_only)
    if os.path.exists(out_pkl) and not args.overwrite:
        print(f"[Skip] Already exists: {out_pkl}")
        return

    spec = get_suite_spec("mjx_locomotion")
    make_train_fn, build_cfg_fn, get_ts_fn = load_suite_backend("mjx_locomotion")

    loaded = load_tuned_config(args.configs_dir, "mjx_locomotion", args.algo, lambda_val=None)
    params = dict(loaded["params"])

    env_ts = int(get_ts_fn(args.env, args.total_timesteps))
    base_cfg = build_cfg_fn(args.env, spec, {})
    base_cfg["TOTAL_TIMESTEPS"] = env_ts

    # Apply Wang et al. (2025, Fig. 2) ResNet-MLP architecture
    net_cfg = base_cfg["NETWORK_CONFIG"]
    net_cfg["ARCH"] = "resnet"
    net_cfg["ACTIVATION"] = "swish"
    net_cfg["RESNET_BLOCK_SIZE"] = 4
    actor_depth = 4 if args.critic_only else int(args.depth)
    critic_depth = int(args.depth)
    net_cfg["POLICY_HIDDEN_LAYER_SIZES"] = tuple([int(args.width)] * actor_depth)
    net_cfg["VALUE_HIDDEN_LAYER_SIZES"] = tuple([int(args.width)] * critic_depth)

    cfg = _apply_params(base_cfg, args.algo, params)
    seed_keys = jax.random.split(jax.random.PRNGKey(args.master_seed), args.n_seeds)
    bs = int(cfg["NUM_ENVS"]) * int(cfg["NUM_STEPS"])

    print(
        f"[Depth Scaling] env={args.env} algo={args.algo} depth={args.depth} "
        f"(actor_d={actor_depth}, critic_d={critic_depth}, width={args.width}) "
        f"seeds={args.n_seeds} chunk={args.seed_chunk_size} ts={env_ts:,} params={params}"
    )

    t0 = time.time()
    compiled_cache: dict = {}
    res = run_method_config(
        make_train_fn=make_train_fn,
        cfg=cfg,
        seed_keys=seed_keys,
        metric_key="returned_episode_returns",
        seed_chunk_size=args.seed_chunk_size,
        compiled_cache=compiled_cache,
        use_mjx_dynamic_cache=True,
        supports_vmap=True,
    )
    wall = time.time() - t0
    res["params"] = params
    res["depth"] = int(args.depth)
    res["actor_depth"] = actor_depth
    res["critic_depth"] = critic_depth
    res["width"] = int(args.width)
    res["critic_only"] = bool(args.critic_only)
    res["algo"] = args.algo
    res["env"] = args.env
    res["total_timesteps"] = env_ts
    res["batch_size"] = bs
    res["wall_time"] = wall

    tmp_pkl = out_pkl + ".tmp"
    with open(tmp_pkl, "wb") as f:
        pickle.dump(res, f)
    os.replace(tmp_pkl, out_pkl)

    print(
        f"[Done] {args.env} | {args.algo} | depth={args.depth} | "
        f"AUC={res['auc_mean']:.2f} ± {res['auc_std']:.2f} | "
        f"Fin={res['final_mean']:.2f} ± {res['final_std']:.2f} | "
        f"train={res.get('train_time', wall):.1f}s | sps={res.get('sps', float('nan')):,.0f} -> {out_pkl}"
    )


def plot_results(args: argparse.Namespace) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42

    mode_tag = "critic_only" if args.critic_only else "joint"
    exp_dir = os.path.join(args.out_root, args.env, f"{mode_tag}_w{args.width}")
    data_dir = os.path.join(exp_dir, "data")
    plots_dir = os.path.join(exp_dir, "plots")
    tables_dir = os.path.join(exp_dir, "tables")
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)

    pkls = sorted(glob.glob(os.path.join(data_dir, "*__d*.pkl")))
    if not pkls:
        raise FileNotFoundError(f"No depth-scaling pickles found in {data_dir}")

    results: dict[tuple[str, int], dict[str, Any]] = {}
    algos_found: set[str] = set()
    depths_found: set[int] = set()
    for p in pkls:
        with open(p, "rb") as f:
            r = pickle.load(f)
        a = str(r["algo"])
        d = int(r["depth"])
        results[(a, d)] = r
        algos_found.add(a)
        depths_found.add(d)

    algos = [a for a in DEFAULT_ALGOS if a in algos_found] + sorted(algos_found - set(DEFAULT_ALGOS))
    depths = sorted(depths_found)

    # --- 1. Summary Table (Markdown + LaTeX) ---
    md_lines = [
        f"# Depth Scaling on `{args.env}` (Wang et al. ResNet-MLP, width={args.width}, {mode_tag})",
        "",
        "| Algorithm | " + " | ".join(f"Depth {d} (AUC / Fin)" for d in depths) + " |",
        "| :--- | " + " | ".join([":---:"] * len(depths)) + " |",
    ]
    tex_cols = "l" + "c" * len(depths)
    tex_lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        f"\\caption{{Depth scaling on \\texttt{{{args.env}}} (ResNet-MLP, width {args.width}, {mode_tag}): held-out AUC (Final) return across depths.}}",
        f"\\label{{tab:depth_scaling_{args.env}}}",
        f"\\begin{{tabular}}{{{tex_cols}}}",
        "\\toprule",
        "Algorithm & " + " & ".join(f"Depth {d}" for d in depths) + " \\\\",
        "\\midrule",
    ]
    for a in algos:
        lbl = ALGO_PLOT_STYLE.get(a, {"label": a})["label"]
        md_cells = []
        tex_cells = []
        for d in depths:
            r = results.get((a, d))
            if r is None:
                md_cells.append("--")
                tex_cells.append("--")
            else:
                n_s = max(1, int(np.asarray(r["returned_episode_returns"]).shape[0]))
                sem = float(r["auc_std"]) / np.sqrt(n_s)
                md_cells.append(f"**{r['auc_mean']:.2f}** ± {sem:.2f} / {r['final_mean']:.2f}")
                tex_cells.append(f"${r['auc_mean']:.2f} \\pm {sem:.2f}$ ({r['final_mean']:.1f})")
        md_lines.append(f"| **{lbl}** | " + " | ".join(md_cells) + " |")
        tex_lbl = lbl.replace("λ", "$\\lambda$")
        tex_lines.append(f"{tex_lbl} & " + " & ".join(tex_cells) + " \\\\")
    tex_lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]

    md_path = os.path.join(tables_dir, "depth_scaling_summary.md")
    with open(md_path, "w") as f:
        f.write("\n".join(md_lines) + "\n")
    tex_path = os.path.join(tables_dir, "depth_scaling_summary.tex")
    with open(tex_path, "w") as f:
        f.write("\n".join(tex_lines) + "\n")
    print(f"[Table] Saved {md_path} and {tex_path}")

    # --- 2. Bar + Curve Plot (AUC & Final Return vs. Depth) ---
    fig, (ax_auc, ax_fin) = plt.subplots(1, 2, figsize=(12.4, 4.8))
    x = np.arange(len(depths))
    for a in algos:
        st = ALGO_PLOT_STYLE.get(a, {"label": a, "color": "#111827", "marker": "o", "ls": "-"})
        aucs, auc_sems, fins, fin_sems = [], [], [], []
        for d in depths:
            r = results.get((a, d))
            if r is None:
                aucs.append(np.nan)
                auc_sems.append(np.nan)
                fins.append(np.nan)
                fin_sems.append(np.nan)
            else:
                n_s = max(1, int(np.asarray(r["returned_episode_returns"]).shape[0]))
                aucs.append(float(r["auc_mean"]))
                auc_sems.append(float(r["auc_std"]) / np.sqrt(n_s))
                fins.append(float(r["final_mean"]))
                fin_sems.append(float(r["final_std"]) / np.sqrt(n_s))
        aucs_a, auc_sems_a = np.array(aucs), np.array(auc_sems)
        fins_a, fin_sems_a = np.array(fins), np.array(fin_sems)
        ax_auc.errorbar(x, aucs_a, yerr=auc_sems_a, color=st["color"], marker=st["marker"], ls=st["ls"], lw=2.1, capsize=3.5, label=st["label"])
        ax_fin.errorbar(x, fins_a, yerr=fin_sems_a, color=st["color"], marker=st["marker"], ls=st["ls"], lw=2.1, capsize=3.5, label=st["label"])

    for ax, metric_name in ((ax_auc, "AUC Return"), (ax_fin, "Final Return")):
        ax.set_xticks(x)
        ax.set_xticklabels([str(d) for d in depths], fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Network Depth (ResNet-MLP Dense Layers)", fontsize=10)
        ax.set_ylabel(metric_name, fontsize=10)
        ax.set_title(f"{args.env}: {metric_name} vs. Depth", fontsize=11, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.legend(loc="best", fontsize=8.5, frameon=True)

    fig.suptitle(f"Depth Scaling on {args.env} (Wang et al. ResNet-MLP, width={args.width}, {mode_tag})", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    out_curve = os.path.join(plots_dir, "depth_scaling_bar_and_curve.pdf")
    fig.savefig(out_curve, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Saved {out_curve}")

    # --- 3. Learning Curves per Depth ---
    n_d = len(depths)
    fig, axes = plt.subplots(1, n_d, figsize=(3.8 * n_d, 3.4), squeeze=False, sharey=True)
    for idx, d in enumerate(depths):
        ax = axes[0][idx]
        for a in algos:
            r = results.get((a, d))
            if r is None:
                continue
            st = ALGO_PLOT_STYLE.get(a, {"label": a, "color": "#111827", "marker": "o", "ls": "-"})
            ret = np.asarray(r["returned_episode_returns"], dtype=np.float64)
            if ret.ndim == 1:
                ret = ret[None, :]
            mean_y = ret.mean(axis=0)
            sem_y = ret.std(axis=0) / max(np.sqrt(ret.shape[0]), 1.0)
            xs = np.arange(1, len(mean_y) + 1) * int(r.get("batch_size", 65536))
            ax.plot(xs, mean_y, color=st["color"], ls=st["ls"], lw=2.0, label=st["label"])
            ax.fill_between(xs, mean_y - sem_y, mean_y + sem_y, color=st["color"], alpha=0.14)
        ax.set_title(f"Depth {d}", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Env Steps", fontsize=9)
        if idx == 0:
            ax.set_ylabel("Episode Return", fontsize=9)
            ax.legend(loc="lower right", fontsize=7.8, frameon=True)
        ax.grid(True, linestyle=":", alpha=0.4)
    fig.suptitle(f"{args.env}: Learning Curves by Network Depth (ResNet-MLP, width={args.width})", fontsize=12, fontweight="bold", y=1.03)
    fig.tight_layout()
    out_lc = os.path.join(plots_dir, "depth_scaling_learning_curves.pdf")
    fig.savefig(out_lc, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Saved {out_lc}")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MJX Locomotion Depth-Scaling Experiment (Wang et al. ResNet-MLP)")
    p.add_argument("--env", type=str, default="Go1Handstand")
    p.add_argument("--algo", type=str, default=None, choices=list(DEFAULT_ALGOS))
    p.add_argument("--depth", type=int, default=None, help="ResNet-MLP depth (positive multiple of 4, e.g. 4, 8, 16, 32, 64)")
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--critic_only", action="store_true", help="Keep actor at depth 4 and scale critic depth only")
    p.add_argument("--n_seeds", type=int, default=6)
    p.add_argument("--seed_chunk_size", type=int, default=3)
    p.add_argument("--master_seed", type=int, default=1000)
    p.add_argument("--total_timesteps", type=int, default=None)
    p.add_argument("--configs_dir", type=str, default="configs/tuned")
    p.add_argument("--out_root", type=str, default="results/depth_scaling")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--plot_only", action="store_true")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.plot_only:
        plot_results(args)
        return
    if args.algo is None or args.depth is None:
        raise ValueError("Must provide both --algo and --depth unless --plot_only is set.")
    run_single(args)


if __name__ == "__main__":
    main()
