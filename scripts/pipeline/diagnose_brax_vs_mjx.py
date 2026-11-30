#!/usr/bin/env python3
"""
scripts/pipeline/diagnose_brax_vs_mjx.py

Dedicated diagnostic pipeline answering:
  "Why did E(λ) win on Brax but lose on simple MJX tasks (HopperStand, FingerSpin)?"

Cache-aware:
  - Reads existing pipeline Stage 2 results from:
      <out_root>/brax/stage2_eval/data/cross_suite_summary.csv
      <out_root>/mjx_dmc_diag/stage2_eval/data/cross_suite_summary.csv
      (and optionally <out_root>/mjx_dmc_diag_normrew/ and <out_root>/mjx_locomotion/)
  - If `--run_missing` is passed, executes Stage 1 -> Select -> Stage 2 -> Consolidate
    for any missing suite before aggregating.

Writes self-contained diagnostics to `<diag_out_dir>` (default: results/pipeline/diagnostics_brax_vs_mjx/):
  - brax_vs_mjx_diagnostic_report.md  (side-by-side tables + automatic root-cause verdict)
  - brax_vs_mjx_diagnostics.csv       (flat CSV of all compared rows)
  - brax_vs_mjx_comparison.pdf        (2x2 vector PDF comparing r_rot, rho, VR, and v_aux skill)
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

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


def _to_float(v: Any) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def _fmt(v: float, nd: int = 3) -> str:
    return f"{v:.{nd}f}" if np.isfinite(v) else "N/A"


def _fmt_pct_gain(rel_ratio: float) -> str:
    if not np.isfinite(rel_ratio):
        return "N/A"
    return f"{(rel_ratio - 1.0) * 100.0:+.1f}%"


def _run_suite_if_missing(
    suite: str,
    out_root: str,
    configs_dir: str,
    normalize_rew: str | None = None,
    stage1_seeds: int | None = None,
    stage2_seeds: int | None = None,
) -> None:
    csv_path = os.path.join(out_root, suite, "stage2_eval", "data", "cross_suite_summary.csv")
    if os.path.exists(csv_path):
        print(f"[Cached] Found {csv_path}")
        return

    print(f"[Run Missing] Running full pipeline locally for suite='{suite}' (out_root={out_root})...")
    py = sys.executable

    s1_cmd = [py, os.path.join(_script_dir, "stage1_tune.py"), "--suite", suite, "--out_root", out_root]
    if normalize_rew is not None:
        s1_cmd += ["--normalize_rew", normalize_rew]
    if stage1_seeds is not None:
        s1_cmd += ["--n_seeds", str(stage1_seeds)]
    subprocess.run(s1_cmd, check=True)

    sel_cmd = [
        py,
        os.path.join(_script_dir, "select_configs.py"),
        "--suite",
        suite,
        "--out_root",
        out_root,
        "--configs_dir",
        configs_dir,
    ]
    subprocess.run(sel_cmd, check=True)

    s2_cmd = [
        py,
        os.path.join(_script_dir, "stage2_eval.py"),
        "--suite",
        suite,
        "--configs_dir",
        configs_dir,
        "--out_root",
        out_root,
    ]
    if normalize_rew is not None:
        s2_cmd += ["--normalize_rew", normalize_rew]
    if stage2_seeds is not None:
        s2_cmd += ["--n_seeds", str(stage2_seeds)]
    subprocess.run(s2_cmd, check=True)

    cons_cmd = [py, os.path.join(_script_dir, "stage2_consolidate.py"), "--suite", suite, "--out_root", out_root]
    subprocess.run(cons_cmd, check=True)


def _load_suite_csv(csv_path: str, label: str) -> list[dict[str, Any]]:
    if not os.path.exists(csv_path):
        return []
    rows: list[dict[str, Any]] = []
    with open(csv_path, "r", newline="") as f:
        for r in csv.DictReader(f):
            r = dict(r)
            r["source_label"] = label
            rows.append(r)
    return rows


def _index_rows(rows: list[dict[str, Any]]) -> dict[tuple[str, str, str, str, str], dict[str, Any]]:
    idx: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    for r in rows:
        idx[(r["source_label"], r["env"], r["eval_mode"], r["method"], r["tag"])] = r
    return idx


def _diagnose_env(
    r_rot_08: float,
    r_rot_095: float,
    vr_095: float,
    v_r2_e: float,
    aux_r2_e: float,
    aux_vs_v: float,
    gain_095: float,
) -> str:
    if np.isfinite(gain_095) and gain_095 > 1.01:
        return "**E(0.95) WINS** (no deficit after parity fix!)"
    if np.isfinite(aux_r2_e) and np.isfinite(v_r2_e) and (v_r2_e - aux_r2_e > 0.25 or (np.isfinite(aux_vs_v) and aux_vs_v < -0.25)):
        return "**Case B — `v_aux` Lag / Scale Mismatch** (`aux_r2 << v_r2`; test `NORMALIZE_REW=True`)"
    if np.isfinite(r_rot_095) and r_rot_095 < 0.25:
        return "**Case A — Low Rotation at λ=0.95** (`r_rot < 0.25`; TD already contracts cleanly, confirming theory)"
    if np.isfinite(r_rot_08) and r_rot_08 < 0.25:
        return "**Case A — Low Rotation even at λ=0.8** (`r_rot < 0.25`; low aliasing regime)"
    return "**Case C — High Rotation Yet E Trails** (inspect learning curves / critic LR)"


def _plot_comparison(summary_rows: list[dict[str, Any]], out_pdf: str, target_slice: str | None = None) -> None:
    if target_slice is not None:
        subset = [r for r in summary_rows if r["slice"] == target_slice]
    else:
        # Prefer lam=0.8 only if it covers BOTH brax and at least one mjx suite; else fall back to lam=0.0
        lam08 = [r for r in summary_rows if r["slice"] == "lam=0.8"]
        has_mjx_08 = any("mjx" in r["group"].lower() for r in lam08)
        subset = lam08 if (len(lam08) >= 2 and has_mjx_08) else [r for r in summary_rows if r["slice"] == "lam=0.0"]
    if len(subset) < 2:
        print(f"[Skip] Not enough comparison rows ({len(subset)}) for {out_pdf}")
        return

    labels = [f"{r['group']}\n({r['env']})" for r in subset]
    x = np.arange(len(labels))
    colors = [
        "#2563EB" if "brax" in r["group"].lower()
        else ("#059669" if "normrew" in r["group"].lower() else "#DC2626")
        for r in subset
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2))
    panels = [
        ("td_r_rot", "TD Rotation Ratio ($r_{\\mathrm{rot},c}$)", 0.25, "τ = 0.25 gate"),
        ("td_rho_c", "TD Gradient Aliasing ($\\rho_c$)", None, None),
        ("td_vr", "TD Return-to-TD Variance Ratio (VR)", None, None),
        ("e_gain_pct", "E vs. TD Relative AUC Gain (%)", 0.0, "Parity (0%)"),
    ]

    for ax, (col, ylabel, hline, hlabel) in zip(axes.flat, panels):
        vals = [r[col] if np.isfinite(r[col]) else 0.0 for r in subset]
        ax.bar(x, vals, color=colors, alpha=0.88, edgecolor="black", linewidth=0.6)
        if hline is not None:
            ax.axhline(hline, color="#475569", linestyle="--", linewidth=1.0, label=hlabel)
            ax.legend(fontsize=8, frameon=True)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.5, rotation=20, ha="right")
        ax.set_ylabel(ylabel, fontsize=9)
        ax.grid(axis="y", linestyle=":", alpha=0.45)

    slice_tag = subset[0]["slice"]
    fig.suptitle(f"Brax vs. MJX Diagnostic Comparison ({slice_tag})", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Saved {out_pdf}")


def _plot_per_env_lr_stage1(out_root: str, out_pdf: str) -> None:
    """
    Plots per-environment LR-tuned (gn=1.0) Stage 1 AUC & Final Return comparison
    for Brax (hopper, halfcheetah, walker2d, ant) vs. MJX (FingerSpin, HopperStand),
    eliminating 2-env global LR collisions (e.g., E(0) picking lr=1e-3 on HopperStand).
    """
    import pickle

    targets = [
        ("brax", "hopper"),
        ("brax", "halfcheetah"),
        ("brax", "walker2d"),
        ("brax", "ant"),
        ("mjx_dmc_diag", "FingerSpin"),
        ("mjx_dmc_diag", "HopperStand"),
    ]
    algos = [
        ("td_0", "TD(0)", "#0891b2"),
        ("e_0_v_aux", "E(0) (v_aux)", "#059669"),
        ("td_lambda", "TD(λ≤0.95)", "#2563eb"),
        ("e_lambda_v_aux", "E(λ≤0.95)", "#7c3aed"),
    ]

    def _best_per_env(suite: str, env: str, algo: str) -> tuple[float, float, str] | None:
        p = os.path.join(out_root, suite, "stage1_tune", env, algo, "sweep_metrics_all.pkl")
        if not os.path.exists(p):
            return None
        with open(p, "rb") as f:
            runs = pickle.load(f).get("runs", {}).get(env, {}).get(algo, {})
        best = None
        for tag, r in runs.items():
            params = r.get("params", {})
            gn = params.get("MAX_GRAD_NORM")
            if gn is not None and abs(float(gn) - 1.0) > 1e-6:
                continue
            lval = params.get("VALUE_LAMBDA", params.get("E_LAMBDA", 0.0))
            if lval is not None and float(lval) >= 1.0 - 1e-6:
                continue
            if best is None or r["auc_mean"] > best[0]:
                best = (float(r["auc_mean"]), float(r["final_mean"]), tag)
        return best

    valid_targets = []
    data: dict[tuple[str, str, str], tuple[float, float, str]] = {}
    for suite, env in targets:
        found_any = False
        for a_key, _, _ in algos:
            res = _best_per_env(suite, env, a_key)
            if res is not None:
                data[(suite, env, a_key)] = res
                found_any = True
        if found_any:
            valid_targets.append((suite, env))

    if len(valid_targets) < 2:
        print(f"[Skip] Not enough Stage 1 per-env data for {out_pdf}")
        return

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    x = np.arange(len(valid_targets))
    w = 0.19
    labels = [f"{s}\n({e})" for s, e in valid_targets]

    for panel_idx, (metric_idx, title) in enumerate([(0, "Normalized AUC (% of TD(λ≤0.95))"), (1, "Normalized Final Return (% of TD(λ≤0.95))")]):
        ax = axes[panel_idx]
        ax.axhline(100.0, color="#475569", linestyle="--", linewidth=1.0)
        for a_i, (a_key, a_lbl, color) in enumerate(algos):
            vals = []
            for suite, env in valid_targets:
                ref = data.get((suite, env, "td_lambda"))
                cur = data.get((suite, env, a_key))
                if ref is None or cur is None or abs(ref[metric_idx]) < 1e-8:
                    vals.append(np.nan)
                else:
                    vals.append((1.0 + (cur[metric_idx] - ref[metric_idx]) / abs(ref[metric_idx])) * 100.0)
            ax.bar(x + (a_i - 1.5) * w, vals, width=w, label=a_lbl, color=color, alpha=0.88, edgecolor="black", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8, rotation=18, ha="right")
        ax.set_ylabel(title, fontsize=9)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(axis="y", linestyle=":", alpha=0.45)
        if panel_idx == 0:
            ax.legend(fontsize=8, frameon=True, loc="best")

    fig.suptitle("Brax vs. MJX — Per-Environment Tuned LR (gn=1.0, Bootstrapped λ≤0.95)", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Saved {out_pdf}")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Diagnose Brax vs. MJX (HopperStand, FingerSpin) performance gap")
    p.add_argument("--out_root", type=str, default="results/pipeline")
    p.add_argument("--configs_dir", type=str, default="configs/tuned")
    p.add_argument("--diag_out_dir", type=str, default="results/pipeline/diagnostics_brax_vs_mjx")
    p.add_argument("--run_missing", action="store_true", help="Run Stage 1+2 locally for missing suites")
    p.add_argument("--stage1_seeds", type=int, default=None)
    p.add_argument("--stage2_seeds", type=int, default=None)
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    os.makedirs(args.diag_out_dir, exist_ok=True)

    if args.run_missing:
        _run_suite_if_missing("brax", args.out_root, args.configs_dir, stage1_seeds=args.stage1_seeds, stage2_seeds=args.stage2_seeds)
        _run_suite_if_missing("mjx_dmc_diag", args.out_root, args.configs_dir, stage1_seeds=args.stage1_seeds, stage2_seeds=args.stage2_seeds)

    sources = [
        ("brax", os.path.join(args.out_root, "brax", "stage2_eval", "data", "cross_suite_summary.csv")),
        ("mjx_dmc", os.path.join(args.out_root, "mjx_dmc", "stage2_eval", "data", "cross_suite_summary.csv")),
        ("mjx_dmc_diag", os.path.join(args.out_root, "mjx_dmc_diag", "stage2_eval", "data", "cross_suite_summary.csv")),
        ("mjx_dmc_normrew", os.path.join(args.out_root, "mjx_dmc_diag_normrew", "mjx_dmc_diag", "stage2_eval", "data", "cross_suite_summary.csv")),
        ("mjx_locomotion", os.path.join(args.out_root, "mjx_locomotion", "stage2_eval", "data", "cross_suite_summary.csv")),
    ]

    all_rows: list[dict[str, Any]] = []
    loaded_sources: list[str] = []
    for label, path in sources:
        rows = _load_suite_csv(path, label)
        if rows:
            all_rows.extend(rows)
            loaded_sources.append(label)
            print(f"[Loaded] {label}: {len(rows)} rows from {path}")
        else:
            print(f"[Not Found] {label}: {path}")

    if not all_rows:
        raise FileNotFoundError(
            f"No Stage 2 cross_suite_summary.csv files found under {args.out_root}. "
            f"Run submit_brax_vs_mjx_diag.sh or pass --run_missing."
        )

    idx = _index_rows(all_rows)
    # Build per-(source, env, slice) diagnostic comparison rows
    slices = [
        ("global_e_vs_td", "global", "td_lambda", "e_lambda_v_aux", "global", "rel_auc_vs_td_lambda"),
        ("global_rot_vs_td", "global", "td_lambda", "e_lambda_rot_gated", "global", "rel_auc_vs_td_lambda"),
        ("lam=0.0", "global", "td_0", "e_0_v_aux", "global", "rel_auc_vs_td0"),
        ("lam=0.4", "per_lambda", "td_lambda", "e_lambda_v_aux", "lam=0.4", "rel_auc_vs_matched_td"),
        ("lam=0.8", "per_lambda", "td_lambda", "e_lambda_v_aux", "lam=0.8", "rel_auc_vs_matched_td"),
        ("lam=0.95", "per_lambda", "td_lambda", "e_lambda_v_aux", "lam=0.95", "rel_auc_vs_matched_td"),
    ]

    # Focus envs: Brax 'hopper' + Brax mean, plus all MJX envs
    summary_rows: list[dict[str, Any]] = []
    for label in loaded_sources:
        envs = sorted(set(r["env"] for r in all_rows if r["source_label"] == label))
        target_envs = ["hopper", "halfcheetah", "walker2d", "ant"] if label == "brax" else envs
        target_envs = [e for e in target_envs if e in envs]

        for env in target_envs:
            for sl_name, mode, td_m, e_m, tag, rel_col in slices:
                td_r = idx.get((label, env, mode, td_m, tag))
                e_r = idx.get((label, env, mode, e_m, tag))
                if td_r is None or e_r is None:
                    continue
                rel_ratio = _to_float(e_r.get(rel_col))
                summary_rows.append(
                    {
                        "group": label,
                        "env": env,
                        "slice": sl_name,
                        "td_auc": _to_float(td_r.get("auc_mean")),
                        "e_auc": _to_float(e_r.get("auc_mean")),
                        "rel_ratio": rel_ratio,
                        "e_gain_pct": (rel_ratio - 1.0) * 100.0 if np.isfinite(rel_ratio) else float("nan"),
                        "td_r_rot": _to_float(td_r.get("diag_r_rot_c_mean")),
                        "td_rho_c": _to_float(td_r.get("diag_rho_c_mean")),
                        "td_vr": _to_float(td_r.get("diag_ret_var_ratio_mean")),
                        "td_v_r2": _to_float(td_r.get("diag_v_r2_mean")),
                        "e_v_r2": _to_float(e_r.get("diag_v_r2_mean")),
                        "e_aux_r2": _to_float(e_r.get("diag_aux_r2_mean")),
                        "e_aux_vs_v": _to_float(e_r.get("diag_aux_vs_v_mean")),
                    }
                )

    csv_out = os.path.join(args.diag_out_dir, "brax_vs_mjx_diagnostics.csv")
    if summary_rows:
        with open(csv_out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"[CSV] Wrote {len(summary_rows)} rows -> {csv_out}")

    # Build Markdown Diagnostic Report
    md: list[str] = [
        "# Brax vs. MJX Diagnostic Report (Rotation, Aliasing, Variance & `v_aux` Lag)",
        "",
        f"- **Loaded Suites:** `{', '.join(loaded_sources)}`",
        "- **Question:** Why did $E(\\lambda)$ win on Brax but lose on simple MJX tasks (`HopperStand`, `FingerSpin`)?",
        "",
        "## 1. Per-Environment Automated Diagnosis Verdict",
        "",
        "| Suite | Environment | Gain @ λ=0.0 | Gain @ λ=0.8 | Gain @ λ=0.95 | `r_rot` (0.8 / 0.95) | `v_r2` / `aux_r2` (0.95) | Diagnosis |",
        "|:---|:---|:---:|:---:|:---:|:---:|:---:|:---|",
    ]

    row_map = {(r["group"], r["env"], r["slice"]): r for r in summary_rows}
    seen_pairs = sorted(set((r["group"], r["env"]) for r in summary_rows))
    for grp, env in seen_pairs:
        r0 = row_map.get((grp, env, "lam=0.0"), {})
        r8 = row_map.get((grp, env, "lam=0.8"), {})
        r95 = row_map.get((grp, env, "lam=0.95"), {})
        verdict = _diagnose_env(
            r_rot_08=r8.get("td_r_rot", float("nan")),
            r_rot_095=r95.get("td_r_rot", float("nan")),
            vr_095=r95.get("td_vr", float("nan")),
            v_r2_e=r95.get("e_v_r2", float("nan")),
            aux_r2_e=r95.get("e_aux_r2", float("nan")),
            aux_vs_v=r95.get("e_aux_vs_v", float("nan")),
            gain_095=r95.get("rel_ratio", float("nan")),
        )
        md.append(
            f"| `{grp}` | `{env}` | {_fmt_pct_gain(r0.get('rel_ratio', float('nan')))} | "
            f"{_fmt_pct_gain(r8.get('rel_ratio', float('nan')))} | "
            f"{_fmt_pct_gain(r95.get('rel_ratio', float('nan')))} | "
            f"{_fmt(r8.get('td_r_rot', float('nan')), 2)} / {_fmt(r95.get('td_r_rot', float('nan')), 2)} | "
            f"{_fmt(r95.get('e_v_r2', float('nan')), 2)} / {_fmt(r95.get('e_aux_r2', float('nan')), 2)} | {verdict} |"
        )

    md.extend(
        [
            "",
            "## 2. Full Side-by-Side Diagnostic Table",
            "",
            "| Suite | Env | Slice | TD AUC | E AUC | E Gain | TD `r_rot` | TD `ρ_c` | TD `VR` | TD `v_R²` | E `v_R²` | E `aux_R²` | `aux_vs_v` |",
            "|:---|:---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in summary_rows:
        md.append(
            f"| `{r['group']}` | `{r['env']}` | `{r['slice']}` | {_fmt(r['td_auc'], 1)} | {_fmt(r['e_auc'], 1)} | "
            f"{_fmt_pct_gain(r['rel_ratio'])} | {_fmt(r['td_r_rot'], 2)} | {_fmt(r['td_rho_c'], 2)} | "
            f"{_fmt(r['td_vr'], 0)} | {_fmt(r['td_v_r2'], 2)} | {_fmt(r['e_v_r2'], 2)} | "
            f"{_fmt(r['e_aux_r2'], 2)} | {_fmt(r['e_aux_vs_v'], 2)} |"
        )

    md_path = os.path.join(args.diag_out_dir, "brax_vs_mjx_diagnostic_report.md")
    with open(md_path, "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"[Report] Wrote {md_path}")

    _plot_comparison(summary_rows, os.path.join(args.diag_out_dir, "brax_vs_mjx_comparison.pdf"), target_slice="global_e_vs_td")
    _plot_comparison(summary_rows, os.path.join(args.diag_out_dir, "brax_vs_mjx_comparison_rot_gated.pdf"), target_slice="global_rot_vs_td")
    _plot_comparison(summary_rows, os.path.join(args.diag_out_dir, "brax_vs_mjx_comparison_lam0.pdf"), target_slice="lam=0.0")
    _plot_comparison(summary_rows, os.path.join(args.diag_out_dir, "brax_vs_mjx_comparison_lam0p8.pdf"), target_slice="lam=0.8")
    _plot_per_env_lr_stage1(args.out_root, os.path.join(args.diag_out_dir, "brax_vs_mjx_per_env_lr.pdf"))


if __name__ == "__main__":
    main()
