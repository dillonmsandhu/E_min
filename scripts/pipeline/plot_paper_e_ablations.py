#!/usr/bin/env python3
"""
scripts/pipeline/plot_paper_e_ablations.py

Generates publication-ready ablation plots and Markdown/LaTeX tables across
brax_traj_mb, gymnax, and minatar for:
  1. Start Anchor Ablation:
       `paper_anchor_e_*` ("E (Anchor)") vs. `paper_e_*` ("E (No Anchor)")
  2. Formulation Ablation (Old vs. New):
       `e_*` ("pre_12_23_E", 2x Dirichlet) vs. `paper_anchor_e_*` ("paper_E", exact 0.25*c_lambda + episodic anchor)

Reads directly from per-env Stage 2 pickles (`results/pipeline/<suite>/stage2_eval/data/per_env/`)
so it is invariant to which `--algos` subset was used for the main suite plots.

Outputs to: `results/pipeline/ablations_paper_e/`
"""

from __future__ import annotations

import glob
import os
import pickle
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["axes.linewidth"] = 0.8

SUITES_CONFIG = [
    ("brax_traj_mb", "Brax Traj-MB", "e_lambda_exact", "paper_e_lambda_exact", "paper_anchor_e_lambda_exact"),
    ("gymnax",       "Gymnax",       "e_lambda_v_aux", "paper_e_lambda_v_aux", "paper_anchor_e_lambda_v_aux"),
    ("minatar",      "MinAtar",      "e_lambda_v_aux", "paper_e_lambda_v_aux", "paper_anchor_e_lambda_v_aux"),
]


def load_suite_per_env_runs(out_root: str, suite: str, mode: str) -> dict[str, dict[str, dict[str, Any]]]:
    """Loads and merges all per-env pickles for `mode` in {'global', 'per_lambda'}."""
    per_env_dir = os.path.join(out_root, suite, "stage2_eval", "data", "per_env")
    pkls = sorted(glob.glob(os.path.join(per_env_dir, f"*_{mode}.pkl")))
    if not pkls:
        raise FileNotFoundError(f"No {mode} pickles found in {per_env_dir}")
    merged: dict[str, dict[str, dict[str, Any]]] = {}
    for p in pkls:
        with open(p, "rb") as f:
            payload = pickle.load(f)
        for env, env_dict in payload.get("runs", {}).items():
            merged.setdefault(env, {})
            for method, tag_dict in env_dict.items():
                merged[env].setdefault(method, {})
                merged[env][method].update(tag_dict)
    return merged


def _extract_lambda(res: dict[str, Any]) -> float | None:
    params = res.get("params", {})
    for k in ("E_LAMBDA", "VALUE_LAMBDA", "TDRC_LAMBDA", "BSMC_LAMBDA"):
        if k in params and params[k] is not None:
            return float(params[k])
    return None


def _signed_pct(val: float, ref: float) -> float:
    if not (np.isfinite(val) and np.isfinite(ref)) or abs(ref) < 1e-8:
        return float("nan")
    return 100.0 * (1.0 + (val - ref) / abs(ref))


def compute_iqm(vals: list[float] | np.ndarray) -> float:
    a = np.sort(np.asarray(vals, dtype=np.float64))
    a = a[np.isfinite(a)]
    if a.size == 0:
        return float("nan")
    if a.size < 4:
        return float(a.mean())
    lo = int(np.floor(0.25 * a.size))
    hi = int(np.ceil(0.75 * a.size))
    return float(a[lo:hi].mean())


def compute_wtl(c_vals: list[float], r_vals: list[float], tol: float = 0.01) -> tuple[int, int, int]:
    w = t = l = 0
    for c, r in zip(c_vals, r_vals):
        diff = (c - r) / max(abs(r), 1e-8)
        if diff > tol:
            w += 1
        elif diff < -tol:
            l += 1
        else:
            t += 1
    return w, t, l


def _get_single_auc(env_dict: dict[str, Any], method: str) -> tuple[float, float, float | None]:
    tag_dict = env_dict.get(method, {})
    if not tag_dict:
        return float("nan"), float("nan"), None
    res = next(iter(tag_dict.values()))
    return float(res["auc_mean"]), float(res["final_mean"]), _extract_lambda(res)


def _get_lambda_auc(env_dict: dict[str, Any], method: str, target_lam: float) -> float:
    tag_dict = env_dict.get(method, {})
    for res in tag_dict.values():
        lv = _extract_lambda(res)
        if lv is not None and abs(lv - target_lam) < 1e-6:
            return float(res["auc_mean"])
    return float("nan")


def save_table_md_tex(df: pd.DataFrame, title: str, out_stem: str) -> None:
    md_path = f"{out_stem}.md"
    tex_path = f"{out_stem}.tex"
    with open(md_path, "w") as f:
        f.write(f"# {title}\n\n")
        f.write(df.to_markdown(index=False))
        f.write("\n")
    with open(tex_path, "w") as f:
        f.write(f"% {title}\n")
        f.write(df.to_latex(index=False, escape=True))
    print(f"[Table] Saved -> {md_path} & {tex_path}")


def run_ablation(
    out_root: str,
    out_dir: str,
    ablation_name: str,
    title: str,
    label_a_e0: str,
    label_b_e0: str,
    label_a_elam: str,
    label_b_elam: str,
    color_a: str,
    color_b: str,
    method_pair_fn,
) -> None:
    """
    Runs a two-variant ablation (Variant A vs. Variant B) for both E(0) and E(λ)
    across all 3 suites, producing:
      - Summary table (MD + LaTeX)
      - 2-panel summary bar figure (Suite IQM vs. TD(λ) for E(0) and E(λ))
      - Per-environment paired delta figure (% change of Variant B over Variant A)
      - Per-λ matched IQM curves across suites
    """
    summary_rows = []
    per_env_rows = []
    suite_plot_data: list[dict[str, Any]] = []
    per_lam_data: dict[str, dict[str, list[float]]] = {}

    for suite, suite_lbl, e_lam_old, p_lam, pa_lam in SUITES_CONFIG:
        g_runs = load_suite_per_env_runs(out_root, suite, "global")
        pl_runs = load_suite_per_env_runs(out_root, suite, "per_lambda")
        envs = sorted(g_runs.keys())

        (a0, b0), (al, bl) = method_pair_fn(e_lam_old, p_lam, pa_lam)

        td_aucs = [_get_single_auc(g_runs[e], "td_lambda")[0] for e in envs]
        a0_aucs = [_get_single_auc(g_runs[e], a0)[0] for e in envs]
        b0_aucs = [_get_single_auc(g_runs[e], b0)[0] for e in envs]
        al_aucs = [_get_single_auc(g_runs[e], al)[0] for e in envs]
        bl_aucs = [_get_single_auc(g_runs[e], bl)[0] for e in envs]

        lam_a = _get_single_auc(g_runs[envs[0]], al)[2]
        lam_b = _get_single_auc(g_runs[envs[0]], bl)[2]

        iqm_a0_td = compute_iqm([_signed_pct(c, r) for c, r in zip(a0_aucs, td_aucs)])
        iqm_b0_td = compute_iqm([_signed_pct(c, r) for c, r in zip(b0_aucs, td_aucs)])
        iqm_al_td = compute_iqm([_signed_pct(c, r) for c, r in zip(al_aucs, td_aucs)])
        iqm_bl_td = compute_iqm([_signed_pct(c, r) for c, r in zip(bl_aucs, td_aucs)])

        w0, t0, l0 = compute_wtl(b0_aucs, a0_aucs)
        wl, tl, ll = compute_wtl(bl_aucs, al_aucs)
        iqm_b0_vs_a0 = compute_iqm([_signed_pct(b, a) for a, b in zip(a0_aucs, b0_aucs)])
        iqm_bl_vs_al = compute_iqm([_signed_pct(b, a) for a, b in zip(al_aucs, bl_aucs)])

        col_a = label_a_e0.replace("(0)", "")
        col_b = label_b_e0.replace("(0)", "")
        summary_rows.append({
            "Suite": f"{suite_lbl} (N={len(envs)})",
            "Regime": "E(0)",
            f"{col_a} (% TD(λ))": f"{iqm_a0_td:.1f}%",
            f"{col_b} (% TD(λ))": f"{iqm_b0_td:.1f}%",
            "Δ IQM (B − A)": f"{iqm_b0_td - iqm_a0_td:+.1f}%",
            "B vs A (W/T/L)": f"{w0}W/{t0}T/{l0}L",
            "H2H IQM (B/A)": f"{iqm_b0_vs_a0:.1f}%",
        })
        summary_rows.append({
            "Suite": f"{suite_lbl} (N={len(envs)})",
            "Regime": f"E(λ) [{lam_a:g} vs {lam_b:g}]",
            f"{col_a} (% TD(λ))": f"{iqm_al_td:.1f}%",
            f"{col_b} (% TD(λ))": f"{iqm_bl_td:.1f}%",
            "Δ IQM (B − A)": f"{iqm_bl_td - iqm_al_td:+.1f}%",
            "B vs A (W/T/L)": f"{wl}W/{tl}T/{ll}L",
            "H2H IQM (B/A)": f"{iqm_bl_vs_al:.1f}%",
        })

        suite_plot_data.append({
            "suite": suite,
            "label": f"{suite_lbl}\n(N={len(envs)})",
            "a0": iqm_a0_td, "b0": iqm_b0_td, "wtl0": f"{w0}W/{t0}T/{l0}L",
            "al": iqm_al_td, "bl": iqm_bl_td, "wtll": f"{wl}W/{tl}T/{ll}L",
            "lam_a": lam_a, "lam_b": lam_b,
        })

        for e, a0v, b0v, alv, blv in zip(envs, a0_aucs, b0_aucs, al_aucs, bl_aucs):
            per_env_rows.append({
                "Suite": suite_lbl,
                "Env": e,
                "delta_e0_pct": _signed_pct(b0v, a0v) - 100.0,
                "delta_elam_pct": _signed_pct(blv, alv) - 100.0,
                f"{label_a_e0}": round(a0v, 2),
                f"{label_b_e0}": round(b0v, 2),
                f"{label_a_elam}": round(alv, 2),
                f"{label_b_elam}": round(blv, 2),
            })

        # Per-lambda matched IQM vs TD(lambda) at same lambda (including lambda=0 from global)
        lams = [0.0, 0.4, 0.8, 0.95]
        iqms_a, iqms_b = [], []
        for lv in lams:
            if lv == 0.0:
                td0_aucs = [_get_single_auc(g_runs[e], "td_0")[0] for e in envs]
                iqms_a.append(compute_iqm([_signed_pct(c, r) for c, r in zip(a0_aucs, td0_aucs)]))
                iqms_b.append(compute_iqm([_signed_pct(c, r) for c, r in zip(b0_aucs, td0_aucs)]))
            else:
                r_l = [_get_lambda_auc(pl_runs[e], "td_lambda", lv) for e in envs]
                a_l = [_get_lambda_auc(pl_runs[e], al, lv) for e in envs]
                b_l = [_get_lambda_auc(pl_runs[e], bl, lv) for e in envs]
                iqms_a.append(compute_iqm([_signed_pct(c, r) for c, r in zip(a_l, r_l)]))
                iqms_b.append(compute_iqm([_signed_pct(c, r) for c, r in zip(b_l, r_l)]))
        per_lam_data[suite_lbl] = {"lams": lams, "a": iqms_a, "b": iqms_b}

    # Save tables
    df_sum = pd.DataFrame(summary_rows)
    save_table_md_tex(df_sum, title, os.path.join(out_dir, f"{ablation_name}_summary"))

    df_env = pd.DataFrame(per_env_rows)
    save_table_md_tex(
        df_env.drop(columns=["delta_e0_pct", "delta_elam_pct"]),
        f"{title} — Per-Environment AUC",
        os.path.join(out_dir, f"{ablation_name}_per_env"),
    )

    # Figure 1: 2-panel Suite IQM Bar Comparison (E(0) left, E(λ) right)
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    x = np.arange(len(suite_plot_data))
    w = 0.34

    for ax, ka, kb, kwtl, la, lb, sub_title in [
        (ax0, "a0", "b0", "wtl0", label_a_e0, label_b_e0, "One-Step E(0)"),
        (ax1, "al", "bl", "wtll", label_a_elam, label_b_elam, "Multi-Step E(λ)"),
    ]:
        va = [d[ka] for d in suite_plot_data]
        vb = [d[kb] for d in suite_plot_data]
        bars_a = ax.bar(x - w / 2, va, width=w, color=color_a, alpha=0.88, edgecolor="black", lw=0.6, label=la)
        bars_b = ax.bar(x + w / 2, vb, width=w, color=color_b, alpha=0.92, edgecolor="black", lw=0.6, label=lb)
        ax.axhline(100.0, color="#475569", linestyle="--", lw=1.1, label="TD(λ) = 100%")
        for xi, a_v, b_v, d in zip(x, va, vb, suite_plot_data):
            ax.text(xi - w / 2, a_v + 0.5, f"{a_v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
            ax.text(xi + w / 2, b_v + 0.5, f"{b_v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
            ax.text(xi, max(a_v, b_v) + 3.2, f"B vs A: {d[kwtl]}", ha="center", va="bottom", fontsize=7.8, color="#334155")
        ax.set_xticks(x)
        ax.set_xticklabels([d["label"] for d in suite_plot_data], fontsize=9.5, fontweight="bold")
        ax.set_title(sub_title, fontsize=11, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(loc="upper right", fontsize=8.5, framealpha=0.92)
    ax0.set_ylabel("IQM Normalized AUC (% of TD(λ))", fontsize=10, fontweight="bold")
    all_vals = [d[k] for d in suite_plot_data for k in ("a0", "b0", "al", "bl")]
    ax0.set_ylim(min(90.0, min(all_vals) - 4.0), max(all_vals) + 8.0)
    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    for ext in ("pdf", "png"):
        plt.savefig(os.path.join(out_dir, f"{ablation_name}_suite_iqm.{ext}"), bbox_inches="tight", dpi=300)
    plt.close()

    # Figure 2: Per-λ Matched IQM Curves across the 3 Suites
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8))
    for ax, (suite_lbl, pdata) in zip(axes, per_lam_data.items()):
        lams = pdata["lams"]
        ax.plot(lams, pdata["a"], marker="s", lw=2.2, ls="--", color=color_a, label=label_a_elam)
        ax.plot(lams, pdata["b"], marker="o", lw=2.4, ls="-", color=color_b, label=label_b_elam)
        ax.axhline(100.0, color="#64748b", ls=":", lw=1.1, label="Matched TD(λ) = 100%")
        ax.set_title(suite_lbl, fontsize=11, fontweight="bold")
        ax.set_xticks(lams)
        ax.set_xticklabels(["0", "0.4", "0.8", "0.95"])
        ax.set_xlabel("Matched λ")
        ax.grid(True, alpha=0.28)
        ax.legend(loc="best", fontsize=8.0)
    axes[0].set_ylabel("IQM AUC (% of Matched TD(λ))", fontsize=9.5, fontweight="bold")
    fig.suptitle(f"{title} — Per-λ Matched Performance", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    for ext in ("pdf", "png"):
        plt.savefig(os.path.join(out_dir, f"{ablation_name}_per_lambda.{ext}"), bbox_inches="tight", dpi=300)
    plt.close()

    # Figure 3: Per-Env Relative Difference (% change of B over A) for Brax + MinAtar + key Gymnax envs
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.0, 6.2), sharey=True)
    # Clip extreme MountainCarContinuous ratio for clean axis readability while annotating exact value
    df_p = df_env.copy()
    df_p["y_label"] = df_p["Suite"] + " | " + df_p["Env"]
    df_p = df_p.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(df_p))

    for ax, col, sub_title in [
        (ax0, "delta_e0_pct", f"E(0): % Change ({label_b_e0} vs. {label_a_e0})"),
        (ax1, "delta_elam_pct", f"E(λ): % Change ({label_b_elam} vs. {label_a_elam})"),
    ]:
        raw = df_p[col].to_numpy(dtype=float)
        clipped = np.clip(raw, -35.0, 35.0)
        colors = [color_b if v > 1.0 else (color_a if v < -1.0 else "#94a3b8") for v in raw]
        ax.barh(y, clipped, color=colors, alpha=0.88, edgecolor="black", lw=0.4)
        ax.axvline(0.0, color="black", lw=0.9)
        ax.axvspan(-1.0, 1.0, color="#e2e8f0", alpha=0.45, zorder=0)
        for yi, rv, cv in zip(y, raw, clipped):
            if np.isfinite(rv) and abs(rv) >= 1.0:
                offset = 0.6 if cv >= 0 else -0.6
                ha = "left" if cv >= 0 else "right"
                ax.text(cv + offset, yi, f"{rv:+.1f}%", va="center", ha=ha, fontsize=7.2, fontweight="bold")
        ax.set_xlim(-42.0, 42.0)
        ax.set_xlabel("% AUC Change (clipped at ±35%; grey band = ±1% tie)")
        ax.set_title(sub_title, fontsize=10.5, fontweight="bold")
        ax.grid(True, axis="x", alpha=0.25)

    ax0.set_yticks(y)
    ax0.set_yticklabels(df_p["y_label"], fontsize=8.0)
    fig.suptitle(f"{title} — Per-Environment Relative Change", fontsize=12.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    for ext in ("pdf", "png"):
        plt.savefig(os.path.join(out_dir, f"{ablation_name}_per_env_delta.{ext}"), bbox_inches="tight", dpi=300)
    plt.close()
    print(f"[Plots] Saved {ablation_name} figures -> {out_dir}")


def main() -> None:
    out_root = "results/pipeline"
    out_dir = os.path.join(out_root, "ablations_paper_e")
    os.makedirs(out_dir, exist_ok=True)

    # Ablation 1: Start Anchor vs. No Anchor
    run_ablation(
        out_root=out_root,
        out_dir=out_dir,
        ablation_name="ablation_1_anchor_vs_no_anchor",
        title="Ablation 1: Episodic Start Anchor vs. No Start Anchor (Exact Paper E)",
        label_a_e0="E(0) (No Anchor)",
        label_b_e0="E(0) (Anchor)",
        label_a_elam="E(λ) (No Anchor)",
        label_b_elam="E(λ) (Anchor)",
        color_a="#94a3b8",
        color_b="#7c3aed",
        method_pair_fn=lambda e_old, p_lam, pa_lam: (("paper_e_0_v_aux", "paper_anchor_e_0_v_aux"), (p_lam, pa_lam)),
    )

    # Ablation 2: Old Version (pre_12_23_E) vs. New Version (paper_E)
    run_ablation(
        out_root=out_root,
        out_dir=out_dir,
        ablation_name="ablation_2_pre_12_23_vs_paper_e",
        title="Ablation 2: pre_12_23_E (2× Dirichlet) vs. paper_E (Exact Paper + Anchor)",
        label_a_e0="pre_12_23_E(0)",
        label_b_e0="paper_E(0)",
        label_a_elam="pre_12_23_E(λ)",
        label_b_elam="paper_E(λ)",
        color_a="#f59e0b",
        color_b="#059669",
        method_pair_fn=lambda e_old, p_lam, pa_lam: (("e_0_v_aux", "paper_anchor_e_0_v_aux"), (e_old, pa_lam)),
    )


if __name__ == "__main__":
    main()
