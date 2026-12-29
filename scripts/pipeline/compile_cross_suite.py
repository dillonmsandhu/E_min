#!/usr/bin/env python3
"""
scripts/pipeline/compile_cross_suite.py

Compiles Stage 2 `cross_suite_summary.csv` files across ALL completed suites
(brax, mjx_locomotion, octax, minatar, gymnax) and generates publication-ready
vector PDF scatter plots & aggregate tables:
  1. Rotation Ratio (r_rot,c) vs. Relative Performance (E vs. TD) across ALL envs
  2. Gradient Aliasing (ρ_c) vs. Relative Performance (E vs. TD) across ALL envs
  3. Per-λ Cross-Suite Trend (r_rot,c and E-vs-TD gain as a function of λ)
  4. Master CSV: results/pipeline/cross_suite/all_suites_summary.csv
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import pickle
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

SUITE_STYLES: dict[str, dict[str, str]] = {
    "brax": {"label": "Brax (γ=0.99)", "color": "#1D4ED8", "marker": "o"},
    "brax_traj_mb": {"label": "Brax Traj-MB (γ=0.99)", "color": "#4F46E5", "marker": "p"},
    "mjx_locomotion": {"label": "MJX Locomotion (γ=0.97)", "color": "#EC4899", "marker": "s"},
    "mjx_dmc": {"label": "MJX DMC (γ=0.995)", "color": "#9333EA", "marker": "v"},
    "mjx_dmc_diag": {"label": "MJX DMC Diag (γ=0.995)", "color": "#A855F7", "marker": "v"},
    "octax": {"label": "Octax (Visual)", "color": "#0891B2", "marker": "^"},
    "minatar": {"label": "MinAtar (Visual)", "color": "#D97706", "marker": "D"},
    "minatar_pooled": {"label": "MinAtar Pooled CNN (Ablation)", "color": "#92400E", "marker": "X"},
    "gymnax": {"label": "Gymnax (Diagnostic)", "color": "#16A34A", "marker": "P"},
    "atari": {"label": "Atari-5 (Sticky)", "color": "#0284C7", "marker": "H"},
}

DEFAULT_AGG_EXCLUDE_SUITES: tuple[str, ...] = ("mjx_dmc_diag", "brax_traj_mb")
LAMBDA_DEPENDENT_METHODS: frozenset[str] = frozenset({
    "td_lambda",
    "live_td_lambda",
    "tdc_lambda",
    "tdrc_lambda",
    "e_lambda_v_aux",
    "e_lambda_exact",
    "pre_12_23_e_lambda_v_aux",
    "pre_12_23_e_lambda_exact",
    "paper_e_lambda_v_aux",
    "paper_e_lambda_exact",
    "paper_anchor_e_lambda_v_aux",
    "paper_anchor_e_lambda_exact",
    "e_lambda_rot_gated",
    "bsmc_v_aux",
    "sarsa_lambda",
})


def _to_float(val: Any) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return float("nan")


def load_all_csvs(
    out_root: str,
    suites: list[str] | None = None,
    use_paper_anchor_e: bool = False,
) -> list[dict[str, Any]]:
    pattern = os.path.join(out_root, "*", "stage2_eval", "data", "cross_suite_summary.csv")
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No cross_suite_summary.csv files found matching: {pattern}")

    rows: list[dict[str, Any]] = []
    for path in paths:
        dir_suite = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(path))))
        if suites and dir_suite not in suites:
            continue
        with open(path, "r", newline="") as f:
            reader = csv.DictReader(f)
            for r in reader:
                if r["suite"] != dir_suite:
                    continue
                if suites and r["suite"] not in suites:
                    continue
                if use_paper_anchor_e:
                    m = r["method"]
                    if m in ("e_0_v_aux", "e_lambda_v_aux", "e_lambda_exact",
                             "paper_e_0_v_aux", "paper_e_lambda_v_aux", "paper_e_lambda_exact"):
                        continue
                    if m == "paper_anchor_e_0_v_aux":
                        r = {**r, "method": "e_0_v_aux"}
                    elif m == "paper_anchor_e_lambda_v_aux":
                        r = {**r, "method": "e_lambda_v_aux"}
                    elif m == "paper_anchor_e_lambda_exact":
                        r = {**r, "method": "e_lambda_exact"}
                        rows.append(r)
                        # Also alias as e_lambda_v_aux when brax_traj_mb is explicitly requested in cross-suite items
                        if suites and "brax_traj_mb" in suites and r["suite"] == "brax_traj_mb":
                            rows.append({**r, "method": "e_lambda_v_aux"})
                        continue
                rows.append(r)
    return rows


def _plot_diagnostic_scatter(
    rows: list[dict[str, Any]],
    x_col: str,
    x_label: str,
    y_col: str,
    y_label: str,
    e_method: str,
    td_method: str,
    eval_mode: str,
    title: str,
    out_pdf: str,
    filter_tag: str | None = None,
) -> None:
    """
    Plots x = TD diagnostic (e.g., diag_r_rot_c_mean of TD) vs.
          y = E relative performance vs. TD (e.g., rel_auc_vs_td_lambda)
    across all environments from all available suites.
    """
    # Index TD diagnostics by (suite, env, tag)
    td_lookup: dict[tuple[str, str, str], dict[str, Any]] = {}
    for r in rows:
        if r["eval_mode"] != eval_mode or r["method"] != td_method:
            continue
        if filter_tag is not None and r["tag"] != filter_tag:
            continue
        td_lookup[(r["suite"], r["env"], r["tag"])] = r

    pts: list[tuple[str, str, float, float]] = []
    for r in rows:
        if r["eval_mode"] != eval_mode or r["method"] != e_method:
            continue
        if filter_tag is not None and r["tag"] != filter_tag:
            continue
        td_row = td_lookup.get((r["suite"], r["env"], r["tag"]))
        if td_row is None:
            continue
        x = _to_float(td_row.get(x_col))
        y = _to_float(r.get(y_col))
        if np.isfinite(x) and np.isfinite(y):
            pts.append((r["suite"], r["env"], x, y))

    if len(pts) < 2:
        print(f"[Skip] Not enough finite points ({len(pts)}) for {out_pdf}")
        return

    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.axhline(1.0, color="#6B7280", linestyle="--", linewidth=1.0, alpha=0.8, label="Parity (E = TD)")

    xs_all = np.array([p[2] for p in pts], dtype=np.float64)
    ys_all = np.array([p[3] for p in pts], dtype=np.float64)

    for suite in sorted(set(p[0] for p in pts)):
        style = SUITE_STYLES.get(suite, {"label": suite, "color": "#111827", "marker": "o"})
        sub = [p for p in pts if p[0] == suite]
        sx = [p[2] for p in sub]
        sy = [p[3] for p in sub]
        ax.scatter(
            sx,
            sy,
            c=style["color"],
            marker=style["marker"],
            s=64,
            alpha=0.88,
            edgecolors="white",
            linewidths=0.6,
            label=f"{style['label']} (n={len(sub)})",
            zorder=3,
        )
        for _, env, xv, yv in sub:
            short_env = env.replace("JoystickFlatTerrain", "").replace("-MinAtar", "").replace("-misc", "")
            ax.annotate(
                short_env,
                (xv, yv),
                fontsize=6.5,
                alpha=0.78,
                xytext=(3, 3),
                textcoords="offset points",
            )

    rho, p_rho = spearmanr(xs_all, ys_all)
    r_val, p_r = pearsonr(xs_all, ys_all)
    ax.set_title(
        f"{title}\nSpearman ρ = {rho:+.2f} (p={p_rho:.3g}) | Pearson r = {r_val:+.2f} (p={p_r:.3g}) | N = {len(pts)}",
        fontsize=10.5,
        pad=10,
    )
    ax.set_xlabel(x_label, fontsize=10)
    ax.set_ylabel(y_label, fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(frameon=True, fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Saved {out_pdf} (N={len(pts)}, Spearman ρ={rho:+.3f})")


def _iqm(vals: list[float] | np.ndarray) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    if arr.size < 4:
        return float(np.mean(arr))
    arr_s = np.sort(arr)
    q1 = int(np.floor(0.25 * arr_s.size))
    q3 = int(np.ceil(0.75 * arr_s.size))
    trimmed = arr_s[q1:q3]
    return float(np.mean(trimmed)) if trimmed.size > 0 else float(np.mean(arr_s))


def _short_env(env: str) -> str:
    return (
        env.replace("JoystickFlatTerrain", "")
        .replace("-MinAtar", "")
        .replace("-misc", "")
        .replace("-bsuite", "")
        .replace("-v5", "")
        .replace("inverted_double_pendulum", "inv_dbl_pend")
        .replace("inverted_pendulum", "inv_pendulum")
        .replace("MountainCarContinuous-v0", "MtnCarCont")
        .replace("MountainCar-v0", "MountainCar")
        .replace("DiscountingChain", "DiscChain")
    )


def _signed_ratio(val: float, ref: float) -> float:
    if not (np.isfinite(val) and np.isfinite(ref)) or abs(ref) < 1e-8:
        return float("nan")
    return (val / ref) if ref > 0 else (2.0 - val / ref)


def _plot_item1_pair(
    pts: list[tuple[str, str, float]],
    out_pdf: str,
    title: str,
    ratio_label: str,
    baseline_label: str,
    y_floor: float = 0.80,
    y_cap: float = 1.45,
    x_floor: float = 0.84,
    x_cap: float = 1.45,
    suite_legend_labels: dict[str, str] | None = None,
) -> None:
    """
    Generic 2-panel Item 1 plot:
      - Left: Box-and-whisker + overlaid env points by suite & All Envs (IQM & Median marked)
      - Right: Sorted horizontal bar chart of every environment colored by suite
    """
    if not pts:
        print(f"[Skip] No finite points for {out_pdf}")
        return

    suites_present = [s for s in ["atari", "brax", "gymnax", "mjx_dmc", "mjx_dmc_diag", "mjx_locomotion", "minatar", "minatar_pooled", "octax"] if any(p[0] == s for p in pts)]
    for s in sorted(set(p[0] for p in pts)):
        if s not in suites_present:
            suites_present.append(s)

    fig, (ax_box, ax_bar) = plt.subplots(1, 2, figsize=(14.4, 6.4), gridspec_kw={"width_ratios": [1.22, 1.28]})

    xtick_suite_names: dict[str, str] = {
        "brax": "Brax",
        "gymnax": "Gymnax",
        "mjx_dmc": "MJX\nDMC",
        "mjx_dmc_diag": "MJX DMC\nDiag",
        "mjx_locomotion": "MJX\nLocomotion",
        "minatar": "MinAtar",
        "minatar_pooled": "MinAtar\nPooled CNN",
        "octax": "Octax",
        "atari": "Atari-5",
    }

    # --- Left panel: Box & Whisker by Suite + All Envs ---
    groups = suites_present + ["ALL"]
    group_vals: list[list[float]] = []
    group_labels: list[str] = []
    group_colors: list[str] = []
    for g in groups:
        vals = [p[2] for p in pts] if g == "ALL" else [p[2] for p in pts if p[0] == g]
        group_vals.append(vals)
        if g == "ALL":
            group_labels.append(f"All Envs\n(n={len(vals)})")
            group_colors.append("#111827")
        else:
            st = SUITE_STYLES.get(g, {"label": g, "color": "#4B5563"})
            short_lbl = xtick_suite_names.get(g, st["label"].split(" (")[0])
            if suite_legend_labels and g in suite_legend_labels and " (" in suite_legend_labels[g]:
                lam_part = suite_legend_labels[g].split(" (", 1)[1].rstrip(")")
                lam_part = lam_part.replace("E: λ=", "E:").replace(", TD: λ=", "\nTD:")
                group_labels.append(f"{short_lbl}\n{lam_part}\n(n={len(vals)})")
            else:
                group_labels.append(f"{short_lbl}\n(n={len(vals)})")
            group_colors.append(st["color"])

    clipped_vals = [[min(max(v, y_floor), y_cap) for v in vs] for vs in group_vals]

    bp = ax_box.boxplot(
        clipped_vals,
        positions=np.arange(len(groups)),
        widths=0.48,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#111827", "linewidth": 2.0},
        whiskerprops={"color": "#475569", "linewidth": 1.2},
        capprops={"color": "#475569", "linewidth": 1.2},
    )
    for patch, col in zip(bp["boxes"], group_colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.22)
        patch.set_edgecolor(col)
        patch.set_linewidth(1.5)

    rng = np.random.default_rng(0)
    for i, (g, raw_vs, col) in enumerate(zip(groups, group_vals, group_colors)):
        jitter = rng.uniform(-0.13, 0.13, size=len(raw_vs))
        disp_vs = [min(max(v, y_floor), y_cap) for v in raw_vs]
        ax_box.scatter(
            i + jitter,
            disp_vs,
            color=col,
            alpha=0.82,
            s=36,
            edgecolors="white",
            linewidths=0.5,
            zorder=4,
        )
        iqm_v = _iqm(raw_vs)
        med_v = float(np.median(raw_vs))
        ax_box.scatter([i], [min(max(iqm_v, y_floor), y_cap)], marker="D", s=58, color="#F59E0B", edgecolors="#111827", linewidths=0.9, zorder=5, label="IQM" if i == 0 else None)
        wins = sum(1 for v in raw_vs if v > 1.005)
        losses = sum(1 for v in raw_vs if v < 0.995)
        ax_box.text(
            i,
            y_floor + 0.015 * (y_cap - y_floor),
            f"IQM {(iqm_v-1)*100:+.1f}%\nMed {(med_v-1)*100:+.1f}%\n{wins}W-{losses}L",
            ha="center",
            va="bottom",
            fontsize=7.3,
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "alpha": 0.88, "edgecolor": "#CBD5E1"},
        )
        outliers_hi = [v for v in raw_vs if v > y_cap]
        if outliers_hi:
            ax_box.annotate(
                f"↑ {max(outliers_hi):.2f}×",
                xy=(i, y_cap),
                xytext=(i, y_cap - 0.07 * (y_cap - y_floor)),
                ha="center",
                fontsize=7.5,
                fontweight="bold",
                color=col,
            )

    ax_box.axhline(1.0, color="#DC2626", linestyle="--", linewidth=1.4, label=baseline_label, zorder=2)
    ax_box.set_xticks(np.arange(len(groups)))
    ax_box.set_xticklabels(group_labels, fontsize=8.8)
    ax_box.set_ylim(y_floor, y_cap + 0.05 * (y_cap - y_floor))
    ax_box.set_ylabel(ratio_label, fontsize=10)
    ax_box.set_title("Distribution Across Suites (Box & Whisker + IQM)", fontsize=10.5, fontweight="bold")
    ax_box.grid(axis="y", linestyle=":", alpha=0.45)
    ax_box.legend(loc="upper left", fontsize=8, frameon=True)

    # --- Right panel: Sorted per-env horizontal bar chart ---
    pts_sorted = sorted(pts, key=lambda x: x[2])
    y_pos = np.arange(len(pts_sorted))
    bar_vals = [min(max(p[2], x_floor), x_cap) - 1.0 for p in pts_sorted]
    bar_cols = [SUITE_STYLES.get(p[0], {"color": "#4B5563"})["color"] for p in pts_sorted]
    ax_bar.barh(y_pos, bar_vals, left=1.0, color=bar_cols, alpha=0.85, edgecolor="black", linewidth=0.45, height=0.72)
    ax_bar.axvline(1.0, color="#DC2626", linestyle="--", linewidth=1.4, zorder=3)
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels([_short_env(p[1]) for p in pts_sorted], fontsize=8)
    ax_bar.set_xlim(x_floor - 0.08 * (x_cap - x_floor), x_cap + 0.22 * (x_cap - x_floor))
    ax_bar.set_xlabel(ratio_label, fontsize=10)
    ax_bar.set_title("Per-Environment Relative Performance (All Suites)", fontsize=10.5, fontweight="bold")
    ax_bar.grid(axis="x", linestyle=":", alpha=0.45)

    for yi, (s, e, v) in enumerate(pts_sorted):
        disp_x = min(max(v, x_floor), x_cap)
        pct = (v - 1.0) * 100.0
        if v > x_cap:
            txt = f"{pct:+.0f}% (off-scale)"
            ax_bar.text(disp_x + 0.014 * (x_cap - x_floor), yi, txt, va="center", ha="left", fontsize=7.2, color="#111827")
        elif v < x_floor:
            txt = f"{pct:+.0f}% (off-scale)"
            ax_bar.text(disp_x + 0.014 * (x_cap - x_floor), yi, txt, va="center", ha="left", fontsize=7.2, fontweight="bold", color="white")
        else:
            txt = f"{pct:+.1f}%"
            ha = "left" if v >= 1.0 else "right"
            offset = 0.014 * (x_cap - x_floor) if v >= 1.0 else -0.014 * (x_cap - x_floor)
            ax_bar.text(disp_x + offset, yi, txt, va="center", ha=ha, fontsize=7.2, color="#111827")

    handles = [
        plt.Rectangle(
            (0, 0),
            1,
            1,
            facecolor=SUITE_STYLES.get(s, {"color": "#4B5563"})["color"],
            alpha=0.85,
            edgecolor="black",
            linewidth=0.5,
            label=(suite_legend_labels[s] if suite_legend_labels and s in suite_legend_labels else SUITE_STYLES.get(s, {"label": s})["label"]),
        )
        for s in suites_present
    ]
    ax_bar.legend(handles=handles, loc="lower right", fontsize=7.8, frameon=True)

    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Saved {out_pdf} (N={len(pts)})")


def _plot_item1_overall_e_vs_td_lambda(
    rows: list[dict[str, Any]],
    out_pdf: str,
    exclude_suites: tuple[str, ...] = DEFAULT_AGG_EXCLUDE_SUITES,
) -> None:
    rows = [r for r in rows if r["suite"] not in exclude_suites]
    pts: list[tuple[str, str, float]] = []
    e_lams: dict[str, set[float]] = {}
    td_lams: dict[str, set[float]] = {}
    for r in rows:
        if r["eval_mode"] != "global":
            continue
        s = r["suite"]
        lv = _to_float(r.get("lambda_val"))
        if r["method"] == "e_lambda_v_aux":
            if np.isfinite(lv):
                e_lams.setdefault(s, set()).add(round(lv, 4))
            val = _to_float(r.get("rel_auc_vs_td_lambda"))
            if np.isfinite(val):
                pts.append((s, r["env"], val))
        elif r["method"] == "td_lambda":
            if np.isfinite(lv):
                td_lams.setdefault(s, set()).add(round(lv, 4))

    suite_legend_labels: dict[str, str] = {}
    for s in sorted(set(p[0] for p in pts)):
        short_name = SUITE_STYLES.get(s, {"label": s})["label"].split(" (")[0]
        el = sorted(e_lams.get(s, set()))
        tl = sorted(td_lams.get(s, set()))
        if len(el) == 1 and len(tl) == 1 and abs(el[0] - tl[0]) < 1e-6:
            suite_legend_labels[s] = f"{short_name} (λ={el[0]:g})"
        elif el and tl:
            e_str = ",".join(f"{v:g}" for v in el)
            t_str = ",".join(f"{v:g}" for v in tl)
            suite_legend_labels[s] = f"{short_name} (E: λ={e_str}, TD: λ={t_str})"
        else:
            suite_legend_labels[s] = short_name

    _plot_item1_pair(
        pts=pts,
        out_pdf=out_pdf,
        title="Overall Cross-Suite Performance: Tuned $E(\\lambda)$ vs. Tuned $\\mathrm{TD}(\\lambda)$ Baseline",
        ratio_label="Relative AUC: $E(\\lambda)$ / Tuned $\\mathrm{TD}(\\lambda)$",
        baseline_label="Tuned TD(λ) Baseline (= 1.0)",
        y_floor=0.80,
        y_cap=1.45,
        x_floor=0.86,
        x_cap=1.45,
        suite_legend_labels=suite_legend_labels,
    )


def _plot_item1b_overall_e0_vs_mc(
    rows: list[dict[str, Any]],
    out_pdf: str,
    exclude_suites: tuple[str, ...] = DEFAULT_AGG_EXCLUDE_SUITES,
) -> None:
    rows = [r for r in rows if r["suite"] not in exclude_suites]
    mc_lookup = {
        (r["suite"], r["env"]): _to_float(r.get("auc_mean"))
        for r in rows
        if r["eval_mode"] == "global" and r["method"] == "mc"
    }
    pts: list[tuple[str, str, float]] = []
    for r in rows:
        if r["eval_mode"] != "global" or r["method"] != "e_0_v_aux":
            continue
        mc_auc = mc_lookup.get((r["suite"], r["env"]), float("nan"))
        ratio = _signed_ratio(_to_float(r.get("auc_mean")), mc_auc)
        if np.isfinite(ratio):
            pts.append((r["suite"], r["env"], ratio))
    _plot_item1_pair(
        pts=pts,
        out_pdf=out_pdf,
        title="Overall Cross-Suite Performance: 1-Step $E(0)$ vs. Monte Carlo ($\\lambda = 1.0$) Baseline",
        ratio_label="Relative AUC: $E(0)$ / MC ($\\lambda = 1.0$)",
        baseline_label="MC (λ=1.0) Baseline (= 1.0)",
        y_floor=0.55,
        y_cap=1.65,
        x_floor=0.55,
        x_cap=1.65,
    )


def _plot_item1c_overall_e08_vs_td08(
    rows: list[dict[str, Any]],
    out_pdf: str,
    exclude_suites: tuple[str, ...] = DEFAULT_AGG_EXCLUDE_SUITES,
) -> None:
    rows = [r for r in rows if r["suite"] not in exclude_suites]
    pts: list[tuple[str, str, float]] = []
    for r in rows:
        if r["eval_mode"] != "per_lambda" or r["method"] != "e_lambda_v_aux" or r.get("tag") != "lam=0.8":
            continue
        val = _to_float(r.get("rel_auc_vs_matched_td"))
        if np.isfinite(val):
            pts.append((r["suite"], r["env"], val))
    _plot_item1_pair(
        pts=pts,
        out_pdf=out_pdf,
        title="Fixed Intermediate-$\\lambda$ ($\\lambda = 0.8$, Actor GAE $\\lambda$): $E(0.8)$ (Geom) vs. $\\mathrm{TD}(0.8)$",
        ratio_label="Relative AUC: $E(0.8)$ (Geom) / $\\mathrm{TD}(0.8)$",
        baseline_label="TD(0.8) Baseline (= 1.0)",
        y_floor=0.72,
        y_cap=1.90,
        x_floor=0.75,
        x_cap=1.90,
    )


def _plot_item2_per_lambda_e_vs_td(rows: list[dict[str, Any]], out_pdf: str, exclude_suites: tuple[str, ...] = DEFAULT_AGG_EXCLUDE_SUITES) -> None:
    """
    Item 2: Clean per-λ head-to-head of E(λ) vs. matched TD(λ) ONLY (λ ∈ {0.0, 0.4, 0.8, 0.95}).
      - Left: All-suite box & whisker + IQM trend curve across λ
      - Right: Per-suite IQM bars at each λ
    """
    rows = [r for r in rows if r["suite"] not in exclude_suites]
    # Collect (suite, env, lam_label, ratio)
    lam_order = ["0.0", "0.4", "0.8", "0.95"]
    by_lam: dict[str, list[tuple[str, str, float]]] = {l: [] for l in lam_order}

    for r in rows:
        if r["eval_mode"] == "global" and r["method"] == "e_0_v_aux":
            v = _to_float(r.get("rel_auc_vs_td0"))
            if np.isfinite(v):
                by_lam["0.0"].append((r["suite"], r["env"], v))
        elif r["eval_mode"] == "per_lambda" and r["method"] == "e_lambda_v_aux":
            tag = r.get("tag", "")
            for l in ("0.4", "0.8", "0.95"):
                if tag == f"lam={l}":
                    v = _to_float(r.get("rel_auc_vs_matched_td"))
                    if np.isfinite(v):
                        by_lam[l].append((r["suite"], r["env"], v))

    # Also fill 0.95 from global for suites where per_lambda wasn't run but global selected λ=0.95 (e.g. mjx_dmc_diag)
    present_095 = {(s, e) for s, e, _ in by_lam["0.95"]}
    for r in rows:
        if r["eval_mode"] == "global" and r["method"] == "e_lambda_v_aux":
            lval = _to_float(r.get("lambda_val"))
            if np.isfinite(lval) and abs(lval - 0.95) < 1e-3 and (r["suite"], r["env"]) not in present_095:
                v = _to_float(r.get("rel_auc_vs_td_lambda"))
                if np.isfinite(v):
                    by_lam["0.95"].append((r["suite"], r["env"], v))

    if all(len(v) == 0 for v in by_lam.values()):
        print(f"[Skip] No per-lambda E vs TD rows for {out_pdf}")
        return

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.2, 5.4), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # --- Left panel: All-suite box & whisker + IQM trend ---
    y_cap = 2.05
    y_floor = 0.65
    raw_lists = [[p[2] for p in by_lam[l]] for l in lam_order]
    clip_lists = [[min(max(v, y_floor), y_cap) for v in vs] for vs in raw_lists]

    bp = ax_l.boxplot(
        clip_lists,
        positions=np.arange(len(lam_order)),
        widths=0.45,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#111827", "linewidth": 2.0},
        whiskerprops={"color": "#475569", "linewidth": 1.2},
        capprops={"color": "#475569", "linewidth": 1.2},
    )
    for patch in bp["boxes"]:
        patch.set_facecolor("#7C3AED")
        patch.set_alpha(0.22)
        patch.set_edgecolor("#7C3AED")
        patch.set_linewidth(1.5)

    rng = np.random.default_rng(1)
    iqms = []
    for i, l in enumerate(lam_order):
        pts_l = by_lam[l]
        vals_l = [p[2] for p in pts_l]
        iqm_v = _iqm(vals_l)
        iqms.append(iqm_v)
        jitter = rng.uniform(-0.14, 0.14, size=len(pts_l))
        for j_off, (s, e, v) in zip(jitter, pts_l):
            col = SUITE_STYLES.get(s, {"color": "#4B5563"})["color"]
            ax_l.scatter(i + j_off, min(max(v, y_floor), y_cap), color=col, s=34, alpha=0.82, edgecolors="white", linewidths=0.5, zorder=4)
        wins = sum(1 for v in vals_l if v > 1.005)
        losses = sum(1 for v in vals_l if v < 0.995)
        ax_l.text(
            i,
            y_floor + 0.02,
            f"IQM {(iqm_v-1)*100:+.1f}%\n{wins}W-{losses}L (n={len(vals_l)})",
            ha="center",
            va="bottom",
            fontsize=7.6,
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "alpha": 0.9, "edgecolor": "#CBD5E1"},
        )

    ax_l.plot(np.arange(len(lam_order)), [min(v, y_cap) for v in iqms], color="#F59E0B", marker="D", markersize=7.5, markeredgecolor="#111827", linewidth=2.0, label="All-Env IQM", zorder=5)
    ax_l.axhline(1.0, color="#DC2626", linestyle="--", linewidth=1.4, label="Matched TD(λ) Baseline (= 1.0)", zorder=2)
    ax_l.set_xticks(np.arange(len(lam_order)))
    ax_l.set_xticklabels([f"λ = {l}" for l in lam_order], fontsize=9.5)
    ax_l.set_ylim(y_floor, y_cap + 0.06)
    ax_l.set_ylabel("Relative AUC: $E(\\lambda)$ / Matched $\\mathrm{TD}(\\lambda)$", fontsize=10)
    ax_l.set_title("All-Suite $E(\\lambda)$ vs. Matched $\\mathrm{TD}(\\lambda)$ Across $\\lambda$", fontsize=10.5, fontweight="bold")
    ax_l.grid(axis="y", linestyle=":", alpha=0.45)
    ax_l.legend(loc="upper right", fontsize=8.2, frameon=True)

    # --- Right panel: Per-suite IQM grouped bar chart ---
    suites_present = [s for s in ["atari", "brax", "gymnax", "mjx_dmc", "mjx_dmc_diag", "mjx_locomotion", "minatar", "minatar_pooled"] if any(p[0] == s for l in lam_order for p in by_lam[l])]
    n_s = max(len(suites_present), 1)
    width = 0.72 / n_s
    x_base = np.arange(len(lam_order))

    for si, s in enumerate(suites_present):
        st = SUITE_STYLES.get(s, {"label": s, "color": "#4B5563"})
        offs = (si - (n_s - 1) / 2.0) * width
        suite_iqms = []
        for l in lam_order:
            vs = [p[2] for p in by_lam[l] if p[0] == s]
            suite_iqms.append(_iqm(vs) if vs else float("nan"))
        heights = [v - 1.0 if np.isfinite(v) else 0.0 for v in suite_iqms]
        bars = ax_r.bar(x_base + offs, heights, width=width * 0.92, bottom=1.0, color=st["color"], alpha=0.86, edgecolor="black", linewidth=0.5, label=st["label"])
        for bx, v in zip(x_base + offs, suite_iqms):
            if np.isfinite(v):
                pct = (v - 1.0) * 100.0
                va = "bottom" if v >= 1.0 else "top"
                dy = 0.015 if v >= 1.0 else -0.015
                ax_r.text(bx, v + dy, f"{pct:+.0f}%", ha="center", va=va, fontsize=7.5, fontweight="bold", color="#111827")
            else:
                ax_r.text(bx, 1.015, "N/A", ha="center", va="bottom", fontsize=6.8, color="#64748B")

    ax_r.axhline(1.0, color="#DC2626", linestyle="--", linewidth=1.4, zorder=3)
    ax_r.set_xticks(x_base)
    ax_r.set_xticklabels([f"λ = {l}" for l in lam_order], fontsize=9.5)
    ax_r.set_ylabel("Suite IQM: $E(\\lambda)$ / Matched $\\mathrm{TD}(\\lambda)$", fontsize=10)
    ax_r.set_title("Per-Suite IQM at Each $\\lambda$ ($E(\\lambda)$ vs. $\\mathrm{TD}(\\lambda)$ Only)", fontsize=10.5, fontweight="bold")
    ax_r.grid(axis="y", linestyle=":", alpha=0.45)
    ax_r.legend(loc="upper right", fontsize=8, frameon=True)

    fig.suptitle("Matched-$\\lambda$ Comparison: $E(\\lambda)$ vs. $\\mathrm{TD}(\\lambda)$ Only", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Saved {out_pdf}")


def _generate_item5_all_variants(rows: list[dict[str, Any]], save_dir: str, exclude_suites: tuple[str, ...] = DEFAULT_AGG_EXCLUDE_SUITES) -> None:
    """
    Item 5: Overall performance of ALL variants normalized to Tuned TD(λ) (= 1.000):
      - Plot:  item5_all_variants_vs_td_lambda.pdf
      - MD:    item5_all_variants_vs_td_lambda.md
      - LaTeX: item5_all_variants_vs_td_lambda.tex
    """
    rows = [r for r in rows if r["suite"] not in exclude_suites]
    method_order = [
        ("e_lambda_v_aux", "E(λ) (Geom)", "#7C3AED"),
        ("e_lambda_rot_gated", "E(λ) (Rot-Gated)", "#059669"),
        ("bsmc_v_aux", "BSMC(λ)", "#D97706"),
        ("e_0_v_aux", "E(0)", "#0891B2"),
        ("e_0_rot_gated", "E(0) (Rot-Gated)", "#0D9488"),
        ("mc", "MC (λ=1.0)", "#64748B"),
        ("td_lambda", "TD(λ) [Baseline]", "#DC2626"),
        ("td_0", "TD(0)", "#94A3B8"),
    ]
    global_rows = [r for r in rows if r["eval_mode"] == "global"]
    if not global_rows:
        return

    suites_present = [s for s in ["atari", "brax", "brax_traj_mb", "gymnax", "mjx_dmc", "mjx_dmc_diag", "mjx_locomotion", "minatar", "minatar_pooled"] if any(r["suite"] == s for r in global_rows)]
    cols = suites_present + ["ALL"]

    stats: dict[tuple[str, str], dict[str, Any]] = {}
    for m_key, _, _ in method_order:
        for col in cols:
            sub = [r for r in global_rows if r["method"] == m_key and (col == "ALL" or r["suite"] == col)]
            vals = [_to_float(r.get("rel_auc_vs_td_lambda")) for r in sub]
            vals = [v for v in vals if np.isfinite(v)]
            lam_vals = sorted({
                round(_to_float(r.get("lambda_val")), 4)
                for r in sub
                if np.isfinite(_to_float(r.get("lambda_val")))
            }) if (m_key in LAMBDA_DEPENDENT_METHODS and col != "ALL") else []
            stats[(m_key, col)] = {
                "n": len(vals),
                "iqm": _iqm(vals),
                "med": float(np.median(vals)) if vals else float("nan"),
                "mean": float(np.mean(vals)) if vals else float("nan"),
                "wins": sum(1 for v in vals if v > 1.005),
                "losses": sum(1 for v in vals if v < 0.995),
                "lam_str": ",".join(f"{v:g}" for v in lam_vals) if lam_vals else "",
            }

    # --- 1. Markdown Table ---
    md_lines = [
        "# Overall Cross-Suite Performance: All Variants vs. Tuned `TD(λ)` Baseline (`1.000`)",
        "",
        "All entries report relative Stage 2 held-out AUC normalized by tuned `TD(λ)` (`1.000` = parity; `> 1.000` beats `TD(λ)`). Chosen $\\lambda$ values are shown in brackets for all $\\lambda$-dependent methods.",
        "",
    ]
    header = "| Method | " + " | ".join(
        f"{SUITE_STYLES.get(c, {'label': c})['label'].split(' (')[0]} (IQM / Med / W-L)" if c != "ALL" else "All Envs (IQM / Med / Mean / W-L)"
        for c in cols
    ) + " |"
    sep = "| :--- | " + " | ".join([":---:"] * len(cols)) + " |"
    md_lines += [header, sep]

    def _fmt_cell(st: dict[str, Any], include_mean: bool = False) -> str:
        if st["n"] == 0 or not np.isfinite(st["iqm"]):
            return "N/A"
        lam_suffix = f" [λ={st['lam_str']}]" if st.get("lam_str") else ""
        if include_mean:
            return f"**{st['iqm']:.3f}** / {st['med']:.3f} / {st['mean']:.3f} ({st['wins']}W-{st['losses']}L)"
        return f"**{st['iqm']:.3f}** / {st['med']:.3f} ({st['wins']}W-{st['losses']}L){lam_suffix}"

    for m_key, m_lbl, _ in method_order:
        cells = [_fmt_cell(stats[(m_key, c)], include_mean=(c == "ALL")) for c in cols]
        md_lines.append(f"| **{m_lbl}** | " + " | ".join(cells) + " |")

    md_path = os.path.join(save_dir, "item5_all_variants_vs_td_lambda.md")
    with open(md_path, "w") as f:
        f.write("\n".join(md_lines) + "\n")
    print(f"[Table] Saved {md_path}")

    # --- 2. LaTeX Booktabs Table ---
    tex_cols = "l" + "c" * (len(cols) + 1)
    tex_lines = [
        "% Auto-generated by scripts/pipeline/compile_cross_suite.py",
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\caption{Cross-suite held-out Stage 2 AUC normalized to tuned $\\mathrm{TD}(\\lambda)$ ($1.000$). We report Interquartile Mean (IQM) per suite (with chosen $\\lambda$ shown for $\\lambda$-dependent methods), and overall IQM / Median / W--L across all environments.}",
        "\\label{tab:all_variants_vs_td_lambda}",
        f"\\begin{{tabular}}{{{tex_cols}}}",
        "\\toprule",
    ]
    col_hdrs = [SUITE_STYLES.get(c, {"label": c})["label"].split(" (")[0] for c in suites_present]
    tex_lines.append("Method & " + " & ".join(f"{h} (IQM)" for h in col_hdrs) + " & All IQM (Med) & W--L \\\\")
    tex_lines.append("\\midrule")

    # Best IQM per column for bolding (excluding td_lambda tie if higher exists)
    best_per_col = {
        c: max((stats[(m, c)]["iqm"] for m, _, _ in method_order if np.isfinite(stats[(m, c)]["iqm"])), default=float("nan"))
        for c in cols
    }
    for m_key, m_lbl, _ in method_order:
        tex_lbl = m_lbl.replace("λ", "$\\lambda$").replace("v_aux", "$v_{\\mathrm{aux}}$")
        row_cells = []
        for c in suites_present:
            st = stats[(m_key, c)]
            if st["n"] == 0 or not np.isfinite(st["iqm"]):
                row_cells.append("--")
            else:
                s_val = f"{st['iqm']:.3f}"
                if abs(st["iqm"] - best_per_col[c]) < 5e-4:
                    s_val = f"\\textbf{{{s_val}}}"
                if st.get("lam_str"):
                    s_val = f"{s_val} {{\\scriptsize($\\lambda$={st['lam_str']})}}"
                row_cells.append(s_val)
        st_all = stats[(m_key, "ALL")]
        all_iqm_str = f"{st_all['iqm']:.3f}"
        if abs(st_all["iqm"] - best_per_col["ALL"]) < 5e-4:
            all_iqm_str = f"\\textbf{{{all_iqm_str}}}"
        row_cells.append(f"{all_iqm_str} ({st_all['med']:.3f})")
        row_cells.append(f"{st_all['wins']}--{st_all['losses']}")
        tex_lines.append(f"{tex_lbl} & " + " & ".join(row_cells) + " \\\\")

    tex_lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    tex_path = os.path.join(save_dir, "item5_all_variants_vs_td_lambda.tex")
    with open(tex_path, "w") as f:
        f.write("\n".join(tex_lines) + "\n")
    print(f"[LaTeX] Saved {tex_path}")

    # --- 3. Plot: All Variants vs TD(λ) ---
    plot_methods = [m for m in method_order if m[0] != "td_lambda"]
    fig, (ax_all, ax_suite) = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": [1.0, 1.25]})

    y_pos = np.arange(len(plot_methods))[::-1]
    for yi, (m_key, m_lbl, m_col) in zip(y_pos, plot_methods):
        st = stats[(m_key, "ALL")]
        iqm_v = st["iqm"]
        med_v = st["med"]
        ax_all.barh(yi, iqm_v - 1.0, left=1.0, color=m_col, alpha=0.82, edgecolor="black", linewidth=0.5, height=0.62)
        ax_all.scatter([med_v], [yi], color="#111827", marker="|", s=160, linewidths=2.2, zorder=5, label="Median" if yi == y_pos[0] else None)
        pct = (iqm_v - 1.0) * 100.0
        ha = "left" if iqm_v >= 1.0 else "right"
        off = 0.006 if iqm_v >= 1.0 else -0.006
        ax_all.text(iqm_v + off, yi, f"{pct:+.1f}% ({st['wins']}W-{st['losses']}L)", va="center", ha=ha, fontsize=8.0, fontweight="bold")

    ax_all.axvline(1.0, color="#DC2626", linestyle="--", linewidth=1.5, label="Tuned TD(λ) Baseline (= 1.0)")
    ax_all.set_yticks(y_pos)
    ax_all.set_yticklabels([m[1] for m in plot_methods], fontsize=9)
    ax_all.set_xlim(0.84, 1.18)
    ax_all.set_xlabel("All-Env IQM Relative to Tuned $\\mathrm{TD}(\\lambda)$", fontsize=9.8)
    ax_all.set_title(f"All Envs Combined (N={stats[('e_lambda_v_aux', 'ALL')]['n']})", fontsize=10.5, fontweight="bold")
    ax_all.grid(axis="x", linestyle=":", alpha=0.45)
    ax_all.legend(loc="lower right", fontsize=7.8, frameon=True)

    # Right panel: Per-suite IQM grouped horizontal bars
    n_s = max(len(suites_present), 1)
    h = 0.74 / n_s
    for si, s in enumerate(suites_present):
        st_style = SUITE_STYLES.get(s, {"label": s, "color": "#4B5563"})
        offs = ((n_s - 1) / 2.0 - si) * h
        vals = [stats[(m_key, s)]["iqm"] for m_key, _, _ in plot_methods]
        e_l = stats[("e_lambda_v_aux", s)].get("lam_str", "")
        td_l = stats[("td_lambda", s)].get("lam_str", "")
        short_s = st_style["label"].split(" (")[0]
        if e_l and td_l and e_l == td_l:
            s_legend = f"{short_s} (λ={e_l})"
        elif e_l and td_l:
            s_legend = f"{short_s} (E:{e_l}, TD:{td_l})"
        else:
            s_legend = st_style["label"]
        ax_suite.barh(
            y_pos + offs,
            [v - 1.0 if np.isfinite(v) else 0.0 for v in vals],
            left=1.0,
            height=h * 0.9,
            color=st_style["color"],
            alpha=0.85,
            edgecolor="black",
            linewidth=0.4,
            label=s_legend,
        )

    ax_suite.axvline(1.0, color="#DC2626", linestyle="--", linewidth=1.5)
    ax_suite.set_yticks(y_pos)
    ax_suite.set_yticklabels(["" for _ in plot_methods])
    ax_suite.set_xlim(0.70, 1.28)
    ax_suite.set_xlabel("Per-Suite IQM Relative to Tuned $\\mathrm{TD}(\\lambda)$", fontsize=9.8)
    ax_suite.set_title("Breakdown by Suite (IQM)", fontsize=10.5, fontweight="bold")
    ax_suite.grid(axis="x", linestyle=":", alpha=0.45)
    ax_suite.legend(loc="upper left", fontsize=8, frameon=True)

    fig.suptitle("All $E$ & Baseline Variants Normalized to Strongest $\\mathrm{TD}(\\lambda)$", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    out_pdf = os.path.join(save_dir, "item5_all_variants_vs_td_lambda.pdf")
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Saved {out_pdf}")


def _plot_rotation_per_lambda(
    rows: list[dict[str, Any]],
    out_pdf: str,
    out_png: str | None = None,
    exclude_suites: tuple[str, ...] = ("mjx_dmc_diag",),
) -> None:
    """
    Publication-quality 2-panel plot of TD's centered rotation ratio r_{rot,c} across λ ∈ {0.0, 0.4, 0.8, 0.95, 1.0}:
      - Panel A: Per-environment trajectories (thin) + suite median & IQR bands (bold) across λ
      - Panel B: Per-environment heatmap sorted by λ=0 rotation (exact value annotated in each cell)
    """
    lam_order = ["0.0", "0.4", "0.8", "0.95", "1.0"]
    rows_f = [r for r in rows if r["suite"] not in exclude_suites]

    # Build lookup: (suite, env) -> {lam_str: r_rot_c}
    env_rot: dict[tuple[str, str], dict[str, float]] = {}
    for r in rows_f:
        key = (r["suite"], r["env"])
        rr = _to_float(r.get("diag_r_rot_c_mean"))
        if not np.isfinite(rr):
            continue
        if r["eval_mode"] == "global" and r["method"] == "td_0":
            env_rot.setdefault(key, {})["0.0"] = rr
        elif r["eval_mode"] == "global" and r["method"] == "mc":
            env_rot.setdefault(key, {})["1.0"] = rr
        elif r["eval_mode"] == "per_lambda" and r["method"] == "td_lambda":
            tag = r.get("tag", "")
            for l in ("0.4", "0.8", "0.95"):
                if tag == f"lam={l}":
                    env_rot.setdefault(key, {})[l] = rr
        elif r["eval_mode"] == "global" and r["method"] == "td_lambda":
            lv = _to_float(r.get("lambda_val"))
            if np.isfinite(lv) and abs(lv - 0.95) < 1e-3:
                env_rot.setdefault(key, {}).setdefault("0.95", rr)

    if not env_rot:
        print(f"[Skip] No TD rotation-per-lambda data for {out_pdf}")
        return

    suites_present = [s for s in ["atari", "brax", "gymnax", "mjx_dmc", "mjx_locomotion", "minatar"] if any(k[0] == s for k in env_rot)]
    x_idx = np.arange(len(lam_order))

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.6, 6.4), gridspec_kw={"width_ratios": [1.1, 1.15]})

    # --- Panel A: Individual env trajectories + suite Mean/IQR curves ---
    for s in suites_present:
        st = SUITE_STYLES.get(s, {"label": s, "color": "#4B5563", "marker": "o"})
        col = st["color"]
        s_keys = [k for k in sorted(env_rot.keys()) if k[0] == s]

        # Faint individual environment trajectories
        for k in s_keys:
            ys = [env_rot[k].get(l, float("nan")) for l in lam_order]
            valid = [(xi, yi) for xi, yi in zip(x_idx, ys) if np.isfinite(yi)]
            if len(valid) >= 2:
                ax_l.plot(
                    [v[0] for v in valid],
                    [v[1] for v in valid],
                    color=col,
                    alpha=0.22,
                    linewidth=1.0,
                    zorder=2,
                )

        # Suite median & IQR band + mean curve
        meds, q25s, q75s, means = [], [], [], []
        for l in lam_order:
            vals = [env_rot[k][l] for k in s_keys if l in env_rot[k] and np.isfinite(env_rot[k][l])]
            if vals:
                meds.append(float(np.median(vals)))
                q25s.append(float(np.percentile(vals, 25)))
                q75s.append(float(np.percentile(vals, 75)))
                means.append(float(np.mean(vals)))
            else:
                meds.append(float("nan"))
                q25s.append(float("nan"))
                q75s.append(float("nan"))
                means.append(float("nan"))

        short_lbl = st["label"].split(" (")[0]
        ax_l.fill_between(x_idx, q25s, q75s, color=col, alpha=0.16, zorder=3)
        ax_l.plot(
            x_idx,
            means,
            color=col,
            marker=st.get("marker", "o"),
            markersize=7.0,
            markeredgecolor="white",
            markeredgewidth=0.8,
            linewidth=2.4,
            label=f"{short_lbl} mean ± IQR (n={len(s_keys)})",
            zorder=5,
        )

    ax_l.axhline(0.25, color="#475569", linestyle="--", linewidth=1.2, label="Rotation gate threshold (τ = 0.25)", zorder=3)
    ax_l.set_xticks(x_idx)
    ax_l.set_xticklabels([f"λ = {l}" for l in lam_order], fontsize=9.5)
    ax_l.set_ylabel("TD Centered Rotation Ratio ($r_{\\mathrm{rot},c}$)", fontsize=10.2)
    ax_l.set_ylim(-0.08, 2.35)
    ax_l.set_title("A. Suite-Level & Per-Env Rotation Decay Across $\\lambda$", fontsize=10.5, fontweight="bold")
    ax_l.grid(True, linestyle=":", alpha=0.45)
    ax_l.legend(loc="upper right", fontsize=8.3, frameon=True)

    # Annotate all-env mean at each lambda cleanly along top/near curve
    for xi, l in zip(x_idx, lam_order):
        all_v = [env_rot[k][l] for k in env_rot if l in env_rot[k] and np.isfinite(env_rot[k][l])]
        if all_v:
            m_val = float(np.mean(all_v))
            ax_l.text(
                xi,
                min(m_val + 0.28, 2.22) if xi == 0 else m_val + 0.14,
                f"avg {m_val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color="#1E293B",
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "alpha": 0.85, "edgecolor": "#CBD5E1"},
            )

    # --- Panel B: Per-environment heatmap grouped by suite, sorted by λ=0 rotation ---
    ordered_keys: list[tuple[str, str]] = []
    suite_breaks: list[int] = []
    for s in suites_present:
        s_keys = [k for k in env_rot.keys() if k[0] == s]
        s_keys.sort(key=lambda k: env_rot[k].get("0.0", -1.0), reverse=True)
        if ordered_keys:
            suite_breaks.append(len(ordered_keys))
        ordered_keys.extend(s_keys)

    mat = np.full((len(ordered_keys), len(lam_order)), np.nan, dtype=np.float64)
    for ri, k in enumerate(ordered_keys):
        for ci, l in enumerate(lam_order):
            if l in env_rot[k]:
                mat[ri, ci] = env_rot[k][l]

    cmap = plt.cm.YlOrRd.copy()
    cmap.set_bad(color="#F1F5F9")
    im = ax_r.imshow(np.clip(mat, 0.0, 2.0), aspect="auto", cmap=cmap, vmin=0.0, vmax=2.0)

    for ri in range(mat.shape[0]):
        for ci in range(mat.shape[1]):
            v = mat[ri, ci]
            if np.isfinite(v):
                txt_col = "white" if v >= 1.15 else "#0F172A"
                ax_r.text(ci, ri, f"{v:.2f}", ha="center", va="center", fontsize=7.6, fontweight="bold" if v >= 0.5 else "normal", color=txt_col)
            else:
                ax_r.text(ci, ri, "—", ha="center", va="center", fontsize=7.5, color="#94A3B8")

    for brk in suite_breaks:
        ax_r.axhline(brk - 0.5, color="#0F172A", linewidth=1.8)

    y_labels = [f"{_short_env(k[1])}  [{SUITE_STYLES.get(k[0], {'label': k[0]})['label'].split(' (')[0]}]" for k in ordered_keys]
    ax_r.set_yticks(np.arange(len(ordered_keys)))
    ax_r.set_yticklabels(y_labels, fontsize=7.8)
    ax_r.set_xticks(x_idx)
    ax_r.set_xticklabels([f"λ = {l}" for l in lam_order], fontsize=9.2)
    ax_r.set_title("B. Per-Environment TD Rotation Ratio ($r_{\\mathrm{rot},c}$)", fontsize=10.5, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax_r, fraction=0.042, pad=0.03)
    cbar.set_label("$r_{\\mathrm{rot},c}$ (capped at 2.0)", fontsize=8.8)

    fig.suptitle("How Bootstrapping Horizon $\\lambda$ Suppresses TD Rotation ($r_{\\mathrm{rot},c}$) Across Environments", fontsize=12.2, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight")
    if out_png:
        fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Saved {out_pdf} (N={len(ordered_keys)} envs)")


def _generate_traj_mb_master_table(rows: list[dict[str, Any]], save_dir: str) -> None:
    """
    Generates master tables (MD + LaTeX) and side-by-side summary plot for
    Trajectory/Episodic Minibatching (`brax_traj_mb`) alongside Transition-Shuffled
    Minibatching (`brax`), including Gradient TD baselines (TDC, TDRC).
    """
    traj_rows = [r for r in rows if r["suite"] == "brax_traj_mb" and r["eval_mode"] == "global"]
    if not traj_rows:
        print("[Skip] No brax_traj_mb global rows found for traj_mb master table.")
        return
    trans_rows = [r for r in rows if r["suite"] == "brax" and r["eval_mode"] == "global"]

    # (display_name, traj_mb_method_key, transition_mb_method_key, color)
    specs: list[tuple[str, str, str, str]] = [
        ("E(λ) / E(λ) (Geom)", "e_lambda_exact", "e_lambda_v_aux", "#7C3AED"),
        ("TDRC(λ)", "tdrc_lambda", "tdrc_lambda", "#111827"),
        ("TDC(λ)", "tdc_lambda", "tdc_lambda", "#D97706"),
        ("E(0)", "e_0_v_aux", "e_0_v_aux", "#059669"),
        ("MC (λ=1.0)", "mc", "mc", "#475569"),
        ("TD(λ) [Baseline]", "td_lambda", "td_lambda", "#2563EB"),
        ("TDRC(0)", "tdrc_0", "tdrc_0", "#374151"),
        ("TD(0)", "td_0", "td_0", "#0891B2"),
        ("TDC(0)", "tdc_0", "tdc_0", "#F59E0B"),
    ]

    def _agg(suite_rows: list[dict[str, Any]], m_key: str) -> dict[str, Any]:
        sub = [r for r in suite_rows if r["method"] == m_key]
        vals = [_to_float(r.get("rel_auc_vs_td_lambda")) for r in sub]
        vals = [v for v in vals if np.isfinite(v)]
        lam_vals = sorted({
            round(_to_float(r.get("lambda_val")), 4)
            for r in sub
            if np.isfinite(_to_float(r.get("lambda_val")))
        }) if m_key in LAMBDA_DEPENDENT_METHODS else []
        return {
            "n": len(vals),
            "iqm": _iqm(vals),
            "med": float(np.median(vals)) if vals else float("nan"),
            "mean": float(np.mean(vals)) if vals else float("nan"),
            "wins": sum(1 for v in vals if v > 1.005),
            "losses": sum(1 for v in vals if v < 0.995),
            "lam_str": ",".join(f"{v:g}" for v in lam_vals) if lam_vals else "",
        }

    traj_stats = {m_t: _agg(traj_rows, m_t) for _, m_t, _, _ in specs}
    trans_stats = {m_s: _agg(trans_rows, m_s) for _, _, m_s, _ in specs}

    def _fmt_md_cell(st: dict[str, Any]) -> str:
        if st["n"] == 0 or not np.isfinite(st["iqm"]):
            return "N/A"
        lam_s = f" [λ={st['lam_str']}]" if st["lam_str"] else ""
        return f"**{st['iqm']:.3f}** / {st['med']:.3f} / {st['mean']:.3f} ({st['wins']}W-{st['losses']}L, n={st['n']}){lam_s}"

    # --- 1. Markdown Master Table ---
    md_lines = [
        "# Brax Episodic (Trajectory-MB) vs. Transition-MB Master Table (vs. Tuned `TD(λ)` = `1.000`)",
        "",
        "Each suite is normalized to its own tuned `TD(λ)` baseline (`1.000` = parity). "
        "In Trajectory-MB (`brax_traj_mb`), `E(λ)` uses the exact scan gradient; "
        "in Transition-MB (`brax`), `E(λ) (Geom)` uses geometric lookahead sampling.",
        "",
        "| Method | Trajectory-MB (`brax_traj_mb`) (IQM / Med / Mean / W-L) | Transition-Shuffled MB (`brax`) (IQM / Med / Mean / W-L) |",
        "| :--- | :---: | :---: |",
    ]
    for disp, m_t, m_s, _ in specs:
        md_lines.append(f"| **{disp}** | {_fmt_md_cell(traj_stats[m_t])} | {_fmt_md_cell(trans_stats[m_s])} |")

    md_path = os.path.join(save_dir, "traj_mb_master_table.md")
    with open(md_path, "w") as f:
        f.write("\n".join(md_lines) + "\n")
    print(f"[Table] Saved {md_path}")

    # --- 2. LaTeX Booktabs Master Table ---
    best_traj = max((st["iqm"] for st in traj_stats.values() if np.isfinite(st["iqm"])), default=float("nan"))
    best_trans = max((st["iqm"] for st in trans_stats.values() if np.isfinite(st["iqm"])), default=float("nan"))
    tex_lines = [
        "% Auto-generated by scripts/pipeline/compile_cross_suite.py",
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\caption{Brax held-out Stage 2 AUC normalized to each protocol's tuned $\\mathrm{TD}(\\lambda)$ ($1.000$), comparing Episodic/Trajectory Minibatching (\\texttt{brax\\_traj\\_mb}, where $E(\\lambda)$ uses the exact trajectory estimator) against Transition-Shuffled Minibatching (\\texttt{brax}, where $E(\\lambda)$ uses $v_{\\mathrm{aux}}$). Chosen $\\lambda$ is shown for $\\lambda$-dependent methods.}",
        "\\label{tab:traj_mb_master}",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        " & \\multicolumn{2}{c}{Episodic / Trajectory-MB} & \\multicolumn{2}{c}{Transition-Shuffled MB} \\\\",
        "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5}",
        "Method & IQM (Mean) & W--L ($n$) & IQM (Mean) & W--L ($n$) \\\\",
        "\\midrule",
    ]
    for disp, m_t, m_s, _ in specs:
        tex_lbl = disp.replace("λ", "$\\lambda$").replace("v_aux", "$v_{\\mathrm{aux}}$")
        cells: list[str] = []
        for st, best_v in ((traj_stats[m_t], best_traj), (trans_stats[m_s], best_trans)):
            if st["n"] == 0 or not np.isfinite(st["iqm"]):
                cells.extend(["--", "--"])
            else:
                iqm_s = f"{st['iqm']:.3f}"
                if abs(st["iqm"] - best_v) < 5e-4:
                    iqm_s = f"\\textbf{{{iqm_s}}}"
                lam_s = f" {{\\scriptsize($\\lambda$={st['lam_str']})}}" if st["lam_str"] else ""
                cells.append(f"{iqm_s} ({st['mean']:.3f}){lam_s}")
                cells.append(f"{st['wins']}--{st['losses']} ({st['n']})")
        tex_lines.append(f"{tex_lbl} & " + " & ".join(cells) + " \\\\")
    tex_lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]

    tex_path = os.path.join(save_dir, "traj_mb_master_table.tex")
    with open(tex_path, "w") as f:
        f.write("\n".join(tex_lines) + "\n")
    print(f"[LaTeX] Saved {tex_path}")

    # --- 3. Side-by-Side Bar Plot ---
    plot_specs = [s for s in specs if s[1] != "td_lambda"]
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.0, 5.0), sharey=False)
    y_pos = np.arange(len(plot_specs))[::-1]

    for ax, suite_stats, key_idx, panel_title, e_label in (
        (ax_l, traj_stats, 1, "Trajectory Minibatching (brax_traj_mb)", "E(λ)"),
        (ax_r, trans_stats, 2, "Transition-Shuffled Minibatching (brax)", "E(λ) (Geom)"),
    ):
        y_labels: list[str] = []
        for yi, sp in zip(y_pos, plot_specs):
            disp, m_t, m_s, col = sp
            m_k = sp[key_idx]
            st = suite_stats[m_k]
            lbl = e_label if disp.startswith("E(λ)") else disp
            if st["lam_str"] and "(λ)" in lbl:
                lbl = lbl.replace("(λ)", f"({st['lam_str']})")
            y_labels.append(lbl)
            if st["n"] == 0 or not np.isfinite(st["iqm"]):
                continue
            iqm_v = st["iqm"]
            med_v = st["med"]
            ax.barh(yi, iqm_v - 1.0, left=1.0, color=col, alpha=0.84, edgecolor="black", linewidth=0.5, height=0.62)
            ax.scatter([med_v], [yi], color="#111827", marker="|", s=150, linewidths=2.2, zorder=5, label="Median" if yi == y_pos[0] else None)
            pct = (iqm_v - 1.0) * 100.0
            ha = "left" if iqm_v >= 1.0 else "right"
            off = 0.008 if iqm_v >= 1.0 else -0.008
            ax.text(iqm_v + off, yi, f"{pct:+.1f}% ({st['wins']}W-{st['losses']}L)", va="center", ha=ha, fontsize=8.0, fontweight="bold")
        ax.axvline(1.0, color="#DC2626", linestyle="--", linewidth=1.4, label="Tuned TD(0.95) (= 1.0)")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(y_labels, fontsize=9.0, fontweight="bold")
        ax.set_xlim(0.55, 1.28)
        ax.set_xlabel("IQM Relative to Tuned $\\mathrm{TD}(0.95)$", fontsize=9.5)
        ax.set_title(panel_title, fontsize=10.5, fontweight="bold")
        ax.grid(axis="x", linestyle=":", alpha=0.45)
        ax.legend(loc="lower left", fontsize=7.8, frameon=True)

    fig.suptitle("Brax Master Comparison: Episodic vs. Transition Minibatching (Including Gradient TD)", fontsize=12.0, fontweight="bold")
    fig.tight_layout()
    out_pdf = os.path.join(save_dir, "traj_mb_master_comparison.pdf")
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Saved {out_pdf}")


def _generate_traj_mb_matched_lambda(rows: list[dict[str, Any]], save_dir: str) -> None:
    """
    Episodic / Trajectory-MB (`brax_traj_mb`) matched-λ comparison for BOTH:
      1. E(λ) vs. matched TD(λ)   (λ ∈ {0.0, 0.4, 0.8, 0.95})
      2. E(λ) vs. matched TDRC(λ) (λ ∈ {0.0, 0.4, 0.8, 0.95})
    At λ = 0.0, compares global `e_0_v_aux` vs. `td_0` and `tdrc_0`.
    At λ ∈ {0.4, 0.8, 0.95}, compares per-λ `e_lambda_exact` vs. `td_lambda` and `tdrc_lambda`.
    """
    traj_rows = [r for r in rows if r["suite"] == "brax_traj_mb"]
    if not traj_rows:
        print("[Skip] No brax_traj_mb rows found for matched-lambda comparison.")
        return

    lam_order = ["0.0", "0.4", "0.8", "0.95"]

    # Index auc_mean by (eval_mode, method, tag, env)
    auc_lookup: dict[tuple[str, str, str, str], float] = {}
    envs_all: set[str] = set()
    for r in traj_rows:
        v = _to_float(r.get("auc_mean"))
        if np.isfinite(v):
            auc_lookup[(r["eval_mode"], r["method"], r["tag"], r["env"])] = v
            envs_all.add(r["env"])
    envs_sorted = sorted(envs_all)

    def _collect_ratios(baseline_kind: str) -> dict[str, list[tuple[str, float]]]:
        """baseline_kind in {'td', 'tdrc'}."""
        out: dict[str, list[tuple[str, float]]] = {l: [] for l in lam_order}
        for l in lam_order:
            if l == "0.0":
                mode, e_m, b_m, tag = "global", "e_0_v_aux", f"{baseline_kind}_0", "global"
            else:
                mode, e_m, b_m, tag = "per_lambda", "e_lambda_exact", f"{baseline_kind}_lambda", f"lam={l}"
            for env in envs_sorted:
                ev = auc_lookup.get((mode, e_m, tag, env), float("nan"))
                bv = auc_lookup.get((mode, b_m, tag, env), float("nan"))
                ratio = _signed_ratio(ev, bv)
                if np.isfinite(ratio):
                    out[l].append((env, ratio))
        return out

    vs_td = _collect_ratios("td")
    vs_tdrc = _collect_ratios("tdrc")

    if all(len(v) == 0 for v in vs_td.values()) and all(len(v) == 0 for v in vs_tdrc.values()):
        print("[Skip] No finite matched-lambda pairs for brax_traj_mb.")
        return

    def _summarize(pts: list[tuple[str, float]]) -> dict[str, Any]:
        vals = [p[1] for p in pts]
        return {
            "n": len(vals),
            "iqm": _iqm(vals),
            "med": float(np.median(vals)) if vals else float("nan"),
            "mean": float(np.mean(vals)) if vals else float("nan"),
            "wins": sum(1 for v in vals if v > 1.005),
            "losses": sum(1 for v in vals if v < 0.995),
        }

    # --- 1. Two-Panel Plot ---
    fig, (ax_td, ax_tdrc) = plt.subplots(1, 2, figsize=(13.4, 5.4), sharey=True)
    y_floor, y_cap = 0.72, 2.25

    panel_specs = (
        (ax_td, vs_td, "#7C3AED", "Matched TD(λ) Baseline (= 1.0)", "$E(\\lambda)$ vs. Matched $\\mathrm{TD}(\\lambda)$"),
        (ax_tdrc, vs_tdrc, "#059669", "Matched TDRC(λ) Baseline (= 1.0)", "$E(\\lambda)$ vs. Matched $\\mathrm{TDRC}(\\lambda)$"),
    )

    rng = np.random.default_rng(7)
    for ax, data_by_lam, box_col, base_lbl, panel_title in panel_specs:
        raw_lists = [[p[1] for p in data_by_lam[l]] for l in lam_order]
        clip_lists = [[min(max(v, y_floor), y_cap) for v in vs] for vs in raw_lists]

        bp = ax.boxplot(
            clip_lists,
            positions=np.arange(len(lam_order)),
            widths=0.45,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#111827", "linewidth": 2.0},
            whiskerprops={"color": "#475569", "linewidth": 1.2},
            capprops={"color": "#475569", "linewidth": 1.2},
        )
        for patch in bp["boxes"]:
            patch.set_facecolor(box_col)
            patch.set_alpha(0.22)
            patch.set_edgecolor(box_col)
            patch.set_linewidth(1.5)

        iqms: list[float] = []
        for i, l in enumerate(lam_order):
            pts_l = data_by_lam[l]
            st = _summarize(pts_l)
            iqms.append(st["iqm"])
            jitter = rng.uniform(-0.14, 0.14, size=len(pts_l))
            for j_off, (env, v) in zip(jitter, pts_l):
                yv = min(max(v, y_floor), y_cap)
                ax.scatter(i + j_off, yv, color=box_col, s=42, alpha=0.88, edgecolors="white", linewidths=0.6, zorder=4)
                ax.annotate(
                    _short_env(env),
                    (i + j_off, yv),
                    fontsize=6.2,
                    alpha=0.72,
                    xytext=(3, 2),
                    textcoords="offset points",
                )
            if st["n"] > 0 and np.isfinite(st["iqm"]):
                ax.text(
                    i,
                    y_floor + 0.02,
                    f"IQM {(st['iqm']-1)*100:+.1f}%\n{st['wins']}W-{st['losses']}L (n={st['n']})",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "alpha": 0.92, "edgecolor": "#CBD5E1"},
                )

        ax.plot(
            np.arange(len(lam_order)),
            [min(v, y_cap) if np.isfinite(v) else np.nan for v in iqms],
            color="#F59E0B",
            marker="D",
            markersize=7.5,
            markeredgecolor="#111827",
            linewidth=2.0,
            label="IQM Trend",
            zorder=5,
        )
        ax.axhline(1.0, color="#DC2626", linestyle="--", linewidth=1.4, label=base_lbl, zorder=2)
        ax.set_xticks(np.arange(len(lam_order)))
        ax.set_xticklabels([f"λ = {l}" for l in lam_order], fontsize=9.5, fontweight="bold")
        ax.set_ylim(y_floor, y_cap + 0.06)
        ax.set_title(panel_title, fontsize=11.0, fontweight="bold")
        ax.grid(axis="y", linestyle=":", alpha=0.45)
        ax.legend(loc="upper right", fontsize=8.2, frameon=True)

    ax_td.set_ylabel("Relative AUC (1.0 = Parity, >1.0 = $E$ Wins)", fontsize=10)
    fig.suptitle(
        "Episodic / Trajectory Minibatching (`brax_traj_mb`): Matched-$\\lambda$ $E(\\lambda)$ vs. $\\mathrm{TD}(\\lambda)$ and $\\mathrm{TDRC}(\\lambda)$",
        fontsize=12.0,
        fontweight="bold",
    )
    fig.tight_layout()
    out_pdf = os.path.join(save_dir, "traj_mb_matched_lambda_vs_td_and_tdrc.pdf")
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Saved {out_pdf}")

    # --- 2. Markdown Table ---
    md_lines = [
        "# Trajectory Minibatching (`brax_traj_mb`): Matched-$\\lambda$ Comparison",
        "",
        "Compares `E(0)` at $\\lambda=0$ and `E(λ)` (exact scan) at $\\lambda \\in \\{0.4, 0.8, 0.95\\}$ directly against matched-$\\lambda$ `TD(λ)` and `TDRC(λ)` (`1.000` = parity).",
        "",
        "| $\\lambda$ | $E(\\lambda)$ vs. Matched $\\mathrm{TD}(\\lambda)$ (IQM / Med / Mean / W-L) | $E(\\lambda)$ vs. Matched $\\mathrm{TDRC}(\\lambda)$ (IQM / Med / Mean / W-L) |",
        "| :---: | :---: | :---: |",
    ]
    for l in lam_order:
        st_td = _summarize(vs_td[l])
        st_rc = _summarize(vs_tdrc[l])
        c_td = f"**{st_td['iqm']:.3f}** / {st_td['med']:.3f} / {st_td['mean']:.3f} ({st_td['wins']}W-{st_td['losses']}L, n={st_td['n']})" if st_td["n"] else "N/A"
        c_rc = f"**{st_rc['iqm']:.3f}** / {st_rc['med']:.3f} / {st_rc['mean']:.3f} ({st_rc['wins']}W-{st_rc['losses']}L, n={st_rc['n']})" if st_rc["n"] else "N/A"
        md_lines.append(f"| **{l}** | {c_td} | {c_rc} |")

    md_lines += ["", "## Per-Environment Breakdown (`E(λ) / TD(λ)` | `E(λ) / TDRC(λ)`)", ""]
    md_lines.append("| Environment | " + " | ".join(f"λ={l} (vs TD / vs TDRC)" for l in lam_order) + " |")
    md_lines.append("| :--- | " + " | ".join([":---:"] * len(lam_order)) + " |")
    td_map = {l: dict(vs_td[l]) for l in lam_order}
    rc_map = {l: dict(vs_tdrc[l]) for l in lam_order}
    for env in envs_sorted:
        cells = []
        for l in lam_order:
            vt = td_map[l].get(env, float("nan"))
            vr = rc_map[l].get(env, float("nan"))
            st_t = f"{vt:.3f}" if np.isfinite(vt) else "--"
            st_r = f"{vr:.3f}" if np.isfinite(vr) else "--"
            cells.append(f"{st_t} / {st_r}")
        md_lines.append(f"| {env} | " + " | ".join(cells) + " |")

    md_path = os.path.join(save_dir, "traj_mb_matched_lambda_vs_td_and_tdrc.md")
    with open(md_path, "w") as f:
        f.write("\n".join(md_lines) + "\n")
    print(f"[Table] Saved {md_path}")

    # --- 3. LaTeX Table ---
    tex_lines = [
        "% Auto-generated by scripts/pipeline/compile_cross_suite.py",
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\caption{Trajectory Minibatching (\\texttt{brax\\_traj\\_mb}): matched-$\\lambda$ relative Stage 2 AUC of $E(\\lambda)$ ($E(0)$ at $\\lambda=0$) versus matched $\\mathrm{TD}(\\lambda)$ and $\\mathrm{TDRC}(\\lambda)$ ($1.000$ = parity).}",
        "\\label{tab:traj_mb_matched_lambda}",
        "\\begin{tabular}{ccccc}",
        "\\toprule",
        " & \\multicolumn{2}{c}{$E(\\lambda)$ / Matched $\\mathrm{TD}(\\lambda)$} & \\multicolumn{2}{c}{$E(\\lambda)$ / Matched $\\mathrm{TDRC}(\\lambda)$} \\\\",
        "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5}",
        "$\\lambda$ & IQM (Mean) & W--L ($n$) & IQM (Mean) & W--L ($n$) \\\\",
        "\\midrule",
    ]
    for l in lam_order:
        st_td = _summarize(vs_td[l])
        st_rc = _summarize(vs_tdrc[l])
        c1 = f"\\textbf{{{st_td['iqm']:.3f}}} ({st_td['mean']:.3f})" if st_td["n"] else "--"
        c2 = f"{st_td['wins']}--{st_td['losses']} ({st_td['n']})" if st_td["n"] else "--"
        c3 = f"\\textbf{{{st_rc['iqm']:.3f}}} ({st_rc['mean']:.3f})" if st_rc["n"] else "--"
        c4 = f"{st_rc['wins']}--{st_rc['losses']} ({st_rc['n']})" if st_rc["n"] else "--"
        tex_lines.append(f"{l} & {c1} & {c2} & {c3} & {c4} \\\\")
    tex_lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]

    tex_path = os.path.join(save_dir, "traj_mb_matched_lambda_vs_td_and_tdrc.tex")
    with open(tex_path, "w") as f:
        f.write("\n".join(tex_lines) + "\n")
    print(f"[LaTeX] Saved {tex_path}")


def _generate_strongest_e_vs_td_brax(out_root: str, rows: list[dict[str, Any]], save_dir: str) -> None:
    """
    Strongest-vs-Strongest comparison on Brax (zero cherry-picking across minibatch regimes):
      - E(λ) in its strongest regime: Exact-scan Trajectory-MB (`brax_traj_mb`, chosen λ=0.8)
      - TD(λ) in its strongest regime: Transition-Shuffled MB (`brax`, chosen λ=0.95)
    Generates:
      1. strongest_e_vs_td_learning_curves.pdf  (10-env learning curves at chosen λ)
      2. strongest_e_vs_td_per_lambda.pdf       (matched-λ relative AUC box/IQM across λ ∈ {0, 0.4, 0.8, 0.95})
      3. strongest_e_vs_td_per_lambda_envs.pdf  (10-env AUC vs. λ curves for E(λ) Traj-MB vs. TD(λ) Trans-MB)
    """
    traj_pkl = os.path.join(out_root, "brax_traj_mb", "stage2_eval", "data", "sweep_metrics_all.pkl")
    trans_pkl = os.path.join(out_root, "brax", "stage2_eval", "data", "sweep_metrics_all.pkl")

    # --- 1. Learning Curves at Chosen λ (E(0.8) Traj-MB vs. TD(0.95) Trans-MB) ---
    if os.path.exists(traj_pkl) and os.path.exists(trans_pkl):
        with open(traj_pkl, "rb") as f:
            d_traj = pickle.load(f)
        with open(trans_pkl, "rb") as f:
            d_trans = pickle.load(f)

        runs_traj = d_traj.get("runs", {})
        runs_trans = d_trans.get("runs", {})
        bs_traj = d_traj.get("batch_sizes", {})
        bs_trans = d_trans.get("batch_sizes", {})

        envs = sorted(
            e for e in runs_traj
            if "e_lambda_exact" in runs_traj[e] and "global" in runs_traj[e]["e_lambda_exact"]
            and e in runs_trans and "td_lambda" in runs_trans[e] and "global" in runs_trans[e]["td_lambda"]
        )
        if envs:
            # Resolve chosen λ labels
            e_lams = sorted({
                round(float(runs_traj[e]["e_lambda_exact"]["global"].get("params", {}).get("E_LAMBDA", np.nan)), 4)
                for e in envs
            })
            td_lams = sorted({
                round(float(runs_trans[e]["td_lambda"]["global"].get("params", {}).get("VALUE_LAMBDA", np.nan)), 4)
                for e in envs
            })
            e_lbl = f"E({e_lams[0]:g}) [Traj-MB]" if len(e_lams) == 1 and np.isfinite(e_lams[0]) else "E(λ) [Traj-MB]"
            td_lbl = f"TD({td_lams[0]:g}) [Trans-MB]" if len(td_lams) == 1 and np.isfinite(td_lams[0]) else "TD(λ) [Trans-MB]"

            n_envs = len(envs)
            n_cols = min(5, n_envs)
            n_rows = int(np.ceil(n_envs / n_cols))
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.9 * n_cols, 3.1 * n_rows), squeeze=False)

            ratios: list[float] = []
            for idx, env in enumerate(envs):
                ax = axes[idx // n_cols][idx % n_cols]
                res_e = runs_traj[env]["e_lambda_exact"]["global"]
                res_td = runs_trans[env]["td_lambda"]["global"]

                ret_e = np.asarray(res_e["returned_episode_returns"], dtype=np.float64)
                ret_td = np.asarray(res_td["returned_episode_returns"], dtype=np.float64)
                if ret_e.ndim == 1:
                    ret_e = ret_e[None, :]
                if ret_td.ndim == 1:
                    ret_td = ret_td[None, :]

                mean_e = ret_e.mean(axis=0)
                sem_e = ret_e.std(axis=0) / max(np.sqrt(ret_e.shape[0]), 1.0)
                mean_td = ret_td.mean(axis=0)
                sem_td = ret_td.std(axis=0) / max(np.sqrt(ret_td.shape[0]), 1.0)

                x_e = np.arange(1, len(mean_e) + 1) * bs_traj.get(env, 1)
                x_td = np.arange(1, len(mean_td) + 1) * bs_trans.get(env, 1)

                ax.plot(x_e, mean_e, color="#7C3AED", lw=2.1, label=e_lbl)
                ax.fill_between(x_e, mean_e - sem_e, mean_e + sem_e, color="#7C3AED", alpha=0.16)
                ax.plot(x_td, mean_td, color="#2563EB", lw=2.0, ls="--", label=td_lbl)
                ax.fill_between(x_td, mean_td - sem_td, mean_td + sem_td, color="#2563EB", alpha=0.14)

                r_val = _signed_ratio(float(res_e["auc_mean"]), float(res_td["auc_mean"]))
                ratios.append(r_val)
                pct = (r_val - 1.0) * 100.0
                ax.set_title(f"{_short_env(env)} ({pct:+.1f}%)", fontsize=9.8, fontweight="bold")
                ax.set_xlabel("Env Steps", fontsize=8.5)
                if idx % n_cols == 0:
                    ax.set_ylabel("Episode Return", fontsize=8.5)
                ax.grid(True, linestyle=":", alpha=0.4)

            for idx in range(n_envs, n_rows * n_cols):
                axes[idx // n_cols][idx % n_cols].axis("off")

            handles, labels = axes[0][0].get_legend_handles_labels()
            if handles:
                fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=2, frameon=False, fontsize=10.0)
            wins = sum(1 for v in ratios if v > 1.005)
            losses = sum(1 for v in ratios if v < 0.995)
            fig.suptitle(
                f"Strongest vs. Strongest on Brax: {e_lbl} vs. {td_lbl}\n"
                f"AUC IQM = {_iqm(ratios):.3f} ({(_iqm(ratios)-1)*100:+.1f}%) | Mean = {np.mean(ratios):.3f} | {wins}W–{losses}L (n={n_envs})",
                fontsize=11.5,
                fontweight="bold",
                y=1.05,
            )
            fig.tight_layout(rect=[0, 0, 1, 0.94])
            out_lc = os.path.join(save_dir, "strongest_e_vs_td_learning_curves.pdf")
            fig.savefig(out_lc, format="pdf", bbox_inches="tight")
            plt.close(fig)
            print(f"[Plot] Saved {out_lc} (IQM={_iqm(ratios):.3f}, {wins}W-{losses}L)")

    # --- 2 & 3. Per-λ Comparison (E(λ) Traj-MB vs. TD(λ) Trans-MB) ---
    lam_order = ["0.0", "0.4", "0.8", "0.95"]
    lam_floats = [0.0, 0.4, 0.8, 0.95]

    auc_traj: dict[tuple[str, str], float] = {}
    auc_trans: dict[tuple[str, str], float] = {}
    all_envs: set[str] = set()

    for r in rows:
        v = _to_float(r.get("auc_mean"))
        if not np.isfinite(v):
            continue
        if r["suite"] == "brax_traj_mb":
            if r["eval_mode"] == "global" and r["method"] == "e_0_v_aux":
                auc_traj[(r["env"], "0.0")] = v
                all_envs.add(r["env"])
            elif r["eval_mode"] == "per_lambda" and r["method"] == "e_lambda_exact":
                for l in ("0.4", "0.8", "0.95"):
                    if r.get("tag") == f"lam={l}":
                        auc_traj[(r["env"], l)] = v
                        all_envs.add(r["env"])
        elif r["suite"] == "brax":
            if r["eval_mode"] == "global" and r["method"] == "td_0":
                auc_trans[(r["env"], "0.0")] = v
                all_envs.add(r["env"])
            elif r["eval_mode"] == "per_lambda" and r["method"] == "td_lambda":
                for l in ("0.4", "0.8", "0.95"):
                    if r.get("tag") == f"lam={l}":
                        auc_trans[(r["env"], l)] = v
                        all_envs.add(r["env"])

    envs_sorted = sorted(all_envs)
    by_lam: dict[str, list[tuple[str, float]]] = {l: [] for l in lam_order}
    for l in lam_order:
        for env in envs_sorted:
            ev = auc_traj.get((env, l), float("nan"))
            tv = auc_trans.get((env, l), float("nan"))
            ratio = _signed_ratio(ev, tv)
            if np.isfinite(ratio):
                by_lam[l].append((env, ratio))

    if any(len(v) > 0 for v in by_lam.values()):
        # 2a. Aggregate Per-λ Box & IQM Plot
        fig, ax = plt.subplots(figsize=(7.6, 5.2))
        y_floor, y_cap = 0.78, 2.20
        raw_lists = [[p[1] for p in by_lam[l]] for l in lam_order]
        clip_lists = [[min(max(v, y_floor), y_cap) for v in vs] for vs in raw_lists]

        bp = ax.boxplot(
            clip_lists,
            positions=np.arange(len(lam_order)),
            widths=0.45,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#111827", "linewidth": 2.0},
            whiskerprops={"color": "#475569", "linewidth": 1.2},
            capprops={"color": "#475569", "linewidth": 1.2},
        )
        for patch in bp["boxes"]:
            patch.set_facecolor("#7C3AED")
            patch.set_alpha(0.22)
            patch.set_edgecolor("#7C3AED")
            patch.set_linewidth(1.5)

        rng = np.random.default_rng(11)
        iqms: list[float] = []
        for i, l in enumerate(lam_order):
            pts_l = by_lam[l]
            vals_l = [p[1] for p in pts_l]
            iqm_v = _iqm(vals_l)
            iqms.append(iqm_v)
            jitter = rng.uniform(-0.14, 0.14, size=len(pts_l))
            for j_off, (env, v) in zip(jitter, pts_l):
                yv = min(max(v, y_floor), y_cap)
                ax.scatter(i + j_off, yv, color="#7C3AED", s=44, alpha=0.88, edgecolors="white", linewidths=0.6, zorder=4)
                ax.annotate(_short_env(env), (i + j_off, yv), fontsize=6.5, alpha=0.75, xytext=(3, 2), textcoords="offset points")
            wins = sum(1 for v in vals_l if v > 1.005)
            losses = sum(1 for v in vals_l if v < 0.995)
            if vals_l:
                ax.text(
                    i,
                    y_floor + 0.02,
                    f"IQM {(iqm_v-1)*100:+.1f}%\n{wins}W-{losses}L (n={len(vals_l)})",
                    ha="center",
                    va="bottom",
                    fontsize=8.0,
                    bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "alpha": 0.92, "edgecolor": "#CBD5E1"},
                )

        ax.plot(
            np.arange(len(lam_order)),
            [min(v, y_cap) if np.isfinite(v) else np.nan for v in iqms],
            color="#F59E0B",
            marker="D",
            markersize=7.5,
            markeredgecolor="#111827",
            linewidth=2.0,
            label="IQM Trend",
            zorder=5,
        )
        ax.axhline(1.0, color="#DC2626", linestyle="--", linewidth=1.4, label="TD(λ) [Trans-MB] Baseline (= 1.0)", zorder=2)
        ax.set_xticks(np.arange(len(lam_order)))
        ax.set_xticklabels([f"λ = {l}" for l in lam_order], fontsize=9.5, fontweight="bold")
        ax.set_ylim(y_floor, y_cap + 0.06)
        ax.set_ylabel("Relative AUC: $E(\\lambda)$ [Traj-MB] / $\\mathrm{TD}(\\lambda)$ [Trans-MB]", fontsize=9.8)
        ax.set_title("Strongest vs. Strongest Per-$\\lambda$: $E(\\lambda)$ [Traj-MB] vs. $\\mathrm{TD}(\\lambda)$ [Trans-MB]", fontsize=10.8, fontweight="bold")
        ax.grid(axis="y", linestyle=":", alpha=0.45)
        ax.legend(loc="upper right", fontsize=8.5, frameon=True)
        fig.tight_layout()
        out_pl = os.path.join(save_dir, "strongest_e_vs_td_per_lambda.pdf")
        fig.savefig(out_pl, format="pdf", bbox_inches="tight")
        plt.close(fig)
        print(f"[Plot] Saved {out_pl}")

        # 2b. Per-Environment AUC vs. λ Curves (10-panel grid)
        n_e = len(envs_sorted)
        n_c = min(5, n_e)
        n_r = int(np.ceil(n_e / n_c))
        fig, axes = plt.subplots(n_r, n_c, figsize=(3.7 * n_c, 2.9 * n_r), squeeze=False)
        for idx, env in enumerate(envs_sorted):
            ax = axes[idx // n_c][idx % n_c]
            ex, ey = [], []
            tx, ty = [], []
            for lf, ls in zip(lam_floats, lam_order):
                if (env, ls) in auc_traj:
                    ex.append(lf)
                    ey.append(auc_traj[(env, ls)])
                if (env, ls) in auc_trans:
                    tx.append(lf)
                    ty.append(auc_trans[(env, ls)])
            if ex:
                ax.plot(ex, ey, color="#7C3AED", marker="o", markersize=5.0, lw=2.1, label="E(λ) [Traj-MB]")
            if tx:
                ax.plot(tx, ty, color="#2563EB", marker="s", markersize=4.5, lw=1.9, ls="--", label="TD(λ) [Trans-MB]")
            ax.set_title(_short_env(env), fontsize=9.8, fontweight="bold")
            ax.set_xticks(lam_floats)
            ax.set_xticklabels(lam_order, fontsize=8.0)
            ax.set_xlabel("λ", fontsize=8.5)
            if idx % n_c == 0:
                ax.set_ylabel("AUC Return", fontsize=8.5)
            ax.grid(True, linestyle=":", alpha=0.4)

        for idx in range(n_e, n_r * n_c):
            axes[idx // n_c][idx % n_c].axis("off")

        handles, labels = axes[0][0].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=2, frameon=False, fontsize=10.0)
        fig.suptitle(
            "Strongest vs. Strongest Per-Environment AUC vs. $\\lambda$: $E(\\lambda)$ [Traj-MB] vs. $\\mathrm{TD}(\\lambda)$ [Trans-MB]",
            fontsize=11.5,
            fontweight="bold",
            y=1.03,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        out_ple = os.path.join(save_dir, "strongest_e_vs_td_per_lambda_envs.pdf")
        fig.savefig(out_ple, format="pdf", bbox_inches="tight")
        plt.close(fig)
        print(f"[Plot] Saved {out_ple}")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Compile cross-suite Stage 2 results & publication scatters")
    p.add_argument("--out_root", type=str, default="results/pipeline")
    p.add_argument("--suites", nargs="+", default=None, help="Optional subset of suites to compile")
    p.add_argument("--save_dir", type=str, default=None)
    p.add_argument("--use_paper_anchor_e", action="store_true", help="Map paper_anchor_e_* to primary E methods")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    save_dir = args.save_dir or os.path.join(args.out_root, "cross_suite")
    os.makedirs(save_dir, exist_ok=True)

    rows = load_all_csvs(args.out_root, suites=args.suites, use_paper_anchor_e=args.use_paper_anchor_e)
    agg_exclude = (
        tuple(
            s for s in DEFAULT_AGG_EXCLUDE_SUITES
            if s not in args.suites or (s == "brax_traj_mb" and "brax" in args.suites)
        )
        if args.suites
        else DEFAULT_AGG_EXCLUDE_SUITES
    )
    if not rows:
        print("No rows loaded; exiting.")
        return

    master_csv = os.path.join(save_dir, "all_suites_summary.csv")
    fieldnames = list(rows[0].keys())
    with open(master_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[Master CSV] Wrote {len(rows)} rows -> {master_csv}")

    # 1. Primary Diagnostic Scatters at Intermediate λ = 0.8 (r_rot,c and ρ_c)
    _plot_diagnostic_scatter(
        rows=rows,
        x_col="diag_r_rot_c_mean",
        x_label="TD(0.8) Centered Split-Half Rotation Ratio ($r_{\\mathrm{rot},c}$)",
        y_col="rel_auc_vs_matched_td",
        y_label="Relative Performance: $E(0.8)$ vs. $\\mathrm{TD}(0.8)$ (1.0 = Parity)",
        e_method="e_lambda_v_aux",
        td_method="td_lambda",
        eval_mode="per_lambda",
        filter_tag="lam=0.8",
        title="All-Suite Intermediate-$\\lambda$ ($\\lambda=0.8$): $E(0.8)$ vs. $\\mathrm{TD}(0.8)$ by Rotation Ratio",
        out_pdf=os.path.join(save_dir, "scatter_r_rot_vs_e08_over_td08.pdf"),
    )
    _plot_diagnostic_scatter(
        rows=rows,
        x_col="diag_rho_c_mean",
        x_label="TD(0.8) Centered Gradient Aliasing ($\\rho_c$)",
        y_col="rel_auc_vs_matched_td",
        y_label="Relative Performance: $E(0.8)$ vs. $\\mathrm{TD}(0.8)$ (1.0 = Parity)",
        e_method="e_lambda_v_aux",
        td_method="td_lambda",
        eval_mode="per_lambda",
        filter_tag="lam=0.8",
        title="All-Suite Intermediate-$\\lambda$ ($\\lambda=0.8$): $E(0.8)$ vs. $\\mathrm{TD}(0.8)$ by Gradient Aliasing",
        out_pdf=os.path.join(save_dir, "scatter_rho_c_vs_e08_over_td08.pdf"),
    )

    # 2. 1-Step E(0) vs TD(0): r_rot,c and ρ_c scatters
    _plot_diagnostic_scatter(
        rows=rows,
        x_col="diag_r_rot_c_mean",
        x_label="TD(0) Centered Split-Half Rotation Ratio ($r_{\\mathrm{rot},c}$)",
        y_col="rel_auc_vs_td0",
        y_label="Relative Performance: $E(0)$ vs. $\\mathrm{TD}(0)$ (1.0 = Parity)",
        e_method="e_0_v_aux",
        td_method="td_0",
        eval_mode="global",
        title="All-Suite Cross-Benchmark: 1-Step $E(0)$ vs. $\\mathrm{TD}(0)$ by Rotation Ratio",
        out_pdf=os.path.join(save_dir, "scatter_r_rot_vs_e0_over_td0.pdf"),
    )
    _plot_diagnostic_scatter(
        rows=rows,
        x_col="diag_rho_c_mean",
        x_label="TD(0) Centered Gradient Aliasing ($\\rho_c$)",
        y_col="rel_auc_vs_td0",
        y_label="Relative Performance: $E(0)$ vs. $\\mathrm{TD}(0)$ (1.0 = Parity)",
        e_method="e_0_v_aux",
        td_method="td_0",
        eval_mode="global",
        title="All-Suite Cross-Benchmark: 1-Step $E(0)$ vs. $\\mathrm{TD}(0)$ by Gradient Aliasing",
        out_pdf=os.path.join(save_dir, "scatter_rho_c_vs_e0_over_td0.pdf"),
    )


    # 3. Global Tuned E(λ) vs TD(λ): r_rot,c and ρ_c scatters
    _plot_diagnostic_scatter(
        rows=rows,
        x_col="diag_r_rot_c_mean",
        x_label="TD($\\lambda$) Centered Split-Half Rotation Ratio ($r_{\\mathrm{rot},c}$)",
        y_col="rel_auc_vs_td_lambda",
        y_label="Relative Performance: $E(\\lambda)$ vs. $\\mathrm{TD}(\\lambda)$ (1.0 = Parity)",
        e_method="e_lambda_v_aux",
        td_method="td_lambda",
        eval_mode="global",
        title="All-Suite Global Tuned: $E(\\lambda)$ vs. $\\mathrm{TD}(\\lambda)$ by Rotation Ratio",
        out_pdf=os.path.join(save_dir, "scatter_r_rot_vs_elam_over_tdlam.pdf"),
    )
    _plot_diagnostic_scatter(
        rows=rows,
        x_col="diag_rho_c_mean",
        x_label="TD($\\lambda$) Centered Gradient Aliasing ($\\rho_c$)",
        y_col="rel_auc_vs_td_lambda",
        y_label="Relative Performance: $E(\\lambda)$ vs. $\\mathrm{TD}(\\lambda)$ (1.0 = Parity)",
        e_method="e_lambda_v_aux",
        td_method="td_lambda",
        eval_mode="global",
        title="All-Suite Global Tuned: $E(\\lambda)$ vs. $\\mathrm{TD}(\\lambda)$ by Gradient Aliasing",
        out_pdf=os.path.join(save_dir, "scatter_rho_c_vs_elam_over_tdlam.pdf"),
    )


    # 4. Advisor / Paper Summary Figures & Tables (Items 1, 2, 5)
    _plot_item1_overall_e_vs_td_lambda(
        rows=rows,
        out_pdf=os.path.join(save_dir, "item1_overall_e_vs_td_lambda.pdf"),
        exclude_suites=agg_exclude,
    )
    _plot_item1b_overall_e0_vs_mc(
        rows=rows,
        out_pdf=os.path.join(save_dir, "item1b_overall_e0_vs_mc.pdf"),
        exclude_suites=agg_exclude,
    )
    _plot_item1c_overall_e08_vs_td08(
        rows=rows,
        out_pdf=os.path.join(save_dir, "item1c_overall_e08_vs_td08.pdf"),
        exclude_suites=agg_exclude,
    )
    _plot_item2_per_lambda_e_vs_td(
        rows=rows,
        out_pdf=os.path.join(save_dir, "item2_per_lambda_e_vs_td.pdf"),
        exclude_suites=agg_exclude,
    )
    _generate_item5_all_variants(rows=rows, save_dir=save_dir, exclude_suites=agg_exclude)
    _generate_traj_mb_master_table(rows=rows, save_dir=save_dir)
    _generate_traj_mb_matched_lambda(rows=rows, save_dir=save_dir)
    _generate_strongest_e_vs_td_brax(out_root=args.out_root, rows=rows, save_dir=save_dir)
    _plot_rotation_per_lambda(
        rows=rows,
        out_pdf=os.path.join(save_dir, "rotation_per_lambda.pdf"),
        out_png=os.path.join(save_dir, "rotation_per_lambda.png"),
    )


if __name__ == "__main__":
    main()
