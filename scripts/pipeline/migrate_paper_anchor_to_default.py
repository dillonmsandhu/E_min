#!/usr/bin/env python3
"""
scripts/pipeline/migrate_paper_anchor_to_default.py

Safely migrates Stage 1 caches, tuned JSON configs, and Stage 2 per-env pickles
after promoting `paper_anchor_e_*` (exact episodic paper E) to the default `e_*` keys
and archiving the old 2x-Dirichlet critics as `pre_12_23_e_*`.

Two modes:
  1. `--promote` (for suites where `paper_anchor_e_*` ALREADY finished, e.g. brax_traj_mb, gymnax, minatar):
       - Archives existing `e_0_v_aux`, `e_lambda_v_aux`, `e_lambda_exact` -> `pre_12_23_e_*`
       - Promotes `paper_anchor_e_*` -> `e_*` in Stage 1, configs/tuned, and Stage 2 per_env pickles.
  2. `--archive-only` (for suites not yet re-run, e.g. brax, mjx_dmc, mjx_locomotion, minatar_pooled):
       - Archives existing `e_0_v_aux`, `e_lambda_v_aux`, `e_lambda_exact` -> `pre_12_23_e_*`
         in Stage 1, configs/tuned, and Stage 2 per_env pickles so fresh runs of `e_0_v_aux` / `e_lambda_*`
         never hit stale pre-12/23 `[CACHED]` entries, while keeping all `td_*`, `mc`, `tdrc_*` caches intact.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import shutil
from typing import Any

OLD_TO_ARCHIVE = {
    "e_0_v_aux": "pre_12_23_e_0_v_aux",
    "e_lambda_v_aux": "pre_12_23_e_lambda_v_aux",
    "e_lambda_exact": "pre_12_23_e_lambda_exact",
}
PROMOTE_TO_DEFAULT = {
    "paper_anchor_e_0_v_aux": "e_0_v_aux",
    "paper_anchor_e_lambda_v_aux": "e_lambda_v_aux",
    "paper_anchor_e_lambda_exact": "e_lambda_exact",
}


def _remap_pkl_runs(pkl_path: str, mapping: dict[str, str], dry_run: bool) -> bool:
    with open(pkl_path, "rb") as f:
        payload = pickle.load(f)
    runs = payload.get("runs", {})
    changed = False
    for env, env_dict in list(runs.items()):
        new_env_dict: dict[str, Any] = {}
        for m, tag_dict in env_dict.items():
            new_m = mapping.get(m, m)
            if new_m != m:
                changed = True
            new_env_dict[new_m] = tag_dict
        runs[env] = new_env_dict
    if changed and not dry_run:
        with open(pkl_path, "wb") as f:
            pickle.dump(payload, f)
    return changed


def migrate_suite(out_root: str, configs_dir: str, suite: str, promote: bool, dry_run: bool) -> None:
    print(f"=== Migrating suite '{suite}' (mode={'promote' if promote else 'archive-only'}, dry_run={dry_run}) ===")

    # 1. Stage 1 tuning directories: <out_root>/<suite>/stage1_tune/<env>/<algo>/
    s1_root = os.path.join(out_root, suite, "stage1_tune")
    if os.path.isdir(s1_root):
        for env_dir in sorted(glob.glob(os.path.join(s1_root, "*"))):
            if not os.path.isdir(env_dir):
                continue
            for old_k, arc_k in OLD_TO_ARCHIVE.items():
                src = os.path.join(env_dir, old_k)
                dst = os.path.join(env_dir, arc_k)
                if os.path.isdir(src) and not os.path.exists(dst):
                    print(f"  [S1 archive] {src} -> {dst}")
                    if not dry_run:
                        shutil.move(src, dst)
                        pkl = os.path.join(dst, "sweep_metrics_all.pkl")
                        if os.path.exists(pkl):
                            _remap_pkl_runs(pkl, {old_k: arc_k}, dry_run=False)
            if promote:
                for p_k, def_k in PROMOTE_TO_DEFAULT.items():
                    src = os.path.join(env_dir, p_k)
                    dst = os.path.join(env_dir, def_k)
                    if os.path.isdir(src) and not os.path.exists(dst):
                        print(f"  [S1 promote] {src} -> {dst}")
                        if not dry_run:
                            shutil.move(src, dst)
                            pkl = os.path.join(dst, "sweep_metrics_all.pkl")
                            if os.path.exists(pkl):
                                _remap_pkl_runs(pkl, {p_k: def_k}, dry_run=False)

    # 2. Tuned JSON configs: <configs_dir>/<suite>/<algo>[_lam*].json
    cfg_root = os.path.join(configs_dir, suite)
    if os.path.isdir(cfg_root):
        for old_k, arc_k in OLD_TO_ARCHIVE.items():
            for p in sorted(glob.glob(os.path.join(cfg_root, f"{old_k}*.json"))):
                fname = os.path.basename(p)
                if not (fname == f"{old_k}.json" or fname.startswith(f"{old_k}_lam")):
                    continue
                dst = os.path.join(cfg_root, fname.replace(old_k, arc_k, 1))
                if not os.path.exists(dst):
                    print(f"  [Config archive] {fname} -> {os.path.basename(dst)}")
                    if not dry_run:
                        shutil.move(p, dst)
        if promote:
            for p_k, def_k in PROMOTE_TO_DEFAULT.items():
                for p in sorted(glob.glob(os.path.join(cfg_root, f"{p_k}*.json"))):
                    fname = os.path.basename(p)
                    if not (fname == f"{p_k}.json" or fname.startswith(f"{p_k}_lam")):
                        continue
                    dst = os.path.join(cfg_root, fname.replace(p_k, def_k, 1))
                    if not os.path.exists(dst):
                        print(f"  [Config promote] {fname} -> {os.path.basename(dst)}")
                        if not dry_run:
                            shutil.move(p, dst)

    # 3. Stage 2 per-env pickles: <out_root>/<suite>/stage2_eval/data/per_env/*.pkl
    per_env_dir = os.path.join(out_root, suite, "stage2_eval", "data", "per_env")
    if os.path.isdir(per_env_dir):
        mapping = {**OLD_TO_ARCHIVE, **(PROMOTE_TO_DEFAULT if promote else {})}
        remapped = 0
        renamed_files = 0
        for p in sorted(glob.glob(os.path.join(per_env_dir, "*.pkl"))):
            if _remap_pkl_runs(p, mapping, dry_run=dry_run):
                remapped += 1
            # Also rename sharded filenames <env>__<algo>_<mode>.pkl cleanly
            fname = os.path.basename(p)
            if "__" in fname:
                env_part, rest = fname.split("__", 1)
                new_rest = rest
                for k_src, k_dst in OLD_TO_ARCHIVE.items():
                    if rest.startswith(f"{k_src}_"):
                        new_rest = rest.replace(f"{k_src}_", f"{k_dst}_", 1)
                        break
                if promote and new_rest == rest:
                    for k_src, k_dst in PROMOTE_TO_DEFAULT.items():
                        if rest.startswith(f"{k_src}_"):
                            new_rest = rest.replace(f"{k_src}_", f"{k_dst}_", 1)
                            break
                if new_rest != rest:
                    dst = os.path.join(per_env_dir, f"{env_part}__{new_rest}")
                    if not os.path.exists(dst):
                        if not dry_run:
                            shutil.move(p, dst)
                        renamed_files += 1
        print(f"  [S2 per_env] remapped {remapped} pickle(s), renamed {renamed_files} sharded file(s)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suites", nargs="+", required=True)
    ap.add_argument("--out_root", default="results/pipeline")
    ap.add_argument("--configs_dir", default="configs/tuned")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--promote", action="store_true")
    group.add_argument("--archive-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    for s in args.suites:
        migrate_suite(args.out_root, args.configs_dir, s, promote=args.promote, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
