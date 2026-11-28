#!/bin/bash
# scripts/pipeline/submit_brax_vs_mjx_diag.sh
#
# End-to-end SLURM diagnostic pipeline answering:
#   "Why did E(λ) win on Brax but lose on simple MJX tasks (HopperStand, FingerSpin)?"
#
# Behaviour:
#   1. Reuses cached `results/pipeline/brax/stage2_eval/` if already present.
#   2. If `results/pipeline/mjx_dmc_diag/stage2_eval/data/cross_suite_summary.csv` is missing
#      (or `--force` is passed), submits the full `mjx_dmc_diag` pipeline (Stage 1 -> Select -> Stage 2 -> Consolidate).
#   3. Optional `--with-norm-rew`: also submits a parallel `NORMALIZE_REW=true` run into
#      `results/pipeline/mjx_dmc_diag_normrew/` to test reward-normalization vs. `v_aux` lag directly.
#   4. Chains `diagnose_brax_vs_mjx.py` (CPU) to aggregate everything into:
#      `results/pipeline/diagnostics_brax_vs_mjx/`
#
# Usage:
#   ./scripts/pipeline/submit_brax_vs_mjx_diag.sh [--with-norm-rew] [--force] [--dry-run]

set -e

WITH_NORM_REW=0
FORCE=0
DRY_RUN=0
for arg in "$@"; do
    case "$arg" in
        --with-norm-rew) WITH_NORM_REW=1 ;;
        --force) FORCE=1 ;;
        --dry-run) DRY_RUN=1 ;;
        *) echo "Unknown flag: $arg"; exit 1 ;;
    esac
done

[ -f "scripts/pipeline/suite_registry.py" ] || cd "$(dirname "$0")/../.."
REPO_ROOT="$(pwd)"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH}"

DATE=${DATE:-$(date +%Y-%m-%d)}
OUT_ROOT=${OUT_ROOT:-"results/pipeline"}
CONFIGS_DIR=${CONFIGS_DIR:-"configs/tuned"}
DIAG_OUT_DIR=${DIAG_OUT_DIR:-"${OUT_ROOT}/diagnostics_brax_vs_mjx"}
LOG_DIR="slurm/${DATE}/pipeline_diag_brax_vs_mjx"
mkdir -p "$LOG_DIR"

if [ -f "/home/users/ds541/.pyenv/versions/3.10.15/envs/gymnax/bin/python" ]; then
    CPU_PYTHON="/home/users/ds541/.pyenv/versions/3.10.15/envs/gymnax/bin/python"
elif [ -f "/Users/dillonsandhu/.pyenv/versions/gymnax/bin/python" ]; then
    CPU_PYTHON="/Users/dillonsandhu/.pyenv/versions/gymnax/bin/python"
else
    CPU_PYTHON="python3"
fi

DRY_FLAG=()
[ "$DRY_RUN" = "1" ] && DRY_FLAG+=(--dry-run)

DEP_JIDS=()

# 1. Run mjx_dmc_diag (default NORMALIZE_REW=false) if not already cached
DMC_CSV="${OUT_ROOT}/mjx_dmc_diag/stage2_eval/data/cross_suite_summary.csv"
if [ "$FORCE" = "1" ] || [ ! -f "$DMC_CSV" ]; then
    echo "=== Submitting mjx_dmc_diag pipeline (HopperStand, FingerSpin; NORMALIZE_REW=false) ==="
    OUT=$(OUT_ROOT="$OUT_ROOT" CONFIGS_DIR="$CONFIGS_DIR" \
        ./scripts/pipeline/submit_pipeline.sh mjx_dmc_diag "${DRY_FLAG[@]}")
    echo "$OUT"
    POST_ID=$(echo "$OUT" | awk '/Stage 2 Consolidate Job:/ {print $NF}')
    [ -n "$POST_ID" ] && DEP_JIDS+=("$POST_ID")
else
    echo "[Cached] Found $DMC_CSV — skipping mjx_dmc_diag GPU runs."
fi

# 2. Optional: run NORMALIZE_REW=true ablation into results/pipeline/mjx_dmc_diag_normrew/
if [ "$WITH_NORM_REW" = "1" ]; then
    NR_OUT_ROOT="${OUT_ROOT}/mjx_dmc_diag_normrew"
    NR_CFG_DIR="${CONFIGS_DIR}_normrew"
    NR_CSV="${NR_OUT_ROOT}/mjx_dmc_diag/stage2_eval/data/cross_suite_summary.csv"
    if [ "$FORCE" = "1" ] || [ ! -f "$NR_CSV" ]; then
        echo "=== Submitting mjx_dmc_diag NORMALIZE_REW=true ablation ==="
        OUT_NR=$(OUT_ROOT="$NR_OUT_ROOT" CONFIGS_DIR="$NR_CFG_DIR" NORMALIZE_REW="true" \
            ./scripts/pipeline/submit_pipeline.sh mjx_dmc_diag "${DRY_FLAG[@]}")
        echo "$OUT_NR"
        POST_NR=$(echo "$OUT_NR" | awk '/Stage 2 Consolidate Job:/ {print $NF}')
        [ -n "$POST_NR" ] && DEP_JIDS+=("$POST_NR")
    else
        echo "[Cached] Found $NR_CSV — skipping NORMALIZE_REW=true GPU runs."
    fi
fi

# 3. Chain CPU diagnostic aggregator into results/pipeline/diagnostics_brax_vs_mjx/
DEP_ARG=()
if [ "${#DEP_JIDS[@]}" -gt 0 ]; then
    DEP_STR=$(IFS=:; echo "${DEP_JIDS[*]}")
    DEP_ARG=(--dependency="afterany:${DEP_STR}")
fi

if [ "$DRY_RUN" = "1" ]; then
    echo "[DRY-RUN] sbatch --job-name=diag_brax_mjx --partition=compsci --cpus-per-task=2 --mem=16G --time=00:30:00 ${DEP_ARG[*]} --chdir=$REPO_ROOT --output=${LOG_DIR}/%j_diag.out --error=${LOG_DIR}/%j_diag.err --wrap=\"JAX_PLATFORMS=cpu $CPU_PYTHON scripts/pipeline/diagnose_brax_vs_mjx.py --out_root '$OUT_ROOT' --configs_dir '$CONFIGS_DIR' --diag_out_dir '$DIAG_OUT_DIR'\""
else
    DIAG_JID=$(sbatch --parsable \
        --job-name="diag_brax_mjx" \
        --partition=compsci \
        --cpus-per-task=2 \
        --mem=16G \
        --time=00:30:00 \
        "${DEP_ARG[@]}" \
        --chdir="$REPO_ROOT" \
        --output="${LOG_DIR}/%j_diag.out" \
        --error="${LOG_DIR}/%j_diag.err" \
        --wrap="JAX_PLATFORMS=cpu $CPU_PYTHON scripts/pipeline/diagnose_brax_vs_mjx.py --out_root '$OUT_ROOT' --configs_dir '$CONFIGS_DIR' --diag_out_dir '$DIAG_OUT_DIR'")
    echo "=== Submitted Brax vs. MJX Diagnostic Aggregator -> Job $DIAG_JID ==="
    echo "  Report & Plots: ${DIAG_OUT_DIR}/"
fi
