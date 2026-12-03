#!/bin/bash
# scripts/brax/submit_traj_mb_comparison.sh
#
# Submits controlled trajectory-minibatch Brax comparison across all 10 Brax envs:
#   td_lambda vs. tdrc_lambda vs. tdc_lambda vs. e_lambda_exact vs. e_lambda_geom
# all using identical `shuffle_and_batch_trajectories` and shared actor/critic λ.
#
# Usage:
#   ./scripts/brax/submit_traj_mb_comparison.sh
#   LAM=0.8 CRITIC_LR=0.001 N_SEEDS=10 ./scripts/brax/submit_traj_mb_comparison.sh

set -e

[ -f "scripts/brax/run_traj_mb_comparison.py" ] || cd "$(dirname "$0")/../.."
REPO_ROOT="$(pwd)"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH}"

LAM=${LAM:-0.8}
CRITIC_LR=${CRITIC_LR:-0.001}
CRITIC_EPOCHS=${CRITIC_EPOCHS:-4}
N_SEEDS=${N_SEEDS:-10}
SEED_CHUNK=${SEED_CHUNK:-5}
OUT_DIR=${OUT_DIR:-"results/brax_traj_mb_comparison"}
METHODS=${METHODS:-"td_lambda tdrc_lambda tdc_lambda e_lambda_exact e_lambda_geom mc"}
DATE=${DATE:-$(date +%Y-%m-%d)}
LOG_DIR="slurm/${DATE}/brax_traj_mb_lam${LAM}_lr${CRITIC_LR}"
mkdir -p "$LOG_DIR"

if [ -f "/home/users/ds541/.pyenv/versions/3.10.15/envs/gymnax/bin/python" ]; then
    PYTHON="/home/users/ds541/.pyenv/versions/3.10.15/envs/gymnax/bin/python"
else
    PYTHON="python3"
fi

ENVS="hopper halfcheetah walker2d ant humanoid inverted_pendulum inverted_double_pendulum pusher reacher swimmer"

JIDS=()
for ENV_NAME in $ENVS; do
    GRES="gpu:a5000:1"
    if [ "$ENV_NAME" = "humanoid" ]; then
        GRES="gpu:a6000:1"
    fi
    JID=$(sbatch --parsable \
        --job-name="tmb_${ENV_NAME}" \
        --partition=compsci-gpu \
        --gres="$GRES" \
        --cpus-per-task=2 \
        --mem=24G \
        --time=04:00:00 \
        --chdir="$REPO_ROOT" \
        --output="${LOG_DIR}/%j_${ENV_NAME}.out" \
        --error="${LOG_DIR}/%j_${ENV_NAME}.err" \
        --wrap="XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1 $PYTHON -u scripts/brax/run_traj_mb_comparison.py --env $ENV_NAME --methods $METHODS --lam $LAM --critic_lr $CRITIC_LR --critic_epochs $CRITIC_EPOCHS --n_seeds $N_SEEDS --seed_chunk_size $SEED_CHUNK --out_dir $OUT_DIR")
    echo "  [Submitted] $ENV_NAME ($GRES) -> Job $JID"
    JIDS+=("$JID")
done

DEP=$(IFS=:; echo "${JIDS[*]}")
CONSOL_JID=$(sbatch --parsable \
    --job-name="tmb_consolidate" \
    --partition=compsci \
    --cpus-per-task=2 \
    --mem=8G \
    --time=00:15:00 \
    --dependency="afterany:${DEP}" \
    --chdir="$REPO_ROOT" \
    --output="${LOG_DIR}/%j_consolidate.out" \
    --error="${LOG_DIR}/%j_consolidate.err" \
    --wrap="JAX_PLATFORMS=cpu $PYTHON scripts/brax/run_traj_mb_comparison.py --consolidate --lam $LAM --critic_lr $CRITIC_LR --critic_epochs $CRITIC_EPOCHS --out_dir $OUT_DIR")

echo "=== Submitted 10 Brax envs + consolidation job $CONSOL_JID ==="
echo "  Outputs: ${OUT_DIR}/lam${LAM}_lr${CRITIC_LR}/"
echo "  Logs:    ${LOG_DIR}/"
