#!/bin/bash
#SBATCH --job-name=mjx_depth_go1
#SBATCH --output=slurm/depth_scaling/%A_%a.out
#SBATCH --error=slurm/depth_scaling/%A_%a.err
#SBATCH --time=06:00:00
#SBATCH --partition=compsci-gpu
#SBATCH --gres=gpu:a5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --array=0-24

# Self-contained SLURM array for Go1Handstand depth scaling (Wang et al. ResNet-MLP):
#   5 algos × 5 depths {4, 8, 16, 32, 64} = 25 parallel GPU tasks.
#
# Submit from E_min repo root:
#   mkdir -p slurm/depth_scaling
#   sbatch scripts/mjx/sweep_depth_scaling/run_slurm_array.sh
#
# After all array tasks finish, generate plots & tables:
#   JAX_PLATFORMS=cpu .venv_mjx/bin/python scripts/mjx/sweep_depth_scaling/run_depth_scaling.py \
#       --env Go1Handstand --plot_only

set -e

if [ -n "$SLURM_SUBMIT_DIR" ]; then
    cd "$SLURM_SUBMIT_DIR"
fi
REPO_ROOT="$(pwd)"
mkdir -p slurm/depth_scaling
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONUNBUFFERED=1

# Resolve MJX Python interpreter
if [ -x "$REPO_ROOT/.venv_mjx/bin/python" ]; then
    PYTHON="$REPO_ROOT/.venv_mjx/bin/python"
elif [ -f "/home/users/ds541/.pyenv/versions/mjx/bin/python" ]; then
    PYTHON="/home/users/ds541/.pyenv/versions/mjx/bin/python"
elif [ -f "/Users/dillonsandhu/.pyenv/versions/gymnax/bin/python" ]; then
    PYTHON="/Users/dillonsandhu/.pyenv/versions/gymnax/bin/python"
else
    PYTHON="python3"
fi

ENV_NAME=${ENV_NAME:-"Go1Handstand"}
WIDTH=${WIDTH:-256}
N_SEEDS=${N_SEEDS:-6}
SEED_CHUNK=${SEED_CHUNK:-3}
CRITIC_ONLY=${CRITIC_ONLY:-0}

ALGOS=("td_lambda" "e_lambda_v_aux" "td_0" "e_0_v_aux" "mc")
DEPTHS=(4 8 16 32 64)

N_ALGOS=${#ALGOS[@]}
N_DEPTHS=${#DEPTHS[@]}
TOTAL_TASKS=$((N_ALGOS * N_DEPTHS))

TASK_ID=${1:-$SLURM_ARRAY_TASK_ID}
if [ -z "$TASK_ID" ]; then
    echo "Usage: sbatch $0  OR  $0 <task_id 0..$((TOTAL_TASKS - 1))>"
    exit 1
fi

ALGO_IDX=$((TASK_ID / N_DEPTHS))
DEPTH_IDX=$((TASK_ID % N_DEPTHS))
ALGO="${ALGOS[$ALGO_IDX]}"
DEPTH="${DEPTHS[$DEPTH_IDX]}"

EXTRA_ARGS=()
[ "$CRITIC_ONLY" = "1" ] && EXTRA_ARGS+=(--critic_only)
[ -n "${TOTAL_TIMESTEPS:-}" ] && EXTRA_ARGS+=(--total_timesteps "$TOTAL_TIMESTEPS")

echo "[Depth Array Task $TASK_ID/$TOTAL_TASKS] env=$ENV_NAME algo=$ALGO depth=$DEPTH width=$WIDTH python=$PYTHON"

"$PYTHON" -u scripts/mjx/sweep_depth_scaling/run_depth_scaling.py \
    --env "$ENV_NAME" \
    --algo "$ALGO" \
    --depth "$DEPTH" \
    --width "$WIDTH" \
    --n_seeds "$N_SEEDS" \
    --seed_chunk_size "$SEED_CHUNK" \
    "${EXTRA_ARGS[@]}"
