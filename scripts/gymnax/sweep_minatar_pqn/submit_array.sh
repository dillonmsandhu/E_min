#!/bin/bash
set -e

[ -f "gymnax_rl/core/pqn_config.py" ] || cd "$(dirname "$0")/../../.."
REPO_ROOT="$(pwd)"
DATE=${DATE:-$(date +%Y-%m-%d)}
SWEEP_NAME="sweep_minatar_pqn"
LOG_DIR="slurm/${DATE}/gymnax_${SWEEP_NAME}"
mkdir -p "$LOG_DIR"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH}"

TOTAL_TIMESTEPS=${1:-auto}
N_SEEDS=${2:-3}
OUT_DIR=${3:-"results/gymnax/sweep_minatar_pqn"}
MASTER_SEED=${MASTER_SEED:-42}
CRITIC_LRS=${CRITIC_LRS:-"0.0001 0.00025 0.001"}
CRITIC_EPOCHS=${CRITIC_EPOCHS:-"2 4"}
LAMBDAS=${LAMBDAS:-"0.4 0.65 0.8"}
OPTIMIZER=${OPTIMIZER:-"radam"}
NUM_ENVS=${NUM_ENVS:-128}
NUM_STEPS=${NUM_STEPS:-32}
MINIBATCH_SIZE=${MINIBATCH_SIZE:-128}
EPS_DECAY=${EPS_DECAY:-0.2}

export TOTAL_TIMESTEPS N_SEEDS MASTER_SEED CRITIC_LRS CRITIC_EPOCHS LAMBDAS OPTIMIZER NUM_ENVS NUM_STEPS MINIBATCH_SIZE EPS_DECAY OUT_DIR REPO_ROOT

if [ -f "/home/users/ds541/.pyenv/versions/3.10.15/envs/gymnax/bin/python" ]; then
    PYTHON="/home/users/ds541/.pyenv/versions/3.10.15/envs/gymnax/bin/python"
elif [ -f "/Users/dillonsandhu/.pyenv/versions/gymnax/bin/python" ]; then
    PYTHON="/Users/dillonsandhu/.pyenv/versions/gymnax/bin/python"
elif [ -f "/Users/dillonsandhu/.pyenv/versions/purejaxrl/bin/python" ]; then
    PYTHON="/Users/dillonsandhu/.pyenv/versions/purejaxrl/bin/python"
elif [ -n "${VIRTUAL_ENV:-}" ] && [ -x "$VIRTUAL_ENV/bin/python" ]; then
    PYTHON="$VIRTUAL_ENV/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON="$(command -v python3)"
else
    PYTHON="python"
fi

ARRAY_JOB_ID=$(sbatch --parsable \
    --chdir="$REPO_ROOT" \
    --output="${LOG_DIR}/%A_%a.out" \
    --error="${LOG_DIR}/%A_%a.err" \
    --export=ALL \
    scripts/gymnax/sweep_minatar_pqn/run_slurm_array.sh)

POST_JOB_ID=$(sbatch --parsable \
    --job-name=plot_minatar_pqn \
    --output="${LOG_DIR}/%A_consolidated_plot.out" \
    --error="${LOG_DIR}/%A_consolidated_plot.err" \
    --time=01:00:00 \
    --partition=compsci \
    --cpus-per-task=4 \
    --mem=16G \
    --dependency=afterany:$ARRAY_JOB_ID \
    --chdir="$REPO_ROOT" \
    --wrap="$PYTHON scripts/gymnax/sweep_minatar_pqn/plot_consolidated_results.py --out_dir '$OUT_DIR'")

echo "Submitted MinAtar PQN Array Job $ARRAY_JOB_ID and Post Job $POST_JOB_ID -> $OUT_DIR"
