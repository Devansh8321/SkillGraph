#!/bin/bash
# Family-wide HAC + Qwen2.5-7B polarity merge judge (lux GPU).
# Submit from lux: sbatch scripts/family_cluster_judge.sbatch
#
# Prerequisite: embeddings in DB; model cached under HF_HOME
#   (see docs/stage-d-merge-judge.md).
#
#SBATCH --job-name=sg-cluster-judge
#SBATCH --partition=compute
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --nodes=1
#SBATCH --time=02:00:00
#SBATCH --output=/storage/backup/devansh/SkillGraph/runs/slurm_cluster_judge_%j.out
#SBATCH --error=/storage/backup/devansh/SkillGraph/runs/slurm_cluster_judge_%j.err

set -euo pipefail

ROOT=/storage/backup/devansh/SkillGraph
VENV=/pm/devansh/uv-envs/skillgraph
DB=${DB:-$ROOT/data/path_tracing_analytic_v4_old24.sqlite}
OUT=${OUT:-$ROOT/output/path_tracing_v4_old24_cluster_judge.json}
THRESHOLD=${THRESHOLD:-0.10}
MODEL=${MERGE_JUDGE_MODEL:-Qwen/Qwen2.5-7B-Instruct}
SAME_STATE=${SAME_STATE:-0}
SAME_STATE_MAX_DIST=${SAME_STATE_MAX_DIST:-0.12}
SAME_STATE_K=${SAME_STATE_K:-8}
SAME_STATE_VOTE_THRESHOLD=${SAME_STATE_VOTE_THRESHOLD:-0.8}

export HF_HOME=$ROOT/hf_home
export TRANSFORMERS_CACHE=$HF_HOME
export HF_HUB_CACHE=$HF_HOME/hub
export PYTHONPATH=$ROOT/src
export PYTHONUNBUFFERED=1

mkdir -p "$ROOT/runs" "$ROOT/output"

echo "=== job ==="
echo "jobid=${SLURM_JOB_ID:-local} node=$(hostname) date=$(date -Is)"
echo "DB=$DB OUT=$OUT THRESHOLD=$THRESHOLD MODEL=$MODEL SAME_STATE=$SAME_STATE τ_centroid=$SAME_STATE_MAX_DIST vote≥$SAME_STATE_VOTE_THRESHOLD"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi -L || true

# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -c 'import torch; print("torch", torch.__version__, "cuda", torch.cuda.is_available())'
python -c 'import scipy, networkx; print("cluster deps ok")'

cd "$ROOT"
SAME_STATE_ARGS=()
if [ "$SAME_STATE" = "1" ] || [ "$SAME_STATE" = "true" ] || [ "$SAME_STATE" = "yes" ]; then
  SAME_STATE_ARGS=(
    --same-state
    --same-state-max-dist "$SAME_STATE_MAX_DIST"
    --same-state-k "$SAME_STATE_K"
    --same-state-vote-threshold "$SAME_STATE_VOTE_THRESHOLD"
  )
fi

python scripts/family_cluster_judge.py \
  --db "$DB" \
  --out "$OUT" \
  --threshold "$THRESHOLD" \
  --model "$MODEL" \
  --device cuda \
  "${SAME_STATE_ARGS[@]}"

echo "=== done $(date -Is) ==="
