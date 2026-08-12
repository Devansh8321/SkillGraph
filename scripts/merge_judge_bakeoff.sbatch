#!/bin/bash
# Polarity judge hard-case bakeoff (lux GPU).
# Submit: sbatch scripts/merge_judge_bakeoff.sbatch
#
#SBATCH --job-name=sg-judge-bakeoff
#SBATCH --partition=compute
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --nodes=1
#SBATCH --time=02:00:00
#SBATCH --output=/storage/backup/devansh/SkillGraph/runs/slurm_judge_bakeoff_%j.out
#SBATCH --error=/storage/backup/devansh/SkillGraph/runs/slurm_judge_bakeoff_%j.err

set -euo pipefail

ROOT=/storage/backup/devansh/SkillGraph
VENV=/pm/devansh/uv-envs/skillgraph
OUT=${OUT:-$ROOT/output/merge_judge_bakeoff.json}

export HF_HOME=$ROOT/hf_home
export TRANSFORMERS_CACHE=$HF_HOME
export HF_HUB_CACHE=$HF_HOME/hub
export PYTHONPATH=$ROOT/src
export PYTHONUNBUFFERED=1

mkdir -p "$ROOT/runs" "$ROOT/output"

echo "=== bakeoff job ==="
echo "jobid=${SLURM_JOB_ID:-local} node=$(hostname) date=$(date -Is)"
nvidia-smi -L || true

# shellcheck disable=SC1091
source "$VENV/bin/activate"
cd "$ROOT"

python scripts/merge_judge_bakeoff.py \
  --device cuda \
  --out "$OUT" \
  --models \
    Qwen/Qwen2.5-7B-Instruct \
    Qwen/Qwen3-8B \
    deepseek-ai/DeepSeek-R1-Distill-Qwen-7B

echo "=== done $(date -Is) ==="
