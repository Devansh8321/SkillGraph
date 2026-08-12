#!/bin/bash
# Harrier Stage D Phase 1 embed for path-tracing analytic Stage C runs.
# Submit from lux: sbatch scripts/embed_path_tracing.sbatch
#
# Venv Python lives on shared storage:
#   /storage/backup/devansh/SkillGraph/runtime/cpython-3.11
# so any compute node with a free GPU can run this job.
#
#SBATCH --job-name=sg-embed-pt
#SBATCH --partition=compute
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --nodes=1
#SBATCH --time=04:00:00
#SBATCH --output=/storage/backup/devansh/SkillGraph/runs/slurm_embed_pt_%j.out
#SBATCH --error=/storage/backup/devansh/SkillGraph/runs/slurm_embed_pt_%j.err

set -euo pipefail

ROOT=/storage/backup/devansh/SkillGraph
VENV=/pm/devansh/uv-envs/skillgraph
DB=$ROOT/data/path_tracing_analytic.sqlite

export HF_HOME=$ROOT/hf_home
export TRANSFORMERS_CACHE=$HF_HOME
export HF_HUB_CACHE=$HF_HOME/hub
export PYTHONPATH=$ROOT/src
export PYTHONUNBUFFERED=1

mkdir -p "$ROOT/runs" "$ROOT/output"

echo "=== job ==="
echo "jobid=${SLURM_JOB_ID:-local} node=$(hostname) date=$(date -Is)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi -L || true

# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -c 'import torch; print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "devs", torch.cuda.device_count())'
python -c 'from skillgraph.graph.prompts import SCENARIO_LABEL_VERSION; print("prompts", SCENARIO_LABEL_VERSION)'

cd "$ROOT"
python scripts/batch_embed_stage_c.py \
  --db "$DB" \
  --device cuda \
  --batch-size 8 \
  --log "$ROOT/output/path_tracing_analytic_stage_d_log.jsonl"

echo "=== done $(date -Is) ==="
