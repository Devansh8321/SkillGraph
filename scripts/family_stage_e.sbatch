#!/bin/bash
# Family Stage E: outbound bridges + glm-5.1 κ* (API; no GPU required).
# Submit from lux: sbatch scripts/family_stage_e.sbatch
# Or run locally with SkillGraph/.env (SKILLGRAPH_*).
#
#SBATCH --job-name=sg-stage-e
#SBATCH --partition=compute
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --nodes=1
#SBATCH --time=04:00:00
#SBATCH --output=/storage/backup/devansh/SkillGraph/runs/slurm_stage_e_%j.out
#SBATCH --error=/storage/backup/devansh/SkillGraph/runs/slurm_stage_e_%j.err

set -euo pipefail

ROOT=/storage/backup/devansh/SkillGraph
VENV=/pm/devansh/uv-envs/skillgraph
DB=${DB:-$ROOT/data/path_tracing_analytic.sqlite}
JUDGE=${JUDGE:-$ROOT/output/path_tracing_new24_cluster_judge_same_state_v2_14b.json}
OUT=${OUT:-$ROOT/output/path_tracing_new24_stage_e_graph.json}
BACKEND=${BACKEND:-api}
MODEL=${SKILLGRAPH_MODEL:-glm-5.1}
SKIP_LLM=${SKIP_LLM:-0}

export PYTHONPATH=$ROOT/src
export PYTHONUNBUFFERED=1
# Prefer repo .env on lux if present (does not override exported vars).
if [ -f "$ROOT/.env" ]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT/.env"
  set +a
fi

mkdir -p "$ROOT/runs" "$ROOT/output"

echo "=== stage e job ==="
echo "jobid=${SLURM_JOB_ID:-local} node=$(hostname) date=$(date -Is)"
echo "DB=$DB JUDGE=$JUDGE OUT=$OUT BACKEND=$BACKEND MODEL=$MODEL SKIP_LLM=$SKIP_LLM"

# shellcheck disable=SC1091
source "$VENV/bin/activate"
cd "$ROOT"

ARGS=(
  --db "$DB"
  --judge "$JUDGE"
  --out "$OUT"
  --backend "$BACKEND"
)
if [ -n "${MODEL:-}" ]; then
  ARGS+=(--model "$MODEL")
fi
if [ "$SKIP_LLM" = "1" ] || [ "$SKIP_LLM" = "true" ]; then
  ARGS+=(--skip-llm)
fi
if [ "$BACKEND" = "qwen" ]; then
  ARGS+=(--device cuda)
fi

python scripts/family_stage_e.py "${ARGS[@]}"

echo "=== done $(date -Is) ==="
