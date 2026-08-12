# Lux cluster — Stage D Harrier embeddings

Run Phase 1 embeds on any lux GPU node with shared storage under `/storage/backup/devansh`.

For family HAC + Qwen polarity merge judge after embeds, see [stage-d-merge-judge.md](stage-d-merge-judge.md).

## Layout

```text
/storage/backup/devansh/SkillGraph/   # project working dir (rsync from laptop)
  hf_home/                            # HF_HOME / caches (model weights)
  models/                             # optional local snapshots
  runs/                               # optional exports
  data/skillgraph.sqlite              # DB with Stage C labeled runs
```

## Environment

```bash
export HF_HOME=/storage/backup/devansh/SkillGraph/hf_home
export TRANSFORMERS_CACHE=$HF_HOME
export HF_HUB_CACHE=$HF_HOME/hub

# venv lives on /pm (not under the project tree)
source /pm/devansh/uv-envs/skillgraph/bin/activate
cd /storage/backup/devansh/SkillGraph
# already installed: torch+cu124, sentence-transformers, skillgraph-mvp[embed]
# recreate later: uv venv /pm/devansh/uv-envs/skillgraph --python 3.11
#               && uv pip install -e '.[embed]'
```

First job downloads `microsoft/harrier-oss-v1-27b` into `HF_HOME` (large). Later jobs reuse it.

## Embed a Stage C run

Prerequisite: Stage C status `labeled` (edges + ≤15w labels).

**Prefer Slurm** (do not run long GPU embeds interactively on a login/SSH node):

```bash
# from Mac: sync code + DB first
rsync -avz --exclude '.venv/' --exclude 'hf_home/' --exclude '.env' \
  /Users/devansh/Desktop/Work/SkillGraph/ \
  node-18-edm:/storage/backup/devansh/SkillGraph/

# on lux (node-18 has slurm client + working uv venv)
ssh node-18-edm
cd /storage/backup/devansh/SkillGraph
sbatch scripts/embed_path_tracing.sbatch   # path-tracing analytic batch
# or single run still via CLI inside an allocation:
#   salloc -p compute --gres=gpu:1 --cpus-per-task=8 --mem=80G -t 01:00:00
```

Batch driver (loaded once per job): `scripts/batch_embed_stage_c.py`  
Slurm wrapper: `scripts/embed_path_tracing.sbatch`  
Logs: `runs/slurm_embed_pt_<jobid>.{out,err}` and `output/path_tracing_analytic_stage_d_log.jsonl`

Single Stage C run (interactive allocation only):

```bash
skillgraph --db /storage/backup/devansh/SkillGraph/data/skillgraph.sqlite \
  embed-scenarios STAGE_C_RUN_ID \
  --batch-size 8 \
  --device cuda
```

Inspect (vectors omitted by default):

```bash
skillgraph --db /storage/backup/devansh/SkillGraph/data/skillgraph.sqlite \
  show-stage-d STAGE_D_RUN_ID
```

## Phase 2 clustering (CPU)

Once vectors exist in sqlite, clustering needs **no GPU**. On lux or laptop:

```bash
source /pm/devansh/uv-envs/skillgraph/bin/activate   # or local venv with [cluster]
pip install -e '.[cluster]'   # numpy, scipy, networkx — if not already present

skillgraph --db data/skillgraph.sqlite \
  sweep-cluster-thresholds STAGE_D_RUN_ID \
  --thresholds 0.05,0.10,0.15,0.20,0.25

skillgraph --db data/skillgraph.sqlite \
  cluster-scenarios STAGE_D_RUN_ID --threshold 0.15
# optional large-N path: add --coarse [--knn-k 15]

skillgraph --db data/skillgraph.sqlite \
  export-cluster-viz CLUSTER_RUN_ID --out output/cluster_viz
# open output/cluster_viz/cluster_viz.html  (HAC panel; or kNN→Louvain→HAC if --coarse)
```

Default D2 is global complete-linkage HAC. SkillSynth does not publish a final
threshold; pick via sweep + inspection. See [stage-d-clustering.md](stage-d-clustering.md).


## Notes

- Do not mix embedding models inside one seed family; record `embedding_model` on the Stage D run.
- Laptop Stage A–C stays free of torch; only lux (or a GPU host) needs `[embed]`.
- Clustering is Stage D Phase 2 — not invoked by `embed-scenarios`.
- `HarrierEmbedder` loads via **transformers AutoModel + last-token pooling** (not
  SentenceTransformer), because ST 5.7 + transformers 5.14 currently fail on this
  `gemma3_text` checkpoint (spurious image-processor requirement).
- Venv: `/pm/devansh/uv-envs/skillgraph` with CPython on shared storage at
  `/storage/backup/devansh/SkillGraph/runtime/cpython-3.11` (any compute node).
- GPU embeds go through **Slurm** (`sbatch` / `salloc`), not bare SSH `python`.
