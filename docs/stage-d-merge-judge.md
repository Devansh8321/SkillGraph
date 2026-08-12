# Stage D — Polarity merge judge (lux)

After complete-linkage HAC proposes clusters, a small local LLM judges whether
each **multi-member** cluster is safe to keep merged under **polarity
affectness** only (hard artifact absent/present, and verified/unverified on the
same target). Paraphrase quality is not scored.

Related: [stage-d-clustering.md](stage-d-clustering.md), [heuristics.md](heuristics.md),
[lux-embed.md](lux-embed.md),
[new24 ablation (7B v2 / v3 / 14B)](stage-d-merge-judge-ablation-new24.md).

## Pipeline

```text
unique embeddings
  → complete-linkage HAC cut at t (default 0.10)
  → for each cluster size ≥ 2: Qwen polarity judge
       merge → keep (deterministic override: output/PPM absent↔present → split)
       split → pairwise judge + union-find (no-conflict edges stay together)
       union refused if any polarity-blocked edge spans the two UF components
       (bridge harden: A↔B blocked cannot reunite via A↔C + C↔B)
  → reattach: split orphans (now singletons) may join another cluster if
       complete-linkage d ≤ t AND polarity judge says merge
       (skip clusters that still contain a pairwise-blocked partner;
        refuse deterministically on output/PPM absent↔present)
  → same-state recall (opt-in, v2): cluster pairs with centroid
       d = 1−cos < τ (default 0.12); for each member of the smaller cluster,
       LLM-vote vs every member of the larger; merge only if every small
       member scores ≥ vote_threshold (default 0.8). Skips polarity-blocked pairs.
  → JSON report (no DB freeze yet)
```

| Piece | Location |
|-------|----------|
| Prompt / schema | [`src/skillgraph/graph/prompts_merge_judge.py`](../src/skillgraph/graph/prompts_merge_judge.py) |
| Judge + refine | [`src/skillgraph/graph/merge_judge.py`](../src/skillgraph/graph/merge_judge.py) |
| Operator script | [`scripts/family_cluster_judge.py`](../scripts/family_cluster_judge.py) |
| Slurm | [`scripts/family_cluster_judge.sbatch`](../scripts/family_cluster_judge.sbatch) |
| Model bakeoff | [`scripts/merge_judge_bakeoff.py`](../scripts/merge_judge_bakeoff.py) |

Schema: `skillgraph.merge-polarity-judge.v1`  
Prompt version: `merge-polarity-judge-v2` (prefer under-splitting; merge when unsure)  
Default model: `Qwen/Qwen2.5-7B-Instruct`  
Optional larger judge: `MERGE_JUDGE_MODEL=Qwen/Qwen2.5-14B-Instruct`  
Judge on **embedded ≤15w labels**; locals are reference-only context.

On parse/generation failure the judge **fail-closes to `split`**.
Deterministic **artifact guards** still force-split clear output/PPM absent↔present
even if the LLM returns merge; bridge-harden refuses UF unions across blocked pairs.

## Lux setup

Same layout as Harrier embeds (`HF_HOME` under the SkillGraph tree):

```bash
export HF_HOME=/storage/backup/devansh/SkillGraph/hf_home
export TRANSFORMERS_CACHE=$HF_HOME
export HF_HUB_CACHE=$HF_HOME/hub

source /pm/devansh/uv-envs/skillgraph/bin/activate
cd /storage/backup/devansh/SkillGraph
uv pip install -e '.[cluster,merge-judge]'
```

Download the judge model once (login or GPU node with network):

```bash
hf download Qwen/Qwen2.5-7B-Instruct
# optional larger judge:
# hf download Qwen/Qwen2.5-14B-Instruct
```

Override with `MERGE_JUDGE_MODEL` (HF id or local snapshot path).

## Run

Sync code + DB from laptop, then:

```bash
ssh node-18-edm
cd /storage/backup/devansh/SkillGraph

# default: old24 DB, t=0.10
sbatch scripts/family_cluster_judge.sbatch

# overrides
DB=$ROOT/data/path_tracing_analytic.sqlite \
OUT=$ROOT/output/path_tracing_tb21_cluster_judge.json \
THRESHOLD=0.10 \
  sbatch scripts/family_cluster_judge.sbatch
```

Logs: `runs/slurm_cluster_judge_<jobid>.{out,err}`  
Report: `output/path_tracing_v4_old24_cluster_judge.json` (default)

Debug HAC-only (no GPU model):

```bash
python scripts/family_cluster_judge.py --db data/...sqlite --skip-judge
```

## Report fields

- `pre_judge_stats` / `post_judge_stats` — cluster counts before/after refine
- `refine.calls` — every cluster/pair LLM decision
- `hac_clusters` / `final_clusters` — members with label + local summary

Inspect that soft verification conflicts (e.g. spheres verified vs unverified)
are split while true paraphrases of the same absent/present state stay merged.

## Out of scope (foundation)

- Persisting judged ids into `stage_d_cluster_*` / `cluster-scenarios`
- Structured polarity fields on Stage C labels
- Regex must-not-link as authority (LLM judge is authoritative here)


## Same-state recall (false-split repair)

Opt-in pass after polarity refine. Default **off**.

| Flag / env | Default | Meaning |
|------------|---------|---------|
| `--same-state` / `SAME_STATE=1` | off | Enable recall pass |
| `--same-state-max-dist` / `SAME_STATE_MAX_DIST` | `0.12` | Max **centroid** distance to trigger pairwise votes |
| `--same-state-vote-threshold` / `SAME_STATE_VOTE_THRESHOLD` | `0.8` | Each small-side member must merge with ≥ this fraction of the large side |
| `--same-state-k` / `SAME_STATE_K` | `8` | Unused in v2 (compat) |

```bash
# polarity only
python scripts/family_cluster_judge.py --db data/...sqlite

# polarity + same-state
python scripts/family_cluster_judge.py --db data/...sqlite --same-state

# lux
SAME_STATE=1 sbatch scripts/family_cluster_judge.sbatch
```

Report fields: `refine.same_state.{enabled,algorithm,n_candidates,n_considered,n_merged,min_dist_histogram}`.
