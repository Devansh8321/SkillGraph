# Stage C — Local scenario conversion

Living design for the **local** half of graph construction. Stage B artifacts stay
unchanged. Stage C only:

1. Projects Stage B turns into explicit edges \(\sigma_{pre} \xrightarrow{\kappa} \sigma_{post}\)
2. Converts each local scenario into a short **state label** (≤15 words)

**Embedding, clustering, and global catalog decisions are Stage D** (and later):
see [stage-d-embed-cluster.md](stage-d-embed-cluster.md).

Related: [redesign-ingest-and-extraction.md](redesign-ingest-and-extraction.md) (Stage A/B),
SkillSynth (`SkillSynth.pdf`) for ≤15-word scenario phrasing examples.

## 1. Why a separate Stage C

We deliberately split “make local artifacts cluster-ready” from “choose how to embed and
merge.” That keeps Stage B rich for audit, Stage C deterministic/LLM-local and cheap to
iterate, and Stage D free to change embedders/thresholds without re-running extract.

```text
Stage B  →  rich local σ / κ (evidence)
Stage C  →  edges + ≤15w labels (still local IDs)
Stage D  →  embed + cluster → global σ ids
Stage E  →  majority bridges → global κ* → seed-family graph   (recorded in Stage D doc)
```

## 2. Inputs (Stage B, unchanged)

From [`src/skillgraph/extract/models.py`](../src/skillgraph/extract/models.py):

| Artifact | Schema | Role |
|----------|--------|------|
| Local scenario | `skillgraph.scenario.v2` | Rich σ: summary, observations, artifacts, blockers |
| Local skill | `skillgraph.local-skill.v1` | κ on a turn: description + facets + outcome |
| Turn chain | `TurnExtraction` | `scenario` (pre), `skill`, `post_scenario` (post) |

Stage B already stores each κ with pre (`scenario`) and post (`post_scenario`) on the
originating turn. **Stage C must never drop that linkage.**

## 3. Stage C pipeline

```text
Stage B extract (complete)
  → Edge projection     (implemented: project-edges)
  → Scenario labels     (implemented: stage-c / label-scenarios)
  → Persist label map   (stage_c_scenario_labels)
  STOP — hand off to Stage D
```

```mermaid
flowchart LR
  stageB[StageB_local_sigma_kappa]
  edges[EdgeProjection]
  labels[LLM_scenario_label_le15w]
  mapC[Local_sigma_to_label_map]
  stageD[StageD_embed_cluster]

  stageB --> edges --> labels --> mapC --> stageD
```

## 4. Edge projection (implemented)

One `EdgeInstance` per local skill that has both pre and post scenarios:

```text
edge_id
extraction_run_id, trial_id, turn_index
sigma_pre_id  → local scenario blob (turn.scenario)
skill_id      → local skill blob (turn.skill)
sigma_post_id → local scenario blob (turn.post_scenario)
family_key    → temporary: task_id until seed_id exists
```

Stable local IDs:

```text
{extraction_run_id}:t{turn_index}:pre
{extraction_run_id}:t{turn_index}:skill
{extraction_run_id}:t{turn_index}:post
{extraction_run_id}:edge:{turn_index}
```

Middle-step posts often match the next turn’s pre **content**; they keep distinct local IDs.
Stage D clustering (not Stage C) decides whether they merge.

Code: [`src/skillgraph/graph/project.py`](../src/skillgraph/graph/project.py).  
DB: `stage_c_runs`, `stage_c_edges`.  
CLI: `skillgraph project-edges EXTRACTION_RUN_ID`

## 5. Scenario labels (implemented)

Separate LLM pass over each local σ referenced by edges (pre and post).
Labels are **embedding inputs** for Stage D clustering, not final graph node
titles. Prefer readable role-level wording so sibling tasks in a seed family
can match, while keeping decision-relevant **kind** (e.g. output validation
suite vs vague “tests”). Human-facing catalog σ\* names (pretty rename per
cluster) are deferred until after Stage D (or E).

| Rule | Detail |
|------|--------|
| Length | ≤15 words (`skillgraph.scenario-label.v1`) |
| Content | State only (decision-relevant world state) |
| Style | Readable clauses + roles (`pipeline script`, `deps`, `data`) over filenames |
| Kind | Keep test/runner/suite/service kind when it changes the decision |
| Artifact | Primary output/artifact **present/absent** is hard polarity — keep it decision-primary |
| Hedge | Bare “unverified” is not enough; pair with what exists (or a concrete verify target) |
| Forbid | Action/intent as the main claim (“create”, “fix”, “install…”) — prompt |
| Preserve | Negations / polarity (`missing`, `failing`, `absent`) |
| Audit | Keep full `scenario.v2`; Stage D embeds the **label** |
| Dedupe | LLM calls keyed by content hash of canonical scenario JSON |
| Prompt | `scenario-label-v4` in `prompts.py` (schema id stays `.v1`) |

Embed-oriented examples (labels, not skills / not catalog titles):

```text
pipeline script absent, dirty data present, deps unknown
render output absent, script present, correctness unknown
render output present, background verified, spheres unverified
outputs valid, pytest runner missing, output suite unrunnable
Python unit tests failing, missing YAML dependency
```

Inputs prefer **observations / probes**; summary is secondary.

Persisted map (`stage_c_scenario_labels`):

```text
local_σ_id → label (≤15w), role (pre|post), content_hash, scenario_json
```

Skills stay attached via edge rows: `skill_id → (sigma_pre_id, sigma_post_id)`.

CLI:

```text
skillgraph project-edges EXTRACTION_RUN_ID   # edges only → status projected
skillgraph stage-c EXTRACTION_RUN_ID         # edges + labels → status labeled
skillgraph label-scenarios STAGE_C_RUN_ID    # label a projected run
skillgraph show-stage-c STAGE_C_RUN_ID
```

## 6. What Stage C does **not** do

| Concern | Owner |
|---------|--------|
| Choose embedding model | Stage D |
| Embed vectors / vector store | Stage D |
| Clustering algorithm / threshold | Stage D |
| Rewrite local σ → cluster / global σ ids | Stage D |
| Majority bridges / facet buckets / global κ\* | Stage E (see Stage D doc) |
| Path sampling / task synthesis | Later |
| Change Stage B prompts | Out of scope |

## 7. Invariants

1. Stage B remains source of truth; Stage C only projects.
2. Every skill keeps explicit pre/post local scenario IDs through Stage C.
3. Graph / catalog concepts never force Stage B extraction.
4. No embeddings inside Stage C or Stage B extract.
5. Raw trajectories and local extracts stay auditable.

## 8. Family / seed metadata

| Today | Planned |
|-------|---------|
| `family_key` from `task_id` on edges | Explicit `seed_id` (+ mutation op) from augmentation pipeline |

Per-seed **graphs** are built after Stage D/E; Stage C only tags edges with a family key
when available.

## 9. Iteration path (modular)

```text
C0 (done): edge projection + stage_c_runs/edges
C1 (done): LLM scenario labels + stage_c_scenario_labels
  → hand off
D*:  embed + cluster (see stage-d-embed-cluster.md)
E*:  global skills + seed-family graph (recorded in Stage D doc)
```

## 10. Code map

```text
src/skillgraph/graph/
  models.py      # EdgeInstance, ScenarioLabel, StageCRun, …
  project.py     # TurnExtraction → EdgeInstance
  prompts.py     # scenario-label.v1 prompts
  contracts.py   # validate_scenario_label
  label.py       # collect σ, content-hash dedupe, LLM + repair
  pipeline.py    # build_stage_c_run / label_stage_c_run
docs/stage-c-graph-foundation.md
docs/stage-d-embed-cluster.md
cli: project-edges | stage-c | label-scenarios | show-stage-c
```
