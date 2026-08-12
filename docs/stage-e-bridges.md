# Stage E — Global bridges on scenario clusters

After family Stage D2 (HAC + polarity + same-state) freezes refined scenario
clusters, Stage E builds a **directed seed-family graph**: cluster nodes and
global skills \(\kappa^*\) on outbound bridges.

Canonical operator path today: freeze membership from a family judge JSON
(preferred: 14B + prompt v2 + guards), project Stage C edges, group by
destination cluster, LLM-standardize one \(\kappa^*\) per ordered pair.

Related: [heuristics.md](heuristics.md), [stage-d-merge-judge.md](stage-d-merge-judge.md),
[stage-d-embed-cluster.md](stage-d-embed-cluster.md), [stage-pipeline-overview.md](stage-pipeline-overview.md).

---

## Pipeline

```text
Stage C   edges + ≤15w labels (local σ / κ)
Stage D1  Harrier embed
Stage D2  family HAC + polarity + same-state → refined clusters (judge JSON)
Stage E0  freeze content_hash → cluster; expand to local_sigma_id
Stage E1  project outbound Stage C edges → witnesses
Stage E2  group witnesses by (C_pre, C_post)
Stage E3  LLM κ* per bucket
Stage E4  seed-family graph JSON + HTML viz
```

### Locked v1 decisions

- **Outbound only** — reference \(C_A\) uses edges whose **pre** is in \(C_A\).
- **Group by destination cluster** — one candidate global edge per \((C_A, C_B)\).
- **One \(\kappa^*\) per ordered pair** — no facet multigraph yet (`kappa_sig = "outbound_pair"`).
- **Support \(n \ge 1\)** emits; always store `support` / exemplars.
- **Self-loops** allowed; **sinks** (no outbound) are fine.
- Cluster map from **judge-refined** membership, not raw HAC-only `cluster-scenarios`.

---

## Algorithm (E2)

```text
for each cluster C_A:
  W = witnesses with cluster_pre == C_A
  group W by cluster_post C_B
  for each non-empty group:
    emit BridgeBucket(C_A, C_B, support=|W|, exemplars=…)
    LLM → κ* name + description
```

Every projected outbound edge sits in exactly one bucket.

---

## Data model

| Table | Role |
|-------|------|
| `stage_e_runs` | Run metadata, source judge path/digest, model, status |
| `stage_e_cluster_members` | `cluster_id`, `content_hash`, `label` from judge |
| `stage_e_sigma_assignments` | Expanded `local_sigma_id` → cluster |
| `stage_e_bridges` | Aggregated \((C_pre, C_post)\) + \(\kappa^*\) + support |

Code: [`src/skillgraph/graph/stage_e.py`](../src/skillgraph/graph/stage_e.py),
[`prompts_global_skill.py`](../src/skillgraph/graph/prompts_global_skill.py),
[`global_skill_judge.py`](../src/skillgraph/graph/global_skill_judge.py).

---

## LLM \(\kappa^*\)

Schema `skillgraph.global-skill.v1`: `name`, `description`, `reason`.  
One call per bucket; fail-soft to heuristic name/description with `failed=true`.  
**Default model:** `glm-5.1` via `OpenAICompatibleClient` (`SkillGraph/.env`).  
Optional: `--backend qwen` for local `Qwen/Qwen2.5-14B-Instruct` on lux.

**Prompt payload (v2):** only transition triples from the selected
\((C_{pre} \to C_{post})\) group — no cluster-wide ≤15w label dumps and no skill
facets. Each triple is:

```text
pre:  Stage B local scenario (source_summary), else ≤15w label
skill: local_description
post: Stage B local scenario, else ≤15w label
```

Prompt version: `global-skill-judge-v2` in
[`prompts_global_skill.py`](../src/skillgraph/graph/prompts_global_skill.py).

**Call tracking:** every κ* request/response is written to
`stage_e_llm_exchanges` and a sidecar `*_llm_calls.json` (full `messages`
payload + usage). Report field `llm_usage` summarizes counts/tokens.

**Monitoring (live):**
- stderr progress lines: `i/N pair ok|FAIL …`
- `*_progress.json` updated as bridges complete (ETA / ok / fail counts)
- `*_topology.json` written **before** κ* (inspect links without waiting)
- `--fail-fast-after N` (default 5): after N consecutive API failures, fill
  remaining bridges with heuristics so a dead proxy does not burn all calls
- `--checkpoint-every N` flushes `*_llm_calls.json` periodically

---

## Run (family / new24)

```bash
# freeze + aggregate (+ optional LLM; default API glm-5.1 from .env)
python scripts/family_stage_e.py \
  --db data/path_tracing_analytic.sqlite \
  --judge output/path_tracing_new24_cluster_judge_same_state_v2_14b.json \
  --out output/path_tracing_new24_stage_e_graph.json \
  --skip-llm   # topology only

# κ* via glm-5.1 (tracks calls → *_llm_calls.json + stage_e_llm_exchanges)
python scripts/family_stage_e.py --backend api

# optional local Qwen on lux
BACKEND=qwen sbatch scripts/family_stage_e.sbatch
```

Viz: `output/…_stage_e_graph_viz.html`.  
LLM log: `output/…_stage_e_graph_llm_calls.json`.

---

## Out of scope (v1)

Facet multigraph, cross-family merge, path sampling / task synthesis.
