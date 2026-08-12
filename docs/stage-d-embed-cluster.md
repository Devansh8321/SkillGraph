# Stage D — Embed and cluster (and later global graph)

Living design for **globalizing** Stage C local labels into scenario clusters, then
(optionally in Stage E) inducing global skills from directed bridges.

**Prerequisite:** Stage C has produced edges + ≤15w scenario labels.
See [stage-c-graph-foundation.md](stage-c-graph-foundation.md).

Lux ops for Harrier: [lux-embed.md](lux-embed.md).  
**Clustering deep dive (canonical):** [stage-d-clustering.md](stage-d-clustering.md).

## 1. Stage boundaries (do not collapse)

| Stage | Responsibility | Status |
|-------|----------------|--------|
| A | Ingest / normalize trajectories | Done |
| B | Local σ / κ extraction | Done |
| C | Edge projection + ≤15w labels | Done |
| **D Phase 1** | **Embed labels → persist vectors** | **Implemented (Harrier on lux)** |
| **D Phase 2** | **Cluster → global σ ids** | **Implemented** |
| E | Majority bridges, facet buckets, standardize κ\*, per-seed graph | Recorded; after D2 |

```mermaid
flowchart LR
  stageC[StageC_labeled_run]
  emb[Phase1_Harrier_embed]
  clust[Phase2_cluster]
  map[Local_to_global_sigma_map]
  bridges[Count_directed_bridges]
  facets[Bucket_by_kappa_sig]
  std[LLM_standardize_global_kappa]
  graph[SeedFamilyGraph]

  stageC --> emb --> clust --> map
  map --> bridges --> facets --> std --> graph
```

## 2. Inputs from Stage C

| Artifact | Role |
|----------|------|
| `EdgeInstance` | `σ_pre --κ--> σ_post` with stable local IDs |
| Scenario labels | `local_σ_id → label (≤15w)` + `content_hash` |
| Full `scenario.v2` | Audit only; **do not** embed the long summary |
| Skill blob + facets | Carried on the edge for Stage E |

## 3. Phase 1 — embeddings (locked for lux)

### What to embed

Stage C **scenario labels** only. Skills are not embedded in Phase 1.

### Model (SkillSynth-faithful)

**`microsoft/harrier-oss-v1-27b`**

- Dim **5376**, last-token pooling, L2-normalized float32 vectors
- Runtime: lux GPU node; work root **`/storage/backup/devansh/SkillGraph`** (see [lux-embed.md](lux-embed.md))
- One encode per distinct Stage C `content_hash`; copy vector to all `local_σ_id`s sharing it

### Instruct text (SkillSynth Appendix E)

```text
Instruct: Retrieve scenarios that describe the same real-world condition.
Query: {scenario_label}
```

Persisted as `prompt_template_id=skillsynth-scenario-v1` on every Stage D run.
Do not silently change template or model inside a seed family.

### Similarity

Store L2-normalized vectors so Phase 2 cosine similarity = dot product.

### Persistence

```text
stage_d_runs + stage_d_embeddings
local_σ_id → label → embedding_model → vector (BLOB float32)
```

CLI: `embed-scenarios STAGE_C_RUN_ID`, `show-stage-d RUN_ID`.

## 4. Phase 2 — clustering (SkillSynth Appendix B; locked)

**Full write-up:** [stage-d-clustering.md](stage-d-clustering.md).

Summary: unique D1 vectors → **complete-linkage HAC** (default) cut at required
`--threshold` (sweep + inspect). Optional **`--coarse`**: mutual kNN → Louvain →
HAC per bucket (SkillSynth-scale). Persist `local_σ → cluster_id`, project edges,
store `skillgraph.cluster-viz.v1`.

```text
skillgraph sweep-cluster-thresholds STAGE_D_RUN_ID --thresholds 0.05,0.10,0.15,0.20,0.25
skillgraph cluster-scenarios STAGE_D_RUN_ID --threshold FLOAT
skillgraph cluster-scenarios STAGE_D_RUN_ID --threshold FLOAT --coarse   # optional
skillgraph export-cluster-viz CLUSTER_RUN_ID --out output/cluster_viz
```
## 5. Stage E — global skills (after D2)

**Canonical design:** [stage-e-bridges.md](stage-e-bridges.md).

v1 (implemented): freeze judge-refined clusters → outbound Stage C edges →
**group by destination cluster** → one LLM \(\kappa^*\) per \((C_a, C_b)\).

Facet-bucket majority (kind / verb / system / resource) before LLM standardize
remains a **v2 extension** when a single ordered pair mixes unrelated actions.

```text
Do not majority-vote on raw local_description strings alone.
```

## 6. Conceptual tables

| Concept | Stage | Mapping |
|---------|-------|---------|
| Label map | C | `local_σ → label` |
| Embedding map | D1 | `local_σ → vector + model` |
| Cluster map | D2 | `local_σ → cluster_id` |
| Skill linkage | C→D2 | `κ → (σ_pre, σ_post)` then `(C_pre, C_post)` |
| Bridge counts | E | `(C_a, κ_sig, C_b) → count, exemplars` |
| Global skill | E | `κ*` on `(C_a, C_b)` |

## 7. Invariants

1. Stage C labels are the embedding input; Stage B full σ stays for audit.  
2. Skills always keep pre/post linkage through D/E.  
3. Graph concepts never force Stage B extraction.  
4. Phase 1 does not run clustering.  
5. Path sampling / task synthesis remain later.

## 8. Open decisions (Stage E)

| Decision | Notes |
|----------|--------|
| HAC threshold | Chosen per family via sweep + inspect; persist on cluster run (no paper default) |
| `n_min`, majority τ | Stage E |
| Facet normalization | Stage E |
| Cross-seed merge | After per-seed graphs |

## 9. Iteration path

```text
C done
  → D1 done: Harrier embed + stage_d_embeddings (lux)
  → D2 done: HAC (+ optional --coarse) + local→cluster map
  → E1: bridge counts + facet buckets
  → E2: LLM-standardize κ* + per-seed graph export
```

## 10. Code map

```text
src/skillgraph/graph/
  embed_prompts.py       # Instruct/Query formatter
  embed.py               # Embedder protocol, HarrierEmbedder, FakeEmbedder
  cluster.py             # mutual kNN, Louvain, complete-linkage HAC + viz payload
  cluster_viz.py         # write cluster_viz.json / .html
  stage_d_pipeline.py    # embed / cluster / sweep / export_cluster_viz
docs/lux-embed.md
requirements-embed.txt / requirements-cluster.txt / pyproject [embed] [cluster]
cli: embed-scenarios | show-stage-d
     cluster-scenarios | sweep-cluster-thresholds | show-stage-d-clusters
     export-cluster-viz
```

Keep Stage C `project.py` / `label.py` free of torch/HF imports.
Clustering is CPU-only (`numpy` / `scipy` / `networkx`); no GPU required once vectors exist.
