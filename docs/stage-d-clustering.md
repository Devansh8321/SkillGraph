# Stage D Phase 2 — Scenario clustering

Canonical description of how SkillGraph clusters scenario labels after Harrier
embedding. Core method: **complete-linkage HAC + threshold sweep**. Optional
coarse stage (SkillSynth-style): mutual kNN → Louvain → HAC per bucket.

Related:

- [heuristics.md](heuristics.md) — why HAC + polarity repair + centroid same-state
- [stage-pipeline-overview.md](stage-pipeline-overview.md)
- [stage-d-embed-cluster.md](stage-d-embed-cluster.md)
- [stage-c-graph-foundation.md](stage-c-graph-foundation.md)
- [lux-embed.md](lux-embed.md)
- [stage-d-merge-judge.md](stage-d-merge-judge.md) — family HAC + Qwen polarity refine on lux

---

## 1. Why we cluster

Stage C yields many local scenario IDs with short ≤15-word labels. Lexically
different strings often describe the same state. Clustering merges them into a
shared **cluster id** so Stage E can count skill bridges between *states*, not
duplicate strings.

Skills are not clustered here; edges are rewritten to `(cluster_pre, cluster_post)`.

---

## 2. Pipeline placement

```text
Stage C   edges + ≤15w labels (local IDs)
    ↓
Stage D1  Harrier embed → L2-normalized vectors
    ↓
Stage D2  cluster unique vectors → local_σ → cluster_id   ← this doc
    ↓
Stage E   majority bridges / κ* (later)
```

| Prerequisite | Requirement |
|--------------|-------------|
| Stage C | `status = labeled` |
| Stage D1 | `status = embedded` |
| Runtime | CPU (`numpy` / `scipy` / `networkx`) once vectors exist |

One embed run can feed many cluster runs (different thresholds / coarse flags).
D2 never mutates C or D1 rows.

---

## 3. What is clustered

**Inputs:** Stage C ≤15w labels (embed-oriented: readable role-level state with
decision-relevant kind; see [stage-c-graph-foundation.md](stage-c-graph-foundation.md)
§5). Catalog rename of cluster display names is out of scope here.

| Included | Excluded |
|----------|----------|
| Stage C labels via D1 vectors | Stage B long summaries / full streams |
| One vector per `content_hash` | Skills / κ text |
| Expand cluster to all sharing `local_σ_id`s | Supervised class labels (none) |

---

## 4. Similarity geometry

Vectors are L2-normalized. Cosine similarity = dot product; cosine distance:

\[
d(i,j) = 1 - \cos(v_i, v_j) = 1 - v_i \cdot v_j
\]

---

## 5. Algorithm

### 5.1 Core (default): global complete-linkage HAC

```text
unique embeddings
    → complete-linkage HAC on all points
    → cut at distance threshold t
    → expand to all local_σ_id
```

```mermaid
flowchart TB
  uniq[Unique_vectors]
  hac[Complete_linkage_HAC_global]
  cut[Cut_at_threshold_t]
  expand[Expand_to_local_sigma]

  uniq --> hac --> cut --> expand
```

1. Build the full cosine-distance matrix over unique hashes (fine for typical
   per-family / per-trial sizes).
2. Run **complete-linkage** agglomerative clustering
   (`scipy.cluster.hierarchy.complete`).
3. Cut with `fcluster(..., criterion="distance", t=t)`.

**Why complete linkage.** Groups merge only if **all** cross-pair distances are
≤ \(t\). That blocks chain drift (A≈B, B≈C, but A≉C must not become one cluster).

Example:

| | Label |
|--|-------|
| A | Python project with failing tests |
| B | Repository whose pytest suite fails |
| C | Python project with passing tests |

With \(t\) between \(d(A,B)\) and \(d(A,C)\), A+B merge and C stays separate.

### 5.2 Optional coarse stage: `--coarse`

For large \(N\) (SkillSynth-scale libraries), enable:

```text
unique embeddings
    → mutual kNN graph (default k=15)
    → Louvain communities
    → complete-linkage HAC inside each bucket
    → cut at t
```

```mermaid
flowchart TB
  uniq[Unique_vectors]
  knn[Mutual_kNN]
  louvain[Louvain_buckets]
  hac[HAC_per_bucket]
  cut[Cut_at_threshold]

  uniq --> knn --> louvain --> hac --> cut
```

- **Mutual kNN** is unsupervised graph construction (not supervised kNN training).
- **Louvain** produces coarse buckets so HAC stays local.
- HAC semantics inside each bucket match the core path.

CLI: `--coarse` (plus `--knn-k`, `--louvain-resolution` when coarse).

### 5.3 Threshold \(t\)

SkillSynth does not publish a numeric cut. Sweep and inspect:

| Command | Role |
|---------|------|
| `sweep-cluster-thresholds` | Stats + sample labels per \(t\) (no persist) |
| `cluster-scenarios --threshold T` | Persist assignments (**required** `--threshold`) |

Persist \(t\), `coarse`, and related knobs on `stage_d_cluster_runs` / `config_json`.

Inspect for: paraphrases merged; negations / pre-vs-post kept apart; sane
singleton rate and largest-cluster size.

---

## 6. Outputs

```text
local_σ_id → cluster_id
           → louvain_bucket_id   (trivial single bucket when coarse=false)
```

Stage C edges project to `cluster_pre --κ--> cluster_post` in
`stage_d_cluster_edges`.

### Visualization (`skillgraph.cluster-viz.v1`)

Stored in `viz_json`. Default mode: one HAC/PCA panel. Coarse mode: kNN →
Louvain → HAC panels.

```bash
skillgraph export-cluster-viz CLUSTER_RUN_ID --out output/cluster_viz
```

---

## 7. Operator workflow

```bash
pip install -e '.[cluster]'

# Core path (recommended for typical SkillGraph runs)
skillgraph sweep-cluster-thresholds STAGE_D_RUN_ID \
  --thresholds 0.05,0.10,0.15,0.20,0.25

skillgraph cluster-scenarios STAGE_D_RUN_ID --threshold 0.15

# Optional SkillSynth-scale coarse stage
skillgraph sweep-cluster-thresholds STAGE_D_RUN_ID --coarse --knn-k 15
skillgraph cluster-scenarios STAGE_D_RUN_ID --threshold 0.15 --coarse

skillgraph export-cluster-viz CLUSTER_RUN_ID --out output/cluster_viz
```

**Family pool + polarity judge (lux):** see [stage-d-merge-judge.md](stage-d-merge-judge.md).
Pool all embedded uniques, cut at \(t\) (default 0.10), then Qwen2.5-7B-Instruct
keeps or splits multi-member clusters by polarity affectness (labels primary;
locals reference-only; `scripts/family_cluster_judge.sbatch`).

---

## 8. Implementation map

| Piece | Location |
|-------|----------|
| Algorithm | [`src/skillgraph/graph/cluster.py`](../src/skillgraph/graph/cluster.py) |
| Viz export | [`src/skillgraph/graph/cluster_viz.py`](../src/skillgraph/graph/cluster_viz.py) |
| Pipeline | [`src/skillgraph/graph/stage_d_pipeline.py`](../src/skillgraph/graph/stage_d_pipeline.py) |
| CLI | `cluster-scenarios`, `sweep-cluster-thresholds`, `export-cluster-viz` |
| Tests | [`tests/test_stage_d_cluster.py`](../tests/test_stage_d_cluster.py) |
| Deps | `pip install -e '.[cluster]'` |

---

## 9. Invariants

1. Cluster only D1 label embeddings.
2. Default = global complete-linkage HAC; coarse is opt-in.
3. Metric = cosine on L2 vectors.
4. Threshold is explicit and persisted.
5. kNN (when used) is unsupervised — no labeled training set.

---

## 10. Reference

SkillSynth Appendix B describes the full kNN → Louvain → complete-linkage path.
SkillGraph uses that as **`--coarse`**; day-to-day default is global HAC + sweep.
See `SkillSynth.pdf`.
