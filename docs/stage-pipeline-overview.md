# SkillGraph stage pipeline overview

Quick index so modular stage splits do not lose context.

| Stage | Name | Doc | Implements today |
|-------|------|-----|------------------|
| A | Ingest / normalize | [redesign-ingest-and-extraction.md](redesign-ingest-and-extraction.md) | Yes |
| B | Local scenario + skill extract | same | Yes |
| **C** | **Edges + ≤15w scenario labels** | [stage-c-graph-foundation.md](stage-c-graph-foundation.md) | Yes (`project-edges` / `stage-c`) |
| **D1** | **Embed labels (Harrier)** | [stage-d-embed-cluster.md](stage-d-embed-cluster.md), [lux-embed.md](lux-embed.md) | Yes (`embed-scenarios` on lux) |
| **D2** | **Cluster → global σ** | [stage-d-clustering.md](stage-d-clustering.md), [stage-d-embed-cluster.md](stage-d-embed-cluster.md) | Yes (`cluster-scenarios` / sweep; CPU) |
| **E** | **Global κ\* + per-seed graph** | [stage-e-bridges.md](stage-e-bridges.md) | Yes (family freeze + outbound bridges) |

```text
B (rich local σ/κ)
  → C (edges + short labels, still local IDs)
  → D1 (Harrier embed on lux /storage/backup)
  → D2 (complete-linkage HAC + polarity/same-state repair on lux)
  → E (freeze clusters → outbound group-by-destination → LLM κ* → seed graph)
```

**D2 deep dive:** [stage-d-clustering.md](stage-d-clustering.md), [heuristics.md](heuristics.md)  
**E deep dive:** [stage-e-bridges.md](stage-e-bridges.md)

External reference: `SkillSynth.pdf` (scenario-mediated skill graph; Harrier embeddings;
Louvain → complete-linkage clustering).
