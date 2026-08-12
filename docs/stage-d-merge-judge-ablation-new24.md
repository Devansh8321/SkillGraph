# Stage D merge-judge ablation — path-tracing new24

Family pool: `data/path_tracing_analytic.sqlite` (~179 unique ≤15w labels).  
HAC: complete-linkage **t = 0.10**.  
Same-state (when enabled): centroid **τ = 0.12**, vote **≥ 0.9**.

Artifacts:

| Run | Judge JSON | HTML viz |
|-----|------------|----------|
| 7B + prompt v2 | [`output/path_tracing_new24_cluster_judge_same_state_v2.json`](../output/path_tracing_new24_cluster_judge_same_state_v2.json) | [`…_v2_viz.html`](../output/path_tracing_new24_cluster_judge_same_state_v2_viz.html) |
| 7B + prompt v3 + guards | [`…_v3.json`](../output/path_tracing_new24_cluster_judge_same_state_v3.json) | [`…_v3_viz.html`](../output/path_tracing_new24_cluster_judge_same_state_v3_viz.html) |
| **14B + prompt v2 + guards** | [`…_v2_14b.json`](../output/path_tracing_new24_cluster_judge_same_state_v2_14b.json) | [`…_v2_14b_viz.html`](../output/path_tracing_new24_cluster_judge_same_state_v2_14b_viz.html) |

Model bakeoff (6 hard cases, prompt v3 only): [`output/merge_judge_bakeoff.json`](../output/merge_judge_bakeoff.json) — winner **Qwen2.5-7B-Instruct (5/6)**; later cluster work still tried **14B** with **prompt v2** after v3 over-split.

---

## Setup differences

| Knob | 7B v2 (orig) | 7B v3 | 14B v2+guards |
|------|--------------|-------|----------------|
| Model | Qwen2.5-7B-Instruct | same | **Qwen2.5-14B-Instruct** |
| Polarity prompt | `merge-polarity-judge-v2` (merge when unsure) | `…-v3` (fail-closed / CoT) | **v2** |
| Artifact reattach guard | no | yes | **yes** |
| Bridge-harden (`_try_union`) | no | yes | **yes** |
| Same-state | centroid+vote v2 | same | same |

---

## Headline metrics

| Metric | 7B v2 | 7B v3 | **14B v2+guards** |
|--------|------:|------:|------------------:|
| HAC clusters (pre) | 135 | 135 | 135 |
| Multi-member HAC (judged) | 31 | 31 | 31 |
| Polarity **splits** | **7** (22.6%) | **20** (64.5%) | **10** (32.3%) |
| Polarity merges kept | 24 | 11 | 21 |
| Reattached orphans | 1 | 0 | 1 |
| Same-state merges | 7 | 11 | 4 |
| Final clusters | **132** | **150** | **142** |
| Singletons | 98 | 127 | 116 |
| Largest final | 5 | 5 | 6 |
| Co-clustered label pairs | 67 | 38 | 54 |
| Hard absent↔present mixes in finals | yes (bad reattach) | 0 | **0** |

Co-cluster overlap (final pairs):

- 14B ∩ 7B v2: **37**; only-14B: 17; only-v2: 30  
- 14B ∩ 7B v3: **20**

---

## What went wrong with prompt v3 (7B)

Manual review of **13 HAC clusters** that v2 kept merged and v3 split: **~1 good, ~12 over-splits** (script present↔placeholder, placeholder↔absent, both-present paraphrases; two **hallucinated** “absent vs present” reasons).

Same-state **cannot** undo those: pairwise polarity `split` edges are **blocked**, and same-state skips blocked pairs. Over-aggressive polarity permanently fragments the graph.

v3 did correctly fire the **artifact reattach guard** on the `#75`/`#105`-style trap (PPM absent vs render output present).

---

## 14B + v2 + guards — polarity splits (10)

### Agree with 7B v2 (expected)

- Spheres verified vs unverified (large HAC bags)
- Outputs verified vs pixel unverified
- Scene/script absent vs render output present
- PPM present vs absent

### 14B fixed bad 7B-v2 splits (merged instead)

1. Both PPM absent (7B had confused “absent vs unverified”) → merge  
2. Render output absent vs invalid → merge (soft wording)

### Extra vs 7B v2 (14B split, 7B merged) — 5 cases

| Case | Verdict |
|------|---------|
| Objects unverified vs shaded objects verified | **Good** — real verification polarity |
| Pixels unverified vs pixel content verified | **Borderline good** |
| Heterogeneous size-5 (spheres verified / missing / colored objects unverified / …) | **Mostly fair** — 7B under-split |
| Output absent vs placeholder | **Soft / debatable** |
| Near-duplicate “PPM present, headers unverified” pair | **Bad** — should stay merged |

**Read:** 14B is **stricter on verification** than 7B v2 (often justified), not inventing artifact polarity like v3.

---

## Final cluster coherence (14B)

All **26** multi-member finals inspected:

- **0** hard output/PPM absent↔present mixes  
- **0** spheres/objects verified↔unverified mixes inside one cluster  

Examples that look right:

- Size-6 placeholder / ray-traced-absent paraphrase bag  
- Present + spheres/checkerboard *unverified* groups  
- Objects confirmed / spheres verified group  
- All-absent / all-PPM-absent bags  

Reattach: guard blocked absent↔present; the one successful reattach is three “render output absent” paraphrases.

Same-state accepted merges (4): paraphrase / same-hedge repairs only; no polarity crossing.

---

## Model bakeoff (separate from full HAC)

Hard-coded 6 cases under **prompt v3**:

| Model | Score |
|-------|------:|
| Qwen2.5-7B-Instruct | **5/6** |
| DeepSeek-R1-Distill-Qwen-7B | 4/6 |
| Qwen3-8B | 2/6 (JSON failures) |

7B’s only miss: false-split on all-absent paraphrases. Full-family work after that **rolled prompt back to v2** and evaluated **14B** with guards.

---

## Recommendation

**Prefer `14B + merge-polarity-judge-v2 + artifact/bridge guards`** for new24-style pools:

- Better than v3 (avoids irreversible over-split)  
- Safer than original 7B v2 (no bad absent↔present reattach)  
- Slightly stricter verification than 7B — usually desirable  

Optional follow-ups (small): soften or few-shot “absent vs placeholder” and near-duplicate PPM-header pairs; keep deterministic absent↔present guards.

Heuristic rationale (why these knobs): [heuristics.md](heuristics.md).
