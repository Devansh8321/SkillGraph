# Stage D clustering heuristics

Living notes on **why** we chose the current clustering + repair stack for
family scenario states (path-tracing new24 and similar). Mechanism detail lives
in [stage-d-clustering.md](stage-d-clustering.md) and
[stage-d-merge-judge.md](stage-d-merge-judge.md). Ablation numbers:
[stage-d-merge-judge-ablation-new24.md](stage-d-merge-judge-ablation-new24.md).

```text
Harrier embed (≤15w labels)
  → complete-linkage HAC @ t
  → polarity judge (+ guards)
  → orphan reattach
  → same-state recall (centroid gate + pairwise vote)
```

---

## 1. Complete-linkage HAC first (not Louvain-only, not single-linkage)

**What we do.** Cluster unique L2-normalized embeddings with **complete-linkage**
agglomerative clustering, cut at cosine distance \(t\) (working default **0.10**
on new24 after sweep).

**Why complete linkage.** A merge is allowed only if **every** cross-pair is
within \(t\). That blocks **chain drift**: A≈B and B≈C must not force A∪C when
A≉C. Single-linkage would grow “sausage” clusters along paraphrase chains and
eventually mix polarity (present glued to absent via intermediates). Embeddings
are polarity-blind at high cosine, so the linkage choice matters.

**Why HAC + threshold (not fixed \(k\)).** We care about a **distance meaning**
(“these labels are near in embedding space”), not a preset number of states.
Sweep \(t\), inspect paraphrase merge vs polarity separation, then freeze.

**Why not only coarse kNN→Louvain.** Fine for huge libraries; for family-scale
\(N\sim10^2\)–\(10^3\) global HAC is exact enough and easier to audit. Coarse
remains opt-in (`--coarse`).

**Working \(t = 0.10\) (new24).** Tight enough that multi-member HAC clusters are
mostly paraphrase neighborhoods (largest ~5 before repair), not giant bags.
False merges that remain are mostly **polarity** (verified vs unverified,
absent vs present), which embeddings do not encode reliably — hence repair.

---

## 2. Repair after HAC (don’t trust embedding alone)

**Why repair at all.** Harrier cosines collide states that differ only by
negation / verification. Complete-linkage reduces chaining but cannot invent
polarity. So we treat HAC as a **proposal**, then LLM (+ deterministic guards)
as a **polarity gate** and optional **false-split recall**.

Order matters:

1. **Split false merges** (polarity) while evidence is still one HAC bag  
2. **Reattach** orphans that still sit inside distance \(t\) of a safe cluster  
3. **Same-state recall** for paraphrase fragments that HAC cut apart  

Polarity **blocked** pairs must not be reunited later (same-state skips them;
union-find is bridge-hardened). Over-splitting in step 1 is hard to undo —
prefer a merge-friendly polarity prompt (v2), not fail-closed v3.

---

## 3. Polarity judge (prompt + model)

**Role.** Only decide **affectness**: hard artifact present/absent on the same
primary output/PPM, or verified/unverified on the **same** concrete target.
Not paraphrase quality.

**Prompt: `merge-polarity-judge-v2`.** Default to **merge when unsure**; prefer
under-splitting. Ablation: v3’s fail-closed wording drove 7→20 splits on 31
multis (~12 extras were paraphrase noise). Those blocks stuck.

**Model (current preference).** **Qwen2.5-14B-Instruct** with v2 + guards on
new24: slightly stricter on verification than 7B (often correct), fixed some
false 7B splits, kept finals free of absent↔present mixes. 7B remains the
default in code for cheaper iteration; set `MERGE_JUDGE_MODEL` for 14B.

**Labels primary, locals reference-only.** Clustering was on the ≤15w label;
locals may disagree or add detail — don’t override label polarity.

**Fail-closed on parse errors** → `split` (safer than silently keeping a bad HAC
merge).

---

## 4. Deterministic guards (keep even if the LLM is good)

### 4.1 Artifact absent↔present force-split

Marker-based: if any member is primary output/PPM **absent** and another is
**present**, force split / refuse reattach — even if the LLM returns merge.

**Why.** Observed failure: reattach joined “PPM output absent” with “render
output present” with a hallucinated reason (“both absent”). One bad LLM call
should not recreate a hard polarity mix.

### 4.2 Bridge harden on union-find

After a cluster-level split, we judge **every pair**. Merge → UF union; split →
`blocked`. Without a guard, A↔B blocked but A↔C and B↔C merge **reunites A and
B** via C (UF is transitive).

**Fix.** `_try_union` refuses if any blocked edge already spans the two
components.

**Why.** Pairwise comparison is not enough if the set structure can ignore an
explicit polarity veto.

---

## 5. Orphan reattach

After polarity split, singletons may join another cluster if:

- complete-linkage distance to that cluster ≤ \(t\) (same HAC cut), and  
- no blocked partner in the target, and  
- polarity says merge (plus artifact guard).

**Why.** Pairwise split can isolate a member that still belongs with a
neighboring paraphrase cluster that was never in the original HAC bag, or with
the residual merge component — as long as polarity agrees. Distance cap keeps
reattach local.

---

## 6. Same-state recall (false-split repair)

HAC + polarity under-merge paraphrases that sit just beyond \(t\) or got split
too aggressively on soft wording. Same-state is **opt-in recall**, not a second
HAC.

### 6.1 Centroid distance gate (not single-linkage min)

**What.** Candidate cluster pair only if

\[
d_{\mathrm{cent}}(A,B) = 1 - \cos(\bar v_A, \bar v_B) < \tau
\]

with \(\bar v\) = L2-normalized mean of member vectors. Working **τ = 0.12**
(slightly looser than HAC \(t\), so we can pick up near misses).

**Why centroid, not min pairwise (single-linkage).**  
v1 used single-linkage min-distance ~0.35 and **one** LLM call per cluster pair,
then chained merges → **garbage bags** (new24: 135→50 clusters, largest **68**).
Min-link gates on the closest edge only; centroids require the **clouds** to be
near, which matches “same operational state neighborhood” better and stops
bridge members from pulling distant clusters together.

We deliberately do **not** use complete-linkage for this gate either: recall
should be **more permissive** than HAC’s “every pair ≤ \(t\)” — centroid is a
middle ground between single-link (too loose) and complete-link (too strict for
repair).

### 6.2 Pairwise LLM votes + agreement threshold

**What.** Let \(S\) = smaller cluster, \(L\) = larger. For each \(s \in S\), call
same-state judge vs every \(\ell \in L\). Accept the cluster merge only if
**every** \(s\) gets merge on at least **vote_threshold** of \(L\).

Working ablation setting: **vote ≥ 0.9** (code default 0.8; new24 runs used 0.9).

**Why not one LLM call on whole A∪B.** A single blob judgment is easy to
hallucinate and doesn’t say *which* members disagree. Member×member votes
localize conflict.

**Why “every small member must pass.”** Merging \(S\) into \(L\) must be safe
for **all** of \(S\). If one singleton in \(S\) is polarity-odd vs most of \(L\),
refuse the whole merge (fail closed against bagging).

**Why ~90% not 100% always.** Exact unanimity is brittle on soft paraphrase
wording (one flaky `keep_separate`). ≥90% still means near-consensus on the
large side; 0.8 is a slightly looser default for cheaper models. Prefer **0.9**
when auditing quality.

**Why skip polarity-blocked pairs.** Same-state is not allowed to undo an
explicit verification/artifact veto from the polarity pass.

---

## 7. Working recipe (new24)

| Knob | Value | Role |
|------|-------|------|
| Linkage (HAC) | complete | No chain drift |
| \(t\) | 0.10 | Proposal neighborhoods |
| Polarity prompt | v2 | Merge when unsure |
| Judge model | 14B (or 7B) | Affectness only |
| Artifact + bridge guards | on | Hard safety |
| Same-state τ (centroid) | 0.12 | Recall near misses |
| Same-state vote | ≥ 0.9 | Anti-bag consensus |

**Not chosen:** single-linkage same-state; polarity prompt v3 as default;
trusting LLM reattach without absent↔present markers.

---

## 8. Stage E — outbound bridges (v1)

After refined clusters are frozen:

1. For each reference cluster \(C_A\), take **outbound** Stage C edges (pre in \(C_A\)).
2. **Group by destination cluster** \(C_B\) (not by raw skill string).
3. Each non-empty group → one global edge \(C_A \xrightarrow{\kappa^*} C_B\).
4. LLM phrases \(\kappa^*\) from **triples only** in the group:
   `(pre local scenario, local skill, post local scenario)` — no cluster label dump.

**Why outbound + destination grouping.** Matches “from this state, where can you
go?” and lets subgroups of \(C_A\) share one catalog skill when they land in the
same \(C_B\). Facet multigraphs inside one pair are deferred until mixed actions
show up in a single bucket.

See [stage-e-bridges.md](stage-e-bridges.md).

---

## 9. Related docs

- [stage-d-clustering.md](stage-d-clustering.md) — HAC / coarse mechanics  
- [stage-d-merge-judge.md](stage-d-merge-judge.md) — operator runbook  
- [stage-d-merge-judge-ablation-new24.md](stage-d-merge-judge-ablation-new24.md) — 7B v2 / v3 / 14B numbers  
- [stage-e-bridges.md](stage-e-bridges.md) — global skill bridges  
- [stage-c-graph-foundation.md](stage-c-graph-foundation.md) — why ≤15w labels carry polarity
