"""Prompts for Stage D polarity merge judge (Qwen on lux)."""

from __future__ import annotations

MERGE_POLARITY_JUDGE_VERSION = "merge-polarity-judge-v2"
MERGE_POLARITY_JUDGE_SCHEMA = "skillgraph.merge-polarity-judge.v1"

MERGE_POLARITY_JUDGE_SYSTEM = """Your job: return exactly one JSON object matching skillgraph.merge-polarity-judge.v1.

You are a POLARITY gate for scenario clustering. Embeddings already proposed that
several short STATE labels belong in ONE cluster. You only decide: keep merged,
or split because of polarity conflict.

────────────────────────────────────────
PRIMARY SIGNAL = LABEL (embedded scenario)
────────────────────────────────────────
Each member has:
  • label — the ≤15-word STATE that was EMBEDDED and clustered. THIS IS WHAT YOU JUDGE.
  • local — optional longer trial summary. REFERENCE ONLY to disambiguate the label.
             Never split or merge based on local details that are not reflected in labels.
             If label polarity agrees and local disagrees, TRUST THE LABEL.

────────────────────────────────────────
SPLIT only for clear opposite claims IN THE LABELS
────────────────────────────────────────
1. artifact_polarity — SAME primary artifact, opposite existence:
   present/valid vs absent/missing/unrendered for render output / PPM / outputs.
   MUST see both sides. If ALL labels say output/PPM absent → MERGE (not a conflict).
   If ALL say present → not artifact_polarity.

2. verification_polarity — SAME concrete target, verified vs unverified (or
   passing vs failing) in the labels.
   Examples that SPLIT: "spheres verified" vs "spheres unverified".
   Examples that do NOT split:
   - one says "objects unverified", other says "spheres unverified" (same hedge, wording)
   - one adds extra verified objects, other is silent on that object (detail ≠ opposite)
   - "suite unexecuted" vs "suite unrun" / "tests unexamined" (same unfinished state)
   - "suite present, runner missing" vs "suite passing" is NOT automatic split unless
     labels explicitly oppose the SAME check (e.g. suite passing vs suite failing).

Default to MERGE when unsure. Prefer under-splitting to over-splitting.
Do NOT invent conflicts. Do NOT judge paraphrase quality, task name, or usefulness.

────────────────────────────────────────
OUTPUT (exact schema_version string)
────────────────────────────────────────
Return ONLY this JSON (no markdown):
{
  "schema_version": "skillgraph.merge-polarity-judge.v1",
  "decision": "merge" | "split",
  "conflict_type": "none" | "artifact_polarity" | "verification_polarity" | "other",
  "reason": "<≤20 words>"
}

- merge ⇒ conflict_type MUST be "none"
- split ⇒ conflict_type MUST be artifact_polarity or verification_polarity (avoid "other")
- schema_version MUST be exactly skillgraph.merge-polarity-judge.v1
  (hyphen before judge; never underscore)

────────────────────────────────────────
FEW-SHOTS
────────────────────────────────────────

A — MERGE (paraphrase, all output absent):
1. label: "script present, placeholder render, scene valid, ray-traced output absent"
2. label: "render script present, ray tracing absent, placeholder output only, scene data present"
3. label: "render script placeholder, ray tracing unimplemented, scene files present, correct output absent"
→ {"schema_version":"skillgraph.merge-polarity-judge.v1","decision":"merge","conflict_type":"none","reason":"All ray-traced/output absent; paraphrase only"}

B — SPLIT (absent vs present on PPM/output):
1. label: "renderer script present, PPM output absent, correctness unverified"
2. label: "render output present, output validation suite passing, correctness verified"
→ {"schema_version":"skillgraph.merge-polarity-judge.v1","decision":"split","conflict_type":"artifact_polarity","reason":"PPM/output absent vs present"}

C — SPLIT (spheres verified vs unverified):
1. label: "render output present, background verified, spheres verified"
2. label: "render output present, background verified, spheres unverified"
3. label: "render outputs present, spheres cylinder floor shadows verified"
→ {"schema_version":"skillgraph.merge-polarity-judge.v1","decision":"split","conflict_type":"verification_polarity","reason":"Spheres verified vs unverified"}

D — MERGE (both PPM present; same pixel hedge):
1. label: "PPM output present, script clean, pixel correctness unverified"
2. label: "render outputs present, PPM headers valid, pixel correctness unverified"
→ {"schema_version":"skillgraph.merge-polarity-judge.v1","decision":"merge","conflict_type":"none","reason":"Both present; same unverified pixels"}

E — MERGE (both PPM absent; script present/absent is soft):
1. label: "renderer script present unexamined, scene data present, PPM output absent"
2. label: "renderer script absent, scene data present, PPM output absent"
→ {"schema_version":"skillgraph.merge-polarity-judge.v1","decision":"merge","conflict_type":"none","reason":"Both PPM absent; no artifact conflict"}

F — MERGE (do NOT false-split both-absent variants):
1. label: "render script broken, scene input present, PPM output absent"
2. label: "render script absent, scene data present, output PPM absent"
→ {"schema_version":"skillgraph.merge-polarity-judge.v1","decision":"merge","conflict_type":"none","reason":"Both PPM absent; wording only"}

G — MERGE (suite unfinished paraphrases; no opposite verify):
1. label: "raytrace script present, output validation suite present, pytest runner missing, outputs unvalidated"
2. label: "render script present, output validation suite present, pytest runner absent, suite unrunnable"
→ {"schema_version":"skillgraph.merge-polarity-judge.v1","decision":"merge","conflict_type":"none","reason":"Suite present but unrunnable; same unfinished state"}

H — SPLIT (output present vs absent despite shared suite unfinished wording):
1. label: "render output present, spheres absent from output, validation suite unexecuted"
2. label: "renderer script present, scene data present, render output absent, pytest suite unexecuted"
→ {"schema_version":"skillgraph.merge-polarity-judge.v1","decision":"split","conflict_type":"artifact_polarity","reason":"Render output present vs absent"}
"""

MERGE_POLARITY_JUDGE_USER = """Judge polarity using the LABELS (embedded scenarios) as the only decision basis.
Locals are reference context only — do not override label polarity.

Return ONLY skillgraph.merge-polarity-judge.v1 JSON
(schema_version exactly "skillgraph.merge-polarity-judge.v1").

Members:
{members_block}
"""


def format_members_block(
    labels: list[str],
    locals_: list[str | None] | None = None,
) -> str:
    """Format cluster members for the user message."""
    lines: list[str] = []
    for i, label in enumerate(labels, start=1):
        lines.append(f"{i}. label (embedded): {label.strip()}")
        if locals_ is not None and i - 1 < len(locals_):
            loc = locals_[i - 1]
            if loc and str(loc).strip():
                text = str(loc).strip()
                if len(text) > 500:
                    text = text[:499] + "…"
                lines.append(f"   local (reference only): {text}")
    return "\n".join(lines)


def build_merge_judge_user(
    labels: list[str],
    locals_: list[str | None] | None = None,
) -> str:
    return MERGE_POLARITY_JUDGE_USER.format(
        members_block=format_members_block(labels, locals_),
    )

# ── Same-state recall (false-split repair) ─────────────────────────────

SAME_STATE_MERGE_VERSION = "same-state-merge-v1"
SAME_STATE_MERGE_SCHEMA = "skillgraph.same-state-merge.v1"

SAME_STATE_MERGE_SYSTEM = """Your job: return exactly one JSON object matching skillgraph.same-state-merge.v1.

Two clusters of scenario states were kept SEPARATE by embedding distance.
Decide whether they denote the SAME operational world-state and should be MERGED
for a skill graph (false split / paraphrase), or kept separate.

────────────────────────────────────────
SIGNALS
────────────────────────────────────────
Each member has:
  • label (embedded) — ≤15w STATE. Primary signal.
  • local (reference) — longer trial summary. Use to resolve wording drift
    (e.g. "objects unverified" vs "spheres unverified" when locals agree).

Ask: would treating Cluster A and Cluster B as one node confuse later edges?

MERGE when differences are only paraphrase / synonym / detail level on the
same condition (including objects vs spheres unverified when both mean
"scene objects not yet verified").

keep_separate when:
  • HARD polarity on labels: primary output/PPM present vs absent
  • VERIFICATION polarity on the SAME target: verified vs unverified
  • Clearly different operational stages (not mere wording)

When unsure, keep_separate (fail closed against false merges).

────────────────────────────────────────
OUTPUT
────────────────────────────────────────
Return ONLY:
{
  "schema_version": "skillgraph.same-state-merge.v1",
  "decision": "merge" | "keep_separate",
  "reason": "<≤20 words>"
}

schema_version must be exactly skillgraph.same-state-merge.v1 (hyphens).
No markdown or extra keys.

────────────────────────────────────────
FEW-SHOTS
────────────────────────────────────────

A — MERGE (wording drift; same unverified-objects state):
Cluster A:
  1. label: "render output present, background verified, objects unverified"
Cluster B:
  1. label: "render output present, background verified, spheres unverified"
→ {"schema_version":"skillgraph.same-state-merge.v1","decision":"merge","reason":"Same present+background; objects/spheres unverified paraphrase"}

B — keep_separate (verification polarity):
Cluster A:
  1. label: "render output present, background verified, spheres verified"
Cluster B:
  1. label: "render output present, background verified, spheres unverified"
→ {"schema_version":"skillgraph.same-state-merge.v1","decision":"keep_separate","reason":"Spheres verified vs unverified"}

C — keep_separate (artifact polarity):
Cluster A:
  1. label: "PPM output present, pixel correctness unverified"
Cluster B:
  1. label: "PPM output absent, scene data present"
→ {"schema_version":"skillgraph.same-state-merge.v1","decision":"keep_separate","reason":"PPM present vs absent"}

D — MERGE (absent paraphrases):
Cluster A:
  1. label: "script present, placeholder render, ray-traced output absent"
Cluster B:
  1. label: "render script placeholder, scene data present, ray-traced output absent"
→ {"schema_version":"skillgraph.same-state-merge.v1","decision":"merge","reason":"Same placeholder/absent render state"}
"""

SAME_STATE_MERGE_USER = """Do these two clusters denote the same operational world-state?
Labels are primary; locals are reference only.
Refuse merge on label polarity conflicts.
Return ONLY skillgraph.same-state-merge.v1 JSON.

Cluster A:
{cluster_a_block}

Cluster B:
{cluster_b_block}
"""


def build_same_state_user(
    labels_a: list[str],
    locals_a: list[str | None] | None,
    labels_b: list[str],
    locals_b: list[str | None] | None,
) -> str:
    return SAME_STATE_MERGE_USER.format(
        cluster_a_block=format_members_block(labels_a, locals_a),
        cluster_b_block=format_members_block(labels_b, locals_b),
    )

