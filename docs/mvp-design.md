# Incremental skill graph MVP

> **Superseded.** Active design: [redesign-ingest-and-extraction.md](redesign-ingest-and-extraction.md).
> This page documents the earlier one-prompt `TurnDelta` MVP.

## Semantic unit

The extractor advances one trajectory through ordered local boundaries:

```text
S0 --turn 1 skill applications--> S1 --turn 2 skill applications--> S2
```

One agent turn produces one `TurnDelta`, which may contain zero, one, or several skill applications.
Completion bookkeeping and parse retries produce empty deltas. The MVP does not ask one LLM call to
interpret multiple trajectories or an entire trajectory.

## Per-turn input

The model receives:

- the task baseline;
- the current turn's exact tool calls and observation;
- active assertions from the immediately preceding scenario boundary;
- unresolved hypotheses carried by that boundary;
- up to four compact, persisted skill applications from recent prior turns;
- an explicit allow-list of evidence and assertion IDs.

It does not receive future turns, other trajectories, or the global graph.

## Per-turn output

`skillgraph.turn-delta.v1` contains:

```text
identity fields
no_substantive_transition
assertion_operations[]: add | supersede | invalidate
skill_applications[]
open_hypotheses[]
ambiguities[]
```

Every skill application references active pre-assertions, new post-assertions, and allowed evidence.
Assertions distinguish `observed`, `inferred`, `goal_required`, and `unknown` modalities.

The complete prompt is in `src/skillgraph/prompts.py`; structural and referential validation is in
`src/skillgraph/contracts.py`. The portable Draft 2020-12 schema is in
`schemas/turn-delta.v1.schema.json`.

## Parsing policy

Model output is untrusted:

```text
strict JSON decode
  -> reject duplicate keys
  -> structural contract validation
  -> identity and referential validation
  -> one repair attempt
  -> persist validated delta or fail the run
```

There is no permissive extraction from Markdown fences or surrounding text. Local IDs are resolved
to global IDs only after validation.

## Persistence

SQLite stores:

- immutable trajectories and normalized steps;
- extraction runs and raw LLM exchanges;
- task baselines;
- scenario boundaries and temporally bounded assertions;
- turn deltas and skill applications;
- duplicate decisions;
- graph nodes, edges, and append events.

`ScenarioBoundary.active_assertion_ids_json` is the materialized frontier fed to the next turn.
Superseding an assertion closes its validity at the new boundary rather than overwriting history.

## Duplicate reduction

Reduction is an explicit post-extraction stage. The MVP uses a conservative signature:

```text
skill kind + normalized skill description
```

Matching applications are marked `duplicate` and linked through a `DeduplicationDecision`. They are
not deleted. Non-matching applications are marked `canonical` for graph append. Broader semantic
equivalence and multi-turn composition are intentionally not guessed by the MVP.

## Graph append

Only a completed deduplication run can be appended. The append happens in one transaction and emits
a `GraphAppendEvent` with graph versions and created IDs. Replaying the same run is idempotent.

For each retained application the MVP creates:

```text
ScenarioBoundary --enables--> SkillApplication --produces--> ScenarioBoundary
                                      |
                                      +--realizes--> SkillConcept
```

The database remains available for subsequent trajectories. Existing validated applications are
consulted by duplicate reduction, and existing skill-concept IDs are reused by stable signatures.
New local extraction remains evidence-first and is never forced to adopt a prior graph concept.
