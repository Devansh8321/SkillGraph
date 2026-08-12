# SkillGraph project handover

> **Superseded path.** The active design for ingest and extraction is
> [docs/redesign-ingest-and-extraction.md](docs/redesign-ingest-and-extraction.md).
> This handover still documents the earlier one-prompt `TurnDelta` MVP (assertion frontier,
> exact dedup, graph append). Treat sections below as historical context unless Stage B
> explicitly reuses a piece.

## 1. Project objective

SkillGraph is a research and engineering project for inducing reusable procedural structure from
existing terminal-agent execution trajectories.

The input corpus already contains terminal tasks, successful agent attempts, detailed multi-turn
execution records, terminal observations, and verifier results. The goal is to lift those concrete
records into an evidence-backed graph of local scenarios and the skills that connect them:

```text
Pre-scenario --skill application--> Post-scenario
```

A trajectory is not treated as one skill. It is treated as an ordered sequence of local transitions:

```text
S0 --turn 1 skill applications--> S1
S1 --turn 2 skill applications--> S2
S2 --turn 3 skill applications--> S3
...
```

One recorded agent turn may contain:

- no meaningful transition, such as completion bookkeeping or an empty parser retry;
- one scenario/skill/scenario transition;
- several local skills because one Bash call can contain multiple commands;
- part of a larger multi-turn procedure that may be composed later.

The long-term objective is a graph that supports:

- understanding skill coverage across terminal-agent workloads;
- identifying frequently reused procedures;
- finding bottlenecks, recovery patterns, and missing capabilities;
- grouping and filtering trajectories for supervised fine-tuning;
- curriculum construction;
- retrieving relevant prior procedures for a new situation;
- comparing alternative implementations of the same skill;
- eventually synthesizing new task/workflow combinations.

This work is directionally inverse to systems such as Tencent SkillSynth. SkillSynth begins with
human-authored skills and synthesizes task paths. SkillGraph begins with completed task trajectories
and attempts to infer reusable scenario transitions and skills from observed execution.

## 2. Important conceptual distinctions

The project must preserve the following distinctions.

### 2.1 Local application versus reusable concept

```text
SkillApplication
  A procedure inferred from one concrete turn and grounded in that turn's evidence.

SkillConcept
  A reusable abstraction supported by one or more SkillApplications.
```

Local applications must not be deleted when they are linked to a canonical concept.

### 2.2 Scenario assertion versus scenario concept

```text
ScenarioAssertion
  A time-bounded claim about one concrete trajectory boundary.

ScenarioConcept
  A reusable semantic pattern that may be instantiated across trajectories.
```

The current MVP implements scenario boundaries and local assertions. It does not yet implement
global scenario-concept induction.

### 2.3 Observable evidence versus interpretation

Scenario assertions have explicit modalities:

- `observed`: directly supported by task text, a command, or terminal output;
- `inferred`: a conservative interpretation of supplied evidence;
- `goal_required`: required by the task, but not necessarily currently true;
- `unknown`: relevant but unresolved.

Agent reasoning fields are interpretive context, not execution proof. A command being issued is not
proof that it succeeded. Trial-level verifier success is not proof that every local action succeeded.

### 2.4 Environment state versus knowledge state

A useful scenario is not just a filesystem snapshot. It may include:

- artifact and configuration conditions;
- service/process state;
- runtime capabilities and restrictions;
- data quality or repository state;
- task requirements;
- what has been inspected, localized, validated, or remains unknown.

For example, these are different assertions:

```text
environment: Docker is unavailable
agent knowledge: Docker deployment is known to be infeasible
task requirement: replication must be operational and verified
```

## 3. Source corpus examined

The representative delivery pack used during design is located at:

```text
/Users/devansh/Desktop/Work/exports/
  suf100-terminus2-glm51-3e74d4f9-raw-harbor-tb2-v2/
  agent_runs/ts/9b1de3bf-9655-489a-813f-e8a7adf81290/
  source-useful-5003-realistic-100-20260709t084445z/tasks
```

Observed summary for this delivery:

| Item | Count |
|---|---:|
| Trajectory files | 101 |
| Unique task IDs | 100 |
| Projected steps | 847 |
| Agent steps | 744 |
| `bash_command` calls | 2,114 |
| `mark_task_complete` calls | 214 |
| Agent steps marked `complete` | 214 |

The task mix was approximately:

| Domain | Count |
|---|---:|
| Software development | 69 |
| Environment/deployment | 12 |
| Data engineering | 10 |
| Git versioning | 6 |
| System operations | 2 |
| Virtualization/API workflows | 2 |

This corpus should inform the evidence model, not define the global skill ontology. It is
benchmark-shaped: tasks tend to have explicit requirements, a controlled `/app` environment, and a
clear verifier. Future terminal trajectories may have weaker task specifications, interactive tools,
larger repositories, incomplete observations, external dependencies, or failed trials.

## 4. Observed trajectory schema

The main input artifact is `trajectory.json`, with top-level fields:

```text
schema_version
task_id
agent_name
agent_version
steps[]
```

The observed projection schema is:

```text
harbor-tb2-v2-projection
```

### 4.1 Initial user step

```text
is_initial_prompt
message
prompt_id
source = "user"
step_id
```

The `message` contains agent-format instructions, task description, and initial terminal state.

### 4.2 Agent step

```text
analysis
completion_state
gateway_request_id
message
metrics
observation
observation_metadata
parse_state
plan
reasoning_content
source = "agent"
step_id
tool_calls[]
turn_id
```

The observation is a string. Capture metadata is a sibling object:

```json
{
  "observation": "New Terminal Output:\n...",
  "observation_metadata": {
    "capture_source": "incremental",
    "completeness": "full",
    "content_hash": "...",
    "is_aggregate": true
  }
}
```

### 4.3 Tool call

```json
{
  "function_name": "bash_command",
  "tool_call_id": "call_0_1",
  "arguments": {
    "keystrokes": "exact terminal input\n",
    "duration": 0.1
  }
}
```

A tool call is not an atomic semantic action. Its keystrokes may contain chained commands,
pipelines, heredocs, pasted programs, redirects, interactive input, or waits.

### 4.4 Other artifacts in the pack

The examined pack does not use the filename `events.jsonl`. It contains:

- `loom_trajectory.jsonl`: typed audit/event spine;
- `terminal_transcript.jsonl`: turn-indexed terminal observations;
- `trajectory.json`: primary projected sequence;
- `model_input_trajectory.json`: model-facing trajectory;
- `native/harbor_trajectory.json`: native Harbor representation;
- `provider_logs_manifest.json`: references to external provider logs;
- `execution_result.json`: execution/trial metadata;
- `metrics.json`: compact reward and token metadata;
- `verifier/output.json` and `verifier/script.log`: direct verifier evidence;
- `verifier_output.json`: exported verifier/execution wrapper;
- `atif.json`: ATIF export, which is not the most useful local action ledger in this pack.

Useful joins include:

```text
trial directory UUID
  = trial_id/session_id/result.id across manifests and execution metadata

trajectory agent step gateway_request_id
  = provider log llm_call_id
  = Loom llm_call gateway_request_id

trajectory agent step turn_id
  = terminal transcript turn_id
  = Loom turn/command/observation association
```

## 5. Data quality findings that drive the architecture

- `parse_state` was `ok` for every projected agent step in the examined slice, including steps whose
  observation explicitly reported response parsing errors. Do not trust `parse_state` alone.
- Completion is not an absorbing state. Some trajectories mark complete, continue with validation,
  then mark complete repeatedly.
- A positive verifier result establishes final task success, not the correctness or necessity of
  every intermediate action.
- Terminal observations may aggregate output from several tool calls, making command-to-output
  attribution ambiguous.
- Successful trajectories include wrong hypotheses, failed commands, retries, detours, and recovery.
- Identical commands serve different purposes; different commands may realize the same procedure.
- The examined slice labeled all projected observations as `full`, so it does not provide a positive
  example of metadata-declared truncation. The pipeline must still support incomplete observations.
- Reasoning may be inaccurate or describe an action that was never executed.

## 6. Current MVP architecture

The previous facts/proposal/review implementation was removed. The current implementation is a lean,
incremental pipeline:

```text
ingest trajectory
  -> initialize TaskBaseline and ScenarioBoundary S0
  -> for each agent turn in order:
       materialize active frontier Sn-1
       build one-turn extraction input
       call LLM or classify bookkeeping deterministically
       strictly parse and validate TurnDelta
       persist assertions and SkillApplications
       materialize boundary Sn
  -> reduce exact duplicate SkillApplications
  -> append retained applications to graph transactionally
```

No model call receives multiple trajectories. No extraction call receives an entire trajectory.

### 6.1 Context fed to the current turn

Each semantic model call receives:

- compact task baseline;
- current turn's exact tool calls and observation;
- current turn's bounded analysis field as weak context;
- active assertions from the immediately prior boundary;
- open hypotheses carried by the prior boundary;
- up to four compact recent persisted skill applications;
- an explicit allow-list of evidence IDs.

Recent skills are supplied as procedural context, not proof of current state.

### 6.2 Scenario frontier

`ScenarioBoundary.active_assertion_ids_json` is the materialized frontier passed to the next turn.

Assertion operations are:

- `add`: add a new active assertion;
- `supersede`: close a currently active assertion and replace it;
- `invalidate`: close a currently active assertion without replacement.

Assertions are not overwritten. `valid_from_boundary_id` and `valid_until_boundary_id` preserve
their temporal validity.

### 6.3 Bookkeeping handling

The MVP deterministically creates an empty delta without an LLM call when a turn has no Bash action
and appears to be:

- parse-retry scaffolding;
- a `mark_task_complete` confirmation;
- a complete step with no tool calls;
- an empty step with no observation.

A parse-warning turn that contains corrected Bash execution remains substantive and is sent to the
extractor.

## 7. Current data classes and tables

The logical classes map closely to SQLite tables in `src/skillgraph/db.py`.

### Raw and normalized evidence

```text
Trajectory
Step / TurnRecord
```

Tables:

- `trajectories`
- `steps`

Full raw JSON and exact tool-call JSON are retained.

### Extraction lifecycle

```text
StageRun
LLMExchange
TaskBaseline
ScenarioBoundary
ScenarioAssertion
TurnDelta
SkillApplication
```

Tables:

- `stage_runs`
- `llm_exchanges`
- `task_baselines`
- `scenario_boundaries`
- `scenario_assertions`
- `turn_deltas`
- `skill_applications`

### Reduction and graph persistence

```text
DeduplicationDecision
GraphNode
GraphEdge
GraphAppendEvent
```

Tables:

- `deduplication_decisions`
- `graph_nodes`
- `graph_edges`
- `graph_append_events`

## 8. Turn extraction contract

The runtime contract is implemented in:

- `src/skillgraph/contracts.py`
- `schemas/turn-delta.v1.schema.json`

The portable schema is JSON Schema Draft 2020-12. The custom runtime validator additionally checks
cross-record conditions that JSON Schema cannot express.

### 8.1 Required output

```json
{
  "schema_version": "skillgraph.turn-delta.v1",
  "trajectory_id": "copy from input",
  "turn_id": "copy from input",
  "pre_boundary_id": "copy from input",
  "no_substantive_transition": false,
  "assertion_operations": [],
  "skill_applications": [],
  "open_hypotheses": [],
  "ambiguities": []
}
```

Every new assertion includes:

```text
local_id
subject.type
subject.ref
predicate
object
object_type
modality
confidence
evidence_ids[]
rationale
```

Every skill application includes:

```text
local_id
description
kind
pre_assertion_ids[]
post_assertion_refs[]
evidence_ids[]
outcome_status
confidence
```

Skill kinds:

```text
inspection, diagnosis, construction, mutation, repair,
execution, validation, recovery, reporting, other
```

Outcome states:

```text
supported, partially_supported, attempted_but_unconfirmed,
failed, ambiguous
```

### 8.2 Runtime validation

The parser enforces:

- exactly one JSON object;
- no Markdown fences, commentary, or trailing text;
- no duplicate JSON keys;
- no missing or additional object fields;
- exact schema, trajectory, turn, and boundary identities;
- confidence values in `[0, 1]`;
- valid subject, modality, skill-kind, and outcome enums;
- unique local IDs;
- evidence IDs from the supplied allow-list;
- current-turn evidence on every newly asserted fact and skill;
- predecessor assertions must be active at the prior boundary;
- skill preconditions must be active at the prior boundary;
- skill postconditions must refer to assertions created in the same delta;
- substantive transitions must create at least one assertion operation;
- no-substantive transitions must contain no assertions or skills.

One repair attempt is permitted for a structurally or referentially invalid model response. The
failed response and validation error are stored in `llm_exchanges`. After the repair attempt, the run
fails rather than accepting malformed output.

## 9. Prompt design

The current prompts are in `src/skillgraph/prompts.py`:

- `TURN_EXTRACTION_SYSTEM`
- `TURN_EXTRACTION_USER`
- `TURN_REPAIR_SYSTEM`
- `TURN_REPAIR_USER`

The extraction prompt is deliberately local and forbids:

- future-turn or other-trajectory evidence;
- hidden state inference;
- equating command issuance with success;
- treating reasoning as proof;
- treating completion as a skill;
- creating global/canonical concepts;
- using unknown IDs;
- returning prose outside the JSON object.

Keep prompts narrow. Do not replace the current architecture with one giant “infer a graph” prompt.

## 10. Duplicate reduction

Duplicate reduction is an explicit stage after local extraction.

The current MVP signature is deliberately conservative:

```text
skill kind + normalized skill description
```

The stage compares a new application with:

- applications already seen earlier in the same extraction run;
- validated/canonical applications from prior runs in the database.

Decisions are:

- `keep`
- `exact_duplicate`

Duplicate applications are marked `duplicate` and linked through `DeduplicationDecision`. They are
not deleted. Retained applications are marked `canonical` for graph append.

This is literal duplicate reduction, not full semantic canonicalization. Future work should add
candidate retrieval and carefully constrained decisions such as:

```text
same_concept
narrower_than
broader_than
alternative_realization
related_but_distinct
insufficient_evidence
```

Embedding similarity or command similarity alone must never mutate the graph.

## 11. Graph append and reuse across runs

Graph append is a dedicated deterministic stage. The extraction LLM never directly writes graph
nodes or edges.

Only a completed deduplication run can be appended. The append is transactional and emits a
`GraphAppendEvent` containing:

```text
source deduplication run
graph version before
graph version after
created node IDs
created edge IDs
```

Replaying the same deduplication run is idempotent.

For every retained application, the MVP creates:

```text
ScenarioBoundary --enables--> SkillApplication --produces--> ScenarioBoundary
                                      |
                                      +--realizes--> SkillConcept
```

Skill concept IDs are stable hashes of the current exact signature. Consequently, later graph
appends reuse an existing exact concept rather than create a duplicate node.

The database is used during future runs. It is not merely final output:

```text
new trajectory
  -> store raw evidence
  -> independently extract local turn deltas
  -> validate against local evidence
  -> compare validated applications with persisted applications/concepts
  -> append versioned graph changes
```

Existing graph concepts may inform aggregation candidates, but must not force local extraction into
an existing concept. This prevents self-reinforcing ontology errors.

## 12. Current CLI

Set up an OpenAI-compatible endpoint:

```bash
export SKILLGRAPH_API_KEY='...'
export SKILLGRAPH_BASE_URL='https://provider.example/v1'
export SKILLGRAPH_MODEL='model-name'
```

Ingest trajectories:

```bash
skillgraph --db data/skillgraph.sqlite ingest /path/to/tasks
```

Run the complete MVP for one trajectory:

```bash
skillgraph --db data/skillgraph.sqlite run TRAJECTORY_ID
```

Run stages separately:

```bash
skillgraph --db data/skillgraph.sqlite extract TRAJECTORY_ID
skillgraph --db data/skillgraph.sqlite deduplicate TRAJECTORY_ID --extraction-run RUN_ID
skillgraph --db data/skillgraph.sqlite append DEDUPLICATION_RUN_ID
```

Inspect results:

```bash
skillgraph --db data/skillgraph.sqlite summary
skillgraph --db data/skillgraph.sqlite export RUN_ID --out output/run.json
```

`--limit N` on `extract` or `run` restricts agent turns during prompt development.

## 13. Code map

| File | Responsibility |
|---|---|
| `src/skillgraph/ingest.py` | Discover and idempotently ingest `trajectory.json` files |
| `src/skillgraph/db.py` | SQLite schema, transactions, row helpers, run status |
| `src/skillgraph/contracts.py` | Strict turn-delta structure and referential validation |
| `src/skillgraph/prompts.py` | Per-turn extraction and repair prompts |
| `src/skillgraph/llm.py` | OpenAI-compatible client and strict JSON parsing entry point |
| `src/skillgraph/pipeline.py` | Frontier extraction, persistence, deduplication, graph append |
| `src/skillgraph/cli.py` | Command-line orchestration |
| `src/skillgraph/util.py` | Canonical JSON, hashing, labels, strict JSON decode |
| `schemas/turn-delta.v1.schema.json` | Portable JSON Schema contract |
| `tests/test_pipeline.py` | Incremental pipeline and parser tests |
| `tests/fixtures/trajectory.json` | Small Harbor-projection fixture |
| `docs/mvp-design.md` | Compact current design |

## 14. Verification status

Current verification command:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

The current test suite checks:

- a substantive turn produces a persisted delta, assertion, and skill application;
- completion bookkeeping advances the boundary without an LLM call;
- current turn extraction begins from the prior materialized frontier;
- exact duplicate reduction across later runs;
- transactional graph append;
- idempotent graph append replay;
- graph concept reuse through stable signatures;
- rejection of unknown evidence and additional output fields;
- rejection of fenced JSON and duplicate keys;
- idempotent trajectory ingestion.

At handover, all tests passed, the JSON Schema parsed successfully, and Python compilation passed.

## 15. Known MVP limitations

### 15.1 No independent evidence-review model

The custom validator enforces structure and references, but does not independently determine whether
an observed terminal excerpt truly supports the model's semantic interpretation. A later evidence
auditor could classify claims as:

```text
supported
partially_supported
unsupported
contradicted
not_observable
```

Avoid simply asking the same prompt/model to approve its own output without measuring value.

### 15.2 Conservative exact deduplication only

Semantically equivalent descriptions with different wording remain separate. This is intentional for
the MVP. Do not add broad clustering without provenance-preserving decisions and evaluation.

### 15.3 No global scenario concepts

The graph contains concrete `scenario_boundary` nodes. It does not yet aggregate them into reusable
scenario concepts.

### 15.4 No multi-turn episode composition

Recent skills are supplied to subsequent turns, but local turn applications are not yet composed into
larger episode-level applications. A future reconciler should operate on compact validated deltas,
not full raw trajectories by default.

### 15.5 Open hypotheses are lightweight

The output currently carries an array of open-hypothesis strings rather than typed hypothesis
operations with explicit create/resolve/contradict semantics.

### 15.6 No embeddings or vector index

There is no semantic retrieval implementation. When added, embeddings should retrieve candidates;
they must not be the canonical ontology or sole merge criterion.

### 15.7 SQLite only

SQLite is appropriate for the research MVP. The logical model is graph-shaped, so a property graph,
RDF store, or vector index can be built as a projection later. Avoid premature storage migration.

### 15.8 No failed-trial evaluation yet

The examined corpus is mostly successful. The ontology and extraction evaluation must eventually
cover failed trajectories, partial completion, irrecoverable blocks, and aborted attempts.

## 16. Recommended development roadmap

### Priority 1: run a real sampled extraction and inspect outputs

Use a small, varied sample from the provided pack:

- straightforward implementation task;
- data-cleaning pipeline;
- Git state-maintenance task;
- service/deployment task;
- long recovery trajectory such as PostgreSQL replication;
- trajectory containing parse retries and repeated completion.

Inspect:

- assertion specificity;
- whether the prior frontier is actually useful;
- unsupported success claims;
- one-turn over-composition or fragmentation;
- skill descriptions that are too task-specific or too abstract;
- frontier growth and stale assertion accumulation.

Do this before introducing embeddings or a graph database.

### Priority 2: add an evaluation harness

Create a small manually annotated gold set at several granularities. Measure:

- valid-output rate;
- repair rate;
- evidence-reference validity;
- unsupported-claim rate;
- bookkeeping false positives/negatives;
- skill boundary agreement;
- pre/post state agreement;
- exact duplicate precision;
- stability across prompt/model versions.

Store annotations and evaluator decisions with trajectory/turn IDs.

### Priority 3: strengthen evidence grounding

Consider exact character spans or structured terminal-output references rather than only whole
observation IDs. Add deterministic checks that distinguish:

- command evidence;
- terminal-output evidence;
- task requirement evidence;
- prior assertion references;
- verifier evidence.

Do not let prior assertions alone establish a newly observed postcondition.

### Priority 4: typed hypothesis lifecycle

Replace plain strings with:

```text
OpenHypothesis
  id
  description
  created_at_boundary
  status: open | supported | contradicted | resolved | abandoned
  evidence_ids
```

The current turn should explicitly create, retain, or resolve hypotheses.

### Priority 5: multi-turn episode composition

Add a later stage that sees ordered validated turn deltas and proposes larger procedures such as:

```text
diagnose capability failure
  + select fallback
  + implement fallback
  + validate fallback
  = recover the objective through an alternative execution path
```

Persist composition relations rather than replacing local applications.

### Priority 6: semantic candidate retrieval and canonicalization

Add candidate retrieval over persisted concepts using a combination of:

- structured pre/post predicates;
- skill kind;
- normalized labels;
- task/domain metadata;
- embeddings of descriptions;
- graph neighborhood.

Then run a constrained resolver that chooses among:

```text
same_concept
narrower_than
broader_than
alternative_realization
related_but_distinct
insufficient_evidence
```

Persist every aggregation decision and its input candidate set. Prefer keeping concepts separate when
evidence is weak.

### Priority 7: scenario-concept induction

Once local assertions are stable, explore reusable scenario concepts such as:

```text
implementation exists but behavior is unvalidated
runtime required by intended procedure is unavailable
failure observed but cause not localized
configuration defect localized and repairable
artifact exists and satisfies output contract
```

Scenario concepts should be structured patterns over assertions, not merely embedded prose labels.

### Priority 8: retrieval and downstream experiments

Evaluate graph usefulness for:

- retrieving prior relevant procedures;
- trajectory filtering for SFT;
- curriculum ordering;
- coverage and bottleneck analysis;
- path-based task synthesis.

Downstream use cases should eventually determine the useful abstraction level.

## 17. Decisions intentionally still open

Do not silently lock these down without experiments:

- exact skill granularity;
- whether and when skills span multiple turns;
- scenario concept representation;
- whether scenario concepts and skills are graph nodes or some are edge labels;
- semantic canonicalization method;
- embeddings and model choices;
- ontology depth and controlled vocabulary;
- database/storage migration;
- confidence thresholds;
- quality SLAs;
- human-review policy;
- treatment of exploratory, redundant, failed, and recovery actions;
- handling of successful versus failed trials;
- which downstream use case should optimize the ontology.

## 18. Engineering invariants

Future work should preserve these invariants:

1. Raw trajectory evidence is immutable and remains auditable.
2. Local extraction is performed one current turn at a time.
3. The next turn receives persisted prior semantic state, not an unbounded raw history.
4. Every semantic assertion and skill application has provenance.
5. `observed`, `inferred`, `goal_required`, and `unknown` remain distinct.
6. Model output is untrusted until strict structural and referential validation passes.
7. Trial-level success never automatically validates every local transition.
8. Duplicate reduction and semantic aggregation do not delete local applications.
9. Existing graph concepts inform candidate retrieval, not local evidence extraction.
10. Graph mutation occurs only through a deterministic transactional append stage.
11. Graph updates and ontology revisions remain versioned and auditable.
12. Uncertainty and competing interpretations are preserved rather than silently discarded.

## 19. Immediate Cursor starting point

Before editing code:

1. Read this file, `README.md`, and `docs/mvp-design.md`.
2. Read `contracts.py`, `prompts.py`, `pipeline.py`, and `db.py` in that order.
3. Run the test suite.
4. Ingest one or two sample trajectories into a temporary database.
5. Inspect the generated turn inputs, model exchanges, assertions, boundaries, and skill applications.
6. Make one focused change at a time and add a test for every contract or persistence change.

The best next contribution is not a new database or broad ontology. It is a small real-data extraction
study that shows where the current per-turn assertions and skill applications are accurate, weak,
overly specific, or insufficiently grounded.
