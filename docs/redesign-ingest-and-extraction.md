# SkillGraph redesign: ingest and extraction

This document is the active design record for Stage A (ingest) and Stage B (per-turn
scenario → skill extraction). It supersedes the one-prompt `TurnDelta` MVP described in
`HANDOVER.md` and `docs/mvp-design.md` for the path forward.

Reference paper: [Toward Scalable Terminal Task Synthesis via Skill Graphs](https://arxiv.org/abs/2604.25727)
(SkillSynth, arXiv:2604.25727). Reference corpus:
`exports/suf100-terminus2-glm51-3e74d4f9-raw-harbor-tb2-v2`.

## 1. Shared abstraction with SkillSynth

SkillSynth models an execution trajectory as an interleaved sequence of scenarios and skills:

```text
ξ = (σ0, κ1, σ1, κ2, …, κL, σL)
κt : σ_{t-1} → σt
```

A scenario \(\sigma\) is a decision-relevant semantic state. A skill \(\kappa\) is a transition
that moves the agent from a precondition scenario to a postcondition scenario.

SkillGraph keeps this abstraction. The direction of work is inverted.

| | SkillSynth | SkillGraph |
|---|---|---|
| Primary input | Human/repo skill specs (markdown, code, examples) | Executed Harbor trial trajectories |
| Graph build | skill → infer pre/post → align → sample paths → synthesize tasks | turns → observe \(\sigma,\kappa\) → later graph |
| Scenario inference | From skill text alone | From turn evidence (commands, observation, task) |
| Skill meaning | Authored reusable workflow | Inferred local transition grounded in a turn |

SkillSynth’s evaluation appendix dumps a whole trajectory into one “Trajectory Analysis” prompt.
SkillGraph rejects that for production extraction: work is **per turn**, and **scenarios are
built before skills**.

## 2. Why the previous MVP was wrong for v1

The superseded MVP asked one model call to emit assertion operations, skill applications,
hypotheses, and evidence-ID bookkeeping in a single `TurnDelta`. That over-coupled concerns:

- Scenario was modeled as a soup of micro-assertions rather than a SkillSynth-style semantic state.
- Dedup and graph append were wired before per-turn \(\sigma/\kappa\) quality was validated.
- Ingest only read `trajectory.json` and ignored reward/verifier siblings.

v1 resets to: normalize trials thoroughly, then extract with two LLM calls per substantive turn.
Deduplication and graph construction come later.

## 3. Harbor export field map

Schema: `harbor-tb2-v2-projection`. Agent: `terminus-2`.

### Trial directory

```text
trajectory.json              # primary step ledger (required)
metrics.json                 # reward, token counts, trial_id
execution_result.json        # state, reward, trial metadata
verifier/output.json         # passed / checks
verifier_output.json         # exported verifier wrapper
terminal_transcript.jsonl    # turn-indexed terminal (optional for Stage A)
loom_trajectory.jsonl        # typed event spine (optional for Stage A)
```

### User step (once) → `UserTurn`

- `message` contains agent instructions, **Task Description**, and **Current terminal state**.
- Stage A parses into `UserPrompt`:
  - `preamble` — text before `Task Description:`
  - `initial_terminal` — after `Current terminal state:`
  - `task_instruction` — **prefer** `task_bundles/.../instruction.md`; else Task Description slice
- Also keeps `step_id`, `prompt_id`, `is_initial_prompt`.

### Agent step (multi-turn)

| Field | Role |
|---|---|
| `analysis` | State analysis (prefer over `message`) |
| `plan` | Intended next procedure |
| `reasoning_content` | Model reasoning; interpretive, not proof |
| `message` | Usually `"Analysis: …\nPlan: …"`; redundant with structured fields |
| `tool_calls[]` | `bash_command` and/or `mark_task_complete` |
| `observation` | Terminal output after tools (may aggregate; may include parse warnings) |
| `observation_metadata` | Completeness / capture source |
| `completion_state` | `continue` / `complete` |
| `parse_state` | Do not trust alone (often always `ok`) |
| `turn_id`, `gateway_request_id` | Join keys |

Trial-level reward (`metrics.reward`, verifier `passed`) is **not** per-turn success. One bash
call may contain a large heredoc; one Harbor turn is not necessarily one atomic skill.

## 4. Stage A — Ingestion (implemented)

Goal: deterministic, lossless-enough normalize → dataclasses → SQLite. No LLM.

```text
TrialDirectory
  -> load_trajectory
  -> AgentTrajectory (ordered UserTurn + AgentTurn[], reward, verifier)
  -> SQLite agent_trajectories + trajectory_turns
```

Modules: `skillgraph.models.*`, `skillgraph.ingest.{discover,kind,load}`, `skillgraph.db`,
`skillgraph.cli`. Superseded TurnDelta code is quarantined in `skillgraph.legacy`.
E2E coverage: `tests/test_e2e_stage_a.py` (three real suf100 trials when the export is local).

### Model (durable dataclasses)

```text
UserPrompt        preamble, task_instruction, initial_terminal, instruction_source
UserTurn          index, step_id, prompt_id, is_initial_prompt, prompt
AgentMessage      analysis, plan, reasoning
Observation       terminal_output, completeness?, capture_source?
ToolCall          name, command   # command = Harbor keystrokes for bash_command
AgentTurn         index, turn_id, kind, message, observation, tool_calls, completion_state?
VerifierResult    passed, reward, checks[]
AgentTrajectory   trial/task metadata, reward, verifier,
                  turns: ordered (UserTurn | AgentTurn)[]
```

Convenience on `AgentTrajectory`: `user_turn`, `agent_turns`, and proxies
`task_instruction` / `initial_terminal` from the user prompt.

`task_instruction` prefers task-bundle `instruction.md` (via `agent_runs` →
`task_bundles` path rewrite, or a local `instruction.md` next to the trial).
Falls back to the trajectory Task Description when the file is absent.
`instruction_source` records which was used (`instruction.md` | `trajectory`).

JSON export (`to_dict`) is optional and is not the source of truth.


### Deterministic turn kind

- `bookkeeping`: no `bash_command` and (parse-retry observation / only `mark_task_complete` /
  complete with no tools)
- `empty`: no tools and blank observation
- else `substantive`

Bookkeeping and empty turns are stored but skipped by Stage B LLM extraction. The scenario
chain copies \(\sigma\) forward across them.

## 5. Stage B — Extraction (implemented)

Evidence windows follow Harbor/Terminus timing: at step N, `analysis`/`plan`/`reasoning`
are written **before** tools. For \(\sigma_1\) there is no prior result terminal — only
`task_instruction` + `analysis`. For later \(\sigma_N\), the terminal the agent is
reacting to is step N−1’s result. Step N’s result observation is used for skill
(and final closeout), not for \(\sigma_N\).

Path shape (local extract only; global catalog is Stage C):

```text
σ1 --κ_local_1--> σ2 --κ_local_2--> … --> σ_final
```

Normative observation/skill *style* examples:
[`src/skillgraph/local_scenario_example.md`](../src/skillgraph/local_scenario_example.md).

### Module map

```text
src/skillgraph/extract/
  models.py      # Scenario v2, SkillExtraction (local-skill.v1), TurnExtraction, …
  contracts.py   # skillgraph.scenario.v2 / skillgraph.local-skill.v1 validators
  prompts.py     # first-scenario / scenario / final-scenario / local-skill (+ repair)
  pipeline.py    # extract_trajectory(db, llm, trial_id, *, limit=None)
db.py            # extraction_runs, llm_exchanges, turn_extractions (+ post_scenario_json)
cli.py           # extract TRIAL_ID [--limit N] ; show-extraction RUN_ID
```

### Scenario call → \(\sigma_N\) (`skillgraph.scenario.v2`)

Two prompt paths:

| Step | Item key | Primary inputs | Prior terminal? |
|------|----------|----------------|-----------------|
| First substantive (\(\sigma_1\)) | `first_scenario:N` | `task_instruction` + `analysis_N` | **No** — not sent |
| Later substantive | `scenario:N` | `analysis_N` + `terminal_before` (prior step result) | Yes |
| Closeout \(\sigma_{final}\) | `final_scenario:N` | `pre_scenario` + `result_terminal` | Result of last step |

Secondary on all: `plan` / `reasoning` (intent only, never proof of outcomes).

Output:

```text
{ summary, observations[{probe, result, support}], artifacts?, blockers? }
```

`support` is `observed` | `inferred` | `unknown`. Style = table-like probe→result cells.
On \(\sigma_1\), `inferred` is the default because there is no prior command output.

### Local skill call → \(\kappa_N\) (`skillgraph.local-skill.v1`)

Deferred until \(\sigma_{N+1}\) or \(\sigma_{final}\). Primary: frozen pre/post, `plan_N`,
`reasoning_N`, result `observation_N`. Secondary: `tool_calls`.

Output when present:

```text
{ local_description, action_verb, target_system, resource, kind, outcome, catalog_hint? }
```

`local_description` is use-case specific; facets mirror the example table columns.
`catalog_hint` is optional and non-authoritative (Stage C owns global skill names).

### Final scenario (closeout extreme)

When the next agent turn is missing, bookkeeping, or empty: Final-scenario LLM builds
\(\sigma_{final}\) from `pre_scenario` + result terminal, then local Skill runs for the
pending edge. Bookkeeping/empty turns themselves do not call LLMs.

### Sequence

```text
pending = None
for each agent turn:
  if bookkeeping/empty:
    if pending: σ_final = FinalScenarioLLM(...); κ = LocalSkillLLM(pending → σ_final)
    persist skip row; continue
  σ_N = ScenarioLLM(first|middle)   # scenario.v2
  persist turn with scenario=σ_N
  if pending: κ = LocalSkillLLM(pending.σ → σ_N)
  pending = (turn_N, σ_N)
if pending: closeout as above
```

## 6. Later stages (modular)

| Stage | Doc | Scope |
|-------|-----|--------|
| **C** | [stage-c-graph-foundation.md](stage-c-graph-foundation.md) | Edge projection + ≤15w labels (`stage-c` CLI; no embed) |
| **D** | [stage-d-embed-cluster.md](stage-d-embed-cluster.md), [stage-d-clustering.md](stage-d-clustering.md), [lux-embed.md](lux-embed.md) | D1 Harrier; D2 HAC (+ optional --coarse) |
| **E** | (recorded inside Stage D doc) | Majority bridges, facet buckets, global κ\*, per-seed graphs |

Also deferred: path sampling / task synthesis; closed verb ontology inside Stage B prompts;
heavy evidence-ID contracts from the old MVP; failed-trial evaluation corpus.

## 7. Engineering invariants (still binding)

1. Raw trajectory evidence remains auditable.
2. Local extraction is one current turn at a time.
3. Next turn receives persisted prior semantic state, not unbounded raw history.
4. Trial-level success never automatically validates every local transition.
5. Model output is untrusted until structural validation passes.
6. Existing graph concepts must not force local extraction (when graph exists later).
