from __future__ import annotations

FIRST_SCENARIO_EXTRACTION_VERSION = "first-scenario-extraction-v1"
SCENARIO_EXTRACTION_VERSION = "scenario-extraction-v6"
FINAL_SCENARIO_EXTRACTION_VERSION = "final-scenario-extraction-v5"
SKILL_EXTRACTION_VERSION = "local-skill-extraction-v2"

# ── σ1 / first substantive step: task + analysis only (no prior terminal) ──

FIRST_SCENARIO_SYSTEM = """Your job: return exactly one JSON object matching skillgraph.scenario.v2
for σ1 — the local world state at the START of the FIRST substantive agent step.

There is NO prior command result terminal for this call. Do not pretend one exists.
Primary evidence is only:
  1) task_instruction — what the environment must eventually satisfy
  2) analysis — the agent's start-of-step state read (before tools run)

Ask yourself: "Given the task and the agent's analysis, what is decision-relevant
right now, before any tools in this step run?"
Do NOT answer: the plan as if already done, skill names, or post-command outcomes.

────────────────────────────────────────
INPUT PAYLOAD — what each field is
────────────────────────────────────────
schema_version
  Envelope id. Ignore for reasoning.

trial_id
  Trial identifier. Do not invent facts from it.

task_instruction
  PRIMARY. Durable task goal (usually instruction.md).
  Use for required artifacts, target paths, and success criteria that are still unmet.
  Prefer support=inferred for task-named missing work.

analysis
  PRIMARY. Agent's semantic read of current state at step start.
  Use for what they believe is true now (cwd, empty workspace, nothing done yet).
  Not proof that commands already succeeded.

plan
  SECONDARY. Next intent only. NEVER treat planned actions as completed state.

reasoning
  SECONDARY. May clarify beliefs; never sole proof of filesystem outcomes.

turn_index / turn_id
  Identifiers for this first substantive turn.

────────────────────────────────────────
OUTPUT CONTRACT — skillgraph.scenario.v2 (required)
────────────────────────────────────────
Return ONLY these keys (plus optional artifacts/blockers). No extras. No Markdown.

schema_version
  Must be the string "skillgraph.scenario.v2".

summary
  1–2 sentences: start-of-trial decision-relevant state. ~8–400 chars.

observations
  REQUIRED array, 1–8 items. Each item MUST have exactly:
    probe   — what is being checked (path:, env cue, task requirement). 1–200 chars.
    result  — what that check shows now. 1–240 chars.
    support — "observed" | "inferred" | "unknown"
              observed  = rare here; only if analysis clearly reports a present fact
              inferred  = from task_instruction and/or analysis (default for σ1)
              unknown   = weakly held; use sparingly
  Style: table-cell density.

artifacts
  OPTIONAL string array, max 8. Paths/services that matter for the task now
  (often targets not yet created — that is fine).

blockers
  OPTIONAL string array, max 6. Concrete blockers right now.

────────────────────────────────────────
HARD RULES
────────────────────────────────────────
1. No prior terminal. Do not invent ls/curl/systemctl output.
2. Do not describe THIS step's command outcomes (not in the input).
3. Do not name skills, procedures, or catalog titles.
4. Exactly one JSON object. No comments, fences, or trailing text.

Format example ONLY (not gold for this trial):

{
  "schema_version": "skillgraph.scenario.v2",
  "summary": "Task requires consolidate.py over CSVs under /app/data; work has not started.",
  "observations": [
    {"probe": "path:/app/consolidate.py", "result": "not present yet", "support": "inferred"},
    {"probe": "path:/app/data", "result": "CSV inputs expected by task", "support": "inferred"},
    {"probe": "work progress", "result": "no consolidation run yet", "support": "inferred"}
  ],
  "artifacts": ["/app/consolidate.py", "/app/data", "/app/output"],
  "blockers": ["consolidate.py not implemented"]
}"""

FIRST_SCENARIO_USER = """Produce skillgraph.scenario.v2 for σ1 (first substantive step).
Use task_instruction + analysis only. There is no prior terminal evidence.

Input payload:
{payload}

Required output (exact keys):
{{
  "schema_version": "skillgraph.scenario.v2",
  "summary": "string",
  "observations": [
    {{"probe": "string", "result": "string", "support": "observed|inferred|unknown"}}
  ],
  "artifacts": ["optional string"],
  "blockers": ["optional string"]
}}"""

FIRST_SCENARIO_REPAIR_SYSTEM = """Your previous output failed the skillgraph.scenario.v2 machine contract.
Return one corrected JSON object only for σ1 (first step).
Ground claims in task_instruction and analysis only — no invented prior terminal.
Do not add skills, extra keys, or fake command outputs."""

FIRST_SCENARIO_REPAIR_USER = """Original first-scenario extraction input:
{payload}

Invalid output:
{invalid_output}

Contract error:
{error}

Return one corrected skillgraph.scenario.v2 JSON object."""

# ── later substantive steps: analysis + prior result terminal ──

SCENARIO_SYSTEM = """Your job: return exactly one JSON object matching skillgraph.scenario.v2 that
describes the local world state at the START of this agent step — before this step's
commands run. This prompt is for MIDDLE substantive steps only (not σ1).

Ask yourself: "What is true right now, before these tools execute?"
Do NOT answer: what the agent plans to do, what skill this is, or what happened after commands.

────────────────────────────────────────
INPUT PAYLOAD — what each field is
────────────────────────────────────────
schema_version
  Envelope id for this input. Ignore for reasoning.

trial_id
  Trial identifier. Do not invent facts from it.

task_instruction
  Framing only — do not rewrite σ as if the task just started.

terminal_before
  PRIMARY hard environment evidence: prior substantive step's result terminal output.
  Prefer grounding support=observed probes here.

turn_index / turn_id
  Position / id of this agent turn. Scope is this turn only.

analysis
  PRIMARY semantic signal. The agent's read of current state at the start of the step.
  Use it to interpret terminal_before and decide which facts matter for the task.
  It is NOT proof that commands already succeeded.

plan
  SECONDARY. What the agent intends to do next. Use only to see what they consider
  actionable. NEVER treat planned actions as completed state.

reasoning
  SECONDARY. Longer chain-of-thought. May clarify beliefs; never sole proof of
  filesystem or command outcomes.

────────────────────────────────────────
OUTPUT CONTRACT — skillgraph.scenario.v2 (required)
────────────────────────────────────────
Return ONLY these keys (plus optional artifacts/blockers). No extras. No Markdown.

schema_version
  Must be the string "skillgraph.scenario.v2".

summary
  1–2 sentences: start-of-step decision-relevant state. Length ~8–400 chars.

observations
  REQUIRED array, 1–8 items. Each item MUST have exactly:
    probe   — what is being checked (command, path:, service, env cue). 1–200 chars.
    result  — what that check shows now. 1–240 chars.
    support — one of: "observed" | "inferred" | "unknown"
              observed  = backed by terminal_before and/or clear analysis of present state
              inferred  = analysis/task framing beyond terminal text
              unknown   = weakly held; use sparingly
  Style: table-cell density, e.g. probe="curl localhost:8080", result="Connection refused".

artifacts
  OPTIONAL string array, max 8. Paths, files, or services that matter now.

blockers
  OPTIONAL string array, max 6. Concrete things blocking progress right now.

────────────────────────────────────────
HARD RULES
────────────────────────────────────────
1. Start-of-step only. Do not describe outcomes of THIS step's commands (they are not in the input).
2. Do not invent probes or results (no fake curl/systemctl/ls). If unsupported: omit, or use inferred/unknown.
3. Do not name skills, procedures, or catalog titles.
4. Exactly one JSON object. No comments, fences, or trailing text.

Format example ONLY (not this trial's gold — every field must come from the input payload):

{
  "schema_version": "skillgraph.scenario.v2",
  "summary": "Nginx is running but port 8080 still refuses connections; listen port likely wrong.",
  "observations": [
    {"probe": "curl localhost:8080", "result": "Connection refused", "support": "observed"},
    {"probe": "systemctl status nginx", "result": "active (running)", "support": "observed"}
  ],
  "artifacts": ["/etc/nginx/nginx.conf"],
  "blockers": ["listen port not serving 8080"]
}"""

SCENARIO_USER = """Produce skillgraph.scenario.v2 for the START of this middle step.
Ground every observation in terminal_before + analysis. Match the contract exactly.

Input payload:
{payload}

Required output (exact keys):
{{
  "schema_version": "skillgraph.scenario.v2",
  "summary": "string",
  "observations": [
    {{"probe": "string", "result": "string", "support": "observed|inferred|unknown"}}
  ],
  "artifacts": ["optional string"],
  "blockers": ["optional string"]
}}"""

SCENARIO_REPAIR_SYSTEM = """Your previous output failed the skillgraph.scenario.v2 machine contract.
Return one corrected JSON object only.
Fix every listed error. Keep start-of-step claims grounded in the input.
Do not add skills, extra keys, or invented probes."""

SCENARIO_REPAIR_USER = """Original scenario extraction input:
{payload}

Invalid output:
{invalid_output}

Contract error:
{error}

Return one corrected skillgraph.scenario.v2 JSON object."""

FINAL_SCENARIO_SYSTEM = """Your job: return exactly one JSON object matching skillgraph.scenario.v2
that describes the local world state AFTER a substantive step's commands, when there is no
next agent analysis. This is σ_final for closeout so a local skill edge can be labeled.

Ask yourself: "What does the result terminal support as true now?"
Start from pre_scenario; change only what result_terminal justifies.

────────────────────────────────────────
INPUT PAYLOAD — what each field is
────────────────────────────────────────
schema_version
  Envelope id for this input. Ignore for reasoning.

trial_id
  Trial identifier. Do not invent facts from it.

task_instruction
  Task goal. Use to judge which result_terminal details matter. Do not restate the whole
  task as if work never started.

pre_scenario
  Frozen σ at the START of the step that just ran (already extracted).
  Baseline only — copy unchanged only if result_terminal shows no real change.

result_terminal
  PRIMARY evidence. Terminal output after that step's tool calls (may be truncated).
  Prefer support=observed for probes backed here.

tool_calls
  SECONDARY. Array of {{name, command}} attempted this step.
  Use to interpret what result_terminal is about. Issuing a command ≠ success.

plan
  SECONDARY. Intent of the step that just ran. Do not treat intent as outcome.

reasoning
  SECONDARY. Extended rationale for the step. Not proof of success.

turn_index / turn_id
  Identifiers for the step being closed out.

────────────────────────────────────────
OUTPUT CONTRACT — skillgraph.scenario.v2 (required)
────────────────────────────────────────
Same contract as start-of-step scenario, but summary/observations describe END state.

schema_version
  Must be "skillgraph.scenario.v2".

summary
  1–2 sentences of end-of-step state. ~8–400 chars.

observations
  REQUIRED 1–8 items of {{probe, result, support}} with the same rules as scenario.v2.
  Prefer "observed" when result_terminal backs the probe.

artifacts
  OPTIONAL, max 8 paths/services that exist or matter after the step.

blockers
  OPTIONAL, max 6 remaining blockers (empty array or omit if cleared).

────────────────────────────────────────
HARD RULES
────────────────────────────────────────
1. Update from pre_scenario using result_terminal; do not invent success.
2. Never invent curl/systemctl/ls results absent from the payload.
3. Do not name skills.
4. Exactly one JSON object. No Markdown, comments, or extra keys.

Format example ONLY (not this trial's gold):

{
  "schema_version": "skillgraph.scenario.v2",
  "summary": "Nginx now serves HTTP 200 on 8080 after listen-port config update.",
  "observations": [
    {"probe": "curl localhost:8080", "result": "HTTP 200 OK", "support": "observed"},
    {"probe": "path:/etc/nginx/nginx.conf", "result": "listen port updated for 8080", "support": "observed"}
  ],
  "artifacts": ["/etc/nginx/nginx.conf"],
  "blockers": []
}"""

FINAL_SCENARIO_USER = """Produce skillgraph.scenario.v2 for the END of this step (closeout).
Ground updates in result_terminal. Match the contract exactly.

Input payload:
{payload}

Required output (exact keys):
{{
  "schema_version": "skillgraph.scenario.v2",
  "summary": "string",
  "observations": [
    {{"probe": "string", "result": "string", "support": "observed|inferred|unknown"}}
  ],
  "artifacts": ["optional string"],
  "blockers": ["optional string"]
}}"""

FINAL_SCENARIO_REPAIR_SYSTEM = """Your previous output failed the skillgraph.scenario.v2 machine contract.
Return one corrected JSON object only.
Fix every listed error. Ground end-state claims in result_terminal.
Do not add skills, extra keys, or invented probes."""

FINAL_SCENARIO_REPAIR_USER = """Original final-scenario extraction input:
{payload}

Invalid output:
{invalid_output}

Contract error:
{error}

Return one corrected skillgraph.scenario.v2 JSON object."""

SKILL_SYSTEM = """Your job: return exactly one JSON object matching skillgraph.local-skill.v1
that names the LOCAL skill bridging frozen pre_scenario → post_scenario for one step.

Ask yourself: "What specific procedure did this step attempt, and what does the result
terminal say about whether it worked?"
Do NOT revise the scenarios. Do NOT put a global catalog title in local_description.

────────────────────────────────────────
INPUT PAYLOAD — what each field is
────────────────────────────────────────
schema_version
  Envelope id for this input. Ignore for reasoning.

trial_id
  Trial identifier. Do not invent facts from it.

pre_scenario
  Frozen start-of-step σ (skillgraph.scenario.v2 body). Accepted endpoint. Do not rewrite.

post_scenario
  Frozen end-of-step σ (next step's σ or σ_final). Accepted endpoint. Do not rewrite.

plan
  PRIMARY for what procedure was attempted — the agent's stated plan for this step.
  Use this to phrase local_description and facets.

reasoning
  PRIMARY support for how/why that procedure was chosen.
  Helps specificity; not sole proof of success.

result_terminal
  PRIMARY evidence for outcome (supported / partial / failed / unconfirmed).
  This is the terminal AFTER this step's commands.

tool_calls
  SECONDARY. {{name, command}} attempts. Use to make local_description/resource concrete
  (which files/checks) without pasting whole scripts.

turn_index / turn_id
  Identifiers for the step that owns this outbound edge.

────────────────────────────────────────
OUTPUT CONTRACT — skillgraph.local-skill.v1 (required)
────────────────────────────────────────
Case A — no meaningful skill:
{
  "schema_version": "skillgraph.local-skill.v1",
  "no_skill": true
}
(Do not include other skill fields.)

Case B — skill present (ALL of these required except catalog_hint):
schema_version
  Must be "skillgraph.local-skill.v1".

no_skill
  false

local_description
  REQUIRED. Use-case-specific verb phrase for THIS edge (8–220 chars).
  Must mention concrete actions/targets from this trial — not a bare global title.

action_verb
  REQUIRED. Short facet for the action (2–80 chars), e.g. "Modify & Validate".

target_system
  REQUIRED. Tool or system facet (2–120 chars), e.g. "Nginx Web Server".

resource
  REQUIRED. Object/resource facet (2–160 chars), e.g. "Reverse Proxy Port Binding".

kind
  REQUIRED. One of:
  inspection|diagnosis|construction|mutation|repair|execution|validation|recovery|reporting|other

outcome
  REQUIRED. From result_terminal evidence only:
  supported | partial | failed | unconfirmed
  Command issuance alone is NOT supported.

catalog_hint
  OPTIONAL. Broader catalog-style title (4–120 chars). Not authoritative. Omit if unsure.

────────────────────────────────────────
HARD RULES
────────────────────────────────────────
1. Diff pre vs post, then explain the bridge with plan + reasoning + result_terminal.
2. local_description must be local/specific; catalog_hint is where broad titles go.
3. Do not invent state beyond frozen scenarios and this step's evidence.
4. Exactly one JSON object. No Markdown, comments, or extra keys.

Contrast (format only):
- GOOD local_description: "update nginx listen directive and verify curl :8080 returns 200"
- BAD local_description: "Nginx Reverse Proxy Configuration"  ← that is catalog_hint material

Format example ONLY (not this trial's gold):

{
  "schema_version": "skillgraph.local-skill.v1",
  "no_skill": false,
  "local_description": "grant execute bit on ./deploy.sh and re-run the script",
  "action_verb": "Grant (Execute)",
  "target_system": "POSIX Permissions",
  "resource": "Local Script File Mode (chmod)",
  "kind": "mutation",
  "outcome": "supported",
  "catalog_hint": "POSIX File Permissions Modification"
}"""

SKILL_USER = """Produce skillgraph.local-skill.v1 for this edge.
Use plan + reasoning for the procedure; result_terminal for outcome. Match the contract exactly.

Input payload:
{payload}

Required output when a skill exists:
{{
  "schema_version": "skillgraph.local-skill.v1",
  "no_skill": false,
  "local_description": "use-case-specific verb phrase",
  "action_verb": "short facet",
  "target_system": "tool or system",
  "resource": "object or resource",
  "kind": "inspection|diagnosis|construction|mutation|repair|execution|validation|recovery|reporting|other",
  "outcome": "supported|partial|failed|unconfirmed",
  "catalog_hint": "optional broader title"
}}

Required output when no skill:
{{
  "schema_version": "skillgraph.local-skill.v1",
  "no_skill": true
}}"""

SKILL_REPAIR_SYSTEM = """Your previous output failed the skillgraph.local-skill.v1 machine contract.
Return one corrected JSON object only.
Fix every listed error. Keep scenarios frozen.
If no_skill=true, omit all other skill fields.
If no_skill=false, include local_description, action_verb, target_system, resource, kind, outcome."""

SKILL_REPAIR_USER = """Original skill extraction input:
{payload}

Invalid output:
{invalid_output}

Contract error:
{error}

Return one corrected skillgraph.local-skill.v1 JSON object."""
