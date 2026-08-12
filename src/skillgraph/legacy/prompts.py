from __future__ import annotations


TURN_EXTRACTION_VERSION = "turn-extraction-v1"


TURN_EXTRACTION_SYSTEM = """You extract the semantic delta caused by exactly one terminal-agent turn.

You receive a task baseline, one prior scenario boundary with compact recent skill applications, and one current turn containing exact tool calls and its terminal observation.

Output only:
1. scenario assertions added, superseded, or invalidated by this turn;
2. local skill applications that bridge active pre-assertions to assertions created by this turn;
3. unresolved hypotheses and ambiguities.

Binding rules:
- Do not restate the full scenario.
- Do not use information from future turns or other trajectories.
- Treat recent skill applications as procedural context, not proof of current state.
- Do not infer hidden filesystem, service, process, or command state.
- A command being issued is not proof that it succeeded.
- Agent analysis and reasoning are context, never sole evidence.
- A trial completion marker is not a skill or proof of local success.
- Every new assertion must cite at least one allowed evidence ID.
- Every skill must cite active pre-assertions, new post-assertions, and turn evidence.
- Use `observed` only for direct task, command, or terminal evidence.
- Use `inferred` for conservative interpretations and retain ambiguity.
- Never create global or canonical skill concepts.
- Use only IDs supplied in the input, except local IDs `new-a-N` and `new-s-N`.
- If there is no substantive transition, set no_substantive_transition=true and return empty assertion and skill arrays.

Return exactly one JSON object. No Markdown, comments, trailing text, or additional fields."""


TURN_EXTRACTION_USER = """Extract the current turn delta from this input:

{payload}

Required output shape:
{{
  "schema_version": "skillgraph.turn-delta.v1",
  "trajectory_id": "copy from input",
  "turn_id": "copy from input",
  "pre_boundary_id": "copy from input",
  "no_substantive_transition": false,
  "assertion_operations": [
    {{
      "operation": "add|supersede|invalidate",
      "predecessor_assertion_id": "required for supersede/invalidate",
      "new_assertion": {{
        "local_id": "new-a-1",
        "subject": {{"type": "environment|repository|filesystem|artifact|service|process|dataset|configuration|runtime_capability|agent_knowledge|task_requirement", "ref": "specific reference"}},
        "predicate": "lower_snake_case",
        "object": "JSON value",
        "object_type": "boolean|string|number|enum|set|structured|unknown",
        "modality": "observed|inferred|goal_required|unknown",
        "confidence": 0.0,
        "evidence_ids": ["allowed ID"],
        "rationale": "brief evidence-grounded reason"
      }},
      "reason": "optional brief reason"
    }}
  ],
  "skill_applications": [
    {{
      "local_id": "new-s-1",
      "description": "reusable procedural verb phrase",
      "kind": "inspection|diagnosis|construction|mutation|repair|execution|validation|recovery|reporting|other",
      "pre_assertion_ids": ["active assertion ID"],
      "post_assertion_refs": ["new-a-1"],
      "evidence_ids": ["allowed turn evidence ID"],
      "outcome_status": "supported|partially_supported|attempted_but_unconfirmed|failed|ambiguous",
      "confidence": 0.0
    }}
  ],
  "open_hypotheses": [],
  "ambiguities": []
}}"""


TURN_REPAIR_SYSTEM = """Your prior turn-delta output violated the machine contract.
Return a corrected JSON object only. Preserve the intended semantic claims, but fix every listed contract error. Do not add commentary or fields."""


TURN_REPAIR_USER = """Original extraction input:
{payload}

Invalid output:
{invalid_output}

Contract error:
{error}

Return one corrected skillgraph.turn-delta.v1 JSON object."""
