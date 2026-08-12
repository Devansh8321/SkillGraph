from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from typing import Any

from skillgraph.legacy.contracts import (
    ContractError,
    SCHEMA_VERSION,
    TurnContractContext,
    validate_turn_delta,
)
from skillgraph.legacy.prompts import (
    TURN_EXTRACTION_SYSTEM,
    TURN_EXTRACTION_USER,
    TURN_EXTRACTION_VERSION,
    TURN_REPAIR_SYSTEM,
    TURN_REPAIR_USER,
)
from skillgraph.db import Database
from skillgraph.llm import LLM
from skillgraph.util import canonical_json, digest, normalized_label, now_iso


@dataclass
class PipelineConfig:
    max_task_chars: int = 8_000
    max_observation_chars: int = 16_000
    max_reasoning_chars: int = 2_000
    validation_retries: int = 1


def _new_run(
    db: Database,
    *,
    stage: str,
    trajectory_id: str,
    parent_run_id: str | None,
    model: str | None,
    contract_version: str,
    config: PipelineConfig,
) -> str:
    run_id = f"run_{digest({'stage': stage, 'trajectory': trajectory_id, 'time': now_iso()})}"
    db.execute(
        """INSERT INTO stage_runs
           (id, stage, trajectory_id, parent_run_id, model, contract_version,
            config_json, status, started_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, 'running', ?)""",
        (
            run_id,
            stage,
            trajectory_id,
            parent_run_id,
            model,
            contract_version,
            canonical_json(config.__dict__),
            now_iso(),
        ),
    )
    db.connection.commit()
    return run_id


def _record_exchange(
    db: Database,
    *,
    run_id: str,
    item_key: str,
    attempt: int,
    request: dict[str, Any],
    response_text: str | None,
    response: dict[str, Any] | None,
    error: str | None,
) -> None:
    exchange_id = f"exchange_{digest({'run': run_id, 'item': item_key, 'attempt': attempt})}"
    db.execute(
        """INSERT INTO llm_exchanges
           (id, run_id, item_key, attempt, request_json, response_text,
            response_json, error, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            exchange_id,
            run_id,
            item_key,
            attempt,
            canonical_json(request),
            response_text,
            canonical_json(response) if response is not None else None,
            error,
            now_iso(),
        ),
    )
    db.connection.commit()


def _trajectory(db: Database, trajectory_id: str) -> sqlite3.Row:
    row = db.row("SELECT * FROM trajectories WHERE id=?", (trajectory_id,))
    if row is None:
        raise KeyError(f"Unknown trajectory: {trajectory_id}")
    return row


def _task_text(trajectory: sqlite3.Row, config: PipelineConfig) -> str:
    text = trajectory["initial_prompt"]
    marker = "Task Description:\n"
    if marker in text:
        text = text.split(marker, 1)[1]
    terminal_marker = "\n\nCurrent terminal state:"
    if terminal_marker in text:
        text = text.split(terminal_marker, 1)[0]
    return text[: config.max_task_chars]


def _agent_steps(db: Database, trajectory_id: str, limit: int | None) -> list[sqlite3.Row]:
    rows = db.rows(
        "SELECT * FROM steps WHERE trajectory_id=? AND source='agent' ORDER BY ordinal",
        (trajectory_id,),
    )
    return rows[:limit] if limit is not None else rows


def _evidence_ids(step: sqlite3.Row) -> set[str]:
    ids = {"task:initial", f"step:{step['ordinal']}", f"observation:step:{step['ordinal']}"}
    for call in json.loads(step["tool_calls_json"]):
        if call.get("tool_call_id"):
            ids.add(f"tool:{call['tool_call_id']}")
    return ids


def _turn_payload(
    trajectory: sqlite3.Row,
    step: sqlite3.Row,
    boundary: sqlite3.Row,
    active_assertions: list[sqlite3.Row],
    recent_skills: list[dict[str, Any]],
    config: PipelineConfig,
) -> dict[str, Any]:
    calls = []
    for call in json.loads(step["tool_calls_json"]):
        calls.append(
            {
                "evidence_id": f"tool:{call.get('tool_call_id')}",
                "tool_call_id": call.get("tool_call_id"),
                "tool_name": call.get("function_name"),
                "arguments": call.get("arguments") or {},
            }
        )
    assertions = []
    for assertion in active_assertions:
        assertions.append(
            {
                "assertion_id": assertion["id"],
                "subject": {"type": assertion["subject_type"], "ref": assertion["subject_ref"]},
                "predicate": assertion["predicate"],
                "object": json.loads(assertion["object_json"]),
                "object_type": assertion["object_type"],
                "modality": assertion["modality"],
                "confidence": assertion["confidence"],
            }
        )
    return {
        "schema_version": "skillgraph.turn-extraction-input.v1",
        "trajectory_id": trajectory["id"],
        "task_baseline": {"task_text": _task_text(trajectory, config), "evidence_id": "task:initial"},
        "prior_boundary": {
            "boundary_id": boundary["id"],
            "active_assertions": assertions,
            "open_hypotheses": json.loads(boundary["open_hypotheses_json"]),
            "recent_skill_applications": recent_skills,
        },
        "turn": {
            "turn_id": step["turn_id"] or f"step-{step['ordinal']}",
            "turn_index": step["ordinal"],
            "step_evidence_id": f"step:{step['ordinal']}",
            "analysis_context": (step["analysis"] or "")[: config.max_reasoning_chars],
            "tool_calls": calls,
            "observation": {
                "evidence_id": f"observation:step:{step['ordinal']}",
                "text": (step["observation"] or "")[: config.max_observation_chars],
                "metadata": json.loads(step["observation_metadata_json"] or "{}"),
            },
        },
        "allowed_evidence_ids": sorted(_evidence_ids(step) | {row["id"] for row in active_assertions}),
    }


def _heuristic_delta(trajectory_id: str, step: sqlite3.Row, pre_boundary_id: str) -> dict[str, Any] | None:
    calls = json.loads(step["tool_calls_json"])
    bash_calls = [call for call in calls if call.get("function_name") == "bash_command"]
    observation = (step["observation"] or "").casefold()
    is_bookkeeping = (
        not bash_calls
        and (
            "previous response had parsing errors" in observation
            or (calls and all(call.get("function_name") == "mark_task_complete" for call in calls))
            or (not calls and step["completion_state"] == "complete")
            or (not calls and not observation.strip())
        )
    )
    if not is_bookkeeping:
        return None
    return {
        "schema_version": SCHEMA_VERSION,
        "trajectory_id": trajectory_id,
        "turn_id": step["turn_id"] or f"step-{step['ordinal']}",
        "pre_boundary_id": pre_boundary_id,
        "no_substantive_transition": True,
        "assertion_operations": [],
        "skill_applications": [],
        "open_hypotheses": [],
        "ambiguities": [],
    }


def _extract_validated_delta(
    db: Database,
    llm: LLM,
    run_id: str,
    item_key: str,
    payload: dict[str, Any],
    context: TurnContractContext,
    config: PipelineConfig,
) -> dict[str, Any]:
    invalid_output: dict[str, Any] | None = None
    validation_error: Exception | None = None
    for attempt in range(config.validation_retries + 1):
        if attempt == 0:
            system = TURN_EXTRACTION_SYSTEM
            user = TURN_EXTRACTION_USER.format(payload=canonical_json(payload))
        else:
            system = TURN_REPAIR_SYSTEM
            user = TURN_REPAIR_USER.format(
                payload=canonical_json(payload),
                invalid_output=canonical_json(invalid_output),
                error=str(validation_error),
            )
        try:
            completion = llm.complete_json(system=system, user=user)
            if hasattr(completion, "output"):
                output, request, raw = (
                    completion.output,
                    completion.request,
                    completion.response_text,
                )
            else:
                output, request, raw = completion  # type: ignore[misc]
        except Exception as exc:
            _record_exchange(
                db,
                run_id=run_id,
                item_key=item_key,
                attempt=attempt,
                request={"system": system, "user": user},
                response_text=None,
                response=None,
                error=str(exc),
            )
            raise
        try:
            validate_turn_delta(output, context)
        except ContractError as exc:
            invalid_output, validation_error = output, exc
            _record_exchange(
                db,
                run_id=run_id,
                item_key=item_key,
                attempt=attempt,
                request=request,
                response_text=raw,
                response=output,
                error=str(exc),
            )
            if attempt == config.validation_retries:
                raise
            continue
        _record_exchange(
            db,
            run_id=run_id,
            item_key=item_key,
            attempt=attempt,
            request=request,
            response_text=raw,
            response=output,
            error=None,
        )
        return output
    raise AssertionError("unreachable")


def _initial_state(db: Database, run_id: str, trajectory: sqlite3.Row, config: PipelineConfig) -> tuple[sqlite3.Row, list[str]]:
    boundary_id = f"boundary_{digest({'run': run_id, 'index': 0})}"
    assertion_id = f"assertion_{digest({'run': run_id, 'baseline': 'goal'})}"
    baseline_id = f"baseline_{digest(run_id)}"
    task = _task_text(trajectory, config)
    with db.transaction() as conn:
        conn.execute(
            """INSERT INTO task_baselines
               (id, run_id, trajectory_id, task_text, goal_assertion_id, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (baseline_id, run_id, trajectory["id"], task, assertion_id, now_iso()),
        )
        conn.execute(
            """INSERT INTO scenario_boundaries
               (id, run_id, trajectory_id, boundary_index, prior_boundary_id,
                turn_step_id, active_assertion_ids_json, open_hypotheses_json, created_at)
               VALUES (?, ?, ?, 0, NULL, NULL, ?, '[]', ?)""",
            (boundary_id, run_id, trajectory["id"], canonical_json([assertion_id]), now_iso()),
        )
        conn.execute(
            """INSERT INTO scenario_assertions
               (id, run_id, trajectory_id, turn_step_id, valid_from_boundary_id,
                subject_type, subject_ref, predicate, object_json, object_type,
                modality, confidence, evidence_ids_json, rationale, status, created_at)
               VALUES (?, ?, ?, NULL, ?, 'task_requirement', 'task', 'goal_description',
                       ?, 'string', 'goal_required', 1.0, '["task:initial"]',
                       'Directly supplied task objective', 'active', ?)""",
            (assertion_id, run_id, trajectory["id"], boundary_id, canonical_json(task), now_iso()),
        )
    boundary = db.row("SELECT * FROM scenario_boundaries WHERE id=?", (boundary_id,))
    assert boundary is not None
    return boundary, [assertion_id]


def _persist_delta(
    db: Database,
    run_id: str,
    trajectory_id: str,
    step: sqlite3.Row,
    pre_boundary: sqlite3.Row,
    active_ids: list[str],
    output: dict[str, Any],
    input_hash: str,
    boundary_index: int,
) -> tuple[sqlite3.Row, list[str]]:
    post_boundary_id = f"boundary_{digest({'run': run_id, 'index': boundary_index})}"
    delta_id = f"delta_{digest({'run': run_id, 'step': step['id']})}"
    next_active = list(active_ids)
    local_to_global: dict[str, str] = {}
    for operation in output["assertion_operations"]:
        predecessor = operation.get("predecessor_assertion_id")
        if predecessor and predecessor in next_active:
            next_active.remove(predecessor)
        assertion = operation.get("new_assertion")
        if assertion:
            global_id = f"assertion_{digest({'delta': delta_id, 'local': assertion['local_id']})}"
            local_to_global[assertion["local_id"]] = global_id
            next_active.append(global_id)

    with db.transaction() as conn:
        conn.execute(
            """INSERT INTO scenario_boundaries
               (id, run_id, trajectory_id, boundary_index, prior_boundary_id,
                turn_step_id, active_assertion_ids_json, open_hypotheses_json, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                post_boundary_id,
                run_id,
                trajectory_id,
                boundary_index,
                pre_boundary["id"],
                step["id"],
                canonical_json(next_active),
                canonical_json(output["open_hypotheses"]),
                now_iso(),
            ),
        )
        for operation in output["assertion_operations"]:
            predecessor = operation.get("predecessor_assertion_id")
            if predecessor:
                conn.execute(
                    "UPDATE scenario_assertions SET valid_until_boundary_id=?, status='superseded' WHERE id=?",
                    (post_boundary_id, predecessor),
                )
            assertion = operation.get("new_assertion")
            if not assertion:
                continue
            conn.execute(
                """INSERT INTO scenario_assertions
                   (id, run_id, trajectory_id, turn_step_id, valid_from_boundary_id,
                    subject_type, subject_ref, predicate, object_json, object_type,
                    modality, confidence, evidence_ids_json, rationale, status, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?)""",
                (
                    local_to_global[assertion["local_id"]],
                    run_id,
                    trajectory_id,
                    step["id"],
                    post_boundary_id,
                    assertion["subject"]["type"],
                    assertion["subject"]["ref"],
                    assertion["predicate"],
                    canonical_json(assertion["object"]),
                    assertion["object_type"],
                    assertion["modality"],
                    assertion["confidence"],
                    canonical_json(assertion["evidence_ids"]),
                    assertion["rationale"],
                    now_iso(),
                ),
            )
        for skill in output["skill_applications"]:
            skill_id = f"skillapp_{digest({'delta': delta_id, 'local': skill['local_id']})}"
            conn.execute(
                """INSERT INTO skill_applications
                   (id, run_id, trajectory_id, step_id, pre_boundary_id, post_boundary_id,
                    description, kind, pre_assertion_ids_json, post_assertion_ids_json,
                    evidence_ids_json, outcome_status, confidence, status, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'validated', ?)""",
                (
                    skill_id,
                    run_id,
                    trajectory_id,
                    step["id"],
                    pre_boundary["id"],
                    post_boundary_id,
                    skill["description"],
                    skill["kind"],
                    canonical_json(skill["pre_assertion_ids"]),
                    canonical_json([local_to_global[ref] for ref in skill["post_assertion_refs"]]),
                    canonical_json(skill["evidence_ids"]),
                    skill["outcome_status"],
                    skill["confidence"],
                    now_iso(),
                ),
            )
        conn.execute(
            """INSERT INTO turn_deltas
               (id, run_id, trajectory_id, step_id, pre_boundary_id, post_boundary_id,
                input_hash, output_json, status, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'validated', ?)""",
            (
                delta_id,
                run_id,
                trajectory_id,
                step["id"],
                pre_boundary["id"],
                post_boundary_id,
                input_hash,
                canonical_json(output),
                now_iso(),
            ),
        )
    boundary = db.row("SELECT * FROM scenario_boundaries WHERE id=?", (post_boundary_id,))
    assert boundary is not None
    return boundary, next_active


def extract_turns(
    db: Database,
    llm: LLM,
    trajectory_id: str,
    *,
    config: PipelineConfig | None = None,
    limit: int | None = None,
) -> str:
    config = config or PipelineConfig()
    trajectory = _trajectory(db, trajectory_id)
    run_id = _new_run(
        db,
        stage="turn_extraction",
        trajectory_id=trajectory_id,
        parent_run_id=None,
        model=llm.model,
        contract_version=TURN_EXTRACTION_VERSION,
        config=config,
    )
    try:
        boundary, active_ids = _initial_state(db, run_id, trajectory, config)
        recent_skills: list[dict[str, Any]] = []
        for boundary_index, step in enumerate(_agent_steps(db, trajectory_id, limit), start=1):
            active_rows = []
            for assertion_id in active_ids:
                row = db.row("SELECT * FROM scenario_assertions WHERE id=?", (assertion_id,))
                if row is not None:
                    active_rows.append(row)
            payload = _turn_payload(trajectory, step, boundary, active_rows, recent_skills, config)
            context = TurnContractContext(
                trajectory_id=trajectory_id,
                turn_id=payload["turn"]["turn_id"],
                pre_boundary_id=boundary["id"],
                active_assertion_ids=frozenset(active_ids),
                allowed_evidence_ids=frozenset(payload["allowed_evidence_ids"]),
                turn_evidence_ids=frozenset(_evidence_ids(step) - {"task:initial"}),
            )
            output = _heuristic_delta(trajectory_id, step, boundary["id"])
            if output is None:
                output = _extract_validated_delta(
                    db, llm, run_id, step["id"], payload, context, config
                )
            else:
                validate_turn_delta(output, context)
            boundary, active_ids = _persist_delta(
                db,
                run_id,
                trajectory_id,
                step,
                boundary,
                active_ids,
                output,
                digest(payload, 64),
                boundary_index,
            )
            for skill in db.rows(
                "SELECT id, description, kind, outcome_status FROM skill_applications WHERE run_id=? AND step_id=?",
                (run_id, step["id"]),
            ):
                recent_skills.append(dict(skill))
            recent_skills = recent_skills[-4:]
        db.set_run_status(run_id, "complete")
    except Exception as exc:
        db.set_run_status(run_id, "failed", str(exc))
        raise
    return run_id


def reduce_duplicate_skills(
    db: Database,
    trajectory_id: str,
    extraction_run_id: str,
    *,
    config: PipelineConfig | None = None,
) -> str:
    config = config or PipelineConfig()
    skills = db.rows(
        "SELECT * FROM skill_applications WHERE run_id=? AND status='validated' ORDER BY created_at, id",
        (extraction_run_id,),
    )
    run_id = _new_run(
        db,
        stage="deduplicate",
        trajectory_id=trajectory_id,
        parent_run_id=extraction_run_id,
        model=None,
        contract_version="skill-dedup-v1",
        config=config,
    )
    try:
        seen: dict[str, str] = {}
        prior = db.rows(
            """SELECT id, description, kind FROM skill_applications
               WHERE run_id<>? AND status IN ('validated','canonical') ORDER BY created_at""",
            (extraction_run_id,),
        )
        for row in prior:
            signature = f"{row['kind']}:{normalized_label(row['description'])}"
            seen.setdefault(signature, row["id"])
        with db.transaction() as conn:
            for skill in skills:
                signature = f"{skill['kind']}:{normalized_label(skill['description'])}"
                target = seen.get(signature)
                if target:
                    decision = "exact_duplicate"
                    rationale = "Normalized kind and description match an existing validated application."
                    conn.execute("UPDATE skill_applications SET status='duplicate' WHERE id=?", (skill["id"],))
                else:
                    decision = "keep"
                    rationale = "No exact normalized application match exists."
                    seen[signature] = skill["id"]
                    conn.execute("UPDATE skill_applications SET status='canonical' WHERE id=?", (skill["id"],))
                decision_id = f"dedup_{digest({'run': run_id, 'skill': skill['id']})}"
                conn.execute(
                    """INSERT INTO deduplication_decisions
                       (id, run_id, source_application_id, target_application_id,
                        decision, signature, rationale, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (decision_id, run_id, skill["id"], target, decision, signature, rationale, now_iso()),
                )
        db.set_run_status(run_id, "complete")
    except Exception as exc:
        db.set_run_status(run_id, "failed", str(exc))
        raise
    return run_id


def append_graph(
    db: Database,
    deduplication_run_id: str,
    *,
    ontology_version: str = "mvp-v1",
) -> dict[str, Any]:
    existing = db.row("SELECT * FROM graph_append_events WHERE source_run_id=?", (deduplication_run_id,))
    if existing:
        return {
            "append_event_id": existing["id"],
            "graph_version": existing["graph_version_after"],
            "nodes_added": 0,
            "edges_added": 0,
            "idempotent_replay": True,
        }
    run = db.row("SELECT * FROM stage_runs WHERE id=? AND stage='deduplicate'", (deduplication_run_id,))
    if run is None or run["status"] != "complete":
        raise ValueError("Graph append requires a completed deduplication run")
    extraction_run_id = run["parent_run_id"]
    decisions = db.rows(
        """SELECT s.*, d.id AS decision_id, d.signature AS dedup_signature
           FROM deduplication_decisions d
           JOIN skill_applications s ON s.id=d.source_application_id
           WHERE d.run_id=? AND d.decision='keep' ORDER BY s.created_at, s.id""",
        (deduplication_run_id,),
    )
    prior_event = db.row("SELECT MAX(graph_version_after) AS version FROM graph_append_events")
    version_before = int(prior_event["version"] or 0)
    created_nodes: list[str] = []
    created_edges: list[str] = []

    def add_node(conn: sqlite3.Connection, node_id: str, kind: str, label: str, properties: dict[str, Any]) -> None:
        cursor = conn.execute(
            """INSERT OR IGNORE INTO graph_nodes
               (id, kind, label, properties_json, ontology_version, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (node_id, kind, label, canonical_json(properties), ontology_version, now_iso()),
        )
        if cursor.rowcount:
            created_nodes.append(node_id)

    def add_edge(conn: sqlite3.Connection, source: str, relation: str, target: str, properties: dict[str, Any]) -> None:
        edge_id = f"edge_{digest({'source': source, 'relation': relation, 'target': target})}"
        cursor = conn.execute(
            """INSERT OR IGNORE INTO graph_edges
               (id, source_id, relation, target_id, properties_json, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (edge_id, source, relation, target, canonical_json(properties), now_iso()),
        )
        if cursor.rowcount:
            created_edges.append(edge_id)

    event_id = f"append_{digest(deduplication_run_id)}"
    with db.transaction() as conn:
        for skill in decisions:
            pre_id = f"scenario_{skill['pre_boundary_id']}"
            post_id = f"scenario_{skill['post_boundary_id']}"
            application_id = f"graph_{skill['id']}"
            concept_signature = f"{skill['kind']}:{normalized_label(skill['description'])}"
            concept_id = f"skillconcept_{digest(concept_signature)}"
            properties = {
                "trajectory_id": skill["trajectory_id"],
                "step_id": skill["step_id"],
                "evidence_ids": json.loads(skill["evidence_ids_json"]),
                "outcome_status": skill["outcome_status"],
                "confidence": skill["confidence"],
            }
            add_node(conn, pre_id, "scenario_boundary", skill["pre_boundary_id"], {"boundary_id": skill["pre_boundary_id"]})
            add_node(conn, post_id, "scenario_boundary", skill["post_boundary_id"], {"boundary_id": skill["post_boundary_id"]})
            add_node(conn, application_id, "skill_application", skill["description"], properties)
            add_node(conn, concept_id, "skill_concept", skill["description"], {"kind": skill["kind"], "signature": concept_signature})
            add_edge(conn, pre_id, "enables", application_id, properties)
            add_edge(conn, application_id, "produces", post_id, properties)
            add_edge(conn, application_id, "realizes", concept_id, {"deduplication_run_id": deduplication_run_id})
        version_after = version_before + 1
        conn.execute(
            """INSERT INTO graph_append_events
               (id, source_run_id, graph_version_before, graph_version_after,
                created_node_ids_json, created_edge_ids_json, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                event_id,
                deduplication_run_id,
                version_before,
                version_after,
                canonical_json(created_nodes),
                canonical_json(created_edges),
                now_iso(),
            ),
        )
    return {
        "append_event_id": event_id,
        "graph_version": version_after,
        "nodes_added": len(created_nodes),
        "edges_added": len(created_edges),
        "idempotent_replay": False,
    }


def latest_run(db: Database, trajectory_id: str, stage: str) -> str | None:
    row = db.row(
        """SELECT id FROM stage_runs WHERE trajectory_id=? AND stage=? AND status='complete'
           ORDER BY started_at DESC LIMIT 1""",
        (trajectory_id, stage),
    )
    return row["id"] if row else None


def export_run(db: Database, run_id: str) -> dict[str, Any]:
    run = db.row("SELECT * FROM stage_runs WHERE id=?", (run_id,))
    if run is None:
        raise KeyError(f"Unknown run: {run_id}")
    payload: dict[str, Any] = {"run": dict(run)}
    if run["stage"] == "turn_extraction":
        payload["boundaries"] = [dict(row) for row in db.rows("SELECT * FROM scenario_boundaries WHERE run_id=? ORDER BY boundary_index", (run_id,))]
        payload["assertions"] = [dict(row) for row in db.rows("SELECT * FROM scenario_assertions WHERE run_id=? ORDER BY created_at", (run_id,))]
        payload["skills"] = [dict(row) for row in db.rows("SELECT * FROM skill_applications WHERE run_id=? ORDER BY created_at", (run_id,))]
    elif run["stage"] == "deduplicate":
        payload["decisions"] = [dict(row) for row in db.rows("SELECT * FROM deduplication_decisions WHERE run_id=?", (run_id,))]
    return payload


def graph_summary(db: Database) -> dict[str, Any]:
    return {
        "trajectories": db.row("SELECT COUNT(*) AS n FROM trajectories")["n"],
        "steps": db.row("SELECT COUNT(*) AS n FROM steps")["n"],
        "runs": [dict(row) for row in db.rows("SELECT stage, status, COUNT(*) AS count FROM stage_runs GROUP BY stage, status")],
        "scenario_assertions": db.row("SELECT COUNT(*) AS n FROM scenario_assertions")["n"],
        "skill_applications": [dict(row) for row in db.rows("SELECT status, COUNT(*) AS count FROM skill_applications GROUP BY status")],
        "deduplication": [dict(row) for row in db.rows("SELECT decision, COUNT(*) AS count FROM deduplication_decisions GROUP BY decision")],
        "graph_versions": db.row("SELECT COALESCE(MAX(graph_version_after), 0) AS n FROM graph_append_events")["n"],
        "graph_nodes": [dict(row) for row in db.rows("SELECT kind, COUNT(*) AS count FROM graph_nodes GROUP BY kind")],
        "graph_edges": [dict(row) for row in db.rows("SELECT relation, COUNT(*) AS count FROM graph_edges GROUP BY relation")],
    }
