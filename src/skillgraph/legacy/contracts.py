from __future__ import annotations

from dataclasses import dataclass
from typing import Any


SCHEMA_VERSION = "skillgraph.turn-delta.v1"

SUBJECT_TYPES = {
    "environment",
    "repository",
    "filesystem",
    "artifact",
    "service",
    "process",
    "dataset",
    "configuration",
    "runtime_capability",
    "agent_knowledge",
    "task_requirement",
}
OBJECT_TYPES = {"boolean", "string", "number", "enum", "set", "structured", "unknown"}
MODALITIES = {"observed", "inferred", "goal_required", "unknown"}
OPERATIONS = {"add", "supersede", "invalidate"}
SKILL_KINDS = {
    "inspection",
    "diagnosis",
    "construction",
    "mutation",
    "repair",
    "execution",
    "validation",
    "recovery",
    "reporting",
    "other",
}
OUTCOMES = {"supported", "partially_supported", "attempted_but_unconfirmed", "failed", "ambiguous"}


class ContractError(ValueError):
    pass


@dataclass(frozen=True)
class TurnContractContext:
    trajectory_id: str
    turn_id: str
    pre_boundary_id: str
    active_assertion_ids: frozenset[str]
    allowed_evidence_ids: frozenset[str]
    turn_evidence_ids: frozenset[str]


def _object(value: Any, path: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ContractError(f"{path} must be an object")
    return value


def _list(value: Any, path: str, *, maximum: int) -> list[Any]:
    if not isinstance(value, list):
        raise ContractError(f"{path} must be an array")
    if len(value) > maximum:
        raise ContractError(f"{path} may contain at most {maximum} items")
    return value


def _keys(value: dict[str, Any], path: str, required: set[str], optional: set[str] = frozenset()) -> None:
    missing = required - value.keys()
    extra = value.keys() - required - optional
    if missing:
        raise ContractError(f"{path} is missing: {', '.join(sorted(missing))}")
    if extra:
        raise ContractError(f"{path} has unsupported fields: {', '.join(sorted(extra))}")


def _string(value: Any, path: str, *, minimum: int = 1, maximum: int = 500) -> str:
    if not isinstance(value, str) or not minimum <= len(value) <= maximum:
        raise ContractError(f"{path} must be a string of length {minimum}..{maximum}")
    return value


def _confidence(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ContractError(f"{path} must be a number between 0 and 1")
    return float(value)


def _refs(value: Any, path: str, allowed: set[str] | frozenset[str], *, maximum: int = 12) -> list[str]:
    refs = _list(value, path, maximum=maximum)
    if not refs:
        raise ContractError(f"{path} must not be empty")
    if any(not isinstance(ref, str) for ref in refs) or len(refs) != len(set(refs)):
        raise ContractError(f"{path} must contain unique string IDs")
    unknown = set(refs) - set(allowed)
    if unknown:
        raise ContractError(f"{path} references unknown IDs: {', '.join(sorted(unknown))}")
    return refs


def _validate_assertion(
    value: Any,
    path: str,
    allowed_evidence: frozenset[str],
    turn_evidence: frozenset[str],
) -> str:
    assertion = _object(value, path)
    _keys(
        assertion,
        path,
        {"local_id", "subject", "predicate", "object", "object_type", "modality", "confidence", "evidence_ids", "rationale"},
    )
    local_id = _string(assertion["local_id"], f"{path}.local_id", maximum=32)
    if not local_id.startswith("new-a-"):
        raise ContractError(f"{path}.local_id must start with new-a-")
    subject = _object(assertion["subject"], f"{path}.subject")
    _keys(subject, f"{path}.subject", {"type", "ref"})
    if subject["type"] not in SUBJECT_TYPES:
        raise ContractError(f"{path}.subject.type is not allowed")
    _string(subject["ref"], f"{path}.subject.ref", maximum=512)
    predicate = _string(assertion["predicate"], f"{path}.predicate", maximum=100)
    if not predicate.replace("_", "a").isalnum() or not predicate[0].islower():
        raise ContractError(f"{path}.predicate must be lower_snake_case")
    if assertion["object_type"] not in OBJECT_TYPES:
        raise ContractError(f"{path}.object_type is not allowed")
    if assertion["modality"] not in MODALITIES:
        raise ContractError(f"{path}.modality is not allowed")
    _confidence(assertion["confidence"], f"{path}.confidence")
    evidence = _refs(assertion["evidence_ids"], f"{path}.evidence_ids", allowed_evidence)
    if not set(evidence) & set(turn_evidence):
        raise ContractError(f"{path}.evidence_ids must contain current-turn evidence")
    _string(assertion["rationale"], f"{path}.rationale", maximum=500)
    return local_id


def validate_turn_delta(value: Any, context: TurnContractContext) -> dict[str, Any]:
    output = _object(value, "$")
    _keys(
        output,
        "$",
        {
            "schema_version",
            "trajectory_id",
            "turn_id",
            "pre_boundary_id",
            "no_substantive_transition",
            "assertion_operations",
            "skill_applications",
            "open_hypotheses",
            "ambiguities",
        },
    )
    identities = {
        "schema_version": SCHEMA_VERSION,
        "trajectory_id": context.trajectory_id,
        "turn_id": context.turn_id,
        "pre_boundary_id": context.pre_boundary_id,
    }
    for field, expected in identities.items():
        if output[field] != expected:
            raise ContractError(f"$.{field} must equal {expected!r}")
    if not isinstance(output["no_substantive_transition"], bool):
        raise ContractError("$.no_substantive_transition must be boolean")

    operations = _list(output["assertion_operations"], "$.assertion_operations", maximum=12)
    local_assertions: set[str] = set()
    for index, raw in enumerate(operations):
        path = f"$.assertion_operations[{index}]"
        operation = _object(raw, path)
        _keys(operation, path, {"operation"}, {"predecessor_assertion_id", "new_assertion", "reason"})
        kind = operation["operation"]
        if kind not in OPERATIONS:
            raise ContractError(f"{path}.operation is not allowed")
        predecessor = operation.get("predecessor_assertion_id")
        if kind in {"supersede", "invalidate"}:
            if predecessor not in context.active_assertion_ids:
                raise ContractError(f"{path}.predecessor_assertion_id is not active")
        elif predecessor is not None:
            raise ContractError(f"{path}.predecessor_assertion_id is not valid for add")
        new_assertion = operation.get("new_assertion")
        if kind in {"add", "supersede"}:
            local_id = _validate_assertion(
                new_assertion,
                f"{path}.new_assertion",
                context.allowed_evidence_ids,
                context.turn_evidence_ids,
            )
            if local_id in local_assertions:
                raise ContractError(f"duplicate local assertion ID: {local_id}")
            local_assertions.add(local_id)
        elif new_assertion is not None:
            raise ContractError(f"{path}.new_assertion is not valid for invalidate")
        if "reason" in operation:
            _string(operation["reason"], f"{path}.reason", maximum=500)

    skills = _list(output["skill_applications"], "$.skill_applications", maximum=8)
    local_skills: set[str] = set()
    for index, raw in enumerate(skills):
        path = f"$.skill_applications[{index}]"
        skill = _object(raw, path)
        _keys(
            skill,
            path,
            {"local_id", "description", "kind", "pre_assertion_ids", "post_assertion_refs", "evidence_ids", "outcome_status", "confidence"},
        )
        local_id = _string(skill["local_id"], f"{path}.local_id", maximum=32)
        if not local_id.startswith("new-s-") or local_id in local_skills:
            raise ContractError(f"{path}.local_id must be a unique new-s-* ID")
        local_skills.add(local_id)
        _string(skill["description"], f"{path}.description", minimum=8, maximum=180)
        if skill["kind"] not in SKILL_KINDS:
            raise ContractError(f"{path}.kind is not allowed")
        _refs(skill["pre_assertion_ids"], f"{path}.pre_assertion_ids", context.active_assertion_ids, maximum=8)
        _refs(skill["post_assertion_refs"], f"{path}.post_assertion_refs", local_assertions, maximum=8)
        evidence = _refs(skill["evidence_ids"], f"{path}.evidence_ids", context.allowed_evidence_ids)
        if not set(evidence) & set(context.turn_evidence_ids):
            raise ContractError(f"{path}.evidence_ids must contain current-turn evidence")
        if skill["outcome_status"] not in OUTCOMES:
            raise ContractError(f"{path}.outcome_status is not allowed")
        _confidence(skill["confidence"], f"{path}.confidence")

    hypotheses = _list(output["open_hypotheses"], "$.open_hypotheses", maximum=8)
    ambiguities = _list(output["ambiguities"], "$.ambiguities", maximum=8)
    for index, item in enumerate(hypotheses):
        _string(item, f"$.open_hypotheses[{index}]", maximum=500)
    for index, item in enumerate(ambiguities):
        _string(item, f"$.ambiguities[{index}]", maximum=500)

    if output["no_substantive_transition"] and (operations or skills):
        raise ContractError("no_substantive_transition requires empty assertion_operations and skill_applications")
    if not output["no_substantive_transition"] and not operations:
        raise ContractError("a substantive transition must contain at least one assertion operation")
    return output
