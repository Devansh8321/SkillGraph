from __future__ import annotations

from typing import Any

from .models import (
    SCENARIO_SCHEMA,
    SKILL_SCHEMA,
    ObservationSupport,
    Scenario,
    ScenarioObservation,
    SkillExtraction,
    SkillKind,
    SkillOutcome,
)


class ContractError(ValueError):
    pass


def _object(value: Any, path: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ContractError(f"{path} must be an object")
    return value


def _keys(value: dict[str, Any], path: str, required: set[str], optional: set[str] | None = None) -> None:
    optional = optional or set()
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


def _string_list(
    value: Any,
    path: str,
    *,
    maximum_items: int,
    item_maximum: int = 160,
) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ContractError(f"{path} must be an array")
    if len(value) > maximum_items:
        raise ContractError(f"{path} may contain at most {maximum_items} items")
    items: list[str] = []
    for index, item in enumerate(value):
        items.append(_string(item, f"{path}[{index}]", minimum=1, maximum=item_maximum))
    return tuple(items)


def _observation(value: Any, path: str) -> ScenarioObservation:
    obj = _object(value, path)
    _keys(obj, path, {"probe", "result", "support"})
    probe = _string(obj["probe"], f"{path}.probe", minimum=1, maximum=200)
    result = _string(obj["result"], f"{path}.result", minimum=1, maximum=240)
    support_raw = obj["support"]
    if support_raw not in {item.value for item in ObservationSupport}:
        raise ContractError(f"{path}.support is not allowed")
    return ScenarioObservation(
        probe=probe,
        result=result,
        support=ObservationSupport(support_raw),
    )


def validate_scenario(value: Any) -> Scenario:
    """Validate skillgraph.scenario.v2 top-level LLM output."""
    output = _object(value, "$")
    _keys(
        output,
        "$",
        {"schema_version", "summary", "observations"},
        {"artifacts", "blockers"},
    )
    if output["schema_version"] != SCENARIO_SCHEMA:
        raise ContractError(f"$.schema_version must equal {SCENARIO_SCHEMA!r}")
    summary = _string(output["summary"], "$.summary", minimum=8, maximum=400)
    observations_raw = output["observations"]
    if not isinstance(observations_raw, list):
        raise ContractError("$.observations must be an array")
    if not 1 <= len(observations_raw) <= 8:
        raise ContractError("$.observations must contain 1..8 items")
    observations = tuple(
        _observation(item, f"$.observations[{index}]")
        for index, item in enumerate(observations_raw)
    )
    artifacts: tuple[str, ...] = ()
    blockers: tuple[str, ...] = ()
    if "artifacts" in output:
        artifacts = _string_list(output["artifacts"], "$.artifacts", maximum_items=8)
    if "blockers" in output:
        blockers = _string_list(output["blockers"], "$.blockers", maximum_items=6)
    return Scenario(
        summary=summary,
        observations=observations,
        artifacts=artifacts,
        blockers=blockers,
    )


_SKILL_PRESENT_FIELDS = (
    "local_description",
    "action_verb",
    "target_system",
    "resource",
    "kind",
    "outcome",
    "catalog_hint",
)


def validate_skill_extraction(value: Any) -> SkillExtraction:
    """Validate skillgraph.local-skill.v1 top-level LLM output."""
    output = _object(value, "$")
    _keys(
        output,
        "$",
        {"schema_version", "no_skill"},
        set(_SKILL_PRESENT_FIELDS),
    )
    if output["schema_version"] != SKILL_SCHEMA:
        raise ContractError(f"$.schema_version must equal {SKILL_SCHEMA!r}")
    if not isinstance(output["no_skill"], bool):
        raise ContractError("$.no_skill must be boolean")
    if output["no_skill"]:
        for key in _SKILL_PRESENT_FIELDS:
            if output.get(key):
                raise ContractError("no_skill=true must not include skill fields")
        return SkillExtraction.none()

    for key in (
        "local_description",
        "action_verb",
        "target_system",
        "resource",
        "kind",
        "outcome",
    ):
        if key not in output:
            raise ContractError(f"$.{key} is required when no_skill=false")

    local_description = _string(
        output["local_description"], "$.local_description", minimum=8, maximum=220
    )
    action_verb = _string(output["action_verb"], "$.action_verb", minimum=2, maximum=80)
    target_system = _string(output["target_system"], "$.target_system", minimum=2, maximum=120)
    resource = _string(output["resource"], "$.resource", minimum=2, maximum=160)
    kind_raw = output["kind"]
    outcome_raw = output["outcome"]
    if kind_raw not in {item.value for item in SkillKind}:
        raise ContractError("$.kind is not allowed")
    if outcome_raw not in {item.value for item in SkillOutcome}:
        raise ContractError("$.outcome is not allowed")
    catalog_hint = None
    if "catalog_hint" in output and output["catalog_hint"] is not None:
        catalog_hint = _string(output["catalog_hint"], "$.catalog_hint", minimum=4, maximum=120)
    return SkillExtraction(
        no_skill=False,
        local_description=local_description,
        action_verb=action_verb,
        target_system=target_system,
        resource=resource,
        kind=SkillKind(kind_raw),
        outcome=SkillOutcome(outcome_raw),
        catalog_hint=catalog_hint,
    )
