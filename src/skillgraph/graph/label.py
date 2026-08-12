from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from skillgraph.extract.contracts import ContractError
from skillgraph.extract.models import Scenario
from skillgraph.llm import CompletionResult, LLMUsage
from skillgraph.util import canonical_json, digest

from .contracts import validate_scenario_label
from .models import EdgeInstance, ScenarioLabel, StageCConfig
from .prompts import (
    SCENARIO_LABEL_INPUT_SCHEMA,
    SCENARIO_LABEL_REPAIR_SYSTEM,
    SCENARIO_LABEL_REPAIR_USER,
    SCENARIO_LABEL_SYSTEM,
    SCENARIO_LABEL_USER,
)


class LLM(Protocol):
    model: str

    def complete_json(self, *, system: str, user: str) -> CompletionResult: ...


@dataclass(frozen=True)
class _SigmaRef:
    local_sigma_id: str
    role: str
    scenario: Scenario
    content_hash: str


def collect_sigma_refs(edges: list[EdgeInstance]) -> list[_SigmaRef]:
    """Collect unique local σ ids from edge pre/post endpoints."""
    ordered: list[_SigmaRef] = []
    seen: set[str] = set()
    for edge in edges:
        for role, local_id, scenario in (
            ("pre", edge.sigma_pre_id, edge.sigma_pre),
            ("post", edge.sigma_post_id, edge.sigma_post),
        ):
            if local_id in seen:
                continue
            seen.add(local_id)
            content_hash = digest(scenario.to_dict())
            ordered.append(
                _SigmaRef(
                    local_sigma_id=local_id,
                    role=role,
                    scenario=scenario,
                    content_hash=content_hash,
                )
            )
    return ordered


def _label_payload(ref: _SigmaRef) -> dict[str, Any]:
    scenario = ref.scenario
    payload: dict[str, Any] = {
        "schema_version": SCENARIO_LABEL_INPUT_SCHEMA,
        "local_sigma_id": ref.local_sigma_id,
        "role": ref.role,
        "summary": scenario.summary,
        "observations": [item.to_dict() for item in scenario.observations],
    }
    if scenario.artifacts:
        payload["artifacts"] = list(scenario.artifacts)
    if scenario.blockers:
        payload["blockers"] = list(scenario.blockers)
    return payload


def _label_one(
    llm: LLM,
    ref: _SigmaRef,
    *,
    validation_retries: int,
) -> tuple[str, dict[str, Any], dict[str, Any] | None, LLMUsage]:
    payload = _label_payload(ref)
    invalid_output: dict[str, Any] | None = None
    validation_error: Exception | None = None
    last_request: dict[str, Any] = {}
    last_usage = LLMUsage()
    for attempt in range(validation_retries + 1):
        if attempt == 0:
            system = SCENARIO_LABEL_SYSTEM
            user = SCENARIO_LABEL_USER.format(payload=canonical_json(payload))
        else:
            system = SCENARIO_LABEL_REPAIR_SYSTEM
            user = SCENARIO_LABEL_REPAIR_USER.format(
                payload=canonical_json(payload),
                invalid_output=canonical_json(invalid_output),
                error=str(validation_error),
            )
        result = llm.complete_json(system=system, user=user)
        last_request = {"system": system, "user": user}
        last_usage = result.usage
        try:
            label = validate_scenario_label(result.output)
            return label, last_request, result.output, last_usage
        except ContractError as exc:
            invalid_output, validation_error = result.output, exc
            if attempt == validation_retries:
                raise
    raise AssertionError("unreachable")


def label_scenarios(
    edges: list[EdgeInstance],
    llm: LLM,
    *,
    config: StageCConfig | None = None,
) -> list[ScenarioLabel]:
    """Label every local σ on edges; dedupe LLM calls by scenario content hash."""
    config = config or StageCConfig()
    refs = collect_sigma_refs(edges)
    labels_by_hash: dict[str, tuple[str, dict[str, Any], dict[str, Any] | None, LLMUsage]] = {}
    out: list[ScenarioLabel] = []

    for ref in refs:
        if ref.content_hash not in labels_by_hash:
            labels_by_hash[ref.content_hash] = _label_one(
                llm,
                ref,
                validation_retries=config.validation_retries,
            )
        label_text, request, response, usage = labels_by_hash[ref.content_hash]
        # Only the first ref for a hash "owns" token accounting; copies get zeros.
        first_for_hash = not any(
            item.content_hash == ref.content_hash for item in out
        )
        out.append(
            ScenarioLabel(
                local_sigma_id=ref.local_sigma_id,
                label=label_text,
                role=ref.role,
                content_hash=ref.content_hash,
                source_summary=ref.scenario.summary,
                scenario=ref.scenario,
                request=request if first_for_hash else None,
                response=response if first_for_hash else None,
                prompt_tokens=usage.prompt_tokens if first_for_hash else 0,
                completion_tokens=usage.completion_tokens if first_for_hash else 0,
                total_tokens=usage.total_tokens if first_for_hash else 0,
            )
        )
    return out
