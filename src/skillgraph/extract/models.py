from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from skillgraph.models import TurnKind


SCENARIO_SCHEMA = "skillgraph.scenario.v2"
SKILL_SCHEMA = "skillgraph.local-skill.v1"


class ObservationSupport(str, Enum):
    OBSERVED = "observed"
    INFERRED = "inferred"
    UNKNOWN = "unknown"


class SkillKind(str, Enum):
    INSPECTION = "inspection"
    DIAGNOSIS = "diagnosis"
    CONSTRUCTION = "construction"
    MUTATION = "mutation"
    REPAIR = "repair"
    EXECUTION = "execution"
    VALIDATION = "validation"
    RECOVERY = "recovery"
    REPORTING = "reporting"
    OTHER = "other"


class SkillOutcome(str, Enum):
    SUPPORTED = "supported"
    PARTIAL = "partial"
    FAILED = "failed"
    UNCONFIRMED = "unconfirmed"


@dataclass(frozen=True)
class ScenarioObservation:
    probe: str
    result: str
    support: ObservationSupport

    def to_dict(self) -> dict[str, Any]:
        return {
            "probe": self.probe,
            "result": self.result,
            "support": self.support.value,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ScenarioObservation":
        return cls(
            probe=str(value["probe"]),
            result=str(value["result"]),
            support=ObservationSupport(str(value["support"])),
        )


@dataclass(frozen=True)
class Scenario:
    summary: str
    observations: tuple[ScenarioObservation, ...] = ()
    artifacts: tuple[str, ...] = ()
    blockers: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "summary": self.summary,
            "observations": [item.to_dict() for item in self.observations],
        }
        if self.artifacts:
            payload["artifacts"] = list(self.artifacts)
        if self.blockers:
            payload["blockers"] = list(self.blockers)
        return payload

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Scenario":
        observations_raw = value.get("observations") or []
        observations = tuple(
            ScenarioObservation.from_dict(item)
            for item in observations_raw
            if isinstance(item, dict)
        )
        artifacts = tuple(str(item) for item in (value.get("artifacts") or []))
        blockers = tuple(str(item) for item in (value.get("blockers") or []))
        return cls(
            summary=str(value["summary"]),
            observations=observations,
            artifacts=artifacts,
            blockers=blockers,
        )


@dataclass(frozen=True)
class SkillExtraction:
    no_skill: bool
    local_description: str | None = None
    action_verb: str | None = None
    target_system: str | None = None
    resource: str | None = None
    kind: SkillKind | None = None
    outcome: SkillOutcome | None = None
    catalog_hint: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"no_skill": self.no_skill}
        if not self.no_skill:
            payload["local_description"] = self.local_description
            payload["action_verb"] = self.action_verb
            payload["target_system"] = self.target_system
            payload["resource"] = self.resource
            payload["kind"] = self.kind.value if self.kind else None
            payload["outcome"] = self.outcome.value if self.outcome else None
            if self.catalog_hint is not None:
                payload["catalog_hint"] = self.catalog_hint
        return payload

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "SkillExtraction":
        no_skill = bool(value["no_skill"])
        if no_skill:
            return cls(no_skill=True)
        kind_raw = value.get("kind")
        outcome_raw = value.get("outcome")
        catalog = value.get("catalog_hint")
        return cls(
            no_skill=False,
            local_description=str(value["local_description"]),
            action_verb=str(value["action_verb"]),
            target_system=str(value["target_system"]),
            resource=str(value["resource"]),
            kind=SkillKind(kind_raw) if kind_raw else None,
            outcome=SkillOutcome(outcome_raw) if outcome_raw else None,
            catalog_hint=str(catalog) if isinstance(catalog, str) else None,
        )

    @classmethod
    def none(cls) -> "SkillExtraction":
        return cls(no_skill=True)


@dataclass(frozen=True)
class TurnExtraction:
    trial_id: str
    turn_index: int
    turn_id: str | None
    kind: TurnKind
    scenario: Scenario | None
    skill: SkillExtraction | None
    sigma_after: Scenario
    post_scenario: Scenario | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "trial_id": self.trial_id,
            "turn_index": self.turn_index,
            "turn_id": self.turn_id,
            "kind": self.kind.value,
            "scenario": self.scenario.to_dict() if self.scenario else None,
            "post_scenario": self.post_scenario.to_dict() if self.post_scenario else None,
            "skill": self.skill.to_dict() if self.skill else None,
            "sigma_after": self.sigma_after.to_dict(),
        }


@dataclass
class ExtractConfig:
    max_task_chars: int = 6_000
    max_analysis_chars: int = 1_500
    max_plan_chars: int = 1_500
    max_reasoning_chars: int = 3_000
    max_observation_chars: int = 12_000
    max_command_chars: int = 4_000
    max_commands: int = 12
    validation_retries: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_task_chars": self.max_task_chars,
            "max_analysis_chars": self.max_analysis_chars,
            "max_plan_chars": self.max_plan_chars,
            "max_reasoning_chars": self.max_reasoning_chars,
            "max_observation_chars": self.max_observation_chars,
            "max_command_chars": self.max_command_chars,
            "max_commands": self.max_commands,
            "validation_retries": self.validation_retries,
        }


@dataclass
class ExtractionRun:
    run_id: str
    trial_id: str
    model: str | None
    status: str
    turns: list[TurnExtraction] = field(default_factory=list)
    error: str | None = None
    usage: dict[str, int] = field(
        default_factory=lambda: {
            "llm_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "trial_id": self.trial_id,
            "model": self.model,
            "status": self.status,
            "error": self.error,
            "usage": self.usage,
            "turns": [turn.to_dict() for turn in self.turns],
        }
