from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from skillgraph.llm import LLM
from skillgraph.models import AgentTurn, AgentTrajectory, TurnKind
from skillgraph.util import canonical_json, digest, now_iso

if TYPE_CHECKING:
    from skillgraph.db import Database

from .contracts import ContractError, validate_scenario, validate_skill_extraction
from .models import ExtractConfig, Scenario, SkillExtraction, TurnExtraction
from .prompts import (
    FINAL_SCENARIO_EXTRACTION_VERSION,
    FINAL_SCENARIO_REPAIR_SYSTEM,
    FINAL_SCENARIO_REPAIR_USER,
    FINAL_SCENARIO_SYSTEM,
    FINAL_SCENARIO_USER,
    FIRST_SCENARIO_EXTRACTION_VERSION,
    FIRST_SCENARIO_REPAIR_SYSTEM,
    FIRST_SCENARIO_REPAIR_USER,
    FIRST_SCENARIO_SYSTEM,
    FIRST_SCENARIO_USER,
    SCENARIO_EXTRACTION_VERSION,
    SCENARIO_REPAIR_SYSTEM,
    SCENARIO_REPAIR_USER,
    SCENARIO_SYSTEM,
    SCENARIO_USER,
    SKILL_EXTRACTION_VERSION,
    SKILL_REPAIR_SYSTEM,
    SKILL_REPAIR_USER,
    SKILL_SYSTEM,
    SKILL_USER,
)


@dataclass
class _PendingEdge:
    turn: AgentTurn
    sigma: Scenario


def _truncate(text: str | None, limit: int) -> str:
    if not text:
        return ""
    if len(text) <= limit:
        return text
    return text[:limit] + "\n…[truncated]"


def _tool_calls(turn: AgentTurn, config: ExtractConfig) -> list[dict[str, Any]]:
    tools: list[dict[str, Any]] = []
    for call in turn.tool_calls[: config.max_commands]:
        tools.append(
            {
                "name": call.name,
                "command": _truncate(call.command, config.max_command_chars) or None,
            }
        )
    return tools


def _first_scenario_payload(
    trajectory: AgentTrajectory,
    turn: AgentTurn,
    config: ExtractConfig,
) -> dict[str, Any]:
    """σ1 payload: task + analysis only — no prior terminal evidence."""
    return {
        "schema_version": "skillgraph.first-scenario-extraction-input.v1",
        "trial_id": trajectory.trial_id,
        "task_instruction": _truncate(trajectory.task_instruction, config.max_task_chars),
        "turn_index": turn.index,
        "turn_id": turn.turn_id,
        "analysis": _truncate(turn.message.analysis, config.max_analysis_chars),
        "plan": _truncate(turn.message.plan, config.max_plan_chars),
        "reasoning": _truncate(turn.message.reasoning, config.max_reasoning_chars),
    }


def _scenario_payload(
    trajectory: AgentTrajectory,
    turn: AgentTurn,
    *,
    terminal_before: str,
    config: ExtractConfig,
) -> dict[str, Any]:
    """Middle-step payload: analysis + prior substantive result terminal."""
    return {
        "schema_version": "skillgraph.scenario-extraction-input.v5",
        "trial_id": trajectory.trial_id,
        "task_instruction": _truncate(trajectory.task_instruction, config.max_task_chars),
        "terminal_before": _truncate(terminal_before, config.max_observation_chars),
        "turn_index": turn.index,
        "turn_id": turn.turn_id,
        "analysis": _truncate(turn.message.analysis, config.max_analysis_chars),
        "plan": _truncate(turn.message.plan, config.max_plan_chars),
        "reasoning": _truncate(turn.message.reasoning, config.max_reasoning_chars),
    }


def _final_scenario_payload(
    trajectory: AgentTrajectory,
    turn: AgentTurn,
    pre: Scenario,
    config: ExtractConfig,
) -> dict[str, Any]:
    return {
        "schema_version": "skillgraph.final-scenario-extraction-input.v4",
        "trial_id": trajectory.trial_id,
        "task_instruction": _truncate(trajectory.task_instruction, config.max_task_chars),
        "pre_scenario": pre.to_dict(),
        "result_terminal": _truncate(
            turn.observation.terminal_output, config.max_observation_chars
        ),
        "tool_calls": _tool_calls(turn, config),
        "plan": _truncate(turn.message.plan, config.max_plan_chars),
        "reasoning": _truncate(turn.message.reasoning, config.max_reasoning_chars),
        "turn_index": turn.index,
        "turn_id": turn.turn_id,
    }


def _skill_payload(
    trajectory: AgentTrajectory,
    turn: AgentTurn,
    pre: Scenario,
    post: Scenario,
    config: ExtractConfig,
) -> dict[str, Any]:
    return {
        "schema_version": "skillgraph.skill-extraction-input.v4",
        "trial_id": trajectory.trial_id,
        "pre_scenario": pre.to_dict(),
        "post_scenario": post.to_dict(),
        "plan": _truncate(turn.message.plan, config.max_plan_chars),
        "reasoning": _truncate(turn.message.reasoning, config.max_reasoning_chars),
        "result_terminal": _truncate(
            turn.observation.terminal_output, config.max_observation_chars
        ),
        "tool_calls": _tool_calls(turn, config),
        "turn_index": turn.index,
        "turn_id": turn.turn_id,
    }


def _complete_validated(
    db: Database,
    llm: LLM,
    run_id: str,
    item_key: str,
    *,
    system: str,
    user_template: str,
    repair_system: str,
    repair_user_template: str,
    payload: dict[str, Any],
    validate,
    config: ExtractConfig,
) -> Any:
    invalid_output: dict[str, Any] | None = None
    validation_error: Exception | None = None
    for attempt in range(config.validation_retries + 1):
        if attempt == 0:
            sys_prompt = system
            user_prompt = user_template.format(payload=canonical_json(payload))
        else:
            sys_prompt = repair_system
            user_prompt = repair_user_template.format(
                payload=canonical_json(payload),
                invalid_output=canonical_json(invalid_output),
                error=str(validation_error),
            )
        try:
            result = llm.complete_json(system=sys_prompt, user=user_prompt)
        except Exception as exc:
            db.record_llm_exchange(
                run_id=run_id,
                item_key=item_key,
                attempt=attempt,
                request={"system": sys_prompt, "user": user_prompt},
                response_text=None,
                response=None,
                error=str(exc),
            )
            raise
        try:
            parsed = validate(result.output)
        except ContractError as exc:
            invalid_output, validation_error = result.output, exc
            db.record_llm_exchange(
                run_id=run_id,
                item_key=item_key,
                attempt=attempt,
                request=result.request,
                response_text=result.response_text,
                response=result.output,
                error=str(exc),
                usage=result.usage,
            )
            if attempt == config.validation_retries:
                raise
            continue
        db.record_llm_exchange(
            run_id=run_id,
            item_key=item_key,
            attempt=attempt,
            request=result.request,
            response_text=result.response_text,
            response=result.output,
            error=None,
            usage=result.usage,
        )
        return parsed
    raise AssertionError("unreachable")


def _extract_skill_edge(
    db: Database,
    llm: LLM,
    run_id: str,
    trajectory: AgentTrajectory,
    pending: _PendingEdge,
    post: Scenario,
    config: ExtractConfig,
) -> SkillExtraction:
    skill_payload = _skill_payload(trajectory, pending.turn, pending.sigma, post, config)
    skill: SkillExtraction = _complete_validated(
        db,
        llm,
        run_id,
        f"skill:{pending.turn.index}",
        system=SKILL_SYSTEM,
        user_template=SKILL_USER,
        repair_system=SKILL_REPAIR_SYSTEM,
        repair_user_template=SKILL_REPAIR_USER,
        payload=skill_payload,
        validate=validate_skill_extraction,
        config=config,
    )
    db.update_turn_edge(
        run_id,
        pending.turn.index,
        skill=skill,
        post_scenario=post,
    )
    return skill


def _closeout_pending(
    db: Database,
    llm: LLM,
    run_id: str,
    trajectory: AgentTrajectory,
    pending: _PendingEdge,
    config: ExtractConfig,
) -> Scenario:
    final_payload = _final_scenario_payload(trajectory, pending.turn, pending.sigma, config)
    final_sigma: Scenario = _complete_validated(
        db,
        llm,
        run_id,
        f"final_scenario:{pending.turn.index}",
        system=FINAL_SCENARIO_SYSTEM,
        user_template=FINAL_SCENARIO_USER,
        repair_system=FINAL_SCENARIO_REPAIR_SYSTEM,
        repair_user_template=FINAL_SCENARIO_REPAIR_USER,
        payload=final_payload,
        validate=validate_scenario,
        config=config,
    )
    _extract_skill_edge(db, llm, run_id, trajectory, pending, final_sigma, config)
    return final_sigma


def extract_trajectory(
    db: Database,
    llm: LLM,
    trial_id: str,
    *,
    config: ExtractConfig | None = None,
    limit: int | None = None,
) -> str:
    config = config or ExtractConfig()
    trajectory = db.get_trajectory(trial_id)
    if trajectory is None:
        raise KeyError(f"Unknown trial: {trial_id}")

    run_id = f"extract_{digest({'trial': trial_id, 'time': now_iso()})}"
    contract_version = (
        f"{FIRST_SCENARIO_EXTRACTION_VERSION}+{SCENARIO_EXTRACTION_VERSION}"
        f"+{FINAL_SCENARIO_EXTRACTION_VERSION}+{SKILL_EXTRACTION_VERSION}"
    )
    db.create_extraction_run(
        run_id=run_id,
        trial_id=trial_id,
        model=llm.model,
        contract_version=contract_version,
        config=config,
    )
    try:
        agent_turns = list(trajectory.agent_turns)
        if limit is not None:
            agent_turns = agent_turns[:limit]

        pending: _PendingEdge | None = None
        prev_substantive_obs: str | None = None
        seen_substantive = False
        frontier = Scenario(
            summary="No scenario extracted yet for this trial.",
            observations=(),
        )

        for turn in agent_turns:
            if turn.kind != TurnKind.SUBSTANTIVE:
                if pending is not None:
                    frontier = _closeout_pending(
                        db, llm, run_id, trajectory, pending, config
                    )
                    pending = None
                db.insert_turn_extraction(
                    run_id,
                    TurnExtraction(
                        trial_id=trial_id,
                        turn_index=turn.index,
                        turn_id=turn.turn_id,
                        kind=turn.kind,
                        scenario=None,
                        skill=None,
                        sigma_after=frontier,
                        post_scenario=None,
                    ),
                )
                continue

            if not seen_substantive:
                # σ1: task_instruction + analysis only — no prior terminal.
                sigma = _complete_validated(
                    db,
                    llm,
                    run_id,
                    f"first_scenario:{turn.index}",
                    system=FIRST_SCENARIO_SYSTEM,
                    user_template=FIRST_SCENARIO_USER,
                    repair_system=FIRST_SCENARIO_REPAIR_SYSTEM,
                    repair_user_template=FIRST_SCENARIO_REPAIR_USER,
                    payload=_first_scenario_payload(trajectory, turn, config),
                    validate=validate_scenario,
                    config=config,
                )
            else:
                sigma = _complete_validated(
                    db,
                    llm,
                    run_id,
                    f"scenario:{turn.index}",
                    system=SCENARIO_SYSTEM,
                    user_template=SCENARIO_USER,
                    repair_system=SCENARIO_REPAIR_SYSTEM,
                    repair_user_template=SCENARIO_REPAIR_USER,
                    payload=_scenario_payload(
                        trajectory,
                        turn,
                        terminal_before=prev_substantive_obs or "",
                        config=config,
                    ),
                    validate=validate_scenario,
                    config=config,
                )
            seen_substantive = True
            frontier = sigma

            db.insert_turn_extraction(
                run_id,
                TurnExtraction(
                    trial_id=trial_id,
                    turn_index=turn.index,
                    turn_id=turn.turn_id,
                    kind=turn.kind,
                    scenario=sigma,
                    skill=None,
                    sigma_after=sigma,
                    post_scenario=None,
                ),
            )

            if pending is not None:
                _extract_skill_edge(db, llm, run_id, trajectory, pending, sigma, config)

            pending = _PendingEdge(turn=turn, sigma=sigma)
            prev_substantive_obs = turn.observation.terminal_output or ""

        if pending is not None:
            frontier = _closeout_pending(db, llm, run_id, trajectory, pending, config)

        db.set_extraction_status(run_id, "complete")
    except Exception as exc:
        db.set_extraction_status(run_id, "failed", str(exc))
        raise
    return run_id
