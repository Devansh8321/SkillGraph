from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from skillgraph.models import (
    AgentMessage,
    AgentTrajectory,
    AgentTurn,
    Observation,
    ToolCall,
    Turn,
    UserPrompt,
    UserTurn,
    VerifierCheck,
    VerifierResult,
)
from skillgraph.util import canonical_json, digest, load_json

from .kind import classify_turn_kind

_UUID_DIR_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    re.IGNORECASE,
)

_TASK_MARKER = "Task Description:\n"
_TERMINAL_MARKER = "\n\nCurrent terminal state:"
_TERMINAL_MARKER_ALT = "\nCurrent terminal state:"


def split_user_message(message: str) -> tuple[str, str, str]:
    """Split user message into preamble, task_instruction, initial_terminal."""
    text = message or ""
    task_start = text.find(_TASK_MARKER)
    if task_start == -1:
        terminal_at = text.find(_TERMINAL_MARKER)
        if terminal_at == -1:
            return "", text.strip(), ""
        return text[:terminal_at].strip(), "", text[terminal_at + len(_TERMINAL_MARKER) :].strip()

    preamble = text[:task_start].strip()
    after_task = text[task_start + len(_TASK_MARKER) :]
    terminal_at = after_task.find(_TERMINAL_MARKER)
    if terminal_at == -1:
        alt_at = after_task.find(_TERMINAL_MARKER_ALT)
        if alt_at == -1:
            return preamble, after_task.strip(), ""
        return (
            preamble,
            after_task[:alt_at].strip(),
            after_task[alt_at + len(_TERMINAL_MARKER_ALT) :].strip(),
        )
    return (
        preamble,
        after_task[:terminal_at].strip(),
        after_task[terminal_at + len(_TERMINAL_MARKER) :].strip(),
    )


def resolve_instruction_md(trial_dir: Path) -> Path | None:
    """Locate instruction.md for a trial directory.

    Search order:
    1. ``trial_dir/instruction.md`` (fixture / local override)
    2. ``trial_dir.parent/instruction.md`` (task slug directory)
    3. Harbor export layout: replace ``agent_runs`` with ``task_bundles`` and
       drop the trial UUID segment.
    """
    local = trial_dir / "instruction.md"
    if local.is_file():
        return local
    sibling = trial_dir.parent / "instruction.md"
    if sibling.is_file():
        return sibling
    parts = trial_dir.parts
    if "agent_runs" in parts:
        idx = parts.index("agent_runs")
        # .../agent_runs/<...>/tasks/<slug>/<trial_uuid>
        candidate = Path(*parts[:idx], "task_bundles", *parts[idx + 1 : -1]) / "instruction.md"
        if candidate.is_file():
            return candidate
    return None


def trial_identity(directory: Path, payload: dict[str, Any]) -> str:
    name = directory.name
    if _UUID_DIR_RE.match(name):
        return name
    return f"trial_{digest({'path': str(directory.resolve()), 'payload': payload})}"


def _read_optional_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        value = load_json(path)
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    return value


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def _build_verifier(
    *,
    metrics: dict[str, Any] | None,
    execution_result: dict[str, Any] | None,
    verifier_output: dict[str, Any] | None,
    verifier_wrapper: dict[str, Any] | None,
) -> tuple[float | None, VerifierResult]:
    reward: float | None = None
    if metrics:
        reward = _as_float(metrics.get("reward"))
    if reward is None and execution_result is not None:
        reward = _as_float(execution_result.get("reward"))
        if reward is None and isinstance(execution_result.get("result"), dict):
            reward = _as_float(execution_result["result"].get("reward"))

    passed: bool | None = None
    checks: list[VerifierCheck] = []

    if verifier_output:
        rewards = verifier_output.get("rewards")
        if isinstance(rewards, dict) and "passed" in rewards:
            passed = bool(rewards["passed"])
        structured = verifier_output.get("structured")
        if isinstance(structured, dict):
            structured_reward = _as_float(structured.get("reward"))
            if reward is None:
                reward = structured_reward
            if passed is None and structured_reward is not None:
                passed = structured_reward > 0
        raw_checks = verifier_output.get("checks")
        if isinstance(raw_checks, list):
            for item in raw_checks:
                if not isinstance(item, dict):
                    continue
                name = item.get("name")
                if not isinstance(name, str) or not name:
                    continue
                check_passed = item.get("passed")
                checks.append(
                    VerifierCheck(
                        name=name,
                        passed=bool(check_passed) if isinstance(check_passed, bool) else None,
                    )
                )

    if verifier_wrapper and reward is None:
        reward = _as_float(verifier_wrapper.get("reward"))

    if passed is None and reward is not None:
        passed = reward > 0

    return reward, VerifierResult(passed=passed, reward=reward, checks=tuple(checks))


def _parse_tool_calls(raw_calls: Any) -> tuple[ToolCall, ...]:
    if not isinstance(raw_calls, list):
        return ()

    durable: list[ToolCall] = []
    for item in raw_calls:
        if not isinstance(item, dict):
            continue
        name = item.get("function_name")
        if not isinstance(name, str) or not name:
            continue
        arguments = item.get("arguments") if isinstance(item.get("arguments"), dict) else {}
        keystrokes = arguments.get("keystrokes")
        command = keystrokes if isinstance(keystrokes, str) and keystrokes else None
        durable.append(ToolCall(name=name, command=command))
    return tuple(durable)


def _parse_user_turn(step: dict[str, Any], index: int, trial_dir: Path) -> UserTurn:
    message = step.get("message") if isinstance(step.get("message"), str) else ""
    preamble, trajectory_instruction, initial_terminal = split_user_message(message)

    instruction_path = resolve_instruction_md(trial_dir)
    if instruction_path is not None:
        task_instruction = instruction_path.read_text(encoding="utf-8").strip()
        instruction_source = "instruction.md"
    else:
        task_instruction = trajectory_instruction
        instruction_source = "trajectory"

    return UserTurn(
        index=index,
        step_id=step.get("step_id") if isinstance(step.get("step_id"), str) else None,
        prompt_id=step.get("prompt_id") if isinstance(step.get("prompt_id"), str) else None,
        is_initial_prompt=bool(step.get("is_initial_prompt", True)),
        prompt=UserPrompt(
            preamble=preamble,
            task_instruction=task_instruction,
            initial_terminal=initial_terminal,
            instruction_source=instruction_source,
        ),
    )


def _parse_agent_turn(step: dict[str, Any], index: int) -> AgentTurn:
    tool_calls = _parse_tool_calls(step.get("tool_calls"))
    terminal_output = step.get("observation") if isinstance(step.get("observation"), str) else None
    metadata = step.get("observation_metadata") if isinstance(step.get("observation_metadata"), dict) else {}
    completion_state = step.get("completion_state") if isinstance(step.get("completion_state"), str) else None
    kind = classify_turn_kind(
        tool_calls=tool_calls,
        observation=terminal_output,
        completion_state=completion_state,
    )
    completeness = metadata.get("completeness") if isinstance(metadata.get("completeness"), str) else None
    capture_source = metadata.get("capture_source") if isinstance(metadata.get("capture_source"), str) else None
    return AgentTurn(
        index=index,
        turn_id=step.get("turn_id") if isinstance(step.get("turn_id"), str) else None,
        step_id=step.get("step_id") if isinstance(step.get("step_id"), str) else None,
        kind=kind,
        message=AgentMessage(
            analysis=step.get("analysis") if isinstance(step.get("analysis"), str) else None,
            plan=step.get("plan") if isinstance(step.get("plan"), str) else None,
            reasoning=(
                step.get("reasoning_content") if isinstance(step.get("reasoning_content"), str) else None
            ),
        ),
        observation=Observation(
            terminal_output=terminal_output,
            completeness=completeness,
            capture_source=capture_source,
        ),
        tool_calls=tool_calls,
        completion_state=completion_state,
    )


def load_trajectory(directory: str | Path) -> AgentTrajectory:
    """Load a Harbor trial directory into an AgentTrajectory."""
    trial_dir = Path(directory).resolve()
    trajectory_path = trial_dir / "trajectory.json"
    if not trajectory_path.is_file():
        raise FileNotFoundError(f"Missing trajectory.json in {trial_dir}")

    payload = load_json(trajectory_path)
    steps = payload.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError(f"Trajectory has no steps: {trajectory_path}")

    user_steps = [step for step in steps if isinstance(step, dict) and step.get("source") == "user"]
    if len(user_steps) != 1:
        raise ValueError(
            f"Expected exactly one user step in {trajectory_path}, found {len(user_steps)}"
        )

    metrics = _read_optional_json(trial_dir / "metrics.json")
    execution_result = _read_optional_json(trial_dir / "execution_result.json")
    verifier_output = _read_optional_json(trial_dir / "verifier" / "output.json")
    verifier_wrapper = _read_optional_json(trial_dir / "verifier_output.json")
    reward, verifier = _build_verifier(
        metrics=metrics,
        execution_result=execution_result,
        verifier_output=verifier_output,
        verifier_wrapper=verifier_wrapper,
    )

    turns: list[Turn] = []
    index = 0
    for step in steps:
        if not isinstance(step, dict):
            continue
        source = step.get("source")
        if source == "user":
            turns.append(_parse_user_turn(step, index, trial_dir))
            index += 1
        elif source == "agent":
            turns.append(_parse_agent_turn(step, index))
            index += 1

    if not any(isinstance(turn, UserTurn) for turn in turns):
        raise ValueError(f"Trajectory has no user step: {trajectory_path}")
    if not any(isinstance(turn, AgentTurn) for turn in turns):
        raise ValueError(f"Trajectory has no agent steps: {trajectory_path}")

    trial_id = trial_identity(trial_dir, payload)
    content_hash = digest(canonical_json(payload), 64)
    task_id = payload.get("task_id")
    if not isinstance(task_id, str) or not task_id:
        task_id = trial_id

    return AgentTrajectory(
        trial_id=trial_id,
        task_id=task_id,
        agent_name=payload.get("agent_name") if isinstance(payload.get("agent_name"), str) else None,
        agent_version=payload.get("agent_version") if isinstance(payload.get("agent_version"), str) else None,
        schema_version=payload.get("schema_version") if isinstance(payload.get("schema_version"), str) else None,
        reward=reward,
        verifier=verifier,
        turns=tuple(turns),
        source_dir=str(trial_dir),
        content_hash=content_hash,
    )


def load_trial(directory: str | Path) -> AgentTrajectory:
    return load_trajectory(directory)
