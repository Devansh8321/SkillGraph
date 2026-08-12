from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .enums import TurnKind, TurnRole
from .message import AgentMessage
from .observation import Observation
from .tool_call import ToolCall


@dataclass(frozen=True)
class UserPrompt:
    """Task prompt for the trial.

    ``task_instruction`` prefers the task bundle ``instruction.md`` when present;
    otherwise it falls back to the Task Description sliced from the user message.
    """

    preamble: str
    task_instruction: str
    initial_terminal: str
    instruction_source: str = "trajectory"
    # "instruction.md" | "trajectory"

    def to_dict(self) -> dict[str, Any]:
        return {
            "preamble": self.preamble,
            "task_instruction": self.task_instruction,
            "initial_terminal": self.initial_terminal,
            "instruction_source": self.instruction_source,
        }


@dataclass(frozen=True)
class UserTurn:
    index: int
    step_id: str | None
    prompt_id: str | None
    is_initial_prompt: bool
    prompt: UserPrompt

    @property
    def role(self) -> TurnRole:
        return TurnRole.USER

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role.value,
            "index": self.index,
            "step_id": self.step_id,
            "prompt_id": self.prompt_id,
            "is_initial_prompt": self.is_initial_prompt,
            "prompt": self.prompt.to_dict(),
        }


@dataclass(frozen=True)
class AgentTurn:
    index: int
    turn_id: str | None
    kind: TurnKind
    message: AgentMessage
    observation: Observation
    tool_calls: tuple[ToolCall, ...]
    completion_state: str | None = None
    step_id: str | None = None

    @property
    def role(self) -> TurnRole:
        return TurnRole.AGENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role.value,
            "index": self.index,
            "step_id": self.step_id,
            "turn_id": self.turn_id,
            "kind": self.kind.value,
            "message": self.message.to_dict(),
            "observation": self.observation.to_dict(),
            "tool_calls": [call.to_dict() for call in self.tool_calls],
            "completion_state": self.completion_state,
        }


Turn = UserTurn | AgentTurn
