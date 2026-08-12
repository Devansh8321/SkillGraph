from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .turns import AgentTurn, Turn, UserTurn
from .verifier import VerifierResult


@dataclass(frozen=True)
class AgentTrajectory:
    """Durable Harbor trial trajectory: ordered user + agent turns."""

    trial_id: str
    task_id: str
    agent_name: str | None
    agent_version: str | None
    schema_version: str | None
    reward: float | None
    verifier: VerifierResult
    turns: tuple[Turn, ...]
    source_dir: str
    content_hash: str

    @property
    def user_turn(self) -> UserTurn:
        for turn in self.turns:
            if isinstance(turn, UserTurn):
                return turn
        raise ValueError(f"Trajectory {self.trial_id} has no UserTurn")

    @property
    def agent_turns(self) -> tuple[AgentTurn, ...]:
        return tuple(turn for turn in self.turns if isinstance(turn, AgentTurn))

    @property
    def task_instruction(self) -> str:
        return self.user_turn.prompt.task_instruction

    @property
    def initial_terminal(self) -> str:
        return self.user_turn.prompt.initial_terminal

    def to_dict(self) -> dict[str, Any]:
        return {
            "trial_id": self.trial_id,
            "task_id": self.task_id,
            "agent_name": self.agent_name,
            "agent_version": self.agent_version,
            "schema_version": self.schema_version,
            "reward": self.reward,
            "verifier": self.verifier.to_dict(),
            "turns": [turn.to_dict() for turn in self.turns],
            "source_dir": self.source_dir,
            "content_hash": self.content_hash,
        }
