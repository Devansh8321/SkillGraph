from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AgentMessage:
    """Model-authored turn text, split into its semantic parts."""

    analysis: str | None
    plan: str | None
    reasoning: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "analysis": self.analysis,
            "plan": self.plan,
            "reasoning": self.reasoning,
        }
