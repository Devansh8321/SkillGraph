from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Observation:
    """Terminal output observed after the turn's tool calls."""

    terminal_output: str | None
    completeness: str | None = None
    capture_source: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "terminal_output": self.terminal_output,
            "completeness": self.completeness,
            "capture_source": self.capture_source,
        }
