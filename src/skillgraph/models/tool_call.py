from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ToolCall:
    """A tool invocation on an agent turn.

    ``command`` is the terminal input for ``bash_command`` (Harbor keystrokes).
    It is ``None`` for tools that send no shell input (e.g. mark_task_complete).
    """

    name: str
    command: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "command": self.command,
        }
