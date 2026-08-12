from __future__ import annotations

from skillgraph.models import ToolCall, TurnKind


def classify_turn_kind(
    *,
    tool_calls: tuple[ToolCall, ...] | list[ToolCall],
    observation: str | None,
    completion_state: str | None,
) -> TurnKind:
    names = [call.name for call in tool_calls]
    has_bash = any(name == "bash_command" for name in names)
    only_complete = bool(names) and all(name == "mark_task_complete" for name in names)

    observation_text = observation or ""
    observation_folded = observation_text.casefold()

    if has_bash:
        return TurnKind.SUBSTANTIVE

    if not names and not observation_text.strip():
        return TurnKind.EMPTY

    if (
        "previous response had parsing errors" in observation_folded
        or only_complete
        or (not names and completion_state == "complete")
    ):
        return TurnKind.BOOKKEEPING

    if not names:
        return TurnKind.EMPTY

    return TurnKind.SUBSTANTIVE
