from __future__ import annotations

from enum import Enum


class TurnKind(str, Enum):
    SUBSTANTIVE = "substantive"
    BOOKKEEPING = "bookkeeping"
    EMPTY = "empty"


class TurnRole(str, Enum):
    USER = "user"
    AGENT = "agent"
