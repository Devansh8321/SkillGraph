"""Durable Stage A domain model for Harbor agent trajectories."""

from .enums import TurnKind, TurnRole
from .message import AgentMessage
from .observation import Observation
from .tool_call import ToolCall
from .trajectory import AgentTrajectory
from .turns import AgentTurn, Turn, UserPrompt, UserTurn
from .verifier import VerifierCheck, VerifierResult

# Back-compat aliases
Trial = AgentTrajectory
VerifierSummary = VerifierResult

__all__ = [
    "AgentMessage",
    "AgentTrajectory",
    "AgentTurn",
    "Observation",
    "ToolCall",
    "Trial",
    "Turn",
    "TurnKind",
    "TurnRole",
    "UserPrompt",
    "UserTurn",
    "VerifierCheck",
    "VerifierResult",
    "VerifierSummary",
]
