from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class VerifierCheck:
    name: str
    passed: bool | None

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "passed": self.passed}


@dataclass(frozen=True)
class VerifierResult:
    passed: bool | None
    reward: float | None
    checks: tuple[VerifierCheck, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "reward": self.reward,
            "checks": [check.to_dict() for check in self.checks],
        }
