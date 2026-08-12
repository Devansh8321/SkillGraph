"""Stage B: per-turn scenario then skill extraction."""

from .models import ExtractConfig, ExtractionRun, Scenario, SkillExtraction, TurnExtraction

__all__ = [
    "ExtractConfig",
    "ExtractionRun",
    "Scenario",
    "SkillExtraction",
    "TurnExtraction",
    "extract_trajectory",
]


def __getattr__(name: str):
    if name == "extract_trajectory":
        from .pipeline import extract_trajectory

        return extract_trajectory
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
