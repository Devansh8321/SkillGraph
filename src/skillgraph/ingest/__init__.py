"""Stage A Harbor trial ingestion."""

from __future__ import annotations

from pathlib import Path

from skillgraph.db import Database

from .discover import discover_trial_dirs
from .kind import classify_turn_kind
from .load import load_trajectory, load_trial, resolve_instruction_md, split_user_message, trial_identity

__all__ = [
    "classify_turn_kind",
    "discover_trial_dirs",
    "ingest_path",
    "load_trajectory",
    "load_trial",
    "resolve_instruction_md",
    "split_user_message",
    "trial_identity",
]


def ingest_path(db: Database, path: str | Path) -> list[str]:
    dirs = discover_trial_dirs(path)
    if not dirs:
        raise FileNotFoundError(f"No trajectory.json trial directories found under {path}")
    ids: list[str] = []
    for trial_dir in dirs:
        trajectory = load_trajectory(trial_dir)
        db.upsert_trajectory(trajectory)
        ids.append(trajectory.trial_id)
    return ids
