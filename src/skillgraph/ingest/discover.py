from __future__ import annotations

from pathlib import Path


def discover_trial_dirs(path: str | Path) -> list[Path]:
    """Return directories that contain trajectory.json, sorted for stable ingest."""
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(f"Path does not exist: {root}")
    if root.is_file():
        if root.name != "trajectory.json":
            raise ValueError(f"Expected trajectory.json file, got: {root}")
        return [root.parent.resolve()]
    found = {p.parent.resolve() for p in root.rglob("trajectory.json")}
    return sorted(found)
