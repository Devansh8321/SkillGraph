from __future__ import annotations

from typing import TYPE_CHECKING

from skillgraph.util import digest, now_iso

from .label import label_scenarios
from .models import StageCConfig, StageCRun
from .project import project_edges_from_extraction

if TYPE_CHECKING:
    from skillgraph.db import Database
    from skillgraph.llm import LLM


def build_stage_c_run(
    db: Database,
    extraction_run_id: str,
    *,
    config: StageCConfig | None = None,
    label: bool = True,
    llm: LLM | None = None,
) -> str:
    """Stage C: project edges from a completed Stage B extraction; optionally label.

    When ``label=True``, ``llm`` is required. Embed/cluster are Stage D.
    """
    config = config or StageCConfig()
    if label and llm is None:
        raise ValueError("llm is required when label=True")

    extraction = db.get_extraction(extraction_run_id)
    if extraction is None:
        raise KeyError(f"Unknown extraction run: {extraction_run_id}")
    if extraction.status != "complete":
        raise ValueError(
            f"Extraction run {extraction_run_id} status is {extraction.status!r}; "
            "need status='complete'"
        )

    family_key = config.family_key
    if family_key is None:
        trajectory = db.get_trajectory(extraction.trial_id)
        if trajectory is not None:
            family_key = trajectory.task_id
            config = StageCConfig(
                family_key=family_key,
                validation_retries=config.validation_retries,
            )

    run_id = f"stagec_{digest({'extraction': extraction_run_id, 'time': now_iso()})}"
    db.create_stage_c_run(
        run_id=run_id,
        extraction_run_id=extraction_run_id,
        trial_id=extraction.trial_id,
        config=config,
    )
    try:
        edges = project_edges_from_extraction(extraction, family_key=family_key)
        db.insert_stage_c_edges(run_id, edges)
        db.set_stage_c_status(run_id, "projected")
        if label:
            assert llm is not None
            labels = label_scenarios(edges, llm, config=config)
            db.insert_stage_c_labels(run_id, labels)
            db.set_stage_c_status(run_id, "labeled")
    except Exception as exc:
        db.set_stage_c_status(run_id, "failed", str(exc))
        raise
    return run_id


def label_stage_c_run(
    db: Database,
    llm: LLM,
    stage_c_run_id: str,
    *,
    config: StageCConfig | None = None,
) -> str:
    """Run C1 labels on an existing Stage C run with status ``projected``."""
    config = config or StageCConfig()
    stage_c = db.get_stage_c_run(stage_c_run_id)
    if stage_c is None:
        raise KeyError(f"Unknown Stage C run: {stage_c_run_id}")
    if stage_c.status != "projected":
        raise ValueError(
            f"Stage C run {stage_c_run_id} status is {stage_c.status!r}; "
            "need status='projected'"
        )
    if stage_c.labels:
        raise ValueError(f"Stage C run {stage_c_run_id} already has labels")
    try:
        labels = label_scenarios(stage_c.edges, llm, config=config)
        db.insert_stage_c_labels(stage_c_run_id, labels)
        db.set_stage_c_status(stage_c_run_id, "labeled")
    except Exception as exc:
        db.set_stage_c_status(stage_c_run_id, "failed", str(exc))
        raise
    return stage_c_run_id


def get_stage_c_run(db: Database, run_id: str) -> StageCRun | None:
    return db.get_stage_c_run(run_id)
