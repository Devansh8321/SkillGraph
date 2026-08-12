from __future__ import annotations

from skillgraph.extract.models import ExtractionRun, TurnExtraction
from skillgraph.models import TurnKind

from .models import EdgeInstance


def _local_ids(extraction_run_id: str, turn_index: int) -> tuple[str, str, str, str]:
    base = f"{extraction_run_id}:t{turn_index}"
    return (
        f"{base}:pre",
        f"{base}:skill",
        f"{base}:post",
        f"{extraction_run_id}:edge:{turn_index}",
    )


def project_edges_from_turns(
    turns: list[TurnExtraction],
    *,
    extraction_run_id: str,
    trial_id: str,
    family_key: str | None = None,
) -> list[EdgeInstance]:
    """Project Stage B turn extractions into explicit σ_pre --κ--> σ_post edges.

    A turn contributes an edge when it has scenario, skill, and post_scenario
    (middle deferred skills and final closeout both store post on the origin turn).
    """
    edges: list[EdgeInstance] = []
    for turn in turns:
        if turn.kind != TurnKind.SUBSTANTIVE:
            continue
        if turn.scenario is None or turn.skill is None or turn.post_scenario is None:
            continue
        sigma_pre_id, skill_id, sigma_post_id, edge_id = _local_ids(
            extraction_run_id, turn.turn_index
        )
        edges.append(
            EdgeInstance(
                edge_id=edge_id,
                extraction_run_id=extraction_run_id,
                trial_id=trial_id,
                turn_index=turn.turn_index,
                turn_id=turn.turn_id,
                sigma_pre_id=sigma_pre_id,
                skill_id=skill_id,
                sigma_post_id=sigma_post_id,
                sigma_pre=turn.scenario,
                skill=turn.skill,
                sigma_post=turn.post_scenario,
                family_key=family_key,
            )
        )
    return edges


def project_edges_from_extraction(
    run: ExtractionRun,
    *,
    family_key: str | None = None,
) -> list[EdgeInstance]:
    return project_edges_from_turns(
        run.turns,
        extraction_run_id=run.run_id,
        trial_id=run.trial_id,
        family_key=family_key,
    )
