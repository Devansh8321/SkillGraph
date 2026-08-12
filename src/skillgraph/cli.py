from __future__ import annotations

import argparse
import json
from typing import Sequence

from .db import Database
from .extract.pipeline import extract_trajectory
from .graph.embed import HarrierEmbedder
from .graph.models import StageDClusterConfig, StageDConfig
from .graph.pipeline import build_stage_c_run, label_stage_c_run
from .graph.stage_d_pipeline import (
    cluster_stage_d_run,
    embed_stage_c_run,
    export_cluster_viz,
    sweep_cluster_thresholds,
)
from .ingest import ingest_path
from .llm import OpenAICompatibleClient, load_dotenv
from .models import TurnKind


def _json(value: object) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False))


def _estimate_extract_calls(db: Database, trial_id: str, limit: int | None) -> dict[str, int]:
    trajectory = db.get_trajectory(trial_id)
    if trajectory is None:
        raise SystemExit(f"Unknown trial: {trial_id}")
    agent_turns = list(trajectory.agent_turns)
    if limit is not None:
        agent_turns = agent_turns[:limit]
    substantive = sum(1 for turn in agent_turns if turn.kind == TurnKind.SUBSTANTIVE)
    # Per substantive: 1 scenario + 1 skill (deferred); last also needs final scenario.
    # Skills == substantive count; scenarios == substantive + (1 final if any substantive).
    scenarios = substantive + (1 if substantive else 0)
    skills = substantive
    return {
        "substantive_turns": substantive,
        "estimated_scenario_calls": scenarios,
        "estimated_skill_calls": skills,
        "estimated_llm_calls": scenarios + skills,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="skillgraph")
    parser.add_argument("--db", default="data/skillgraph.sqlite", help="SQLite database path")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="Ingest Harbor trial directories containing trajectory.json")
    ingest.add_argument("path")

    show = sub.add_parser("show", help="Show one normalized trial as JSON")
    show.add_argument("trial_id")

    extract = sub.add_parser("extract", help="Stage B: scenario then skill extraction for one trial")
    extract.add_argument("trial_id")
    extract.add_argument("--limit", type=int, help="Limit number of agent turns processed")

    show_extraction = sub.add_parser("show-extraction", help="Show one extraction run as JSON")
    show_extraction.add_argument("run_id")

    project_edges = sub.add_parser(
        "project-edges",
        help="Stage C: project Stage B extraction into σ--κ-->σ edges only (no labels)",
    )
    project_edges.add_argument("extraction_run_id")

    stage_c = sub.add_parser(
        "stage-c",
        help="Stage C: project edges and LLM ≤15w scenario labels",
    )
    stage_c.add_argument("extraction_run_id")

    label_scenarios = sub.add_parser(
        "label-scenarios",
        help="Stage C: label a projected Stage C run (status=projected)",
    )
    label_scenarios.add_argument("stage_c_run_id")

    show_stage_c = sub.add_parser("show-stage-c", help="Show one Stage C run as JSON")
    show_stage_c.add_argument("run_id")

    embed_scenarios = sub.add_parser(
        "embed-scenarios",
        help="Stage D Phase 1: Harrier-embed Stage C labels (lux GPU; see docs/lux-embed.md)",
    )
    embed_scenarios.add_argument("stage_c_run_id")
    embed_scenarios.add_argument("--batch-size", type=int, default=8)
    embed_scenarios.add_argument(
        "--device",
        default=None,
        help="SentenceTransformers device, e.g. cuda or cpu",
    )

    show_stage_d = sub.add_parser("show-stage-d", help="Show one Stage D run as JSON")
    show_stage_d.add_argument("run_id")
    show_stage_d.add_argument(
        "--with-vectors",
        action="store_true",
        help="Include raw float vectors (large)",
    )

    cluster_scenarios = sub.add_parser(
        "cluster-scenarios",
        help="Stage D Phase 2: complete-linkage HAC (default); optional --coarse kNN→Louvain",
    )
    cluster_scenarios.add_argument("stage_d_run_id")
    cluster_scenarios.add_argument(
        "--threshold",
        type=float,
        required=True,
        help="Agglomerative cosine-distance cut (sweep + inspect; no published default)",
    )
    cluster_scenarios.add_argument(
        "--coarse",
        action="store_true",
        help="Optional: mutual kNN → Louvain buckets before HAC (for large N)",
    )
    cluster_scenarios.add_argument(
        "--knn-k",
        type=int,
        default=15,
        help="Used only with --coarse",
    )
    cluster_scenarios.add_argument(
        "--louvain-resolution",
        type=float,
        default=1.0,
        help="Used only with --coarse",
    )
    cluster_scenarios.add_argument("--seed", type=int, default=0)

    sweep = sub.add_parser(
        "sweep-cluster-thresholds",
        help="Stage D Phase 2: report cluster stats across distance thresholds (no persist)",
    )
    sweep.add_argument("stage_d_run_id")
    sweep.add_argument(
        "--thresholds",
        default="0.05,0.10,0.15,0.20,0.25",
        help="Comma-separated cosine distance thresholds",
    )
    sweep.add_argument(
        "--coarse",
        action="store_true",
        help="Optional: mutual kNN → Louvain before HAC when sweeping",
    )
    sweep.add_argument(
        "--knn-k",
        type=int,
        default=15,
        help="Used only with --coarse",
    )
    sweep.add_argument(
        "--louvain-resolution",
        type=float,
        default=1.0,
        help="Used only with --coarse",
    )
    sweep.add_argument("--seed", type=int, default=0)
    sweep.add_argument(
        "--sample-clusters",
        type=int,
        default=5,
        help="Example label lists per threshold for manual inspection",
    )

    show_clusters = sub.add_parser(
        "show-stage-d-clusters",
        help="Show one Stage D Phase 2 cluster run as JSON",
    )
    show_clusters.add_argument("run_id")
    show_clusters.add_argument(
        "--with-viz",
        action="store_true",
        help="Include full cluster-viz.v1 document (large)",
    )

    export_viz = sub.add_parser(
        "export-cluster-viz",
        help="Write durable cluster step graphs (JSON + HTML) for a cluster run",
    )
    export_viz.add_argument("cluster_run_id")
    export_viz.add_argument(
        "--out",
        default="output/cluster_viz",
        help="Output directory for cluster_viz.json / cluster_viz.html",
    )

    sub.add_parser("summary", help="Show trial/turn/extraction summary counts")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    with Database(args.db) as db:
        if args.command == "ingest":
            ids = ingest_path(db, args.path)
            _json({"ingested": len(ids), "trial_ids": ids})
            return 0
        if args.command == "show":
            trajectory = db.get_trajectory(args.trial_id)
            if trajectory is None:
                raise SystemExit(f"Unknown trial: {args.trial_id}")
            _json(trajectory.to_dict())
            return 0
        if args.command == "extract":
            load_dotenv()
            estimate = _estimate_extract_calls(db, args.trial_id, args.limit)
            _json({"planned": estimate})
            client = OpenAICompatibleClient.from_env()
            # Never print key material — only host + model.
            _json(
                {
                    "provider": {
                        "base_url": client.base_url,
                        "model": client.model,
                    }
                }
            )
            run_id = extract_trajectory(db, client, args.trial_id, limit=args.limit)
            usage = db.get_run_usage(run_id)
            _json(
                {
                    "extraction_run_id": run_id,
                    "trial_id": args.trial_id,
                    "usage": usage,
                }
            )
            return 0
        if args.command == "show-extraction":
            run = db.get_extraction(args.run_id)
            if run is None:
                raise SystemExit(f"Unknown extraction run: {args.run_id}")
            _json(run.to_dict())
            return 0
        if args.command == "project-edges":
            run_id = build_stage_c_run(db, args.extraction_run_id, label=False)
            stage_c = db.get_stage_c_run(run_id)
            if stage_c is None:
                raise SystemExit(f"Stage C run missing after project: {run_id}")
            _json(stage_c.to_dict())
            return 0
        if args.command == "stage-c":
            load_dotenv()
            client = OpenAICompatibleClient.from_env()
            _json(
                {
                    "provider": {
                        "base_url": client.base_url,
                        "model": client.model,
                    }
                }
            )
            run_id = build_stage_c_run(
                db, args.extraction_run_id, label=True, llm=client
            )
            stage_c = db.get_stage_c_run(run_id)
            if stage_c is None:
                raise SystemExit(f"Stage C run missing after label: {run_id}")
            _json(stage_c.to_dict())
            return 0
        if args.command == "label-scenarios":
            load_dotenv()
            client = OpenAICompatibleClient.from_env()
            _json(
                {
                    "provider": {
                        "base_url": client.base_url,
                        "model": client.model,
                    }
                }
            )
            run_id = label_stage_c_run(db, client, args.stage_c_run_id)
            stage_c = db.get_stage_c_run(run_id)
            if stage_c is None:
                raise SystemExit(f"Stage C run missing after label: {run_id}")
            _json(stage_c.to_dict())
            return 0
        if args.command == "show-stage-c":
            stage_c = db.get_stage_c_run(args.run_id)
            if stage_c is None:
                raise SystemExit(f"Unknown Stage C run: {args.run_id}")
            _json(stage_c.to_dict())
            return 0
        if args.command == "embed-scenarios":
            config = StageDConfig(batch_size=args.batch_size, device=args.device)
            embedder = HarrierEmbedder(
                batch_size=config.batch_size,
                device=config.device,
            )
            run_id = embed_stage_c_run(
                db, args.stage_c_run_id, embedder, config=config
            )
            stage_d = db.get_stage_d_run(run_id)
            if stage_d is None:
                raise SystemExit(f"Stage D run missing after embed: {run_id}")
            payload = stage_d.to_dict(include_vectors=False)
            payload["embedder"] = {
                "model": embedder.model_id,
                "dim": embedder.dim,
                "batch_size": embedder.batch_size,
                "device": embedder.device or "auto",
                "cache_hint": "/storage/backup/devansh/SkillGraph/hf_home (set HF_HOME on lux)",
            }
            _json(payload)
            return 0
        if args.command == "show-stage-d":
            stage_d = db.get_stage_d_run(args.run_id)
            if stage_d is None:
                raise SystemExit(f"Unknown Stage D run: {args.run_id}")
            _json(stage_d.to_dict(include_vectors=args.with_vectors))
            return 0
        if args.command == "cluster-scenarios":
            config = StageDClusterConfig(
                knn_k=args.knn_k,
                distance_threshold=args.threshold,
                louvain_resolution=args.louvain_resolution,
                seed=args.seed,
                coarse=bool(args.coarse),
            )
            run_id = cluster_stage_d_run(db, args.stage_d_run_id, config=config)
            cluster_run = db.get_stage_d_cluster_run(run_id)
            if cluster_run is None:
                raise SystemExit(f"Cluster run missing after cluster: {run_id}")
            _json(cluster_run.to_dict())
            return 0
        if args.command == "sweep-cluster-thresholds":
            try:
                thresholds = [
                    float(part.strip())
                    for part in args.thresholds.split(",")
                    if part.strip()
                ]
            except ValueError as exc:
                raise SystemExit(f"Invalid --thresholds: {exc}") from exc
            rows = sweep_cluster_thresholds(
                db,
                args.stage_d_run_id,
                thresholds,
                knn_k=args.knn_k,
                louvain_resolution=args.louvain_resolution,
                seed=args.seed,
                coarse=bool(args.coarse),
                sample_clusters=args.sample_clusters,
            )
            _json(
                {
                    "stage_d_run_id": args.stage_d_run_id,
                    "coarse": bool(args.coarse),
                    "knn_k": args.knn_k,
                    "louvain_resolution": args.louvain_resolution,
                    "seed": args.seed,
                    "sweeps": rows,
                }
            )
            return 0
        if args.command == "show-stage-d-clusters":
            cluster_run = db.get_stage_d_cluster_run(args.run_id)
            if cluster_run is None:
                raise SystemExit(f"Unknown Stage D cluster run: {args.run_id}")
            _json(cluster_run.to_dict(include_viz=args.with_viz))
            return 0
        if args.command == "export-cluster-viz":
            paths = export_cluster_viz(db, args.cluster_run_id, args.out)
            _json({"cluster_run_id": args.cluster_run_id, "exported": paths})
            return 0
        if args.command == "summary":
            _json(db.summary())
            return 0
    raise SystemExit(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
