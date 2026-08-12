#!/usr/bin/env python3
"""Family Stage E: freeze judge clusters → outbound bridges → optional LLM κ*."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from skillgraph.db import Database
from skillgraph.graph.stage_e import run_stage_e_from_judge
from skillgraph.llm import load_dotenv


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db",
        default="data/path_tracing_analytic.sqlite",
        help="Family SQLite with Stage C/D data",
    )
    parser.add_argument(
        "--judge",
        default="output/path_tracing_new24_cluster_judge_same_state_v2_14b.json",
        help="Family cluster judge JSON (final_clusters)",
    )
    parser.add_argument(
        "--out",
        default="output/path_tracing_new24_stage_e_graph.json",
        help="Stage E graph JSON report",
    )
    parser.add_argument(
        "--write-viz",
        default=None,
        help="HTML viz path (default: sibling *_viz.html of --out)",
    )
    parser.add_argument(
        "--write-llm-calls",
        default=None,
        help="JSON log of κ* LLM exchanges (default: sibling *_llm_calls.json)",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=1,
        help="Print / write progress every N bridges (default 1)",
    )
    parser.add_argument(
        "--fail-fast-after",
        type=int,
        default=5,
        help="After N consecutive κ* failures, heuristic-fill the rest (0=disable)",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=10,
        help="Flush *_llm_calls.json every N bridges",
    )
    parser.add_argument(
        "--skip-llm",
        action="store_true",
        help="Skip κ* LLM; heuristic names only",
    )
    parser.add_argument(
        "--fake-llm",
        action="store_true",
        help="Use FakeGlobalSkillJudge (no API / HF)",
    )
    parser.add_argument(
        "--backend",
        choices=("api", "qwen"),
        default="api",
        help="κ* backend: api=OpenAI-compatible (default glm-5.1), qwen=local HF",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override model id (API: SKILLGRAPH_MODEL; qwen: HF id)",
    )
    parser.add_argument("--device", default=None, help="cuda / cpu (qwen backend only)")
    parser.add_argument(
        "--no-persist",
        action="store_true",
        help="Do not write stage_e_* tables",
    )
    args = parser.parse_args()

    out = Path(args.out)
    viz = Path(args.write_viz) if args.write_viz else out.with_name(out.stem + "_viz.html")
    llm_calls = (
        Path(args.write_llm_calls)
        if args.write_llm_calls
        else out.with_name(out.stem + "_llm_calls.json")
    )

    with Database(args.db) as db:
        report = run_stage_e_from_judge(
            db,
            judge_path=Path(args.judge),
            out_json=out,
            out_viz=viz,
            out_llm_calls=llm_calls,
            skip_llm=bool(args.skip_llm),
            model_id=args.model,
            device=args.device,
            fake_llm=bool(args.fake_llm),
            backend=args.backend,
            persist=not args.no_persist,
            progress_every=max(0, int(args.progress_every)),
            fail_fast_after=(
                None
                if int(args.fail_fast_after) <= 0
                else int(args.fail_fast_after)
            ),
            checkpoint_every=max(0, int(args.checkpoint_every)),
        )

    usage = report.get("llm_usage") or {}
    print(
        json.dumps(
            {
                "wrote": str(out),
                "viz": str(viz),
                "topology_path": report.get("topology_path"),
                "progress_path": report.get("progress_path"),
                "llm_calls_path": report.get("llm_calls_path"),
                "run_id": report.get("run_id"),
                "backend": report.get("backend"),
                "model_id": report.get("model_id"),
                "n_clusters": report.get("n_clusters"),
                "n_witnesses": report.get("n_witnesses"),
                "n_buckets": report.get("n_buckets"),
                "n_orphans_pre": len(report.get("orphans_pre") or []),
                "skip_llm": report.get("skip_llm"),
                "llm_usage": usage,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
