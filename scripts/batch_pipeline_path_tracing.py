#!/usr/bin/env python3
"""Batch Stage B extract + Stage C (project+label) for all trials in a DB."""

from __future__ import annotations

import argparse
import json
import traceback
from datetime import datetime, timezone
from pathlib import Path

from skillgraph.db import Database
from skillgraph.extract.pipeline import extract_trajectory
from skillgraph.graph.pipeline import build_stage_c_run
from skillgraph.llm import OpenAICompatibleClient, load_dotenv


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="data/path_tracing_analytic.sqlite")
    parser.add_argument(
        "--log",
        default="output/path_tracing_tb21_pipeline_log.jsonl",
    )
    parser.add_argument(
        "--stage",
        choices=("extract", "stage-c", "both"),
        default="both",
        help="Which stages to run",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        default=True,
        help="Skip trials that already have a completed extract / labeled stage-c",
    )
    args = parser.parse_args()
    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    load_dotenv()
    client = OpenAICompatibleClient.from_env()
    print(
        json.dumps(
            {
                "started_at": _now(),
                "db": args.db,
                "stage": args.stage,
                "provider": {"base_url": client.base_url, "model": client.model},
            }
        ),
        flush=True,
    )

    with Database(args.db) as db:
        trials = [
            dict(r)
            for r in db.rows(
                "SELECT trial_id, task_id FROM agent_trajectories ORDER BY task_id, trial_id"
            )
        ]
        extracted = {
            r["trial_id"]: r["id"]
            for r in db.rows(
                """
                SELECT trial_id, id FROM extraction_runs
                WHERE status='completed'
                ORDER BY completed_at DESC
                """
            )
            if True
        }
        # keep first (latest) per trial
        seen: set[str] = set()
        latest_extract: dict[str, str] = {}
        for r in db.rows(
            """
            SELECT trial_id, id FROM extraction_runs
            WHERE status='completed'
            ORDER BY completed_at DESC
            """
        ):
            if r["trial_id"] in seen:
                continue
            seen.add(r["trial_id"])
            latest_extract[r["trial_id"]] = r["id"]

        labeled_by_extract = {
            r["extraction_run_id"]: r["id"]
            for r in db.rows(
                "SELECT extraction_run_id, id FROM stage_c_runs WHERE status='labeled'"
            )
        }

        print(json.dumps({"n_trials": len(trials), "already_extracted": len(latest_extract)}), flush=True)

        results = []
        for i, trial in enumerate(trials, 1):
            trial_id = trial["trial_id"]
            task = trial["task_id"].rstrip("/").split("/")[-1]
            row: dict = {
                "i": i,
                "trial_id": trial_id,
                "trial_short": trial_id[:8],
                "task": task,
                "ts": _now(),
            }
            try:
                extraction_run_id = latest_extract.get(trial_id)
                if args.stage in ("extract", "both"):
                    if extraction_run_id and args.skip_existing:
                        row["extract"] = "skipped_existing"
                    else:
                        extraction_run_id = extract_trajectory(db, client, trial_id)
                        latest_extract[trial_id] = extraction_run_id
                        row["extract"] = "ok"
                        row["extraction_run_id"] = extraction_run_id
                        usage = db.get_run_usage(extraction_run_id)
                        row["extract_usage"] = usage

                if args.stage in ("stage-c", "both"):
                    if not extraction_run_id:
                        raise RuntimeError("no extraction_run_id for stage-c")
                    if extraction_run_id in labeled_by_extract and args.skip_existing:
                        row["stage_c"] = "skipped_existing"
                        row["stage_c_run_id"] = labeled_by_extract[extraction_run_id]
                    else:
                        stage_c_id = build_stage_c_run(
                            db, extraction_run_id, label=True, llm=client
                        )
                        labeled_by_extract[extraction_run_id] = stage_c_id
                        row["stage_c"] = "ok"
                        row["stage_c_run_id"] = stage_c_id
                row["status"] = "ok"
            except Exception as exc:
                row["status"] = "error"
                row["error"] = f"{type(exc).__name__}: {exc}"
                row["traceback"] = traceback.format_exc()
            print(json.dumps({k: v for k, v in row.items() if k != "traceback"}), flush=True)
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            results.append(row)

        summary = {
            "finished_at": _now(),
            "ok": sum(1 for r in results if r.get("status") == "ok"),
            "error": sum(1 for r in results if r.get("status") == "error"),
            "n": len(results),
        }
        print(json.dumps(summary), flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"summary": summary}, ensure_ascii=False) + "\n")
        return 0 if summary["error"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
