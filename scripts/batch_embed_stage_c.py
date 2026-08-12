#!/usr/bin/env python3
"""Batch Stage D Phase 1 embeds for all labeled Stage C runs (load Harrier once)."""

from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

from skillgraph.db import Database
from skillgraph.graph.embed import HarrierEmbedder
from skillgraph.graph.models import StageDConfig
from skillgraph.graph.stage_d_pipeline import embed_stage_c_run


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="data/path_tracing_analytic.sqlite")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--log",
        default="output/path_tracing_analytic_stage_d_log.jsonl",
    )
    args = parser.parse_args()
    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    config = StageDConfig(batch_size=args.batch_size, device=args.device)
    embedder = HarrierEmbedder(
        batch_size=config.batch_size,
        device=config.device,
    )
    print(
        json.dumps(
            {
                "embedder": {
                    "model": embedder.model_id,
                    "device": embedder.device,
                    "batch_size": embedder.batch_size,
                }
            }
        ),
        flush=True,
    )

    with Database(args.db) as db:
        stage_c_ids = [
            r["id"]
            for r in db.rows(
                "SELECT id FROM stage_c_runs WHERE status='labeled' ORDER BY started_at"
            )
        ]
        already = {
            r["stage_c_run_id"]
            for r in db.rows(
                "SELECT stage_c_run_id FROM stage_d_runs WHERE status='embedded'"
            )
        }
        print(
            json.dumps(
                {
                    "labeled_stage_c": len(stage_c_ids),
                    "already_embedded": len(already & set(stage_c_ids)),
                }
            ),
            flush=True,
        )

        results = []
        for i, stage_c_id in enumerate(stage_c_ids, 1):
            if stage_c_id in already:
                row = {
                    "i": i,
                    "stage_c_run_id": stage_c_id,
                    "status": "skipped_already_embedded",
                }
                print(json.dumps(row), flush=True)
                results.append(row)
                with log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row) + "\n")
                continue
            print(
                json.dumps(
                    {"i": i, "stage_c_run_id": stage_c_id, "status": "starting"}
                ),
                flush=True,
            )
            try:
                run_id = embed_stage_c_run(
                    db, stage_c_id, embedder, config=config
                )
                stage_d = db.get_stage_d_run(run_id)
                row = {
                    "i": i,
                    "stage_c_run_id": stage_c_id,
                    "stage_d_run_id": run_id,
                    "status": stage_d.status if stage_d else "missing",
                    "embedding_count": len(stage_d.embeddings) if stage_d else 0,
                    "unique_hashes": stage_d.unique_hashes if stage_d else 0,
                    "dim": stage_d.dim if stage_d else None,
                    "error": stage_d.error if stage_d else None,
                }
            except Exception as exc:
                row = {
                    "i": i,
                    "stage_c_run_id": stage_c_id,
                    "status": "failed_exception",
                    "error": str(exc)[:500],
                    "traceback": traceback.format_exc()[-800:],
                }
            print(
                json.dumps({k: row[k] for k in row if k != "traceback"}),
                flush=True,
            )
            results.append(row)
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")

        ok = sum(
            1
            for r in results
            if r.get("status") in {"embedded", "skipped_already_embedded"}
        )
        failed = [
            r
            for r in results
            if r.get("status") not in {"embedded", "skipped_already_embedded"}
        ]
        print(
            json.dumps(
                {
                    "summary": {
                        "processed": len(results),
                        "ok_or_skipped": ok,
                        "failed": len(failed),
                        "failed_stage_c": [r["stage_c_run_id"] for r in failed],
                    }
                },
                indent=2,
            ),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
