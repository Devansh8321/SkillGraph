#!/usr/bin/env python3
"""Family-wide Stage D cluster threshold sweep (pooled unique embeddings).

Pools all status=embedded stage_d_embeddings, dedupes by content_hash, then runs
complete-linkage HAC across a threshold list. Writes per-t stats plus a polarity
audit (primary output/PPM absent mixed with present in the same cluster).

This does not persist cluster assignments — use it to pick t, then freeze later.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from skillgraph.db import Database
from skillgraph.graph.cluster import cluster_embeddings, cluster_stats
from skillgraph.graph.embed import unpack_vector

DEFAULT_THRESHOLDS = (0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25)

# Same heuristic as the v4 semantic analysis (output/PPM polarity).
_ABSENT_MARKERS = (
    "output absent",
    "ppm absent",
    "outputs absent",
    "render output absent",
    "output ppm absent",
    "unrendered",
)
_PRESENT_MARKERS = (
    "output present",
    "ppm present",
    "outputs present",
    "render output present",
    "output ppm present",
    "outputs valid",
)


def _output_polarity(label: str) -> str | None:
    """Return 'absent', 'present', or None if not a primary output/PPM polarity label."""
    lab = label.lower()
    if any(k in lab for k in _ABSENT_MARKERS):
        return "absent"
    if any(k in lab for k in _PRESENT_MARKERS) and "absent" not in lab:
        return "present"
    return None


def _load_family_uniques(db: Database) -> tuple[list[str], list[list[float]], list[str]]:
    """Load embeddings from embedded Stage D runs; one vector+label per content_hash."""
    rows = db.rows(
        """
        SELECT e.content_hash, e.label, e.vector, e.created_at, e.run_id
        FROM stage_d_embeddings e
        JOIN stage_d_runs r ON r.id = e.run_id
        WHERE r.status = 'embedded'
        ORDER BY e.created_at, e.content_hash, e.run_id
        """
    )
    by_hash: dict[str, dict[str, Any]] = {}
    for row in rows:
        h = row["content_hash"]
        if h in by_hash:
            continue
        by_hash[h] = {
            "label": row["label"],
            "vector": unpack_vector(row["vector"]),
        }
    ordered = list(by_hash.keys())
    vectors = [by_hash[h]["vector"] for h in ordered]
    labels = [by_hash[h]["label"] for h in ordered]
    return ordered, vectors, labels


def _sample_clusters(
    *,
    labels_text: list[str],
    cluster_labels: list[int],
    sample_clusters: int,
) -> list[dict[str, Any]]:
    if sample_clusters <= 0:
        return []
    members: dict[int, list[str]] = defaultdict(list)
    for text, cid in zip(labels_text, cluster_labels, strict=True):
        members[int(cid)].append(text)
    ranked = sorted(
        members.items(),
        key=lambda item: (-min(len(item[1]), 5), -len(item[1]), item[0]),
    )
    samples: list[dict[str, Any]] = []
    for cid, texts in ranked[:sample_clusters]:
        samples.append(
            {
                "cluster_label": cid,
                "size": len(texts),
                "example_labels": texts[:8],
            }
        )
    return samples


def _polarity_audit(
    *,
    labels_text: list[str],
    cluster_labels: list[int],
    max_flagged: int = 20,
) -> dict[str, Any]:
    """Flag clusters that mix primary output/PPM absent with present."""
    by_cluster: dict[int, list[str]] = defaultdict(list)
    for text, cid in zip(labels_text, cluster_labels, strict=True):
        by_cluster[int(cid)].append(text)

    flagged: list[dict[str, Any]] = []
    n_absent = n_present = 0
    for text in labels_text:
        pol = _output_polarity(text)
        if pol == "absent":
            n_absent += 1
        elif pol == "present":
            n_present += 1

    for cid, texts in sorted(by_cluster.items(), key=lambda x: (-len(x[1]), x[0])):
        absent = [t for t in texts if _output_polarity(t) == "absent"]
        present = [t for t in texts if _output_polarity(t) == "present"]
        if not absent or not present:
            continue
        flagged.append(
            {
                "cluster_label": cid,
                "size": len(texts),
                "n_absent": len(absent),
                "n_present": len(present),
                "absent_labels": absent[:6],
                "present_labels": present[:6],
                "all_labels": texts[:12],
            }
        )

    flagged.sort(key=lambda item: (-(item["n_absent"] + item["n_present"]), -item["size"]))
    return {
        "n_labels_output_absent": n_absent,
        "n_labels_output_present": n_present,
        "n_hard_polarity_mix_clusters": len(flagged),
        "hard_polarity_mix_clusters": flagged[:max_flagged],
    }


def sweep(
    *,
    db_path: Path,
    thresholds: list[float],
    sample_clusters: int,
) -> dict[str, Any]:
    with Database(str(db_path)) as db:
        embedded_runs = db.rows(
            "SELECT COUNT(*) AS n FROM stage_d_runs WHERE status='embedded'"
        )[0]["n"]
        ordered_hashes, vectors, labels_text = _load_family_uniques(db)

    if not ordered_hashes:
        raise SystemExit(f"No embedded stage_d_embeddings in {db_path}")

    results: list[dict[str, Any]] = []
    for t in thresholds:
        result = cluster_embeddings(
            vectors,
            distance_threshold=float(t),
            coarse=False,
            node_labels=labels_text,
            content_hashes=ordered_hashes,
        )
        stats = cluster_stats(result.cluster_labels).to_dict()
        audit = _polarity_audit(
            labels_text=labels_text,
            cluster_labels=result.cluster_labels,
        )
        results.append(
            {
                "distance_threshold": float(t),
                "coarse": False,
                **stats,
                "sample_clusters": _sample_clusters(
                    labels_text=labels_text,
                    cluster_labels=result.cluster_labels,
                    sample_clusters=sample_clusters,
                ),
                "polarity_audit": audit,
            }
        )

    return {
        "schema": "skillgraph.family-cluster-sweep.v1",
        "db": str(db_path),
        "n_embedded_stage_d_runs": int(embedded_runs),
        "n_unique_hashes": len(ordered_hashes),
        "thresholds": [float(t) for t in thresholds],
        "results": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db",
        default="data/path_tracing_analytic_v4_old24.sqlite",
        help="SQLite DB with old family embeddings",
    )
    parser.add_argument(
        "--out",
        default="output/path_tracing_v4_old24_cluster_sweep.json",
        help="JSON report path",
    )
    parser.add_argument(
        "--thresholds",
        default=",".join(str(t) for t in DEFAULT_THRESHOLDS),
        help="Comma-separated distance thresholds (1-cos)",
    )
    parser.add_argument(
        "--sample-clusters",
        type=int,
        default=8,
        help="Sample clusters per threshold for label inspection",
    )
    args = parser.parse_args()

    thresholds = [float(x.strip()) for x in args.thresholds.split(",") if x.strip()]
    if not thresholds:
        raise SystemExit("thresholds must be non-empty")

    db_path = Path(args.db)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    report = sweep(
        db_path=db_path,
        thresholds=thresholds,
        sample_clusters=args.sample_clusters,
    )
    out_path.write_text(json.dumps(report, indent=2) + "\n")

    print(
        json.dumps(
            {
                "wrote": str(out_path),
                "n_unique_hashes": report["n_unique_hashes"],
                "n_embedded_stage_d_runs": report["n_embedded_stage_d_runs"],
                "summary": [
                    {
                        "t": r["distance_threshold"],
                        "n_clusters": r["n_clusters"],
                        "singleton_rate": r["singleton_rate"],
                        "largest_cluster": r["largest_cluster"],
                        "hard_polarity_mixes": r["polarity_audit"][
                            "n_hard_polarity_mix_clusters"
                        ],
                    }
                    for r in report["results"]
                ],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
