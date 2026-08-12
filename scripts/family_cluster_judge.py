#!/usr/bin/env python3
"""Family-wide HAC + Qwen polarity merge judge (lux GPU).

Pools embedded stage_d_embeddings, complete-linkage cut at --threshold, then
judges each multi-member cluster for polarity affectness. Writes JSON only
(no DB freeze).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from skillgraph.db import Database
from skillgraph.graph.cluster import cluster_embeddings, cluster_stats
from skillgraph.graph.embed import unpack_vector
from skillgraph.graph.merge_judge import (
    DEFAULT_MERGE_JUDGE_MODEL,
    DEFAULT_SAME_STATE_K,
    DEFAULT_SAME_STATE_MAX_DIST,
    DEFAULT_SAME_STATE_VOTE_THRESHOLD,
    MergeMember,
    QwenMergeJudge,
    refine_clusters,
)
from skillgraph.graph.prompts_merge_judge import (
    MERGE_POLARITY_JUDGE_VERSION,
    SAME_STATE_MERGE_VERSION,
)


def _load_family_uniques(
    db: Database,
) -> tuple[list[str], list[list[float]], list[str], list[str | None]]:
    rows = db.rows(
        """
        SELECT e.content_hash, e.label, e.vector, e.created_at, e.run_id,
               e.local_sigma_id, l.source_summary
        FROM stage_d_embeddings e
        JOIN stage_d_runs r ON r.id = e.run_id
        JOIN stage_c_runs c ON c.id = r.stage_c_run_id
        LEFT JOIN stage_c_scenario_labels l
          ON l.run_id = c.id AND l.local_sigma_id = e.local_sigma_id
        WHERE r.status = 'embedded'
        ORDER BY e.created_at, e.content_hash, e.run_id
        """
    )
    by_hash: dict[str, dict[str, Any]] = {}
    for row in rows:
        h = row["content_hash"]
        if h not in by_hash:
            by_hash[h] = {
                "label": row["label"],
                "vector": unpack_vector(row["vector"]),
                "local": (row["source_summary"] or None),
            }
        elif by_hash[h]["local"] is None and row["source_summary"]:
            by_hash[h]["local"] = row["source_summary"]
    ordered = list(by_hash.keys())
    vectors = [by_hash[h]["vector"] for h in ordered]
    labels = [by_hash[h]["label"] for h in ordered]
    locals_ = [by_hash[h]["local"] for h in ordered]
    return ordered, vectors, labels, locals_


def _clusters_payload(
    *,
    hashes: list[str],
    labels: list[str],
    locals_: list[str | None],
    cluster_labels: list[int],
) -> list[dict[str, Any]]:
    members: dict[int, list[int]] = defaultdict(list)
    for i, cid in enumerate(cluster_labels):
        members[int(cid)].append(i)
    out: list[dict[str, Any]] = []
    for cid, idxs in sorted(members.items(), key=lambda x: (-len(x[1]), x[0])):
        out.append(
            {
                "cluster_label": cid,
                "size": len(idxs),
                "members": [
                    {
                        "content_hash": hashes[i],
                        "label": labels[i],
                        "local": locals_[i],
                    }
                    for i in idxs
                ],
            }
        )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db",
        default="data/path_tracing_analytic_v4_old24.sqlite",
        help="SQLite with embedded Stage D runs",
    )
    parser.add_argument(
        "--out",
        default="output/path_tracing_v4_old24_cluster_judge.json",
        help="JSON report path",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.10,
        help="Complete-linkage distance cut (default 0.10)",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MERGE_JUDGE_MODEL,
        help="HF causal LM id for polarity judge",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="cuda / cpu (default: cuda if available)",
    )
    parser.add_argument(
        "--skip-judge",
        action="store_true",
        help="HAC only (debug; no model load)",
    )
    parser.add_argument(
        "--same-state",
        action="store_true",
        help="Enable same-state recall pass (false-split repair; default off)",
    )
    parser.add_argument(
        "--same-state-max-dist",
        type=float,
        default=DEFAULT_SAME_STATE_MAX_DIST,
        help="Max centroid distance (1-cos) to consider same-state (default 0.12)",
    )
    parser.add_argument(
        "--same-state-k",
        type=int,
        default=DEFAULT_SAME_STATE_K,
        help="Unused in v2 (kept for compat)",
    )
    parser.add_argument(
        "--same-state-vote-threshold",
        type=float,
        default=DEFAULT_SAME_STATE_VOTE_THRESHOLD,
        help=(
            "Each small-cluster member must merge with ≥ this fraction of the "
            "large cluster (default 0.8)"
        ),
    )
    args = parser.parse_args()

    db_path = Path(args.db)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with Database(str(db_path)) as db:
        n_runs = db.rows(
            "SELECT COUNT(*) AS n FROM stage_d_runs WHERE status='embedded'"
        )[0]["n"]
        hashes, vectors, labels, locals_ = _load_family_uniques(db)

    if not hashes:
        raise SystemExit(f"No embedded stage_d_embeddings in {db_path}")

    hac = cluster_embeddings(
        vectors,
        distance_threshold=float(args.threshold),
        coarse=False,
        node_labels=labels,
        content_hashes=hashes,
    )
    pre_stats = cluster_stats(hac.cluster_labels).to_dict()

    members = [
        MergeMember(
            label=labels[i],
            local=locals_[i],
            content_hash=hashes[i],
            index=i,
        )
        for i in range(len(hashes))
    ]

    if args.skip_judge:
        refined_labels = list(hac.cluster_labels)
        refine_meta: dict[str, Any] = {
            "skipped": True,
            "n_hac_clusters": pre_stats["n_clusters"],
            "n_multi_judged": 0,
            "n_split": 0,
            "n_merge_kept": 0,
            "n_reattached": 0,
            "same_state": {"enabled": False, "n_candidates": 0, "n_considered": 0, "n_merged": 0},
            "n_final_clusters": pre_stats["n_clusters"],
            "calls": [],
        }
    else:
        mat = np.asarray(vectors, dtype=np.float64)
        # L2-normalize so cos distance matches Stage D
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        mat = mat / np.clip(norms, 1e-12, None)
        sims = np.clip(mat @ mat.T, -1.0, 1.0)
        dist = (1.0 - sims).tolist()
        judge = QwenMergeJudge(model_id=args.model, device=args.device)
        refined = refine_clusters(
            members=members,
            hac_labels=hac.cluster_labels,
            judge=judge,
            distance_matrix=dist,
            distance_threshold=float(args.threshold),
            enable_same_state=bool(args.same_state),
            same_state_max_dist=float(args.same_state_max_dist),
            same_state_k=int(args.same_state_k),
            same_state_vote_threshold=float(args.same_state_vote_threshold),
            vectors=mat.tolist(),
        )
        refined_labels = refined.cluster_labels
        refine_meta = refined.to_dict()
        refine_meta["skipped"] = False
        refine_meta["model_id"] = judge.model_id

    post_stats = cluster_stats(refined_labels).to_dict()

    report = {
        "schema": "skillgraph.family-cluster-judge.v1",
        "db": str(db_path),
        "distance_threshold": float(args.threshold),
        "judge_prompt_version": MERGE_POLARITY_JUDGE_VERSION,
        "same_state_prompt_version": SAME_STATE_MERGE_VERSION,
        "n_embedded_stage_d_runs": int(n_runs),
        "n_unique_hashes": len(hashes),
        "pre_judge_stats": pre_stats,
        "post_judge_stats": post_stats,
        "refine": refine_meta,
        "hac_clusters": _clusters_payload(
            hashes=hashes,
            labels=labels,
            locals_=locals_,
            cluster_labels=list(hac.cluster_labels),
        ),
        "final_clusters": _clusters_payload(
            hashes=hashes,
            labels=labels,
            locals_=locals_,
            cluster_labels=refined_labels,
        ),
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n")

    print(
        json.dumps(
            {
                "wrote": str(out_path),
                "n_unique": len(hashes),
                "threshold": float(args.threshold),
                "pre_clusters": pre_stats["n_clusters"],
                "post_clusters": post_stats["n_clusters"],
                "n_split": refine_meta.get("n_split"),
                "n_merge_kept": refine_meta.get("n_merge_kept"),
                "n_reattached": refine_meta.get("n_reattached"),
                "same_state": refine_meta.get("same_state"),
                "judge_calls": len(refine_meta.get("calls") or []),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
