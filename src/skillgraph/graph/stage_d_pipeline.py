from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from skillgraph.util import digest, now_iso

from .cluster import (
    cluster_embeddings,
    cluster_stats,
    format_cluster_id,
    format_louvain_bucket_id,
)
from .embed import Embedder, embed_labels
from .embed_prompts import (
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_EMBEDDING_MODEL,
    SCENARIO_EMBED_PROMPT_TEMPLATE_ID,
)
from .models import (
    ClusterAssignment,
    ClusterEdge,
    ScenarioEmbedding,
    StageDClusterConfig,
    StageDClusterRun,
    StageDConfig,
    StageDRun,
)

if TYPE_CHECKING:
    from skillgraph.db import Database


def embed_stage_c_run(
    db: Database,
    stage_c_run_id: str,
    embedder: Embedder,
    *,
    config: StageDConfig | None = None,
) -> str:
    """Phase 1: embed Stage C labels; persist vectors. No clustering."""
    config = config or StageDConfig()
    stage_c = db.get_stage_c_run(stage_c_run_id)
    if stage_c is None:
        raise KeyError(f"Unknown Stage C run: {stage_c_run_id}")
    if stage_c.status != "labeled":
        raise ValueError(
            f"Stage C run {stage_c_run_id} status is {stage_c.status!r}; "
            "need status='labeled'"
        )
    if not stage_c.labels:
        raise ValueError(f"Stage C run {stage_c_run_id} has no labels")

    run_id = f"staged_{digest({'stage_c': stage_c_run_id, 'time': now_iso()})}"
    model_id = getattr(embedder, "model_id", DEFAULT_EMBEDDING_MODEL)
    dim = int(getattr(embedder, "dim", DEFAULT_EMBEDDING_DIM))

    db.create_stage_d_run(
        run_id=run_id,
        stage_c_run_id=stage_c_run_id,
        embedding_model=str(model_id),
        prompt_template_id=SCENARIO_EMBED_PROMPT_TEMPLATE_ID,
        dim=dim,
        config=config,
    )
    try:
        # Preserve label order; encode unique content_hash once.
        by_hash: dict[str, list[int]] = {}
        ordered_hashes: list[str] = []
        for index, label in enumerate(stage_c.labels):
            if label.content_hash not in by_hash:
                by_hash[label.content_hash] = []
                ordered_hashes.append(label.content_hash)
            by_hash[label.content_hash].append(index)

        unique_labels = [
            stage_c.labels[by_hash[h][0]].label for h in ordered_hashes
        ]
        vectors = embed_labels(unique_labels, embedder)
        if len(vectors) != len(ordered_hashes):
            raise RuntimeError(
                f"embedder returned {len(vectors)} vectors for {len(ordered_hashes)} texts"
            )
        if vectors:
            dim = len(vectors[0])

        vector_by_hash = {
            content_hash: tuple(vector)
            for content_hash, vector in zip(ordered_hashes, vectors, strict=True)
        }

        rows: list[ScenarioEmbedding] = []
        for label in stage_c.labels:
            rows.append(
                ScenarioEmbedding(
                    local_sigma_id=label.local_sigma_id,
                    content_hash=label.content_hash,
                    label=label.label,
                    role=label.role,
                    vector=vector_by_hash[label.content_hash],
                )
            )

        db.insert_stage_d_embeddings(run_id, rows)
        db.update_stage_d_dim(run_id, dim)
        db.set_stage_d_status(run_id, "embedded")
    except Exception as exc:
        db.set_stage_d_status(run_id, "failed", str(exc))
        raise
    return run_id


def get_stage_d_run(db: Database, run_id: str) -> StageDRun | None:
    return db.get_stage_d_run(run_id)


def _unique_embedding_rows(
    embeddings: list[ScenarioEmbedding],
) -> tuple[list[str], list[list[float]], dict[str, list[ScenarioEmbedding]]]:
    by_hash: dict[str, list[ScenarioEmbedding]] = defaultdict(list)
    ordered_hashes: list[str] = []
    for item in embeddings:
        if item.content_hash not in by_hash:
            ordered_hashes.append(item.content_hash)
        by_hash[item.content_hash].append(item)
    vectors = [list(by_hash[h][0].vector) for h in ordered_hashes]
    return ordered_hashes, vectors, by_hash


def _sample_clusters_for_inspect(
    *,
    ordered_hashes: list[str],
    cluster_labels: list[int],
    by_hash: dict[str, list[ScenarioEmbedding]],
    sample_clusters: int,
) -> list[dict[str, Any]]:
    if sample_clusters <= 0:
        return []
    members: dict[int, list[str]] = defaultdict(list)
    for content_hash, label in zip(ordered_hashes, cluster_labels, strict=True):
        members[int(label)].append(by_hash[content_hash][0].label)
    # Prefer mid-sized clusters for inspection, then largest.
    ranked = sorted(
        members.items(),
        key=lambda item: (-min(len(item[1]), 5), -len(item[1]), item[0]),
    )
    samples: list[dict[str, Any]] = []
    for label, labels_text in ranked[:sample_clusters]:
        samples.append(
            {
                "cluster_label": label,
                "size": len(labels_text),
                "example_labels": labels_text[:8],
            }
        )
    return samples


def sweep_cluster_thresholds(
    db: Database,
    stage_d_run_id: str,
    thresholds: list[float],
    *,
    knn_k: int = 15,
    louvain_resolution: float = 1.0,
    seed: int = 0,
    coarse: bool = False,
    sample_clusters: int = 5,
) -> list[dict[str, Any]]:
    """Compute cluster stats for each threshold (no persistence)."""
    stage_d = db.get_stage_d_run(stage_d_run_id)
    if stage_d is None:
        raise KeyError(f"Unknown Stage D run: {stage_d_run_id}")
    if stage_d.status != "embedded":
        raise ValueError(
            f"Stage D run {stage_d_run_id} status is {stage_d.status!r}; "
            "need status='embedded'"
        )
    if not stage_d.embeddings:
        raise ValueError(f"Stage D run {stage_d_run_id} has no embeddings")
    if not thresholds:
        raise ValueError("thresholds must be non-empty")

    ordered_hashes, vectors, by_hash = _unique_embedding_rows(stage_d.embeddings)
    rows: list[dict[str, Any]] = []
    for threshold in thresholds:
        node_labels = [by_hash[h][0].label for h in ordered_hashes]
        result = cluster_embeddings(
            vectors,
            knn_k=knn_k,
            distance_threshold=float(threshold),
            louvain_resolution=louvain_resolution,
            seed=seed,
            coarse=coarse,
            node_labels=node_labels,
            content_hashes=ordered_hashes,
        )
        stats = cluster_stats(result.cluster_labels)
        payload = stats.to_dict()
        payload["distance_threshold"] = float(threshold)
        payload["coarse"] = bool(coarse)
        payload["knn_k"] = knn_k
        payload["louvain_resolution"] = louvain_resolution
        payload["sample_clusters"] = _sample_clusters_for_inspect(
            ordered_hashes=ordered_hashes,
            cluster_labels=result.cluster_labels,
            by_hash=by_hash,
            sample_clusters=sample_clusters,
        )
        # Compact step summary for inspection (full viz persisted on cluster-scenarios).
        payload["viz_summary"] = {
            "schema": result.viz.get("schema"),
            "coarse": bool(coarse),
            "knn_edges": (result.viz.get("knn") or {}).get("edge_count", 0),
            "louvain_buckets": len((result.viz.get("louvain") or {}).get("buckets") or []),
            "steps": [step.get("id") for step in (result.viz.get("steps") or [])],
        }
        rows.append(payload)
    return rows


def cluster_stage_d_run(
    db: Database,
    stage_d_run_id: str,
    *,
    config: StageDClusterConfig,
) -> str:
    """Phase 2: Louvain → complete-linkage; persist assignments + projected edges."""
    stage_d = db.get_stage_d_run(stage_d_run_id)
    if stage_d is None:
        raise KeyError(f"Unknown Stage D run: {stage_d_run_id}")
    if stage_d.status != "embedded":
        raise ValueError(
            f"Stage D run {stage_d_run_id} status is {stage_d.status!r}; "
            "need status='embedded'"
        )
    if not stage_d.embeddings:
        raise ValueError(f"Stage D run {stage_d_run_id} has no embeddings")

    run_id = f"stagedc_{digest({'stage_d': stage_d_run_id, 'time': now_iso(), 'cfg': config.to_dict()})}"
    db.create_stage_d_cluster_run(
        run_id=run_id, stage_d_run_id=stage_d_run_id, config=config
    )
    try:
        ordered_hashes, vectors, by_hash = _unique_embedding_rows(stage_d.embeddings)
        node_labels = [by_hash[h][0].label for h in ordered_hashes]
        result = cluster_embeddings(
            vectors,
            knn_k=config.knn_k,
            distance_threshold=config.distance_threshold,
            louvain_resolution=config.louvain_resolution,
            seed=config.seed,
            coarse=config.coarse,
            node_labels=node_labels,
            content_hashes=ordered_hashes,
        )
        run_short = digest(run_id)[:8]
        assignments: list[ClusterAssignment] = []
        for content_hash, cluster_label, bucket_label in zip(
            ordered_hashes,
            result.cluster_labels,
            result.louvain_bucket_labels,
            strict=True,
        ):
            cluster_id = format_cluster_id(run_short, cluster_label)
            bucket_id = format_louvain_bucket_id(run_short, bucket_label)
            for item in by_hash[content_hash]:
                assignments.append(
                    ClusterAssignment(
                        local_sigma_id=item.local_sigma_id,
                        cluster_id=cluster_id,
                        content_hash=content_hash,
                        label=item.label,
                        role=item.role,
                        louvain_bucket_id=bucket_id,
                    )
                )

        sigma_to_cluster = {
            item.local_sigma_id: item.cluster_id for item in assignments
        }
        stage_c = db.get_stage_c_run(stage_d.stage_c_run_id)
        if stage_c is None:
            raise KeyError(f"Missing Stage C run {stage_d.stage_c_run_id}")
        cluster_edges: list[ClusterEdge] = []
        for edge in stage_c.edges:
            pre = sigma_to_cluster.get(edge.sigma_pre_id)
            post = sigma_to_cluster.get(edge.sigma_post_id)
            if pre is None or post is None:
                continue
            cluster_edges.append(
                ClusterEdge(
                    edge_id=edge.edge_id,
                    local_kappa_id=edge.skill_id,
                    cluster_pre_id=pre,
                    cluster_post_id=post,
                )
            )

        stats = cluster_stats(result.cluster_labels)
        viz = dict(result.viz)
        viz["run_id"] = run_id
        viz["stage_d_run_id"] = stage_d_run_id
        db.insert_stage_d_cluster_assignments(run_id, assignments)
        db.insert_stage_d_cluster_edges(run_id, cluster_edges)
        db.finish_stage_d_cluster_run(
            run_id,
            status="clustered",
            n_unique=stats.n_unique,
            n_clusters=stats.n_clusters,
            viz=viz,
        )
    except Exception as exc:
        db.finish_stage_d_cluster_run(run_id, status="failed", error=str(exc))
        raise
    return run_id


def export_cluster_viz(
    db: Database,
    cluster_run_id: str,
    out_dir: str | Path,
) -> dict[str, str]:
    """Write persisted viz JSON + HTML for a cluster run."""
    from .cluster_viz import write_cluster_viz

    cluster_run = db.get_stage_d_cluster_run(cluster_run_id)
    if cluster_run is None:
        raise KeyError(f"Unknown Stage D cluster run: {cluster_run_id}")
    if not cluster_run.viz:
        raise ValueError(
            f"Cluster run {cluster_run_id} has no viz_json; re-run cluster-scenarios"
        )
    return write_cluster_viz(
        cluster_run.viz, Path(out_dir), run_id=cluster_run_id
    )


def get_stage_d_cluster_run(db: Database, run_id: str) -> StageDClusterRun | None:
    return db.get_stage_d_cluster_run(run_id)
