from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from skillgraph.extract.models import Scenario, SkillExtraction


@dataclass(frozen=True)
class EdgeInstance:
    """One local skill transition: σ_pre --κ--> σ_post."""

    edge_id: str
    extraction_run_id: str
    trial_id: str
    turn_index: int
    turn_id: str | None
    sigma_pre_id: str
    skill_id: str
    sigma_post_id: str
    sigma_pre: Scenario
    skill: SkillExtraction
    sigma_post: Scenario
    family_key: str | None = None  # temporary: task_id until seed_id exists

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "extraction_run_id": self.extraction_run_id,
            "trial_id": self.trial_id,
            "turn_index": self.turn_index,
            "turn_id": self.turn_id,
            "sigma_pre_id": self.sigma_pre_id,
            "skill_id": self.skill_id,
            "sigma_post_id": self.sigma_post_id,
            "sigma_pre": self.sigma_pre.to_dict(),
            "skill": self.skill.to_dict(),
            "sigma_post": self.sigma_post.to_dict(),
            "family_key": self.family_key,
        }


@dataclass(frozen=True)
class ScenarioLabel:
    """Stage C: ≤15-word state label for a local scenario."""

    local_sigma_id: str
    label: str
    role: str  # pre | post
    content_hash: str
    source_summary: str | None = None
    scenario: Scenario | None = None
    request: dict[str, Any] | None = None
    response: dict[str, Any] | None = None
    error: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "local_sigma_id": self.local_sigma_id,
            "label": self.label,
            "role": self.role,
            "content_hash": self.content_hash,
            "source_summary": self.source_summary,
        }
        if self.scenario is not None:
            payload["scenario"] = self.scenario.to_dict()
        if self.prompt_tokens is not None:
            payload["prompt_tokens"] = self.prompt_tokens
        if self.completion_tokens is not None:
            payload["completion_tokens"] = self.completion_tokens
        if self.total_tokens is not None:
            payload["total_tokens"] = self.total_tokens
        if self.error is not None:
            payload["error"] = self.error
        return payload


@dataclass(frozen=True)
class ClusterAssignment:
    """Stage D Phase 2: local scenario → cluster after embedding."""

    local_sigma_id: str
    cluster_id: str
    content_hash: str
    label: str
    role: str
    louvain_bucket_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "local_sigma_id": self.local_sigma_id,
            "cluster_id": self.cluster_id,
            "content_hash": self.content_hash,
            "label": self.label,
            "role": self.role,
            "louvain_bucket_id": self.louvain_bucket_id,
        }


@dataclass(frozen=True)
class ClusterEdge:
    """Stage C edge projected onto cluster endpoints."""

    edge_id: str
    local_kappa_id: str
    cluster_pre_id: str
    cluster_post_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "local_kappa_id": self.local_kappa_id,
            "cluster_pre_id": self.cluster_pre_id,
            "cluster_post_id": self.cluster_post_id,
        }


@dataclass
class StageDClusterConfig:
    """Stage D Phase 2 clustering knobs. Default = global HAC; coarse = kNN→Louvain."""

    knn_k: int = 15
    distance_threshold: float = 0.0  # must be set explicitly by CLI
    louvain_resolution: float = 1.0
    seed: int = 0
    coarse: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "coarse": self.coarse,
            "knn_k": self.knn_k,
            "distance_threshold": self.distance_threshold,
            "louvain_resolution": self.louvain_resolution,
            "seed": self.seed,
        }


@dataclass
class StageDClusterRun:
    run_id: str
    stage_d_run_id: str
    status: str
    knn_k: int
    distance_threshold: float
    louvain_resolution: float
    n_unique: int = 0
    n_clusters: int = 0
    coarse: bool = False
    assignments: list[ClusterAssignment] = field(default_factory=list)
    edges: list[ClusterEdge] = field(default_factory=list)
    viz: dict[str, Any] | None = None
    error: str | None = None

    def to_dict(self, *, include_viz: bool = False) -> dict[str, Any]:
        sizes: dict[str, int] = {}
        for item in self.assignments:
            sizes[item.cluster_id] = sizes.get(item.cluster_id, 0) + 1
        singletons = sum(1 for size in sizes.values() if size == 1)
        payload: dict[str, Any] = {
            "run_id": self.run_id,
            "stage_d_run_id": self.stage_d_run_id,
            "status": self.status,
            "coarse": self.coarse,
            "knn_k": self.knn_k,
            "distance_threshold": self.distance_threshold,
            "louvain_resolution": self.louvain_resolution,
            "n_unique": self.n_unique,
            "n_clusters": self.n_clusters,
            "assignment_count": len(self.assignments),
            "edge_count": len(self.edges),
            "singleton_count": singletons,
            "singleton_rate": round(singletons / len(sizes), 4) if sizes else 0.0,
            "has_viz": self.viz is not None,
            "error": self.error,
            "assignments": [item.to_dict() for item in self.assignments],
            "edges": [edge.to_dict() for edge in self.edges],
        }
        if include_viz and self.viz is not None:
            payload["viz"] = self.viz
        return payload


@dataclass(frozen=True)
class BridgeCount:
    """Stage E: directed support between scenario clusters (v1: one bucket per pair)."""

    cluster_pre_id: str
    cluster_post_id: str
    kappa_sig: str
    count: int
    exemplar_skill_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "cluster_pre_id": self.cluster_pre_id,
            "cluster_post_id": self.cluster_post_id,
            "kappa_sig": self.kappa_sig,
            "count": self.count,
            "exemplar_skill_ids": list(self.exemplar_skill_ids),
        }


@dataclass(frozen=True)
class GlobalSkill:
    """Stage E: standardized catalog skill on a cluster→cluster bridge."""

    global_skill_id: str
    cluster_pre_id: str
    cluster_post_id: str
    kappa_sig: str
    description: str
    support: int
    exemplar_skill_ids: tuple[str, ...] = ()
    name: str | None = None
    failed: bool = False

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "global_skill_id": self.global_skill_id,
            "cluster_pre_id": self.cluster_pre_id,
            "cluster_post_id": self.cluster_post_id,
            "kappa_sig": self.kappa_sig,
            "description": self.description,
            "support": self.support,
            "exemplar_skill_ids": list(self.exemplar_skill_ids),
            "failed": self.failed,
        }
        if self.name is not None:
            payload["name"] = self.name
        return payload


KAPPA_SIG_OUTBOUND_PAIR = "outbound_pair"


@dataclass
class StageCConfig:
    """Stage C run config (edges + labels). Embed/cluster knobs belong in Stage D."""

    family_key: str | None = None
    validation_retries: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "family_key": self.family_key,
            "validation_retries": self.validation_retries,
        }


@dataclass
class StageCRun:
    run_id: str
    extraction_run_id: str
    trial_id: str
    status: str
    edges: list[EdgeInstance] = field(default_factory=list)
    labels: list[ScenarioLabel] = field(default_factory=list)
    error: str | None = None

    def label_usage(self) -> dict[str, int]:
        prompt = sum(int(item.prompt_tokens or 0) for item in self.labels)
        completion = sum(int(item.completion_tokens or 0) for item in self.labels)
        # Count unique content hashes that paid for an LLM call (first row per hash).
        seen: set[str] = set()
        calls = 0
        total = 0
        for item in self.labels:
            if item.content_hash in seen:
                continue
            seen.add(item.content_hash)
            if item.total_tokens is not None or item.prompt_tokens is not None:
                calls += 1
                total += int(item.total_tokens or 0)
        return {
            "label_llm_calls": calls,
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": total if total else prompt + completion,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "extraction_run_id": self.extraction_run_id,
            "trial_id": self.trial_id,
            "status": self.status,
            "error": self.error,
            "edge_count": len(self.edges),
            "label_count": len(self.labels),
            "label_usage": self.label_usage(),
            "edges": [edge.to_dict() for edge in self.edges],
            "labels": [label.to_dict() for label in self.labels],
        }


@dataclass
class StageDConfig:
    """Stage D Phase 1 embed config (clustering knobs belong in Phase 2)."""

    batch_size: int = 8
    device: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_size": self.batch_size,
            "device": self.device,
        }


@dataclass(frozen=True)
class ScenarioEmbedding:
    """One local σ embedding row (L2-normalized float32 vector)."""

    local_sigma_id: str
    content_hash: str
    label: str
    role: str
    vector: tuple[float, ...]

    def to_dict(self, *, include_vector: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "local_sigma_id": self.local_sigma_id,
            "content_hash": self.content_hash,
            "label": self.label,
            "role": self.role,
            "dim": len(self.vector),
        }
        if include_vector:
            payload["vector"] = list(self.vector)
        return payload


@dataclass
class StageDRun:
    run_id: str
    stage_c_run_id: str
    status: str
    embedding_model: str
    prompt_template_id: str
    dim: int
    embeddings: list[ScenarioEmbedding] = field(default_factory=list)
    error: str | None = None
    unique_hashes: int = 0

    def to_dict(self, *, include_vectors: bool = False) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "stage_c_run_id": self.stage_c_run_id,
            "status": self.status,
            "embedding_model": self.embedding_model,
            "prompt_template_id": self.prompt_template_id,
            "dim": self.dim,
            "error": self.error,
            "embedding_count": len(self.embeddings),
            "unique_hashes": self.unique_hashes,
            "embeddings": [
                item.to_dict(include_vector=include_vectors) for item in self.embeddings
            ],
        }
