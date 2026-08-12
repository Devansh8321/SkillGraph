from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Sequence


CLUSTER_VIZ_SCHEMA = "skillgraph.cluster-viz.v1"


def _require_cluster_deps():
    try:
        import networkx as nx
        import numpy as np
        from scipy.cluster.hierarchy import complete, fcluster
        from scipy.spatial.distance import squareform
    except ImportError as exc:
        raise ImportError(
            "Stage D clustering requires numpy, scipy, and networkx>=3. "
            "Install with: pip install -e '.[cluster]'"
        ) from exc
    return nx, np, complete, fcluster, squareform


def cosine_similarity_matrix(vectors: Sequence[Sequence[float]]):
    """Pairwise cosine similarity for L2-normalized rows (= Gram / dot matrix)."""
    _, np, _, _, _ = _require_cluster_deps()
    mat = np.asarray(vectors, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError("vectors must be a 2D array")
    sims = mat @ mat.T
    return np.clip(sims, -1.0, 1.0)


def build_mutual_knn_graph(similarity, knn_k: int):
    """Undirected mutual-kNN graph; edge if i in top-k(j) or j in top-k(i)."""
    nx, np, _, _, _ = _require_cluster_deps()
    n = int(similarity.shape[0])
    if n == 0:
        return nx.Graph()
    if n == 1:
        graph = nx.Graph()
        graph.add_node(0)
        return graph

    k = max(1, min(int(knn_k), n - 1))
    graph = nx.Graph()
    graph.add_nodes_from(range(n))

    for i in range(n):
        row = similarity[i].copy()
        row[i] = -np.inf
        idx = np.argpartition(row, -k)[-k:]
        for j in idx:
            j = int(j)
            if j == i:
                continue
            weight = float(similarity[i, j])
            if weight <= 0.0:
                continue
            if graph.has_edge(i, j):
                continue
            graph.add_edge(i, j, weight=weight)
    return graph


def louvain_buckets(graph, *, resolution: float = 1.0, seed: int = 0) -> list[list[int]]:
    nx, _, _, _, _ = _require_cluster_deps()
    if graph.number_of_nodes() == 0:
        return []
    if graph.number_of_nodes() == 1:
        return [[0]]
    communities = nx.community.louvain_communities(
        graph, weight="weight", resolution=float(resolution), seed=int(seed)
    )
    buckets = [sorted(int(i) for i in community) for community in communities]
    buckets.sort(key=lambda items: (items[0], len(items)))
    return buckets


def _hac_for_bucket(similarity_block, *, distance_threshold: float):
    """Return (local_labels 1..k, linkage matrix list-of-rows or None)."""
    _, np, complete, fcluster, squareform = _require_cluster_deps()
    n = int(similarity_block.shape[0])
    if n == 1:
        return np.array([1], dtype=int), None
    dist = np.clip(1.0 - similarity_block, 0.0, 2.0)
    np.fill_diagonal(dist, 0.0)
    condensed = squareform(dist, checks=False)
    linkage = complete(condensed)
    labels = fcluster(linkage, t=float(distance_threshold), criterion="distance")
    return labels, linkage.tolist()


def _pca_2d(vectors) -> list[tuple[float, float]]:
    _, np, _, _, _ = _require_cluster_deps()
    mat = np.asarray(vectors, dtype=np.float64)
    n = mat.shape[0]
    if n == 0:
        return []
    if n == 1:
        return [(0.0, 0.0)]
    centered = mat - mat.mean(axis=0, keepdims=True)
    # Economy SVD; take top-2 right singular vectors via covariance trick.
    if centered.shape[1] >= 2 and n >= 2:
        try:
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            coords = centered @ vt[:2].T
        except np.linalg.LinAlgError:
            coords = centered[:, :2] if centered.shape[1] >= 2 else np.zeros((n, 2))
    else:
        coords = np.zeros((n, 2))
        coords[:, 0] = centered[:, 0] if centered.shape[1] else 0.0
    # Normalize to roughly [-1, 1] for stable SVG mapping.
    for axis in (0, 1):
        col = coords[:, axis]
        span = float(col.max() - col.min()) if n else 0.0
        if span > 1e-12:
            coords[:, axis] = 2.0 * (col - col.min()) / span - 1.0
        else:
            coords[:, axis] = 0.0
    return [(float(x), float(y)) for x, y in coords]


def _spring_2d(graph, *, seed: int) -> list[tuple[float, float]]:
    nx, _, _, _, _ = _require_cluster_deps()
    n = graph.number_of_nodes()
    if n == 0:
        return []
    if n == 1:
        return [(0.0, 0.0)]
    pos = nx.spring_layout(graph, weight="weight", seed=int(seed), iterations=50)
    coords = [pos[i] for i in range(n)]
    xs = [float(p[0]) for p in coords]
    ys = [float(p[1]) for p in coords]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_x = max_x - min_x or 1.0
    span_y = max_y - min_y or 1.0
    return [
        (2.0 * (x - min_x) / span_x - 1.0, 2.0 * (y - min_y) / span_y - 1.0)
        for x, y in zip(xs, ys, strict=True)
    ]


@dataclass(frozen=True)
class ClusterResult:
    """Per unique-hash clustering output (index-aligned with input vectors)."""

    cluster_labels: list[int]
    louvain_bucket_labels: list[int]
    viz: dict[str, Any] = field(default_factory=dict)


def _run_hac_on_buckets(
    similarity,
    buckets: list[list[int]],
    *,
    distance_threshold: float,
) -> tuple[list[int], list[int], list[dict[str, Any]]]:
    """Apply complete-linkage HAC inside each bucket. Returns labels, bucket_labels, hac_by_bucket."""
    _, np, _, _, _ = _require_cluster_deps()
    n = int(similarity.shape[0])
    labels = [-1] * n
    bucket_labels = [-1] * n
    hac_by_bucket: list[dict[str, Any]] = []
    next_id = 0
    for bucket_id, bucket in enumerate(buckets):
        for node in bucket:
            bucket_labels[node] = bucket_id
        if len(bucket) == 1:
            labels[bucket[0]] = next_id
            hac_by_bucket.append(
                {
                    "bucket": bucket_id,
                    "members": list(bucket),
                    "linkage": None,
                    "local_labels": [1],
                    "global_labels": [next_id],
                }
            )
            next_id += 1
            continue
        idx = np.asarray(bucket, dtype=int)
        block = similarity[np.ix_(idx, idx)]
        local, linkage = _hac_for_bucket(block, distance_threshold=distance_threshold)
        remap: dict[int, int] = {}
        global_for_bucket: list[int] = []
        for position, node in enumerate(bucket):
            raw = int(local[position])
            if raw not in remap:
                remap[raw] = next_id
                next_id += 1
            labels[node] = remap[raw]
            global_for_bucket.append(remap[raw])
        hac_by_bucket.append(
            {
                "bucket": bucket_id,
                "members": list(bucket),
                "linkage": linkage,
                "local_labels": [int(x) for x in local],
                "global_labels": global_for_bucket,
            }
        )
    if any(label < 0 for label in labels) or any(b < 0 for b in bucket_labels):
        raise RuntimeError("clustering left unassigned nodes")
    return labels, bucket_labels, hac_by_bucket


def cluster_embeddings(
    vectors: Sequence[Sequence[float]],
    *,
    knn_k: int = 15,
    distance_threshold: float,
    louvain_resolution: float = 1.0,
    seed: int = 0,
    coarse: bool = False,
    node_labels: Sequence[str] | None = None,
    content_hashes: Sequence[str] | None = None,
) -> ClusterResult:
    """Complete-linkage HAC (default). Optional coarse: mutual kNN → Louvain → HAC."""
    if distance_threshold < 0:
        raise ValueError("distance_threshold must be >= 0")
    n = len(vectors)
    labels_text = list(node_labels) if node_labels is not None else [f"n{i}" for i in range(n)]
    hashes = list(content_hashes) if content_hashes is not None else [f"h{i}" for i in range(n)]
    if len(labels_text) != n or len(hashes) != n:
        raise ValueError("node_labels/content_hashes must align with vectors")

    if n == 0:
        empty_viz = {
            "schema": CLUSTER_VIZ_SCHEMA,
            "nodes": [],
            "knn": {"edges": []},
            "louvain": {"buckets": [], "node_bucket": []},
            "hac": {"threshold": float(distance_threshold), "by_bucket": []},
            "final": {"node_cluster": [], "clusters": []},
            "steps": [],
            "stats": cluster_stats([]).to_dict(),
            "config": {
                "coarse": bool(coarse),
                "knn_k": knn_k,
                "distance_threshold": float(distance_threshold),
                "louvain_resolution": louvain_resolution,
                "seed": seed,
            },
        }
        return ClusterResult(cluster_labels=[], louvain_bucket_labels=[], viz=empty_viz)

    if n == 1:
        viz = _build_viz_document(
            vectors=vectors,
            labels_text=labels_text,
            hashes=hashes,
            knn_edges=[],
            bucket_labels=[0],
            cluster_labels=[0],
            hac_by_bucket=[
                {
                    "bucket": 0,
                    "members": [0],
                    "linkage": None,
                    "local_labels": [1],
                    "global_labels": [0],
                }
            ],
            knn_k=knn_k,
            distance_threshold=distance_threshold,
            louvain_resolution=louvain_resolution,
            seed=seed,
            coarse=coarse,
            graph=None,
        )
        return ClusterResult(
            cluster_labels=[0], louvain_bucket_labels=[0], viz=viz
        )

    _, np, _, _, _ = _require_cluster_deps()
    similarity = cosine_similarity_matrix(vectors)
    knn_edges: list[dict[str, Any]] = []
    graph = None

    if coarse:
        graph = build_mutual_knn_graph(similarity, knn_k=knn_k)
        knn_edges = [
            {
                "source": int(u),
                "target": int(v),
                "weight": round(float(data["weight"]), 6),
            }
            for u, v, data in graph.edges(data=True)
        ]
        buckets = louvain_buckets(graph, resolution=louvain_resolution, seed=seed)
    else:
        # Core path: one global complete-linkage HAC over all unique vectors.
        buckets = [list(range(n))]

    labels, bucket_labels, hac_by_bucket = _run_hac_on_buckets(
        similarity, buckets, distance_threshold=distance_threshold
    )

    viz = _build_viz_document(
        vectors=vectors,
        labels_text=labels_text,
        hashes=hashes,
        knn_edges=knn_edges,
        bucket_labels=bucket_labels,
        cluster_labels=labels,
        hac_by_bucket=hac_by_bucket,
        knn_k=knn_k,
        distance_threshold=distance_threshold,
        louvain_resolution=louvain_resolution,
        seed=seed,
        coarse=coarse,
        graph=graph,
    )
    return ClusterResult(
        cluster_labels=labels, louvain_bucket_labels=bucket_labels, viz=viz
    )


def _build_viz_document(
    *,
    vectors: Sequence[Sequence[float]],
    labels_text: Sequence[str],
    hashes: Sequence[str],
    knn_edges: list[dict[str, Any]],
    bucket_labels: list[int],
    cluster_labels: list[int],
    hac_by_bucket: list[dict[str, Any]],
    knn_k: int,
    distance_threshold: float,
    louvain_resolution: float,
    seed: int,
    coarse: bool,
    graph,
) -> dict[str, Any]:
    n = len(vectors)
    pca = _pca_2d(vectors)
    if graph is None:
        # Default HAC path: reuse PCA coords for spring fields so HTML still plots.
        spring = list(pca)
    else:
        spring = _spring_2d(graph, seed=seed)

    nodes = []
    for i in range(n):
        nodes.append(
            {
                "index": i,
                "content_hash": hashes[i],
                "label": labels_text[i],
                "x_pca": round(pca[i][0], 6),
                "y_pca": round(pca[i][1], 6),
                "x_spring": round(spring[i][0], 6),
                "y_spring": round(spring[i][1], 6),
                "louvain_bucket": int(bucket_labels[i]),
                "cluster": int(cluster_labels[i]),
            }
        )

    bucket_members: dict[int, list[int]] = defaultdict(list)
    for i, b in enumerate(bucket_labels):
        bucket_members[int(b)].append(i)
    louvain_payload = {
        "buckets": [
            {"bucket": b, "members": members, "size": len(members)}
            for b, members in sorted(bucket_members.items())
        ],
        "node_bucket": [int(b) for b in bucket_labels],
    }

    cluster_members: dict[int, list[int]] = defaultdict(list)
    for i, c in enumerate(cluster_labels):
        cluster_members[int(c)].append(i)
    final_clusters = [
        {
            "cluster": c,
            "members": members,
            "size": len(members),
            "labels": [labels_text[i] for i in members],
        }
        for c, members in sorted(cluster_members.items())
    ]

    if coarse:
        steps: list[dict[str, Any]] = [
            {
                "id": "knn",
                "title": "1. Mutual kNN similarity graph",
                "description": "Optional coarse stage: sparse semantic neighborhood",
                "color_by": None,
                "layout": "spring",
            },
            {
                "id": "louvain",
                "title": "2. Louvain coarse buckets",
                "description": "Communities on the kNN graph (color = Louvain bucket)",
                "color_by": "louvain",
                "layout": "spring",
            },
            {
                "id": "hac",
                "title": "3. Complete-linkage HAC cut",
                "description": (
                    f"Within-bucket complete linkage at cosine distance ≤ {distance_threshold}"
                ),
                "color_by": "cluster",
                "layout": "pca",
            },
        ]
    else:
        steps = [
            {
                "id": "hac",
                "title": "1. Complete-linkage HAC cut",
                "description": (
                    f"Global complete linkage at cosine distance ≤ {distance_threshold}"
                ),
                "color_by": "cluster",
                "layout": "pca",
            },
        ]

    stats = cluster_stats(cluster_labels)
    return {
        "schema": CLUSTER_VIZ_SCHEMA,
        "config": {
            "coarse": bool(coarse),
            "knn_k": knn_k,
            "distance_threshold": float(distance_threshold),
            "louvain_resolution": louvain_resolution,
            "seed": seed,
        },
        "nodes": nodes,
        "knn": {"edges": knn_edges, "edge_count": len(knn_edges)},
        "louvain": louvain_payload,
        "hac": {
            "threshold": float(distance_threshold),
            "by_bucket": hac_by_bucket,
        },
        "final": {
            "node_cluster": [int(c) for c in cluster_labels],
            "clusters": final_clusters,
        },
        "steps": steps,
        "stats": stats.to_dict(),
    }


@dataclass(frozen=True)
class ClusterStats:
    n_unique: int
    n_clusters: int
    singleton_count: int
    singleton_rate: float
    size_histogram: dict[int, int]
    largest_cluster: int

    def to_dict(self) -> dict[str, object]:
        return {
            "n_unique": self.n_unique,
            "n_clusters": self.n_clusters,
            "singleton_count": self.singleton_count,
            "singleton_rate": round(self.singleton_rate, 4),
            "size_histogram": {str(k): v for k, v in sorted(self.size_histogram.items())},
            "largest_cluster": self.largest_cluster,
        }


def cluster_stats(labels: Sequence[int]) -> ClusterStats:
    counts = Counter(int(label) for label in labels)
    n_unique = len(labels)
    n_clusters = len(counts)
    sizes = list(counts.values())
    singletons = sum(1 for size in sizes if size == 1)
    histogram = Counter(sizes)
    return ClusterStats(
        n_unique=n_unique,
        n_clusters=n_clusters,
        singleton_count=singletons,
        singleton_rate=(singletons / n_clusters) if n_clusters else 0.0,
        size_histogram=dict(histogram),
        largest_cluster=max(sizes) if sizes else 0,
    )


def format_cluster_id(run_id_short: str, label: int) -> str:
    return f"cg_{run_id_short}_{int(label):04d}"


def format_louvain_bucket_id(run_id_short: str, bucket: int) -> str:
    return f"lb_{run_id_short}_{int(bucket):04d}"
