from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from skillgraph.db import Database
from skillgraph.extract.pipeline import extract_trajectory
from skillgraph.graph.cluster import CLUSTER_VIZ_SCHEMA, cluster_embeddings, cluster_stats
from skillgraph.graph.cluster_viz import write_cluster_viz
from skillgraph.graph.embed import FakeEmbedder, l2_normalize
from skillgraph.graph.models import StageDClusterConfig
from skillgraph.graph.pipeline import build_stage_c_run
from skillgraph.graph.stage_d_pipeline import (
    cluster_stage_d_run,
    embed_stage_c_run,
    export_cluster_viz,
    sweep_cluster_thresholds,
)
from skillgraph.ingest import ingest_path
from tests.test_stage_c_project import CombinedExtractLabelLLM


FIXTURE_TRIAL = (
    Path(__file__).parent
    / "fixtures"
    / "trial_shelltasktracker"
    / "0fc09309-3730-4b8e-8dd1-0bf9e940e462"
)


def _unit(values: list[float]) -> list[float]:
    return l2_normalize(values)


class CompleteLinkageUnitTest(unittest.TestCase):
    def test_paraphrases_merge_negation_stays_apart(self) -> None:
        # A≈B (failing tests paraphrases); C far (passing tests).
        a = _unit([1.0, 0.0, 0.0])
        b = _unit([0.95, 0.3122, 0.0])  # ~cos 0.95 with A
        c = _unit([0.0, 0.0, 1.0])
        self.assertGreater(1.0 - sum(x * y for x, y in zip(a, c, strict=True)), 0.9)
        self.assertGreater(1.0 - sum(x * y for x, y in zip(b, c, strict=True)), 0.9)
        ab_dist = 1.0 - sum(x * y for x, y in zip(a, b, strict=True))
        self.assertLess(ab_dist, 0.1)

        # Default path: global HAC (no coarse).
        result = cluster_embeddings(
            [a, b, c],
            distance_threshold=0.2,
            seed=0,
            coarse=False,
            node_labels=["A failing", "B failing", "C passing"],
            content_hashes=["ha", "hb", "hc"],
        )
        labels = result.cluster_labels
        self.assertEqual(labels[0], labels[1])
        self.assertNotEqual(labels[0], labels[2])
        self.assertEqual(result.viz["schema"], CLUSTER_VIZ_SCHEMA)
        self.assertFalse(result.viz["config"]["coarse"])
        self.assertEqual(result.viz["knn"]["edge_count"], 0)
        self.assertEqual([step["id"] for step in result.viz["steps"]], ["hac"])
        self.assertEqual(len(result.viz["nodes"]), 3)

        tight = cluster_embeddings(
            [a, b, c], distance_threshold=0.01, seed=0, coarse=False
        )
        self.assertEqual(len(set(tight.cluster_labels)), 3)

        loose = cluster_embeddings(
            [a, b, c], distance_threshold=0.5, seed=0, coarse=False
        )
        self.assertNotEqual(loose.cluster_labels[0], loose.cluster_labels[2])

    def test_coarse_knn_louvain_path(self) -> None:
        a = _unit([1.0, 0.0, 0.0])
        b = _unit([0.95, 0.3122, 0.0])
        c = _unit([0.0, 0.0, 1.0])
        result = cluster_embeddings(
            [a, b, c],
            knn_k=2,
            distance_threshold=0.2,
            seed=0,
            coarse=True,
            node_labels=["A", "B", "C"],
            content_hashes=["ha", "hb", "hc"],
        )
        self.assertTrue(result.viz["config"]["coarse"])
        self.assertGreaterEqual(result.viz["knn"]["edge_count"], 1)
        self.assertEqual(
            [step["id"] for step in result.viz["steps"]],
            ["knn", "louvain", "hac"],
        )
        self.assertEqual(result.cluster_labels[0], result.cluster_labels[1])
        self.assertNotEqual(result.cluster_labels[0], result.cluster_labels[2])


class ClusterStatsTest(unittest.TestCase):
    def test_stats(self) -> None:
        stats = cluster_stats([0, 0, 1, 2, 2, 2])
        self.assertEqual(stats.n_unique, 6)
        self.assertEqual(stats.n_clusters, 3)
        self.assertEqual(stats.singleton_count, 1)
        self.assertEqual(stats.largest_cluster, 3)


class ClusterPipelineTest(unittest.TestCase):
    def test_hash_expand_and_sweep(self) -> None:
        llm = CombinedExtractLabelLLM()
        embedder = FakeEmbedder(dim=16)
        with tempfile.TemporaryDirectory() as temporary:
            db_path = Path(temporary) / "skillgraph.sqlite"
            with Database(db_path) as db:
                trial_id = ingest_path(db, FIXTURE_TRIAL.parent)[0]
                extraction_run_id = extract_trajectory(db, llm, trial_id)
                stage_c_id = build_stage_c_run(
                    db, extraction_run_id, label=True, llm=llm
                )
                stage_d_id = embed_stage_c_run(db, stage_c_id, embedder)

                sweeps = sweep_cluster_thresholds(
                    db,
                    stage_d_id,
                    [0.05, 0.2, 0.5],
                    coarse=False,
                    sample_clusters=3,
                )
                self.assertEqual(len(sweeps), 3)
                for row in sweeps:
                    self.assertIn("n_clusters", row)
                    self.assertFalse(row["coarse"])
                    self.assertEqual(row["viz_summary"]["steps"], ["hac"])

                cluster_run_id = cluster_stage_d_run(
                    db,
                    stage_d_id,
                    config=StageDClusterConfig(
                        distance_threshold=0.25,
                        seed=0,
                        coarse=False,
                    ),
                )
                cluster_run = db.get_stage_d_cluster_run(cluster_run_id)
                assert cluster_run is not None
                self.assertEqual(cluster_run.status, "clustered")
                self.assertFalse(cluster_run.coarse)
                stage_d = db.get_stage_d_run(stage_d_id)
                assert stage_d is not None
                self.assertEqual(len(cluster_run.assignments), len(stage_d.embeddings))

                by_hash: dict[str, str] = {}
                for item in cluster_run.assignments:
                    if item.content_hash in by_hash:
                        self.assertEqual(item.cluster_id, by_hash[item.content_hash])
                    else:
                        by_hash[item.content_hash] = item.cluster_id

                stage_c = db.get_stage_c_run(stage_c_id)
                assert stage_c is not None
                self.assertEqual(len(cluster_run.edges), len(stage_c.edges))

                self.assertIsNotNone(cluster_run.viz)
                assert cluster_run.viz is not None
                self.assertFalse(cluster_run.viz["config"]["coarse"])
                self.assertEqual(cluster_run.viz["knn"]["edge_count"], 0)

                viz_dir = Path(temporary) / "viz"
                paths = export_cluster_viz(db, cluster_run_id, viz_dir)
                self.assertTrue(Path(paths["html"]).is_file())
                html = Path(paths["html"]).read_text(encoding="utf-8")
                self.assertIn("Complete-linkage HAC", html)


class ClusterVizWriteTest(unittest.TestCase):
    def test_write_html_roundtrip(self) -> None:
        a = _unit([1.0, 0.0])
        b = _unit([0.9, 0.435])
        result = cluster_embeddings(
            [a, b],
            distance_threshold=0.3,
            coarse=False,
            node_labels=["one", "two"],
            content_hashes=["h1", "h2"],
        )
        with tempfile.TemporaryDirectory() as temporary:
            paths = write_cluster_viz(result.viz, temporary, run_id="test")
            data = Path(paths["json"]).read_text(encoding="utf-8")
            self.assertIn(CLUSTER_VIZ_SCHEMA, data)
            self.assertIn('"coarse": false', data)


if __name__ == "__main__":
    unittest.main()
