from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from skillgraph.db import Database
from skillgraph.extract.pipeline import extract_trajectory
from skillgraph.graph.embed import FakeEmbedder, pack_vector, unpack_vector
from skillgraph.graph.embed_prompts import (
    SCENARIO_EMBED_INSTRUCT,
    SCENARIO_EMBED_PROMPT_TEMPLATE_ID,
    format_scenario_embed_text,
)
from skillgraph.graph.pipeline import build_stage_c_run
from skillgraph.graph.stage_d_pipeline import embed_stage_c_run
from skillgraph.ingest import ingest_path
from tests.test_stage_c_project import CombinedExtractLabelLLM


FIXTURE_TRIAL = (
    Path(__file__).parent
    / "fixtures"
    / "trial_shelltasktracker"
    / "0fc09309-3730-4b8e-8dd1-0bf9e940e462"
)


class EmbedPromptTest(unittest.TestCase):
    def test_format_scenario_embed_text(self) -> None:
        text = format_scenario_embed_text("Python tests failing from missing YAML dependency")
        self.assertEqual(
            text,
            "Instruct: Retrieve scenarios that describe the same real-world condition.\n"
            "Query: Python tests failing from missing YAML dependency",
        )
        self.assertIn(SCENARIO_EMBED_INSTRUCT, text)

    def test_rejects_empty_label(self) -> None:
        with self.assertRaises(ValueError):
            format_scenario_embed_text("   ")


class VectorCodecTest(unittest.TestCase):
    def test_pack_unpack_roundtrip(self) -> None:
        values = [0.1, -0.2, 0.3, 0.4]
        blob = pack_vector(values)
        self.assertEqual(len(blob), 16)
        restored = unpack_vector(blob)
        self.assertEqual(len(restored), 4)
        for a, b in zip(values, restored, strict=True):
            self.assertAlmostEqual(a, b, places=6)


class CountingFakeEmbedder(FakeEmbedder):
    def __init__(self) -> None:
        super().__init__(dim=8)
        self.calls = 0
        self.texts: list[str] = []

    def encode(self, texts):  # type: ignore[no-untyped-def]
        self.calls += 1
        self.texts.extend(list(texts))
        return super().encode(texts)


class EmbedPipelineTest(unittest.TestCase):
    def test_dedupe_by_content_hash(self) -> None:
        llm = CombinedExtractLabelLLM()
        embedder = CountingFakeEmbedder()
        with tempfile.TemporaryDirectory() as temporary:
            db_path = Path(temporary) / "skillgraph.sqlite"
            with Database(db_path) as db:
                trial_id = ingest_path(db, FIXTURE_TRIAL.parent)[0]
                extraction_run_id = extract_trajectory(db, llm, trial_id)
                stage_c_id = build_stage_c_run(
                    db, extraction_run_id, label=True, llm=llm
                )
                stage_c = db.get_stage_c_run(stage_c_id)
                assert stage_c is not None
                self.assertEqual(stage_c.status, "labeled")
                unique_hashes = {item.content_hash for item in stage_c.labels}

                stage_d_id = embed_stage_c_run(db, stage_c_id, embedder)
                stage_d = db.get_stage_d_run(stage_d_id)
                assert stage_d is not None
                self.assertEqual(stage_d.status, "embedded")
                self.assertEqual(stage_d.prompt_template_id, SCENARIO_EMBED_PROMPT_TEMPLATE_ID)
                self.assertEqual(stage_d.embedding_model, "fake-embedder")
                self.assertEqual(len(stage_d.embeddings), len(stage_c.labels))
                self.assertEqual(stage_d.unique_hashes, len(unique_hashes))
                # One encode() call with only unique texts.
                self.assertEqual(embedder.calls, 1)
                self.assertEqual(len(embedder.texts), len(unique_hashes))
                for text in embedder.texts:
                    self.assertTrue(text.startswith("Instruct: "))
                    self.assertIn("\nQuery: ", text)
                # Shared hash → identical vectors
                by_hash: dict[str, tuple[float, ...]] = {}
                for item in stage_d.embeddings:
                    if item.content_hash in by_hash:
                        self.assertEqual(item.vector, by_hash[item.content_hash])
                    else:
                        by_hash[item.content_hash] = item.vector
                self.assertEqual(len(item.vector), 8)
                payload = stage_d.to_dict(include_vectors=False)
                self.assertNotIn("vector", payload["embeddings"][0])


if __name__ == "__main__":
    unittest.main()
