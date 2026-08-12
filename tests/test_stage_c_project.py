from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from skillgraph.db import Database
from skillgraph.extract.contracts import ContractError
from skillgraph.extract.models import (
    ObservationSupport,
    Scenario,
    ScenarioObservation,
    SkillExtraction,
    SkillKind,
    SkillOutcome,
    TurnExtraction,
)
from skillgraph.extract.pipeline import extract_trajectory
from skillgraph.graph.contracts import validate_scenario_label
from skillgraph.graph.label import collect_sigma_refs, label_scenarios
from skillgraph.graph.pipeline import build_stage_c_run, label_stage_c_run
from skillgraph.graph.project import project_edges_from_turns
from skillgraph.graph.prompts import (
    SCENARIO_LABEL_INPUT_SCHEMA,
    SCENARIO_LABEL_SCHEMA,
    SCENARIO_LABEL_SYSTEM,
    SCENARIO_LABEL_VERSION,
)
from skillgraph.ingest import ingest_path
from skillgraph.llm import CompletionResult, LLMUsage
from skillgraph.models import TurnKind
from tests.test_extract import ScriptedLLM


FIXTURE_TRIAL = (
    Path(__file__).parent
    / "fixtures"
    / "trial_shelltasktracker"
    / "0fc09309-3730-4b8e-8dd1-0bf9e940e462"
)


def _scenario(summary: str) -> Scenario:
    return Scenario(
        summary=summary,
        observations=(
            ScenarioObservation(
                probe="path:/app",
                result="present",
                support=ObservationSupport.OBSERVED,
            ),
        ),
    )


def _skill(description: str) -> SkillExtraction:
    return SkillExtraction(
        no_skill=False,
        local_description=description,
        action_verb="Inspect",
        target_system="Filesystem",
        resource="project files",
        kind=SkillKind.INSPECTION,
        outcome=SkillOutcome.SUPPORTED,
    )


def _extract_payload(user: str) -> dict[str, Any]:
    start = user.find("{")
    blob = user[start:]
    depth = 0
    end = None
    for index, char in enumerate(blob):
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                end = index + 1
                break
    assert end is not None
    return json.loads(blob[:end])


class LabelContractTest(unittest.TestCase):
    def test_accepts_fifteen_words(self) -> None:
        words = " ".join(f"w{i}" for i in range(15))
        label = validate_scenario_label(
            {"schema_version": SCENARIO_LABEL_SCHEMA, "label": words}
        )
        self.assertEqual(label, words)

    def test_rejects_empty(self) -> None:
        with self.assertRaises(ContractError):
            validate_scenario_label(
                {"schema_version": SCENARIO_LABEL_SCHEMA, "label": "   "}
            )

    def test_rejects_sixteen_words(self) -> None:
        words = " ".join(f"w{i}" for i in range(16))
        with self.assertRaises(ContractError):
            validate_scenario_label(
                {"schema_version": SCENARIO_LABEL_SCHEMA, "label": words}
            )

    def test_system_prompt_embed_friendly_intent(self) -> None:
        self.assertEqual(SCENARIO_LABEL_VERSION, "scenario-label-v4")
        system = SCENARIO_LABEL_SYSTEM.lower()
        self.assertIn("embedding", system)
        self.assertIn("role", system)
        self.assertIn("readable", system)
        self.assertIn("kind", system)
        self.assertIn("artifact polarity is hard", system)
        self.assertIn("present", system)
        self.assertIn("absent", system)
        self.assertIn('bare "unverified"', system)
        self.assertIn(
            "consolidate.py absent csvs present pandas unknown",
            system,
        )
        self.assertIn("outputs valid tests unrunnable", system)
        self.assertIn("render output absent, script present, correctness unknown", system)
        self.assertIn(
            "render output present, background verified, spheres unverified",
            system,
        )


class ProjectEdgesUnitTest(unittest.TestCase):
    def test_chains_middle_and_final_closeout(self) -> None:
        sigma1 = _scenario("start: unknown test status")
        sigma2 = _scenario("tests failing missing dep")
        sigma_final = _scenario("dependency repaired tests pass")
        turns = [
            TurnExtraction(
                trial_id="t1",
                turn_index=1,
                turn_id="a1",
                kind=TurnKind.SUBSTANTIVE,
                scenario=sigma1,
                skill=_skill("inspect and run tests"),
                sigma_after=sigma1,
                post_scenario=sigma2,
            ),
            TurnExtraction(
                trial_id="t1",
                turn_index=2,
                turn_id="a2",
                kind=TurnKind.SUBSTANTIVE,
                scenario=sigma2,
                skill=_skill("install missing package"),
                sigma_after=sigma2,
                post_scenario=sigma_final,
            ),
            TurnExtraction(
                trial_id="t1",
                turn_index=3,
                turn_id="bk",
                kind=TurnKind.BOOKKEEPING,
                scenario=None,
                skill=None,
                sigma_after=sigma_final,
                post_scenario=None,
            ),
        ]
        edges = project_edges_from_turns(
            turns,
            extraction_run_id="extract_x",
            trial_id="t1",
            family_key="seed_family",
        )
        self.assertEqual(len(edges), 2)
        self.assertEqual(edges[0].sigma_pre.summary, sigma1.summary)
        self.assertEqual(edges[0].sigma_post.summary, sigma2.summary)
        self.assertEqual(edges[1].sigma_pre.summary, sigma2.summary)
        self.assertEqual(edges[1].sigma_post.summary, sigma_final.summary)
        refs = collect_sigma_refs(edges)
        self.assertEqual(len(refs), 4)
        # Middle post and next pre share content → same content_hash.
        self.assertEqual(refs[1].content_hash, refs[2].content_hash)

    def test_skips_incomplete_skill_rows(self) -> None:
        sigma = _scenario("only pre")
        turns = [
            TurnExtraction(
                trial_id="t1",
                turn_index=1,
                turn_id="a1",
                kind=TurnKind.SUBSTANTIVE,
                scenario=sigma,
                skill=None,
                sigma_after=sigma,
                post_scenario=None,
            )
        ]
        edges = project_edges_from_turns(
            turns, extraction_run_id="extract_x", trial_id="t1"
        )
        self.assertEqual(edges, [])


class ScriptedLabelLLM:
    model = "scripted-label-model"

    def __init__(self) -> None:
        self.calls = 0
        self.payloads: list[dict[str, Any]] = []

    def complete_json(self, *, system: str, user: str) -> CompletionResult:
        payload = _extract_payload(user)
        self.payloads.append(payload)
        self.calls += 1
        summary = str(payload.get("summary") or "unknown state")
        # Keep ≤15 words from summary tokens.
        words = summary.split()[:12]
        label = " ".join(words) if words else "unknown project state"
        output = {"schema_version": SCENARIO_LABEL_SCHEMA, "label": label}
        return CompletionResult(
            output=output,
            request={"system": system, "user": user},
            response_text=json.dumps(output),
            usage=LLMUsage(prompt_tokens=5, completion_tokens=5, total_tokens=10),
        )


class CombinedExtractLabelLLM(ScriptedLLM):
    """Stage B scripted extract + Stage C label responses."""

    def __init__(self) -> None:
        super().__init__()
        self.label_calls = 0

    def complete_json(self, *, system: str, user: str):
        payload = _extract_payload(user)
        if payload.get("schema_version") == SCENARIO_LABEL_INPUT_SCHEMA:
            self.label_calls += 1
            self.calls.append("label")
            self.payloads.append(payload)
            summary = str(payload.get("summary") or "unknown state")
            words = summary.split()[:12]
            label = " ".join(words) if words else "unknown project state"
            output = {"schema_version": SCENARIO_LABEL_SCHEMA, "label": label}
            return CompletionResult(
                output=output,
                request={"system": system, "user": user},
                response_text=json.dumps(output),
                usage=LLMUsage(prompt_tokens=5, completion_tokens=5, total_tokens=10),
            )
        return super().complete_json(system=system, user=user)


class ProjectEdgesPipelineTest(unittest.TestCase):
    def test_fixture_extract_then_project_edges_only(self) -> None:
        llm = ScriptedLLM()
        with tempfile.TemporaryDirectory() as temporary:
            db_path = Path(temporary) / "skillgraph.sqlite"
            with Database(db_path) as db:
                trial_id = ingest_path(db, FIXTURE_TRIAL.parent)[0]
                extraction_run_id = extract_trajectory(db, llm, trial_id)
                stage_c_id = build_stage_c_run(
                    db, extraction_run_id, label=False
                )
                stage_c = db.get_stage_c_run(stage_c_id)
                assert stage_c is not None
                self.assertEqual(stage_c.status, "projected")
                self.assertEqual(len(stage_c.edges), 2)
                self.assertEqual(stage_c.labels, [])

    def test_fixture_extract_then_stage_c_labels(self) -> None:
        llm = CombinedExtractLabelLLM()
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
                self.assertEqual(len(stage_c.edges), 2)
                # 4 endpoints; middle post == next pre content → 3 unique LLM label calls.
                self.assertEqual(len(stage_c.labels), 4)
                self.assertEqual(llm.label_calls, 3)
                self.assertEqual(
                    stage_c.edges[0].sigma_post.summary,
                    stage_c.edges[1].sigma_pre.summary,
                )
                labeled_ids = {item.local_sigma_id for item in stage_c.labels}
                for edge in stage_c.edges:
                    self.assertIn(edge.sigma_pre_id, labeled_ids)
                    self.assertIn(edge.sigma_post_id, labeled_ids)
                usage = stage_c.label_usage()
                self.assertEqual(usage["label_llm_calls"], 3)

    def test_label_scenarios_on_projected_run(self) -> None:
        extract_llm = ScriptedLLM()
        label_llm = ScriptedLabelLLM()
        with tempfile.TemporaryDirectory() as temporary:
            db_path = Path(temporary) / "skillgraph.sqlite"
            with Database(db_path) as db:
                trial_id = ingest_path(db, FIXTURE_TRIAL.parent)[0]
                extraction_run_id = extract_trajectory(db, extract_llm, trial_id)
                stage_c_id = build_stage_c_run(
                    db, extraction_run_id, label=False
                )
                label_stage_c_run(db, label_llm, stage_c_id)
                stage_c = db.get_stage_c_run(stage_c_id)
                assert stage_c is not None
                self.assertEqual(stage_c.status, "labeled")
                self.assertEqual(len(stage_c.labels), 4)
                self.assertEqual(label_llm.calls, 3)


class LabelDedupeUnitTest(unittest.TestCase):
    def test_content_hash_dedupe_shares_label_text(self) -> None:
        sigma = _scenario("shared scenario state here")
        turns = [
            TurnExtraction(
                trial_id="t1",
                turn_index=1,
                turn_id="a1",
                kind=TurnKind.SUBSTANTIVE,
                scenario=_scenario("first"),
                skill=_skill("s1"),
                sigma_after=_scenario("first"),
                post_scenario=sigma,
            ),
            TurnExtraction(
                trial_id="t1",
                turn_index=2,
                turn_id="a2",
                kind=TurnKind.SUBSTANTIVE,
                scenario=sigma,
                skill=_skill("s2"),
                sigma_after=sigma,
                post_scenario=_scenario("final"),
            ),
        ]
        edges = project_edges_from_turns(
            turns, extraction_run_id="extract_x", trial_id="t1"
        )
        llm = ScriptedLabelLLM()
        labels = label_scenarios(edges, llm)
        self.assertEqual(len(labels), 4)
        self.assertEqual(llm.calls, 3)
        shared = [item for item in labels if item.source_summary == sigma.summary]
        self.assertEqual(len(shared), 2)
        self.assertEqual(shared[0].label, shared[1].label)


if __name__ == "__main__":
    unittest.main()
