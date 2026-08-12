from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from skillgraph.db import Database
from skillgraph.extract.contracts import ContractError, validate_scenario, validate_skill_extraction
from skillgraph.extract.models import SCENARIO_SCHEMA, SKILL_SCHEMA
from skillgraph.extract.pipeline import extract_trajectory
from skillgraph.ingest import ingest_path
from skillgraph.llm import CompletionResult, LLMUsage
from skillgraph.models import TurnKind


FIXTURE_TRIAL = (
    Path(__file__).parent / "fixtures" / "trial_shelltasktracker" / "0fc09309-3730-4b8e-8dd1-0bf9e940e462"
)


def _scenario_output(summary: str, *, support: str = "observed") -> dict[str, Any]:
    return {
        "schema_version": SCENARIO_SCHEMA,
        "summary": summary,
        "observations": [
            {
                "probe": "path:/app",
                "result": "working directory context present",
                "support": support,
            }
        ],
        "artifacts": ["/app"],
    }


class ScriptedLLM:
    model = "scripted-extract-model"

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.payloads: list[dict[str, Any]] = []

    def complete_json(self, *, system: str, user: str):
        payload = _extract_payload(user)
        self.payloads.append(payload)
        if payload.get("schema_version") == "skillgraph.final-scenario-extraction-input.v4":
            self.calls.append("final")
            output = _scenario_output(
                "After commands, tracker scripts exist and were exercised in /app."
            )
        elif payload.get("schema_version") == "skillgraph.first-scenario-extraction-input.v1":
            self.calls.append("first")
            output = _scenario_output(
                "Task known; work not started; target scripts absent.",
                support="inferred",
            )
        elif payload.get("schema_version") == "skillgraph.scenario-extraction-input.v5":
            self.calls.append("scenario")
            output = _scenario_output(
                "Prior step produced terminal output; continuing implementation."
            )
        else:
            self.calls.append("skill")
            output = {
                "schema_version": SKILL_SCHEMA,
                "no_skill": False,
                "local_description": "implement and smoke-test shell task tracker scripts",
                "action_verb": "Construct & Validate",
                "target_system": "POSIX Shell Scripts",
                "resource": "/app/taskctl.sh and task helpers",
                "kind": "construction",
                "outcome": "supported",
                "catalog_hint": "Shell Task Tracker Construction",
            }
        return CompletionResult(
            output=output,
            request={"system": system, "user": user},
            response_text=json.dumps(output),
            usage=LLMUsage(prompt_tokens=10, completion_tokens=20, total_tokens=30),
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


class ContractTest(unittest.TestCase):
    def test_scenario_rejects_extra_fields(self):
        with self.assertRaises(ContractError):
            validate_scenario(
                {
                    "schema_version": SCENARIO_SCHEMA,
                    "summary": "Enough length here",
                    "observations": [
                        {"probe": "x", "result": "y", "support": "observed"}
                    ],
                    "skill": "nope",
                }
            )

    def test_scenario_rejects_missing_summary(self):
        with self.assertRaises(ContractError):
            validate_scenario(
                {
                    "schema_version": SCENARIO_SCHEMA,
                    "observations": [
                        {"probe": "x", "result": "y", "support": "observed"}
                    ],
                }
            )

    def test_scenario_requires_observations(self):
        with self.assertRaises(ContractError):
            validate_scenario(
                {
                    "schema_version": SCENARIO_SCHEMA,
                    "summary": "Enough length here",
                    "observations": [],
                }
            )

    def test_skill_requires_local_fields(self):
        with self.assertRaises(ContractError):
            validate_skill_extraction(
                {
                    "schema_version": SKILL_SCHEMA,
                    "no_skill": False,
                    "local_description": "too short",
                }
            )
        parsed = validate_skill_extraction({"schema_version": SKILL_SCHEMA, "no_skill": True})
        self.assertTrue(parsed.no_skill)
        full = validate_skill_extraction(
            {
                "schema_version": SKILL_SCHEMA,
                "no_skill": False,
                "local_description": "grant execute bit on deploy.sh and re-run",
                "action_verb": "Grant (Execute)",
                "target_system": "POSIX Permissions",
                "resource": "Local Script File Mode",
                "kind": "mutation",
                "outcome": "supported",
            }
        )
        self.assertEqual(full.action_verb, "Grant (Execute)")
        self.assertIsNone(full.catalog_hint)


class ExtractPipelineTest(unittest.TestCase):
    def test_fixture_multi_step_and_closeout(self):
        llm = ScriptedLLM()
        with tempfile.TemporaryDirectory() as temporary:
            db_path = Path(temporary) / "skillgraph.sqlite"
            with Database(db_path) as db:
                trial_id = ingest_path(db, FIXTURE_TRIAL.parent)[0]
                run_id = extract_trajectory(db, llm, trial_id)
                run = db.get_extraction(run_id)
                self.assertIsNotNone(run)
                assert run is not None
                self.assertEqual(run.status, "complete")

                substantive = [turn for turn in run.turns if turn.kind == TurnKind.SUBSTANTIVE]
                bookkeeping = [turn for turn in run.turns if turn.kind == TurnKind.BOOKKEEPING]
                self.assertEqual(len(substantive), 2)
                self.assertTrue(bookkeeping)

                first = substantive[0]
                second = substantive[1]
                self.assertIsNotNone(first.scenario)
                self.assertIsNotNone(second.scenario)
                assert first.scenario is not None
                self.assertTrue(first.scenario.observations)
                self.assertNotIn("key_facts", first.scenario.to_dict())

                self.assertIsNotNone(first.skill)
                self.assertIsNotNone(second.skill)
                assert first.skill is not None and second.skill is not None
                self.assertFalse(first.skill.no_skill)
                self.assertEqual(first.skill.action_verb, "Construct & Validate")
                self.assertIsNotNone(first.skill.local_description)
                self.assertIsNotNone(first.post_scenario)
                self.assertIsNotNone(second.post_scenario)
                assert first.post_scenario is not None and second.scenario is not None
                self.assertEqual(first.post_scenario.summary, second.scenario.summary)

                for bk in bookkeeping:
                    self.assertIsNone(bk.scenario)
                    self.assertIsNone(bk.skill)

                self.assertEqual(llm.calls.count("first"), 1)
                self.assertEqual(llm.calls.count("scenario"), 1)
                self.assertEqual(llm.calls.count("final"), 1)
                self.assertEqual(llm.calls.count("skill"), 2)

                first_payload = next(
                    p
                    for p in llm.payloads
                    if p.get("schema_version")
                    == "skillgraph.first-scenario-extraction-input.v1"
                )
                self.assertTrue(first_payload["task_instruction"])
                self.assertTrue(first_payload["analysis"])
                self.assertNotIn("terminal_before", first_payload)
                self.assertNotIn("step_kind", first_payload)

                middle_payload = next(
                    p
                    for p in llm.payloads
                    if p.get("schema_version") == "skillgraph.scenario-extraction-input.v5"
                )
                self.assertIn("terminal_before", middle_payload)

                skill_payloads = [
                    p
                    for p in llm.payloads
                    if p.get("schema_version") == "skillgraph.skill-extraction-input.v4"
                ]
                self.assertTrue(skill_payloads)
                for skill_payload in skill_payloads:
                    self.assertIn("plan", skill_payload)
                    self.assertNotIn("analysis", skill_payload)
                    self.assertIn("observations", skill_payload["pre_scenario"])

    def test_limit_one_triggers_final_closeout(self):
        llm = ScriptedLLM()
        with tempfile.TemporaryDirectory() as temporary:
            db_path = Path(temporary) / "skillgraph.sqlite"
            with Database(db_path) as db:
                trial_id = ingest_path(db, FIXTURE_TRIAL.parent)[0]
                run_id = extract_trajectory(db, llm, trial_id, limit=1)
                run = db.get_extraction(run_id)
                assert run is not None
                first = run.turns[0]
                self.assertIsNotNone(first.scenario)
                self.assertIsNotNone(first.skill)
                assert first.skill is not None
                self.assertEqual(first.skill.target_system, "POSIX Shell Scripts")
                self.assertEqual(llm.calls, ["first", "final", "skill"])


if __name__ == "__main__":
    unittest.main()
