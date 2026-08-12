from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from skillgraph.db import Database
from skillgraph.ingest import (
    classify_turn_kind,
    discover_trial_dirs,
    ingest_path,
    load_trajectory,
    load_trial,
    resolve_instruction_md,
    split_user_message,
)
from skillgraph.models import AgentTurn, ToolCall, TurnKind, UserTurn


FIXTURE_ROOT = Path(__file__).parent / "fixtures" / "trial_shelltasktracker"
FIXTURE_TRIAL = FIXTURE_ROOT / "0fc09309-3730-4b8e-8dd1-0bf9e940e462"


class SplitUserMessageTest(unittest.TestCase):
    def test_splits_preamble_task_and_terminal(self):
        message = (
            "You are an AI assistant...\n\n"
            "Task Description:\n"
            "Build a shell tool.\n\n"
            "Current terminal state:\n"
            "root@host:/app#\n"
        )
        preamble, task, terminal = split_user_message(message)
        self.assertIn("You are an AI assistant", preamble)
        self.assertEqual(task, "Build a shell tool.")
        self.assertIn("root@host:/app#", terminal)

    def test_missing_markers_returns_full_text_as_task(self):
        preamble, task, terminal = split_user_message("plain prompt only")
        self.assertEqual(preamble, "")
        self.assertEqual(task, "plain prompt only")
        self.assertEqual(terminal, "")


class ClassifyTurnKindTest(unittest.TestCase):
    def test_bash_is_substantive(self):
        kind = classify_turn_kind(
            tool_calls=(ToolCall(name="bash_command", command="ls\n"),),
            observation="New Terminal Output:\nfile",
            completion_state="continue",
        )
        self.assertEqual(kind, TurnKind.SUBSTANTIVE)

    def test_mark_complete_is_bookkeeping(self):
        kind = classify_turn_kind(
            tool_calls=(ToolCall(name="mark_task_complete"),),
            observation="",
            completion_state="complete",
        )
        self.assertEqual(kind, TurnKind.BOOKKEEPING)

    def test_parse_retry_without_bash_is_bookkeeping(self):
        kind = classify_turn_kind(
            tool_calls=(),
            observation="Previous response had parsing errors: missing JSON",
            completion_state="continue",
        )
        self.assertEqual(kind, TurnKind.BOOKKEEPING)

    def test_empty_turn(self):
        kind = classify_turn_kind(tool_calls=(), observation="   ", completion_state=None)
        self.assertEqual(kind, TurnKind.EMPTY)


class LoadTrialFixtureTest(unittest.TestCase):
    def test_load_includes_user_agent_commands_and_instruction_md(self):
        self.assertTrue(resolve_instruction_md(FIXTURE_TRIAL))
        trajectory = load_trajectory(FIXTURE_TRIAL)
        self.assertEqual(trajectory.trial_id, "0fc09309-3730-4b8e-8dd1-0bf9e940e462")
        self.assertIsInstance(trajectory.turns[0], UserTurn)
        self.assertEqual(trajectory.user_turn.prompt.instruction_source, "instruction.md")
        self.assertIn("task tracker", trajectory.task_instruction.casefold())
        self.assertIn("## Scripts to Create", trajectory.task_instruction)

        first_agent = trajectory.agent_turns[0]
        self.assertEqual(first_agent.kind, TurnKind.SUBSTANTIVE)
        self.assertTrue(first_agent.tool_calls)
        self.assertEqual(first_agent.tool_calls[0].name, "bash_command")
        self.assertTrue(first_agent.tool_calls[0].command)
        self.assertIn("taskctl", first_agent.tool_calls[0].command or "")
        self.assertEqual(set(first_agent.tool_calls[0].to_dict().keys()), {"name", "command"})

    def test_durable_dict_includes_roles_and_commands(self):
        trajectory = load_trial(FIXTURE_TRIAL)
        payload = trajectory.to_dict()
        self.assertEqual(payload["turns"][0]["role"], "user")
        self.assertEqual(payload["turns"][0]["prompt"]["instruction_source"], "instruction.md")
        agent = payload["turns"][1]
        self.assertEqual(agent["role"], "agent")
        self.assertIn("command", agent["tool_calls"][0])
        self.assertNotIn("tool_call_id", agent["tool_calls"][0])
        self.assertNotIn("duration_s", agent["tool_calls"][0])

    def test_discover_nested_tree(self):
        dirs = discover_trial_dirs(FIXTURE_ROOT)
        self.assertEqual(dirs, [FIXTURE_TRIAL.resolve()])


class PersistIngestTest(unittest.TestCase):
    def test_idempotent_ingest_and_roundtrip(self):
        with tempfile.TemporaryDirectory() as temporary:
            db_path = Path(temporary) / "skillgraph.sqlite"
            with Database(db_path) as db:
                first = ingest_path(db, FIXTURE_ROOT)
                second = ingest_path(db, FIXTURE_ROOT)
                self.assertEqual(first, second)

                loaded = db.get_trajectory(first[0])
                self.assertIsNotNone(loaded)
                assert loaded is not None
                self.assertIsInstance(loaded.turns[0], UserTurn)
                self.assertEqual(loaded.user_turn.prompt.instruction_source, "instruction.md")
                bash = next(
                    call
                    for turn in loaded.agent_turns
                    for call in turn.tool_calls
                    if call.name == "bash_command"
                )
                self.assertTrue(bash.command)
                json.dumps(loaded.to_dict())


if __name__ == "__main__":
    unittest.main()
