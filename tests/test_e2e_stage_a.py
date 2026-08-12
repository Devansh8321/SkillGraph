"""End-to-end Stage A ingest against real Harbor export trials."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from skillgraph.cli import main as cli_main
from skillgraph.db import Database
from skillgraph.ingest import discover_trial_dirs, ingest_path, load_trajectory
from skillgraph.models import AgentTurn, TurnKind, UserTurn


EXPORT_ROOT = Path(
    "/Users/devansh/Desktop/Work/exports/"
    "suf100-terminus2-glm51-3e74d4f9-raw-harbor-tb2-v2"
)

E2E_TRIAL_DIRS = [
    EXPORT_ROOT
    / "agent_runs/ts/9b1de3bf-9655-489a-813f-e8a7adf81290"
    / "source-useful-5003-realistic-100-20260709t084445z/tasks"
    / "shard000__software_development__buildsecretvaultcli2"
    / "8bc6a3ef-9b78-4985-ab20-12026e1e2412",
    EXPORT_ROOT
    / "agent_runs/ts/9b1de3bf-9655-489a-813f-e8a7adf81290"
    / "source-useful-5003-realistic-100-20260709t084445z/tasks"
    / "shard000__software_development__buildcsvquerycli2"
    / "96e3ea17-0006-4cd4-a4b4-2b774723f1cc",
    EXPORT_ROOT
    / "agent_runs/ts/9b1de3bf-9655-489a-813f-e8a7adf81290"
    / "source-useful-5003-realistic-100-20260709t084445z/tasks"
    / "shard000__software_development__buildcascadingconfigparsercli"
    / "0122b73c-ccc4-43b0-88e3-cfeee5caa90c",
]

EXPECTED_TRIAL_IDS = [
    "8bc6a3ef-9b78-4985-ab20-12026e1e2412",
    "96e3ea17-0006-4cd4-a4b4-2b774723f1cc",
    "0122b73c-ccc4-43b0-88e3-cfeee5caa90c",
]


def _export_available() -> bool:
    return all((path / "trajectory.json").is_file() for path in E2E_TRIAL_DIRS)


def _run_cli(argv: list[str]) -> tuple[int, str]:
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = cli_main(argv)
    return code, buffer.getvalue()


@unittest.skipUnless(_export_available(), "suf100 Harbor export not present on this machine")
class StageAEndToEndTest(unittest.TestCase):
    def test_load_three_real_trajectories(self):
        for path, trial_id in zip(E2E_TRIAL_DIRS, EXPECTED_TRIAL_IDS, strict=True):
            trajectory = load_trajectory(path)
            self.assertEqual(trajectory.trial_id, trial_id)
            self.assertIsInstance(trajectory.turns[0], UserTurn)
            self.assertEqual(trajectory.user_turn.prompt.instruction_source, "instruction.md")
            self.assertTrue(trajectory.user_turn.prompt.task_instruction.strip())
            self.assertTrue(trajectory.agent_turns)
            bash = next(
                call
                for turn in trajectory.agent_turns
                for call in turn.tool_calls
                if call.name == "bash_command"
            )
            self.assertTrue(bash.command)
            self.assertTrue(any(turn.kind == TurnKind.SUBSTANTIVE for turn in trajectory.agent_turns))

    def test_ingest_tree_slice_persist_show_cli(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle = root / "e2e_bundle"
            for path in E2E_TRIAL_DIRS:
                dest = bundle / path.parent.name / path.name
                dest.mkdir(parents=True)
                for name in (
                    "trajectory.json",
                    "metrics.json",
                    "execution_result.json",
                    "verifier_output.json",
                ):
                    src = path / name
                    if src.is_file():
                        (dest / name).write_bytes(src.read_bytes())
                # Copy canonical instruction.md from task_bundles into the trial dir.
                parts = path.parts
                idx = parts.index("agent_runs")
                instr = Path(*parts[:idx], "task_bundles", *parts[idx + 1 : -1]) / "instruction.md"
                if instr.is_file():
                    (dest / "instruction.md").write_bytes(instr.read_bytes())
                verifier_src = path / "verifier" / "output.json"
                if verifier_src.is_file():
                    (dest / "verifier").mkdir()
                    (dest / "verifier" / "output.json").write_bytes(verifier_src.read_bytes())

            self.assertEqual(len(discover_trial_dirs(bundle)), 3)

            db_path = root / "stage_a.sqlite"
            with Database(db_path) as db:
                ids = ingest_path(db, bundle)
                self.assertEqual(sorted(ids), sorted(EXPECTED_TRIAL_IDS))
                for trial_id in EXPECTED_TRIAL_IDS:
                    trajectory = db.get_trajectory(trial_id)
                    self.assertIsNotNone(trajectory)
                    assert trajectory is not None
                    self.assertIsInstance(trajectory.turns[0], UserTurn)
                    self.assertEqual(trajectory.user_turn.prompt.instruction_source, "instruction.md")
                    self.assertTrue(all(isinstance(t, AgentTurn) for t in trajectory.turns[1:]))
                    self.assertTrue(
                        any(c.command for t in trajectory.agent_turns for c in t.tool_calls if c.name == "bash_command")
                    )

            code, show_out = _run_cli(["--db", str(db_path), "show", EXPECTED_TRIAL_IDS[0]])
            self.assertEqual(code, 0)
            show_payload = json.loads(show_out)
            self.assertEqual(show_payload["turns"][0]["prompt"]["instruction_source"], "instruction.md")
            self.assertIn("command", show_payload["turns"][1]["tool_calls"][0])
            self.assertNotIn("tool_call_id", show_payload["turns"][1]["tool_calls"][0])


if __name__ == "__main__":
    unittest.main()
