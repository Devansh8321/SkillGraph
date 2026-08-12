from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from skillgraph.db import Database
from skillgraph.extract.pipeline import extract_trajectory
from skillgraph.graph.embed import FakeEmbedder
from skillgraph.graph.global_skill_judge import (
    ApiGlobalSkillJudge,
    FakeGlobalSkillJudge,
    validate_global_skill_judge,
)
from skillgraph.llm import CompletionResult, LLMUsage
from skillgraph.graph.models import KAPPA_SIG_OUTBOUND_PAIR
from skillgraph.graph.pipeline import build_stage_c_run
from skillgraph.graph.stage_d_pipeline import embed_stage_c_run
from skillgraph.graph.prompts_global_skill import (
    GLOBAL_SKILL_JUDGE_VERSION,
    build_global_skill_user,
    format_triples_block,
)
from skillgraph.graph.stage_e import (
    STAGE_E_GRAPH_SCHEMA,
    BridgeBucket,
    ClusterMember,
    EdgeWitness,
    SigmaAssignment,
    StageEFreeze,
    attach_global_skills,
    bucket_outbound_bridges,
    collect_outbound_witnesses,
    freeze_from_judge,
    load_judge_membership,
    run_stage_e_from_judge,
    sink_pre_hashes,
    write_stage_e_viz_html,
)
from skillgraph.ingest import ingest_path
from skillgraph.extract.contracts import ContractError
from tests.test_stage_c_project import CombinedExtractLabelLLM


FIXTURE_TRIAL = (
    Path(__file__).parent
    / "fixtures"
    / "trial_shelltasktracker"
    / "0fc09309-3730-4b8e-8dd1-0bf9e940e462"
)


def _witness(
    *,
    edge_id: str,
    skill_id: str,
    cluster_pre: str,
    cluster_post: str,
    sigma_pre: str,
    sigma_post: str,
    desc: str = "do thing",
    verb: str = "Inspect",
) -> EdgeWitness:
    return EdgeWitness(
        edge_id=edge_id,
        skill_id=skill_id,
        cluster_pre=cluster_pre,
        cluster_post=cluster_post,
        sigma_pre_id=sigma_pre,
        sigma_post_id=sigma_post,
        pre_label=f"pre-{cluster_pre}",
        post_label=f"post-{cluster_post}",
        pre_local=None,
        post_local=None,
        skill={
            "local_description": desc,
            "action_verb": verb,
            "kind": "inspection",
        },
        stage_c_run_id="sc1",
    )


class LoadJudgeMembershipTest(unittest.TestCase):
    def test_loads_unique_hashes(self) -> None:
        judge = {
            "final_clusters": [
                {
                    "cluster_label": "0",
                    "members": [
                        {"content_hash": "h1", "label": "a"},
                        {"content_hash": "h1", "label": "dup"},
                        {"content_hash": "h2", "label": "b"},
                    ],
                },
                {
                    "cluster_label": "1",
                    "members": [{"content_hash": "h3", "label": "c"}],
                },
            ]
        }
        members = load_judge_membership(judge)
        self.assertEqual(len(members), 3)
        by_h = {m.content_hash: m for m in members}
        self.assertEqual(by_h["h1"].cluster_id, "0")
        self.assertEqual(by_h["h1"].label, "a")
        self.assertEqual(by_h["h3"].cluster_id, "1")


class BucketOutboundTest(unittest.TestCase):
    def test_group_by_destination(self) -> None:
        ws = [
            _witness(
                edge_id="e1",
                skill_id="s1",
                cluster_pre="A",
                cluster_post="B",
                sigma_pre="p1",
                sigma_post="q1",
            ),
            _witness(
                edge_id="e2",
                skill_id="s2",
                cluster_pre="A",
                cluster_post="B",
                sigma_pre="p2",
                sigma_post="q2",
            ),
            _witness(
                edge_id="e3",
                skill_id="s3",
                cluster_pre="A",
                cluster_post="C",
                sigma_pre="p1",
                sigma_post="q3",
            ),
            _witness(
                edge_id="e4",
                skill_id="s4",
                cluster_pre="B",
                cluster_post="C",
                sigma_pre="q1",
                sigma_post="q3",
            ),
        ]
        buckets = bucket_outbound_bridges(ws)
        keys = {(b.cluster_pre, b.cluster_post): b.support for b in buckets}
        self.assertEqual(keys[("A", "B")], 2)
        self.assertEqual(keys[("A", "C")], 1)
        self.assertEqual(keys[("B", "C")], 1)
        self.assertEqual(len(buckets), 3)

    def test_self_loop_allowed(self) -> None:
        ws = [
            _witness(
                edge_id="e1",
                skill_id="s1",
                cluster_pre="A",
                cluster_post="A",
                sigma_pre="p1",
                sigma_post="p2",
                desc="stay in state",
            )
        ]
        buckets = bucket_outbound_bridges(ws)
        self.assertEqual(len(buckets), 1)
        self.assertEqual(buckets[0].cluster_pre, "A")
        self.assertEqual(buckets[0].cluster_post, "A")
        self.assertEqual(buckets[0].support, 1)

    def test_coverage_every_witness_in_one_bucket(self) -> None:
        ws = [
            _witness(
                edge_id=f"e{i}",
                skill_id=f"s{i}",
                cluster_pre="A" if i % 2 == 0 else "B",
                cluster_post="B" if i < 3 else "A",
                sigma_pre=f"p{i}",
                sigma_post=f"q{i}",
            )
            for i in range(5)
        ]
        buckets = bucket_outbound_bridges(ws)
        seen = sum(b.support for b in buckets)
        self.assertEqual(seen, len(ws))


class SinkPreHashesTest(unittest.TestCase):
    def test_sink_member_with_no_outbound(self) -> None:
        freeze = StageEFreeze(
            members=[
                ClusterMember("0", "h_active", "active"),
                ClusterMember("0", "h_sink", "sink"),
                ClusterMember("1", "h_other", "other"),
            ],
            sigma_assignments=[
                SigmaAssignment("sig_a", "h_active", "0", "sc", "pre", "active"),
                SigmaAssignment("sig_sink", "h_sink", "0", "sc", "pre", "sink"),
                SigmaAssignment("sig_b", "h_other", "1", "sc", "post", "other"),
            ],
            hash_to_cluster={"h_active": "0", "h_sink": "0", "h_other": "1"},
            sigma_to_cluster={"sig_a": "0", "sig_sink": "0", "sig_b": "1"},
            cluster_labels={"0": ["active", "sink"], "1": ["other"]},
            n_clusters=2,
            n_unique_hashes=3,
        )
        witnesses = [
            _witness(
                edge_id="e1",
                skill_id="s1",
                cluster_pre="0",
                cluster_post="1",
                sigma_pre="sig_a",
                sigma_post="sig_b",
            )
        ]
        orphans = sink_pre_hashes(freeze, witnesses)
        hashes = {o["content_hash"] for o in orphans}
        self.assertIn("h_sink", hashes)
        self.assertNotIn("h_active", hashes)
        self.assertIn("h_other", hashes)


class FakeLlmAttachTest(unittest.TestCase):
    def test_fake_judge_attaches_kappa(self) -> None:
        bucket = BridgeBucket(
            cluster_pre="0",
            cluster_post="1",
            witnesses=[
                _witness(
                    edge_id="e1",
                    skill_id="s1",
                    cluster_pre="0",
                    cluster_post="1",
                    sigma_pre="p",
                    sigma_post="q",
                    verb="Install",
                    desc="Install missing package",
                )
            ],
        )
        attach_global_skills([bucket], FakeGlobalSkillJudge(), skip_llm=False)
        assert bucket.global_skill is not None
        self.assertTrue(bucket.global_skill.name.startswith("Fake:"))
        self.assertFalse(bucket.global_skill.failed)
        self.assertEqual(bucket.global_skill.kappa_sig, KAPPA_SIG_OUTBOUND_PAIR)
        self.assertEqual(bucket.global_skill.support, 1)

    def test_fake_judge_records_call_log(self) -> None:
        judge = FakeGlobalSkillJudge()
        bucket = BridgeBucket(
            cluster_pre="0",
            cluster_post="1",
            witnesses=[
                _witness(
                    edge_id="e1",
                    skill_id="s1",
                    cluster_pre="0",
                    cluster_post="1",
                    sigma_pre="p",
                    sigma_post="q",
                )
            ],
        )
        log = attach_global_skills([bucket], judge, skip_llm=False)
        self.assertEqual(len(log), 1)
        self.assertEqual(log[0].item_key, "0->1")
        self.assertIn("messages", log[0].request)
        self.assertEqual(len(log[0].request["messages"]), 2)
        self.assertIn("Triples", log[0].request["messages"][1]["content"])

    def test_fail_fast_switches_to_heuristic(self) -> None:
        class AlwaysFail:
            model = "fail-model"
            call_log: list = []

            def complete_json(self, *, system: str, user: str):
                raise RuntimeError("boom")

        from skillgraph.graph.global_skill_judge import ApiGlobalSkillJudge

        judge = ApiGlobalSkillJudge(llm=AlwaysFail(), max_attempts=1)
        buckets = [
            BridgeBucket(
                cluster_pre=str(i),
                cluster_post=str(i + 1),
                witnesses=[
                    _witness(
                        edge_id=f"e{i}",
                        skill_id=f"s{i}",
                        cluster_pre=str(i),
                        cluster_post=str(i + 1),
                        sigma_pre=f"p{i}",
                        sigma_post=f"q{i}",
                    )
                ],
            )
            for i in range(6)
        ]
        with tempfile.TemporaryDirectory() as temporary:
            progress = Path(temporary) / "progress.json"
            log = attach_global_skills(
                buckets,
                judge,
                skip_llm=False,
                progress_every=1,
                fail_fast_after=2,
                run_id="t",
                model_id="fail-model",
                progress_path=progress,
                checkpoint_every=0,
            )
            # 2 bridges × 1 attempt each before fail-fast, then heuristics (no more API log)
            self.assertEqual(len(log), 2)
            self.assertTrue(progress.is_file())
            prog = json.loads(progress.read_text())
            self.assertEqual(prog["status"], "complete")
            self.assertEqual(prog["total"], 6)
            self.assertTrue(all(b.global_skill and b.global_skill.failed for b in buckets))

    def test_skip_llm_marks_failed(self) -> None:
        bucket = BridgeBucket(
            cluster_pre="0",
            cluster_post="1",
            witnesses=[
                _witness(
                    edge_id="e1",
                    skill_id="s1",
                    cluster_pre="0",
                    cluster_post="1",
                    sigma_pre="p",
                    sigma_post="q",
                )
            ],
        )
        attach_global_skills([bucket], None, skip_llm=True)
        assert bucket.global_skill is not None
        self.assertTrue(bucket.global_skill.failed)


class TriplesPayloadTest(unittest.TestCase):
    def test_format_triples_prefers_local_over_label(self) -> None:
        w = _witness(
            edge_id="e1",
            skill_id="s1",
            cluster_pre="0",
            cluster_post="1",
            sigma_pre="p",
            sigma_post="q",
            desc="Install glm headers",
        )
        d = w.to_dict()
        d["pre_local"] = "Build fails: missing glm/glm.hpp"
        d["post_local"] = "Build succeeds with math headers present"
        d["pre_label"] = "short pre label"
        d["post_label"] = "short post label"
        block = format_triples_block([d])
        self.assertIn("1. pre: Build fails: missing glm/glm.hpp", block)
        self.assertIn("skill: Install glm headers", block)
        self.assertIn("post: Build succeeds with math headers present", block)
        self.assertNotIn("short pre label", block)
        self.assertNotIn("facets:", block)

    def test_build_user_has_no_cluster_label_dump(self) -> None:
        w = _witness(
            edge_id="e1",
            skill_id="s1",
            cluster_pre="0",
            cluster_post="1",
            sigma_pre="p",
            sigma_post="q",
            desc="Check sphere colors",
        )
        user = build_global_skill_user(witnesses=[w.to_dict()])
        self.assertIn("Triples (1):", user)
        self.assertIn("pre:", user)
        self.assertIn("skill:", user)
        self.assertIn("post:", user)
        self.assertNotIn("Cluster A", user)
        self.assertNotIn("Cluster B", user)
        self.assertNotIn("facets:", user)
        self.assertEqual(GLOBAL_SKILL_JUDGE_VERSION, "global-skill-judge-v2")

    def test_label_fallback_when_local_missing(self) -> None:
        w = _witness(
            edge_id="e1",
            skill_id="s1",
            cluster_pre="0",
            cluster_post="1",
            sigma_pre="p",
            sigma_post="q",
        )
        block = format_triples_block([w.to_dict()])
        self.assertIn("pre: pre-0", block)
        self.assertIn("post: post-1", block)


class ApiGlobalSkillJudgeTest(unittest.TestCase):
    def test_api_judge_logs_request_and_validates(self) -> None:
        class Scripted:
            model = "glm-5.1"

            def complete_json(self, *, system: str, user: str) -> CompletionResult:
                out = {
                    "schema_version": "skillgraph.global-skill.v1",
                    "decision": "emit",
                    "name": "Install deps",
                    "description": "Install missing packages.",
                    "reason": "dominant install",
                }
                return CompletionResult(
                    output=out,
                    request={
                        "model": self.model,
                        "messages": [
                            {"role": "system", "content": system},
                            {"role": "user", "content": user},
                        ],
                    },
                    response_text=json.dumps(out),
                    usage=LLMUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                )

        judge = ApiGlobalSkillJudge(llm=Scripted())
        w = _witness(
            edge_id="e1",
            skill_id="s1",
            cluster_pre="0",
            cluster_post="1",
            sigma_pre="p",
            sigma_post="q",
            verb="Install",
            desc="Install package",
        )
        result = judge.judge_bridge(witnesses=[w.to_dict()], item_key="0->1")
        self.assertEqual(result.name, "Install deps")
        self.assertFalse(result.failed)
        self.assertEqual(len(judge.call_log), 1)
        self.assertEqual(judge.call_log[0].usage.get("total_tokens"), 15)
        self.assertIn("Triples", judge.call_log[0].request["messages"][1]["content"])


class ValidateGlobalSkillTest(unittest.TestCase):
    def test_valid_payload(self) -> None:
        result = validate_global_skill_judge(
            {
                "schema_version": "skillgraph.global-skill.v1",
                "decision": "emit",
                "name": "Install deps",
                "description": "Install missing packages so tests can run.",
                "reason": "dominant install verb",
            }
        )
        self.assertEqual(result.name, "Install deps")
        self.assertFalse(result.failed)

    def test_rejects_bad_schema(self) -> None:
        with self.assertRaises(ContractError):
            validate_global_skill_judge({"schema_version": "nope", "decision": "emit"})


class StageEIntegrationTest(unittest.TestCase):
    def test_freeze_project_bucket_persist_viz(self) -> None:
        llm = CombinedExtractLabelLLM()
        embedder = FakeEmbedder(dim=8)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            db_path = root / "skillgraph.sqlite"
            judge_path = root / "judge.json"
            out_json = root / "stage_e.json"
            out_viz = root / "stage_e_viz.html"

            with Database(db_path) as db:
                trial_id = ingest_path(db, FIXTURE_TRIAL.parent)[0]
                extraction_run_id = extract_trajectory(db, llm, trial_id)
                stage_c_id = build_stage_c_run(
                    db, extraction_run_id, label=True, llm=llm
                )
                stage_c = db.get_stage_c_run(stage_c_id)
                assert stage_c is not None
                self.assertGreaterEqual(len(stage_c.edges), 1)
                self.assertGreaterEqual(len(stage_c.labels), 2)

                embed_stage_c_run(db, stage_c_id, embedder)

                # Split hashes into two clusters by order for a known A→B bridge surface.
                hashes = sorted({lab.content_hash for lab in stage_c.labels})
                self.assertGreaterEqual(len(hashes), 2)
                mid = max(1, len(hashes) // 2)
                cluster0 = hashes[:mid]
                cluster1 = hashes[mid:] or [hashes[-1]]
                label_by_hash = {lab.content_hash: lab.label for lab in stage_c.labels}
                judge = {
                    "judge_prompt_version": "test-v0",
                    "final_clusters": [
                        {
                            "cluster_label": "0",
                            "members": [
                                {
                                    "content_hash": h,
                                    "label": label_by_hash.get(h, h[:8]),
                                }
                                for h in cluster0
                            ],
                        },
                        {
                            "cluster_label": "1",
                            "members": [
                                {
                                    "content_hash": h,
                                    "label": label_by_hash.get(h, h[:8]),
                                }
                                for h in cluster1
                            ],
                        },
                    ],
                }
                judge_path.write_text(json.dumps(judge), encoding="utf-8")

                freeze = freeze_from_judge(db, judge)
                self.assertEqual(freeze.n_unique_hashes, len(hashes))
                self.assertEqual(len(freeze.skipped_hashes), 0)
                self.assertEqual(
                    len(freeze.sigma_assignments), len(stage_c.labels)
                )

                witnesses = collect_outbound_witnesses(db, freeze)
                self.assertGreaterEqual(len(witnesses), 1)
                # Outbound-only: every witness pre is assigned.
                for w in witnesses:
                    self.assertIn(w.sigma_pre_id, freeze.sigma_to_cluster)
                    self.assertIn(w.sigma_post_id, freeze.sigma_to_cluster)

                buckets = bucket_outbound_bridges(witnesses)
                self.assertGreaterEqual(len(buckets), 1)
                # Self-loop or cross-cluster both fine; coverage holds.
                self.assertEqual(sum(b.support for b in buckets), len(witnesses))

                report = run_stage_e_from_judge(
                    db,
                    judge_path=judge_path,
                    out_json=out_json,
                    out_viz=out_viz,
                    skip_llm=False,
                    fake_llm=True,
                    persist=True,
                )

            self.assertEqual(report["schema"], STAGE_E_GRAPH_SCHEMA)
            self.assertEqual(report["n_clusters"], 2)
            self.assertGreaterEqual(report["n_buckets"], 1)
            self.assertEqual(report["backend"], "fake")
            self.assertGreaterEqual(report["llm_usage"]["llm_calls"], 1)
            self.assertTrue(out_json.is_file())
            self.assertTrue(out_viz.is_file())
            llm_calls_path = Path(report["llm_calls_path"])
            self.assertTrue(llm_calls_path.is_file())
            calls = json.loads(llm_calls_path.read_text(encoding="utf-8"))
            self.assertEqual(calls["schema"], "skillgraph.stage-e-llm-calls.v1")
            self.assertGreaterEqual(len(calls["exchanges"]), 1)
            self.assertIn("messages", calls["exchanges"][0]["request"])
            viz = out_viz.read_text(encoding="utf-8")
            self.assertIn("Stage E seed-family graph", viz)
            self.assertIn("Outbound", viz)
            self.assertIn("vis-network", viz)

            with Database(db_path) as db:
                row = db.row(
                    "SELECT status, n_buckets, llm_calls FROM stage_e_runs WHERE id=?",
                    (report["run_id"],),
                )
                assert row is not None
                self.assertEqual(row["status"], "complete")
                self.assertEqual(int(row["n_buckets"]), report["n_buckets"])
                self.assertGreaterEqual(int(row["llm_calls"]), 1)
                n_mem = db.row(
                    "SELECT COUNT(*) AS n FROM stage_e_cluster_members WHERE run_id=?",
                    (report["run_id"],),
                )
                assert n_mem is not None
                self.assertEqual(int(n_mem["n"]), report["n_unique_hashes"])
                n_br = db.row(
                    "SELECT COUNT(*) AS n FROM stage_e_bridges WHERE run_id=?",
                    (report["run_id"],),
                )
                assert n_br is not None
                self.assertEqual(int(n_br["n"]), report["n_buckets"])
                n_llm = db.row(
                    "SELECT COUNT(*) AS n FROM stage_e_llm_exchanges WHERE run_id=?",
                    (report["run_id"],),
                )
                assert n_llm is not None
                self.assertGreaterEqual(int(n_llm["n"]), 1)

    def test_viz_writer_standalone(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "viz.html"
            write_stage_e_viz_html(
                {
                    "run_id": "r1",
                    "n_clusters": 1,
                    "n_buckets": 0,
                    "n_witnesses": 0,
                    "model_id": None,
                    "clusters": [
                        {
                            "cluster_id": "0",
                            "size": 1,
                            "labels": ["alone"],
                            "member_hashes": ["h"],
                        }
                    ],
                    "bridges": [],
                },
                path,
            )
            text = path.read_text(encoding="utf-8")
            self.assertIn("No outbound bridges (sink)", text)


if __name__ == "__main__":
    unittest.main()
