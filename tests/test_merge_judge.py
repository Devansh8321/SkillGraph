"""Unit tests for polarity merge judge (no HF)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from skillgraph.extract.contracts import ContractError
from skillgraph.graph.merge_judge import (
    FakeMergeJudge,
    MergeJudgeResult,
    MergeMember,
    label_output_polarity,
    labels_artifact_conflict,
    refine_clusters,
    validate_merge_polarity_judge,
)
from skillgraph.graph.prompts_merge_judge import MERGE_POLARITY_JUDGE_SCHEMA


def _unit2(cos_with_e0: float) -> list[float]:
    """2D unit vector with given cosine to [1, 0]."""
    s = math.sqrt(max(0.0, 1.0 - cos_with_e0 * cos_with_e0))
    return [cos_with_e0, s]


def test_validate_merge_ok():
    r = validate_merge_polarity_judge(
        {
            "schema_version": MERGE_POLARITY_JUDGE_SCHEMA,
            "decision": "merge",
            "conflict_type": "none",
            "reason": "paraphrase same absent",
        }
    )
    assert r.decision == "merge"


def test_validate_split_requires_conflict():
    try:
        validate_merge_polarity_judge(
            {
                "schema_version": MERGE_POLARITY_JUDGE_SCHEMA,
                "decision": "split",
                "conflict_type": "none",
                "reason": "bad",
            }
        )
    except ContractError:
        return
    raise AssertionError("expected ContractError")


def test_refine_splits_verification_polarity():
    members = [
        MergeMember(label="render output present, background verified, spheres verified"),
        MergeMember(
            label="render output present, background verified, spheres unverified"
        ),
        MergeMember(label="script present, placeholder render, ray-traced output absent"),
        MergeMember(
            label="render script present, ray tracing absent, placeholder output only"
        ),
    ]
    # HAC put 0+1 together and 2+3 together
    hac = [0, 0, 1, 1]
    out = refine_clusters(
        members=members, hac_labels=hac, judge=FakeMergeJudge()
    )
    assert out.n_multi_judged == 2
    assert out.n_split == 1
    assert out.n_merge_kept == 1
    # spheres verified vs unverified must not share a final cluster
    assert out.cluster_labels[0] != out.cluster_labels[1]
    # paraphrase absents stay together
    assert out.cluster_labels[2] == out.cluster_labels[3]


def test_refine_reattaches_orphan_within_threshold():
    """Split orphan can join another cluster if complete_d ≤ t and judge ok."""
    members = [
        MergeMember(label="render output present, background verified, spheres verified"),
        MergeMember(
            label="render output present, background verified, spheres unverified"
        ),
        MergeMember(label="render output present, background verified, objects unverified"),
    ]
    # 0+1 HAC together (will split); 2 alone. Orphan 1 is close to 2.
    hac = [0, 0, 1]
    # distances: 0-1 close, 1-2 within t, 0-2 far
    dist = [
        [0.0, 0.05, 0.20],
        [0.05, 0.0, 0.08],
        [0.20, 0.08, 0.0],
    ]
    out = refine_clusters(
        members=members,
        hac_labels=hac,
        judge=FakeMergeJudge(),
        distance_matrix=dist,
        distance_threshold=0.10,
    )
    assert out.n_split == 1
    assert out.n_reattached == 1
    # verified stays apart from unverified; unverified joins objects unverified
    assert out.cluster_labels[0] != out.cluster_labels[1]
    assert out.cluster_labels[1] == out.cluster_labels[2]


def test_same_state_disabled_by_default():
    members = [
        MergeMember(label="render output present, background verified, objects unverified"),
        MergeMember(label="render output present, background verified, spheres unverified"),
    ]
    # centroid d = 0.10 for singletons
    v0 = _unit2(1.0)
    v1 = _unit2(0.90)
    dist = [
        [0.0, 0.10],
        [0.10, 0.0],
    ]
    out = refine_clusters(
        members=members,
        hac_labels=[0, 1],
        judge=FakeMergeJudge(),
        distance_matrix=dist,
        distance_threshold=0.10,
        enable_same_state=False,
        vectors=[v0, v1],
    )
    assert out.same_state_enabled is False
    assert out.n_same_state_considered == 0
    assert out.cluster_labels[0] != out.cluster_labels[1]


def test_same_state_merges_wording_drift():
    members = [
        MergeMember(label="render output present, background verified, objects unverified"),
        MergeMember(label="render output present, background verified, spheres unverified"),
    ]
    v0 = _unit2(1.0)
    v1 = _unit2(0.90)  # centroid d = 0.10 < 0.12
    dist = [
        [0.0, 0.10],
        [0.10, 0.0],
    ]
    out = refine_clusters(
        members=members,
        hac_labels=[0, 1],
        judge=FakeMergeJudge(),
        distance_matrix=dist,
        distance_threshold=0.10,
        enable_same_state=True,
        same_state_max_dist=0.12,
        same_state_vote_threshold=0.8,
        vectors=[v0, v1],
    )
    assert out.same_state_enabled is True
    assert out.n_same_state_merged == 1
    assert out.cluster_labels[0] == out.cluster_labels[1]


def test_same_state_skips_far_centroids():
    members = [
        MergeMember(label="render output present, background verified, objects unverified"),
        MergeMember(label="render output present, background verified, spheres unverified"),
    ]
    v0 = _unit2(1.0)
    v1 = _unit2(0.80)  # d = 0.20 > 0.12
    dist = [
        [0.0, 0.20],
        [0.20, 0.0],
    ]
    out = refine_clusters(
        members=members,
        hac_labels=[0, 1],
        judge=FakeMergeJudge(),
        distance_matrix=dist,
        distance_threshold=0.10,
        enable_same_state=True,
        same_state_max_dist=0.12,
        vectors=[v0, v1],
    )
    assert out.n_same_state_merged == 0
    assert out.cluster_labels[0] != out.cluster_labels[1]


def test_same_state_skips_polarity_blocked():
    members = [
        MergeMember(label="render output present, background verified, spheres verified"),
        MergeMember(label="render output present, background verified, spheres unverified"),
    ]
    # Make HAC put them together so polarity split blocks them, then same-state cannot rematch
    v0 = _unit2(1.0)
    v1 = _unit2(0.95)
    dist = [
        [0.0, 0.05],
        [0.05, 0.0],
    ]
    out = refine_clusters(
        members=members,
        hac_labels=[0, 0],
        judge=FakeMergeJudge(),
        distance_matrix=dist,
        distance_threshold=0.10,
        enable_same_state=True,
        same_state_max_dist=0.12,
        vectors=[v0, v1],
    )
    assert out.n_split == 1
    assert out.cluster_labels[0] != out.cluster_labels[1]
    # blocked pair should prevent same-state rematch
    assert out.n_same_state_merged == 0


def test_same_state_requires_all_small_members_pass_vote():
    """Small cluster of 2 vs large of 1: both small members must vote merge."""
    members = [
        MergeMember(label="render output present, background verified, objects unverified"),
        MergeMember(label="render output present, background verified, spheres unverified"),
        MergeMember(label="render output present, background verified, spheres verified"),
    ]
    # 0+1 HAC keep (merge); 2 alone. Same-state: small={2} vs large={0,1}.
    # Fake judge: 2 vs 0/1 has spheres verified vs unverified → keep_separate.
    # Even if centroids close, votes fail.
    v0 = _unit2(1.0)
    v1 = _unit2(0.99)
    v2 = _unit2(0.95)
    dist = [
        [0.0, 0.01, 0.05],
        [0.01, 0.0, 0.05],
        [0.05, 0.05, 0.0],
    ]
    out = refine_clusters(
        members=members,
        hac_labels=[0, 0, 1],
        judge=FakeMergeJudge(),
        distance_matrix=dist,
        distance_threshold=0.10,
        enable_same_state=True,
        same_state_max_dist=0.12,
        same_state_vote_threshold=0.8,
        vectors=[v0, v1, v2],
    )
    assert out.n_merge_kept == 1
    assert out.n_same_state_merged == 0
    assert out.cluster_labels[2] != out.cluster_labels[0]


@dataclass
class AlwaysMergeJudge:
    """Judge that always merges — used to prove deterministic guards fire."""

    model_id: str = "always-merge"

    def judge_members(self, members: Sequence[MergeMember]) -> MergeJudgeResult:
        return MergeJudgeResult(
            decision="merge",
            conflict_type="none",
            reason="always merge",
            raw={},
        )

    def judge_same_state(
        self,
        cluster_a: Sequence[MergeMember],
        cluster_b: Sequence[MergeMember],
    ) -> MergeJudgeResult:
        return MergeJudgeResult(
            decision="merge",
            conflict_type="none",
            reason="always merge",
            raw={},
        )


def test_label_output_polarity_and_conflict():
    assert label_output_polarity("render script present, PPM output absent") == "absent"
    assert label_output_polarity("render output present, pixel values correct") == "present"
    assert labels_artifact_conflict(
        [
            "render script present, PPM output absent, correctness unverified",
            "render output present, pixel values correct, determinism unverified",
        ]
    )
    assert not labels_artifact_conflict(
        [
            "script present, ray-traced output absent",
            "placeholder render, output absent",
        ]
    )


def test_reattach_refuses_absent_vs_present_even_if_llm_merges():
    """#75/#105-style trap: deterministic guard blocks always-merge LLM."""
    members = [
        MergeMember(
            label="render script present, PPM output absent, correctness unverified"
        ),
        MergeMember(
            label="render output present, pixel values correct, determinism unverified"
        ),
    ]
    hac = [0, 0]
    dist = [
        [0.0, 0.05],
        [0.05, 0.0],
    ]
    out = refine_clusters(
        members=members,
        hac_labels=hac,
        judge=AlwaysMergeJudge(),
        distance_matrix=dist,
        distance_threshold=0.10,
    )
    assert out.n_split == 1
    assert out.n_merge_kept == 0
    assert out.n_reattached == 0
    assert out.cluster_labels[0] != out.cluster_labels[1]
    cluster_calls = [c for c in out.calls if c.kind == "cluster"]
    assert cluster_calls
    assert cluster_calls[0].result.decision == "split"
    assert cluster_calls[0].result.conflict_type == "artifact_polarity"
    assert cluster_calls[0].result.raw.get("guard") == "cluster_artifact_override"


def test_bridge_harden_keeps_blocked_pair_apart():
    """A↔B blocked; A↔C and C↔B merge must not reunite A and B via UF bridge."""
    members = [
        MergeMember(label="render output present, background verified, spheres verified"),
        MergeMember(
            label="render output present, background verified, spheres unverified"
        ),
        MergeMember(label="render output present, background verified"),
    ]
    # All three in one HAC cluster → polarity split on 0+1; Fake merges 0-2 and 1-2.
    out = refine_clusters(
        members=members,
        hac_labels=[0, 0, 0],
        judge=FakeMergeJudge(),
    )
    assert out.n_split == 1
    assert out.cluster_labels[0] != out.cluster_labels[1]
    # Bridge member may join one side, but not both into one component with 0 and 1.
    assert not (
        out.cluster_labels[0] == out.cluster_labels[2]
        and out.cluster_labels[1] == out.cluster_labels[2]
    )


def test_reattach_guard_blocks_absent_joining_present_cluster():
    """Orphan with PPM absent must not reattach into an output-present cluster."""
    members = [
        MergeMember(
            label="render script present, PPM output absent, correctness unverified"
        ),
        MergeMember(
            label="render output present, background verified, spheres unverified"
        ),
        MergeMember(
            label="render output present, background verified, objects unverified"
        ),
    ]
    # 0+1 HAC → split (Fake + artifact); 2 alone present. Orphan 0 close to {2}.
    hac = [0, 0, 1]
    dist = [
        [0.0, 0.05, 0.08],
        [0.05, 0.0, 0.20],
        [0.08, 0.20, 0.0],
    ]
    out = refine_clusters(
        members=members,
        hac_labels=hac,
        judge=AlwaysMergeJudge(),
        distance_matrix=dist,
        distance_threshold=0.10,
    )
    assert out.n_reattached == 0
    assert out.cluster_labels[0] != out.cluster_labels[2]
    assert any(
        c.kind == "reattach" and c.meta.get("guard") == "artifact_conflict"
        for c in out.calls
    )


def test_extract_json_after_cot():
    from skillgraph.graph.merge_judge import _extract_json_object

    text = (
        "Labels conflict on PPM.\n"
        '{"schema_version":"skillgraph.merge-polarity-judge.v1",'
        '"decision":"split","conflict_type":"artifact_polarity",'
        '"reason":"PPM absent vs present"}'
    )
    obj = _extract_json_object(text)
    assert obj["decision"] == "split"
