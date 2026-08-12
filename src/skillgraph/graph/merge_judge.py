"""Stage D polarity merge judge (local HF Qwen on lux)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence

from skillgraph.extract.contracts import ContractError

from .prompts_merge_judge import (
    MERGE_POLARITY_JUDGE_SCHEMA,
    MERGE_POLARITY_JUDGE_SYSTEM,
    MERGE_POLARITY_JUDGE_VERSION,
    SAME_STATE_MERGE_SCHEMA,
    SAME_STATE_MERGE_SYSTEM,
    SAME_STATE_MERGE_VERSION,
    build_merge_judge_user,
    build_same_state_user,
)

DEFAULT_MERGE_JUDGE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
# Centroid distance gate (d = 1 − cos); was 0.35 single-linkage in v1.
DEFAULT_SAME_STATE_MAX_DIST = 0.12
# Every member of the smaller cluster must merge with ≥ this fraction of the larger.
DEFAULT_SAME_STATE_VOTE_THRESHOLD = 0.8
# Kept for CLI compat; unused by centroid+vote same-state (v2).
DEFAULT_SAME_STATE_K = 8

_DECISIONS = frozenset({"merge", "split"})
_CONFLICT_TYPES = frozenset(
    {"none", "artifact_polarity", "verification_polarity", "other"}
)
_SAME_STATE_DECISIONS = frozenset({"merge", "keep_separate"})

# Deterministic primary output/PPM polarity (same markers as family_cluster_sweep).
_ABSENT_MARKERS = (
    "output absent",
    "ppm absent",
    "outputs absent",
    "render output absent",
    "output ppm absent",
    "unrendered",
)
_PRESENT_MARKERS = (
    "output present",
    "ppm present",
    "outputs present",
    "render output present",
    "output ppm present",
    "outputs valid",
)


def label_output_polarity(label: str) -> str | None:
    """Return 'absent', 'present', or None for primary output/PPM polarity."""
    lab = label.lower()
    if any(k in lab for k in _ABSENT_MARKERS):
        return "absent"
    if any(k in lab for k in _PRESENT_MARKERS) and "absent" not in lab:
        return "present"
    return None


def labels_artifact_conflict(labels: Sequence[str]) -> bool:
    """True if any label is output/PPM absent and another is present."""
    pols = {label_output_polarity(lab) for lab in labels}
    return "absent" in pols and "present" in pols


def _cross_blocked(
    blocked: dict[int, set[int]], idxs_a: Sequence[int], idxs_b: Sequence[int]
) -> bool:
    return any(j in blocked[i] for i in idxs_a for j in idxs_b)


def _uf_component(uf: "_UnionFind", n: int, x: int) -> list[int]:
    root = uf.find(x)
    return [i for i in range(n) if uf.find(i) == root]


def _try_union(
    uf: "_UnionFind",
    blocked: dict[int, set[int]],
    n: int,
    a: int,
    b: int,
) -> bool:
    """Union a and b only if no blocked edge spans their current components.

    Prevents polarity-blocked pairs from reuniting through a bridge member.
    """
    if uf.find(a) == uf.find(b):
        return True
    ca = _uf_component(uf, n, a)
    cb = _uf_component(uf, n, b)
    if _cross_blocked(blocked, ca, cb):
        return False
    uf.union(a, b)
    return True


@dataclass(frozen=True)
class MergeMember:
    label: str
    local: str | None = None
    content_hash: str | None = None
    index: int | None = None


@dataclass
class MergeJudgeResult:
    decision: str
    conflict_type: str
    reason: str
    raw: dict[str, Any] = field(default_factory=dict)
    failed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "conflict_type": self.conflict_type,
            "reason": self.reason,
            "failed": self.failed,
            "raw": self.raw,
        }


@dataclass
class JudgeCallRecord:
    kind: str  # cluster | pair | reattach | same_state
    member_indices: list[int]
    labels: list[str]
    result: MergeJudgeResult
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "kind": self.kind,
            "member_indices": self.member_indices,
            "labels": self.labels,
            "result": self.result.to_dict(),
        }
        if self.meta:
            payload["meta"] = self.meta
        return payload


@dataclass
class RefineClustersResult:
    cluster_labels: list[int]
    calls: list[JudgeCallRecord]
    n_hac_clusters: int
    n_multi_judged: int
    n_split: int
    n_merge_kept: int
    n_reattached: int = 0
    same_state_enabled: bool = False
    n_same_state_candidates: int = 0
    n_same_state_considered: int = 0
    n_same_state_merged: int = 0
    same_state_min_dist_hist: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_hac_clusters": self.n_hac_clusters,
            "n_multi_judged": self.n_multi_judged,
            "n_split": self.n_split,
            "n_merge_kept": self.n_merge_kept,
            "n_reattached": self.n_reattached,
            "same_state": {
                "enabled": self.same_state_enabled,
                "algorithm": "centroid_pairwise_vote_v2",
                "n_candidates": self.n_same_state_candidates,
                "n_considered": self.n_same_state_considered,
                "n_merged": self.n_same_state_merged,
                "min_dist_histogram": self.same_state_min_dist_hist,
            },
            "n_final_clusters": len(set(self.cluster_labels)),
            "calls": [c.to_dict() for c in self.calls],
        }


class MergeJudge(Protocol):
    model_id: str

    def judge_members(self, members: Sequence[MergeMember]) -> MergeJudgeResult: ...

    def judge_same_state(
        self,
        cluster_a: Sequence[MergeMember],
        cluster_b: Sequence[MergeMember],
    ) -> MergeJudgeResult: ...


def _normalize_schema_version(schema: Any, expected: str) -> Any:
    if not isinstance(schema, str):
        return schema
    if expected == MERGE_POLARITY_JUDGE_SCHEMA and schema.replace(
        "polarity_judge", "polarity-judge"
    ) == MERGE_POLARITY_JUDGE_SCHEMA:
        return MERGE_POLARITY_JUDGE_SCHEMA
    if expected == SAME_STATE_MERGE_SCHEMA and schema.replace(
        "state_merge", "state-merge"
    ).replace("_", "-") in {SAME_STATE_MERGE_SCHEMA, schema}:
        fixed = schema.replace("state_merge", "state-merge")
        if fixed.replace("_", "-") == SAME_STATE_MERGE_SCHEMA.replace("_", "-"):
            return SAME_STATE_MERGE_SCHEMA
    return schema


def validate_merge_polarity_judge(output: dict[str, Any]) -> MergeJudgeResult:
    if not isinstance(output, dict):
        raise ContractError("merge judge output must be a JSON object")
    schema = _normalize_schema_version(
        output.get("schema_version"), MERGE_POLARITY_JUDGE_SCHEMA
    )
    if schema != MERGE_POLARITY_JUDGE_SCHEMA:
        raise ContractError(
            f'$.schema_version must be "{MERGE_POLARITY_JUDGE_SCHEMA}", got {schema!r}'
        )
    decision = output.get("decision")
    if decision not in _DECISIONS:
        raise ContractError('$.decision must be "merge" or "split"')
    conflict_type = output.get("conflict_type")
    if conflict_type not in _CONFLICT_TYPES:
        raise ContractError(
            "$.conflict_type must be one of "
            + ", ".join(sorted(_CONFLICT_TYPES))
        )
    reason = output.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        raise ContractError("$.reason must be a non-empty string")
    reason = reason.strip()
    if len(reason.split()) > 30:
        reason = " ".join(reason.split()[:30])
    if decision == "merge" and conflict_type != "none":
        raise ContractError('decision=merge requires conflict_type="none"')
    if decision == "split" and conflict_type == "none":
        raise ContractError('decision=split requires non-none conflict_type')
    extra = set(output) - {
        "schema_version",
        "decision",
        "conflict_type",
        "reason",
    }
    if extra:
        raise ContractError(f"unexpected keys: {sorted(extra)}")
    return MergeJudgeResult(
        decision=str(decision),
        conflict_type=str(conflict_type),
        reason=reason,
        raw=output,
        failed=False,
    )


def validate_same_state_merge(output: dict[str, Any]) -> MergeJudgeResult:
    if not isinstance(output, dict):
        raise ContractError("same-state output must be a JSON object")
    schema = output.get("schema_version")
    if isinstance(schema, str) and schema.replace("_", "-") == SAME_STATE_MERGE_SCHEMA:
        schema = SAME_STATE_MERGE_SCHEMA
    if schema != SAME_STATE_MERGE_SCHEMA:
        raise ContractError(
            f'$.schema_version must be "{SAME_STATE_MERGE_SCHEMA}", got {schema!r}'
        )
    decision = output.get("decision")
    if decision not in _SAME_STATE_DECISIONS:
        raise ContractError('$.decision must be "merge" or "keep_separate"')
    reason = output.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        raise ContractError("$.reason must be a non-empty string")
    reason = reason.strip()
    if len(reason.split()) > 30:
        reason = " ".join(reason.split()[:30])
    extra = set(output) - {"schema_version", "decision", "reason"}
    if extra:
        raise ContractError(f"unexpected keys: {sorted(extra)}")
    return MergeJudgeResult(
        decision=str(decision),
        conflict_type="none" if decision == "merge" else "other",
        reason=reason,
        raw=output,
        failed=False,
    )


def _extract_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object; prefer the last object when CoT precedes JSON."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, count=1)
        text = re.sub(r"\s*```\s*$", "", text)
    # Strip fenced blocks that appear after CoT.
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fenced:
        text = fenced[-1]
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # Prefer the last balanced {...} (reasoners often emit scratch then JSON).
    end = text.rfind("}")
    if end < 0:
        raise ContractError("no JSON object in model response")
    depth = 0
    start = -1
    for i in range(end, -1, -1):
        ch = text[i]
        if ch == "}":
            depth += 1
        elif ch == "{":
            depth -= 1
            if depth == 0:
                start = i
                break
    if start < 0:
        raise ContractError("no JSON object in model response")
    obj = json.loads(text[start : end + 1])
    if not isinstance(obj, dict):
        raise ContractError("parsed JSON is not an object")
    return obj


def _apply_artifact_guard(
    result: MergeJudgeResult,
    labels: Sequence[str],
    *,
    guard_name: str,
) -> MergeJudgeResult:
    """Force-split when labels mix output/PPM absent vs present."""
    if (
        result.decision == "merge"
        and not result.failed
        and labels_artifact_conflict(labels)
    ):
        return MergeJudgeResult(
            decision="split",
            conflict_type="artifact_polarity",
            reason="deterministic override: output/PPM absent vs present",
            raw={
                **(result.raw or {}),
                "guard": guard_name,
                "llm_decision": "merge",
                "llm_reason": result.reason,
            },
            failed=False,
        )
    return result


def _fail_closed(reason: str, raw: dict[str, Any] | None = None) -> MergeJudgeResult:
    return MergeJudgeResult(
        decision="split",
        conflict_type="other",
        reason=reason[:120],
        raw=raw or {},
        failed=True,
    )


def _fail_closed_same_state(reason: str) -> MergeJudgeResult:
    return MergeJudgeResult(
        decision="keep_separate",
        conflict_type="other",
        reason=reason[:120],
        raw={},
        failed=True,
    )


@dataclass
class FakeMergeJudge:
    """Deterministic judge for tests (no HF)."""

    model_id: str = "fake-merge-judge"
    split_substrings: tuple[tuple[str, str], ...] = (
        ("spheres verified", "spheres unverified"),
        ("output absent", "output present"),
        ("ppm absent", "ppm present"),
        ("ppm output absent", "ppm output present"),
    )

    def judge_members(self, members: Sequence[MergeMember]) -> MergeJudgeResult:
        blob = " || ".join(m.label.lower() for m in members)
        for a, b in self.split_substrings:
            if a in blob and b in blob:
                ctype = (
                    "verification_polarity"
                    if "verif" in a or "verif" in b
                    else "artifact_polarity"
                )
                return MergeJudgeResult(
                    decision="split",
                    conflict_type=ctype,
                    reason=f"fake split on {a!r} vs {b!r}",
                    raw={},
                )
        return MergeJudgeResult(
            decision="merge",
            conflict_type="none",
            reason="fake merge ok",
            raw={},
        )

    def judge_same_state(
        self,
        cluster_a: Sequence[MergeMember],
        cluster_b: Sequence[MergeMember],
    ) -> MergeJudgeResult:
        combined = list(cluster_a) + list(cluster_b)
        pol = self.judge_members(combined)
        if pol.decision == "merge":
            return MergeJudgeResult(
                decision="merge",
                conflict_type="none",
                reason="fake same-state merge",
                raw={},
            )
        return MergeJudgeResult(
            decision="keep_separate",
            conflict_type=pol.conflict_type,
            reason=f"fake same-state refuse: {pol.reason}",
            raw={},
        )


@dataclass
class QwenMergeJudge:
    """In-process Qwen Instruct / reasoner polarity / same-state judge (lux GPU)."""

    model_id: str = DEFAULT_MERGE_JUDGE_MODEL
    device: str | None = None
    # Headroom for brief CoT then JSON (v3 prompts).
    max_new_tokens: int = 384
    temperature: float = 0.0
    _model: object | None = None
    _tokenizer: object | None = None
    _torch_device: object | None = None

    def _load(self) -> tuple[object, object, object]:
        if self._model is not None and self._tokenizer is not None:
            assert self._torch_device is not None
            return self._model, self._tokenizer, self._torch_device
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "Merge judge requires transformers + torch. "
                "On lux: pip/uv install -e '.[merge-judge]' (see docs/stage-d-merge-judge.md)."
            ) from exc

        device_name = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        torch_device = torch.device(device_name)
        tokenizer = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype="auto",
            trust_remote_code=True,
        )
        model = model.to(torch_device)
        model.eval()
        self._model = model
        self._tokenizer = tokenizer
        self._torch_device = torch_device
        return model, tokenizer, torch_device

    def _generate(self, system: str, user: str) -> str:
        import torch

        model, tokenizer, torch_device = self._load()
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(torch_device) for k, v in inputs.items()}
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.temperature > 0,
        }
        if self.temperature > 0:
            gen_kwargs["temperature"] = self.temperature
        with torch.inference_mode():
            out = model.generate(**inputs, **gen_kwargs)
        new_tokens = out[0, inputs["input_ids"].shape[-1] :]
        return tokenizer.decode(new_tokens, skip_special_tokens=True)

    def judge_members(self, members: Sequence[MergeMember]) -> MergeJudgeResult:
        if len(members) < 2:
            return MergeJudgeResult(
                decision="merge",
                conflict_type="none",
                reason="singleton or empty",
                raw={},
            )
        labels = [m.label for m in members]
        locals_ = [m.local for m in members]
        user = build_merge_judge_user(labels, locals_)
        last_err: str | None = None
        for _attempt in range(2):
            try:
                text = self._generate(MERGE_POLARITY_JUDGE_SYSTEM, user)
                obj = _extract_json_object(text)
                return validate_merge_polarity_judge(obj)
            except Exception as exc:  # noqa: BLE001
                last_err = f"{type(exc).__name__}: {exc}"
        return _fail_closed(last_err or "judge failed")

    def judge_same_state(
        self,
        cluster_a: Sequence[MergeMember],
        cluster_b: Sequence[MergeMember],
    ) -> MergeJudgeResult:
        user = build_same_state_user(
            [m.label for m in cluster_a],
            [m.local for m in cluster_a],
            [m.label for m in cluster_b],
            [m.local for m in cluster_b],
        )
        last_err: str | None = None
        for _attempt in range(2):
            try:
                text = self._generate(SAME_STATE_MERGE_SYSTEM, user)
                obj = _extract_json_object(text)
                return validate_same_state_merge(obj)
            except Exception as exc:  # noqa: BLE001
                last_err = f"{type(exc).__name__}: {exc}"
        return _fail_closed_same_state(last_err or "same-state judge failed")


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            self.parent[ra] = rb
        elif self.rank[ra] > self.rank[rb]:
            self.parent[rb] = ra
        else:
            self.parent[rb] = ra
            self.rank[ra] += 1


def _uf_groups(uf: _UnionFind, n: int) -> dict[int, list[int]]:
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(uf.find(i), []).append(i)
    return groups


def _complete_distance(dist: list[list[float]], i: int, idxs: Sequence[int]) -> float:
    return max(float(dist[i][j]) for j in idxs)


def _single_distance_clusters(
    dist: list[list[float]], idxs_a: Sequence[int], idxs_b: Sequence[int]
) -> float:
    return min(float(dist[i][j]) for i in idxs_a for j in idxs_b)


def _l2_normalize_rows(mat: list[list[float]]) -> list[list[float]]:
    out: list[list[float]] = []
    for row in mat:
        nrm = sum(float(x) * float(x) for x in row) ** 0.5
        if nrm < 1e-12:
            out.append([float(x) for x in row])
        else:
            out.append([float(x) / nrm for x in row])
    return out


def _centroid_distance(
    vectors: Sequence[Sequence[float]],
    idxs_a: Sequence[int],
    idxs_b: Sequence[int],
) -> float:
    """1 − cos between L2-normalized mean vectors of the two index sets."""
    dim = len(vectors[idxs_a[0]])
    ca = [0.0] * dim
    cb = [0.0] * dim
    for i in idxs_a:
        row = vectors[i]
        for d in range(dim):
            ca[d] += float(row[d])
    for j in idxs_b:
        row = vectors[j]
        for d in range(dim):
            cb[d] += float(row[d])
    na = len(idxs_a)
    nb = len(idxs_b)
    ca = [x / na for x in ca]
    cb = [x / nb for x in cb]
    nrm_a = sum(x * x for x in ca) ** 0.5
    nrm_b = sum(x * x for x in cb) ** 0.5
    if nrm_a < 1e-12 or nrm_b < 1e-12:
        return 1.0
    ca = [x / nrm_a for x in ca]
    cb = [x / nrm_b for x in cb]
    dot = sum(a * b for a, b in zip(ca, cb))
    if dot > 1.0:
        dot = 1.0
    elif dot < -1.0:
        dot = -1.0
    return float(1.0 - dot)


def _remap_labels(uf: _UnionFind, n: int) -> list[int]:
    root_of = [uf.find(i) for i in range(n)]
    remap: dict[int, int] = {}
    out_labels: list[int] = []
    next_id = 0
    for i in range(n):
        r = root_of[i]
        if r not in remap:
            remap[r] = next_id
            next_id += 1
        out_labels.append(remap[r])
    return out_labels


def _hist_bucket(d: float) -> str:
    edges = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
    for e in edges:
        if d <= e:
            return f"≤{e:.2f}"
    return ">0.40"


def _same_state_pass(
    *,
    members: Sequence[MergeMember],
    uf: _UnionFind,
    blocked: dict[int, set[int]],
    vectors: Sequence[Sequence[float]],
    judge: MergeJudge,
    calls: list[JudgeCallRecord],
    same_state_max_dist: float,
    same_state_vote_threshold: float,
) -> tuple[int, int, int, dict[str, int]]:
    """Centroid-gated pairwise same-state recall.

    Candidate clusters A,B when centroid distance < τ. Compare every member of
    the smaller cluster to every member of the larger via the LLM. Merge only if
    each small-side member gets merge votes on ≥ vote_threshold of the large side.
    """
    n = len(members)
    tau = float(same_state_max_dist)
    vote_thr = float(same_state_vote_threshold)
    vectors_n = _l2_normalize_rows([list(v) for v in vectors])

    def collect_pairs() -> list[tuple[float, list[int], list[int]]]:
        groups = _uf_groups(uf, n)
        roots = sorted(groups.keys())
        out: list[tuple[float, list[int], list[int]]] = []
        for i, ra in enumerate(roots):
            idxs_a = groups[ra]
            for rb in roots[i + 1 :]:
                idxs_b = groups[rb]
                if any(j in blocked[i_] for i_ in idxs_a for j in idxs_b):
                    continue
                cd = _centroid_distance(vectors_n, idxs_a, idxs_b)
                if cd < tau:
                    out.append((cd, idxs_a, idxs_b))
        out.sort(key=lambda x: (x[0], x[1][0], x[2][0]))
        return out

    initial_pairs = collect_pairs()
    n_candidates = len(initial_pairs)
    hist: dict[str, int] = {}
    for cd, _a, _b in initial_pairs:
        bucket = _hist_bucket(cd)
        hist[bucket] = hist.get(bucket, 0) + 1

    n_considered = 0
    n_merged = 0
    seen_refused: set[tuple[int, int]] = set()

    while True:
        pairs = collect_pairs()
        progressed = False
        for cd, idxs_a, idxs_b in pairs:
            ra2, rb2 = uf.find(idxs_a[0]), uf.find(idxs_b[0])
            if ra2 == rb2:
                continue
            key = (min(ra2, rb2), max(ra2, rb2))
            if key in seen_refused:
                continue
            groups = _uf_groups(uf, n)
            idxs_a = groups[ra2]
            idxs_b = groups[rb2]
            if any(j in blocked[i] for i in idxs_a for j in idxs_b):
                seen_refused.add(key)
                continue
            cd = _centroid_distance(vectors_n, idxs_a, idxs_b)
            if cd >= tau:
                continue

            # Smaller side must fit into larger (tie → lower root index is "small").
            if len(idxs_a) < len(idxs_b) or (
                len(idxs_a) == len(idxs_b) and ra2 < rb2
            ):
                small_idxs, large_idxs = idxs_a, idxs_b
            else:
                small_idxs, large_idxs = idxs_b, idxs_a

            n_considered += 1
            member_scores: list[dict[str, Any]] = []
            all_ok = True
            for si in small_idxs:
                n_merge_votes = 0
                pair_details: list[dict[str, Any]] = []
                for lj in large_idxs:
                    result = judge.judge_same_state([members[si]], [members[lj]])
                    calls.append(
                        JudgeCallRecord(
                            kind="same_state",
                            member_indices=[si, lj],
                            labels=[members[si].label, members[lj].label],
                            result=result,
                            meta={
                                "role": "pair_vote",
                                "centroid_dist": round(cd, 4),
                                "small_index": si,
                                "large_index": lj,
                            },
                        )
                    )
                    merged = result.decision == "merge" and not result.failed
                    if merged:
                        n_merge_votes += 1
                    pair_details.append(
                        {
                            "large_index": lj,
                            "decision": result.decision,
                            "reason": result.reason,
                            "failed": bool(result.failed),
                        }
                    )
                score = n_merge_votes / max(len(large_idxs), 1)
                member_scores.append(
                    {
                        "small_index": si,
                        "n_merge": n_merge_votes,
                        "n_large": len(large_idxs),
                        "score": round(score, 4),
                        "pairs": pair_details,
                    }
                )
                if score < vote_thr:
                    all_ok = False

            accept = all_ok and bool(member_scores)
            cluster_result = MergeJudgeResult(
                decision="merge" if accept else "keep_separate",
                conflict_type="none",
                reason=(
                    f"all {len(small_idxs)} small members ≥{vote_thr:.0%} vs large"
                    if accept
                    else f"member vote below {vote_thr:.0%} vs large"
                ),
                raw={
                    "centroid_dist": round(cd, 4),
                    "vote_threshold": vote_thr,
                    "member_scores": member_scores,
                },
            )
            calls.append(
                JudgeCallRecord(
                    kind="same_state",
                    member_indices=[*small_idxs, *large_idxs],
                    labels=[
                        members[i].label for i in [*small_idxs, *large_idxs]
                    ],
                    result=cluster_result,
                    meta={
                        "role": "cluster_decision",
                        "centroid_dist": round(cd, 4),
                        "n_small": len(small_idxs),
                        "n_large": len(large_idxs),
                        "vote_threshold": vote_thr,
                        "member_scores": [
                            {
                                "small_index": s["small_index"],
                                "n_merge": s["n_merge"],
                                "n_large": s["n_large"],
                                "score": s["score"],
                            }
                            for s in member_scores
                        ],
                        "accepted": accept,
                    },
                )
            )
            if accept:
                if _try_union(uf, blocked, n, small_idxs[0], large_idxs[0]):
                    n_merged += 1
                    progressed = True
                    break
                seen_refused.add(key)
                continue
            seen_refused.add(key)
        if not progressed:
            break

    return n_candidates, n_considered, n_merged, hist


def refine_clusters(
    *,
    members: Sequence[MergeMember],
    hac_labels: Sequence[int],
    judge: MergeJudge,
    distance_matrix: Sequence[Sequence[float]] | None = None,
    distance_threshold: float | None = None,
    enable_same_state: bool = False,
    same_state_max_dist: float = DEFAULT_SAME_STATE_MAX_DIST,
    same_state_k: int = DEFAULT_SAME_STATE_K,
    same_state_vote_threshold: float = DEFAULT_SAME_STATE_VOTE_THRESHOLD,
    vectors: Sequence[Sequence[float]] | None = None,
) -> RefineClustersResult:
    """Polarity-refine HAC clusters, reattach orphans, optional same-state recall."""
    del same_state_k  # unused in centroid+vote same-state (v2); kept for call-site compat
    if len(members) != len(hac_labels):
        raise ValueError("members and hac_labels length mismatch")
    n = len(members)
    by_cluster: dict[int, list[int]] = {}
    for i, cid in enumerate(hac_labels):
        by_cluster.setdefault(int(cid), []).append(i)

    calls: list[JudgeCallRecord] = []
    uf = _UnionFind(n)
    n_multi = 0
    n_split = 0
    n_merge_kept = 0
    split_member_idxs: set[int] = set()
    blocked: dict[int, set[int]] = {i: set() for i in range(n)}

    for _cid, idxs in sorted(by_cluster.items(), key=lambda x: x[0]):
        if len(idxs) < 2:
            continue
        n_multi += 1
        cluster_members = [members[i] for i in idxs]
        result = judge.judge_members(cluster_members)
        cluster_labels = [m.label for m in cluster_members]
        result = _apply_artifact_guard(
            result, cluster_labels, guard_name="cluster_artifact_override"
        )
        calls.append(
            JudgeCallRecord(
                kind="cluster",
                member_indices=list(idxs),
                labels=cluster_labels,
                result=result,
            )
        )
        if result.decision == "merge" and not result.failed:
            n_merge_kept += 1
            for j in idxs[1:]:
                _try_union(uf, blocked, n, idxs[0], j)
            continue

        n_split += 1
        split_member_idxs.update(idxs)
        for ai in range(len(idxs)):
            for bi in range(ai + 1, len(idxs)):
                ia, ib = idxs[ai], idxs[bi]
                pair = [members[ia], members[ib]]
                pair_labels = [members[ia].label, members[ib].label]
                pair_result = _apply_artifact_guard(
                    judge.judge_members(pair),
                    pair_labels,
                    guard_name="pair_artifact_override",
                )
                calls.append(
                    JudgeCallRecord(
                        kind="pair",
                        member_indices=[ia, ib],
                        labels=pair_labels,
                        result=pair_result,
                    )
                )
                if pair_result.decision == "merge" and not pair_result.failed:
                    if not _try_union(uf, blocked, n, ia, ib):
                        # Bridge refuse: keep polarity block between the pair.
                        blocked[ia].add(ib)
                        blocked[ib].add(ia)
                else:
                    blocked[ia].add(ib)
                    blocked[ib].add(ia)

    n_reattached = 0
    dist: list[list[float]] | None = None
    if distance_matrix is not None:
        dist = [[float(distance_matrix[i][j]) for j in range(n)] for i in range(n)]

    do_reattach = (
        dist is not None
        and distance_threshold is not None
        and split_member_idxs
    )
    if do_reattach:
        assert dist is not None and distance_threshold is not None
        t = float(distance_threshold)
        groups = _uf_groups(uf, n)
        orphans = sorted(
            i for i in split_member_idxs if len(groups[uf.find(i)]) == 1
        )
        for i in orphans:
            groups = _uf_groups(uf, n)
            if len(groups[uf.find(i)]) != 1:
                continue
            candidates: list[tuple[float, int, list[int]]] = []
            for root, idxs in groups.items():
                if root == uf.find(i):
                    continue
                if any(j in blocked[i] for j in idxs):
                    continue
                cd = _complete_distance(dist, i, idxs)
                if cd <= t:
                    candidates.append((cd, root, idxs))
            candidates.sort(key=lambda x: (x[0], x[1]))
            for _cd, _root, idxs in candidates:
                probe = [members[i]] + [members[j] for j in idxs]
                probe_labels = [m.label for m in probe]
                if labels_artifact_conflict(probe_labels):
                    refuse = MergeJudgeResult(
                        decision="split",
                        conflict_type="artifact_polarity",
                        reason="deterministic: output/PPM absent vs present",
                        raw={"guard": "reattach_artifact_conflict"},
                        failed=False,
                    )
                    calls.append(
                        JudgeCallRecord(
                            kind="reattach",
                            member_indices=[i, *idxs],
                            labels=probe_labels,
                            result=refuse,
                            meta={"guard": "artifact_conflict"},
                        )
                    )
                    for j in idxs:
                        blocked[i].add(j)
                        blocked[j].add(i)
                    continue
                attach_result = judge.judge_members(probe)
                attach_result = _apply_artifact_guard(
                    attach_result,
                    probe_labels,
                    guard_name="reattach_artifact_override",
                )
                calls.append(
                    JudgeCallRecord(
                        kind="reattach",
                        member_indices=[i, *idxs],
                        labels=probe_labels,
                        result=attach_result,
                    )
                )
                if attach_result.decision == "merge" and not attach_result.failed:
                    if _try_union(uf, blocked, n, i, idxs[0]):
                        n_reattached += 1
                        break
                    for j in idxs:
                        blocked[i].add(j)
                        blocked[j].add(i)
                    continue
                for j in idxs:
                    blocked[i].add(j)
                    blocked[j].add(i)

    n_cand = n_cons = n_smerge = 0
    hist: dict[str, int] = {}
    if enable_same_state:
        if vectors is None:
            raise ValueError(
                "enable_same_state requires vectors for centroid distance"
            )
        if len(vectors) != n:
            raise ValueError("vectors length must match members")
        n_cand, n_cons, n_smerge, hist = _same_state_pass(
            members=members,
            uf=uf,
            blocked=blocked,
            vectors=vectors,
            judge=judge,
            calls=calls,
            same_state_max_dist=same_state_max_dist,
            same_state_vote_threshold=same_state_vote_threshold,
        )

    out_labels = _remap_labels(uf, n)
    return RefineClustersResult(
        cluster_labels=out_labels,
        calls=calls,
        n_hac_clusters=len(by_cluster),
        n_multi_judged=n_multi,
        n_split=n_split,
        n_merge_kept=n_merge_kept,
        n_reattached=n_reattached,
        same_state_enabled=bool(enable_same_state),
        n_same_state_candidates=n_cand,
        n_same_state_considered=n_cons,
        n_same_state_merged=n_smerge,
        same_state_min_dist_hist=hist,
    )



__all__ = [
    "DEFAULT_MERGE_JUDGE_MODEL",
    "DEFAULT_SAME_STATE_K",
    "DEFAULT_SAME_STATE_MAX_DIST",
    "DEFAULT_SAME_STATE_VOTE_THRESHOLD",
    "FakeMergeJudge",
    "JudgeCallRecord",
    "MERGE_POLARITY_JUDGE_VERSION",
    "SAME_STATE_MERGE_VERSION",
    "MergeJudge",
    "MergeJudgeResult",
    "MergeMember",
    "QwenMergeJudge",
    "RefineClustersResult",
    "label_output_polarity",
    "labels_artifact_conflict",
    "refine_clusters",
    "validate_merge_polarity_judge",
    "validate_same_state_merge",
]
