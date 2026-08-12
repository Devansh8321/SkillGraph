"""Stage E: freeze refined clusters, outbound bridges, LLM κ*."""

from __future__ import annotations

import html as html_lib
import json
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

from skillgraph.util import digest, now_iso

from .global_skill_judge import (
    DEFAULT_QWEN_GLOBAL_SKILL_MODEL,
    ApiGlobalSkillJudge,
    FakeGlobalSkillJudge,
    GlobalSkillCallRecord,
    GlobalSkillJudge,
    heuristic_global_skill,
    summarize_call_log,
)
from .models import KAPPA_SIG_OUTBOUND_PAIR, GlobalSkill
from .prompts_global_skill import GLOBAL_SKILL_JUDGE_VERSION

if TYPE_CHECKING:
    from skillgraph.db import Database

STAGE_E_GRAPH_SCHEMA = "skillgraph.stage-e-graph.v1"


@dataclass
class ClusterMember:
    cluster_id: str
    content_hash: str
    label: str


@dataclass
class SigmaAssignment:
    local_sigma_id: str
    content_hash: str
    cluster_id: str
    stage_c_run_id: str
    role: str
    label: str
    source_summary: str | None = None


@dataclass
class EdgeWitness:
    edge_id: str
    skill_id: str
    cluster_pre: str
    cluster_post: str
    sigma_pre_id: str
    sigma_post_id: str
    pre_label: str
    post_label: str
    pre_local: str | None
    post_local: str | None
    skill: dict[str, Any]
    stage_c_run_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "skill_id": self.skill_id,
            "cluster_pre": self.cluster_pre,
            "cluster_post": self.cluster_post,
            "sigma_pre_id": self.sigma_pre_id,
            "sigma_post_id": self.sigma_post_id,
            "pre_label": self.pre_label,
            "post_label": self.post_label,
            "pre_local": self.pre_local,
            "post_local": self.post_local,
            "skill": self.skill,
            "stage_c_run_id": self.stage_c_run_id,
        }


@dataclass
class BridgeBucket:
    cluster_pre: str
    cluster_post: str
    witnesses: list[EdgeWitness]
    global_skill: GlobalSkill | None = None

    @property
    def support(self) -> int:
        return len(self.witnesses)

    def to_dict(self) -> dict[str, Any]:
        pre_sigmas = {w.sigma_pre_id for w in self.witnesses}
        post_sigmas = {w.sigma_post_id for w in self.witnesses}
        payload: dict[str, Any] = {
            "cluster_pre": self.cluster_pre,
            "cluster_post": self.cluster_post,
            "support": self.support,
            "n_pre_members": len(pre_sigmas),
            "n_post_members": len(post_sigmas),
            "kappa_sig": KAPPA_SIG_OUTBOUND_PAIR,
            "exemplars": [
                {
                    "skill_id": w.skill_id,
                    "edge_id": w.edge_id,
                    "local_description": (w.skill or {}).get("local_description"),
                    "pre_label": w.pre_label,
                    "post_label": w.post_label,
                }
                for w in self.witnesses[:12]
            ],
            "witnesses": [w.to_dict() for w in self.witnesses],
        }
        if self.global_skill is not None:
            payload["global_skill"] = self.global_skill.to_dict()
        return payload


@dataclass
class StageEFreeze:
    members: list[ClusterMember]
    sigma_assignments: list[SigmaAssignment]
    hash_to_cluster: dict[str, str]
    sigma_to_cluster: dict[str, str]
    cluster_labels: dict[str, list[str]]
    n_clusters: int
    n_unique_hashes: int
    skipped_hashes: list[str] = field(default_factory=list)


def load_judge_membership(judge: dict[str, Any]) -> list[ClusterMember]:
    clusters = judge.get("final_clusters") or []
    out: list[ClusterMember] = []
    seen_hash: set[str] = set()
    for c in clusters:
        cid = str(c.get("cluster_label"))
        for m in c.get("members") or []:
            h = m.get("content_hash")
            if not h or h in seen_hash:
                continue
            seen_hash.add(h)
            out.append(
                ClusterMember(
                    cluster_id=cid,
                    content_hash=str(h),
                    label=str(m.get("label") or ""),
                )
            )
    return out


def expand_sigma_assignments(
    db: Database,
    members: Sequence[ClusterMember],
) -> tuple[list[SigmaAssignment], list[str]]:
    """Map each judge content_hash to all local_sigma_ids in embedded Stage D runs."""
    hash_to_cluster = {m.content_hash: m.cluster_id for m in members}
    hash_to_label = {m.content_hash: m.label for m in members}
    rows = db.rows(
        """
        SELECT e.content_hash, e.local_sigma_id, e.label, e.role, e.run_id AS stage_d_run_id,
               r.stage_c_run_id, l.source_summary
        FROM stage_d_embeddings e
        JOIN stage_d_runs r ON r.id = e.run_id
        LEFT JOIN stage_c_scenario_labels l
          ON l.run_id = r.stage_c_run_id AND l.local_sigma_id = e.local_sigma_id
        WHERE r.status = 'embedded'
        ORDER BY e.content_hash, e.local_sigma_id, e.run_id
        """
    )
    assignments: list[SigmaAssignment] = []
    seen_sigma: set[str] = set()
    found_hashes: set[str] = set()
    for row in rows:
        h = row["content_hash"]
        if h not in hash_to_cluster:
            continue
        sid = row["local_sigma_id"]
        if sid in seen_sigma:
            continue
        seen_sigma.add(sid)
        found_hashes.add(h)
        assignments.append(
            SigmaAssignment(
                local_sigma_id=sid,
                content_hash=h,
                cluster_id=hash_to_cluster[h],
                stage_c_run_id=row["stage_c_run_id"],
                role=row["role"] or "",
                label=row["label"] or hash_to_label.get(h, ""),
                source_summary=row["source_summary"],
            )
        )
    skipped = sorted(set(hash_to_cluster) - found_hashes)
    return assignments, skipped


def freeze_from_judge(db: Database, judge: dict[str, Any]) -> StageEFreeze:
    members = load_judge_membership(judge)
    sigma_assignments, skipped = expand_sigma_assignments(db, members)
    hash_to_cluster = {m.content_hash: m.cluster_id for m in members}
    sigma_to_cluster = {a.local_sigma_id: a.cluster_id for a in sigma_assignments}
    cluster_labels: dict[str, list[str]] = defaultdict(list)
    for m in members:
        if m.label and m.label not in cluster_labels[m.cluster_id]:
            cluster_labels[m.cluster_id].append(m.label)
    return StageEFreeze(
        members=members,
        sigma_assignments=sigma_assignments,
        hash_to_cluster=hash_to_cluster,
        sigma_to_cluster=sigma_to_cluster,
        cluster_labels=dict(cluster_labels),
        n_clusters=len({m.cluster_id for m in members}),
        n_unique_hashes=len(members),
        skipped_hashes=skipped,
    )


def _skill_payload(skill: Any) -> dict[str, Any]:
    if hasattr(skill, "to_dict"):
        return skill.to_dict()
    if isinstance(skill, dict):
        return skill
    return {}


def collect_outbound_witnesses(
    db: Database,
    freeze: StageEFreeze,
) -> list[EdgeWitness]:
    """Project all Stage C edges whose pre+post sigmas are in the freeze map."""
    sigma_meta = {a.local_sigma_id: a for a in freeze.sigma_assignments}
    stage_c_ids = sorted({a.stage_c_run_id for a in freeze.sigma_assignments})
    witnesses: list[EdgeWitness] = []
    seen_edges: set[str] = set()
    for sc_id in stage_c_ids:
        run = db.get_stage_c_run(sc_id)
        if run is None:
            continue
        for edge in run.edges:
            if edge.skill.no_skill:
                continue
            pre_c = freeze.sigma_to_cluster.get(edge.sigma_pre_id)
            post_c = freeze.sigma_to_cluster.get(edge.sigma_post_id)
            if pre_c is None or post_c is None:
                continue
            if edge.edge_id in seen_edges:
                continue
            seen_edges.add(edge.edge_id)
            pre_a = sigma_meta.get(edge.sigma_pre_id)
            post_a = sigma_meta.get(edge.sigma_post_id)
            witnesses.append(
                EdgeWitness(
                    edge_id=edge.edge_id,
                    skill_id=edge.skill_id,
                    cluster_pre=pre_c,
                    cluster_post=post_c,
                    sigma_pre_id=edge.sigma_pre_id,
                    sigma_post_id=edge.sigma_post_id,
                    pre_label=(pre_a.label if pre_a else ""),
                    post_label=(post_a.label if post_a else ""),
                    pre_local=(pre_a.source_summary if pre_a else None),
                    post_local=(post_a.source_summary if post_a else None),
                    skill=_skill_payload(edge.skill),
                    stage_c_run_id=sc_id,
                )
            )
    return witnesses


def bucket_outbound_bridges(witnesses: Sequence[EdgeWitness]) -> list[BridgeBucket]:
    groups: dict[tuple[str, str], list[EdgeWitness]] = defaultdict(list)
    for w in witnesses:
        groups[(w.cluster_pre, w.cluster_post)].append(w)
    buckets = [
        BridgeBucket(cluster_pre=a, cluster_post=b, witnesses=ws)
        for (a, b), ws in sorted(groups.items(), key=lambda x: (x[0][0], x[0][1]))
    ]
    return buckets


def attach_global_skills(
    buckets: Sequence[BridgeBucket],
    judge: GlobalSkillJudge | None,
    *,
    skip_llm: bool = False,
    progress_every: int = 1,
    fail_fast_after: int | None = 5,
    run_id: str | None = None,
    model_id: str | None = None,
    progress_path: Path | None = None,
    llm_calls_path: Path | None = None,
    checkpoint_every: int = 10,
) -> list[GlobalSkillCallRecord]:
    """Attach κ* to each bucket; emit live progress + optional fail-fast.

    ``fail_fast_after``: after this many consecutive failed κ* judgments,
    remaining buckets use heuristic fallback (avoids burning API on hard outages).
    """
    call_log: list[GlobalSkillCallRecord] = []
    total = len(buckets)
    ok = 0
    failed = 0
    consecutive_fail = 0
    llm_disabled = bool(skip_llm or judge is None)
    disable_reason = "skip_llm" if skip_llm or judge is None else None
    t0 = time.monotonic()

    def _log(msg: str) -> None:
        print(f"[stage-e κ*] {msg}", file=sys.stderr, flush=True)

    def _write_progress(*, index: int, item_key: str, status: str) -> None:
        if progress_path is None:
            return
        elapsed = time.monotonic() - t0
        rate = index / elapsed if elapsed > 0 and index > 0 else 0.0
        remaining = total - index
        eta = remaining / rate if rate > 0 else None
        payload = {
            "schema": "skillgraph.stage-e-progress.v1",
            "run_id": run_id,
            "model_id": model_id,
            "status": status,
            "done": index,
            "total": total,
            "ok": ok,
            "failed": failed,
            "consecutive_fail": consecutive_fail,
            "llm_disabled": llm_disabled,
            "disable_reason": disable_reason,
            "last_item": item_key,
            "elapsed_sec": round(elapsed, 2),
            "eta_sec": round(eta, 2) if eta is not None else None,
            "updated_at": now_iso(),
        }
        progress_path.parent.mkdir(parents=True, exist_ok=True)
        progress_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def _checkpoint_calls() -> None:
        if llm_calls_path is None or not call_log or run_id is None:
            return
        write_stage_e_llm_calls_json(
            run_id=run_id,
            model_id=model_id,
            call_log=call_log,
            out_path=llm_calls_path,
        )

    if total == 0:
        _log("0 buckets — nothing to judge")
        return call_log

    _log(
        f"start κ* on {total} bridges "
        f"(progress_every={progress_every}, fail_fast_after={fail_fast_after}, "
        f"llm={'off' if llm_disabled else 'on'})"
    )
    _write_progress(index=0, item_key="", status="running")

    for i, bucket in enumerate(buckets, start=1):
        wdicts = [w.to_dict() for w in bucket.witnesses]
        item_key = f"{bucket.cluster_pre}->{bucket.cluster_post}"
        if llm_disabled or judge is None:
            result = heuristic_global_skill(wdicts)
            result.failed = True
            result.reason = disable_reason or "skip_llm"
        else:
            before = len(judge.call_log)
            result = judge.judge_bridge(witnesses=wdicts, item_key=item_key)
            call_log.extend(judge.call_log[before:])

        if result.failed:
            failed += 1
            consecutive_fail += 1
        else:
            ok += 1
            consecutive_fail = 0

        skill_id = digest(
            {
                "pre": bucket.cluster_pre,
                "post": bucket.cluster_post,
                "name": result.name,
                "desc": result.description,
            }
        )
        bucket.global_skill = GlobalSkill(
            global_skill_id=skill_id,
            cluster_pre_id=bucket.cluster_pre,
            cluster_post_id=bucket.cluster_post,
            kappa_sig=KAPPA_SIG_OUTBOUND_PAIR,
            description=result.description,
            support=bucket.support,
            exemplar_skill_ids=tuple(w.skill_id for w in bucket.witnesses),
            name=result.name,
            failed=bool(result.failed),
        )

        if (
            not llm_disabled
            and fail_fast_after is not None
            and consecutive_fail >= fail_fast_after
        ):
            disable_reason = (
                f"fail_fast_after={fail_fast_after} consecutive failures "
                f"(last={item_key})"
            )
            llm_disabled = True
            _log(f"FAIL-FAST: {disable_reason}; remaining buckets → heuristic")

        if progress_every > 0 and (i % progress_every == 0 or i == total):
            elapsed = time.monotonic() - t0
            _log(
                f"{i}/{total} {item_key} "
                f"{'FAIL' if result.failed else 'ok'} name={result.name!r} "
                f"ok={ok} fail={failed} elapsed={elapsed:.1f}s"
            )
            _write_progress(index=i, item_key=item_key, status="running")
        elif progress_path is not None and (i == total or i % 5 == 0):
            _write_progress(index=i, item_key=item_key, status="running")

        if checkpoint_every > 0 and call_log and i % checkpoint_every == 0:
            _checkpoint_calls()

    _checkpoint_calls()
    _write_progress(index=total, item_key="", status="complete")
    elapsed = time.monotonic() - t0
    _log(f"done {total} bridges in {elapsed:.1f}s (ok={ok} failed={failed})")
    return call_log


def write_stage_e_llm_calls_json(
    *,
    run_id: str,
    model_id: str | None,
    call_log: Sequence[GlobalSkillCallRecord],
    out_path: Path,
) -> None:
    payload = {
        "schema": "skillgraph.stage-e-llm-calls.v1",
        "run_id": run_id,
        "model_id": model_id,
        "prompt_version": GLOBAL_SKILL_JUDGE_VERSION,
        "usage": summarize_call_log(call_log),
        "exchanges": [r.to_dict() for r in call_log],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_stage_e_topology_json(
    *,
    freeze: StageEFreeze,
    buckets: Sequence[BridgeBucket],
    witnesses: Sequence[EdgeWitness],
    judge_path: str,
    out_path: Path,
) -> None:
    """Write link topology before κ* so monitoring can inspect bridges early."""
    payload = {
        "schema": "skillgraph.stage-e-topology.v1",
        "source_judge": judge_path,
        "created_at": now_iso(),
        "n_clusters": freeze.n_clusters,
        "n_unique_hashes": freeze.n_unique_hashes,
        "n_witnesses": len(witnesses),
        "n_buckets": len(buckets),
        "support_gt1": sum(1 for b in buckets if b.support > 1),
        "both_sides_sigma_gt1": sum(
            1
            for b in buckets
            if len({w.sigma_pre_id for w in b.witnesses}) > 1
            and len({w.sigma_post_id for w in b.witnesses}) > 1
        ),
        "bridges": [
            {
                "cluster_pre": b.cluster_pre,
                "cluster_post": b.cluster_post,
                "support": b.support,
                "n_pre_members": len({w.sigma_pre_id for w in b.witnesses}),
                "n_post_members": len({w.sigma_post_id for w in b.witnesses}),
                "exemplar_local": (b.witnesses[0].skill or {}).get("local_description")
                if b.witnesses
                else None,
            }
            for b in buckets
        ],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def sink_pre_hashes(
    freeze: StageEFreeze,
    witnesses: Sequence[EdgeWitness],
) -> list[dict[str, Any]]:
    """Hashes whose local_sigmas never appear as edge pre in witnesses."""
    pre_sigmas = {w.sigma_pre_id for w in witnesses}
    active_hashes = {
        a.content_hash
        for a in freeze.sigma_assignments
        if a.local_sigma_id in pre_sigmas
    }
    out = []
    for m in freeze.members:
        if m.content_hash not in active_hashes:
            out.append(
                {
                    "content_hash": m.content_hash,
                    "cluster_id": m.cluster_id,
                    "label": m.label,
                }
            )
    return out


def build_stage_e_report(
    *,
    freeze: StageEFreeze,
    buckets: Sequence[BridgeBucket],
    witnesses: Sequence[EdgeWitness],
    judge_path: str,
    judge_meta: dict[str, Any],
    model_id: str | None,
    skip_llm: bool,
    run_id: str,
    call_log: Sequence[GlobalSkillCallRecord] | None = None,
    llm_calls_path: str | None = None,
) -> dict[str, Any]:
    clusters_payload = []
    by_cluster: dict[str, list[ClusterMember]] = defaultdict(list)
    for m in freeze.members:
        by_cluster[m.cluster_id].append(m)
    for cid in sorted(by_cluster.keys(), key=lambda x: (len(by_cluster[x]) == 0, int(x) if str(x).isdigit() else str(x))):
        ms = by_cluster[cid]
        clusters_payload.append(
            {
                "cluster_id": cid,
                "size": len(ms),
                "labels": freeze.cluster_labels.get(cid, []),
                "member_hashes": [m.content_hash for m in ms],
            }
        )
    records = list(call_log or [])
    return {
        "schema": STAGE_E_GRAPH_SCHEMA,
        "run_id": run_id,
        "created_at": now_iso(),
        "source_judge": judge_path,
        "judge_prompt_version": judge_meta.get("judge_prompt_version"),
        "same_state_prompt_version": judge_meta.get("same_state_prompt_version"),
        "global_skill_prompt_version": GLOBAL_SKILL_JUDGE_VERSION,
        "model_id": model_id,
        "skip_llm": skip_llm,
        "n_clusters": freeze.n_clusters,
        "n_unique_hashes": freeze.n_unique_hashes,
        "n_sigma_assignments": len(freeze.sigma_assignments),
        "n_witnesses": len(witnesses),
        "n_buckets": len(buckets),
        "n_skills": sum(1 for b in buckets if b.global_skill is not None),
        "skipped_hashes": freeze.skipped_hashes,
        "llm_usage": summarize_call_log(records),
        "llm_calls_path": llm_calls_path,
        "clusters": clusters_payload,
        "bridges": [b.to_dict() for b in buckets],
        "orphans_pre": sink_pre_hashes(freeze, witnesses),
    }


def persist_stage_e_run(
    db: Database,
    *,
    run_id: str,
    freeze: StageEFreeze,
    buckets: Sequence[BridgeBucket],
    judge_path: str,
    judge_digest: str,
    model_id: str | None,
    config: dict[str, Any],
    report: dict[str, Any],
    call_log: Sequence[GlobalSkillCallRecord] | None = None,
) -> None:
    usage = summarize_call_log(call_log or [])
    db.create_stage_e_run(
        run_id=run_id,
        source_judge_path=judge_path,
        source_judge_digest=judge_digest,
        judge_prompt_version=str(report.get("judge_prompt_version") or ""),
        model_id=model_id,
        n_clusters=freeze.n_clusters,
        n_unique_hashes=freeze.n_unique_hashes,
        config=config,
    )
    db.insert_stage_e_cluster_members(run_id, freeze.members)
    db.insert_stage_e_sigma_assignments(run_id, freeze.sigma_assignments)
    db.insert_stage_e_bridges(run_id, buckets)
    if call_log:
        db.insert_stage_e_llm_exchanges(run_id, list(call_log))
    db.finish_stage_e_run(
        run_id,
        status="complete",
        n_buckets=len(buckets),
        report_json=json.dumps(report, ensure_ascii=False),
        llm_calls=int(usage["llm_calls"]),
        prompt_tokens=int(usage["prompt_tokens"]),
        completion_tokens=int(usage["completion_tokens"]),
        total_tokens=int(usage["total_tokens"]),
    )


def write_stage_e_viz_html(report: dict[str, Any], out_path: Path) -> None:
    """Lightweight HTML: cluster picker + outbound bridges + force graph data."""
    esc = html_lib.escape
    clusters = report.get("clusters") or []
    bridges = report.get("bridges") or []
    by_pre: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for b in bridges:
        by_pre[str(b["cluster_pre"])].append(b)

    def bridge_card(b: dict[str, Any]) -> str:
        gs = b.get("global_skill") or {}
        name = gs.get("name") or "(unnamed)"
        desc = gs.get("description") or ""
        failed = " [failed]" if gs.get("failed") else ""
        exemplars = b.get("exemplars") or []
        ex_html = "".join(
            f"<li><code>{esc(str(e.get('skill_id',''))[:16])}</code> "
            f"{esc(str(e.get('local_description') or '')[:160])}</li>"
            for e in exemplars[:8]
        )
        return (
            f"<div class='bridge'>"
            f"<div class='btitle'>{esc(str(b['cluster_pre']))} → {esc(str(b['cluster_post']))} "
            f"<span class='sup'>support={b.get('support')}</span></div>"
            f"<div class='skill'><b>{esc(str(name))}</b>{esc(failed)} — {esc(str(desc))}</div>"
            f"<ul class='ex'>{ex_html}</ul>"
            f"</div>"
        )

    start_sections = []
    for c in clusters:
        cid = str(c["cluster_id"])
        outs = by_pre.get(cid) or []
        labs = "".join(f"<li>{esc(lab)}</li>" for lab in (c.get("labels") or [])[:12])
        cards = "".join(bridge_card(b) for b in outs) or "<p class='muted'>No outbound bridges (sink).</p>"
        start_sections.append(
            f"<section class='cluster' id='c{esc(cid)}' data-cid='{esc(cid)}'>"
            f"<h2>Cluster {esc(cid)} <span class='sup'>size={c.get('size')} · "
            f"outbound={len(outs)}</span></h2>"
            f"<ul class='labs'>{labs}</ul>"
            f"<h3>Outbound</h3>{cards}"
            f"</section>"
        )

    nodes = [
        {
            "id": str(c["cluster_id"]),
            "label": f"c{c['cluster_id']} (n={c.get('size')})",
            "size": int(c.get("size") or 1),
        }
        for c in clusters
        if int(c.get("size") or 0) >= 1
    ]
    edges = [
        {
            "from": str(b["cluster_pre"]),
            "to": str(b["cluster_post"]),
            "label": ((b.get("global_skill") or {}).get("name") or "")[:40],
            "support": b.get("support"),
        }
        for b in bridges
    ]
    data_json = json.dumps({"nodes": nodes, "edges": edges}, ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Stage E seed graph — {esc(str(report.get('run_id') or ''))}</title>
<script src="https://unpkg.com/vis-network@9.1.6/standalone/umd/vis-network.min.js"></script>
<style>
body {{ font-family: ui-sans-serif, system-ui, sans-serif; margin: 0; background: #f6f7f9; color: #1a1a1a; }}
header {{ padding: 1rem 1.25rem; background: #111827; color: #fff; }}
header p {{ margin: 0.35rem 0 0; opacity: 0.85; font-size: 0.9rem; }}
.layout {{ display: grid; grid-template-columns: 1.1fr 1fr; gap: 0; min-height: calc(100vh - 72px); }}
#graph {{ background: #fff; border-right: 1px solid #ddd; min-height: 480px; }}
#panel {{ overflow: auto; padding: 1rem 1.25rem; max-height: calc(100vh - 72px); }}
.cluster {{ margin-bottom: 1.5rem; padding-bottom: 1rem; border-bottom: 1px solid #e5e7eb; }}
.cluster h2 {{ margin: 0 0 0.5rem; font-size: 1.1rem; }}
.sup {{ font-weight: 500; color: #6b7280; font-size: 0.85rem; }}
.labs {{ margin: 0.25rem 0 0.75rem; padding-left: 1.1rem; font-size: 0.9rem; }}
.bridge {{ background: #fff; border: 1px solid #e5e7eb; border-radius: 8px; padding: 0.75rem; margin: 0.5rem 0; }}
.btitle {{ font-weight: 600; margin-bottom: 0.35rem; }}
.skill {{ font-size: 0.92rem; margin-bottom: 0.35rem; }}
.ex {{ margin: 0; padding-left: 1.1rem; font-size: 0.82rem; color: #374151; }}
.muted {{ color: #6b7280; }}
nav {{ margin: 0.75rem 0; display: flex; flex-wrap: wrap; gap: 0.35rem; }}
nav a {{ font-size: 0.8rem; padding: 0.2rem 0.45rem; background: #e5e7eb; border-radius: 4px; text-decoration: none; color: #111; }}
@media (max-width: 960px) {{ .layout {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
<header>
  <h1 style="margin:0;font-size:1.25rem">Stage E seed-family graph</h1>
  <p>run={esc(str(report.get('run_id') or ''))} · clusters={report.get('n_clusters')} ·
     bridges={report.get('n_buckets')} · witnesses={report.get('n_witnesses')} ·
     model={esc(str(report.get('model_id') or 'heuristic'))}</p>
</header>
<div class="layout">
  <div id="graph"></div>
  <div id="panel">
    <p>Pick a start cluster below (outbound inspector). Graph nodes sized by membership.</p>
    <nav>
      {''.join(f"<a href='#c{esc(str(c['cluster_id']))}'>c{esc(str(c['cluster_id']))}</a>" for c in clusters[:80])}
    </nav>
    {''.join(start_sections)}
  </div>
</div>
<script>
const DATA = {data_json};
const nodes = new vis.DataSet(DATA.nodes.map(n => ({{
  id: n.id, label: n.label, value: n.size,
  font: {{ size: 12 }}
}})));
const edges = new vis.DataSet(DATA.edges.map((e,i) => ({{
  id: i, from: e.from, to: e.to, label: e.label,
  arrows: 'to', font: {{ size: 10, align: 'middle' }},
  title: 'support=' + e.support
}})));
new vis.Network(document.getElementById('graph'), {{nodes, edges}}, {{
  physics: {{ barnesHut: {{ gravitationalConstant: -12000, springLength: 120 }} }},
  edges: {{ smooth: {{ type: 'continuous' }} }},
  interaction: {{ hover: true, tooltipDelay: 80 }}
}});
</script>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")


def run_stage_e_from_judge(
    db: Database,
    *,
    judge_path: Path,
    out_json: Path,
    out_viz: Path | None = None,
    skip_llm: bool = False,
    model_id: str | None = None,
    device: str | None = None,
    fake_llm: bool = False,
    backend: str = "api",
    persist: bool = True,
    out_llm_calls: Path | None = None,
    progress_every: int = 1,
    fail_fast_after: int | None = 5,
    checkpoint_every: int = 10,
) -> dict[str, Any]:
    judge = json.loads(judge_path.read_text(encoding="utf-8"))
    freeze = freeze_from_judge(db, judge)
    witnesses = collect_outbound_witnesses(db, freeze)
    buckets = bucket_outbound_bridges(witnesses)

    run_id = digest(
        {
            "judge": str(judge_path),
            "n": freeze.n_unique_hashes,
            "ts": now_iso(),
        }
    )
    llm_calls_path = out_llm_calls or out_json.with_name(out_json.stem + "_llm_calls.json")
    progress_path = out_json.with_name(out_json.stem + "_progress.json")
    topo_path = out_json.with_name(out_json.stem + "_topology.json")
    write_stage_e_topology_json(
        freeze=freeze,
        buckets=buckets,
        witnesses=witnesses,
        judge_path=str(judge_path),
        out_path=topo_path,
    )
    print(
        f"[stage-e] topology: {len(buckets)} bridges → {topo_path}",
        file=sys.stderr,
        flush=True,
    )

    judge_model: GlobalSkillJudge | None = None
    resolved_model: str | None = None
    backend_resolved = "skip" if skip_llm else ("fake" if fake_llm else backend)
    if not skip_llm:
        if fake_llm:
            judge_model = FakeGlobalSkillJudge()
            resolved_model = judge_model.model_id
        elif backend == "qwen":
            from .global_skill_judge import QwenGlobalSkillJudge

            resolved_model = model_id or DEFAULT_QWEN_GLOBAL_SKILL_MODEL
            judge_model = QwenGlobalSkillJudge(model_id=resolved_model, device=device)
        else:
            from skillgraph.llm import OpenAICompatibleClient

            client = OpenAICompatibleClient.from_env()
            if model_id:
                client.model = model_id
            judge_model = ApiGlobalSkillJudge(llm=client)
            resolved_model = judge_model.model_id

    call_log = attach_global_skills(
        buckets,
        judge_model,
        skip_llm=skip_llm,
        progress_every=progress_every,
        fail_fast_after=fail_fast_after,
        run_id=run_id,
        model_id=resolved_model,
        progress_path=progress_path,
        llm_calls_path=llm_calls_path if not skip_llm else None,
        checkpoint_every=checkpoint_every,
    )

    if call_log:
        write_stage_e_llm_calls_json(
            run_id=run_id,
            model_id=resolved_model,
            call_log=call_log,
            out_path=llm_calls_path,
        )
    report = build_stage_e_report(
        freeze=freeze,
        buckets=buckets,
        witnesses=witnesses,
        judge_path=str(judge_path),
        judge_meta=judge,
        model_id=resolved_model if not skip_llm else None,
        skip_llm=skip_llm,
        run_id=run_id,
        call_log=call_log,
        llm_calls_path=str(llm_calls_path) if call_log else None,
    )
    report["backend"] = backend_resolved
    report["topology_path"] = str(topo_path)
    report["progress_path"] = str(progress_path)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if out_viz is not None:
        write_stage_e_viz_html(report, out_viz)

    if persist:
        persist_stage_e_run(
            db,
            run_id=run_id,
            freeze=freeze,
            buckets=buckets,
            judge_path=str(judge_path),
            judge_digest=digest(judge),
            model_id=resolved_model,
            config={
                "skip_llm": skip_llm,
                "fake_llm": fake_llm,
                "backend": backend_resolved,
                "out_json": str(out_json),
                "llm_calls_path": str(llm_calls_path) if call_log else None,
                "topology_path": str(topo_path),
                "fail_fast_after": fail_fast_after,
            },
            report=report,
            call_log=call_log,
        )
    return report


__all__ = [
    "BridgeBucket",
    "ClusterMember",
    "EdgeWitness",
    "STAGE_E_GRAPH_SCHEMA",
    "SigmaAssignment",
    "StageEFreeze",
    "attach_global_skills",
    "bucket_outbound_bridges",
    "build_stage_e_report",
    "collect_outbound_witnesses",
    "expand_sigma_assignments",
    "freeze_from_judge",
    "load_judge_membership",
    "persist_stage_e_run",
    "run_stage_e_from_judge",
    "write_stage_e_llm_calls_json",
    "write_stage_e_topology_json",
    "write_stage_e_viz_html",
]
