#!/usr/bin/env python3
"""Build a rich Stage E member-bridge HTML viz (topology only, no κ* LLM).

Shows cluster↔cluster links with per-witness triples:
  ≤15w labels · local skill · local scenarios
"""

from __future__ import annotations

import argparse
import html as html_lib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from skillgraph.db import Database
from skillgraph.graph.stage_e import (
    BridgeBucket,
    StageEFreeze,
    bucket_outbound_bridges,
    collect_outbound_witnesses,
    freeze_from_judge,
)


def _esc(text: Any) -> str:
    return html_lib.escape("" if text is None else str(text))


def _truncate(text: str, n: int) -> str:
    text = (text or "").strip()
    if len(text) <= n:
        return text
    return text[: n - 1] + "…"


def build_payload(
    freeze: StageEFreeze,
    buckets: list[BridgeBucket],
    *,
    source_judge: str,
    title: str,
) -> dict[str, Any]:
    by_cluster: dict[str, list] = defaultdict(list)
    for m in freeze.members:
        by_cluster[m.cluster_id].append(
            {"content_hash": m.content_hash, "label": m.label}
        )

    clusters = []
    for cid in sorted(by_cluster.keys(), key=lambda x: (not str(x).isdigit(), int(x) if str(x).isdigit() else str(x))):
        members = by_cluster[cid]
        labels = freeze.cluster_labels.get(cid) or [m["label"] for m in members if m["label"]]
        clusters.append(
            {
                "id": str(cid),
                "size": len(members),
                "labels": labels,
                "members": members,
            }
        )

    bridges = []
    for b in buckets:
        triples = []
        for w in b.witnesses:
            skill = w.skill or {}
            triples.append(
                {
                    "pre_label": w.pre_label or "",
                    "post_label": w.post_label or "",
                    "pre_local": w.pre_local or "",
                    "post_local": w.post_local or "",
                    "skill": skill.get("local_description") or "",
                    "verb": skill.get("action_verb") or "",
                    "kind": skill.get("kind") or "",
                    "sigma_pre": w.sigma_pre_id,
                    "sigma_post": w.sigma_post_id,
                }
            )
        bridges.append(
            {
                "pre": str(b.cluster_pre),
                "post": str(b.cluster_post),
                "support": b.support,
                "n_pre": len({w.sigma_pre_id for w in b.witnesses}),
                "n_post": len({w.sigma_post_id for w in b.witnesses}),
                "self_loop": str(b.cluster_pre) == str(b.cluster_post),
                "multi": b.support > 1,
                "triples": triples,
            }
        )

    return {
        "title": title,
        "source_judge": source_judge,
        "n_clusters": freeze.n_clusters,
        "n_hashes": freeze.n_unique_hashes,
        "n_buckets": len(buckets),
        "n_multi": sum(1 for b in bridges if b["multi"]),
        "max_support": max((b["support"] for b in bridges), default=0),
        "clusters": clusters,
        "bridges": bridges,
    }


def write_member_bridge_viz(payload: dict[str, Any], out_path: Path) -> None:
    data = json.dumps(payload, ensure_ascii=False)
    title = _esc(payload.get("title") or "Stage E bridges")
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{title}</title>
<link rel="preconnect" href="https://fonts.googleapis.com"/>
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin/>
<link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,650&family=Manrope:wght@400;500;600;700&display=swap" rel="stylesheet"/>
<style>
:root {{
  --ink: #14212b;
  --muted: #5c6b78;
  --line: #d5dde4;
  --paper: #f3f6f8;
  --card: #ffffff;
  --accent: #0f6e6a;
  --accent-soft: #d8efed;
  --warn: #b45309;
  --multi: #0b4f8a;
  --shadow: 0 18px 50px rgba(20, 33, 43, 0.08);
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  color: var(--ink);
  font-family: Manrope, ui-sans-serif, sans-serif;
  background:
    radial-gradient(1200px 600px at 10% -10%, #dff3f1 0%, transparent 55%),
    radial-gradient(900px 500px at 100% 0%, #e7eef8 0%, transparent 50%),
    var(--paper);
}}
header {{
  padding: 1.25rem 1.5rem 1rem;
  border-bottom: 1px solid var(--line);
  background: rgba(255,255,255,0.72);
  backdrop-filter: blur(10px);
  position: sticky; top: 0; z-index: 5;
}}
header h1 {{
  margin: 0;
  font-family: Fraunces, Georgia, serif;
  font-weight: 650;
  font-size: 1.55rem;
  letter-spacing: -0.02em;
}}
header p {{
  margin: 0.35rem 0 0;
  color: var(--muted);
  font-size: 0.92rem;
  max-width: 72ch;
}}
.stats {{
  display: flex; flex-wrap: wrap; gap: 0.5rem; margin-top: 0.85rem;
}}
.chip {{
  font-size: 0.78rem; font-weight: 600;
  padding: 0.28rem 0.55rem;
  border-radius: 999px;
  background: var(--accent-soft);
  color: var(--accent);
}}
.chip.blue {{ background: #e3eef8; color: var(--multi); }}
.layout {{
  display: grid;
  grid-template-columns: minmax(0, 1.15fr) minmax(340px, 0.95fr);
  min-height: calc(100vh - 118px);
}}
#graph {{
  border-right: 1px solid var(--line);
  position: relative;
  background:
    linear-gradient(180deg, rgba(255,255,255,0.55), rgba(255,255,255,0.2)),
    repeating-linear-gradient(0deg, transparent, transparent 23px, rgba(20,33,43,0.03) 24px),
    repeating-linear-gradient(90deg, transparent, transparent 23px, rgba(20,33,43,0.03) 24px);
}}
#graph svg {{ width: 100%; height: 100%; display: block; min-height: 520px; }}
#graph .empty {{
  position: absolute; inset: 0; display: grid; place-items: center;
  color: var(--muted); font-size: 0.9rem; pointer-events: none;
}}
.node-label {{ font-family: Manrope, sans-serif; font-size: 11px; font-weight: 700; fill: #14212b; pointer-events: none; }}
.node-label.on-dark {{ fill: #fff; }}
.edge-label {{ font-family: Manrope, sans-serif; font-size: 10px; font-weight: 700; fill: #0b4f8a; }}
.link {{ cursor: pointer; }}
.link:hover {{ stroke: #0f6e6a !important; }}
.node {{ cursor: pointer; }}
.node:hover circle {{ stroke-width: 3px; }}
#panel {{
  overflow: auto;
  padding: 1rem 1.15rem 2rem;
}}
.toolbar {{
  display: flex; flex-wrap: wrap; gap: 0.45rem; align-items: center;
  margin-bottom: 0.9rem;
}}
.toolbar button, .toolbar label {{
  font: inherit; font-size: 0.8rem; font-weight: 600;
  border: 1px solid var(--line);
  background: var(--card);
  border-radius: 8px;
  padding: 0.35rem 0.6rem;
  cursor: pointer;
  color: var(--ink);
}}
.toolbar button.active {{
  background: var(--ink);
  color: #fff;
  border-color: var(--ink);
}}
.toolbar input[type="search"] {{
  flex: 1; min-width: 140px;
  border: 1px solid var(--line);
  border-radius: 8px;
  padding: 0.4rem 0.65rem;
  font: inherit;
}}
.hint {{
  color: var(--muted);
  font-size: 0.85rem;
  margin: 0 0 1rem;
}}
.bridge {{
  background: var(--card);
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: 0.9rem 1rem;
  margin: 0 0 0.75rem;
  box-shadow: var(--shadow);
}}
.bridge.multi {{ border-color: #9fc0df; }}
.bridge.selected {{
  outline: 2px solid var(--accent);
  outline-offset: 1px;
}}
.btitle {{
  display: flex; justify-content: space-between; gap: 0.75rem; align-items: baseline;
  font-weight: 700; margin-bottom: 0.35rem;
}}
.btitle .pair {{ font-family: Fraunces, Georgia, serif; font-size: 1.05rem; }}
.meta {{ color: var(--muted); font-size: 0.78rem; font-weight: 600; }}
.badge {{
  display: inline-block;
  font-size: 0.7rem; font-weight: 700;
  padding: 0.15rem 0.4rem;
  border-radius: 999px;
  background: #e3eef8; color: var(--multi);
  margin-left: 0.35rem;
}}
.triple {{
  margin-top: 0.7rem;
  padding-top: 0.7rem;
  border-top: 1px dashed var(--line);
}}
.triple:first-of-type {{ margin-top: 0.45rem; }}
.flow {{
  display: grid;
  grid-template-columns: 1fr auto 1fr;
  gap: 0.55rem;
  align-items: stretch;
}}
.box {{
  background: #f7fafb;
  border: 1px solid var(--line);
  border-radius: 10px;
  padding: 0.55rem 0.65rem;
}}
.box .k {{
  font-size: 0.68rem; font-weight: 700; letter-spacing: 0.04em;
  text-transform: uppercase; color: var(--muted); margin-bottom: 0.25rem;
}}
.box .label {{
  font-weight: 650; font-size: 0.86rem; line-height: 1.35; margin-bottom: 0.35rem;
}}
.box .local {{
  font-size: 0.8rem; color: #334155; line-height: 1.4;
}}
.skill-mid {{
  align-self: center;
  text-align: center;
  min-width: 7.5rem;
  max-width: 10rem;
}}
.skill-mid .arrow {{
  color: var(--accent);
  font-weight: 700;
  font-size: 1.1rem;
  margin-bottom: 0.2rem;
}}
.skill-mid .skill {{
  background: var(--accent);
  color: #fff;
  border-radius: 10px;
  padding: 0.45rem 0.5rem;
  font-size: 0.78rem;
  font-weight: 600;
  line-height: 1.35;
}}
.skill-mid .facet {{
  margin-top: 0.3rem;
  font-size: 0.68rem;
  color: var(--muted);
  font-weight: 600;
}}
.cluster-card {{
  background: var(--card);
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: 0.85rem 1rem;
  margin-bottom: 0.75rem;
}}
.cluster-card h3 {{
  margin: 0 0 0.45rem;
  font-family: Fraunces, Georgia, serif;
  font-size: 1.05rem;
}}
.labs {{ margin: 0; padding-left: 1.05rem; font-size: 0.86rem; }}
.labs li {{ margin: 0.2rem 0; }}
.hidden {{ display: none !important; }}
@media (max-width: 980px) {{
  .layout {{ grid-template-columns: 1fr; }}
  #graph {{ min-height: 420px; border-right: 0; border-bottom: 1px solid var(--line); }}
  .flow {{ grid-template-columns: 1fr; }}
  .skill-mid {{ max-width: none; }}
}}
</style>
</head>
<body>
<header>
  <h1>{title}</h1>
  <p>Member-level outbound bridges from the frozen cluster map. Each link shows ≤15w labels, local skill, and local scenarios for every witness on that cluster pair.</p>
  <div class="stats">
    <span class="chip" id="stat-clusters"></span>
    <span class="chip blue" id="stat-bridges"></span>
    <span class="chip blue" id="stat-multi"></span>
    <span class="chip" id="stat-max"></span>
  </div>
</header>
<div class="layout">
  <div id="graph"><div class="empty" id="graph-empty">Building graph…</div></div>
  <div id="panel">
    <div class="toolbar">
      <button type="button" class="active" data-filter="all">All bridges</button>
      <button type="button" data-filter="multi">Multi-member only</button>
      <input type="search" id="q" placeholder="Filter labels / skills…"/>
    </div>
    <p class="hint">Click a graph edge to jump to its triples. Click a node to list cluster members. Edge width ∝ support.</p>
    <div id="cluster-view" class="hidden"></div>
    <div id="bridge-list"></div>
  </div>
</div>
<script>
const DATA = {data};
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}})[c]);
const trunc = (s, n) => {{
  s = String(s ?? '').trim();
  return s.length <= n ? s : s.slice(0, n-1) + '…';
}};

document.getElementById('stat-clusters').textContent = DATA.n_clusters + ' clusters';
document.getElementById('stat-bridges').textContent = DATA.n_buckets + ' bridges';
document.getElementById('stat-multi').textContent = DATA.n_multi + ' multi-member';
document.getElementById('stat-max').textContent = 'max support ' + DATA.max_support;

let filter = 'all';
let query = '';
let selected = null;

function matchesQuery(b) {{
  if (!query) return true;
  const blob = [
    b.pre, b.post,
    ...b.triples.flatMap(t => [t.pre_label, t.post_label, t.pre_local, t.post_local, t.skill])
  ].join(' ').toLowerCase();
  return blob.includes(query);
}}

function visibleBridges() {{
  return DATA.bridges.filter(b => {{
    if (filter === 'multi' && !b.multi) return false;
    return matchesQuery(b);
  }});
}}

function tripleHTML(t, i) {{
  return `<div class="triple">
    <div class="meta">witness ${{i+1}}</div>
    <div class="flow">
      <div class="box">
        <div class="k">Pre · ≤15w</div>
        <div class="label">${{esc(t.pre_label || '(no label)')}}</div>
        <div class="k">Local scenario</div>
        <div class="local">${{esc(trunc(t.pre_local || '(none)', 280))}}</div>
      </div>
      <div class="skill-mid">
        <div class="arrow">→</div>
        <div class="skill">${{esc(trunc(t.skill || '(no skill)', 160))}}</div>
        <div class="facet">${{esc([t.kind, t.verb].filter(Boolean).join(' · ') || '')}}</div>
      </div>
      <div class="box">
        <div class="k">Post · ≤15w</div>
        <div class="label">${{esc(t.post_label || '(no label)')}}</div>
        <div class="k">Local scenario</div>
        <div class="local">${{esc(trunc(t.post_local || '(none)', 280))}}</div>
      </div>
    </div>
  </div>`;
}}

function renderBridges() {{
  const list = document.getElementById('bridge-list');
  const rows = visibleBridges().sort((a,b) => b.support - a.support || a.pre.localeCompare(b.pre));
  if (!rows.length) {{
    list.innerHTML = '<p class="hint">No bridges match this filter.</p>';
    return;
  }}
  list.innerHTML = rows.map(b => {{
    const id = `b-${{b.pre}}-${{b.post}}`;
    const sel = selected === id ? ' selected' : '';
    const badge = b.multi ? `<span class="badge">multi ×${{b.support}}</span>` : '';
    const triples = b.triples.map(tripleHTML).join('');
    return `<article class="bridge${{b.multi ? ' multi' : ''}}${{sel}}" id="${{id}}" data-pre="${{esc(b.pre)}}" data-post="${{esc(b.post)}}">
      <div class="btitle">
        <span class="pair">c${{esc(b.pre)}} → c${{esc(b.post)}}${{badge}}</span>
        <span class="meta">support ${{b.support}} · preσ ${{b.n_pre}} · postσ ${{b.n_post}}</span>
      </div>
      ${{triples}}
    </article>`;
  }}).join('');
}}

function showCluster(cid) {{
  const c = DATA.clusters.find(x => x.id === String(cid));
  const el = document.getElementById('cluster-view');
  if (!c) {{ el.classList.add('hidden'); el.innerHTML=''; return; }}
  const labs = (c.labels || []).map(l => `<li>${{esc(l)}}</li>`).join('');
  const outs = DATA.bridges.filter(b => b.pre === String(cid));
  const outLinks = outs.map(b =>
    `<button type="button" data-jump="b-${{b.pre}}-${{b.post}}">→ c${{esc(b.post)}} (×${{b.support}})</button>`
  ).join(' ');
  el.classList.remove('hidden');
  el.innerHTML = `<div class="cluster-card">
    <h3>Cluster c${{esc(c.id)}} <span class="meta">size ${{c.size}}</span></h3>
    <div class="k" style="font-size:0.7rem;font-weight:700;color:var(--muted);text-transform:uppercase;margin-bottom:0.25rem">Member labels</div>
    <ul class="labs">${{labs || '<li>(none)</li>'}}</ul>
    <div class="toolbar" style="margin-top:0.75rem">${{outLinks || '<span class="hint">No outbound bridges</span>'}}</div>
  </div>`;
  el.querySelectorAll('[data-jump]').forEach(btn => {{
    btn.addEventListener('click', () => {{
      filter = 'all';
      document.querySelectorAll('.toolbar button[data-filter]').forEach(b => b.classList.toggle('active', b.dataset.filter==='all'));
      selected = btn.dataset.jump;
      renderBridges();
      const target = document.getElementById(selected);
      if (target) target.scrollIntoView({{behavior:'smooth', block:'start'}});
    }});
  }});
}}

function jumpToBridge(pre, post) {{
  selected = `b-${{pre}}-${{post}}`;
  filter = 'all';
  document.querySelectorAll('.toolbar button[data-filter]').forEach(b => b.classList.toggle('active', b.dataset.filter==='all'));
  renderBridges();
  showCluster(pre);
  const target = document.getElementById(selected);
  if (target) target.scrollIntoView({{behavior:'smooth', block:'start'}});
}}

function initGraph() {{
  const host = document.getElementById('graph');
  const empty = document.getElementById('graph-empty');
  const width = Math.max(640, host.clientWidth || 800);
  const height = Math.max(560, host.clientHeight || 640);
  const svgNS = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(svgNS, 'svg');
  svg.setAttribute('viewBox', `0 0 ${{width}} ${{height}}`);
  svg.setAttribute('width', '100%');
  svg.setAttribute('height', '100%');

  const defs = document.createElementNS(svgNS, 'defs');
  defs.innerHTML = `
    <marker id="arrow" viewBox="0 0 10 10" refX="18" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 0 L 10 5 L 0 10 z" fill="#7f93a6"></path>
    </marker>
    <marker id="arrow-multi" viewBox="0 0 10 10" refX="18" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 0 L 10 5 L 0 10 z" fill="#0b4f8a"></path>
    </marker>`;
  svg.appendChild(defs);

  const gLinks = document.createElementNS(svgNS, 'g');
  const gNodes = document.createElementNS(svgNS, 'g');
  svg.appendChild(gLinks);
  svg.appendChild(gNodes);
  host.innerHTML = '';
  host.appendChild(svg);

  const nodes = DATA.clusters.map((c, i) => {{
    const angle = (i / Math.max(1, DATA.clusters.length)) * Math.PI * 2;
    const rad = Math.min(width, height) * 0.34;
    return {{
      id: String(c.id),
      size: c.size,
      r: 10 + Math.min(28, Math.sqrt(c.size) * 5.5),
      x: width / 2 + Math.cos(angle) * rad + (Math.random() - 0.5) * 40,
      y: height / 2 + Math.sin(angle) * rad + (Math.random() - 0.5) * 40,
      vx: 0,
      vy: 0,
    }};
  }});
  const byId = Object.fromEntries(nodes.map(n => [n.id, n]));
  const links = DATA.bridges.map(b => ({{
    source: byId[String(b.pre)],
    target: byId[String(b.post)],
    support: b.support,
    multi: b.multi,
    self: b.self_loop,
    pre: String(b.pre),
    post: String(b.post),
  }})).filter(l => l.source && l.target);

  for (let iter = 0; iter < 280; iter++) {{
    for (let i = 0; i < nodes.length; i++) {{
      for (let j = i + 1; j < nodes.length; j++) {{
        const a = nodes[i], b = nodes[j];
        let dx = a.x - b.x, dy = a.y - b.y;
        let dist = Math.hypot(dx, dy) || 0.01;
        const minDist = a.r + b.r + 28;
        const force = (minDist * minDist) / (dist * dist) * 0.55;
        dx /= dist; dy /= dist;
        a.vx += dx * force; a.vy += dy * force;
        b.vx -= dx * force; b.vy -= dy * force;
      }}
    }}
    for (const l of links) {{
      if (l.self) continue;
      let dx = l.target.x - l.source.x, dy = l.target.y - l.source.y;
      let dist = Math.hypot(dx, dy) || 0.01;
      const desired = 110 + Math.min(80, l.support * 3);
      const force = (dist - desired) * 0.02;
      dx /= dist; dy /= dist;
      l.source.vx += dx * force; l.source.vy += dy * force;
      l.target.vx -= dx * force; l.target.vy -= dy * force;
    }}
    for (const n of nodes) {{
      n.vx += (width / 2 - n.x) * 0.004;
      n.vy += (height / 2 - n.y) * 0.004;
      n.vx *= 0.78; n.vy *= 0.78;
      n.x += n.vx; n.y += n.vy;
      n.x = Math.max(n.r + 8, Math.min(width - n.r - 8, n.x));
      n.y = Math.max(n.r + 8, Math.min(height - n.r - 8, n.y));
    }}
  }}

  for (const l of links) {{
    const path = document.createElementNS(svgNS, 'path');
    const w = Math.max(1.2, Math.min(9, 0.7 + Math.log2(l.support + 1) * 2));
    let d;
    if (l.self) {{
      const x = l.source.x, y = l.source.y, r = l.source.r + 18;
      d = `M ${{x}} ${{y - l.source.r}} C ${{x + r}} ${{y - r * 2}}, ${{x + r}} ${{y + r * 2}}, ${{x}} ${{y + l.source.r}}`;
    }} else {{
      d = `M ${{l.source.x}} ${{l.source.y}} L ${{l.target.x}} ${{l.target.y}}`;
    }}
    path.setAttribute('d', d);
    path.setAttribute('fill', 'none');
    path.setAttribute('stroke', l.multi ? '#0b4f8a' : '#7f93a6');
    path.setAttribute('stroke-width', String(w));
    path.setAttribute('stroke-opacity', l.self ? '0.55' : '0.88');
    path.setAttribute('marker-end', l.multi ? 'url(#arrow-multi)' : 'url(#arrow)');
    path.setAttribute('class', 'link');
    path.addEventListener('click', (ev) => {{
      ev.stopPropagation();
      jumpToBridge(l.pre, l.post);
    }});
    gLinks.appendChild(path);
    if (l.multi) {{
      const midX = l.self ? l.source.x + l.source.r + 22 : (l.source.x + l.target.x) / 2;
      const midY = l.self ? l.source.y : (l.source.y + l.target.y) / 2;
      const t = document.createElementNS(svgNS, 'text');
      t.setAttribute('x', midX);
      t.setAttribute('y', midY - 6);
      t.setAttribute('text-anchor', 'middle');
      t.setAttribute('class', 'edge-label');
      t.textContent = String(l.support);
      gLinks.appendChild(t);
    }}
  }}

  for (const n of nodes) {{
    const g = document.createElementNS(svgNS, 'g');
    g.setAttribute('class', 'node');
    g.setAttribute('transform', `translate(${{n.x}},${{n.y}})`);
    const circle = document.createElementNS(svgNS, 'circle');
    const big = n.size > 5;
    circle.setAttribute('r', String(n.r));
    circle.setAttribute('fill', big ? '#0f6e6a' : '#ffffff');
    circle.setAttribute('stroke', big ? '#0a4f4c' : '#8aa0b2');
    circle.setAttribute('stroke-width', '2');
    const label = document.createElementNS(svgNS, 'text');
    label.setAttribute('text-anchor', 'middle');
    label.setAttribute('dominant-baseline', 'middle');
    label.setAttribute('class', 'node-label' + (big ? ' on-dark' : ''));
    label.textContent = `c${{n.id}}`;
    const sub = document.createElementNS(svgNS, 'text');
    sub.setAttribute('text-anchor', 'middle');
    sub.setAttribute('y', String(n.r + 12));
    sub.setAttribute('class', 'node-label');
    sub.style.fontSize = '9px';
    sub.style.fontWeight = '600';
    sub.style.fill = '#5c6b78';
    sub.textContent = `n=${{n.size}}`;
    g.appendChild(circle);
    g.appendChild(label);
    g.appendChild(sub);
    g.addEventListener('click', (ev) => {{
      ev.stopPropagation();
      showCluster(n.id);
    }});
    gNodes.appendChild(g);
  }}
  if (empty) empty.remove();
}}

document.querySelectorAll('.toolbar button[data-filter]').forEach(btn => {{
  btn.addEventListener('click', () => {{
    filter = btn.dataset.filter;
    document.querySelectorAll('.toolbar button[data-filter]').forEach(b => b.classList.toggle('active', b === btn));
    renderBridges();
  }});
}});
document.getElementById('q').addEventListener('input', (e) => {{
  query = e.target.value.trim().toLowerCase();
  renderBridges();
}});

renderBridges();
initGraph();
</script>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db",
        default="data/path_tracing_analytic.sqlite",
    )
    parser.add_argument(
        "--judge",
        default="output/path_tracing_new24_cluster_judge_same_state.json",
        help="Baseline same-state judge JSON by default",
    )
    parser.add_argument(
        "--out-html",
        default="output/path_tracing_new24_stage_e_baseline_member_bridges.html",
    )
    parser.add_argument(
        "--out-json",
        default="output/path_tracing_new24_stage_e_baseline_member_bridges.json",
    )
    parser.add_argument(
        "--title",
        default="Stage E · baseline same-state · member bridges",
    )
    args = parser.parse_args()

    judge_path = Path(args.judge)
    judge = json.loads(judge_path.read_text(encoding="utf-8"))
    with Database(args.db) as db:
        freeze = freeze_from_judge(db, judge)
        witnesses = collect_outbound_witnesses(db, freeze)
        buckets = bucket_outbound_bridges(witnesses)

    payload = build_payload(
        freeze,
        buckets,
        source_judge=str(judge_path),
        title=args.title,
    )
    out_json = Path(args.out_json)
    out_html = Path(args.out_html)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_member_bridge_viz(payload, out_html)
    print(
        json.dumps(
            {
                "html": str(out_html),
                "json": str(out_json),
                "n_clusters": payload["n_clusters"],
                "n_buckets": payload["n_buckets"],
                "n_multi": payload["n_multi"],
                "max_support": payload["max_support"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
