from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_cluster_viz(
    viz: dict[str, Any],
    out_dir: str | Path,
    *,
    run_id: str | None = None,
) -> dict[str, str]:
    """Persist durable viz JSON + self-contained HTML for step graphs."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = dict(viz)
    if run_id is not None:
        payload["run_id"] = run_id

    json_path = out / "cluster_viz.json"
    html_path = out / "cluster_viz.html"
    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    html_path.write_text(_render_html(payload), encoding="utf-8")
    return {"json": str(json_path), "html": str(html_path)}


def _render_html(viz: dict[str, Any]) -> str:
    embedded = json.dumps(viz, ensure_ascii=False)
    # Escape </script> in JSON if present.
    embedded = embedded.replace("</", "<\\/")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>SkillGraph Stage D clustering</title>
<style>
  :root {{
    --bg: #f7f6f3;
    --ink: #1c1b19;
    --muted: #5c5852;
    --line: #d8d4cc;
    --panel: #ffffff;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: "IBM Plex Sans", "Segoe UI", sans-serif;
    color: var(--ink);
    background: var(--bg);
  }}
  header {{
    padding: 1.25rem 1.5rem 0.75rem;
    border-bottom: 1px solid var(--line);
  }}
  h1 {{
    margin: 0 0 0.35rem;
    font-size: 1.35rem;
    font-weight: 600;
    letter-spacing: -0.02em;
  }}
  .meta {{
    color: var(--muted);
    font-size: 0.9rem;
    line-height: 1.4;
  }}
  .stats {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.75rem;
    padding: 0.85rem 1.5rem;
  }}
  .stat {{
    background: var(--panel);
    border: 1px solid var(--line);
    padding: 0.55rem 0.8rem;
    min-width: 7rem;
  }}
  .stat b {{ display: block; font-size: 1.1rem; }}
  .stat span {{ color: var(--muted); font-size: 0.78rem; }}
  main {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
    gap: 1rem;
    padding: 0 1.5rem 1.5rem;
  }}
  section.panel {{
    background: var(--panel);
    border: 1px solid var(--line);
    padding: 0.75rem;
  }}
  section.panel h2 {{
    margin: 0 0 0.25rem;
    font-size: 1rem;
    font-weight: 600;
  }}
  section.panel p {{
    margin: 0 0 0.6rem;
    color: var(--muted);
    font-size: 0.82rem;
  }}
  svg {{
    width: 100%;
    height: 360px;
    background: #fbfaf8;
    border: 1px solid var(--line);
  }}
  .legend {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    margin-top: 0.5rem;
    font-size: 0.75rem;
    color: var(--muted);
  }}
  .swatch {{
    display: inline-block;
    width: 0.7rem;
    height: 0.7rem;
    margin-right: 0.25rem;
    vertical-align: -0.1rem;
  }}
  details {{
    margin: 0 1.5rem 1.5rem;
    background: var(--panel);
    border: 1px solid var(--line);
    padding: 0.75rem 1rem;
  }}
  details summary {{ cursor: pointer; font-weight: 600; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.82rem;
    margin-top: 0.6rem;
  }}
  th, td {{
    text-align: left;
    padding: 0.35rem 0.4rem;
    border-bottom: 1px solid var(--line);
    vertical-align: top;
  }}
  th {{ color: var(--muted); font-weight: 500; }}
</style>
</head>
<body>
<header>
  <h1>Stage D Phase 2 — clustering steps</h1>
  <div class="meta" id="meta"></div>
</header>
<div class="stats" id="stats"></div>
<main id="panels"></main>
<details open>
  <summary>Final clusters (labels)</summary>
  <div id="cluster-table"></div>
</details>
<script id="viz-data" type="application/json">{embedded}</script>
<script>
const COLORS = [
  "#0f6e56","#b42318","#0b6e99","#a15c00","#7a3e9d",
  "#087443","#175cd3","#b54708","#6941c6","#027a48",
  "#3538cd","#c4320a","#9f1ab1","#067647","#414651"
];

function colorFor(id) {{
  if (id === null || id === undefined) return "#8a857c";
  return COLORS[Math.abs(id) % COLORS.length];
}}

function mapXY(x, y, w, h, pad) {{
  const nx = (x + 1) / 2;
  const ny = (y + 1) / 2;
  return [pad + nx * (w - 2 * pad), pad + (1 - ny) * (h - 2 * pad)];
}}

function drawPanel(svg, viz, step) {{
  const nodes = viz.nodes || [];
  const edges = (viz.knn && viz.knn.edges) || [];
  const w = svg.clientWidth || 640;
  const h = 360;
  svg.setAttribute("viewBox", `0 0 ${{w}} ${{h}}`);
  while (svg.firstChild) svg.removeChild(svg.firstChild);

  const layout = step.layout || "spring";
  const gEdges = document.createElementNS("http://www.w3.org/2000/svg", "g");
  const gNodes = document.createElementNS("http://www.w3.org/2000/svg", "g");

  for (const e of edges) {{
    const a = nodes[e.source];
    const b = nodes[e.target];
    if (!a || !b) continue;
    const [x1, y1] = mapXY(
      layout === "pca" ? a.x_pca : a.x_spring,
      layout === "pca" ? a.y_pca : a.y_spring,
      w, h, 28
    );
    const [x2, y2] = mapXY(
      layout === "pca" ? b.x_pca : b.x_spring,
      layout === "pca" ? b.y_pca : b.y_spring,
      w, h, 28
    );
    const line = document.createElementNS("http://www.w3.org/2000/svg", "line");
    line.setAttribute("x1", x1);
    line.setAttribute("y1", y1);
    line.setAttribute("x2", x2);
    line.setAttribute("y2", y2);
    const alpha = Math.max(0.12, Math.min(0.55, e.weight || 0.2));
    line.setAttribute("stroke", `rgba(28,27,25,${{alpha}})`);
    line.setAttribute("stroke-width", String(0.8 + 2.2 * (e.weight || 0)));
    gEdges.appendChild(line);
  }}

  for (const n of nodes) {{
    let group = null;
    if (step.color_by === "louvain") group = n.louvain_bucket;
    if (step.color_by === "cluster") group = n.cluster;
    const [x, y] = mapXY(
      layout === "pca" ? n.x_pca : n.x_spring,
      layout === "pca" ? n.y_pca : n.y_spring,
      w, h, 28
    );
    const c = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    c.setAttribute("cx", x);
    c.setAttribute("cy", y);
    c.setAttribute("r", 6);
    c.setAttribute("fill", colorFor(group));
    c.setAttribute("stroke", "#1c1b19");
    c.setAttribute("stroke-width", "0.8");
    c.innerHTML = `<title>${{escapeXml(n.label)}}</title>`;
    const title = document.createElementNS("http://www.w3.org/2000/svg", "title");
    title.textContent = n.label;
    c.appendChild(title);
    gNodes.appendChild(c);
  }}
  svg.appendChild(gEdges);
  svg.appendChild(gNodes);
}}

function escapeXml(s) {{
  return String(s).replace(/[&<>"']/g, (ch) => ({{
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  }})[ch]);
}}

const viz = JSON.parse(document.getElementById("viz-data").textContent);
const cfg = viz.config || {{}};
const stats = viz.stats || {{}};
document.getElementById("meta").textContent =
  `schema ${{viz.schema || "?"}} · knn_k=${{cfg.knn_k}} · threshold=${{cfg.distance_threshold}} · louvain_resolution=${{cfg.louvain_resolution}}` +
  (viz.run_id ? ` · run ${{viz.run_id}}` : "");

const statsEl = document.getElementById("stats");
for (const [label, value] of [
  ["Unique labels", stats.n_unique],
  ["Clusters", stats.n_clusters],
  ["Singletons", stats.singleton_count],
  ["Singleton rate", stats.singleton_rate],
  ["Largest cluster", stats.largest_cluster],
  ["kNN edges", (viz.knn && viz.knn.edge_count) || 0],
]) {{
  const d = document.createElement("div");
  d.className = "stat";
  d.innerHTML = `<b>${{value ?? "—"}}</b><span>${{label}}</span>`;
  statsEl.appendChild(d);
}}

const panels = document.getElementById("panels");
for (const step of (viz.steps || [])) {{
  const section = document.createElement("section");
  section.className = "panel";
  section.innerHTML = `<h2>${{step.title}}</h2><p>${{step.description || ""}}</p>`;
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  section.appendChild(svg);
  const legend = document.createElement("div");
  legend.className = "legend";
  if (step.color_by === "louvain") {{
    const buckets = (viz.louvain && viz.louvain.buckets) || [];
    legend.innerHTML = buckets.slice(0, 12).map(b =>
      `<span><i class="swatch" style="background:${{colorFor(b.bucket)}}"></i>bucket ${{b.bucket}} (n=${{b.size}})</span>`
    ).join("");
  }} else if (step.color_by === "cluster") {{
    const clusters = (viz.final && viz.final.clusters) || [];
    legend.innerHTML = clusters.slice(0, 12).map(c =>
      `<span><i class="swatch" style="background:${{colorFor(c.cluster)}}"></i>cluster ${{c.cluster}} (n=${{c.size}})</span>`
    ).join("");
  }} else {{
    legend.textContent = "Node color ungrouped · edge opacity ~ cosine similarity";
  }}
  section.appendChild(legend);
  panels.appendChild(section);
  // defer layout until in DOM
  requestAnimationFrame(() => drawPanel(svg, viz, step));
}}

const tableHost = document.getElementById("cluster-table");
const clusters = (viz.final && viz.final.clusters) || [];
if (clusters.length) {{
  const table = document.createElement("table");
  table.innerHTML = "<thead><tr><th>Cluster</th><th>Size</th><th>Labels</th></tr></thead>";
  const tbody = document.createElement("tbody");
  for (const c of clusters) {{
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${{c.cluster}}</td><td>${{c.size}}</td><td>${{(c.labels || []).map(escapeXml).join("<br/>")}}</td>`;
    tbody.appendChild(tr);
  }}
  table.appendChild(tbody);
  tableHost.appendChild(table);
}}
window.addEventListener("resize", () => {{
  const svgs = panels.querySelectorAll("svg");
  (viz.steps || []).forEach((step, i) => {{
    if (svgs[i]) drawPanel(svgs[i], viz, step);
  }});
}});
</script>
</body>
</html>
"""
