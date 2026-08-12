"""Prompts for Stage E global skill (κ*) standardization."""

from __future__ import annotations

from typing import Any, Sequence

GLOBAL_SKILL_JUDGE_VERSION = "global-skill-judge-v2"
GLOBAL_SKILL_JUDGE_SCHEMA = "skillgraph.global-skill.v1"

GLOBAL_SKILL_JUDGE_SYSTEM = """Your job: return exactly one JSON object matching skillgraph.global-skill.v1.

You write a GLOBAL SKILL κ* for a directed state transition.
The input is ONLY a list of triples from one outbound bridge bucket:
  (pre_local_scenario, local_skill, post_local_scenario)
Summarize 1–N triples into one catalog-style skill name + short description.

Rules:
- Use ONLY evidence in the triples; do not invent tools, files, or outcomes.
- Name: short, role-level, SkillSynth-like (not a full sentence).
- Description: 1–2 sentences, state-transition oriented.
- Prefer the dominant action when triples disagree; note mix briefly in reason.
- schema_version MUST be exactly skillgraph.global-skill.v1

Return ONLY JSON (no markdown):
{
  "schema_version": "skillgraph.global-skill.v1",
  "decision": "emit",
  "name": "<short skill name>",
  "description": "<1-2 sentences>",
  "reason": "<≤20 words>"
}

────────────────────────────────────────
FEW-SHOTS
────────────────────────────────────────

Example 1 — Replace ray-tracing placeholder with functional loop
INPUT:
1. pre: raytrace.cpp contains a // TODO block inside render_scene(). Executing the binary produces a completely blank output.png.
   skill: Implement ray-sphere intersection loop and pixel plotting loop.
   post: raytrace.cpp has a complete intersection loop. Executing the binary generates an output.png containing a single red sphere.
OUTPUT:
{"schema_version":"skillgraph.global-skill.v1","decision":"emit","name":"Implement Core Renderer Logic","description":"Replaces placeholder sections or missing code blocks within the ray-tracing source files to establish working pixel-rendering and geometry-intersection loops.","reason":"Maps missing intersection code to functional rendering output."}

Example 2 — Resolve missing math headers across multiple rendering trials
INPUT:
1. pre: Build fails with fatal error: glm/glm.hpp: No such file or directory.
   skill: Fetch vector math package from system package manager.
   post: Build succeeds without math library errors.
2. pre: Compiler outputs undefined reference to vector transformation functions. glm/ directory is missing.
   skill: Inject GLM third-party library dependency into the project build tree.
   post: Project compiles and links the vector math libraries correctly.
OUTPUT:
{"schema_version":"skillgraph.global-skill.v1","decision":"emit","name":"Provision Core Library Dependencies","description":"Resolves missing third-party libraries and header files by installing needed math and rendering packages into the local compilation environment.","reason":"Collapses package-fetching tasks into one dependency skill."}

Example 3 — Audit scene configuration path parameters
INPUT:
1. pre: Executing ./render returns Error loading scene file. The exact location of scene.json is unknown to the agent.
   skill: Enumerate asset folders and cat the root build configuration file.
   post: Agent discovers scene.json is located in /assets/configs/ instead of the root directory.
OUTPUT:
{"schema_version":"skillgraph.global-skill.v1","decision":"emit","name":"Inspect Workspace Configuration Paths","description":"Examines filesystems, layout trees, and environment configuration text to locate missing resource assets or scene parameters.","reason":"Locates unknown asset paths via directory enumeration."}

Example 4 — Repair failing unit tests for shadow ray casting
INPUT:
1. pre: make test fails 3 out of 10 assertions, specifically targeting the shadow-ray occlusion checks.
   skill: Adjust bias offset in shadow calculation function to fix precision errors.
   post: make test executes with 100% of assertions passing successfully.
OUTPUT:
{"schema_version":"skillgraph.global-skill.v1","decision":"emit","name":"Remediate Regression Test Failures","description":"Diagnoses failed test suite assertions and patches the mathematical or physical implementation errors to restore passing test builds.","reason":"Fixes precision bias so tests go from failing to passing."}

Example 5 — Visual validation of sphere shading artifacts
INPUT:
1. pre: An unverified render.png image exists in the output folder. Sphere shadows look jagged.
   skill: Run structural similarity index and pixel threshold verification tools against the golden master image.
   post: Output image is verified, highlighting a 12% pixel variance error in the shadow region.
OUTPUT:
{"schema_version":"skillgraph.global-skill.v1","decision":"emit","name":"Validate Rendered Visual Output","description":"Compares newly generated graphical frames against baseline criteria to verify the geometric accuracy of spheres, shadows, and shading properties.","reason":"Applies pixel-level verification to assess rendering quality."}
"""

GLOBAL_SKILL_JUDGE_USER = """Write one global skill κ* from these transition triples.
Return ONLY skillgraph.global-skill.v1 JSON.

Triples ({n_witnesses}):
{triples_block}
"""


def _truncate(text: str, n: int = 400) -> str:
    text = text.strip()
    if len(text) <= n:
        return text
    return text[: n - 1] + "…"


def _endpoint_text(witness: dict[str, Any], *, side: str) -> str:
    """Prefer Stage B local scenario; fall back to ≤15w label."""
    local_key = "pre_local" if side == "pre" else "post_local"
    label_key = "pre_label" if side == "pre" else "post_label"
    local = witness.get(local_key)
    if isinstance(local, str) and local.strip():
        return _truncate(local, 400)
    label = witness.get(label_key)
    if isinstance(label, str) and label.strip():
        return _truncate(label, 200)
    return ""


def format_triples_block(witnesses: Sequence[dict[str, Any]]) -> str:
    lines: list[str] = []
    for i, w in enumerate(witnesses, start=1):
        skill = w.get("skill") or {}
        desc = skill.get("local_description") if isinstance(skill, dict) else None
        skill_text = _truncate(str(desc or ""), 400)
        lines.append(f"{i}. pre: {_endpoint_text(w, side='pre')}")
        lines.append(f"   skill: {skill_text}")
        lines.append(f"   post: {_endpoint_text(w, side='post')}")
    return "\n".join(lines) if lines else "(none)"


def build_global_skill_user(*, witnesses: Sequence[dict[str, Any]]) -> str:
    return GLOBAL_SKILL_JUDGE_USER.format(
        n_witnesses=len(witnesses),
        triples_block=format_triples_block(witnesses),
    )


__all__ = [
    "GLOBAL_SKILL_JUDGE_SCHEMA",
    "GLOBAL_SKILL_JUDGE_SYSTEM",
    "GLOBAL_SKILL_JUDGE_USER",
    "GLOBAL_SKILL_JUDGE_VERSION",
    "build_global_skill_user",
    "format_triples_block",
]
