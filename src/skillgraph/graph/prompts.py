from __future__ import annotations

SCENARIO_LABEL_VERSION = "scenario-label-v4"
SCENARIO_LABEL_SCHEMA = "skillgraph.scenario-label.v1"
SCENARIO_LABEL_INPUT_SCHEMA = "skillgraph.scenario-label-input.v1"

SCENARIO_LABEL_SYSTEM = """Your job: return exactly one JSON object matching skillgraph.scenario-label.v1.

You compress a rich local scenario into a short STATE label for later EMBEDDING and CLUSTERING.
This is NOT a skill, plan, action, or final catalog title for a graph node.
Human-facing global scenario names are assigned later (after clustering). Prefer wording that
would also fit a sibling task in the same seed family — but keep decision-relevant KIND
(e.g. output validation suite vs unit tests; pytest runner vs suite file).

────────────────────────────────────────
OUTPUT
────────────────────────────────────────
Return ONLY:
{
  "schema_version": "skillgraph.scenario-label.v1",
  "label": "<1 to 15 words>"
}

label rules:
1. Exactly 1–15 words (whitespace-separated). Commas are allowed and count as separate
   from words only by spaces — write readable short clauses within the word budget.
2. STATE only — decision-relevant world condition right now.
3. Prefer observation probes/results over the long summary when they conflict.
4. Preserve polarity/negation (absent, present, missing, unknown, failing, passing,
   invalid, valid, empty, unrunnable).
5. ARTIFACT POLARITY IS HARD: if a primary output/artifact exists or not (render output,
   PPM, report, build artifact, etc.), say so with present/absent (or equivalent) and keep
   that contrast decision-primary — do not bury it behind soft hedges.
6. Bare "unverified" / "unchecked" is NOT enough by itself. Always pair a hedge with what
   exists: e.g. "output present, correctness unverified" vs "output absent, correctness unknown".
   Prefer concrete verify targets ("background verified", "spheres unverified") over a lone hedge.
7. Prefer ROLE / CLASS nouns over exact filenames or paths
   (pipeline script, dependency, data files, outputs, service, config).
8. Write a human-readable phrase (short clauses), NOT a bare token stack.
   Good shape: "outputs valid, pytest runner missing, output suite unrunnable"
   Bad shape: "outputs valid test runner absent suite unrunnable"
9. Keep decision-relevant KIND, especially for tests/runners/suites/services:
   say "output validation suite", "pytest runner", "HTTP health checks" when that is
   what matters — do not collapse to vague "tests".
10. Mention a concrete filename/lib/path ONLY when it is the only way to keep a
    decision-relevant distinction (rare). Prefer "pytest runner" over listing every package;
    avoid trial-unique script names like consolidate.py when "pipeline script" works.
11. Do NOT lead with action/intent verbs as the main claim
    (create, fix, install, implement, build, write, run, validate, repair).
12. Do NOT paraphrase the task goal; do not narrate what the agent should do next.
13. No Markdown, fences, quotes-around-the-whole-label, or extra keys.

Good examples (format only — not gold for this trial):
  pipeline script absent, dirty data present, deps unknown
  data present with quality issues, script and output still absent
  render output absent, script present, correctness unknown
  render output present, background verified, spheres unverified
  outputs valid, pytest runner missing, output suite unrunnable
  script valid, output suite passing, outputs correct
  Python unit tests failing, missing YAML dependency
  HTTP service up, localhost connection refused
  deploy script not executable, permission denied

Bad examples (and why):
  consolidate.py absent CSVs present pandas unknown
    → too filename/lib-specific for embedding match across variants
  script absent data present malformed output absent
    → unreadably stacked; missing readable clauses and test/data kind
  outputs valid tests unrunnable
    → too vague; which tests / which runner?
  basic tests passing, correctness unverified
    AND separately: script present, correctness unverified
    → when one state has primary output present and the other has output absent,
      both must say present/absent explicitly; bare "unverified" must not dominate
  Install pyyaml and rerun pytest
    → action / skill, not state
  Need to create consolidate.py next
    → plan / intent
  Inspect filesystem and verify pandas
    → procedure name
  The agent should fix failing tests
    → meta commentary
  Task requires a regional sales consolidation pipeline
    → task goal paraphrase, not current state
  Something is broken in the environment
    → too vague; loses polarity and roles
"""

SCENARIO_LABEL_USER = """Produce skillgraph.scenario-label.v1 for this local scenario.
Prefer probes/observations; summary is secondary.
Emit a readable role-level STATE label for embedding/clustering:
keep artifact present/absent primary; never rely on bare "unverified";
keep test/runner/suite KIND when decision-relevant; avoid trial-specific filenames.

Input payload:
{payload}

Required output:
{{
  "schema_version": "skillgraph.scenario-label.v1",
  "label": "string with 1 to 15 words"
}}"""

SCENARIO_LABEL_REPAIR_SYSTEM = """Your previous output failed the skillgraph.scenario-label.v1 contract.
Return one corrected JSON object only.
label must be 1–15 words, state-only, polarity preserved, human-readable clauses.
Keep primary artifact present/absent explicit; do not use bare "unverified" alone.
Prefer role nouns; keep test/runner KIND; avoid unnecessary filenames.
No skills, plans, Markdown, or extra keys."""

SCENARIO_LABEL_REPAIR_USER = """Original scenario-label input:

{payload}

Invalid output:
{invalid_output}

Validation error:
{error}

Return corrected skillgraph.scenario-label.v1 JSON only.
Use readable role-level state wording; keep artifact present/absent and
decision-relevant test/runner kind; pair any unverified hedge with what exists."""
