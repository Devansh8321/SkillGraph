# SkillGraph

Induce reusable procedural structure from terminal-agent Harbor trial trajectories.

Active design: [docs/redesign-ingest-and-extraction.md](docs/redesign-ingest-and-extraction.md).

```text
Stage A (done): trial-directory ingest -> AgentTrajectory dataclasses -> SQLite
Stage B (done): detailed local σ (scenario.v2) + local skill facets; global catalog later
Later:          dedup + skill graph
```

## Setup

Python 3.11 or newer. No runtime dependencies.

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e .
```

### LLM credentials (Stage B)

Copy the example env file once, paste your key, and leave it alone — `extract` loads it
automatically (no need to `export` in the terminal each time):

```bash
cp .env.example .env
# edit .env → set SKILLGRAPH_API_KEY=...
```

`.env` is gitignored. Defaults point at `az.gptplus5.com` / `glm-5.1` (same shape as
staging `az_tn_canada_derek`). For yibuapi, use `SKILLGRAPH_BASE_URL=https://yibuapi.com/v1`.

## Package layout

```text
src/skillgraph/
  models/            # UserTurn, AgentTurn, ToolCall(name, command), AgentTrajectory, …
  db.py              # SQLite trajectories + extraction tables
  util.py            # JSON/hash helpers
  llm.py             # OpenAI-compatible client
  cli.py             # ingest / show / extract / show-extraction / summary
  ingest/
    discover.py      # find trial dirs with trajectory.json
    kind.py          # substantive | bookkeeping | empty
    load.py          # Harbor trial dir -> AgentTrajectory
  extract/
    models.py        # Scenario, SkillExtraction, TurnExtraction, …
    contracts.py     # strict JSON validators
    prompts.py       # scenario / final-scenario / local-skill (+ few-shots)
    pipeline.py      # extract_trajectory (deferred skill + closeout)
  local_scenario_example.md  # normative observation/facet style tables
  legacy/            # superseded TurnDelta MVP (unwired)
```

## Stage A commands

```bash
skillgraph --db data/skillgraph.sqlite ingest /path/to/trial_or_export_tree
skillgraph --db data/skillgraph.sqlite show TRIAL_ID
skillgraph --db data/skillgraph.sqlite summary
```

Ingest discovers directories that contain `trajectory.json` (Harbor trial dirs), normalizes
task instruction, initial terminal, agent turns, and verifier/reward metadata.

## Stage B commands

Requires `SkillGraph/.env` (or exported) `SKILLGRAPH_API_KEY`, `SKILLGRAPH_BASE_URL`,
`SKILLGRAPH_MODEL`.

```bash
skillgraph --db data/skillgraph.sqlite extract TRIAL_ID
skillgraph --db data/skillgraph.sqlite extract TRIAL_ID --limit 3
skillgraph --db data/skillgraph.sqlite show-extraction RUN_ID
```

Each substantive step: Scenario LLM builds local \(\sigma_N\) (`skillgraph.scenario.v2`
with probe→result `observations`). Local Skill LLM runs later for
\(\sigma_N \rightarrow \sigma_{N+1}\) (`skillgraph.local-skill.v1`: `local_description` +
verb/system/resource facets + outcome). Closeout uses Final-scenario + local skill.
Bookkeeping/empty turns do not call the LLM. Global skill titles are Stage C
(`catalog_hint` is optional only).

## Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

Unit tests use `tests/fixtures/trial_shelltasktracker/` (ingest + scripted-LLM extract).
End-to-end Stage A tests (`tests/test_e2e_stage_a.py`) ingest three real trials from the local
suf100 Harbor export when that tree is present; otherwise they skip.

## Notes

- `HANDOVER.md` and `docs/mvp-design.md` describe the superseded one-prompt `TurnDelta` MVP.
- Superseded code lives under `src/skillgraph/legacy/` and is not exposed by the CLI.
