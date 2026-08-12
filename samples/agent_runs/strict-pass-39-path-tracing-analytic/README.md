# Path-tracing analytic seed bundle

Harbor trial bundle for SkillGraph Stage A ingest: **analytic path-tracing**
task variants from `strict-pass-39` (4 trials each).

## Tasks (6 × 4 = 24 trials)

| Slug | Role |
|------|------|
| `analyticrayrendererrepair` | repair variant |
| `analyticrayrenderershadowvalidation` | shadow validation |
| `analyticrayrenderershadowvalidation2` | shadow validation v2 |
| `analyticraytracelabrenderer` | lab renderer |
| `analyticraytracercappedcylindervalidation` | capped cylinder validation |
| `analyticshadowrayrenderer` | shadow ray renderer |

Sources are recorded in `MANIFEST.json`.

## Layout

```text
<task_slug>/instruction.md          # from task definition
<task_slug>/<trial_uuid>/
  trajectory.json
  metrics.json
  execution_result.json
  verifier/ …
```

## Ingest

```bash
cd /path/to/SkillGraph
skillgraph --db data/path_tracing_analytic.sqlite \
  ingest samples/agent_runs/strict-pass-39-path-tracing-analytic
```
