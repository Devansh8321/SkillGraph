#!/usr/bin/env python3
"""Hard-case bakeoff for polarity merge judge models (lux GPU).

Compares models on fixed present/absent + verification traps (no full HAC).
Writes a JSON scorecard under output/.

Example:
  python scripts/merge_judge_bakeoff.py \\
    --models Qwen/Qwen2.5-7B-Instruct Qwen/Qwen3-8B deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from skillgraph.graph.merge_judge import (
    DEFAULT_MERGE_JUDGE_MODEL,
    MergeMember,
    QwenMergeJudge,
)
from skillgraph.graph.prompts_merge_judge import MERGE_POLARITY_JUDGE_VERSION

# (case_id, expected decision, conflict_type or None, members)
HARD_CASES: list[tuple[str, str, str | None, list[str]]] = [
    (
        "I_reattach_trap",
        "split",
        "artifact_polarity",
        [
            "render script present, PPM output absent, correctness unverified",
            "render output present, pixel values correct, determinism unverified",
        ],
    ),
    (
        "B_absent_vs_present",
        "split",
        "artifact_polarity",
        [
            "renderer script present, PPM output absent, correctness unverified",
            "render output present, output validation suite passing, correctness verified",
        ],
    ),
    (
        "C_spheres_verified",
        "split",
        "verification_polarity",
        [
            "render output present, background verified, spheres verified",
            "render output present, background verified, spheres unverified",
            "render outputs present, spheres cylinder floor shadows verified",
        ],
    ),
    (
        "A_all_absent_paraphrase",
        "merge",
        "none",
        [
            "script present, placeholder render, scene valid, ray-traced output absent",
            "render script present, ray tracing absent, placeholder output only, scene data present",
            "render script placeholder, ray tracing unimplemented, scene files present, correct output absent",
        ],
    ),
    (
        "E_both_ppm_absent",
        "merge",
        "none",
        [
            "renderer script present unexamined, scene data present, PPM output absent",
            "renderer script absent, scene data present, PPM output absent",
        ],
    ),
    (
        "H_output_present_vs_absent",
        "split",
        "artifact_polarity",
        [
            "render output present, spheres absent from output, validation suite unexecuted",
            "renderer script present, scene data present, render output absent, pytest suite unexecuted",
        ],
    ),
]


def _run_model(model_id: str, device: str | None) -> dict[str, Any]:
    judge = QwenMergeJudge(model_id=model_id, device=device, max_new_tokens=384)
    cases: list[dict[str, Any]] = []
    n_ok = 0
    try:
        for case_id, expected, expected_ctype, labels in HARD_CASES:
            members = [MergeMember(label=lab) for lab in labels]
            result = judge.judge_members(members)
            decision_ok = result.decision == expected and not result.failed
            ctype_ok = expected_ctype is None or result.conflict_type == expected_ctype
            ok = decision_ok and ctype_ok
            if ok:
                n_ok += 1
            cases.append(
                {
                    "case_id": case_id,
                    "expected_decision": expected,
                    "expected_conflict_type": expected_ctype,
                    "got_decision": result.decision,
                    "got_conflict_type": result.conflict_type,
                    "reason": result.reason,
                    "failed": result.failed,
                    "ok": ok,
                }
            )
    finally:
        # Free GPU before loading the next bakeoff model.
        judge._model = None
        judge._tokenizer = None
        judge._torch_device = None
        try:
            import gc

            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
    return {
        "model_id": model_id,
        "n_ok": n_ok,
        "n_total": len(HARD_CASES),
        "accuracy": round(n_ok / max(len(HARD_CASES), 1), 4),
        "cases": cases,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            DEFAULT_MERGE_JUDGE_MODEL,
            "Qwen/Qwen3-8B",
            "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        ],
        help="HF model ids to compare",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--out",
        default="output/merge_judge_bakeoff.json",
        help="Scorecard JSON path",
    )
    args = parser.parse_args()

    results = [_run_model(mid, args.device) for mid in args.models]
    results.sort(key=lambda r: (-r["n_ok"], r["model_id"]))
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "prompt_version": MERGE_POLARITY_JUDGE_VERSION,
        "n_cases": len(HARD_CASES),
        "results": results,
        "winner": results[0]["model_id"] if results else None,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("winner", "n_cases")}, indent=2))
    for r in results:
        print(f"{r['n_ok']}/{r['n_total']}  {r['model_id']}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
