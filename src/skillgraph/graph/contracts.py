from __future__ import annotations

from typing import Any

from skillgraph.extract.contracts import ContractError

from .prompts import SCENARIO_LABEL_SCHEMA


def _word_count(label: str) -> int:
    return len(label.split())


def validate_scenario_label(output: dict[str, Any]) -> str:
    """Validate skillgraph.scenario-label.v1; return the stripped label string."""
    if not isinstance(output, dict):
        raise ContractError("scenario label output must be a JSON object")
    schema = output.get("schema_version")
    if schema != SCENARIO_LABEL_SCHEMA:
        raise ContractError(
            f'$.schema_version must be "{SCENARIO_LABEL_SCHEMA}", got {schema!r}'
        )
    if "label" not in output:
        raise ContractError("$.label is required")
    label = output["label"]
    if not isinstance(label, str):
        raise ContractError("$.label must be a string")
    label = label.strip()
    if not label:
        raise ContractError("$.label must be non-empty")
    words = _word_count(label)
    if words < 1 or words > 15:
        raise ContractError(f"$.label must have 1–15 words, got {words}")
    extra = set(output) - {"schema_version", "label"}
    if extra:
        raise ContractError(f"unexpected keys: {sorted(extra)}")
    return label
