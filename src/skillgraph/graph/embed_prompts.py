from __future__ import annotations

SCENARIO_EMBED_PROMPT_TEMPLATE_ID = "skillsynth-scenario-v1"
SCENARIO_EMBED_INSTRUCT = (
    "Retrieve scenarios that describe the same real-world condition."
)

DEFAULT_EMBEDDING_MODEL = "microsoft/harrier-oss-v1-27b"
DEFAULT_EMBEDDING_DIM = 5376


def format_scenario_embed_text(label: str) -> str:
    """SkillSynth Appendix E instruct wrapper for scenario labels."""
    text = label.strip()
    if not text:
        raise ValueError("scenario label must be non-empty")
    return f"Instruct: {SCENARIO_EMBED_INSTRUCT}\nQuery: {text}"
