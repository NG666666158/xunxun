"""Isolated weak-model adapter (Stage 5).

Keeps small-model-only scaffolding (such as redundant citation reminders for <= 9B
models) cleanly separated from the core RAG pipeline so 30B+ / frontier models run
without weak-model crutches.
"""

from __future__ import annotations

import re
from typing import Any, Literal

WeakModelMode = Literal["auto", "on", "off"]

# Parameter size tag in model identifiers (e.g., "Qwen/Qwen3-8B", "Llama-3.1-7B", "Qwen3-30B-A3B").
_PARAM_SIZE_B = re.compile(r"(?<![A-Za-z0-9])(\d+(?:\.\d+)?)\s*[bB](?![A-Za-z0-9])")
WEAK_MODEL_MAX_B = 9.0


def is_weak_model(model_name: str = "", mode: WeakModelMode | str = "auto") -> bool:
    """Return True when weak-model scaffolding should be enabled for ``model_name``."""
    normalized = str(mode or "auto").strip().lower()
    if normalized == "on":
        return True
    if normalized == "off":
        return False
    match = _PARAM_SIZE_B.search(model_name or "")
    if not match:
        return False
    try:
        return float(match.group(1)) <= WEAK_MODEL_MAX_B
    except ValueError:
        return False


def decorate_answer_prompt(
    prompt: str,
    *,
    model_name: str = "",
    mode: WeakModelMode | str = "auto",
    citation_reminder: str = "",
) -> str:
    """Append weak-model-only prompt reminders without bloating prompts for 30B+ models."""
    if citation_reminder and is_weak_model(model_name, mode):
        return f"{prompt}\n引用要求：{citation_reminder}"
    return prompt


def should_rule_precheck(settings: Any) -> bool:
    """Decide whether to run deterministic rule_check before the structured verifier."""
    return bool(getattr(settings, "rule_precheck", False))
