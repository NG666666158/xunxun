"""Parallel execution helpers and retrieval trace bookkeeping.

Stage 4 removed regex-based question-part splitting and heuristic bridge-term extraction;
multi-subquery retrieval now comes cleanly from LLM ``QueryPlan`` / posterior CRAG retry.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import contextvars
from dataclasses import dataclass, field, replace
import threading
from typing import Any, Callable, Sequence, TypeVar

from .types import SearchHit

T = TypeVar("T")

_POOL = ThreadPoolExecutor(max_workers=6, thread_name_prefix="parts")


def in_parallel(jobs: Sequence[Callable[[], T]], first_here: bool = True) -> list[T | BaseException]:
    """Run ``jobs`` concurrently; results (or the exception each raised) in order."""
    if not jobs:
        return []
    if threading.current_thread().name.startswith("parts"):
        results: list[Any] = []
        for job in jobs:
            try:
                results.append(job())
            except Exception as exc:  # noqa: BLE001
                results.append(exc)
        return results
    futures = []
    for job in jobs[1:] if first_here else jobs:
        context = contextvars.copy_context()
        futures.append(_POOL.submit(context.run, job))
    results: list[Any] = []
    if first_here:
        try:
            results.append(jobs[0]())
        except Exception as exc:  # noqa: BLE001
            results.append(exc)
    for future in futures:
        try:
            results.append(future.result())
        except Exception as exc:  # noqa: BLE001
            results.append(exc)
    return results


def score_of(hit: SearchHit) -> float:
    return hit.rerank_score if hit.rerank_score is not None else hit.score


@dataclass
class PartsTrace:
    """Lightweight retrieval telemetry for evaluation and diagnostics."""

    parts: list[str] = field(default_factory=list)
    mode: str = ""
    extra: list[str] = field(default_factory=list)
    extra_kinds: dict[str, str] = field(default_factory=dict)
    rerank_calls: list[dict[str, Any]] = field(default_factory=list)
    embed_texts: int = 0
    named: list[str] = field(default_factory=list)
    named_used: bool = False
    preferred: list[str] = field(default_factory=list)
    preferred_used: bool = False
    crowded: dict[str, Any] = field(default_factory=dict)
    doc_card_hits: int = 0
    extra_hits: list[SearchHit] = field(default_factory=list, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {key: getattr(self, key) for key in self.__dataclass_fields__ if key != "extra_hits"}


_TRACE = threading.local()


def start_trace() -> PartsTrace:
    _TRACE.value = PartsTrace()
    return _TRACE.value


def last_trace() -> PartsTrace | None:
    return getattr(_TRACE, "value", None)


def estimate_tokens(query: str, documents: Sequence[str]) -> int:
    """Rerank input tokens, roughly: one per CJK character, one per 3.5 other characters."""

    def tokens(text: str) -> float:
        cjk = sum(1 for ch in text if "㐀" <= ch <= "鿿")
        return cjk + (len(text) - cjk) / 3.5

    return int(sum(tokens(d) + tokens(query) + 4 for d in documents))


def with_score(hit: SearchHit, score: float, method: str | None = None) -> SearchHit:
    return replace(hit, rerank_score=score, retrieval_method=method or hit.retrieval_method)
