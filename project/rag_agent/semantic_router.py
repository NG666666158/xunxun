"""Lightweight multilingual Embedding Semantic Router (Stage 4).

Replaces brittle Chinese-only query-intent regex cascades with cosine similarity
against compact multilingual route prototypes using the already-configured ``bge-m3``
embedding client. Prototypes are lazily embedded once and cached in memory.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import threading
from typing import Any, Literal

import numpy as np

logger = logging.getLogger(__name__)

RouteIntent = Literal["knowledge", "find_file", "chitchat"]

# Compact, balanced ZH + EN prototypes per route.
ROUTE_PROTOTYPES: dict[RouteIntent, tuple[str, ...]] = {
    "chitchat": (
        "你好，请问你能做什么",
        "谢谢你的帮助，再见",
        "Hello, what can you help me with?",
        "Thanks, goodbye",
    ),
    "find_file": (
        "帮我找一下那份PDF文件在哪",
        "列出上周导入的所有Excel表格和Word文档",
        "知识库里有哪些合同和个人简历",
        "Find the PDF report about quarterly revenue",
        "List all markdown or Word files added last week",
    ),
    "knowledge": (
        "这项政策的具体标准、条件和流程是什么",
        "解释一下这个概念的原理，并对比两者的主要区别",
        "根据文档内容说明项目的核心指标和时间节点",
        "What are the main findings and numbers reported in the study?",
        "Compare the two approaches and explain how the mechanism works",
    ),
}


@dataclass(frozen=True)
class RouteDecision:
    intent: RouteIntent
    score: float
    margin: float
    query_vector: list[float] | None = None


class SemanticRouter:
    """Zero-regex embedding router with lazy prototype caching and safe fallback."""

    def __init__(
        self,
        embeddings: Any,
        *,
        threshold: float = 0.62,
        min_margin: float = 0.05,
    ):
        self.embeddings = embeddings
        self.threshold = float(threshold)
        self.min_margin = float(min_margin)
        self._lock = threading.Lock()
        self._matrix: np.ndarray | None = None
        self._labels: list[RouteIntent] = []
        self._failed = False

    def _ensure_prototypes(self) -> bool:
        if self._matrix is not None:
            return True
        if self._failed or self.embeddings is None:
            return False
        with self._lock:
            if self._matrix is not None:
                return True
            if self._failed:
                return False
            texts: list[str] = []
            labels: list[RouteIntent] = []
            for intent, examples in ROUTE_PROTOTYPES.items():
                for text in examples:
                    texts.append(text)
                    labels.append(intent)
            try:
                if hasattr(self.embeddings, "embed_queries"):
                    vecs = self.embeddings.embed_queries(texts)
                elif hasattr(self.embeddings, "embed_documents"):
                    vecs = self.embeddings.embed_documents(texts)
                elif hasattr(self.embeddings, "embed_query"):
                    vecs = [self.embeddings.embed_query(t) for t in texts]
                else:
                    self._failed = True
                    return False
                mat = np.asarray(vecs, dtype=np.float32)
                if mat.ndim != 2 or mat.shape[0] != len(labels):
                    self._failed = True
                    return False
                norms = np.linalg.norm(mat, axis=1, keepdims=True)
                norms = np.where(norms > 1e-12, norms, 1.0)
                self._matrix = mat / norms
                self._labels = labels
                return True
            except Exception as exc:
                logger.debug("SemanticRouter prototype embedding unavailable: %s", exc)
                self._failed = True
                return False

    def route(self, query: str, query_vector: list[float] | None = None) -> RouteDecision | None:
        """Return a high-confidence ``RouteDecision``, or None if ambiguous/unavailable."""
        text = (query or "").strip()
        if not text or not self._ensure_prototypes():
            return None
        vec = query_vector
        if vec is None:
            try:
                vec = self.embeddings.embed_query(text)
            except Exception as exc:
                logger.debug("SemanticRouter query embedding failed: %s", exc)
                return None
        arr = np.asarray(vec, dtype=np.float32)
        if arr.ndim != 1 or self._matrix is None or arr.shape[0] != self._matrix.shape[1]:
            return None
        norm = float(np.linalg.norm(arr))
        if norm <= 1e-12:
            return None
        sims = self._matrix @ (arr / norm)
        by_intent: dict[RouteIntent, list[float]] = {}
        for label, sim in zip(self._labels, sims.tolist()):
            by_intent.setdefault(label, []).append(float(sim))
        # Top-2 mean similarity per route balances prototype specificity and noise resistance.
        scored: list[tuple[float, RouteIntent]] = []
        for intent, vals in by_intent.items():
            top2 = sorted(vals, reverse=True)[:2]
            scored.append((sum(top2) / len(top2), intent))
        scored.sort(key=lambda item: -item[0])
        best_score, best_intent = scored[0]
        second_score = scored[1][0] if len(scored) > 1 else 0.0
        margin = best_score - second_score
        if best_score < self.threshold or margin < self.min_margin:
            return None
        return RouteDecision(
            intent=best_intent,
            score=round(best_score, 4),
            margin=round(margin, 4),
            query_vector=list(vec) if isinstance(vec, list) else arr.tolist(),
        )
