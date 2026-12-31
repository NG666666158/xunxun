"""Dense, hybrid and cross-encoder-reranked retrieval pipeline."""

from __future__ import annotations

from dataclasses import replace
import logging
import re
import threading
import time
from typing import Callable, Iterable, Literal, Sequence

from config import Settings, get_settings
from core import timings
from services.model_clients import SiliconFlowEmbeddings, SiliconFlowReranker
from . import multipart
from .naming import named_documents
from .selection import (
    SelectionPolicy,
    candidate_pool_size,
    crowded,
    drop_superseded,
    no_evidence,
    select_diverse,
    select_hits,
    spread_documents,
)
from .types import ChunkStore, SearchHit

logger = logging.getLogger(__name__)

RetrievalMode = Literal["dense", "hybrid", "hybrid_rerank"]

# "两本书对 RAG 的描述有何不同" / "《A》和《B》分别怎么讲 X": answers come from several documents.
_COMPARISON = re.compile(r"对比|比较|异同|有何不同|有什么不同|有哪些不同|区别|分别|各自|两本|两份|两篇|两者|《[^》]+》[^《]*《[^》]+》")
_TITLE = re.compile(r"《[^》]{1,40}》")
# "…的描述侧重点有何不同？" -- the comparison wording itself, which says nothing about the topic.
_ASKING = re.compile(
    r"(?:的)?(?:描述|讨论|解释|阐释|阐述|介绍|论述|看法|观点|讲解|处理|做法)?(?:的)?(?:侧重点|重点|角度)?"
    r"(?:有何|有什么|有哪些|存在)?(?:不同|异同|区别|差异)(?:侧重点|之处)?[？?。]*$"
)
_FILLER = re.compile(r"^(?:请)?(?:对比|比较)?[\s和与及、,，]*|这?两(?:本书|份资料|份文档|篇文章)[中里]?")


def comparison_topic(query: str) -> str | None:
    """For a comparison across documents, the query without the document names; else None.

    Titles in the question match the front matter that mentions both books (a preface,
    a reading list) better than the chapters that actually discuss the topic.
    """
    if not _COMPARISON.search(query):
        return None
    topic = _FILLER.sub("", _TITLE.sub("", query))
    topic = _ASKING.sub("", topic).strip(" ，,、和与对在上？?。")
    return topic or query


def _compact(text: str) -> str:
    return re.sub(r"[^0-9a-z一-鿿]", "", text.lower())


def named_sources(query: str, sources: set[str]) -> list[str]:
    """Documents the query names in 《》, matched loosely against file names."""
    named = []
    for title in (_compact(t[1:-1]) for t in _TITLE.findall(query)):
        if len(title) < 2:
            continue
        for source in sources:
            name = _compact(source.rsplit(".", 1)[0])
            grams = {title[i : i + 2] for i in range(len(title) - 1)}
            overlap = sum(gram in name for gram in grams) / max(1, len(grams))
            if (title in name or name in title or overlap >= 0.6) and source not in named:
                named.append(source)
    return named


def neighbor_parent_ids(parent_id: str) -> list[str]:
    """The parents before and after ``parent_id`` ("<doc>-p7" -> "<doc>-p6", "<doc>-p8")."""
    head, sep, number = parent_id.rpartition("-p")
    if not sep or not number.isdigit():
        return []
    n = int(number)
    return [f"{head}-p{m}" for m in (n - 1, n + 1) if m >= 0]


def diversify(ranked: list[SearchHit], k: int, named: list[str] | None = None, min_ratio: float = 0.05) -> list[SearchHit]:
    """Top ``k`` passages with MMR document diversity, reserving each named source's best hit."""
    return select_diverse(ranked, k, named=named, min_ratio=min_ratio)


class HybridRetriever:
    def __init__(
        self,
        store: ChunkStore,
        embeddings: SiliconFlowEmbeddings,
        reranker: SiliconFlowReranker,
        settings: Settings | None = None,
        describe_document: Callable[[str], tuple[str, float] | None] | None = None,
    ):
        self.store = store
        self.embeddings = embeddings
        self.reranker = reranker
        self.settings = settings or get_settings()
        # doc_id -> (file name, modification time); set once a file registry exists, so
        # older versions of a file are dropped when its newest version is retrieved.
        self.describe_document = describe_document
        # () -> doc ids kept in the index but left out of answers (files in the Recycle Bin).
        self.hidden_documents: Callable[[], Iterable[str]] | None = None
        self._count: tuple[float, int | None] | None = None
        self._count_lock = threading.Lock()

    # The library's chunk count (for the candidate pool size) is re-read at most this often.
    count_ttl_seconds = 300.0

    def candidate_pool(self) -> int:
        """Fused candidates sent to the reranker: ``fusion_top_k``, more for large libraries."""
        settings = self.settings
        if not settings.candidate_auto_scale:
            return settings.fusion_top_k
        return candidate_pool_size(settings.fusion_top_k, self._chunk_count(), settings.candidate_pool_max)

    def _chunk_count(self) -> int | None:
        count = getattr(self.store, "count", None)
        if count is None:
            return None
        with self._count_lock:
            if self._count is None or time.monotonic() - self._count[0] > self.count_ttl_seconds:
                try:
                    self._count = (time.monotonic(), int(count()))
                except Exception as exc:
                    logger.warning("Chunk count unavailable: %s", exc)
                    self._count = (time.monotonic(), None)
            return self._count[1]

    def policy(
        self, max_keep: int | None = None, per_document: int | None = None, relative: float | None = None
    ) -> SelectionPolicy:
        """Which reranked hits to keep; ``max_keep`` (the question type's) never exceeds rerank_top_k.

        ``per_document`` (the question type's) replaces the setting rerank_per_document.
        """
        settings = self.settings
        cap = settings.rerank_top_k if max_keep is None else max(1, min(max_keep, settings.rerank_top_k))
        return SelectionPolicy(
            min_score=settings.rerank_min_score,
            relative=settings.rerank_relative_score if relative is None else relative,
            min_keep=min(settings.rerank_min_keep, cap),
            max_keep=cap,
            per_document=settings.rerank_per_document if per_document is None else per_document,
            no_evidence_below=getattr(settings, "rerank_no_evidence_below", 0.0),
            doc_decay=float(getattr(settings, "rerank_doc_decay", 0.7)),
        )

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int | None = None,
        query_vector: list[float] | None = None,
        doc_ids: Iterable[str] | None = None,
        max_keep: int | None = None,
        per_document: int | None = None,
        relative: float | None = None,
        prefer_doc_ids: Iterable[str] | None = None,
        prefer_only: bool = False,
        sub_queries: Sequence[str] | None = None,
    ) -> list[SearchHit]:
        """Unified hybrid + MMR document-decay retrieval pipeline.

        ``sub_queries`` (optional, from LLM ``QueryPlan`` or posterior CRAG retry) are
        embedded in the same batch, searched in parallel, and merged into the candidate
        pool before reranking and unified MMR selection.
        """
        query = query.strip()
        if not query:
            return []
        scope = set(doc_ids) if doc_ids is not None else None
        if scope is not None and not scope:
            return []
        topic = comparison_topic(query) if mode == "hybrid_rerank" else None
        if topic is not None:
            return self._retrieve_comparison(query, topic, top_k, max_keep, query_vector, scope, per_document)
        settings = self.settings
        trace = multipart.start_trace()
        extras_q = [q.strip() for q in (sub_queries or ()) if q and q.strip() and q.strip() != query][:3]
        trace.parts = extras_q
        trace.mode = "crag_subqueries" if extras_q else "unified"
        vector = query_vector
        sub_vectors: list[list[float] | None] = [None] * len(extras_q)
        embedding_error: Exception | None = None
        if vector is None or extras_q:
            texts = ([query] if vector is None else []) + extras_q
            try:
                vectors = self._embed_many(texts)
                trace.embed_texts = len(texts)
                if vector is None:
                    vector, vectors = vectors[0], vectors[1:]
                sub_vectors = list(vectors)
            except Exception as exc:
                embedding_error = exc
                logger.warning("Embedding failed; trying BM25-only retrieval: %s", exc)

        if mode == "dense":
            if vector is None:
                raise RuntimeError("dense retrieval unavailable because embedding failed") from embedding_error
            hits = self._visible(self.store.search_dense(vector, limit=top_k or self.settings.rerank_top_k))
            return hits if scope is None else [hit for hit in hits if hit.doc_id in scope]

        candidate_limit = max(top_k or 0, self.candidate_pool())
        keep = top_k or self.policy(max_keep, relative=relative).max_keep
        candidates: list[SearchHit] = []
        hybrid_error: Exception | None = None
        sub_lists: list[list[SearchHit]] = []
        card_doc_ids: list[str] = []
        use_doc_cards = mode == "hybrid_rerank" and not top_k and hasattr(self.store, "search_doc_cards")
        if vector is not None:
            spread = mode == "hybrid_rerank" and not top_k
            jobs = [lambda: self._pool(query, vector, candidate_limit, scope, spread, trace, 0)]
            for sq, sv in zip(extras_q, sub_vectors):
                if sv is not None:
                    jobs.append(lambda sq=sq, sv=sv: self._search_hybrid(sq, sv, max(12, candidate_limit // 2), scope))
            if use_doc_cards:
                jobs.append(lambda: self.store.search_doc_cards(query, vector, limit=6, doc_ids=scope))
            results = multipart.in_parallel(jobs)
            if isinstance(results[0], Exception):
                hybrid_error = results[0]
                logger.warning("Store hybrid search failed; trying single routes: %s", hybrid_error)
            else:
                candidates = results[0]
            others = results[1:]
            if use_doc_cards:
                found_cards = others.pop()
                if isinstance(found_cards, list):
                    card_doc_ids = [str(item["doc_id"]) for item in found_cards if item.get("doc_id")]
            if others:
                sub_lists = [r if isinstance(r, list) else [] for r in others]

        if vector is None or hybrid_error is not None:
            with timings.stage("search"):
                candidates = self._degraded_retrieve(query, vector, candidate_limit)
            if scope is not None:
                candidates = [hit for hit in candidates if hit.doc_id in scope]
        if not candidates and hybrid_error is not None:
            raise RuntimeError("hybrid, dense and BM25 retrieval all failed") from hybrid_error
        candidates = self._visible(candidates)

        if mode == "hybrid" or not candidates:
            return candidates[:keep]

        # Merge unique candidates from CRAG / planner sub-queries (at most 8 per sub-query).
        if sub_lists:
            seen = {hit.id for hit in candidates}
            for hits in sub_lists:
                added = 0
                for hit in self._visible(hits):
                    if added >= 8:
                        break
                    if hit.id in seen or (scope is not None and hit.doc_id not in scope):
                        continue
                    seen.add(hit.id)
                    candidates.append(hit)
                    trace.extra.append(hit.id)
                    trace.extra_kinds[hit.id] = "sub_query"
                    added += 1

        # A file the question names ("答辩PPT用了哪几步…"): its best passages join the pool.
        named = self._named_documents(query) if scope is None and not top_k else []
        trace.named = named
        if named and vector is not None:
            try:
                inside = self._visible(self._search_hybrid(query, vector, self.named_search_top, set(named)))
                seen = {hit.id for hit in candidates}
                candidates = candidates + [hit for hit in inside if hit.id not in seen]
            except Exception as exc:
                logger.warning("Search inside the named files failed: %s", exc)
        preferred = set(prefer_doc_ids or []) if scope is None and not top_k else set()
        trace.preferred = sorted(preferred)
        if preferred and vector is not None:
            try:
                inside = self._visible(self._search_hybrid(query, vector, self.named_search_top, preferred))
                seen = {hit.id for hit in candidates}
                candidates = candidates + [hit for hit in inside if hit.id not in seen]
            except Exception as exc:
                logger.warning("Search inside the previous files failed: %s", exc)

        # Generic 2-stage doc-card -> chunk bridge (Stage 2/3).
        if card_doc_ids and vector is not None:
            present_docs = {hit.doc_id for hit in candidates}
            missing_docs = [doc_id for doc_id in card_doc_ids if doc_id not in present_docs]
            if missing_docs:
                try:
                    seen = {hit.id for hit in candidates}
                    added_card_hits: list[SearchHit] = []
                    batch_search = getattr(self.store, "search_hybrid_per_doc", None)
                    if batch_search is not None:
                        with timings.stage("search"):
                            per_doc = batch_search(query, vector, missing_docs, 2)
                        for doc_id in missing_docs:
                            for hit in self._visible(per_doc.get(doc_id, [])):
                                if hit.id not in seen:
                                    seen.add(hit.id)
                                    added_card_hits.append(hit)
                    else:
                        for doc_id in missing_docs:
                            for hit in self._visible(self._search_hybrid(query, vector, 2, {doc_id})):
                                if hit.id not in seen:
                                    seen.add(hit.id)
                                    added_card_hits.append(hit)
                    if added_card_hits:
                        candidates = candidates + added_card_hits
                        trace.doc_card_hits = len(added_card_hits)
                except Exception as exc:
                    logger.debug("Doc-card chunk enrichment skipped: %s", exc)

        try:
            rankings = self._rerank(query, candidates, trace, "whole")
        except Exception as exc:
            logger.warning("Reranker failed; returning RRF order: %s", exc)
            return candidates[:keep]

        reranked: list[SearchHit] = []
        for item in rankings:
            hit = candidates[item.index]
            hit.rerank_score = item.score
            hit.retrieval_method = "hybrid_rrf_bge_rerank"
            reranked.append(hit)
        reranked = self._current_versions(reranked)
        if top_k:
            return reranked[:top_k]
        if preferred:
            boost = getattr(settings, "history_prior_boost", 0.05)
            reranked = sorted(
                (multipart.with_score(hit, min(1.0, multipart.score_of(hit) + boost)) if hit.doc_id in preferred else hit
                 for hit in reranked),
                key=multipart.score_of, reverse=True,
            )
        policy = self.policy(max_keep, per_document, relative)
        if preferred and prefer_only and not named:
            own = [hit for hit in reranked if hit.doc_id in preferred]
            if own and multipart.score_of(own[0]) >= settings.rerank_min_score:
                trace.preferred_used = True
                return select_hits(own, policy)
        if named:
            wanted = set(named)
            own = [hit for hit in reranked if hit.doc_id in wanted]
            if own and multipart.score_of(own[0]) >= settings.rerank_min_score:
                trace.named_used = True
                if not extras_q:
                    return select_hits(own, policy)
                return select_hits(reranked, policy, reserved=own[:1])
        return select_hits(reranked, policy)

    # Passages searched inside the named files (added to the pool before reranking).
    named_search_top = 12
    # The library's (doc id, file name) list is re-read at most this often.
    names_ttl_seconds = 60.0

    def _documents(self) -> list[tuple[str, str]]:
        """The library's (doc id, file name) list, re-read at most every names_ttl_seconds."""
        listing = getattr(self.store, "list_documents", None)
        if listing is None:
            return []
        now = time.monotonic()
        cached = getattr(self, "_names", None)
        if cached is None or now - cached[0] > self.names_ttl_seconds:
            try:
                documents = [(row["doc_id"], row["source"]) for row in listing()]
            except Exception as exc:
                logger.warning("Document list unavailable: %s", exc)
                return []
            self._names = cached = (now, documents)
        return cached[1]

    def _named_documents(self, query: str) -> list[str]:
        """Doc ids of the files the question names (prefer_named_files; naming.named_documents)."""
        if not getattr(self.settings, "prefer_named_files", False):
            return []
        documents = self._documents()
        if not documents:
            return []
        named = named_documents(query, documents)
        # A name shared by many files ("报告") says little about which one is meant.
        return named if len(named) <= 6 else []

    def _embed_many(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if len(texts) > 1 and hasattr(self.embeddings, "embed_queries"):
            return self.embeddings.embed_queries(texts)
        return [self.embeddings.embed_query(text) for text in texts]

    def _rerank(self, query: str, hits: list[SearchHit], trace, kind: str):
        trace.rerank_calls.append(
            {"query": kind, "docs": len(hits), "tokens": multipart.estimate_tokens(query, [h.text for h in hits])}
        )
        return self.reranker.rerank(query, [hit.text for hit in hits], top_n=len(hits))

    def _visible(self, hits: list[SearchHit]) -> list[SearchHit]:
        if self.hidden_documents is None or not hits:
            return hits
        try:
            hidden = set(self.hidden_documents())
        except Exception as exc:
            logger.warning("Hidden documents unavailable: %s", exc)
            return hits
        return [hit for hit in hits if hit.doc_id not in hidden] if hidden else hits

    def _current_versions(self, ranked: list[SearchHit]) -> list[SearchHit]:
        if self.describe_document is None:
            return ranked
        try:
            return drop_superseded(ranked, self.describe_document)
        except Exception as exc:
            logger.warning("Version check failed; keeping every version: %s", exc)
            return ranked

    # How much deeper the search goes when a few files crowd the pool (candidate_per_document).
    crowd_depth = 4

    def _pool(
        self, query: str, vector: list[float], limit: int, scope: set[str] | None, spread: bool, trace,
        survey_cap: int = 0,
    ) -> list[SearchHit]:
        """The fused candidates for the reranker. With candidate_per_document, a pool that a
        few files fill ("three policy collections say 补贴 in every line") is searched again
        ``crowd_depth`` times deeper and cut to ``limit`` with at most that many candidates
        per file, so other files' passages get scored at all. A pool no file crowds is
        returned as it is."""
        hits = self._search_hybrid(query, vector, limit, scope)
        # A survey question has its own, smaller cap (survey_candidates_per_document).
        cap = survey_cap or int(getattr(self.settings, "candidate_per_document", 0) or 0)
        if not spread or cap <= 0 or (scope is not None and len(scope) < 2) or not crowded(hits, cap):
            return hits
        try:
            deeper = self._search_hybrid(query, vector, limit * self.crowd_depth, scope)
        except Exception as exc:
            logger.warning("Deeper search for a crowded pool failed: %s", exc)
            return hits
        spread_hits = spread_documents(self._visible(deeper), cap, limit)
        if {hit.id for hit in spread_hits} == {hit.id for hit in hits}:
            return hits  # nothing else to bring in (a library of a few files)
        if trace is not None:
            trace.crowded = {"files": len({hit.doc_id for hit in hits}), "files_after": len({hit.doc_id for hit in spread_hits})}
        return spread_hits

    def _search_hybrid(self, query: str, vector: list[float], limit: int, scope: set[str] | None) -> list[SearchHit]:
        with timings.stage("search"):
            if scope is None:
                return self.store.search_hybrid(query, vector, limit=limit)
            return self.store.search_hybrid(query, vector, limit=limit, doc_ids=scope)

    def _retrieve_comparison(
        self,
        query: str,
        topic: str,
        top_k: int | None,
        max_keep: int | None,
        query_vector: list[float] | None,
        scope: set[str] | None = None,
        per_document: int | None = None,
    ) -> list[SearchHit]:
        """Search the topic without document names, rerank every candidate, keep diverse sources."""
        trace = multipart.start_trace()
        trace.mode = "comparison"
        return self._compare_topic(query, topic, top_k, max_keep, query_vector, scope, per_document)

    def _compare_topic(
        self,
        query: str,
        topic: str,
        top_k: int | None,
        max_keep: int | None,
        query_vector: list[float] | None,
        scope: set[str] | None = None,
        per_document: int | None = None,
    ) -> list[SearchHit]:
        policy = self.policy(max_keep, per_document)
        k = top_k or policy.max_keep
        vector = query_vector if topic == query else None
        try:
            vector = vector or self.embeddings.embed_query(topic)
            # A wider pool, so every document the question names has a chance to be in it.
            candidates = self._search_hybrid(topic, vector, max(2 * self.candidate_pool(), k), scope)
        except Exception as exc:
            logger.warning("Comparison retrieval failed; using the plain pipeline: %s", exc)
            return self.retrieve(topic, mode="hybrid", top_k=k, doc_ids=scope)
        if not candidates:
            return []
        named = named_sources(query, {hit.source for hit in candidates})
        try:
            sources = {item["source"] for item in self.store.list_documents()} if _TITLE.search(query) else set()
        except Exception:
            sources = set()
        # Inside a scope only the scoped documents are searched; nothing is added from outside.
        missing = [] if scope is not None else [s for s in named_sources(query, sources) if s not in named]
        search_in_source = getattr(self.store, "search_in_source", None)
        if missing and search_in_source is not None:
            # A named document the topic search did not reach (another book dominates the
            # topic): search inside it and add its best passages to the pool before reranking.
            seen = {hit.id for hit in candidates}
            for source in missing:
                try:
                    with timings.stage("search"):
                        extra = [hit for hit in search_in_source(topic, vector, source, limit=4) if hit.id not in seen]
                except Exception as exc:
                    logger.warning("Searching inside %s failed: %s", source, exc)
                    continue
                candidates.extend(extra)
                if extra:
                    named.append(source)
        try:
            rankings = self._rerank(topic, candidates, multipart.last_trace() or multipart.start_trace(), "whole")
        except Exception as exc:
            logger.warning("Reranker failed; returning RRF order: %s", exc)
            return diversify(candidates, k, named)
        ranked = []
        for item in rankings:
            hit = candidates[item.index]
            hit.rerank_score = item.score
            hit.retrieval_method = "hybrid_rrf_bge_rerank_diverse"
            ranked.append(hit)
        ranked = self._current_versions(ranked)
        if not top_k:
            if no_evidence(ranked, policy):
                return []
            # As many as the cutoffs keep, with room for each named document's best passage.
            k = min(k, max(len(select_hits(ranked, policy)), len(named), 2))
        return diversify(ranked, k, named)

    def _degraded_retrieve(
        self,
        query: str,
        vector: list[float] | None,
        limit: int,
    ) -> list[SearchHit]:
        dense_hits: list[SearchHit] = []
        sparse_hits: list[SearchHit] = []
        if vector is not None:
            try:
                dense_hits = self.store.search_dense(vector, limit=limit)
            except Exception as exc:
                logger.warning("Dense fallback failed: %s", exc)
        try:
            sparse_hits = self.store.search_sparse(query, limit=limit)
        except Exception as exc:
            logger.warning("BM25 fallback failed: %s", exc)

        if dense_hits and sparse_hits:
            by_id: dict[str, SearchHit] = {}
            scores: dict[str, float] = {}
            for ranking in (dense_hits, sparse_hits):
                for rank, hit in enumerate(ranking, start=1):
                    by_id.setdefault(hit.id, hit)
                    scores[hit.id] = scores.get(hit.id, 0.0) + 1.0 / (self.settings.rrf_k + rank)
            fused = sorted(by_id.values(), key=lambda hit: scores[hit.id], reverse=True)
            for hit in fused:
                hit.score = scores[hit.id]
                hit.retrieval_method = "fallback_rrf"
            return fused[:limit]
        if sparse_hits:
            for hit in sparse_hits:
                hit.retrieval_method = "bm25_degraded"
            return sparse_hits[:limit]
        if dense_hits:
            for hit in dense_hits:
                hit.retrieval_method = "dense_degraded"
            return dense_hits[:limit]
        return []
