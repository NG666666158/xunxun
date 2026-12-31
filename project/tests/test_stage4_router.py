"""Stage 4 unit tests: bge-m3 SemanticRouter, posterior CRAG sub_queries retry,
cleaned temporal.py (no Monday/tax hacks), and deleted question_parts.py switches."""

from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

from langchain_core.messages import HumanMessage

from config import Settings
from rag_agent.nodes import AgentNodes
from rag_agent.schemas import SearchRewrite
from rag_agent.semantic_router import ROUTE_PROTOTYPES, SemanticRouter
from retrieval import multipart
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.temporal import DocumentDates, answer_rules, check_rules, request_time
from retrieval.types import SearchHit
from services.model_clients import RerankItem


class KeywordEmbeddings:
    """Deterministic unit-vector mock separating chitchat / find_file / knowledge."""

    def __init__(self):
        self.calls = 0

    def _vec(self, text: str) -> list[float]:
        low = text.lower()
        if any(w in low for w in ("你好", "谢谢", "再见", "hello", "thanks", "goodbye", "做什么")):
            return [1.0, 0.0, 0.0, 0.0]
        if any(w in low for w in ("pdf", "excel", "word", "合同", "简历", "找一下", "列出", "find", "list", "files")):
            return [0.0, 1.0, 0.0, 0.0]
        if any(w in low for w in ("模糊", "ambiguous")):
            return [0.5, 0.5, 0.5, 0.5]
        return [0.0, 0.0, 1.0, 0.0]

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.calls += 1
        return self._vec(text)


def test_semantic_router_routes_multilingual_queries_and_caches_prototypes():
    emb = KeywordEmbeddings()
    router = SemanticRouter(emb, threshold=0.62, min_margin=0.05)

    d1 = router.route("你好，请问能帮什么忙")
    assert d1 is not None and d1.intent == "chitchat" and d1.score > 0.9
    d2 = router.route("Find all PDF contracts from last year")
    assert d2 is not None and d2.intent == "find_file" and d2.score > 0.9
    d3 = router.route("Explain the differences between the two mechanisms")
    assert d3 is not None and d3.intent == "knowledge" and d3.score > 0.9
    # Ambiguous query yields None so LLM QueryPlan decides.
    assert router.route("模糊一下 ambiguous") is None
    # Prototypes embedded only once + 4 single query calls.
    assert emb.calls == 5
    assert set(ROUTE_PROTOTYPES) == {"chitchat", "find_file", "knowledge"}


def test_semantic_router_degrades_safely_when_embeddings_fail():
    class Broken:
        def embed_queries(self, texts):
            raise RuntimeError("offline")

    router = SemanticRouter(Broken())
    assert router.route("hello") is None
    assert router.route("hello") is None  # memoized failure, no repeated retries


def test_crag_posterior_sub_queries_enrich_unified_retrieval():
    def mk_hit(cid: str, doc: str, text: str) -> SearchHit:
        return SearchHit(
            id=cid, score=0.5, text=text, doc_id=doc, parent_id=f"{doc}-p0",
            source=f"{doc}.txt", heading="", locator="p1", retrieval_method="test",
        )

    class SubStore:
        def __init__(self):
            self.queries = []

        def search_hybrid(self, query, vector, limit, doc_ids=None):
            self.queries.append(query)
            if "详情" in query:
                return [mk_hit("b1", "docB", "子问B的核心证据")]
            return [mk_hit("a1", "docA", "主问题A的核心证据")]

    class SubEmb:
        def embed_queries(self, texts):
            return [[1.0] for _ in texts]

        def embed_query(self, text):
            return [1.0]

    class SubRerank:
        def rerank(self, query, docs, top_n):
            return [RerankItem(index=i, score=0.8 - 0.1 * i) for i in range(len(docs))][:top_n]

    store = SubStore()
    cfg = Settings(_env_file=None, prefer_named_files=False)
    hits = HybridRetriever(store, SubEmb(), SubRerank(), cfg).retrieve(
        "主问题A怎么处理，以及子问B怎么配置", sub_queries=["子问B详情"]
    )
    assert {h.doc_id for h in hits} == {"docA", "docB"}
    assert "子问B详情" in store.queries
    assert multipart.last_trace().mode == "crag_subqueries"


def test_nodes_rewrite_search_propagates_crag_sub_queries():
    class StructuredLLM:
        def invoke(self, _messages):
            return SimpleNamespace(content='{"query": "改写主查询", "sub_queries": ["实体A背景", "实体B数据"]}')

    class RecordingRetriever:
        def __init__(self):
            self.calls = []

        def retrieve(self, query, **kwargs):
            self.calls.append((query, kwargs))
            return []

    retriever = RecordingRetriever()
    nodes = AgentNodes(StructuredLLM(), retriever, Settings(_env_file=None))
    rewritten = nodes.rewrite_search({"question": "原问题", "rewritten_query": "原问题"})
    assert rewritten["rewritten_query"] == "改写主查询"
    assert rewritten["sub_queries"] == ["实体A背景", "实体B数据"]

    nodes.retrieve({**rewritten, "answer_profile": "fact", "retrieval_attempts": 1})
    assert retriever.calls[0][0] == "改写主查询"
    assert retriever.calls[0][1]["sub_queries"] == ["实体A背景", "实体B数据"]


def test_temporal_has_no_monday_fallback_or_tax_hardcoding(tmp_path):
    now = datetime(2026, 11, 9, 12)  # Monday
    req = request_time("这周例会有什么重点", now)
    prev_week = {"file_id": "a" * 32, "name": "生产会议纪要_2026年11月06日.docx", "status": "indexed"}
    selected = DocumentDates(tmp_path).select(req, [prev_week], [])
    # No silent Monday->Sunday substitution.
    assert selected["doc_ids"] == []
    assert selected["fallback"] is False
    assert "周日" not in selected["note"]

    # Content-dated guidance is universal (no hardcoded tax-certificate text).
    content_req = request_time("星河科技今年发生了多少销售额", now)
    assert content_req["basis"] == "content"
    assert "缴纳" not in answer_rules(content_req)
    assert "凭证" not in check_rules(content_req, "星河科技今年发生了多少销售额")
    assert "实际发生日期" in answer_rules(content_req)

    # Generic "今日" rule still rejects compound brand names without a hardcoded brand list.
    assert not request_time("今日头条怎么打不开", datetime(2026, 11, 11))
    assert request_time("今日的会议纪要有什么重点", datetime(2026, 11, 11))["start"] == "2026-11-11"


def test_legacy_part_retrieval_switches_are_removed():
    removed = (
        "part_retrieval", "part_rerank", "part_search_top", "part_rerank_top",
        "part_min_score", "part_quota", "multipart_doc_first", "multipart_doc_floor",
        "bridge_terms", "bridge_top", "neighbor_parents",
    )
    for field in removed:
        assert field not in Settings.model_fields, f"Legacy switch still present: {field}"
