"""Stage 3 unit tests: unified MMR document-decay selector, adaptive cutoff,
generic 2-stage doc-card -> chunk retrieval, and complete removal of survey switches."""

from __future__ import annotations

from config import Settings
from retrieval import multipart
from retrieval.hybrid_retriever import HybridRetriever, diversify
from retrieval.selection import PartsPolicy, SelectionPolicy, select_diverse, select_hits, select_parts
from retrieval.types import SearchHit
from services.model_clients import RerankItem


def hit(cid: str, doc: str, score: float, text: str = "") -> SearchHit:
    return SearchHit(
        id=cid,
        score=score,
        text=text or f"passage {cid} from {doc}",
        doc_id=doc,
        parent_id=f"{doc}-p0",
        source=f"{doc}.pdf",
        heading="",
        locator="p1",
        retrieval_method="hybrid_rrf_bge_rerank",
        rerank_score=score,
    )


def test_mmr_doc_decay_spreads_across_documents_without_survey_rules():
    # Doc A has 4 high chunks, while Docs B, C, D each have 1 solid chunk.
    ranked = [
        hit("a1", "docA", 0.85),
        hit("a2", "docA", 0.78),
        hit("a3", "docA", 0.72),
        hit("a4", "docA", 0.68),
        hit("b1", "docB", 0.60),
        hit("c1", "docC", 0.52),
        hit("d1", "docD", 0.45),
    ]
    # With doc_decay=0.7 and max_keep=5: A1 (0.85), B1 (0.60 > 0.78*0.7=0.546),
    # A2 (0.546), C1 (0.52 > 0.72*0.49=0.353), D1 (0.45 > 0.353) -> all 4 docs covered!
    policy = SelectionPolicy(
        min_score=0.05, relative=0.08, min_keep=3, max_keep=5, per_document=4, no_evidence_below=0.1, doc_decay=0.7
    )
    kept = select_hits(ranked, policy)
    assert {h.doc_id for h in kept} == {"docA", "docB", "docC", "docD"}
    assert [h.id for h in kept] == ["a1", "a2", "b1", "c1", "d1"]  # final order sorted by raw rerank score


def test_mmr_doc_decay_preserves_deep_single_document_recall():
    # Single dominant doc A (0.95, 0.90, 0.85) vs noisy doc B (0.12).
    ranked = [
        hit("a1", "docA", 0.95),
        hit("a2", "docA", 0.90),
        hit("a3", "docA", 0.85),
        hit("b1", "docB", 0.12),
    ]
    policy = SelectionPolicy(
        min_score=0.05, relative=0.08, min_keep=3, max_keep=3, per_document=4, no_evidence_below=0.1, doc_decay=0.7
    )
    kept = select_hits(ranked, policy)
    # 0.85 * 0.49 = 0.4165 >> 0.12, so all 3 deep passages from docA are kept.
    assert [h.id for h in kept] == ["a1", "a2", "a3"]


def test_unified_selector_respects_no_evidence_and_reserved_passages():
    low = [hit("a1", "docA", 0.06), hit("b1", "docB", 0.04)]
    policy = SelectionPolicy(
        min_score=0.05, relative=0.08, min_keep=3, max_keep=6, per_document=2, no_evidence_below=0.1, doc_decay=0.7
    )
    assert select_hits(low, policy) == []

    ranked = [hit("a1", "docA", 0.90), hit("a2", "docA", 0.80), hit("b1", "docB", 0.30)]
    extra = hit("c1", "docC", 0.50)
    kept = select_parts(ranked, policy, PartsPolicy(part_quota=1), [[extra]])
    assert "c1" in {h.id for h in kept}


def test_select_diverse_and_diversify_preserve_named_sources():
    ranked = [
        hit("a1", "docA", 0.92),
        hit("a2", "docA", 0.88),
        hit("a3", "docA", 0.85),
        hit("b1", "docB", 0.60),
        hit("c1", "docC", 0.25),
    ]
    kept = diversify(ranked, k=3, named=["docC.pdf"])
    assert len(kept) == 3
    assert "docC" in {h.doc_id for h in kept}
    assert "docA" in {h.doc_id for h in kept}
    assert select_diverse(ranked, k=3, named=["docC.pdf"]) == kept


def test_generic_two_stage_doc_card_chunk_enrichment_in_retriever():
    class CardStore:
        def search_hybrid(self, query, vector, limit, doc_ids=None):
            if doc_ids == {"doc_card_only"}:
                return [hit("c_card", "doc_card_only", 0.0, "单个项目资助资金不超过6万元")]
            return [hit("c1", "doc_plain", 0.0, "普通背景说明")]

        def search_doc_cards(self, query, vector=None, limit=6, doc_ids=None):
            return [{"doc_id": "doc_card_only", "score": 0.95}]

    class Emb:
        def embed_query(self, text):
            return [1.0]

        def embed_queries(self, texts):
            return [[1.0] for _ in texts]

    class Rerank:
        def rerank(self, query, docs, top_n):
            scores = [0.92 if "资助资金" in d else 0.25 for d in docs]
            return sorted((RerankItem(index=i, score=s) for i, s in enumerate(scores)), key=lambda x: -x.score)[:top_n]

    cfg = Settings(_env_file=None, prefer_named_files=False, part_retrieval="off")
    kept = HybridRetriever(CardStore(), Emb(), Rerank(), cfg).retrieve("项目补贴标准是多少", max_keep=6)
    assert kept and kept[0].doc_id == "doc_card_only"
    assert multipart.last_trace().doc_card_hits == 1


def test_survey_switches_are_removed_from_settings():
    cfg = Settings(_env_file=None)
    assert cfg.rerank_doc_decay == 0.7
    assert cfg.rerank_min_score == 0.05
    assert cfg.rerank_relative_score == 0.08
    assert cfg.rerank_no_evidence_below == 0.1
    assert cfg.fact_max_passages == 8
    for field in Settings.model_fields:
        assert not field.startswith("survey_"), f"Unexpected lingering survey switch: {field}"
