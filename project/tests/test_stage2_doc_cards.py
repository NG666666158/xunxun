"""Stage 2 unit tests: Doc-Card v4 semantic index (aliases/keywords/entities/key_questions)
and SQLite doc-level FTS5 + dense vector search replacing hardcoded domain dictionaries."""

from __future__ import annotations

import json
import sqlite3
from types import SimpleNamespace

import pytest

pytest.importorskip("sqlite_vec")
pytest.importorskip("jieba")

from retrieval.doc_cards import (  # noqa: E402
    CARD_PROMPT,
    CARD_VERSION,
    DocCardBuilder,
    card_search_text,
    file_card,
    parse_card,
)
from retrieval.embedded_store import EmbeddedStore  # noqa: E402
from retrieval.file_search import FileSearchService  # noqa: E402
from retrieval.types import ChunkRecord  # noqa: E402

DOC_A = "a" * 32
DOC_B = "b" * 32


class MiniSettings:
    milvus_collection = "stage2_unit"
    embedding_dimension = 4
    dense_top_k = 4
    sparse_top_k = 4
    fusion_top_k = 4
    rerank_top_k = 6
    candidate_auto_scale = False
    candidate_pool_max = 80
    rerank_min_keep = 2
    rerank_min_score = 0.05
    rerank_relative_score = 0.1
    rerank_per_document = 0
    rrf_k = 60
    doc_type_search = True
    doc_cards = True
    doc_card_owner = False

    def __init__(self, data_dir):
        self.data_dir = data_dir


def test_v4_card_schema_parsing_and_search_text():
    assert CARD_VERSION == 4
    prompt = CARD_PROMPT.format(name="资助细则.docx", text="单个项目资助资金不超过6万元")
    for field in ("别名", "关键词", "实体", "常见问题"):
        assert field in prompt

    raw = json.dumps(
        {
            "类型": "制度规范",
            "对象": "科研项目",
            "时间": "2026",
            "摘要": "规定科研项目资助额度与申报流程",
            "别名": ["项目补贴", "科研经费补助", "项目补贴"],  # deduped
            "关键词": ["资助资金", "支持强度", "立项评审"],
            "实体": ["市科技局", "青屿市"],
            "常见问题": ["科研项目能给多少补贴？", "资助资金上限是多少？"],
        },
        ensure_ascii=False,
    )
    parsed = parse_card(raw)
    assert parsed["doc_type"] == "制度规范"
    assert parsed["aliases"] == ["项目补贴", "科研经费补助"]
    assert parsed["keywords"] == ["资助资金", "支持强度", "立项评审"]
    assert parsed["entities"] == ["市科技局", "青屿市"]
    assert len(parsed["key_questions"]) == 2

    rendered = card_search_text("资助细则.docx", parsed)
    assert "资助细则" in rendered
    assert "项目补贴" in rendered
    assert "科研项目能给多少补贴？" in rendered

    shown = file_card("资助细则.docx", parsed)
    assert shown["aliases"] == ["项目补贴", "科研经费补助"]
    assert shown["key_questions"] == parsed["key_questions"]


def test_store_migrates_legacy_v3_doc_cards_table_non_destructively(tmp_path):
    db_path = tmp_path / "stage2_unit.sqlite3"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE doc_cards (
            doc_id TEXT PRIMARY KEY,
            doc_type TEXT NOT NULL,
            label TEXT NOT NULL,
            subject TEXT NOT NULL,
            period TEXT NOT NULL,
            summary TEXT NOT NULL,
            input_hash TEXT NOT NULL,
            version INTEGER NOT NULL,
            tokens INTEGER NOT NULL DEFAULT 0,
            model TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL DEFAULT ''
        );
        INSERT INTO doc_cards VALUES (
            'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa', '简历', '个人简历', '李明远', '2025', 'Agent开发简历',
            'legacyhash', 3, 500, 'm', '2026-01-01T00:00:00'
        );
        """
    )
    conn.commit()
    conn.close()

    store = EmbeddedStore(MiniSettings(tmp_path))
    try:
        store.ensure_collection()
        cards = store.doc_cards()
        assert DOC_A in cards
        assert cards[DOC_A]["doc_type"] == "简历"
        assert cards[DOC_A]["aliases"] == []
        assert cards[DOC_A]["keywords"] == []
    finally:
        store.close()


def test_doc_cards_hybrid_search_bridges_everyday_vocabulary(tmp_path):
    store = EmbeddedStore(MiniSettings(tmp_path))
    try:
        store.ensure_collection()
        # The document chunk uses formal terms ("资助资金", "支持强度"), NEVER "补贴".
        store.insert(
            [
                ChunkRecord("c1", DOC_A, f"{DOC_A}-p0", "研发资金细则.docx", "三、支持强度", "p1",
                            "单个项目资助资金不超过6万元。", [0.0, 1.0, 0.0, 0.0]),
                ChunkRecord("c2", DOC_B, f"{DOC_B}-p0", "报销说明.docx", "一、差旅", "p1",
                            "火车票按二等座标准报销。", [0.0, 0.0, 1.0, 0.0]),
            ]
        )
        # Semantic v4 doc card carries everyday aliases and questions ("项目补贴").
        card_a = {
            "doc_type": "制度规范",
            "label": "制度规范",
            "subject": "研发项目",
            "period": "2026",
            "summary": "规定研发项目资助额度",
            "aliases": ["项目补贴", "研发补贴"],
            "keywords": ["资助资金", "支持强度"],
            "entities": ["市科技局"],
            "key_questions": ["研发项目能领多少补贴？"],
            "input_hash": "ha",
            "version": CARD_VERSION,
        }
        card_b = {
            "doc_type": "制度规范",
            "label": "制度规范",
            "subject": "差旅报销",
            "period": "2026",
            "summary": "员工出差交通与住宿报销规则",
            "aliases": ["出差报销"],
            "keywords": ["火车票", "差旅费"],
            "entities": [],
            "key_questions": ["出差火车票怎么报销？"],
            "input_hash": "hb",
            "version": CARD_VERSION,
        }
        store.upsert_doc_card(DOC_A, card_a, vector=[0.0, 1.0, 0.0, 0.0])
        store.upsert_doc_card(DOC_B, card_b, vector=[0.0, 0.0, 1.0, 0.0])

        # FTS5 + dense vector hybrid search over doc_cards finds DOC_A via everyday word "补贴"
        hits = store.search_doc_cards("研发项目补贴额度", vector=[0.0, 0.9, 0.1, 0.0], limit=5)
        assert hits and hits[0]["doc_id"] == DOC_A
        # Scoped search respects doc_ids
        scoped = store.search_doc_cards("补贴", vector=[0.0, 1.0, 0.0, 0.0], limit=5, doc_ids={DOC_B})
        assert all(h["doc_id"] == DOC_B for h in scoped)

        # FileSearchService fuses search_doc_cards automatically
        class FakeEmb:
            def embed_query(self, text):
                return [0.0, 1.0, 0.0, 0.0] if "补贴" in text else [0.0, 0.0, 1.0, 0.0]

        class FakeRerank:
            def rerank(self, query, docs, top_n):
                return [SimpleNamespace(index=i, score=0.8 if "补贴" in d else 0.1) for i, d in enumerate(docs)][:top_n]

        svc = FileSearchService(store, FakeEmb(), FakeRerank(), registry=None, settings=MiniSettings(tmp_path))
        res = svc.search("找一下项目补贴资料")
        assert res["files"] and res["files"][0]["file_id"] == DOC_A

        # Lifecycle cleanup removes FTS5 and vector rows too
        store.delete_doc_card(DOC_A)
        assert all(h["doc_id"] != DOC_A for h in store.search_doc_cards("补贴", vector=[0.0, 1.0, 0.0, 0.0]))
    finally:
        store.close()


def test_doc_card_builder_embeds_and_indexes_v4_cards(tmp_path):
    store = EmbeddedStore(MiniSettings(tmp_path))
    store.ensure_collection()
    parsed = tmp_path / "parsed"
    parsed.mkdir()
    (parsed / f"{DOC_A}.json").write_text(
        json.dumps({"units": [{"text": "单个项目资助资金不超过6万元"}]}, ensure_ascii=False),
        encoding="utf-8",
    )

    class FakeChat:
        def invoke(self, messages):
            reply = json.dumps(
                {
                    "类型": "其他：业务指南",
                    "对象": "青年创新项目",
                    "时间": "2026",
                    "摘要": "青年创新资助额度说明",
                    "别名": ["创新补贴"],
                    "关键词": ["资助资金", "科研经费"],
                    "实体": ["青屿市"],
                    "常见问题": ["创新项目补贴有多少？"],
                },
                ensure_ascii=False,
            )
            return SimpleNamespace(content=reply, usage_metadata={"total_tokens": 700})

    class FakeEmb:
        def __init__(self):
            self.calls = []

        def embed_documents(self, texts):
            self.calls.append(list(texts))
            return [[0.0, 1.0, 0.0, 0.0] for _ in texts]

    emb = FakeEmb()
    cfg = SimpleNamespace(parsed_dir=parsed, llm_model="Qwen/Qwen3-8B", doc_card_chars=900)
    b = DocCardBuilder(
        store, cfg, chat_model=lambda: FakeChat(), files=lambda: {DOC_A: "青屿创新.docx"},
        interval=0.0, sleep=lambda _: None, embeddings=emb,
    )
    try:
        assert b.build(DOC_A) == "built"
        assert len(emb.calls) == 1 and "创新补贴" in emb.calls[0][0]
        stored = store.doc_cards()[DOC_A]
        assert stored["version"] == CARD_VERSION
        assert stored["aliases"] == ["创新补贴"]
        found = store.search_doc_cards("创新补贴", vector=[0.0, 1.0, 0.0, 0.0])
        assert found and found[0]["doc_id"] == DOC_A
    finally:
        store.close()
