"""Unit tests for Stage 1 deterministic short-ID citation protocol and StructuredVerdict."""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage

from rag_agent.answering import cited_claims, evidence_for, expand_short_citations
from rag_agent import multidoc_answer as md
from rag_agent.graph import create_agent_graph
from rag_agent.schemas import StructuredVerdict
from retrieval.types import SearchHit
from tests.test_answer_levers import LeverSettings
from tests.test_graph_integration import FakeLLM

BLOCKS = [
    {"source": "2026年超长名称的合同与补充协议（终版）.docx", "locator": "page:2", "text": "甲方支付100万元。"},
    {"source": "tech_manual_v3.pdf", "locator": "page:7", "text": "Timeout is 30 seconds."},
    {"source": "fin_report_2025.xlsx", "locator": "sheet:Summary;rows:1-5", "text": "Revenue grew 18%."},
]


def test_expand_short_citations_single_and_grouped_and_fullwidth():
    text = "甲方支付100万元 [1]，超时为30秒 [2, 3]，复核见【证据 1】和[E2、3]。"
    expanded, count = expand_short_citations(text, BLOCKS)
    assert count == 4
    assert "[来源：2026年超长名称的合同与补充协议（终版）.docx｜位置：page:2]" in expanded
    assert "[来源：tech_manual_v3.pdf｜位置：page:7][来源：fin_report_2025.xlsx｜位置：sheet:Summary;rows:1-5]" in expanded
    claims = cited_claims(expanded)
    assert claims
    for _, refs in claims:
        indexes, ok = evidence_for(refs, BLOCKS)
        assert ok and indexes


def test_expand_short_citations_ignores_years_out_of_range_and_markdown_links():
    text = "在 [2025] 年发布，详见 [1](https://example.com) 以及无效索引 [99] 和 [0]，依据见 [2]。"
    expanded, count = expand_short_citations(text, BLOCKS)
    assert count == 1
    assert "[2025]" in expanded
    assert "[1](https://example.com)" in expanded
    assert "[99]" in expanded and "[0]" in expanded
    assert "[来源：tech_manual_v3.pdf｜位置：page:7]" in expanded


def test_expand_short_citations_deduplicates_within_one_bracket_and_keeps_legacy_markers():
    text = "已标旧格式 [来源：tech_manual_v3.pdf｜位置：page:7]，新格式重复 [1, 1]。"
    expanded, count = expand_short_citations(text, BLOCKS)
    assert count == 1
    assert expanded.count("2026年超长名称的合同与补充协议（终版）.docx") == 1
    assert "[来源：tech_manual_v3.pdf｜位置：page:7]" in expanded


def test_structured_verdict_formatting():
    assert md.apply_verdict("已有结论。", StructuredVerdict(status="already_stated")) == ("已有结论。", "had")
    assert md.apply_verdict("说明依据。", StructuredVerdict(status="yes")) == ("结论：是。\n说明依据。", "asked")
    assert md.apply_verdict("说明依据。", StructuredVerdict(status="no")) == ("结论：否。\n说明依据。", "asked")
    assert md.apply_verdict("说明依据。", StructuredVerdict(status="choice", chosen="武汉")) == ("结论：武汉。\n说明依据。", "asked")
    assert md.apply_verdict("说明依据。", StructuredVerdict(status="insufficient")) == (
        "结论：资料里的内容不足以判断。\n说明依据。",
        "asked",
    )


def test_short_id_protocol_end_to_end_in_graph():
    class Stage1Settings(LeverSettings):
        context_token_budget = 5000
        dated_evidence = False
        conclusion_line = "prompt"

    class OneRetriever:
        def retrieve(self, query, mode="hybrid_rerank", **kwargs):
            return [
                SearchHit(
                    id="c1",
                    score=0.95,
                    text="Timeout is 30 seconds.",
                    doc_id="d" * 32,
                    parent_id="p1",
                    source="long_manual_name_v3.pdf",
                    heading="",
                    locator="page:7",
                    retrieval_method="hybrid_rrf_bge_rerank",
                    rerank_score=0.95,
                )
            ]

    class OneParents:
        def get(self, parent_id):
            return {
                "parent_id": "p1",
                "doc_id": "d" * 32,
                "source": "long_manual_name_v3.pdf",
                "locator": "page:7",
                "text": "Timeout is 30 seconds.",
            }

    class ShortCiteLLM(FakeLLM):
        def __init__(self):
            super().__init__(grounded=True)
            self.seen_prompt = ""

        def invoke(self, messages):
            system = str(messages[0].content)
            if "基于用户知识库文档回答问题" in system:
                self.seen_prompt = "\n".join(str(m.content) for m in messages[1:])
                return AIMessage(content="The timeout is 30 seconds [1].")
            return super().invoke(messages)

    llm = ShortCiteLLM()
    graph = create_agent_graph(llm=llm, retriever=OneRetriever(), settings=Stage1Settings(), parent_store=OneParents())
    result = graph.invoke(
        {"messages": [HumanMessage(content="What is the timeout?")]},
        config={"configurable": {"thread_id": "s1"}},
    )
    assert "[证据 1｜来源：long_manual_name_v3.pdf｜位置：page:7]" in llm.seen_prompt
    assert "[来源：long_manual_name_v3.pdf｜位置：page:7]" in result["answer"]
    assert result["answer_steps"]["short_citations"] == 1
    assert result["grounded"] is True
