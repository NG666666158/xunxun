"""Stage 5 tests: slimmed guards, pluggable NLI/sufficiency verifier, and weak-model adapter."""

from __future__ import annotations

import json
from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage

from config import Settings
from rag_agent import guards
from rag_agent.nli_verifier import (
    EN_INSUFFICIENT_REFUSAL,
    ZH_INSUFFICIENT_REFUSAL,
    NLIVerifier,
    bilingual_refusal,
    format_sufficiency_input,
)
from rag_agent.nodes import AgentNodes
from rag_agent.prompts import CITATION_REMINDER
from rag_agent.schemas import FaithfulnessCheck
from rag_agent.weak_model_adapter import decorate_answer_prompt, is_weak_model


def test_obsolete_chinese_rule_subsystems_and_config_switches_deleted():
    for symbol in (
        "near_term_notes",
        "missing_anchors",
        "conflicting_values",
        "unanswered",
        "_dictionary_tags",
        "question_anchors",
    ):
        assert not hasattr(guards, symbol), f"guards.{symbol} should be deleted in Stage 5"

    fields = Settings.model_fields
    for removed in (
        "term_note",
        "anchor_note",
        "conflict_finder",
        "rejection_note",
        "rejection_refusal",
        "extract_first",
        "conflict_note",
        "subject_rule",
        "plain_refusal",
    ):
        assert removed not in fields, f"Settings.{removed} should be deleted in Stage 5"
    assert "nli_model_path" in fields
    assert "weak_model_mode" in fields


def test_rule_check_works_for_both_english_and_chinese():
    assert guards.rule_check(
        "The server uses RTX-4090 with 24GB VRAM [来源：spec.md｜位置：p1].",
        ["The server uses A100 with 80GB VRAM."],
    )
    assert guards.rule_check(
        "Revenue reached 125.5 million in 2024 [来源：q4.pdf｜位置：p2].",
        ["Revenue reached 125.50 million in 2024."],
    ) == []
    assert guards.rule_check(
        "产品保质期为十二个月 [来源：a｜位置：1]。",
        ["产品保质期为12个月。"],
    ) == []


def test_weak_model_adapter_isolates_small_models_from_30b_plus():
    assert is_weak_model("Qwen/Qwen3-8B", "auto") is True
    assert is_weak_model("meta-llama/Llama-3.1-7B-Instruct", "auto") is True
    assert is_weak_model("Qwen/Qwen3-30B-A3B-Instruct-2507", "auto") is False
    assert is_weak_model("DeepSeek-V3", "auto") is False
    assert is_weak_model("Qwen/Qwen3-30B-A3B-Instruct-2507", "on") is True
    assert is_weak_model("Qwen/Qwen3-8B", "off") is False

    base = "问题：\nQ\n\n证据：\nE\n\n篇幅要求：G"
    small_prompt = decorate_answer_prompt(base, model_name="Qwen/Qwen3-8B", citation_reminder=CITATION_REMINDER)
    large_prompt = decorate_answer_prompt(
        base, model_name="Qwen/Qwen3-30B-A3B-Instruct-2507", citation_reminder=CITATION_REMINDER
    )
    assert "引用要求：" in small_prompt
    assert "引用要求：" not in large_prompt


def test_bilingual_refusal_matches_question_language():
    assert bilingual_refusal("What was Acme Corp's 2024 revenue?") == EN_INSUFFICIENT_REFUSAL
    assert bilingual_refusal("2024年公司营收是多少？") == ZH_INSUFFICIENT_REFUSAL


def test_nli_verifier_graceful_fallback_and_mock_onnx_session(tmp_path):
    # Missing model directory degrades gracefully without crashing.
    missing = NLIVerifier(tmp_path / "does-not-exist")
    assert missing.available is False
    assert missing.score("premise", "hypothesis") is None
    assert missing.verify_claims([("claim", ["premise"])]) == []

    # Mock ONNX session + tokenizer exercises scoring and contradiction detection.
    class FakeTokenizer:
        def encode(self, premise, hypothesis):
            return SimpleNamespace(ids=[1, 2, 3], attention_mask=[1, 1, 1], type_ids=[0, 0, 1])

    class FakeSession:
        def get_inputs(self):
            return [SimpleNamespace(name="input_ids"), SimpleNamespace(name="attention_mask")]

        def run(self, _outputs, _feeds):
            # Logits strongly favoring index 0 (contradiction)
            return [[[5.0, 0.1, -2.0]]]

    verifier = NLIVerifier(session=FakeSession(), tokenizer=FakeTokenizer())
    assert verifier.available is True
    score = verifier.score("The study found no effect.", "The study proved a strong positive effect.")
    assert score is not None and score.label == "contradiction" and score.contradiction > 0.9
    flagged = verifier.verify_claims([("The study proved a strong positive effect.", ["The study found no effect."])])
    assert flagged == ["The study proved a strong positive effect."]


def test_fact_check_sufficiency_flags_off_topic_english_answer():
    assert FaithfulnessCheck(grounded=True).sufficient is True

    class InsufficientLLM:
        def __init__(self):
            self.seen_prompt = ""

        def invoke(self, messages):
            self.seen_prompt = str(messages[1].content)
            return AIMessage(
                content=json.dumps(
                    {
                        "grounded": True,
                        "sufficient": False,
                        "unsupported_claims": [],
                    }
                )
            )

    llm = InsufficientLLM()
    nodes = AgentNodes(llm, None, SimpleNamespace(answer_mode="strict", max_retrieval_attempts=2))
    state = {
        "question": "What was Acme Corp's 2024 net profit?",
        "answer": "Acme Corp was founded in 2010 [来源：profile.pdf｜位置：p1].",
        "context_docs": [{"source": "profile.pdf", "locator": "p1", "text": "Acme Corp was founded in 2010."}],
        "evidence": "[证据 1｜来源：profile.pdf｜位置：p1]\nAcme Corp was founded in 2010.",
    }
    res = nodes.fact_check(state)
    assert "What was Acme Corp's 2024 net profit?" in llm.seen_prompt
    assert res["grounded"] is False
    assert res["refused"] is True
    assert res["check_mode"] == "cited+insufficient"


def test_format_sufficiency_input_omits_question_header_when_empty():
    assert format_sufficiency_input("", "E1", "回答", "A1") == "证据：\nE1\n\n回答：\nA1"
    out = format_sufficiency_input("Why?", "E1", "回答", "A1")
    assert out.startswith("原问题：\nWhy?\n\n证据：\nE1")


def test_refuse_node_speaks_english_for_english_questions():
    nodes = AgentNodes(None, None, SimpleNamespace(relevance_threshold=0.2))
    res = nodes.refuse({"question": "What is the melting point of element X?", "documents": []})
    assert res["refused"] is True
    assert res["answer"] == EN_INSUFFICIENT_REFUSAL
