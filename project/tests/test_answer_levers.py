"""Answer verification, patience/backoff, rule check, and fact passage limits (Stage 5 slimmed)."""

from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage

from rag_agent.graph import create_agent_graph
from rag_agent.guards import rule_check
from rag_agent.nodes import AgentNodes
from rag_agent.prompts import ANSWER_PROMPT, FACT_CHECK_CITED_PROMPT, FACT_CHECK_PROMPT, answer_prompt, fact_check_prompt
from tests.test_graph_integration import FakeLLM, FakeParentStore, FakeRetriever, GraphSettings
from tests.test_model_failures import FailingLLM, rate_limit_error


# ---------------------------------------------------------------- rule check
def test_rule_check_flags_a_model_name_or_number_found_in_no_passage():
    problems = rule_check("KV Cache 在 A100 上性能最优 [来源：书.pdf｜位置：page:3]。", ["KV Cache 可以减少重复计算。"])
    assert len(problems) == 1 and "a100" in problems[0].lower()
    assert rule_check("发行规模为3.5亿元 [来源：a｜位置：b]。", ["发行规模为2.36亿元。"])


def test_rule_check_accepts_rewritten_numbers_and_ignores_words_that_look_like_numbers():
    assert rule_check("保质期为十二个月 [来源：规格书｜位置：table:3]。", ["保质期：未开封12个月"]) == []
    assert rule_check("这一点十分重要，规模为2,360万元 [来源：a｜位置：b]", ["规模为2360万元"]) == []
    # A statement citing the wrong passage is not an invented fact: all evidence counts.
    assert rule_check("规模为2.36亿元 [来源：a｜位置：1]", ["无关", "规模为2.36亿元"]) == []


def test_rule_check_takes_what_the_question_says_as_given():
    answer = "《踏冰逐梦》2022年的收视率为1.2% [来源：a｜位置：b]。"
    assert rule_check(answer, ["收视率为1.2%"])
    assert rule_check(answer, ["收视率为1.2%"], question="《踏冰逐梦》2022年的收视率是多少") == []


# ---------------------------------------------------------------- prompts
def test_prompts_are_unified_without_overfitted_switches():
    assert answer_prompt() == ANSWER_PROMPT
    assert fact_check_prompt(True) == FACT_CHECK_CITED_PROMPT
    assert fact_check_prompt(False) == FACT_CHECK_PROMPT


class LeverSettings(GraphSettings):
    answer_mode = "strict"
    fact_check_patience_seconds = 0.0
    rule_precheck = False
    fact_max_passages = 6
    fact_relative_score = 0.0


class RecordingLLM(FakeLLM):
    def __init__(self, answer=None):
        super().__init__(grounded=True)
        self.answer, self.prompts = answer, []

    def invoke(self, messages):
        self.prompts.append((str(messages[0].content), str(messages[-1].content)))
        if self.answer and "基于用户知识库文档回答问题" in str(messages[0].content):
            return AIMessage(content=self.answer)
        return super().invoke(messages)


def run(llm, settings, question="住宿费超标怎么办？", retriever=None):
    graph = create_agent_graph(llm=llm, retriever=retriever or FakeRetriever(), settings=settings,
                               parent_store=FakeParentStore())
    return graph.invoke({"messages": [HumanMessage(content=question)]}, config={"configurable": {"thread_id": "t"}})


def test_answer_call_uses_unified_answer_prompt():
    llm = RecordingLLM()
    run(llm, LeverSettings())
    answer_calls = [p for p in llm.prompts if "基于用户知识库文档回答问题" in p[0]]
    assert answer_calls[0][0] == ANSWER_PROMPT


# ---------------------------------------------------------------- waiting out rate limits
def test_backoff_with_patience_adds_up_to_the_patience():
    nodes = AgentNodes(None, None, LeverSettings())
    assert nodes._backoff(0) == [4.0, 8.0, 16.0]
    assert sum(nodes._backoff(75)) == 75 and max(nodes._backoff(75)) <= 20


def test_patient_fact_check_waits_instead_of_skipping(monkeypatch):
    monkeypatch.setattr(AgentNodes, "rate_limit_backoff", (0.0,))
    monkeypatch.setattr(AgentNodes, "patience_step", 0.001)
    settings = LeverSettings()
    settings.fact_check_patience_seconds = 0.005  # five more tries than the usual one
    llm = FailingLLM("事实一致性检查器", rate_limit_error, times=4)
    result = run(llm, settings)
    assert result["grounded"] is True and not result["check_skipped"]
    # Without patience the same failures skip the check.
    result = run(FailingLLM("事实一致性检查器", rate_limit_error, times=4), LeverSettings())
    assert result["check_skipped"] is True


def timeout_error():
    import httpx
    import openai

    return openai.APITimeoutError(request=httpx.Request("POST", "https://api.siliconflow.cn/v1/chat/completions"))


def test_patient_fact_check_also_retries_a_timed_out_request(monkeypatch):
    monkeypatch.setattr(AgentNodes, "rate_limit_backoff", (0.0,))
    monkeypatch.setattr(AgentNodes, "patience_step", 0.001)
    settings = LeverSettings()
    settings.fact_check_patience_seconds = 0.005
    result = run(FailingLLM("事实一致性检查器", timeout_error, times=2), settings)
    assert result["grounded"] is True and not result["check_skipped"]
    # Without patience a timeout is not retried here (the client retried it already).
    result = run(FailingLLM("事实一致性检查器", timeout_error, times=1), LeverSettings())
    assert result["check_skipped"] is True


def test_patience_gives_up_once_the_wall_time_is_used(monkeypatch):
    monkeypatch.setattr(AgentNodes, "rate_limit_backoff", (0.0,))
    monkeypatch.setattr(AgentNodes, "patience_step", 0.001)
    monkeypatch.setattr(AgentNodes, "patience_slack", -1.0)  # the cap is already passed
    settings = LeverSettings()
    settings.fact_check_patience_seconds = 0.005
    llm = FailingLLM("事实一致性检查器", timeout_error, times=99)
    result = run(llm, settings)
    assert result["check_mode"] == "rules"
    assert sum(call.startswith("你是事实一致性") for call in llm.calls) <= 2


class A100LLM(FailingLLM):
    def invoke(self, messages):
        if "基于用户知识库文档回答问题" in str(messages[0].content):
            return AIMessage(content="住宿费超标时需要在 A100 系统登记 [来源：差旅制度.docx，section:2]。")
        return super().invoke(messages)


def test_check_that_cannot_run_falls_back_to_the_rule_check(monkeypatch):
    monkeypatch.setattr(AgentNodes, "rate_limit_backoff", (0.0,))
    monkeypatch.setattr(AgentNodes, "patience_step", 0.001)
    settings = LeverSettings()
    settings.fact_check_patience_seconds = 0.002
    # A name in no passage: not shown unchecked; searched again, then refused.
    result = run(A100LLM("事实一致性检查器", rate_limit_error), settings)
    assert result["check_mode"] == "rules" and result["refused"] is True
    # Nothing the rules can catch: shown, marked as checked by the rules only.
    result = run(FailingLLM("事实一致性检查器", rate_limit_error), settings)
    assert result["check_skipped"] is True and result["check_mode"] == "rules"
    assert "部门负责人审批" in result["answer"]


def test_rule_precheck_fails_an_invented_name_without_a_model_call(monkeypatch):
    settings = LeverSettings()
    settings.rule_precheck = True
    llm = A100LLM("事实一致性检查器", rate_limit_error, times=0)
    result = run(llm, settings)
    assert result["check_mode"] == "rules" and result["refused"] is True
    assert not any("事实一致性" in call for call in llm.calls)


def test_planner_failure_searches_the_question_as_asked(monkeypatch):
    monkeypatch.setattr(AgentNodes, "rate_limit_backoff", (0.0,))
    llm = FailingLLM("查询规划器", rate_limit_error)
    plan = AgentNodes(llm, None)._plan("北方区考勤办法", "")
    assert plan.intent == "knowledge" and plan.rewritten_query == "北方区考勤办法"


# ---------------------------------------------------------------- fewer passages
class LimitRetriever:
    def __init__(self):
        self.kwargs = None

    def retrieve(self, query, mode, **kwargs):
        self.kwargs = kwargs
        return []


def test_fact_passage_limits_only_for_fact_questions():
    settings = SimpleNamespace(fact_max_passages=4, fact_relative_score=0.3)
    retriever = LimitRetriever()
    nodes = AgentNodes(None, retriever, settings)
    nodes.retrieve({"rewritten_query": "q", "answer_profile": "fact"})
    assert retriever.kwargs == {"max_keep": 4, "relative": 0.3}
    nodes.retrieve({"rewritten_query": "q", "answer_profile": "explain"})
    assert retriever.kwargs == {"max_keep": 10}
    # The defaults pass nothing new (the retrievers of older tests take no "relative").
    nodes = AgentNodes(None, retriever, SimpleNamespace(fact_max_passages=6, fact_relative_score=0.0))
    nodes.retrieve({"rewritten_query": "q", "answer_profile": "fact"})
    assert retriever.kwargs == {"max_keep": 6}


def test_relative_cutoff_reaches_the_selection_policy():
    from retrieval.hybrid_retriever import HybridRetriever

    settings = SimpleNamespace(rerank_top_k=12, rerank_min_score=0.1, rerank_relative_score=0.1, rerank_min_keep=3,
                               rerank_per_document=4, rerank_no_evidence_below=0.1)
    retriever = HybridRetriever(None, None, None, settings)
    assert retriever.policy(6).relative == 0.1
    assert retriever.policy(6, relative=0.3).relative == 0.3
