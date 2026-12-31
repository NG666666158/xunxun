"""Answers drawing on several documents (rag_agent/multidoc_answer.py; Stage 1 simplified)."""

from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage

from rag_agent import multidoc_answer as md
from rag_agent.graph import create_agent_graph
from rag_agent.nodes import AgentNodes
from retrieval.types import SearchHit
from tests.test_answer_levers import LeverSettings
from tests.test_graph_integration import FakeLLM


# ---------------------------------------------------------------- dates
def test_temporal_questions():
    assert md.temporal_question("Did the report published on October 12, 2023 agree with the later one?")
    assert md.temporal_question("Was the Sporting News report before the Fortune article?")
    assert md.temporal_question("两份通知哪个先发布？")
    assert md.temporal_question("10月12日的报道说了什么？")
    assert not md.temporal_question("住宿费超标需要谁审批？")
    assert not md.temporal_question("Which company launched the phone?")


def test_date_text_and_dated_passages():
    assert md.date_text("2023-10-12T08:45:59+00:00") == "2023-10-12"
    assert md.date_text("2023/1/5") == "2023-01-05"
    assert md.date_text(1700000000.0)[:4] == "2023"
    assert md.date_text("") == "" and md.date_text("soon") == ""
    assert md.dated_text("正文", "2023-10-12") == "（文件日期：2023-10-12）\n正文"
    assert md.dated_text("正文", "") == "正文"


# ---------------------------------------------------------------- structured verdicts
def test_needs_verdict_detects_yesno_and_choice_and_skips_declined():
    assert md.needs_verdict("员工出差住宿费超标是否需要审批？")
    assert md.needs_verdict("首选是成都还是武汉？")
    assert md.needs_verdict("Does the report confirm the increase?")
    assert not md.needs_verdict("住宿费超标需要谁审批？")
    assert not md.needs_verdict("是否需要审批？", "当前知识库没有足够依据回答这个问题。")


def test_defaults_after_stage1(tmp_path):
    from config import Settings

    settings = Settings(_env_file=None, data_dir=tmp_path)
    assert settings.conclusion_line == "off" and settings.dated_evidence
    assert not hasattr(settings, "part_answer")
    assert not hasattr(settings, "citation_repair")
    assert not hasattr(settings, "survey_missing_files")


# ---------------------------------------------------------------- in the answer graph
class MultiDocSettings(LeverSettings):
    context_token_budget = 5000
    dated_evidence = False
    conclusion_line = "off"


PASSAGES = {
    "pa": ("a" * 32, "大会.docx", "黑龙江省在大会上发挥了桥梁作用，签约项目20个。"),
    "pb": ("b" * 32, "冰雪节.docx", "哈尔滨冰雪节今年吸引游客300万人次。"),
}


class TwoDocRetriever:
    def retrieve(self, query, mode="hybrid_rerank", **kwargs):
        return [
            SearchHit(
                id=f"c-{key}",
                score=0.9,
                text=text,
                doc_id=doc,
                parent_id=key,
                source=source,
                heading="",
                locator="p1",
                retrieval_method="hybrid_rrf_bge_rerank",
                rerank_score=0.9 - i * 0.1,
            )
            for i, (key, (doc, source, text)) in enumerate(PASSAGES.items())
        ]


class TwoDocParents:
    def get(self, parent_id):
        doc, source, text = PASSAGES[parent_id]
        return {"parent_id": parent_id, "doc_id": doc, "source": source, "locator": "p1", "text": text}


class ScriptedLLM(FakeLLM):
    def __init__(self, answer, verdict_json='{"status": "no"}'):
        super().__init__(grounded=True)
        self.answer, self.verdict_json, self.prompts = answer, verdict_json, []

    def invoke(self, messages):
        system = str(messages[0].content)
        user = "\n".join(str(message.content) for message in messages[1:])
        self.prompts.append((system, user))
        if system == md.VERDICT_SYSTEM_PROMPT:
            return AIMessage(content=self.verdict_json)
        if "基于用户知识库文档回答问题" in system:
            return AIMessage(content=self.answer)
        return super().invoke(messages)

    def answer_prompt(self):
        return next(user for system, user in self.prompts if "基于用户知识库文档回答问题" in system)


def ask(llm, settings, question, **graph_args):
    graph = create_agent_graph(
        llm=llm, retriever=TwoDocRetriever(), settings=settings, parent_store=TwoDocParents(), **graph_args
    )
    return graph.invoke({"messages": [HumanMessage(content=question)]}, config={"configurable": {"thread_id": "t"}})


QUESTION = "黑龙江省在大会上发挥了哪些作用，并且哈尔滨冰雪节吸引了多少游客？"
ANSWER_SHORT = "小问1：发挥了桥梁作用 [1]。\n小问2：300万人次 [2]。"


def test_switches_off_expands_short_citations_only():
    llm = ScriptedLLM(ANSWER_SHORT)
    result = ask(llm, MultiDocSettings(), QUESTION)
    prompt = llm.answer_prompt()
    assert "文件日期" not in prompt and md.CONCLUSION_GUIDANCE not in prompt
    assert "[来源：大会.docx｜位置：p1]" in result["answer"]
    assert "[来源：冰雪节.docx｜位置：p1]" in result["answer"]
    assert result["answer_steps"] == {"short_citations": 2}


def test_conclusion_prompt_mode_costs_zero_extra_calls():
    settings = MultiDocSettings()
    settings.conclusion_line = "prompt"
    llm = ScriptedLLM("否，冰雪节吸引游客300万人次 [2]。")
    result = ask(llm, settings, "哈尔滨冰雪节的游客是否超过500万人次？")
    assert md.CONCLUSION_GUIDANCE in llm.answer_prompt()
    assert not any(system == md.VERDICT_SYSTEM_PROMPT for system, _ in llm.prompts)
    assert "[来源：冰雪节.docx｜位置：p1]" in result["answer"]


def test_conclusion_check_mode_uses_structured_verdict():
    settings = MultiDocSettings()
    settings.conclusion_line = "check"
    llm = ScriptedLLM("冰雪节吸引游客300万人次 [2]。", verdict_json='{"status": "no"}')
    result = ask(llm, settings, "哈尔滨冰雪节的游客是否超过500万人次？")
    assert result["answer"].startswith("结论：否。\n冰雪节")
    assert result["answer_steps"]["conclusion"] == "asked"
    assert sum(system == md.VERDICT_SYSTEM_PROMPT for system, _ in llm.prompts) == 1

    llm_had = ScriptedLLM("否，冰雪节吸引游客300万人次 [2]。", verdict_json='{"status": "already_stated"}')
    result_had = ask(llm_had, settings, "哈尔滨冰雪节的游客是否超过500万人次？")
    assert result_had["answer_steps"]["conclusion"] == "had"


def test_dated_evidence_shows_the_file_date_on_time_questions_only():
    settings = MultiDocSettings()
    settings.dated_evidence = True
    dates = {"a" * 32: "2023-10-12T08:00:00+00:00", "b" * 32: "2023-12-06"}
    llm = ScriptedLLM("桥梁作用 [1]。")
    result = ask(
        llm,
        settings,
        "10月12日的大会报道说黑龙江省发挥了什么作用？",
        document_dates=lambda ids: {i: dates[i] for i in ids if i in dates},
    )
    prompt = llm.answer_prompt()
    assert "（文件日期：2023-10-12）\n黑龙江省" in prompt and "（文件日期：2023-12-06）" in prompt
    assert result["answer_steps"]["dated"] == 2
    check = next(user for system, user in llm.prompts if "事实一致性检查器" in system)
    assert "文件日期：2023-10-12" in check
    llm = ScriptedLLM("桥梁作用 [1]。")
    ask(llm, settings, "黑龙江省在大会上发挥了什么作用？", document_dates=lambda ids: {i: dates[i] for i in ids if i in dates})
    assert "文件日期" not in llm.answer_prompt()


def test_dated_evidence_uses_the_librarys_file_dates_in_the_app():
    nodes = AgentNodes(
        llm=None,
        retriever=None,
        settings=MultiDocSettings(),
        documents=SimpleNamespace(rows=lambda: [{"file_id": "a" * 32, "mtime": 1697068800.0}, {"file_id": "z", "mtime": 1.0}]),
    )
    dates = nodes._document_dates({"a" * 32})
    assert set(dates) == {"a" * 32} and dates["a" * 32].startswith("2023-10-1")
