"""Survey questions, round three (updated for Stage 2: removed RELATED_TOPICS & place_names)."""

from config import Settings
from rag_agent.answering import classify_question, retrieval_limits
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.survey import survey_question
from retrieval.types import SearchHit
from services.model_clients import RerankItem


# ---------------------------------------------------------------- the detector without 一般 (survey_wide)
SURVEYS = [
    "哪些企业能申请创新补贴？", "创新项目补贴有多少？", "有什么补贴可以申请？", "什么企业能申请技术改造补贴？",
    "创业补贴什么时候申请？", "外贸企业有哪些补贴？", "哪些单位可以申报科技项目？", "技改项目最多补多少？",
]
FACTS = [
    "澜州青年创新项目最多能拿多少补贴？", "《临溪市众创空间备案及绩效考核办法》的补贴是多少？", "这个创新项目补贴有多少？",
    "文件里说的补贴多少钱？", "第三条规定的补贴标准是多少？", "P-039项目的补贴是多少？", "张伟的创业补贴批下来了吗？",
    "我们公司去年拿了多少补贴？", "什么是创新券？", "申报材料需要盖章吗？", "苹果手机多少钱？",
    "博士后科研资助工作指引里在站补贴多少？", "总部转岗申请免于人力资源经理追加审批的单笔金额上限是多少？",
]


def test_wide_survey_questions_need_the_switch():
    for question in SURVEYS:
        assert survey_question(question) is None, question
        assert survey_question(question, wide=True) is not None, question


def test_look_alike_fact_questions_stay_fact_questions():
    for question in FACTS:
        assert survey_question(question, wide=True) is None, question


def test_the_wide_ask():
    assert survey_question("什么企业能申请技术改造补贴？", wide=True).ask == "who"
    assert survey_question("创新项目补贴有多少？", wide=True).ask == "amount"
    assert survey_question("创业补贴什么时候申请？", wide=True).ask == "time"
    assert survey_question("有什么补贴可以申请？", wide=True).ask == ""
    assert classify_question("专利补贴能拿多少？", True, True) == "survey"
    assert classify_question("专利补贴能拿多少？", True, False) != "survey"


def test_round_three_defaults_without_hardcoded_topic_table():
    settings = Settings()
    assert settings.survey_wide
    assert not hasattr(settings, "survey_topic_related")
    assert not hasattr(settings, "wording_expansion")
    assert (settings.survey_file_candidates, settings.survey_topic_passages) == (24, 2)


# ---------------------------------------------------------------- doc-card semantic discovery (replaces RELATED_TOPICS)
GUIDE, TACKLE = "创新项目申请指南", "技术攻关项目实施细则"
PASSAGES = {
    "g1": (GUIDE, "支持强度：单个项目资助资金不超过6万元"),
    "t1": (TACKLE, "支持额度：单个项目最高500万元"),
}


def passage(key, score=0.1):
    doc, text = PASSAGES[key]
    return SearchHit(
        id=key, score=score, text=text, doc_id=doc, parent_id=f"{doc}-p0", source=f"{doc}.docx",
        heading="", locator="", retrieval_method="test",
    )


class CardBackedStore:
    def search_hybrid(self, query, vector, limit, doc_ids=None):
        if doc_ids:
            return [passage(key) for key in PASSAGES if PASSAGES[key][0] in doc_ids]
        return [passage("g1")]

    def search_doc_cards(self, query, vector=None, limit=12, doc_ids=None):
        # Semantic doc card matches everyday wording without hardcoded RELATED_TOPICS!
        return [{"doc_id": TACKLE, "score": 0.9, "text": "技术攻关 创新补贴"}]


class CardReranker:
    def __init__(self):
        self.sent = {}

    def rerank(self, query, documents, top_n):
        self.sent[query] = len(documents)
        scores = {"g1": 0.6, "t1": 0.55}
        keys = {text: key for key, (_, text) in PASSAGES.items()}
        return sorted(
            (RerankItem(index=i, score=scores.get(keys[text], 0.01)) for i, text in enumerate(documents)),
            key=lambda item: -item.score,
        )


class OneVector:
    def embed_query(self, text):
        return [1.0]

    def embed_queries(self, texts):
        return [[1.0] for _ in texts]


def test_semantic_doc_cards_bridge_related_files_without_hardcoded_table():
    settings = Settings(
        survey_file_first=True, survey_question_files=0, survey_excerpt_scoring=False,
        survey_answering_files=False, survey_excerpts=False, survey_file_candidates=6, survey_topic_passages=1,
    )
    reranker = CardReranker()
    hits = HybridRetriever(CardBackedStore(), OneVector(), reranker, settings).retrieve(
        "一般的创新项目申报能给多少补贴？", **retrieval_limits("survey")
    )
    assert {h.doc_id for h in hits} == {GUIDE, TACKLE}
    assert reranker.sent["创新"] == 2
