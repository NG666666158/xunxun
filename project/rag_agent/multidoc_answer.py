"""Multi-document answer helpers: dated evidence and structured verdict formatting.

Stage 1 removed overfitted English/Chinese regex verdict parsers (``_OPPOSITES``,
``_PAIRED_EN``, ``check_conclusion``, ``gives_verdict``) and post-hoc ``repair_citations``
in favor of the deterministic ``[1]`` short-ID citation protocol and Pydantic
``StructuredVerdict``.
"""

from __future__ import annotations

from datetime import datetime
import re
from typing import Any

from .answering import CITATION
from .schemas import StructuredVerdict

# ---------------------------------------------------------------- dates
_MONTHS_EN = (
    "january|february|march|april|may|june|july|august|september|october|november|december|"
    "jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec"
)
_TIME_EN = re.compile(
    rf"\b(?:before|after|earlier|later|prior to|subsequent(?:ly)?|published on|reported on|as of)\b|"
    rf"\b(?:{_MONTHS_EN})\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+(?:19|20)\d\d\b|\b(?:19|20)\d\d-\d\d-\d\d\b",
    re.I,
)
_TIME_ZH = re.compile(
    r"之前|之后|以前|以后|此前|此后|早于|晚于|先后|哪个先|谁先|最早|最晚|最先|最新|更早|更晚|随后|期间|"
    r"(?:19|20)\d\d年\d{1,2}月|\d{1,2}月\d{1,2}[日号]|什么时候|何时|哪一年|哪一天|日期"
)


def temporal_question(question: str) -> bool:
    """Does the question turn on when something was written or happened?"""
    text = question or ""
    return bool(_TIME_ZH.search(text) or _TIME_EN.search(text))


def date_text(value: Any) -> str:
    """"2023-10-12" from an epoch (a file's mtime) or an ISO date / datetime string."""
    if value in (None, ""):
        return ""
    if isinstance(value, (int, float)):
        try:
            return datetime.fromtimestamp(float(value)).strftime("%Y-%m-%d")
        except (OverflowError, OSError, ValueError):
            return ""
    match = re.match(r"\s*((?:19|20)\d\d)[-/.](\d{1,2})[-/.](\d{1,2})", str(value))
    return f"{match.group(1)}-{int(match.group(2)):02d}-{int(match.group(3)):02d}" if match else ""


def dated_text(text: str, date: str) -> str:
    """A passage as the answer and checks read it when its file date is shown."""
    return f"（文件日期：{date}）\n{text}" if date else text


# ---------------------------------------------------------------- structured verdicts
_YESNO_OR_CHOICE = re.compile(
    r"(?:是否|是不是|有没有|能不能|会不会|对不对|可不可以|能否|可否|有无|还是|吗\s*[？?]?\s*$)|"
    r"(?:^\s*(?:does|did|do|is|was|were|are|has|have|had|can|could|will|would|should)\b|\bor\b)",
    re.I,
)
_DECLINED = re.compile(r"当前知识库没有足够依据|资料里没有找到|资料里的内容不足以|没有足够(?:的)?依据")

CONCLUSION_GUIDANCE = (
    "如果问题是是非题或二选一题，请先在第一句直接给出明确结论（是/否/具体选项，证据不足则说明资料不足），再列出依据并标出证据编号 [1]。"
)
VERDICT_SYSTEM_PROMPT = (
    "判断一段回答是否已经对是非题或二选一题给出了明确结论。如果第一句已明确给出结论，输出 status='already_stated'；"
    "否则根据回答内容输出 status='yes'/'no'/'insufficient'，或二选一的 status='choice' 并填写 chosen。"
)
VERDICT_LINES = {"yes": "结论：是。", "no": "结论：否。", "insufficient": "结论：资料里的内容不足以判断。"}


def needs_verdict(question: str, answer: str = "") -> bool:
    """True when the question asks a yes/no or either-or verdict and the answer did not decline."""
    text = (question or "").strip()
    if not text or not _YESNO_OR_CHOICE.search(text):
        return False
    first_line = next((ln.strip() for ln in (answer or "").splitlines() if ln.strip()), "")
    return not (first_line and _DECLINED.search(first_line))


def verdict_prompt_input(question: str, answer: str) -> str:
    body = CITATION.sub("", answer or "").strip()
    return f"问题：{question}\n\n回答：\n{body[:1500]}"


def apply_verdict(answer: str, verdict: StructuredVerdict) -> tuple[str, str]:
    """Prepend a canonical verdict line when ``StructuredVerdict`` supplies a missing conclusion."""
    if verdict.status == "already_stated":
        return answer, "had"
    if verdict.status == "choice":
        chosen = verdict.chosen.strip().rstrip("。.")
        if not chosen:
            return answer, "unresolved"
        return f"结论：{chosen}。\n{answer}", "asked"
    line = VERDICT_LINES.get(verdict.status)
    if not line:
        return answer, "unresolved"
    return f"{line}\n{answer}", "asked"
