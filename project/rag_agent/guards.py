"""Minimal deterministic guard checks that require no model call.

Stage 5 removed the overfitted Chinese-only heuristic subsystems (near-term matching,
jieba dictionary anchors, news-domain slot/value conflict finder, and Chinese-only
unanswered-gap regexes) in favor of the unified multilingual sufficiency/NLI verifier
(``nli_verifier.py`` + ``FaithfulnessCheck.sufficient``) and ``weak_model_adapter.py``.

Only the universal deterministic hard check ``rule_check`` remains: verifying that
multi-digit numbers, model/product codes, and quoted titles in the answer appear in the
provided evidence or question.
"""

from __future__ import annotations

import re

from .answering import CITATION, cited_claims

_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_YEAR = re.compile(r"(?:19|20)\d\d")
_MODEL_NAME = re.compile(
    r"(?<![A-Za-z0-9])[A-Za-z][A-Za-z\-]*\d[A-Za-z0-9\-.]*|"
    r"(?<![A-Za-z0-9])\d+[A-Za-z]{1,3}\d*(?![A-Za-z])"
)
_QUOTED = re.compile(r"《([^》]{2,30})》")
_CN_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
# Chinese numerals only before a unit ("十二个月", "二〇二三年"): "十分重要" is not a number.
_CN_NUMBER = re.compile(r"[零〇一二两三四五六七八九十百千]+(?=[年月日号个人名家次天岁倍项条位元万亿%％点])")


def _cn_value(text: str) -> str:
    if not any(ch in "十百千" for ch in text):
        return "".join(str(_CN_DIGITS[ch]) for ch in text)
    total = current = 0
    for ch in text:
        if ch in _CN_DIGITS:
            current = _CN_DIGITS[ch]
        else:
            total += (current or 1) * {"十": 10, "百": 100, "千": 1000}[ch]
            current = 0
    return str(total + current)


def _normalized(text: str) -> str:
    text = CITATION.sub("", text or "")
    text = text.translate({ord(f): ord(h) for f, h in zip("０１２３４５６７８９．", "0123456789.")})
    text = re.sub(r"(?<=\d)[,，](?=\d{3})", "", text)
    text = re.sub(r"\s+", "", text)
    return _CN_NUMBER.sub(lambda m: _cn_value(m.group(0)), text)


def _numbers(text: str) -> set[str]:
    """Numbers worth checking: two digits or more, or a decimal (excluding 4-digit years)."""
    out: set[str] = set()
    for number in _NUMBER.findall(text):
        stripped = number.rstrip("0").rstrip(".") if "." in number else number
        if _YEAR.fullmatch(number):
            continue
        if len(number) >= 2 or "." in number:
            out.add(stripped)
    return out


def _terms(claim: str) -> set[str]:
    raw = CITATION.sub("", claim)
    return {t.lower().strip(".-") for t in _MODEL_NAME.findall(raw)} | {q for q in _QUOTED.findall(raw)}


def rule_check(answer: str, passages: list[str], question: str = "") -> list[str]:
    """Statements of the answer with a number, model/ID code or 《title》 found in no passage.

    Language-agnostic and lenient: all passages and the question itself count as given,
    Chinese numerals and thousands separators are normalized, and only numbers of two
    digits or more (or decimals) are checked.
    """
    evidence = _normalized("\n".join([*passages, question])).lower()
    evidence_numbers = {n.rstrip("0").rstrip(".") if "." in n else n for n in _NUMBER.findall(evidence)}
    claims = [claim for claim, _ in cited_claims(answer)] or [
        line for line in (answer or "").splitlines() if line.strip()
    ]
    problems: list[str] = []
    for claim in claims:
        body = _normalized(claim)
        terms = sorted(t for t in _terms(claim) if _normalized(t).lower() not in evidence)
        missing = [
            n for n in sorted(_numbers(body)) if n not in evidence_numbers and not any(n in t for t in terms)
        ]
        missing += terms
        if missing:
            problems.append(f"证据里没有“{'、'.join(missing[:3])}”：{CITATION.sub('', claim).strip()[:80]}")
    return problems
