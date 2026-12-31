"""Deterministic local time constraints and document dates (no model calls).

Dates are read from the basename and explicit date fields near the start of saved
parsed text, never from parent directory names or implicit filesystem timestamps.
Stage 4 removed domain-specific hacks (Monday-thinks-it's-Sunday fallback, hardcoded
tax-certificate wording, and TV/app brand blocklists).
"""
from __future__ import annotations

from collections import OrderedDict
from datetime import datetime, timedelta
import json
from pathlib import Path, PureWindowsPath
import re
import threading

from .file_filters import find_file_cue, parse_query

DATE = re.compile(
    r"(?<!\d)((?:19|20)\d{2})[年./-](\d{1,2})[月./-](\d{1,2})日?(?!\d)|(?<!\d)((?:19|20)\d{2})(\d{2})(\d{2})(?!\d)"
)
FIELD = re.compile(
    r"(?:会议(?:日期|时间)|报告日期|发布日期|签订日期|签署日期|检测日期|统计日期|编制日期|出具日期|开具日期|填发日期|记录日期|(?<!\w)日期)\s*[:：|\s]*\s*("
    + DATE.pattern
    + r")"
)
# "今日" only acts as a relative date when standalone or followed by "的"/punctuation,
# avoiding brand-name compounds ("今日头条", "今日说法") without maintaining a brand list.
RELATIVE = re.compile(
    r"今天|今日(?=的|[，,。？?\s]|$)|昨天|昨日|前天|本周|这周|这个?星期|本星期|这个?礼拜|上上周|上一?周|上一?个?星期|上一?个?礼拜|"
    r"本月|这个月|当月|上一?个?月|上上个月|今年|去年|前年|本年度|"
    r"(?:最近|过去|近)\s*[\d一二两三四五六七八九十]+\s*(?:个)?(?:天|日|周|星期|月|年)"
)
TEXT = re.compile(r'"text"\s*:\s*"((?:[^"\\]|\\.){0,4000})')
DOCUMENT_SUBJECT = re.compile(r"文件|文档|资料|会议|例会|纪要|报告|证明|合同|记录|清单|通知")
YEAR = re.compile(r"(?<!\d)((?:19|20)\d{2})年(?:度)?(?!\d)")
ACHIEVEMENT = re.compile(r"(?:创|破|刷新)[^，。？！,.?!]{0,6}$")


def _subject(question: str, pos: int = 0) -> re.Match | None:
    """The first word naming a document, from ``pos`` on."""
    for match in DOCUMENT_SUBJECT.finditer(question, pos):
        if match[0] == "记录" and ACHIEVEMENT.search(question[: match.start()]):
            continue
        return match
    return None


def dates(text: str) -> set[str]:
    found = set()
    for match in DATE.finditer(text):
        parts = match.groups()[:3] if match[1] else match.groups()[3:]
        try:
            found.add(datetime(*map(int, parts)).date().isoformat())
        except ValueError:
            pass
    return found


def request_time(question: str, now: datetime) -> dict:
    """Extract deterministic time scope for explicit or relative date queries."""
    relatives = list(RELATIVE.finditer(question or ""))
    relative = relatives[0] if relatives else None
    phrases = {m[0] for m in relatives}
    if len(phrases) > 1 and len({parse_query(p, now).time_range for p in phrases}) > 1:
        return {}  # Comparisons need several periods, not one hard document scope.
    explicit = DATE.search(question or "")
    if not relative and not (explicit and question[explicit.end() :].lstrip().startswith("的")):
        return {}
    parsed = parse_query(question, now)
    if not parsed.time_range:
        return {}
    start, end = parsed.time_range
    anchor = relative or explicit
    subject = _subject(question, anchor.end())
    document_time = (
        parsed.time_field != "any"
        or find_file_cue(question) == "strong"
        or bool(subject)
        or bool(parsed.doc_type or parsed.file_types or _subject(question))
    )
    return {
        "phrase": parsed.time_phrase,
        "start": start.date().isoformat(),
        "end": end.date().isoformat(),
        "field": parsed.time_field,
        "basis": "document" if document_time else "content",
        "now": now.isoformat(),
        "keywords": parsed.name_keywords,
        "subject": subject[0].replace("例会", "会议") if subject else "",
        "explicit": relative is None or not any(m[0] in parsed.time_phrase for m in relatives),
    }


def answer_rules(request: dict) -> str:
    """Domain-agnostic temporal guidance added to the answer prompt."""
    rules = (
        f"\n问题要求的时间范围：{label(request['start'], request['end'])}。"
        f"{request.get('note', '')}使用实际日期，不要混淆不同时间段。"
    )
    if request.get("basis") != "content":
        return rules + "只回答上述限定时间内的资料。"
    return (
        rules
        + "按资料正文记载的事件实际发生日期核对；文档出具或发布日期不等于事件发生日期。"
        + "若所问时间范围内没有记载，明确说明所问时间没有依据，并给出资料中记载的实际日期。"
    )


def check_rules(request: dict, question: str = "") -> str:
    """Domain-agnostic temporal guidance for the fact checker."""
    if request.get("basis") != "content":
        return ""
    return (
        f"\n原问题：{question}。其中{request['phrase']}指{label(request['start'], request['end'])}。"
        "核对资料正文记载的事件实际发生日期，不把其他时间段的数值或事件当成所问时间段的结果。"
    )


def label(start: str, end: str) -> str:
    last = (datetime.fromisoformat(end) - timedelta(days=1)).date().isoformat()
    return start if start == last else f"{start} 至 {last}"


def in_range(value: str, start: str, end: str) -> bool:
    """A year-only document belongs to an encompassing year, never an invented day."""
    if len(value) == 4 and value.isdigit():
        return start <= value + "-01-01" and f"{int(value) + 1}-01-01" <= end
    return len(value) == 10 and start <= value < end


class DocumentDates:
    """Bounded date-only cache; changed parsed files/names invalidate their entries."""

    def __init__(self, parsed_dir: Path | None):
        self.directory = Path(parsed_dir) if parsed_dir else None
        self._cache = OrderedDict()
        self._lock = threading.Lock()

    def get(self, row: dict) -> str:
        doc_id = str(row["file_id"])
        name = PureWindowsPath(str(row.get("name") or "")).name
        revision = row.get("updated_at")
        key = (doc_id, name, revision, row.get("mtime"), row.get("size")) if revision else None
        if key:
            with self._lock:
                if key in self._cache:
                    self._cache.move_to_end(key)
                    return self._cache[key]
        path = (
            self.directory / f"{doc_id}.json"
            if self.directory and re.fullmatch(r"[0-9a-f]{24,64}", doc_id)
            else None
        )
        try:
            stat = path.stat() if path else None
        except OSError:
            stat = None
        key = key or (doc_id, name, stat.st_mtime_ns if stat else None, stat.st_size if stat else None)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        named = dates(name)
        explicit, compiled = set(), set()
        if stat:
            try:
                with path.open(encoding="utf-8") as handle:
                    prefix = handle.read(16384)
                text = "\n".join(
                    json.loads('"' + re.sub(r"\\u[0-9a-fA-F]{0,3}$", "", m[1]) + '"') for m in TEXT.finditer(prefix)
                )[:4000]
                for match in FIELD.finditer(text):
                    (compiled if match[0].startswith("编制日期") else explicit).update(dates(match[0]))
            except (OSError, ValueError):
                pass
        combined = named | explicit or compiled
        result = next(iter(combined)) if len(combined) == 1 else ""
        if not combined and not DATE.search(name):
            years = {m[1] for m in YEAR.finditer(name)}
            result = next(iter(years)) if len(years) == 1 else ""
        with self._lock:
            self._cache[key] = result
            while len(self._cache) > 50000:
                self._cache.popitem(last=False)
        return result

    @staticmethod
    def _usable(row: dict, allowed: set | None, include_named: bool) -> bool:
        if allowed is not None and row["file_id"] not in allowed:
            return False
        if row.get("status") in ("recycled", "deleted"):
            return False
        return include_named or not (row.get("content_mode") == "name" or row.get("status") == "named")

    def _by_content(self, request: dict, rows: list[dict], allowed: set | None, include_named: bool) -> dict:
        start, end = request["start"], request["end"]
        ids = sorted(str(row["file_id"]) for row in rows if self._usable(row, allowed, include_named))
        return {
            **request,
            "basis": "content",
            "dates": {},
            "doc_ids": ids,
            "fallback": False,
            "note": f"问题中的{request['phrase']}指 {label(start, end)}，以下按资料记载的实际发生日期核对。",
            "empty_message": "当前范围内没有可用于回答的资料。",
        }

    def select(self, request: dict, rows: list[dict], scope: list[str], include_named: bool = False) -> dict:
        start, end = request["start"], request["end"]
        known = {}
        allowed = set(scope) if scope else None
        if request.get("basis") == "content":
            return self._by_content(request, rows, allowed, include_named)
        for row in rows:
            if not self._usable(row, allowed, include_named):
                continue
            field = request["field"]
            if field in ("added", "modified"):
                value = row.get("created_at" if field == "added" else "mtime")
                try:
                    dt = (
                        datetime.fromtimestamp(value)
                        if isinstance(value, (int, float))
                        else datetime.fromisoformat(str(value)).astimezone()
                    )
                    date = dt.date().isoformat()
                except (ValueError, TypeError, OSError, OverflowError):
                    date = ""
            else:
                date = self.get(row)
            if date:
                known[str(row["file_id"])] = date
        selected = {key: value for key, value in known.items() if in_range(value, start, end)}
        note = f"按{request['phrase']}（{label(start, end)}）的资料回答。"
        if not selected and request.get("explicit"):
            return self._by_content(request, rows, allowed, include_named)
        return {
            **request,
            "start": start,
            "end": end,
            "dates": selected,
            "doc_ids": sorted(selected),
            "fallback": False,
            "note": note,
            "empty_message": (
                f"当前知识库中没有日期可确认为 {label(start, end)} 的资料，"
                "未用其他日期的资料代替。如果资料本身没有写明日期，请补充具体文件名或日期后再问。"
            ),
        }
