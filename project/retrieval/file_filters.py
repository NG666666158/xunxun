"""Deterministic metadata filters for "find a file" questions (time, file type, folder).

Stage 4 slimmed this module down to deterministic calendar arithmetic, extension/path
extraction, and high-precision explicit file-lookup cues. Ambiguous phrasing is handled
by ``SemanticRouter`` (bge-m3 embeddings) and the unified LLM ``QueryPlan``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta
import re

from .doc_cards import detect_doc_type

# Label -> extensions. Order matters for display only.
FILE_TYPES: dict[str, tuple[str, ...]] = {
    "pdf": (".pdf",),
    "word": (".docx", ".doc"),
    "excel": (".xlsx", ".xls", ".csv"),
    "ppt": (".pptx", ".ppt"),
    "markdown": (".md", ".markdown"),
    "text": (".txt",),
    "image": (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"),
}

_TYPE_WORDS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?<![A-Za-z])pdf(?![A-Za-z])", re.I), "pdf"),
    (re.compile(r"(?<![A-Za-z])(?:word|docx?)(?![A-Za-z])(?:文档|文件)?", re.I), "word"),
    (re.compile(r"(?<![A-Za-z])(?:excel|xlsx?|csv)(?![A-Za-z])|电子表格|表格", re.I), "excel"),
    (re.compile(r"(?<![A-Za-z])pptx?(?![A-Za-z])|幻灯片|演示文稿", re.I), "ppt"),
    (re.compile(r"(?<![A-Za-z])(?:markdown|md)(?![A-Za-z])", re.I), "markdown"),
    (re.compile(r"(?<![A-Za-z])txt(?![A-Za-z])|纯文本|文本文件", re.I), "text"),
]

_IMAGE_WORDS = re.compile(r"图片|照片|截图")
_ADDED_WORDS = re.compile(
    r"(?<![增参附追外施叠])(?:新)?(?:加|放|导入|添加|收|存|丢|拖|上传|入库|新增)(?:进来|进去|进|入)?(?:了)?(?:的|(?=\s*(?:一共|总共|共)?(?:有)?\s*(?:多少|几)))"
)
_MODIFIED_WORDS = re.compile(
    r"(?:改|修改|更新|编辑)(?:过)?(?:了)?(?:的|(?=\s*(?:一共|总共|共)?(?:有)?\s*(?:多少|几)))"
)

_CN_DIGITS = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_NUM = r"(?:\d{1,3}|[一二两三四五六七八九十]{1,3}|几)"


def _number(text: str) -> int:
    if text.isdigit():
        return int(text)
    if text == "几":
        return 3
    if text == "十":
        return 10
    if "十" in text:
        head, _, tail = text.partition("十")
        return (_CN_DIGITS.get(head, 1) if head else 1) * 10 + (_CN_DIGITS.get(tail, 0) if tail else 0)
    return _CN_DIGITS.get(text, 1)


def _day(d: date) -> datetime:
    return datetime(d.year, d.month, d.day)


def _month_start(year: int, month: int) -> datetime:
    while month < 1:
        month += 12
        year -= 1
    while month > 12:
        month -= 12
        year += 1
    return datetime(year, month, 1)


def _month(year: int, month: int) -> tuple[datetime, datetime]:
    start = _month_start(year, month)
    return start, _month_start(start.year, start.month + 1)


def _unit_days(unit: str) -> int:
    return {"天": 1, "日": 1, "周": 7, "星期": 7, "礼拜": 7}.get(unit, 0)


def _time_rules():
    def today(m, now):
        return _day(now), _day(now) + timedelta(days=1)

    def days_ago(n):
        def resolve(m, now):
            start = _day(now) - timedelta(days=n)
            return start, start + timedelta(days=1)
        return resolve

    def recent(m, now):
        groups = m.groupdict()
        n = _number(groups["n"]) if groups.get("n") else 7
        unit = groups.get("u") or "天"
        end = _day(now) + timedelta(days=1)
        if unit in ("月", "个月"):
            start = _day(now) - timedelta(days=30 * n)
        elif unit == "年":
            start = _day(now) - timedelta(days=365 * n)
        else:
            start = _day(now) - timedelta(days=n * _unit_days(unit))
        return start, end

    def ago(m, now):
        n = _number(m.group("n"))
        unit = m.group("u")
        if unit in ("月", "个月"):
            return _month(now.year, now.month - n)
        if unit == "年":
            return datetime(now.year - n, 1, 1), datetime(now.year - n + 1, 1, 1)
        span = _unit_days(unit)
        if span == 1:
            start = _day(now) - timedelta(days=n)
            return start, start + timedelta(days=1)
        monday = _day(now) - timedelta(days=now.weekday()) - timedelta(days=7 * n)
        return monday, monday + timedelta(days=7)

    def week(offset):
        def resolve(m, now):
            monday = _day(now) - timedelta(days=now.weekday()) + timedelta(days=7 * offset)
            return monday, monday + timedelta(days=7)
        return resolve

    def month(offset):
        def resolve(m, now):
            return _month(now.year, now.month + offset)
        return resolve

    def year(offset):
        def resolve(m, now):
            return datetime(now.year + offset, 1, 1), datetime(now.year + offset + 1, 1, 1)
        return resolve

    def ymd(m, now):
        start = datetime(int(m.group("y")), int(m.group("m")), int(m.group("d")))
        return start, start + timedelta(days=1)

    def y(m, now):
        value = int(m.group("y"))
        return datetime(value, 1, 1), datetime(value + 1, 1, 1)

    def md(m, now):
        mon, d = _number(m.group("m")), int(m.group("d"))
        start = datetime(now.year, mon, d)
        if start > now:
            start = datetime(now.year - 1, mon, d)
        return start, start + timedelta(days=1)

    def mo(m, now):
        mon = _number(m.group("m"))
        if not 1 <= mon <= 12:
            raise ValueError("month out of range")
        start, end = _month(now.year, mon)
        if start > now:
            start, end = _month(now.year - 1, mon)
        return start, end

    unit = r"(?P<u>天|日|周|星期|礼拜|个月|月|年)"
    return [
        (re.compile(r"(?P<y>\d{4})\s*[年\-/.]\s*(?P<m>\d{1,2})\s*[月\-/.]\s*(?P<d>\d{1,2})\s*[日号]?"), ymd),
        (re.compile(r"(?P<y>\d{4})\s*(?:年\s*(?P<m>\d{1,2})\s*月份?|[\-/.](?P<m2>\d{1,2})(?!\d))"),
         lambda m, now: _month(int(m.group("y")), int(m.group("m") or m.group("m2")))),
        (re.compile(r"(?P<y>\d{4})\s*年(?:份|度)?"), y),
        (re.compile(r"(?P<m>\d{1,2}|[一二三四五六七八九十]{1,2})\s*月\s*(?P<d>\d{1,2})\s*[日号]"), md),
        (re.compile(r"(?<![\d上下本这个])(?P<m>1[0-2]|0?[1-9]|十[一二]?|[一二三四五六七八九])\s*月份?(?![\d])"), mo),
        (re.compile(r"(?:最近|近|过去)\s*(?P<n>" + _NUM + r")?\s*(?:个)?" + unit + r"(?:内|以来|里)?"), recent),
        (re.compile(r"(?P<n>" + _NUM + r")\s*(?:个)?" + unit + r"(?:以)?前"), ago),
        (re.compile(r"最近|近期|新近"), recent),
        (re.compile(r"今天|今日"), today),
        (re.compile(r"昨天|昨日"), days_ago(1)),
        (re.compile(r"前天"), days_ago(2)),
        (re.compile(r"本周|这周|这个?星期|这个?礼拜|本星期"), week(0)),
        (re.compile(r"上上周|上上个?星期"), week(-2)),
        (re.compile(r"上一?周|上一?个?星期|上一?个?礼拜"), week(-1)),
        (re.compile(r"本月|这个月|当月"), month(0)),
        (re.compile(r"上上个?月"), month(-2)),
        (re.compile(r"上一?个?月"), month(-1)),
        (re.compile(r"今年|本年度?"), year(0)),
        (re.compile(r"去年|上一年"), year(-1)),
        (re.compile(r"前年"), year(-2)),
    ]


_TIME_RULES = _time_rules()
_TIME_HINT = re.compile(r"[年月周天号日]|星期|礼拜|最近|近期|今|昨|前天")
RECENT_ALONE = re.compile(r"最近|近期|新近")
_NEWEST = re.compile(r"最新")


def resolve_time(phrase: str, now: datetime | None = None) -> tuple[datetime, datetime] | None:
    """Local ``[start, end)`` for a Chinese time phrase, or None when it isn't recognized."""
    now = now or datetime.now()
    for pattern, resolver in _TIME_RULES:
        match = pattern.search(phrase or "")
        if match:
            try:
                return resolver(match, now)
            except ValueError:
                return None
    return None


@dataclass
class FileFilters:
    time_range: tuple[datetime, datetime] | None = None
    time_phrase: str = ""
    time_field: str = "any"  # added | modified | any
    file_types: list[str] = field(default_factory=list)
    folder: str = ""
    name_keywords: list[str] = field(default_factory=list)
    topic: str = ""
    unrecognized: list[str] = field(default_factory=list)
    doc_type: str = ""
    doc_type_word: str = ""
    mine: bool = False
    newest_first: bool = False

    @property
    def type_rest(self) -> str:
        """The topic without the type word: '' when the question names nothing but the type."""
        if not self.doc_type:
            return self.topic.strip()
        rest = self.topic
        if self.doc_type_word:
            at = rest.lower().rfind(self.doc_type_word.lower())
            if at >= 0:
                rest = rest[:at] + " " + rest[at + len(self.doc_type_word) :]
        rest = _MINE.sub(" ", rest)
        return " ".join(part.strip(_EDGE_PARTICLES) for part in rest.split() if part.strip(_EDGE_PARTICLES))

    @property
    def extensions(self) -> list[str]:
        return [ext for label in self.file_types for ext in FILE_TYPES.get(label, ())]

    @property
    def has_metadata(self) -> bool:
        return bool(self.time_range or self.file_types or self.folder)

    def to_dict(self) -> dict:
        data = asdict(self)
        if self.time_range:
            start, end = self.time_range
            data["time_range"] = [start.date().isoformat(), (end - timedelta(days=1)).date().isoformat()]
        return data


# Compact, high-precision deterministic file-lookup cues (ambiguous queries go to SemanticRouter / QueryPlan).
_DOC_NOUN = r"(?:文件(?!夹)|文档|资料|材料|书|报告|论文|表格|PDF|pdf|Word|word|Excel|excel|PPT|ppt|简历|合同|发票|纪要|手册|照片|图片|截图)"
_FILE_NOUN = r"(?:文件(?!夹)|文档|资料|材料|表格|幻灯片|演示文稿|纯文本|图片|照片|截图|(?<![A-Za-z])(?:pdf|word|excel|pptx?|docx?|xlsx?|csv|markdown|md|txt)(?![A-Za-z]))"
_STRONG_CUE = re.compile(
    r"(?:帮我找|找一下|查找|搜索)(?:一下|出|到)?[^，,。？?；;]{0,20}" + _DOC_NOUN + r"|"
    r"帮我找|找一下|"
    r"哪(?:份|个文件|篇|本|几份|几个文件)|"
    r"(?:哪些|什么)(?:文件|文档|资料|报告|论文|表格)|"
    r"有(?:哪些|什么|没有|无)[^，,。？?；;]{0,20}(?:文件|文档|资料|报告|论文|表格|规范|制度|手册|办法|合同|简历|pdf|word|excel|ppt)|"
    + _DOC_NOUN + r"\s*(?:存放|放|存)?在哪(?:里|儿)?(?:呢|啊|呀|吗|啦)?\s*[?？!！。.~]*\s*$|"
    r"(?:讲|介绍|关于|有关|讨论|涉及)[^，,。？?；;]{1,24}的(?:那)?(?:本|份|篇|个)?" + _DOC_NOUN + r"|"
    r"那(?:份|本|篇|个|几份)[^，,。？?；;]{0,12}" + _DOC_NOUN + r"|"
    r"\b(?:find|list|locate|search)\s+(?:all\s+|the\s+|my\s+)?(?:pdf|word|excel|ppt|markdown|text|files?|documents?|reports?|contracts?|resumes?)\b",
    re.I,
)
_INVENTORY = re.compile(
    r"(?:多少|几)(?:个|份|篇|张|本|件)?\s*(?:[^，,。？?；;的]{0,24}的\s*)?" + _FILE_NOUN + r"|"
    + _FILE_NOUN + r"\s*(?:现在|目前|当前|一共|总共|总计|合计|共|都|还)*(?:有)?\s*(?:多少|几)(?:个|份|篇|张|本|件)?(?=\s*(?:[?？。!！,，]|$))|"
    + _FILE_NOUN + r"\s*的?(?:总数|数量|个数)|"
    r"(?:所有|全部)的?\s*" + _FILE_NOUN + r"|"
    r"(?:列出|列一下|列举|罗列)[^，,。？?；;]{0,12}" + _FILE_NOUN,
    re.I,
)
_POINTING = re.compile(r"这份|这个(?![月星礼])|这些|这篇|这本|那份|那个|那些|那篇|那本|该|此")
_COUNT_WORDS = re.compile(
    r"(?:(?:我的|我们的|这个|当前|整个)?(?:知识库|资料库|文件库))?\s*(?:现在|目前|当前|一共|总共|总计|合计|共|都|还)*(?:有)?\s*(?:多少|几)(?:个|份|篇|张|本|件)?"
    r"|(?:我的|我们的|这个|当前|整个)?(?:知识库|资料库|文件库)|总数|数量|个数|"
    r"现在|目前|当前|一共|总共|总计|合计|共有|都有|所有|全部|列出来|列出|列一下|列举|罗列|统计|清点|是多少|"
    r"(?<![A-Za-z])(?:给我)?看看"
)
_LIBRARY_PLACE = re.compile(r"(?:我的|我们的|这个|当前|整个)?(?:知识库|资料库|文件库)(?:里面|里头|里边|里|中|内)")
_REQUIRED_DOCUMENTS = re.compile(
    r"(?:需要|要|须|需|必须|提交|准备|提供|携带|带上?|递交|上交|出具|填写|填)\s*(?:哪些|什么|啥|哪几[份种样个])"
    r"(?:文件|文档|资料|材料|证件|证明|手续|表格?)"
)

QUESTION_WORDS = re.compile(r"什么|怎么|怎样|如何|为什么|为何|是否|吗|呢|多少|几个|区别|原理|步骤|流程|作用|意思|[?？]")
_WEAK_CUE = re.compile(
    r"文件|文档|资料|材料|在哪(?:里|儿)?\s*[?？!！。.~]*\s*$|(?<![A-Za-z])(?:pdf|word|excel|ppt|docx|xlsx|md|markdown|txt)(?![A-Za-z])",
    re.I,
)
HISTORY_REFERENCE = re.compile(r"它|刚才|上面|前面那|上一个(?!月|星期|礼拜)|上一份|这份|该文件|这个文件|第[一二三四五六七八九十\d]+个")


def is_inventory(question: str) -> bool:
    """Is this about how many files the library holds, or which ones, rather than their content?"""
    return bool(_INVENTORY.search(question or "")) and not (
        HISTORY_REFERENCE.search(question or "") or _POINTING.search(question or "")
    )


def find_file_cue(question: str) -> str | None:
    """"strong": clear deterministic file lookup; "weak": ambiguous (SemanticRouter/planner decides); None: content."""
    cleaned = _REQUIRED_DOCUMENTS.sub("，", question or "")
    if _STRONG_CUE.search(cleaned):
        return "strong"
    parsed = parse_query(cleaned)
    if is_inventory(cleaned) and not parsed.topic:
        return "strong"
    if parsed.time_field == "added" and parsed.time_range is not None:
        return "strong"
    if parsed.doc_type and not parsed.type_rest and (
        parsed.mine or parsed.newest_first or parsed.has_metadata or parsed.time_field == "added"
    ):
        return "strong"
    if (parsed.doc_type and not parsed.type_rest) or _WEAK_CUE.search(cleaned):
        return "weak"
    return None


_FOLDER_EXPLICIT = re.compile(r"(?:文件夹|目录|folder|in)\s*[:：]\s*(?P<f>\S+)", re.I)
_WIN_PATH = re.compile(r"[A-Za-z]:\\[^\s，,。？?]*")
_FOLDER_WORD = re.compile(r"(?:文件夹|目录)(?:里面|里头|里边|下面|里|中|下|内)?")
_FOLDER_STOP = set("在进到从的里中和与把将放加了")

_FILLERS = re.compile(
    r"帮我|请|麻烦|给我|我想|我要|想要|"
    r"查找|搜索|搜一下|找一下|找找|找到|找出|找|搜|"
    r"有没有|是否有|有哪些|有什么|有关于|有几[份个篇张本]|有多少[份个篇张本]?|^\s*(?:还|都)?有(?=[^，,。？?]{1,12}吗)|"
    r"^\s*把|(?<=[我忙你请烦])把|列(?:一下|出来|出|个清单)|列举|罗列|看看|看一下|查看|所有|全部|最新|"
    r"那几份|那几个|那份|这份|那个|这个|那篇|那本|哪份|哪个|哪篇|哪本|哪些|什么|"
    r"在哪里|在哪儿|在哪|放在哪|放哪|位置|路径|打开|一下|"
    r"关于|有关|相关的?|讲的是|讲到|讲了|讲解|讲|提到|介绍|涉及|主题是|内容是|写的|"
    r"之前|上次|以前|曾经|"
    r"文件夹|目录|文件|文档|资料|材料|东西|书籍|(?<![报请议明划决定诉解务证子])书|格式|版本|"
    r"[?？!！。，,、：:；;（）()\"“”'‘’《》]"
)
_EDGE_PARTICLES = "的了吗呢吧啊是我那些个份篇本里中和与及或也都 "
_MINE = re.compile(r"我(?:自己|本人)?的|本人的?")


def parse_query(text: str, now: datetime | None = None) -> FileFilters:
    """Extract deterministic time, type, folder, and remaining topic/name keywords."""
    now = now or datetime.now()
    filters = FileFilters()
    rest = _LIBRARY_PLACE.sub(" ", text or "")
    inventory = is_inventory(rest)
    filters.mine = bool(_MINE.search(rest))
    newest = bool(_NEWEST.search(rest))

    if _ADDED_WORDS.search(rest):
        filters.time_field = "added"
    elif _MODIFIED_WORDS.search(rest):
        filters.time_field = "modified"
    rest = _MODIFIED_WORDS.sub(" ", _ADDED_WORDS.sub(" ", rest))

    for pattern, resolver in _TIME_RULES:
        match = pattern.search(rest)
        if not match:
            continue
        try:
            filters.time_range = resolver(match, now)
            filters.time_phrase = match.group(0).strip()
        except ValueError:
            filters.unrecognized.append(match.group(0))
        rest = rest[: match.start()] + " " + rest[match.end() :]
        break

    for pattern, label in _TYPE_WORDS:
        if pattern.search(rest):
            if label not in filters.file_types:
                filters.file_types.append(label)
            rest = pattern.sub(" ", rest)
    if inventory and _IMAGE_WORDS.search(rest):
        filters.file_types.append("image")
        rest = _IMAGE_WORDS.sub(" ", rest)

    match = _FOLDER_EXPLICIT.search(rest) or _WIN_PATH.search(rest)
    if match:
        filters.folder = match.group("f") if "f" in match.re.groupindex else match.group(0)
        rest = rest[: match.start()] + " " + rest[match.end() :]
    else:
        word = _FOLDER_WORD.search(rest)
        if word:
            start = word.start()
            while start > 0 and rest[start - 1] not in _FOLDER_STOP and re.match(r"[\w\-.一-鿿]", rest[start - 1]):
                start -= 1
            name = rest[start : word.start()].strip()
            if name:
                filters.folder = name
                rest = rest[:start] + " " + rest[word.end() :]

    if inventory:
        rest = _COUNT_WORDS.sub(" ", rest)
    rest = _FILLERS.sub(" ", rest)
    segments: list[str] = []
    for chunk in re.split(r"的", rest):
        latin: list[str] = []
        for part in chunk.split():
            part = part.strip(_EDGE_PARTICLES)
            if not part:
                continue
            if re.fullmatch(r"[!-~]+", part):
                latin.append(part)
                continue
            if latin:
                segments.append(" ".join(latin))
                latin = []
            if len(part) >= 2:
                segments.append(part)
        if latin:
            segments.append(" ".join(latin))
    filters.name_keywords = segments
    filters.topic = " ".join(segments)
    if not inventory:
        filters.doc_type, filters.doc_type_word = detect_doc_type(segments)
        latest = newest or bool(RECENT_ALONE.fullmatch(filters.time_phrase))
        filters.newest_first = latest and bool(filters.doc_type) and not filters.type_rest
    return filters


def merge_planner_filter(rules: FileFilters, planned: dict | None, now: datetime | None = None) -> FileFilters:
    """Rules win for deterministic dates/types; the planner fills in the rest."""
    if not planned:
        return rules
    merged = FileFilters(**{**asdict(rules), "time_range": rules.time_range})
    phrase = str(planned.get("time_phrase") or "").strip()
    if merged.time_range is None and phrase:
        resolved = resolve_time(phrase, now)
        if resolved:
            merged.time_range, merged.time_phrase = resolved, phrase
        elif _TIME_HINT.search(phrase):
            merged.unrecognized.append(phrase)
    if merged.time_field == "any" and planned.get("time_field") in ("added", "modified"):
        merged.time_field = planned["time_field"]
    for label in planned.get("file_types") or []:
        label = str(label).lower()
        label = {"docx": "word", "doc": "word", "xlsx": "excel", "xls": "excel", "md": "markdown", "txt": "text",
                 "pptx": "ppt"}.get(label, label)
        if label in FILE_TYPES and label not in merged.file_types:
            merged.file_types.append(label)
    if not merged.folder and planned.get("folder"):
        merged.folder = str(planned["folder"]).strip()
    topic = str(planned.get("topic") or "").strip()
    if topic:
        merged.topic = topic
        if not merged.doc_type:
            merged.doc_type, merged.doc_type_word = detect_doc_type([topic])
    for word in planned.get("name_keywords") or []:
        word = str(word).strip()
        if word and word not in merged.name_keywords:
            merged.name_keywords.append(word)
    return merged


def compact(text: str) -> str:
    return re.sub(r"[^0-9a-z一-鿿]", "", (text or "").lower())


def name_match(keywords: list[str], name: str) -> float:
    """How well the keywords match a file name, in [0, 1] (bigram overlap, length weighted)."""
    stem = compact(name.rsplit(".", 1)[0])
    if not stem:
        return 0.0
    total = matched = 0.0
    for keyword in keywords:
        key = compact(keyword)
        if len(key) < 2:
            continue
        if key in stem:
            overlap = 1.0
        else:
            grams = {key[i : i + 2] for i in range(len(key) - 1)}
            overlap = sum(gram in stem for gram in grams) / len(grams)
        total += len(key)
        matched += len(key) * overlap
    score = matched / total if total else 0.0
    return score if score >= 0.4 else 0.0
