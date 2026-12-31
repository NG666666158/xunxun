"""Trimming unconfirmed lines from a multi-file survey answer.

Stage 1 removed ``repair_names`` (obsolete under the deterministic ``[1]`` short-ID
citation protocol) and ``missing_lines`` (policy-specific post-hoc text splicing).
"""

from __future__ import annotations

from difflib import SequenceMatcher
import re
from typing import Sequence

from .answering import CITATION, cited_claims

_ITEM = re.compile(r"^(\s*)(\d+)([.、．)）]\s*)")


def _similar(claim: str, flagged: str) -> bool:
    a, b = re.sub(r"\s+", "", claim), re.sub(r"\s+", "", flagged)
    if not a or not b:
        return False
    return a in b or b in a or SequenceMatcher(None, a, b).ratio() >= 0.6


def drop_lines(answer: str, flagged: Sequence[str]) -> tuple[str, int, int]:
    """``answer`` without the lines whose cited statements match ``flagged`` (the fact check's
    unsupported statements); the numbered items left are numbered again. Returns the answer,
    the statements dropped and the cited statements kept."""
    claims = [claim for claim, _ in cited_claims(answer)]
    bad = [claim for claim in claims if any(_similar(claim, text) for text in flagged)]
    if not bad:
        return answer, 0, len(claims)
    kept_lines: list[str] = []
    for line in (answer or "").split("\n"):
        if CITATION.search(line) and any(re.sub(r"\s+", "", claim)[:40] in re.sub(r"\s+", "", line) for claim in bad):
            continue
        kept_lines.append(line)
    number = 0
    out: list[str] = []
    for line in kept_lines:
        match = _ITEM.match(line)
        if match:
            number += 1
            line = f"{match.group(1)}{number}{match.group(3)}{line[match.end():]}"
        out.append(line)
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()
    return text, len(bad), len([claim for claim, _ in cited_claims(text)])
