"""Pluggable multilingual NLI & evidence-sufficiency verifier (Stage 5).

Supports two complementary verification layers:
1. Optional local ONNX multilingual NLI model (when ``settings.nli_model_path`` points to a
   local directory containing ``model.onnx`` and ``tokenizer.json`` and ``onnxruntime`` +
   ``tokenizers`` are installed).
2. Bilingual structured sufficiency/entailment prompt helpers used by ``AgentNodes.fact_check``
   when no local ONNX NLI model is configured.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import math
from pathlib import Path
import re
from typing import Any, Literal, Sequence

logger = logging.getLogger(__name__)

_CJK_CHAR = re.compile(r"[\u3400-\u9fff]")

ZH_INSUFFICIENT_REFUSAL = "资料里没有找到能回答这个问题的内容。"
EN_INSUFFICIENT_REFUSAL = "There is insufficient information in the provided documents to answer this question."


@dataclass(frozen=True)
class NLIScore:
    entailment: float
    neutral: float
    contradiction: float
    label: Literal["entailment", "neutral", "contradiction"]


def is_cjk_dominant(text: str) -> bool:
    """True when text contains CJK characters (used to keep refusals in the user's language)."""
    return bool(_CJK_CHAR.search(text or ""))


def bilingual_refusal(question: str) -> str:
    """Concise, language-matched abstention reply."""
    return ZH_INSUFFICIENT_REFUSAL if is_cjk_dominant(question) else EN_INSUFFICIENT_REFUSAL


def format_sufficiency_input(question: str, evidence: str, body_label: str, body: str) -> str:
    """Build verifier input, prepending the user's question when available."""
    parts: list[str] = []
    if question and question.strip():
        parts.append(f"原问题：\n{question.strip()}")
    parts.append(f"证据：\n{evidence or '(无)'}")
    parts.append(f"{body_label}：\n{body}")
    return "\n\n".join(parts)


def _softmax(values: Sequence[float]) -> list[float]:
    if not values:
        return []
    peak = max(values)
    exps = [math.exp(v - peak) for v in values]
    total = sum(exps) or 1.0
    return [e / total for e in exps]


def _parse_label_map(config_path: Path) -> dict[str, int]:
    """Read id2label from HuggingFace config.json, defaulting to standard MNLI order."""
    default = {"contradiction": 0, "neutral": 1, "entailment": 2}
    if not config_path.is_file():
        return default
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
        id2label = data.get("id2label") or {}
        parsed: dict[str, int] = {}
        for idx_str, raw_label in id2label.items():
            label = str(raw_label).strip().lower()
            idx = int(idx_str)
            if "entail" in label:
                parsed["entailment"] = idx
            elif "contra" in label:
                parsed["contradiction"] = idx
            elif "neut" in label:
                parsed["neutral"] = idx
        if len(parsed) == 3:
            return parsed
    except (OSError, ValueError, TypeError) as exc:
        logger.warning("Failed to parse NLI config.json at %s: %s", config_path, exc)
    return default


class NLIVerifier:
    """Optional local ONNX multilingual NLI verifier with safe fallback when unavailable."""

    def __init__(
        self,
        model_path: str | Path = "",
        *,
        session: Any = None,
        tokenizer: Any = None,
        label_map: dict[str, int] | None = None,
        max_length: int = 512,
    ):
        self.model_path = Path(model_path) if model_path else None
        self._session = session
        self._tokenizer = tokenizer
        self._label_map = label_map or {"contradiction": 0, "neutral": 1, "entailment": 2}
        self._max_length = max_length
        self._load_attempted = session is not None and tokenizer is not None

    @property
    def available(self) -> bool:
        self._ensure_loaded()
        return self._session is not None and self._tokenizer is not None

    def _ensure_loaded(self) -> None:
        if self._load_attempted:
            return
        self._load_attempted = True
        if self.model_path is None:
            return
        onnx_file = self.model_path / "model.onnx" if self.model_path.is_dir() else self.model_path
        model_dir = onnx_file.parent
        tok_file = model_dir / "tokenizer.json"
        if not onnx_file.is_file() or not tok_file.is_file():
            logger.info("Local ONNX NLI model not found at %s; using structured LLM verifier.", self.model_path)
            return
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as exc:
            logger.info("Local ONNX NLI dependencies unavailable (%s); using structured LLM verifier.", exc)
            return
        try:
            self._tokenizer = Tokenizer.from_file(str(tok_file))
            if hasattr(self._tokenizer, "enable_truncation"):
                self._tokenizer.enable_truncation(max_length=self._max_length)
            self._session = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
            self._label_map = _parse_label_map(model_dir / "config.json")
        except Exception as exc:
            logger.warning("Failed to initialize ONNX NLI session from %s: %s", self.model_path, exc)
            self._session = None
            self._tokenizer = None

    def score(self, premise: str, hypothesis: str) -> NLIScore | None:
        """Score entailment/neutral/contradiction of ``hypothesis`` given ``premise``."""
        if not self.available or not premise.strip() or not hypothesis.strip():
            return None
        try:
            import numpy as np

            encoded = self._tokenizer.encode(premise, hypothesis)
            input_names = {inp.name for inp in self._session.get_inputs()}
            feeds: dict[str, Any] = {}
            if "input_ids" in input_names:
                feeds["input_ids"] = np.asarray([encoded.ids], dtype=np.int64)
            if "attention_mask" in input_names:
                feeds["attention_mask"] = np.asarray([encoded.attention_mask], dtype=np.int64)
            if "token_type_ids" in input_names:
                type_ids = getattr(encoded, "type_ids", None) or [0] * len(encoded.ids)
                feeds["token_type_ids"] = np.asarray([type_ids], dtype=np.int64)
            outputs = self._session.run(None, feeds)
            logits = [float(v) for v in outputs[0][0]]
            probs = _softmax(logits)
            ent = probs[self._label_map["entailment"]]
            neu = probs[self._label_map["neutral"]]
            con = probs[self._label_map["contradiction"]]
            best = max((("entailment", ent), ("neutral", neu), ("contradiction", con)), key=lambda item: item[1])[0]
            return NLIScore(entailment=round(ent, 4), neutral=round(neu, 4), contradiction=round(con, 4), label=best)
        except Exception as exc:
            logger.warning("ONNX NLI inference failed; falling back to LLM verifier: %s", exc)
            return None

    def verify_claims(
        self,
        claims: Sequence[tuple[str, Sequence[str]]],
        *,
        contradiction_threshold: float = 0.70,
    ) -> list[str]:
        """Return claims whose cited evidence strongly contradicts them."""
        if not self.available:
            return []
        unsupported: list[str] = []
        for claim, passages in claims:
            premise = "\n".join(p for p in passages if p).strip()
            if not premise:
                continue
            verdict = self.score(premise, claim)
            if verdict is not None and verdict.contradiction >= contradiction_threshold:
                unsupported.append(claim)
        return unsupported
