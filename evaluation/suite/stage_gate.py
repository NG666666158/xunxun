"""Stage 0 anti-whack-a-mole ("反水多加面") gate checker and rule-complexity auditor.

Enforces the four mechanical refactoring invariants across Stage 0 -> Stage 5:
1. **No-Stacking Complexity Budget**: effective rule LOC, compiled regex count, and
   retrieval/rule config switches must monotonically decrease across Stages 1..5.
2. **Known-Bench Tolerance Band**: existing benchmarks may dip up to ``known_tolerance``
   (default 3.0% absolute) when overfitted rules are removed, provided OOD holds or rises.
3. **OOD Blind Referee**: OOD aggregate must not regress (> 0.5% drop fails).
4. **Dual-Model Crutch Detector (8B vs 30B)**: flags a ``CRUTCH_WARNING`` whenever a change
   lifts 8B while degrading 30B by > 1.0% (must be isolated into ``weak_model_adapter``).

Usage:
  python -I evaluation/suite/stage_gate.py audit
  python -I evaluation/suite/stage_gate.py freeze --out evaluation/suite_v1/results/stage0_baseline.json
  python -I evaluation/suite/stage_gate.py check --baseline stage0_baseline.json --candidate stage1.json --stage 1
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I leaves the script's folder out

import common  # noqa: E402
from common import RESULTS, ROOT, WORK  # noqa: E402

RULE_MODULES: tuple[str, ...] = (
    "project/rag_agent/guards.py",
    "project/rag_agent/multidoc_answer.py",
    "project/rag_agent/survey_answer.py",
    "project/retrieval/wording.py",
    "project/retrieval/survey.py",
    "project/retrieval/question_parts.py",
    "project/retrieval/file_filters.py",
    "project/retrieval/temporal.py",
)

_RE_COMPILE = re.compile(r"\bre\.compile\s*\(")


def _count_effective_loc(source: str) -> int:
    """Non-blank, non-comment code lines (approximate, excludes pure docstring lines)."""
    lines = source.splitlines()
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return sum(1 for ln in lines if ln.strip() and not ln.strip().startswith("#"))
    doc_lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant):
                val = node.body[0].value
                if isinstance(val.value, str) and hasattr(val, "lineno") and hasattr(val, "end_lineno"):
                    doc_lines.update(range(val.lineno, (val.end_lineno or val.lineno) + 1))
    count = 0
    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or idx in doc_lines:
            continue
        count += 1
    return count


def _count_config_fields(config_path: Path) -> int:
    if not config_path.is_file():
        return 0
    tree = ast.parse(config_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Settings":
            return sum(1 for stmt in node.body if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name))
    return 0


def audit_complexity(repo_root: Path | None = None, modules: Sequence[str] = RULE_MODULES) -> dict[str, Any]:
    """Measure current heuristic rule surface area (effective LOC, regexes, config switches)."""
    root = repo_root or ROOT
    per_module: dict[str, dict[str, int]] = {}
    total_loc = 0
    total_regex = 0
    existing_modules = 0
    for rel in modules:
        path = root / rel
        if not path.is_file():
            per_module[rel] = {"exists": 0, "effective_loc": 0, "re_compile": 0}
            continue
        existing_modules += 1
        text = path.read_text(encoding="utf-8")
        loc = _count_effective_loc(text)
        regexes = len(_RE_COMPILE.findall(text))
        per_module[rel] = {"exists": 1, "effective_loc": loc, "re_compile": regexes}
        total_loc += loc
        total_regex += regexes

    return {
        "rule_modules_present": existing_modules,
        "total_rule_loc": total_loc,
        "total_re_compile": total_regex,
        "settings_field_count": _count_config_fields(root / "project" / "config.py"),
        "retrieval_fields_count": len(common.RETRIEVAL_FIELDS),
        "per_module": per_module,
    }


def _load_ood_manifests(work_root: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in ("ood_cmedqa", "ood_ecom", "ood_ragbench", "ood_musique", "ood_scifact"):
        path = work_root / name / "prepared" / "PREPARED.json"
        if path.is_file():
            m = json.loads(path.read_text(encoding="utf-8"))
            out[name] = {
                "questions": m["questions"],
                "answerable": m["answerable"],
                "unanswerable": m["unanswerable"],
                "corpus_docs": m["corpus_docs"],
                "questions_sha256": m["questions_sha256"],
                "corpus_sha256": m["corpus_sha256"],
            }
    e2e_manifest = work_root / "ood_blind" / "E2E_MANIFEST.json"
    if e2e_manifest.is_file():
        m = json.loads(e2e_manifest.read_text(encoding="utf-8"))
        out["ood_e2e_slice"] = {
            "total_questions": m["total_questions"],
            "slice_sha256": m["slice_sha256"],
            "by_dataset": m["by_dataset"],
        }
    return out


def build_snapshot(
    stage: int,
    *,
    known_retrieval: dict[str, float] | None = None,
    ood_retrieval: dict[str, float] | None = None,
    e2e_8b: dict[str, float] | None = None,
    e2e_30b: dict[str, float] | None = None,
    e2e_8b_by_dataset: dict[str, float] | None = None,
    e2e_30b_by_dataset: dict[str, float] | None = None,
    repo_root: Path | None = None,
    work_root: Path | None = None,
) -> dict[str, Any]:
    root = repo_root or ROOT
    wroot = work_root or WORK
    snap: dict[str, Any] = {
        "stage": stage,
        "recorded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git": common.git_state() if repo_root is None else {},
        "complexity": audit_complexity(root),
        "ood_manifests": _load_ood_manifests(wroot),
        "known_retrieval": known_retrieval or {},
        "ood_retrieval": ood_retrieval or {},
        "e2e_8b": e2e_8b or {},
        "e2e_30b": e2e_30b or {},
    }
    if e2e_8b_by_dataset:
        snap["e2e_8b_by_dataset"] = e2e_8b_by_dataset
    if e2e_30b_by_dataset:
        snap["e2e_30b_by_dataset"] = e2e_30b_by_dataset
    return snap


def extract_e2e_metrics(summary: dict[str, Any]) -> tuple[dict[str, float], dict[str, float]]:
    """Extract micro-averaged global E2E gate metrics and per-dataset diagnostics."""
    overall = summary.get("overall") or {}
    micro: dict[str, float] = {}
    for key in ("answer_f1", "refusal_f1", "citation_valid_rate", "false_refusal_rate"):
        if overall.get(key) is not None:
            micro[key] = round(float(overall[key]), 4)
    by_ds: dict[str, float] = {}
    for ds, m in (summary.get("by_dataset") or {}).items():
        score = m.get("answer_f1") if m.get("answer_f1") is not None else m.get("refusal_f1")
        if score is not None:
            by_ds[ds] = round(float(score), 4)
    return micro, by_ds


def _mean_score(metrics: dict[str, float]) -> float | None:
    vals = [float(v) for v in metrics.values() if v is not None]
    return sum(vals) / len(vals) if vals else None


def _e2e_composite(metrics: dict[str, float]) -> float | None:
    """Weighted micro-averaged E2E composite (0.45 answer_f1 + 0.45 refusal_f1 + 0.10 citation_valid).

    Falls back to plain mean when given legacy per-dataset metric dicts.
    """
    if not metrics:
        return None
    if "answer_f1" in metrics or "refusal_f1" in metrics:
        parts = [
            (0.45, metrics.get("answer_f1")),
            (0.45, metrics.get("refusal_f1")),
            (0.10, metrics.get("citation_valid_rate")),
        ]
        weighted = [(w, float(v)) for w, v in parts if v is not None]
        if not weighted:
            return None
        total_w = sum(w for w, _ in weighted)
        return sum(w * v for w, v in weighted) / total_w
    return _mean_score(metrics)


def check_gate(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    stage: int,
    known_tolerance: float = 0.03,
    ood_floor_delta: float = -0.005,
    crutch_drop: float = 0.01,
) -> dict[str, Any]:
    """Evaluate a candidate stage snapshot against Stage 0 baseline using the four iron rules."""
    failures: list[str] = []
    warnings: list[str] = []
    notes: list[str] = []

    # 1. OOD manifest immutability check (prevents silent holdout drift)
    base_ood = baseline.get("ood_manifests") or {}
    cand_ood = candidate.get("ood_manifests") or {}
    for key, info in base_ood.items():
        if key in cand_ood:
            for sha_field in ("questions_sha256", "corpus_sha256", "slice_sha256"):
                if sha_field in info and cand_ood[key].get(sha_field) != info[sha_field]:
                    failures.append(f"OOD checksum drift on {key}.{sha_field}: blind split was modified")

    # 2. No-Stacking Complexity Budget (Stages 1..5 must shrink or hold complexity, never grow)
    bc = baseline.get("complexity") or {}
    cc = candidate.get("complexity") or {}
    loc_delta = int(cc.get("total_rule_loc", 0)) - int(bc.get("total_rule_loc", 0))
    regex_delta = int(cc.get("total_re_compile", 0)) - int(bc.get("total_re_compile", 0))
    switch_delta = int(cc.get("settings_field_count", 0)) - int(bc.get("settings_field_count", 0))
    if stage >= 1:
        if loc_delta > 0:
            failures.append(f"No-stacking violated: total_rule_loc increased by +{loc_delta} (must be <= 0)")
        if switch_delta > 0:
            failures.append(f"No-stacking violated: Settings fields increased by +{switch_delta} (must be <= 0)")
        if regex_delta > 0:
            warnings.append(f"Regex count increased by +{regex_delta}; verify no new heuristic patching")
    notes.append(f"Complexity delta: rule_loc={loc_delta:+d}, re_compile={regex_delta:+d}, settings_fields={switch_delta:+d}")

    # 3. Known-Bench Tolerance Band & OOD Blind Referee
    for layer in ("retrieval",):
        b_known = baseline.get(f"known_{layer}") or {}
        c_known = candidate.get(f"known_{layer}") or {}
        for ds, bval in b_known.items():
            if ds not in c_known:
                continue
            delta = float(c_known[ds]) - float(bval)
            if delta < -known_tolerance:
                failures.append(f"Known {layer} regression on {ds}: {delta:+.4f} exceeds -{known_tolerance:.3f} band")
            elif delta < 0:
                notes.append(f"Known {layer} minor dip on {ds}: {delta:+.4f} (within -{known_tolerance:.3f} de-overfitting band)")

        b_ood_m = baseline.get(f"ood_{layer}") or {}
        c_ood_m = candidate.get(f"ood_{layer}") or {}
        b_mean, c_mean = _mean_score(b_ood_m), _mean_score(c_ood_m)
        if b_mean is not None and c_mean is not None:
            ood_delta = c_mean - b_mean
            notes.append(f"OOD {layer} aggregate delta: {ood_delta:+.4f} ({b_mean:.4f} -> {c_mean:.4f})")
            if ood_delta < ood_floor_delta:
                failures.append(f"OOD {layer} regression: aggregate {ood_delta:+.4f} < {ood_floor_delta:+.4f}")

    # 4. Dual-Model Crutch Detector (8B vs 30B on OOD E2E micro-averaged composite)
    b8_dict, c8_dict = baseline.get("e2e_8b") or {}, candidate.get("e2e_8b") or {}
    b30_dict, c30_dict = baseline.get("e2e_30b") or {}, candidate.get("e2e_30b") or {}
    b8, c8 = _e2e_composite(b8_dict), _e2e_composite(c8_dict)
    b30, c30 = _e2e_composite(b30_dict), _e2e_composite(c30_dict)
    d8: float | None = None
    d30: float | None = None
    if b8 is not None and c8 is not None:
        d8 = c8 - b8
        notes.append(f"OOD E2E 8B delta: {d8:+.4f} ({b8:.4f} -> {c8:.4f})")
        if d8 < ood_floor_delta:
            failures.append(f"OOD E2E 8B regression: {d8:+.4f} < {ood_floor_delta:+.4f}")
    if b30 is not None and c30 is not None:
        d30 = c30 - b30
        notes.append(f"OOD E2E 30B delta: {d30:+.4f} ({b30:.4f} -> {c30:.4f})")
        if d30 < ood_floor_delta:
            failures.append(f"OOD E2E 30B regression: {d30:+.4f} < {ood_floor_delta:+.4f}")
    if d8 is not None and d30 is not None and d8 > 0 and d30 < -crutch_drop:
        warnings.append(
            f"CRUTCH_WARNING: 8B improved ({d8:+.4f}) while 30B degraded ({d30:+.4f}); "
            "isolate this change in weak_model_adapter instead of core pipeline"
        )
    for label, b_dict, c_dict in (("8B", b8_dict, c8_dict), ("30B", b30_dict, c30_dict)):
        bc_rate = b_dict.get("citation_valid_rate")
        cc_rate = c_dict.get("citation_valid_rate")
        if bc_rate is not None and cc_rate is not None:
            if float(cc_rate) < 0.95 or (float(cc_rate) - float(bc_rate)) < -0.03:
                failures.append(
                    f"OOD E2E {label} citation_valid_rate degraded: {float(bc_rate):.4f} -> {float(cc_rate):.4f}"
                )

    verdict = "FAIL" if failures else ("WARN" if warnings else "PASS")
    return {
        "verdict": verdict,
        "stage": stage,
        "complexity_delta": {"rule_loc": loc_delta, "re_compile": regex_delta, "settings_fields": switch_delta},
        "failures": failures,
        "warnings": warnings,
        "notes": notes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 0 complexity audit, baseline freeze, and anti-whack-a-mole gate.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("audit", help="Print current rule complexity & config switch counts.")

    p_freeze = sub.add_parser("freeze", help="Freeze a stage baseline/candidate snapshot JSON.")
    p_freeze.add_argument("--stage", type=int, default=0)
    p_freeze.add_argument("--run", default="", help="Auto-load ood_*_<run>.json retrieval summaries from results dir.")
    p_freeze.add_argument("--known-dir", default="", help="Optional dir with known *_base.json retrieval summaries.")
    p_freeze.add_argument("--e2e-8b", default="", help="Optional ood_e2e_*_8b.json path.")
    p_freeze.add_argument("--e2e-30b", default="", help="Optional ood_e2e_*_30b.json path.")
    p_freeze.add_argument("--out", default=str(RESULTS / "stage0_baseline.json"))

    p_check = sub.add_parser("check", help="Check a candidate stage JSON against Stage 0 baseline.")
    p_check.add_argument("--baseline", required=True)
    p_check.add_argument("--candidate", required=True)
    p_check.add_argument("--stage", type=int, required=True)

    args = parser.parse_args()
    if args.cmd == "audit":
        print(json.dumps(audit_complexity(), ensure_ascii=False, indent=2))
    elif args.cmd == "freeze":
        ood_ret: dict[str, float] = {}
        known_ret: dict[str, float] = {}
        e2e_8b: dict[str, float] = {}
        e2e_30b: dict[str, float] = {}
        e2e_8b_ds: dict[str, float] = {}
        e2e_30b_ds: dict[str, float] = {}
        if args.run:
            for ds in ("ood_cmedqa", "ood_ecom", "ood_ragbench", "ood_musique", "ood_scifact"):
                p = RESULTS / f"{ds}_{args.run}.json"
                if p.is_file():
                    data = json.loads(p.read_text(encoding="utf-8"))
                    ood_ret[ds] = round(float(data["overall"]["final"]["recall@all"]), 4)
        if args.known_dir:
            kdir = Path(args.known_dir)
            for ds in ("crud_rag", "multihop_rag", "duretrieval", "t2retrieval"):
                p = kdir / f"{ds}_base.json"
                if p.is_file():
                    data = json.loads(p.read_text(encoding="utf-8"))
                    known_ret[ds] = round(float(data["overall"]["final"]["recall@all"]), 4)
        for path_str, micro_bucket, ds_bucket in (
            (args.e2e_8b, e2e_8b, e2e_8b_ds),
            (args.e2e_30b, e2e_30b, e2e_30b_ds),
        ):
            if path_str and Path(path_str).is_file():
                data = json.loads(Path(path_str).read_text(encoding="utf-8"))
                micro, by_ds = extract_e2e_metrics(data)
                micro_bucket.update(micro)
                ds_bucket.update(by_ds)
        snap = build_snapshot(
            args.stage,
            known_retrieval=known_ret,
            ood_retrieval=ood_ret,
            e2e_8b=e2e_8b,
            e2e_30b=e2e_30b,
            e2e_8b_by_dataset=e2e_8b_ds,
            e2e_30b_by_dataset=e2e_30b_ds,
        )
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(snap, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"frozen": str(out), "ood_retrieval": ood_ret, "known_retrieval": known_ret, "complexity": snap["complexity"]}, ensure_ascii=False, indent=2))
    else:
        base = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        cand = json.loads(Path(args.candidate).read_text(encoding="utf-8"))
        result = check_gate(base, cand, stage=args.stage)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if result["verdict"] == "FAIL":
            raise SystemExit(1)


if __name__ == "__main__":
    main()
