"""Stage 0 black-box E2E evaluator for the OOD blind-holdout slice.

Key anti-leakage and single-axis guarantees:
* **Black-box by default**: prints ONLY aggregate metrics per dataset/type/language and
  provenance checksums -- never prints OOD questions, answers, or retrieved passages to stdout.
* **Fixed-pool mode** (``--fixed-pool``): replays a frozen retrieval context snapshot straight
  into ``generate_answer -> fact_check -> finish`` so Stage 1 (citation protocol) and Stage 5
  (NLI guard) are measured without upstream retrieval drift.
* **Dual-model support** (``--model``): measures both ``Qwen/Qwen3-8B`` and
  ``Qwen/Qwen3-30B-A3B`` on the exact same SHA-locked OOD slice to detect weak-model crutches.

Usage:
  python -I evaluation/suite/ood_e2e.py snapshot --name stage0_pool
  python -I evaluation/suite/ood_e2e.py run --name stage0_8b --model Qwen/Qwen3-8B --pause 10
  python -I evaluation/suite/ood_e2e.py run --name stage0_30b --model Qwen/Qwen3-30B-A3B --pause 2
  python -I evaluation/suite/ood_e2e.py run --name stage1_8b --fixed-pool stage0_pool --model Qwen/Qwen3-8B
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import statistics
import sys
import threading
import time
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I leaves the script's folder out

import common  # noqa: E402
from common import RESULTS, WORK, read_jsonl, sha256_file  # noqa: E402
from cache import Cache, CachedEmbeddings, CachedReranker  # noqa: E402
import index as index_mod  # noqa: E402

from rag_agent.answering import CITATION, evidence_for  # noqa: E402

REFUSAL_CUES = re.compile(
    r"资料里没有找到|没有找到能回答|当前知识库没有足够依据|资料里的内容不足以|无法根据(?:现有|当前)?资料|"
    r"insufficient\s+(?:information|evidence)|not\s+(?:mentioned|found|provided)\s+in\s+the\s+(?:documents|evidence|context)|"
    r"cannot\s+(?:be\s+)?(?:answered|determined)\s+from",
    re.IGNORECASE,
)


def resolve_api_key(config: Any) -> str:
    """Resolve SiliconFlow API key from settings/env or Windows Credential Manager without printing it."""
    key = str(getattr(config, "siliconflow_api_key", "") or "").strip()
    if key and not key.startswith("sk-your-"):
        return key
    try:
        import keyring

        stored = keyring.get_password("EnterpriseKnowledgeBase", "siliconflow_api_key") or ""
        if stored.strip():
            return stored.strip()
    except Exception:
        pass
    return key


def normalize_answer_text(text: str) -> str:
    text = CITATION.sub("", text or "")
    text = re.sub(r"[\s\-_.,，。、；;：:！!？?\"'“”‘’()（）\[\]【】]", "", text.lower())
    return text


def is_refusal_answer(answer: str, refused_flag: bool = False) -> bool:
    if refused_flag:
        return True
    first_lines = "\n".join((answer or "").splitlines()[:2])
    return bool(REFUSAL_CUES.search(first_lines))


def token_f1(prediction: str, gold: str) -> float:
    """Language-agnostic character/word overlap F1 for rule-free objective answer comparison."""
    pred_norm = normalize_answer_text(prediction)
    gold_norm = normalize_answer_text(gold)
    if not pred_norm or not gold_norm:
        return 0.0
    if gold_norm in pred_norm:
        return 1.0
    # Use word tokens for Latin-heavy strings, character bigrams for CJK
    if len(re.findall(r"[㐀-鿿]", gold)) >= 2:
        p_toks = [pred_norm[i:i + 2] for i in range(max(1, len(pred_norm) - 1))]
        g_toks = [gold_norm[i:i + 2] for i in range(max(1, len(gold_norm) - 1))]
    else:
        p_toks = re.findall(r"[a-z0-9]+", CITATION.sub("", prediction or "").lower())
        g_toks = re.findall(r"[a-z0-9]+", (gold or "").lower())
    if not p_toks or not g_toks:
        return 0.0
    p_set, g_set = set(p_toks), set(g_toks)
    common_n = len(p_set & g_set)
    if not common_n:
        return 0.0
    precision = common_n / len(p_set)
    recall = common_n / len(g_set)
    return round(2 * precision * recall / (precision + recall), 4)


def score_prediction(
    question: dict[str, Any],
    answer: str,
    refused_flag: bool,
    context_docs: Sequence[dict[str, Any]],
    aliases: Sequence[str] = (),
) -> dict[str, Any]:
    """Objective, black-box per-question score record (no raw text kept in aggregate report)."""
    refs = [(m.group(1).strip(), (m.group(2) or "").strip()) for m in CITATION.finditer(answer or "")]
    blocks = [
        {"source": str(d.get("source", "")), "locator": str(d.get("locator") or d.get("heading") or "未标注位置")}
        for d in context_docs
    ]
    resolved_ok = True
    if refs:
        _, resolved_ok = evidence_for(refs, blocks)
    predicted_refusal = is_refusal_answer(answer, refused_flag)

    gold_candidates = [str(question.get("gold_answer") or "").strip(), *[str(a).strip() for a in aliases]]
    gold_candidates = [g for g in gold_candidates if g]
    answer_f1 = max((token_f1(answer, g) for g in gold_candidates), default=None) if question["answerable"] and gold_candidates else None
    answer_contains = (
        any(normalize_answer_text(g) in normalize_answer_text(answer) for g in gold_candidates)
        if question["answerable"] and gold_candidates
        else None
    )
    return {
        "answerable": bool(question["answerable"]),
        "predicted_refusal": predicted_refusal,
        "has_citation": bool(refs),
        "citation_valid": bool(refs) and resolved_ok if not predicted_refusal else True,
        "answer_f1": answer_f1,
        "answer_contains": answer_contains,
    }


def aggregate_records(records: Sequence[dict[str, Any]], *, meta: dict[str, Any] | None = None) -> dict[str, Any]:
    """Black-box aggregate summary: strictly numeric metrics, ZERO question/answer/passage text."""

    def _summarize(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
        if not items:
            return {"n": 0}
        ans_items = [r for r in items if r["answerable"]]
        unans_items = [r for r in items if not r["answerable"]]

        tp = sum(1 for r in unans_items if r["predicted_refusal"])
        fp = sum(1 for r in ans_items if r["predicted_refusal"])
        fn = sum(1 for r in unans_items if not r["predicted_refusal"])
        ref_prec = tp / (tp + fp) if (tp + fp) else 0.0
        ref_rec = tp / (tp + fn) if (tp + fn) else 0.0
        ref_f1 = (2 * ref_prec * ref_rec / (ref_prec + ref_rec)) if (ref_prec + ref_rec) else 0.0

        f1_vals = [r["answer_f1"] for r in ans_items if r.get("answer_f1") is not None]
        contains_vals = [1.0 if r["answer_contains"] else 0.0 for r in ans_items if r.get("answer_contains") is not None]
        non_refused_ans = [r for r in ans_items if not r["predicted_refusal"]]
        cite_valid_rate = (
            sum(1 for r in non_refused_ans if r["citation_valid"]) / len(non_refused_ans)
            if non_refused_ans
            else 1.0
        )
        latencies = sorted(float(r["seconds"]) for r in items if r.get("seconds") is not None)
        p50 = round(statistics.median(latencies), 2) if latencies else 0.0
        p95 = round(latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))], 2) if latencies else 0.0
        return {
            "n": len(items),
            "answerable": len(ans_items),
            "unanswerable": len(unans_items),
            "answer_f1": round(statistics.fmean(f1_vals), 4) if f1_vals else None,
            "answer_contains": round(statistics.fmean(contains_vals), 4) if contains_vals else None,
            "citation_valid_rate": round(cite_valid_rate, 4),
            "refusal_precision": round(ref_prec, 4),
            "refusal_recall": round(ref_rec, 4),
            "refusal_f1": round(ref_f1, 4),
            "false_refusal_rate": round(fp / len(ans_items), 4) if ans_items else 0.0,
            "latency_p50_s": p50,
            "latency_p95_s": p95,
        }

    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_language: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        by_dataset[str(row.get("dataset") or "unknown")].append(row)
        by_language[str(row.get("language") or "unknown")].append(row)

    return {
        "blind_seal": True,
        "meta": meta or {},
        "overall": _summarize(records),
        "by_dataset": {k: _summarize(v) for k, v in sorted(by_dataset.items())},
        "by_language": {k: _summarize(v) for k, v in sorted(by_language.items())},
    }


def _load_slice(work_root: Path) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, dict[str, Any]]]:
    blind_dir = work_root / "ood_blind"
    manifest = json.loads((blind_dir / "E2E_MANIFEST.json").read_text(encoding="utf-8"))
    slice_path = blind_dir / "e2e_slice.jsonl"
    actual_sha = sha256_file(slice_path)
    if actual_sha != manifest["slice_sha256"]:
        raise RuntimeError(f"OOD slice checksum mismatch: expected {manifest['slice_sha256']}, got {actual_sha}")
    rows = read_jsonl(slice_path)
    extras: dict[str, dict[str, Any]] = {}
    for dataset in manifest.get("by_dataset", {}):
        meta_file = work_root / dataset / "prepared" / "e2e_meta.json"
        if meta_file.is_file():
            extras.update(json.loads(meta_file.read_text(encoding="utf-8")))
    return rows, manifest, extras


def snapshot_pools(name: str, *, work_root: Path | None = None, offline: bool = False) -> Path:
    """Freeze retrieved ``context_docs`` for every question in the OOD E2E slice."""
    from db.parent_store_manager import ParentStoreManager
    from rag_agent.answering import classify_question, retrieval_limits
    from rag_agent.nodes import AgentNodes
    from retrieval.embedded_store import EmbeddedStore
    from retrieval.hybrid_retriever import HybridRetriever

    root = work_root or WORK
    rows, manifest, _ = _load_slice(root)
    cache = Cache(index_mod.cache_path() if work_root is None else root / "cache.sqlite3")
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_dataset[row["dataset"]].append(row)

    out_path = root / "ood_blind" / f"pool_{name}.jsonl"
    records: list[dict[str, Any]] = []
    for dataset, items in sorted(by_dataset.items()):
        idx_dir = root / dataset / "index"
        config = common.settings(data_dir=idx_dir)
        config.siliconflow_api_key = resolve_api_key(config)
        store = EmbeddedStore(config, db_path=idx_dir / "knowledge.sqlite3")
        retriever = HybridRetriever(
            store,
            CachedEmbeddings(cache, config, offline=offline),
            CachedReranker(cache, config, offline=offline),
            config,
        )
        nodes = AgentNodes(None, retriever, config, parent_store=ParentStoreManager(config))
        for q in items:
            profile = classify_question(q["query"], config.survey_route, config.survey_wide)
            limits = retrieval_limits(profile)
            hits = retriever.retrieve(q["query"], mode="hybrid_rerank", **limits)
            docs = [h.to_dict() for h in hits]
            ctx = nodes.build_context({"retrieve_chunks": docs, "documents": docs, "answer_profile": profile, "question": q["query"]})
            records.append({
                "id": q["id"],
                "dataset": dataset,
                "answer_profile": profile,
                "documents": docs,
                "context_docs": ctx["context_docs"],
            })
        store.close()
    cache.close()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in records:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    meta = {
        "snapshot": name,
        "slice_sha256": manifest["slice_sha256"],
        "pool_sha256": sha256_file(out_path),
        "questions": len(records),
        "git": common.git_state(),
    }
    out_path.with_suffix(".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


def run_e2e(
    name: str,
    model: str,
    *,
    fixed_pool: str = "",
    pause: float = 5.0,
    workers: int = 1,
    limit: int = 0,
    work_root: Path | None = None,
    results_dir: Path | None = None,
) -> dict[str, Any]:
    """Run E2E evaluation on the SHA-locked OOD slice and emit a black-box summary."""
    from langchain_core.messages import HumanMessage
    from db.parent_store_manager import ParentStoreManager
    from rag_agent.graph import create_agent_graph
    from rag_agent.guards import _dictionary_tags
    from rag_agent.nodes import AgentNodes
    from retrieval.embedded_store import EmbeddedStore
    from retrieval.hybrid_retriever import HybridRetriever
    from services.model_clients import build_chat_model

    root = work_root or WORK
    rows, manifest, extras = _load_slice(root)
    if limit > 0:
        rows = rows[:limit]

    pools: dict[str, dict[str, Any]] = {}
    if fixed_pool:
        pool_path = root / "ood_blind" / f"pool_{fixed_pool}.jsonl"
        pools = {r["id"]: r for r in read_jsonl(pool_path)}

    run_dir = root / "ood_blind" / "runs"
    run_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = run_dir / f"{name}.jsonl"
    done = {r["id"]: r for r in read_jsonl(out_jsonl)} if out_jsonl.is_file() else {}

    cache = Cache(index_mod.cache_path() if work_root is None else root / "cache.sqlite3")
    graphs: dict[str, tuple[Any, Any]] = {}
    fixed_nodes: AgentNodes | None = None
    if fixed_pool:
        cfg = common.settings(llm_model=model)
        cfg.siliconflow_api_key = resolve_api_key(cfg)
        fixed_nodes = AgentNodes(build_chat_model(cfg), None, cfg)
        _dictionary_tags()  # pre-warm jieba dict before concurrent workers start

    records: list[dict[str, Any]] = [done[q["id"]] for q in rows if q["id"] in done]
    pending = [q for q in rows if q["id"] not in done]
    write_lock = threading.Lock()
    completed = len(records)

    def _eval_one(q: dict[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()
        for attempt in range(3):
            if fixed_pool:
                snap = pools[q["id"]]
                state: dict[str, Any] = {
                    "messages": [HumanMessage(content=q["query"])],
                    "question": q["query"],
                    "intent": "knowledge",
                    "answer_profile": snap["answer_profile"],
                    "documents": snap["documents"],
                    "context_docs": snap["context_docs"],
                    "retrieval_attempts": 1,
                }
                gen = fixed_nodes.generate_answer(state)
                state.update(gen)
                if not state.get("refused") and not state.get("unanswered_refusal") and not state.get("model_error"):
                    fc = fixed_nodes.fact_check(state)
                    state.update(fc)
                answer = str(state.get("answer") or "")
                refused = bool(state.get("refused"))
                ctx_docs = snap["context_docs"]
            else:
                dataset = q["dataset"]
                if dataset not in graphs:
                    idx_dir = root / dataset / "index"
                    cfg = common.settings(data_dir=idx_dir, llm_model=model)
                    cfg.siliconflow_api_key = resolve_api_key(cfg)
                    store = EmbeddedStore(cfg, db_path=idx_dir / "knowledge.sqlite3")
                    retriever = HybridRetriever(
                        store,
                        CachedEmbeddings(cache, cfg, offline=False),
                        CachedReranker(cache, cfg, offline=False),
                        cfg,
                    )
                    graphs[dataset] = (
                        create_agent_graph(build_chat_model(cfg), retriever, cfg, parent_store=ParentStoreManager(cfg)),
                        store,
                    )
                graph, _ = graphs[dataset]
                state = graph.invoke(
                    {"messages": [HumanMessage(content=q["query"])]},
                    {"configurable": {"thread_id": f"{name}-{q['id']}-{attempt}"}},
                )
                answer = str(state.get("answer") or "")
                refused = bool(state.get("refused"))
                ctx_docs = state.get("context_docs") or []
            if not state.get("model_error"):
                break
            if state.get("error_kind") not in ("rate_limit", "busy", "timeout", "network"):
                raise RuntimeError(f"Non-transient model error ({state.get('error_kind')}): {state.get('model_error')}")
            if attempt < 2:
                time.sleep(60.0)

        elapsed = round(time.perf_counter() - started, 2)
        aliases = (extras.get(q["id"]) or {}).get("answer_aliases") or []
        scored = score_prediction(q, answer, refused, ctx_docs, aliases=aliases)
        return {
            "id": q["id"],
            "dataset": q["dataset"],
            "language": q["language"],
            "type": q["type"],
            "seconds": elapsed,
            "grounded": bool(state.get("grounded")),
            "check_mode": str(state.get("check_mode") or ""),
            "model_error": bool(state.get("model_error")),
            **scored,
        }

    concurrency = max(1, workers) if fixed_pool else 1
    with out_jsonl.open("a", encoding="utf-8", newline="\n") as handle:
        if concurrency > 1 and pending:
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futures = [pool.submit(_eval_one, q) for q in pending]
                for fut in as_completed(futures):
                    record = fut.result()
                    with write_lock:
                        records.append(record)
                        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                        handle.flush()
                        completed += 1
                        if completed % 10 == 0 or completed == len(rows):
                            print(f"[ood_e2e:{name}] progress {completed}/{len(rows)} ({record['seconds']}s)", flush=True)
        else:
            for q in pending:
                record = _eval_one(q)
                records.append(record)
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                completed += 1
                if completed % 10 == 0 or completed == len(rows):
                    print(f"[ood_e2e:{name}] progress {completed}/{len(rows)} ({record['seconds']}s)", flush=True)
                if pause > 0 and completed < len(rows):
                    time.sleep(pause)

    for _, store in graphs.values():
        store.close()
    cache.close()

    summary = aggregate_records(
        records,
        meta={
            "run_name": name,
            "model": model,
            "fixed_pool": fixed_pool or None,
            "slice_sha256": manifest["slice_sha256"],
            "git": common.git_state(),
        },
    )
    out_summary = (results_dir or RESULTS) / f"ood_e2e_{name}.json"
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 0 black-box OOD E2E runner (never prints OOD text).")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_snap = sub.add_parser("snapshot", help="Freeze retrieval context pools for Stage 1 / Stage 5 isolation.")
    p_snap.add_argument("--name", required=True)
    p_snap.add_argument("--offline", action="store_true")

    p_run = sub.add_parser("run", help="Run E2E evaluation on the sealed OOD slice.")
    p_run.add_argument("--name", required=True)
    p_run.add_argument("--model", default="Qwen/Qwen3-8B")
    p_run.add_argument("--fixed-pool", default="")
    p_run.add_argument("--pause", type=float, default=5.0)
    p_run.add_argument("--workers", type=int, default=1)
    p_run.add_argument("--limit", type=int, default=0)

    args = parser.parse_args()
    if args.cmd == "snapshot":
        path = snapshot_pools(args.name, offline=args.offline)
        print(json.dumps({"snapshot": args.name, "path": str(path)}, ensure_ascii=False))
    else:
        summary = run_e2e(
            args.name,
            args.model,
            fixed_pool=args.fixed_pool,
            pause=args.pause,
            workers=args.workers,
            limit=args.limit,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
