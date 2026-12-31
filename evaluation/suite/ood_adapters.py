"""Stage 0 OOD blind-holdout adapters (100% public datasets, zero hand-written questions).

Every OOD dataset is sampled deterministically by cryptographic hash ordering using an
independent ``OOD_SEED`` (never sharing ``adapters.SEED``) so that:

1. No human cherry-picks or inspects questions while authoring rules;
2. Sampling is invariant to upstream row order;
3. Every prepared split is sealed by SHA-256 checksums in ``PREPARED.json`` and
   ``E2E_MANIFEST.json``.

Datasets (all non-news, non-policy, zero overlap with RGB / MultiHop-RAG / CRUD-RAG /
DuRetrieval / T2Retrieval):
* ``ood_cmedqa``   -- C-MTEB/CmedqaRetrieval (Chinese colloquial medical Q&A + held-out negatives)
* ``ood_ecom``     -- C-MTEB/EcomRetrieval (Chinese e-commerce products/attributes + held-out negatives)
* ``ood_ragbench`` -- rungalileo/ragbench test splits: cuad (legal), techqa (IT), finqa (finance)
* ``ood_musique``  -- bdsaglam/musique full dev (2-4 hop multi-doc + native near-miss unanswerables)
* ``ood_scifact``  -- BeIR/scifact (scientific abstract retrieval & claim verification)

Usage (run with -I):
  python -I evaluation/suite/ood_adapters.py all
  python -I evaluation/suite/ood_adapters.py ood_cmedqa ood_ecom --e2e-slice
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any, Callable, Sequence, TypeVar

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I leaves the script's folder out

import adapters  # noqa: E402
from common import EXTERNAL, WORK, read_jsonl, sha256_file, write_jsonl  # noqa: E402
import schema  # noqa: E402

OOD_SEED = 20261230
OOD_DATASETS = ("ood_cmedqa", "ood_ecom", "ood_ragbench", "ood_musique", "ood_scifact")
T = TypeVar("T")


def blind_key(salt: str, item_id: str, seed: int = OOD_SEED) -> str:
    """Stable cryptographic ordering key for blind sampling."""
    return hashlib.sha256(f"{seed}:{salt}:{item_id}".encode("utf-8")).hexdigest()


def blind_sample(items: Sequence[T], key_fn: Callable[[T], str], limit: int, salt: str, seed: int = OOD_SEED) -> list[T]:
    """Deterministic hash-order sampling, completely invariant to input list order."""
    ordered = sorted(items, key=lambda item: blind_key(salt, str(key_fn(item)), seed))
    return ordered[: max(0, min(limit, len(ordered)))]


def _fetched_optional(name: str, folder: Path) -> dict[str, Any]:
    path = folder / "FETCHED.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _doc_hash(text: str) -> str:
    return hashlib.sha1(re.sub(r"\s+", "", text).encode("utf-8")).hexdigest()[:16]


def _write_ood(
    name: str,
    questions: list[dict[str, Any]],
    corpus: list[dict[str, Any]],
    info: dict[str, Any],
    *,
    work_root: Path | None = None,
    external_root: Path | None = None,
    e2e_extras: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    seen_qids: set[str] = set()
    for row in questions:
        schema.validate_question(row)
        if row["id"] in seen_qids:
            raise ValueError(f"{name}: duplicate question id {row['id']}")
        seen_qids.add(row["id"])
    seen: set[str] = set()
    for row in corpus:
        schema.validate_corpus_row(row)
        if row["doc_id"] in seen:
            raise ValueError(f"{name}: duplicate doc_id {row['doc_id']}")
        seen.add(row["doc_id"])
    for row in questions:
        missing = [d for d in row["gold_doc_ids"] if d not in seen]
        if row["answerable"] and missing:
            raise ValueError(f"{row['id']}: gold {missing[:2]} not in corpus")
        if not row["answerable"] and row["type"] == "heldout_negative" and any(d in seen for d in row["gold_doc_ids"]):
            raise ValueError(f"{row['id']}: held-out gold is still in corpus")

    target = (work_root or WORK) / name / "prepared"
    write_jsonl(target / "questions.jsonl", questions)
    write_jsonl(target / "corpus.jsonl", corpus)
    if e2e_extras is not None:
        (target / "e2e_meta.json").write_text(json.dumps(e2e_extras, ensure_ascii=False, indent=2), encoding="utf-8")

    ext_dir = (external_root or EXTERNAL) / name
    fetched = _fetched_optional(name, ext_dir)
    manifest = {
        "dataset": name,
        "tier": "ood",
        "blind_seal": True,
        "seed": OOD_SEED,
        "source_checksum": fetched.get("checksum"),
        "source_revisions": sorted({f["revision"] for f in fetched.get("files", [])}),
        "license": fetched.get("license"),
        "questions": len(questions),
        "answerable": sum(q["answerable"] for q in questions),
        "unanswerable": sum(not q["answerable"] for q in questions),
        "types": dict(Counter(q["type"] for q in questions)),
        "tags": dict(Counter(t for q in questions for t in q["tags"])),
        "corpus_docs": len(corpus),
        "corpus_chars": sum(len(d["text"]) for d in corpus),
        "questions_sha256": sha256_file(target / "questions.jsonl"),
        "corpus_sha256": sha256_file(target / "corpus.jsonl"),
        **info,
    }
    (target / "PREPARED.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


# ---------------------------------------------------------------- 1 & 2. C-MTEB Chinese OOD (Cmedqa, Ecom)
def prepare_ood_cmteb(
    name: str,
    queries_n: int,
    corpus_n: int,
    heldout_share: float = 0.20,
    *,
    external_root: Path | None = None,
    work_root: Path | None = None,
) -> dict[str, Any]:
    folder = (external_root or EXTERNAL) / name
    fetched = _fetched_optional(name, folder)
    queries = {str(r["id"]): str(r["text"]) for r in adapters._parquet(folder / "queries.parquet")}
    positives: dict[str, list[str]] = defaultdict(list)
    for row in adapters._parquet(folder / "qrels.parquet"):
        if int(row["score"]) > 0:
            positives[str(row["qid"])].append(str(row["pid"]))
    texts = {str(r["id"]): adapters._clean(str(r["text"])) for r in adapters._parquet(folder / "corpus.parquet")}

    eligible = [q for q in positives if q in queries and all(adapters._nonempty(texts.get(p)) for p in positives[q])]
    sampled = blind_sample(eligible, lambda q: q, queries_n, f"{name}:queries")

    owners = Counter(p for q in sampled for p in set(positives[q]))
    exclusive = [q for q in sampled if all(owners[p] == 1 for p in positives[q])]
    heldout = set(blind_sample(exclusive, lambda q: q, round(heldout_share * len(sampled)), f"{name}:heldout"))

    gold = {p for q in sampled if q not in heldout for p in positives[q]}
    removed = {p for q in heldout for p in positives[q]}
    near = adapters.NearCopies([texts[p] for p in gold | removed])

    candidates = [pid for pid in texts if pid not in gold and pid not in removed and adapters._nonempty(texts[pid])]
    ordered_candidates = sorted(candidates, key=lambda pid: blind_key(f"{name}:distractors", pid))
    distractors: list[str] = []
    copies = 0
    for pid in ordered_candidates:
        if len(gold) + len(distractors) >= corpus_n:
            break
        if near.is_copy(texts[pid]):
            copies += 1
            continue
        distractors.append(pid)

    doc_ids = sorted(gold) + distractors
    ordered_names = sorted(doc_ids, key=lambda pid: blind_key(f"{name}:filename", pid))
    names = {pid: f"{name}_{idx:06d}.txt" for idx, pid in enumerate(ordered_names)}
    corpus = [{"doc_id": pid, "title": "", "text": texts[pid], "source": names[pid], "metadata": {"domain": name}} for pid in doc_ids]

    version = ",".join(sorted({f["revision"][:12] for f in fetched.get("files", [])})) or "local"
    questions: list[dict[str, Any]] = []
    for qid in sampled:
        query = queries[qid].strip()
        held = qid in heldout
        tags = adapters.query_tags(query, "zh") + [f"domain:{name}"]
        if len(positives[qid]) > 1:
            tags.append("multi_positive")
        questions.append(
            schema.question(
                id=f"{name}:{qid}",
                query=query,
                language="zh",
                type="heldout_negative" if held else "single",
                tags=tags,
                gold_doc_ids=sorted(set(positives[qid])),
                gold_passages=[],
                gold_answer="",
                answerable=not held,
                needs_all=False,
                source={"dataset": name, "version": version, "original_id": qid},
            )
        )
    return _write_ood(
        name,
        questions,
        corpus,
        {"heldout_questions": len(heldout), "near_copies_dropped": copies, "gold_docs": len(gold), "distractors": len(distractors)},
        work_root=work_root,
        external_root=external_root,
    )


# ---------------------------------------------------------------- 3. RAGBench (cuad, techqa, finqa)
RAGBENCH_DOMAINS = ("cuad", "techqa", "finqa")


def _extract_ragbench_docs(row: dict[str, Any]) -> list[str]:
    docs = row.get("documents") or row.get("contexts") or []
    out: list[str] = []
    for item in docs:
        if isinstance(item, str):
            cleaned = adapters._clean(item)
        elif isinstance(item, dict):
            cleaned = adapters._clean(str(item.get("text") or item.get("content") or ""))
        else:
            cleaned = adapters._clean(str(item))
        if adapters._nonempty(cleaned):
            out.append(cleaned)
    return out


def prepare_ood_ragbench(
    per_domain: int = 60,
    corpus_cap: int = 2000,
    heldout_share: float = 0.15,
    *,
    external_root: Path | None = None,
    work_root: Path | None = None,
) -> dict[str, Any]:
    name = "ood_ragbench"
    folder = (external_root or EXTERNAL) / name
    fetched = _fetched_optional(name, folder)
    version = ",".join(sorted({f["revision"][:12] for f in fetched.get("files", [])})) or "local"

    doc_texts: dict[str, str] = {}
    doc_domain: dict[str, str] = {}
    distractor_pool: list[tuple[str, str, str]] = []  # (doc_id, domain, text)
    selected_rows: list[tuple[str, dict[str, Any], list[str]]] = []

    for domain in RAGBENCH_DOMAINS:
        rows = adapters._parquet(folder / f"{domain}_test.parquet")
        valid: list[tuple[dict[str, Any], list[str]]] = []
        seen_ids: set[str] = set()
        for idx, row in enumerate(rows):
            qtext = str(row.get("question") or "").strip()
            docs = _extract_ragbench_docs(row)
            if not qtext or not docs:
                continue
            rid = str(row.get("id") or f"{domain}_{idx}")
            if rid in seen_ids:
                continue
            seen_ids.add(rid)
            row = {**row, "_fallback_id": rid}
            valid.append((row, docs))
        chosen = blind_sample(valid, lambda pair: str(pair[0].get("id") or pair[0]["_fallback_id"]), per_domain, f"{name}:{domain}")
        chosen_ids = {str(r.get("id") or r["_fallback_id"]) for r, _ in chosen}
        for row, docs in chosen:
            selected_rows.append((domain, row, docs))
        for row, docs in valid:
            rid = str(row.get("id") or row["_fallback_id"])
            if rid in chosen_ids:
                continue
            for text in docs:
                did = f"{domain}:{_doc_hash(text)}"
                distractor_pool.append((did, domain, text))

    # Build gold document IDs per sampled question
    row_golds: list[list[str]] = []
    for domain, _, docs in selected_rows:
        gids: list[str] = []
        for text in docs:
            did = f"{domain}:{_doc_hash(text)}"
            doc_texts.setdefault(did, text)
            doc_domain.setdefault(did, domain)
            if did not in gids:
                gids.append(did)
        row_golds.append(gids)

    owners = Counter(d for gids in row_golds for d in gids)
    exclusive_indices = [i for i, gids in enumerate(row_golds) if all(owners[d] == 1 for d in gids)]
    heldout_idx = set(
        blind_sample(
            exclusive_indices,
            lambda i: f"{selected_rows[i][0]}:{selected_rows[i][1].get('id') or selected_rows[i][1]['_fallback_id']}",
            round(heldout_share * len(selected_rows)),
            f"{name}:heldout",
        )
    )

    kept_gold: set[str] = set()
    removed_gold: set[str] = set()
    for i, gids in enumerate(row_golds):
        (removed_gold if i in heldout_idx else kept_gold).update(gids)

    near = adapters.NearCopies([doc_texts[d] for d in kept_gold | removed_gold])
    seen_distractors: set[str] = set()
    distractors: list[str] = []
    copies = 0
    for did, domain, text in sorted(distractor_pool, key=lambda x: blind_key(f"{name}:distractors", x[0])):
        if len(kept_gold) + len(distractors) >= corpus_cap:
            break
        if did in kept_gold or did in removed_gold or did in seen_distractors:
            continue
        if near.is_copy(text):
            copies += 1
            continue
        seen_distractors.add(did)
        doc_texts[did] = text
        doc_domain[did] = domain
        distractors.append(did)

    all_ids = sorted(kept_gold) + distractors
    ordered = sorted(all_ids, key=lambda did: blind_key(f"{name}:filename", did))
    names = {did: f"{doc_domain[did]}_{idx:05d}.txt" for idx, did in enumerate(ordered)}
    corpus = [
        {"doc_id": did, "title": "", "text": doc_texts[did], "source": names[did], "metadata": {"domain": doc_domain[did]}}
        for did in all_ids
    ]

    questions: list[dict[str, Any]] = []
    e2e_extras: dict[str, dict[str, Any]] = {}
    for i, (domain, row, _) in enumerate(selected_rows):
        orig_id = str(row.get("id") or row["_fallback_id"])
        qid = f"{name}:{domain}:{orig_id}"
        query = str(row.get("question") or "").strip()
        held = i in heldout_idx
        gids = row_golds[i]
        adherence = row.get("adherence_score")
        tags = adapters.query_tags(query, "en") + [f"domain:{domain}"]
        if len(gids) > 1:
            tags.append("multi_doc")
        if adherence is not None:
            tags.append("has_trace_labels")
        questions.append(
            schema.question(
                id=qid,
                query=query,
                language="en",
                type="heldout_negative" if held else f"ragbench_{domain}",
                tags=tags,
                gold_doc_ids=gids,
                gold_passages=[],
                gold_answer=str(row.get("response") or "").strip(),
                answerable=not held,
                needs_all=len(gids) > 1,
                source={"dataset": name, "version": version, "original_id": orig_id, "subset": domain},
            )
        )
        e2e_extras[qid] = {
            "domain": domain,
            "adherence_score": adherence,
            "completeness_score": row.get("completeness_score"),
            "relevance_score": row.get("relevance_score"),
            "utilization_score": row.get("utilization_score"),
        }

    return _write_ood(
        name,
        questions,
        corpus,
        {
            "domains": list(RAGBENCH_DOMAINS),
            "heldout_questions": len(heldout_idx),
            "near_copies_dropped": copies,
            "gold_docs": len(kept_gold),
            "distractors": len(distractors),
        },
        work_root=work_root,
        external_root=external_root,
        e2e_extras=e2e_extras,
    )


# ---------------------------------------------------------------- 4. MuSiQue-Full (Multi-hop + Native Unanswerable)
def prepare_ood_musique(
    answerable_n: int = 90,
    unanswerable_n: int = 45,
    corpus_cap: int = 3500,
    *,
    external_root: Path | None = None,
    work_root: Path | None = None,
) -> dict[str, Any]:
    name = "ood_musique"
    folder = (external_root or EXTERNAL) / name
    fetched = _fetched_optional(name, folder)
    version = ",".join(sorted({f["revision"][:12] for f in fetched.get("files", [])})) or "local"

    rows = read_jsonl(folder / "musique_full_v1.0_dev.jsonl")
    ans_rows = [r for r in rows if r.get("answerable") is True and str(r.get("question") or "").strip()]
    unans_rows = [r for r in rows if r.get("answerable") is False and str(r.get("question") or "").strip()]

    sampled_ans = blind_sample(ans_rows, lambda r: str(r["id"]), answerable_n, f"{name}:answerable")
    sampled_unans = blind_sample(unans_rows, lambda r: str(r["id"]), unanswerable_n, f"{name}:unanswerable")
    sampled = sampled_ans + sampled_unans

    doc_texts: dict[str, tuple[str, str]] = {}  # doc_id -> (title, full_text)
    required_docs: set[str] = set()
    extra_docs: list[tuple[str, str, str]] = []

    def register_para(para: dict[str, Any]) -> str | None:
        title = str(para.get("title") or "").strip()
        body = adapters._clean(str(para.get("paragraph_text") or ""))
        if not adapters._nonempty(body):
            return None
        full = f"{title}\n\n{body}" if title else body
        did = f"mq:{_doc_hash(full)}"
        doc_texts.setdefault(did, (title, full))
        return did

    questions: list[dict[str, Any]] = []
    e2e_extras: dict[str, dict[str, Any]] = {}
    for row in sampled:
        answerable = bool(row.get("answerable"))
        golds: list[str] = []
        for para in row.get("paragraphs") or []:
            did = register_para(para)
            if did is None:
                continue
            if para.get("is_supporting"):
                if answerable:
                    if did not in golds:
                        golds.append(did)
                    required_docs.add(did)
                else:
                    # MuSiQue unanswerables intentionally keep near-miss paragraphs in the corpus;
                    # retain all non-answering paragraphs to preserve the hard near-miss trap.
                    required_docs.add(did)
            else:
                required_docs.add(did)

        if answerable and not golds:
            continue
        query = str(row["question"]).strip()
        hop_match = re.match(r"^(\d+)hop", str(row["id"]))
        hop_tag = f"hops:{hop_match.group(1)}" if hop_match else "hops:multi"
        qtype = "unanswerable_near_miss" if not answerable else (f"musique_{hop_match.group(1)}hop" if hop_match else "musique_multihop")
        qid = f"{name}:{'ans' if answerable else 'unans'}:{row['id']}"
        tags = adapters.query_tags(query, "en") + [hop_tag] + (["multi_doc"] if len(golds) > 1 else [])
        questions.append(
            schema.question(
                id=qid,
                query=query,
                language="en",
                type=qtype,
                tags=tags,
                gold_doc_ids=golds,
                gold_passages=[],
                gold_answer=str(row.get("answer") or "").strip() if answerable else "",
                answerable=answerable,
                needs_all=len(golds) > 1,
                source={"dataset": name, "version": version, "original_id": str(row["id"])},
            )
        )
        e2e_extras[qid] = {
            "answer_aliases": [str(a).strip() for a in (row.get("answer_aliases") or []) if str(a).strip()],
            "hop_tag": hop_tag,
        }

    # Add extra distractor paragraphs from unsampled rows up to corpus_cap
    sampled_ids = {str(r["id"]) for r in sampled}
    for row in rows:
        if str(row["id"]) in sampled_ids:
            continue
        for para in row.get("paragraphs") or []:
            title = str(para.get("title") or "").strip()
            body = adapters._clean(str(para.get("paragraph_text") or ""))
            if not adapters._nonempty(body):
                continue
            full = f"{title}\n\n{body}" if title else body
            did = f"mq:{_doc_hash(full)}"
            if did not in required_docs:
                extra_docs.append((did, title, full))

    kept_extras: list[str] = []
    seen_extra: set[str] = set()
    for did, title, full in sorted(extra_docs, key=lambda x: blind_key(f"{name}:distractors", x[0])):
        if len(required_docs) + len(kept_extras) >= corpus_cap:
            break
        if did in seen_extra or did in required_docs:
            continue
        seen_extra.add(did)
        doc_texts[did] = (title, full)
        kept_extras.append(did)

    all_ids = sorted(required_docs) + kept_extras
    ordered = sorted(all_ids, key=lambda did: blind_key(f"{name}:filename", did))
    names = {did: f"mq_{idx:05d}.txt" for idx, did in enumerate(ordered)}
    corpus = [
        {"doc_id": did, "title": doc_texts[did][0], "text": doc_texts[did][1], "source": names[did], "metadata": {"domain": "musique"}}
        for did in all_ids
    ]
    return _write_ood(
        name,
        questions,
        corpus,
        {"answerable_sampled": sum(q["answerable"] for q in questions), "unanswerable_sampled": sum(not q["answerable"] for q in questions)},
        work_root=work_root,
        external_root=external_root,
        e2e_extras=e2e_extras,
    )


# ---------------------------------------------------------------- 5. BEIR SciFact (Scientific Claim Verification)
def _read_qrels_tsv(path: Path) -> dict[str, list[str]]:
    out: dict[str, list[str]] = defaultdict(list)
    if not path.is_file():
        return out
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            score = int(float(row.get("score") or 0))
            if score > 0:
                qid = str(row["query-id"]).strip()
                cid = str(row["corpus-id"]).strip()
                if cid not in out[qid]:
                    out[qid].append(cid)
    return out


def prepare_ood_scifact(
    queries_n: int = 120,
    heldout_share: float = 0.15,
    *,
    external_root: Path | None = None,
    work_root: Path | None = None,
) -> dict[str, Any]:
    name = "ood_scifact"
    folder = (external_root or EXTERNAL) / name
    fetched = _fetched_optional(name, folder)
    version = ",".join(sorted({f["revision"][:12] for f in fetched.get("files", [])})) or "local"

    corpus_rows = adapters._parquet(folder / "corpus.parquet")
    texts: dict[str, tuple[str, str]] = {}
    for row in corpus_rows:
        cid = str(row.get("_id") or row.get("id"))
        title = str(row.get("title") or "").strip()
        body = adapters._clean(str(row.get("text") or ""))
        if adapters._nonempty(body):
            full = f"{title}\n\n{body}" if title else body
            texts[cid] = (title, full)

    queries = {str(r.get("_id") or r.get("id")): str(r.get("text") or "").strip() for r in adapters._parquet(folder / "queries.parquet")}
    qrels = _read_qrels_tsv(folder / "test.tsv")
    if len(qrels) < queries_n and (folder / "train.tsv").is_file():
        for qid, cids in _read_qrels_tsv(folder / "train.tsv").items():
            qrels.setdefault(qid, cids)

    eligible = [q for q in qrels if q in queries and queries[q] and all(c in texts for c in qrels[q])]
    sampled = blind_sample(eligible, lambda q: q, queries_n, f"{name}:queries")

    owners = Counter(c for q in sampled for c in qrels[q])
    exclusive = [q for q in sampled if all(owners[c] == 1 for c in qrels[q])]
    heldout = set(blind_sample(exclusive, lambda q: q, round(heldout_share * len(sampled)), f"{name}:heldout"))
    removed = {c for q in heldout for c in qrels[q]}

    kept_ids = [cid for cid in sorted(texts) if cid not in removed]
    ordered = sorted(kept_ids, key=lambda cid: blind_key(f"{name}:filename", cid))
    names = {cid: f"scifact_{idx:05d}.txt" for idx, cid in enumerate(ordered)}
    corpus = [
        {"doc_id": cid, "title": texts[cid][0], "text": texts[cid][1], "source": names[cid], "metadata": {"domain": "scifact"}}
        for cid in kept_ids
    ]

    questions: list[dict[str, Any]] = []
    for qid in sampled:
        held = qid in heldout
        query = queries[qid]
        tags = adapters.query_tags(query, "en") + ["domain:scifact", "claim_verification"]
        if len(qrels[qid]) > 1:
            tags.append("multi_doc")
        questions.append(
            schema.question(
                id=f"{name}:{qid}",
                query=query,
                language="en",
                type="heldout_negative" if held else "scientific_claim",
                tags=tags,
                gold_doc_ids=sorted(qrels[qid]),
                gold_passages=[],
                gold_answer="",
                answerable=not held,
                needs_all=len(qrels[qid]) > 1,
                source={"dataset": name, "version": version, "original_id": qid},
            )
        )
    return _write_ood(
        name,
        questions,
        corpus,
        {"heldout_questions": len(heldout), "total_abstracts": len(corpus)},
        work_root=work_root,
        external_root=external_root,
    )


PREPARE_OOD: dict[str, Callable[..., dict[str, Any]]] = {
    "ood_cmedqa": lambda **kw: prepare_ood_cmteb("ood_cmedqa", queries_n=200, corpus_n=5000, heldout_share=0.20, **kw),
    "ood_ecom": lambda **kw: prepare_ood_cmteb("ood_ecom", queries_n=160, corpus_n=4000, heldout_share=0.20, **kw),
    "ood_ragbench": lambda **kw: prepare_ood_ragbench(per_domain=60, corpus_cap=2000, heldout_share=0.15, **kw),
    "ood_musique": lambda **kw: prepare_ood_musique(answerable_n=90, unanswerable_n=45, corpus_cap=3500, **kw),
    "ood_scifact": lambda **kw: prepare_ood_scifact(queries_n=120, heldout_share=0.15, **kw),
}


# ---------------------------------------------------------------- Stratified E2E Blind Slice
DEFAULT_E2E_QUOTA = {
    "ood_cmedqa": 32,
    "ood_ecom": 28,
    "ood_ragbench": 45,  # 15 per domain (cuad / techqa / finqa)
    "ood_musique": 40,   # balanced answerable + near-miss unanswerable
    "ood_scifact": 25,
}


def build_e2e_slice(
    datasets: Sequence[str] = OOD_DATASETS,
    quotas: dict[str, int] | None = None,
    *,
    work_root: Path | None = None,
) -> dict[str, Any]:
    """Stratified blind sub-sample across prepared OOD sets for dual-model (8B vs 30B) E2E eval."""
    root = work_root or WORK
    quotas = quotas or DEFAULT_E2E_QUOTA
    rows: list[dict[str, Any]] = []
    source_checksums: dict[str, str] = {}

    for name in datasets:
        prep = root / name / "prepared"
        manifest_path = prep / "PREPARED.json"
        if not manifest_path.is_file():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        source_checksums[name] = manifest["questions_sha256"]
        questions = read_jsonl(prep / "questions.jsonl")
        quota = quotas.get(name, 30)

        by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for q in questions:
            by_type[q["type"]].append(q)
        types = sorted(by_type)
        picked: list[dict[str, Any]] = []
        picked_ids: set[str] = set()
        # Round-robin proportional allocation by question type using blind hash order
        per_bucket = max(1, quota // max(1, len(types)))
        for qtype in types:
            bucket = blind_sample(by_type[qtype], lambda q: q["id"], per_bucket, f"e2e:{name}:{qtype}")
            for item in bucket:
                if len(picked) < quota and item["id"] not in picked_ids:
                    picked.append({**item, "dataset": name})
                    picked_ids.add(item["id"])
        if len(picked) < quota:
            rest = [q for q in questions if q["id"] not in picked_ids]
            for item in blind_sample(rest, lambda q: q["id"], quota - len(picked), f"e2e:{name}:fill"):
                picked.append({**item, "dataset": name})
                picked_ids.add(item["id"])
        rows.extend(picked)

    out_dir = root / "ood_blind"
    out_dir.mkdir(parents=True, exist_ok=True)
    slice_path = out_dir / "e2e_slice.jsonl"
    write_jsonl(slice_path, rows)
    manifest = {
        "tier": "ood_e2e_slice",
        "blind_seal": True,
        "seed": OOD_SEED,
        "total_questions": len(rows),
        "answerable": sum(r["answerable"] for r in rows),
        "unanswerable": sum(not r["answerable"] for r in rows),
        "by_dataset": dict(Counter(r["dataset"] for r in rows)),
        "by_type": dict(Counter(r["type"] for r in rows)),
        "source_questions_sha256": source_checksums,
        "slice_sha256": sha256_file(slice_path),
    }
    (out_dir / "E2E_MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Stage 0 OOD blind-holdout splits (hash-sampled, SHA-locked).")
    parser.add_argument("datasets", nargs="+", choices=["all", *OOD_DATASETS])
    parser.add_argument("--no-e2e-slice", action="store_true", help="Skip building the stratified E2E slice manifest.")
    args = parser.parse_args()
    targets = list(OOD_DATASETS) if "all" in args.datasets else args.datasets
    for name in targets:
        manifest = PREPARE_OOD[name]()
        brief = {k: manifest[k] for k in ("dataset", "questions", "answerable", "unanswerable", "corpus_docs", "questions_sha256")}
        print(json.dumps(brief, ensure_ascii=False), flush=True)
    if not args.no_e2e_slice:
        e2e = build_e2e_slice(targets)
        print("e2e_slice:", json.dumps(e2e, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
