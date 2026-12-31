"""Unit tests for Stage 0 OOD blind-holdout adapters, black-box E2E scoring, and Stage Gate."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

SUITE_DIR = Path(__file__).resolve().parents[2] / "evaluation" / "suite"
if str(SUITE_DIR) not in sys.path:
    sys.path.insert(0, str(SUITE_DIR))

import adapters  # noqa: E402
import ood_adapters  # noqa: E402
import ood_e2e  # noqa: E402
import stage_gate  # noqa: E402


def test_blind_sample_is_deterministic_and_order_invariant():
    items_a = [{"id": f"q{i}", "v": i} for i in range(50)]
    items_b = list(reversed(items_a))
    sample_a = ood_adapters.blind_sample(items_a, lambda r: r["id"], 12, salt="test")
    sample_b = ood_adapters.blind_sample(items_b, lambda r: r["id"], 12, salt="test")
    assert [r["id"] for r in sample_a] == [r["id"] for r in sample_b]
    assert len(sample_a) == 12
    # Different salt yields a different blind selection
    sample_c = ood_adapters.blind_sample(items_a, lambda r: r["id"], 12, salt="other")
    assert [r["id"] for r in sample_a] != [r["id"] for r in sample_c]


def test_prepare_ood_musique_handles_answerable_and_near_miss(tmp_path):
    ext = tmp_path / "external"
    work = tmp_path / "work"
    mq_dir = ext / "ood_musique"
    mq_dir.mkdir(parents=True)

    rows = []
    for i in range(6):
        ans = i < 4
        rows.append({
            "id": f"2hop__{i}",
            "question": f"Which lab created protocol X{i} used in city Y{i}?",
            "answer": f"Lab {i}" if ans else "",
            "answer_aliases": [f"Laboratory {i}"] if ans else [],
            "answerable": ans,
            "paragraphs": [
                {"title": f"Protocol X{i}", "paragraph_text": f"Protocol X{i} was developed by Lab {i} in 2024.", "is_supporting": ans},
                {"title": f"City Y{i}", "paragraph_text": f"City Y{i} adopted Protocol X{i} for municipal transit.", "is_supporting": ans},
                {"title": f"Noise {i}", "paragraph_text": f"Unrelated background note number {i} for testing.", "is_supporting": False},
            ],
        })
    (mq_dir / "musique_full_v1.0_dev.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )

    manifest = ood_adapters.prepare_ood_musique(
        answerable_n=3, unanswerable_n=2, corpus_cap=50, external_root=ext, work_root=work
    )
    assert manifest["tier"] == "ood"
    assert manifest["blind_seal"] is True
    assert manifest["questions"] == 5
    assert manifest["answerable"] == 3
    assert manifest["unanswerable"] == 2
    assert manifest["types"]["unanswerable_near_miss"] == 2
    assert (work / "ood_musique" / "prepared" / "PREPARED.json").is_file()


def test_prepare_ood_cmteb_and_ragbench_and_scifact_with_mock_parquet(tmp_path, monkeypatch):
    ext = tmp_path / "external"
    work = tmp_path / "work"

    # Mock parquet reader so unit test runs without pyarrow installed
    parquet_data: dict[Path, list[dict]] = {}

    cm_dir = ext / "ood_cmedqa"
    cm_dir.mkdir(parents=True)
    parquet_data[cm_dir / "corpus.parquet"] = [
        {"id": f"p{i}", "text": f"这是第{i}段专业医学临床解答，涵盖症状机制与规范诊疗建议编号{i}。"} for i in range(30)
    ]
    parquet_data[cm_dir / "queries.parquet"] = [
        {"id": f"q{i}", "text": f"嗓子发紧喘不上气第{i}种情况咋办？"} for i in range(10)
    ]
    parquet_data[cm_dir / "qrels.parquet"] = [{"qid": f"q{i}", "pid": f"p{i}", "score": 1} for i in range(10)]

    rb_dir = ext / "ood_ragbench"
    rb_dir.mkdir(parents=True)
    for dom in ood_adapters.RAGBENCH_DOMAINS:
        rows = [
            {
                "id": f"{dom}_{i}",
                "question": f"What is the clause or metric {i} in {dom}?",
                "documents": [f"Official {dom} document {i} specifying requirement value {i * 10} percent."],
                "response": f"The value is {i * 10} percent.",
                "adherence_score": 1.0,
            }
            for i in range(8)
        ]
        # Upstream RAGBench includes multiple responses per question id; adapter must dedupe.
        parquet_data[rb_dir / f"{dom}_test.parquet"] = rows + rows[:2]

    sf_dir = ext / "ood_scifact"
    sf_dir.mkdir(parents=True)
    parquet_data[sf_dir / "corpus.parquet"] = [
        {"_id": f"c{i}", "title": f"Study {i}", "text": f"Biomedical abstract {i} evaluating biomarker expression."}
        for i in range(12)
    ]
    parquet_data[sf_dir / "queries.parquet"] = [
        {"_id": f"sq{i}", "text": f"Biomarker {i} increases cellular resistance in vitro."} for i in range(8)
    ]
    (sf_dir / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\n" + "\n".join(f"sq{i}\tc{i}\t1" for i in range(8)) + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(adapters, "_parquet", lambda p: parquet_data[Path(p)])

    m_cm = ood_adapters.prepare_ood_cmteb("ood_cmedqa", queries_n=10, corpus_n=25, heldout_share=0.2, external_root=ext, work_root=work)
    m_rb = ood_adapters.prepare_ood_ragbench(per_domain=4, corpus_cap=50, heldout_share=0.15, external_root=ext, work_root=work)
    m_sf = ood_adapters.prepare_ood_scifact(queries_n=6, heldout_share=0.15, external_root=ext, work_root=work)

    assert m_cm["questions"] == 10 and m_cm["unanswerable"] == 2
    assert m_rb["questions"] == 12 and set(m_rb["domains"]) == {"cuad", "techqa", "finqa"}
    assert m_sf["questions"] == 6 and m_sf["unanswerable"] == 1

    e2e = ood_adapters.build_e2e_slice(
        ("ood_cmedqa", "ood_ragbench", "ood_scifact"),
        quotas={"ood_cmedqa": 4, "ood_ragbench": 6, "ood_scifact": 4},
        work_root=work,
    )
    assert e2e["total_questions"] == 14
    assert e2e["blind_seal"] is True
    assert len(e2e["slice_sha256"]) == 64


def test_ood_e2e_blackbox_summary_leaks_zero_raw_text():
    secret_question = "SECRET_OOD_QUESTION_SHOULD_NOT_APPEAR"
    secret_answer = "SECRET_OOD_ANSWER_42 [来源：doc1.txt｜位置：page:1]"
    q = {"id": "ood_cmedqa:q1", "query": secret_question, "answerable": True, "gold_answer": "42"}
    scored = ood_e2e.score_prediction(
        q, secret_answer, False, [{"source": "doc1.txt", "locator": "page:1"}]
    )
    assert scored["citation_valid"] is True
    assert scored["answer_contains"] is True

    summary = ood_e2e.aggregate_records(
        [{"id": q["id"], "dataset": "ood_cmedqa", "language": "zh", "seconds": 1.5, **scored}]
    )
    dumped = json.dumps(summary, ensure_ascii=False)
    assert secret_question not in dumped
    assert "SECRET_OOD_ANSWER" not in dumped
    assert summary["blind_seal"] is True
    assert summary["overall"]["citation_valid_rate"] == 1.0


def test_stage_gate_enforces_anti_whack_a_mole_rules():
    baseline = {
        "stage": 0,
        "complexity": {"total_rule_loc": 2000, "total_re_compile": 120, "settings_field_count": 140},
        "ood_manifests": {"ood_cmedqa": {"questions_sha256": "abc123"}},
        "known_retrieval": {"crud_rag": 0.90, "multihop_rag": 0.60},
        "ood_retrieval": {"ood_cmedqa": 0.70, "ood_musique": 0.50},
        "e2e_8b": {"ood_cmedqa": 0.60, "ood_musique": 0.50},
        "e2e_30b": {"ood_cmedqa": 0.75, "ood_musique": 0.65},
    }

    # Case 1: True de-overfitting (Known dips 2% within 3% tolerance, OOD rises +6%, complexity shrinks) -> PASS
    good = {
        **baseline,
        "stage": 1,
        "complexity": {"total_rule_loc": 1750, "total_re_compile": 100, "settings_field_count": 135},
        "known_retrieval": {"crud_rag": 0.88, "multihop_rag": 0.59},
        "ood_retrieval": {"ood_cmedqa": 0.76, "ood_musique": 0.56},
        "e2e_8b": {"ood_cmedqa": 0.66, "ood_musique": 0.55},
        "e2e_30b": {"ood_cmedqa": 0.79, "ood_musique": 0.68},
    }
    res_good = stage_gate.check_gate(baseline, good, stage=1)
    assert res_good["verdict"] == "PASS"

    # Case 2: Stacking violation (LOC and config fields grew!) -> FAIL
    stacked = {
        **good,
        "complexity": {"total_rule_loc": 2150, "total_re_compile": 125, "settings_field_count": 143},
    }
    res_stacked = stage_gate.check_gate(baseline, stacked, stage=1)
    assert res_stacked["verdict"] == "FAIL"
    assert any("No-stacking violated" in msg for msg in res_stacked["failures"])

    # Case 3: Dual-model crutch (8B up, 30B drops > 1%) -> FAIL + CRUTCH_WARNING
    crutch = {
        **good,
        "e2e_8b": {"ood_cmedqa": 0.68, "ood_musique": 0.56},
        "e2e_30b": {"ood_cmedqa": 0.72, "ood_musique": 0.62},
    }
    res_crutch = stage_gate.check_gate(baseline, crutch, stage=1)
    assert res_crutch["verdict"] == "FAIL"
    assert any("CRUTCH_WARNING" in msg for msg in res_crutch["warnings"])

    # Case 4: Silent OOD checksum tampering -> FAIL
    tampered = {**good, "ood_manifests": {"ood_cmedqa": {"questions_sha256": "tampered"}}}
    res_tampered = stage_gate.check_gate(baseline, tampered, stage=1)
    assert res_tampered["verdict"] == "FAIL"
    assert any("checksum drift" in msg for msg in res_tampered["failures"])

    # Case 5: Micro-averaged global E2E metrics + citation_valid floor
    micro_base = {
        **baseline,
        "e2e_8b": {"answer_f1": 0.36, "refusal_f1": 0.32, "citation_valid_rate": 0.99, "false_refusal_rate": 0.10},
        "e2e_30b": {"answer_f1": 0.28, "refusal_f1": 0.35, "citation_valid_rate": 0.99, "false_refusal_rate": 0.16},
    }
    micro_good = {
        **good,
        "e2e_8b": {"answer_f1": 0.36, "refusal_f1": 0.322, "citation_valid_rate": 0.97, "false_refusal_rate": 0.09},
        "e2e_30b": {"answer_f1": 0.295, "refusal_f1": 0.348, "citation_valid_rate": 1.0, "false_refusal_rate": 0.12},
    }
    assert stage_gate.check_gate(micro_base, micro_good, stage=1)["verdict"] == "PASS"
    micro_bad_cite = {
        **micro_good,
        "e2e_8b": {"answer_f1": 0.38, "refusal_f1": 0.34, "citation_valid_rate": 0.92, "false_refusal_rate": 0.08},
    }
    res_bad_cite = stage_gate.check_gate(micro_base, micro_bad_cite, stage=1)
    assert res_bad_cite["verdict"] == "FAIL"
    assert any("citation_valid_rate" in msg for msg in res_bad_cite["failures"])


def test_stage_gate_audit_complexity_runs_on_real_repo():
    audit = stage_gate.audit_complexity()
    assert audit["rule_modules_present"] >= 5
    assert audit["total_rule_loc"] > 1000
    assert audit["total_re_compile"] > 50
    assert audit["settings_field_count"] > 50
