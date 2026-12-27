"""Local unit tests for traces, synthetic doc rendering, OCR metrics, and report."""

from __future__ import annotations

import json
from pathlib import Path

from lmcache_ocr.docs import build_doc_corpus
from lmcache_ocr.metrics import char_error_rate, key_field_recall, word_f1
from lmcache_ocr.report import render_report
from lmcache_ocr.traces import build_multitenant_workload


def test_multitenant_workload_has_all_phases_and_unique_prefixes():
    turns = build_multitenant_workload(num_tenants=5, target_words=1000)
    phases = {t.phase for t in turns}
    assert phases == {"cold", "hot", "evict_fill", "return_after_evict"}
    # Cold and return turns for tenant_00 share exact prefix before "User:"
    t_cold = next(t for t in turns if t.turn_id == "t0_cold")
    t_ret = next(t for t in turns if t.turn_id == "t0_return_1")
    assert t_cold.prompt.split("User:")[0] == t_ret.prompt.split("User:")[0]
    # Tenant 0 and Tenant 1 prefixes differ
    t_ev = next(t for t in turns if t.turn_id == "t1_evict")
    assert t_cold.prompt.split("User:")[0] != t_ev.prompt.split("User:")[0]


def test_doc_corpus_renders_valid_pngs_and_perfect_self_score():
    docs = build_doc_corpus(n_pages=8)
    assert len(docs) == 8
    assert {d.doc_type for d in docs} == {"invoice", "contract", "financial", "postmortem"}
    for d in docs:
        assert d.png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
        assert char_error_rate(d.ground_truth_text, d.ground_truth_text) == 0.0
        assert word_f1(d.ground_truth_text, d.ground_truth_text) == 1.0
        assert key_field_recall(d.ground_truth_text, d.key_fields) == 1.0


def test_ocr_metrics_detect_typos_and_missing_fields():
    ref = "INVOICE INV-2026-1001\nTOTAL DUE USD: $1,250.00"
    pred = "INVOICE INV-2026-1001\nTOTAL DUE USD: $1,250.00 extra"
    assert 0.0 < char_error_rate(pred, ref) < 0.2
    assert 0.8 < word_f1(pred, ref) < 1.0
    assert key_field_recall(pred, {"ref": "INV-2026-1001", "total": "$1,250.00"}) == 1.0
    assert key_field_recall("empty", {"ref": "INV-2026-1001", "total": "$1,250.00"}) == 0.0


def test_report_renders_both_tracks(tmp_path: Path):
    (tmp_path / "lmcache_ttft.json").write_text(
        json.dumps(
            {
                "arms": [
                    {
                        "arm": "vllm_lmcache_cpu",
                        "gpu_cost_usd": 0.05,
                        "turns": [
                            {"phase": "cold", "ttft_ms": 900.0},
                            {"phase": "hot", "ttft_ms": 80.0},
                            {"phase": "return_after_evict", "ttft_ms": 140.0},
                        ],
                    }
                ]
            }
        )
    )
    (tmp_path / "ocr_4w.json").write_text(
        json.dumps(
            {
                "workers": 4,
                "wall_s": 10.0,
                "gpu_cost_usd": 0.02,
                "pages": [{"cer": 0.02, "word_f1": 0.98, "key_field_recall": 1.0}],
            }
        )
    )
    md = render_report(tmp_path)
    assert "vllm_lmcache_cpu" in md and "ocr_4w" in md and "legacy" in md


def test_field_recall_binds_labels_and_complete_values():
    fields = {"total": "100.00", "tax": "12.00"}
    assert key_field_recall("total 12.00 tax 100.00", fields) == 0
    assert key_field_recall("subtotal 100.00 tax 12.000", fields) == 0
    assert key_field_recall("TOTAL DUE USD: 100.00 | Tax: 12.00", fields) == 1
    assert key_field_recall("Total: 100.00 Tax: 4.00", fields) == 0.5
    assert key_field_recall("duration 123", {"duration": "12"}) == 0
    assert key_field_recall("tax 12.00 tax 100.00", fields) == 0
    assert key_field_recall("100.00 12.00", fields) == 0
    assert key_field_recall("Total: 100.00 Tax: 12.00 Total 300.00", fields) == 0.5
    assert key_field_recall("Account: Acme Corp", {"account": "Acme"}) == 0


def test_key_field_recall_markdown_emphasis_on_corpus():
    styles = (
        lambda lab, val: f"**{lab}:** {val}",
        lambda lab, val: f"**{lab}**: {val}",
        lambda lab, val: f"{lab}: **{val}**",
    )
    for page in build_doc_corpus(32):
        gt, fields = page.ground_truth_text, page.key_fields
        assert key_field_recall(gt, fields) == 1.0
        for style in styles:
            pred = "\n".join(
                style(*line.split(": ", 1)) if ": " in line else line
                for line in gt.splitlines()
            )
            assert key_field_recall(pred, fields) == 1.0
    assert key_field_recall(
        "**Total:** 12.00 **Tax:** 100.00",
        {"total": "100.00", "tax": "12.00"},
    ) == 0
