"""Local unit tests for traces, synthetic doc rendering, OCR metrics, and report."""

from __future__ import annotations

import json
from pathlib import Path

from lmcache_ocr.docs import build_doc_corpus
from lmcache_ocr.metrics import char_error_rate, key_field_recall, word_f1
from lmcache_ocr.report import render_report
from lmcache_ocr.traces import build_multitenant_workload, build_verify_turn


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


def test_verify_turn_unique_to_tenant_2_and_shares_prefix():
    turns = build_multitenant_workload(num_tenants=6, target_words=1000)
    verify = build_verify_turn(target_words=1000)
    assert verify.tenant_id == "tenant_02"
    assert verify.phase == "verify"
    assert verify.turn_id not in {t.turn_id for t in turns}
    assert all(t.prompt != verify.prompt for t in turns)
    t2 = next(t for t in turns if t.tenant_id == "tenant_02")
    assert verify.prompt.split("User:")[0] == t2.prompt.split("User:")[0]
    t0 = next(t for t in turns if t.tenant_id == "tenant_00")
    assert verify.prompt.split("User:")[0] != t0.prompt.split("User:")[0]
    assert "T02-ACC-0012" in verify.prompt
    assert {t.phase for t in turns} == {"cold", "hot", "evict_fill", "return_after_evict"}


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
    assert "Return cached tokens" in md and "| - |" in md


def _v2_arm(name: str, returns: list[tuple[str, str, float, int]], token_ids: list[int]) -> dict:
    turns = [
        {"turn_id": "t0_cold", "tenant_id": "tenant_00", "phase": "cold", "ttft_ms": 900.0,
         "cached_tokens": 0, "output_token_ids": token_ids},
        {"turn_id": "t0_hot_1", "tenant_id": "tenant_00", "phase": "hot", "ttft_ms": 80.0,
         "cached_tokens": 100, "output_token_ids": token_ids},
    ]
    for turn_id, tenant_id, ttft_ms, cached in returns:
        turns.append(
            {
                "turn_id": turn_id,
                "tenant_id": tenant_id,
                "phase": "return_after_evict",
                "ttft_ms": ttft_ms,
                "cached_tokens": cached,
                "output_token_ids": token_ids,
            }
        )
    return {"arm": name, "gpu_cost_usd": 0.05, "turns": turns}


def test_report_prefers_v2_and_falls_back_to_v1(tmp_path: Path):
    v1 = {
        "arms": [
            {
                "arm": "v1_only_arm",
                "gpu_cost_usd": 0.05,
                "turns": [
                    {"phase": "cold", "ttft_ms": 900.0},
                    {"phase": "hot", "ttft_ms": 80.0},
                    {"phase": "return_after_evict", "ttft_ms": 140.0},
                ],
            }
        ]
    }
    (tmp_path / "lmcache_ttft.json").write_text(json.dumps(v1))
    md_v1 = render_report(tmp_path)
    assert "v1_only_arm" in md_v1 and "| - |" in md_v1

    returns = [("t0_return_1", "tenant_00", 200.0, 10), ("t1_return_1", "tenant_01", 180.0, 90)]
    (tmp_path / "lmcache_ttft_v2.json").write_text(
        json.dumps({"arms": [_v2_arm("v2_only_arm", returns, [1])]})
    )
    md_v2 = render_report(tmp_path)
    assert "v2_only_arm" in md_v2 and "v1_only_arm" not in md_v2


def test_report_v2_uses_first_return_turn_per_tenant(tmp_path: Path):
    # t0_return_2 is a GPU hit after t0_return_1 reloaded the prefix.
    returns = [
        ("t0_return_1", "tenant_00", 200.0, 10),
        ("t0_return_2", "tenant_00", 40.0, 50),
        ("t1_return_1", "tenant_01", 180.0, 90),
    ]
    (tmp_path / "lmcache_ttft_v2.json").write_text(
        json.dumps({"arms": [_v2_arm("lmcache_cpu_offload", returns, [7])]})
    )
    md = render_report(tmp_path)
    # First-return TTFT median of 200 and 180 is 200. All three returns would yield 180.
    # First-return cached-token median of 10 and 90 is 90. All three would yield 50.
    assert "| 200 | 90 |" in md
    assert "| 180 |" not in md


def test_report_v2_notes_output_token_mismatch(tmp_path: Path):
    returns = [("t0_return_1", "tenant_00", 200.0, 10), ("t1_return_1", "tenant_01", 180.0, 90)]
    (tmp_path / "lmcache_ttft_v2.json").write_text(
        json.dumps(
            {
                "arms": [
                    _v2_arm("cold_no_prefix", returns, [1, 2]),
                    _v2_arm("lmcache_cpu_offload", returns, [1, 9]),
                ]
            }
        )
    )
    md = render_report(tmp_path)
    assert "Output token mismatch vs cold_no_prefix: lmcache_cpu_offload" in md


def test_report_v2_mismatch_includes_verify_turn(tmp_path: Path):
    returns = [("t0_return_1", "tenant_00", 200.0, 10), ("t1_return_1", "tenant_01", 180.0, 90)]
    cold = _v2_arm("cold_no_prefix", returns, [1, 2])
    other = _v2_arm("lmcache_cpu_offload", returns, [1, 2])
    cold["turns"].append(
        {
            "turn_id": "t2_verify",
            "tenant_id": "tenant_02",
            "phase": "verify",
            "ttft_ms": None,
            "cached_tokens": 0,
            "prompt_tokens": 1000,
            "output_token_ids": [1, 2, 3],
            "output_text": "ok",
        }
    )
    other["turns"].append(
        {
            "turn_id": "t2_verify",
            "tenant_id": "tenant_02",
            "phase": "verify",
            "ttft_ms": None,
            "cached_tokens": 0,
            "prompt_tokens": 1000,
            "output_token_ids": [1, 2, 9],
            "output_text": "bad",
        }
    )
    (tmp_path / "lmcache_ttft_v2.json").write_text(json.dumps({"arms": [cold, other]}))
    md = render_report(tmp_path)
    assert "Output token mismatch vs cold_no_prefix: lmcache_cpu_offload" in md


def test_report_v2_invalid_when_gpu_prefix_first_return_cached_above_half(tmp_path: Path):
    returns = [("t0_return_1", "tenant_00", 200.0, 600), ("t1_return_1", "tenant_01", 180.0, 10)]
    arm = _v2_arm("vllm_gpu_prefix", returns, [7])
    for t in arm["turns"]:
        if t["phase"] == "return_after_evict":
            t["prompt_tokens"] = 1000
    (tmp_path / "lmcache_ttft_v2.json").write_text(json.dumps({"arms": [arm]}))
    md = render_report(tmp_path)
    assert (
        "INVALID: tenants were not evicted from the GPU cache, so return times do not measure offload."
        in md
    )


def test_report_v2_no_invalid_when_gpu_prefix_first_return_cached_at_or_below_half(tmp_path: Path):
    returns = [
        ("t0_return_1", "tenant_00", 200.0, 500),
        ("t0_return_2", "tenant_00", 40.0, 900),
        ("t1_return_1", "tenant_01", 180.0, 10),
    ]
    arm = _v2_arm("vllm_gpu_prefix", returns, [7])
    for t in arm["turns"]:
        if t["phase"] == "return_after_evict":
            t["prompt_tokens"] = 1000
    (tmp_path / "lmcache_ttft_v2.json").write_text(json.dumps({"arms": [arm]}))
    md = render_report(tmp_path)
    assert "INVALID: tenants were not evicted from the GPU cache" not in md


def test_report_v2_invalid_check_handles_missing_keys(tmp_path: Path):
    returns = [("t0_return_1", "tenant_00", 200.0, 900), ("t1_return_1", "tenant_01", 180.0, 90)]
    arm = _v2_arm("vllm_gpu_prefix", returns, [7])
    (tmp_path / "lmcache_ttft_v2.json").write_text(json.dumps({"arms": [arm]}))
    md = render_report(tmp_path)
    assert "vllm_gpu_prefix" in md
    assert "INVALID: tenants were not evicted from the GPU cache" not in md


def test_report_v2_verify_turn_null_ttft_does_not_break(tmp_path: Path):
    returns = [("t0_return_1", "tenant_00", 200.0, 10), ("t1_return_1", "tenant_01", 180.0, 90)]
    arm = _v2_arm("lmcache_cpu_offload", returns, [7])
    arm["turns"].append(
        {
            "turn_id": "t2_verify",
            "tenant_id": "tenant_02",
            "phase": "verify",
            "ttft_ms": None,
            "cached_tokens": 0,
            "prompt_tokens": 1000,
            "output_token_ids": [7],
            "output_text": "ok",
        }
    )
    (tmp_path / "lmcache_ttft_v2.json").write_text(json.dumps({"arms": [arm]}))
    md = render_report(tmp_path)
    assert "lmcache_cpu_offload" in md and "| 200 |" in md


def test_report_old_file_still_renders(tmp_path: Path):
    (tmp_path / "lmcache_ttft.json").write_text(
        json.dumps(
            {
                "arms": [
                    {
                        "arm": "vllm_cpu_offload",
                        "gpu_cost_usd": 0.017,
                        "turns": [
                            {"phase": "cold", "ttft_ms": 931.0},
                            {"phase": "hot", "ttft_ms": 72.0},
                            {"turn_id": "t0_return_1", "phase": "return_after_evict", "ttft_ms": 98.5},
                            {"turn_id": "t0_return_2", "phase": "return_after_evict", "ttft_ms": 55.0},
                            {"turn_id": "t1_return_1", "phase": "return_after_evict", "ttft_ms": 86.7},
                        ],
                    }
                ]
            }
        )
    )
    md = render_report(tmp_path)
    # Old files keep the all-return median: sorted 55.0, 86.7, 98.5 -> 87.
    assert "vllm_cpu_offload" in md and "| 87 |" in md and "| - |" in md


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
