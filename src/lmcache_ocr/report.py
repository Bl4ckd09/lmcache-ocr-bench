"""FDE Markdown report generator for Track A (LMCache TTFT) and Track B (Parallel Batch OCR)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from lmcache_ocr.metrics import percentile

GPT4O_VISION_USD_PER_1K_PAGES = 4.00  # ~1k input vision tokens + 400 output tokens per page


def render_report(results_dir: Path) -> str:
    lines: list[str] = []

    v2_path = results_dir / "lmcache_ttft_v2.json"
    v1_path = results_dir / "lmcache_ttft.json"
    is_v2 = v2_path.exists()
    lmcache_path = v2_path if is_v2 else v1_path
    if lmcache_path.exists():
        data = json.loads(lmcache_path.read_text())
        lines.append("## Track A: Multi-tenant Agent KV Offload (vLLM + LMCache)")
        lines.append("")
        lines.append(
            "| Arm | Cold TTFT ms | Hot TTFT ms | Post-evict Return ms | Return cached tokens | GPU $ |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|")
        arms = data.get("arms", [])
        for arm in arms:
            turns = arm["turns"]
            cold = percentile([t["ttft_ms"] for t in turns if t["phase"] == "cold"], 0.5)
            hot = percentile([t["ttft_ms"] for t in turns if t["phase"] == "hot"], 0.5)
            if is_v2:
                seen: set[str] = set()
                ret_turns = []
                for t in turns:
                    if t["phase"] != "return_after_evict" or t["tenant_id"] in seen:
                        continue
                    seen.add(t["tenant_id"])
                    ret_turns.append(t)
            else:
                ret_turns = [t for t in turns if t["phase"] == "return_after_evict"]
            ret = percentile([t["ttft_ms"] for t in ret_turns], 0.5)
            if ret_turns and all("cached_tokens" in t for t in ret_turns):
                cached = f"{percentile([t['cached_tokens'] for t in ret_turns], 0.5):.0f}"
            else:
                cached = "-"
            lines.append(
                f"| {arm['arm']} | {cold:.0f} | {hot:.0f} | {ret:.0f} | {cached} | ${arm['gpu_cost_usd']:.3f} |"
            )
        if is_v2:
            cold_arm = next((a for a in arms if a["arm"] == "cold_no_prefix"), None)
            if cold_arm is not None:
                cold_ids = {t["turn_id"]: t.get("output_token_ids") for t in cold_arm["turns"]}
                mismatched = [
                    arm["arm"]
                    for arm in arms
                    if arm["arm"] != "cold_no_prefix"
                    and any(
                        t.get("output_token_ids") != cold_ids.get(t["turn_id"])
                        for t in arm["turns"]
                    )
                ]
                if mismatched:
                    lines.append(
                        "Output token mismatch vs cold_no_prefix: " + ", ".join(mismatched)
                    )
            gpu_prefix = next((a for a in arms if a.get("arm") == "vllm_gpu_prefix"), None)
            if gpu_prefix is not None:
                seen_gpu: set[str] = set()
                for t in gpu_prefix.get("turns") or []:
                    if t.get("phase") != "return_after_evict":
                        continue
                    tenant_id = t.get("tenant_id")
                    if tenant_id in seen_gpu:
                        continue
                    seen_gpu.add(tenant_id)
                    cached = t.get("cached_tokens")
                    prompt = t.get("prompt_tokens")
                    if cached is None or prompt is None:
                        continue
                    if cached > prompt * 0.5:
                        lines.append(
                            "INVALID: tenants were not evicted from the GPU cache, so return times do not measure offload."
                        )
                        break
        lines.append("")

    ocr_files = sorted(results_dir.glob("ocr_*.json"))
    if ocr_files:
        lines.append("## Track B: Parallel Batch OCR Fan-out (Modal L40S)")
        lines.append("")
        lines.append("| Run | Field metric | Workers | Pages | Wall s | Pages/s | $/1k pages | CER | Word F1 | Key-Field % |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for f in ocr_files:
            d = json.loads(f.read_text())
            rows = d["pages"]
            n = len(rows)
            wall_s = d["wall_s"]
            pps = n / wall_s if wall_s > 0 else 0.0
            cost_per_1k = (d["gpu_cost_usd"] / n) * 1000.0 if n > 0 else 0.0
            avg_cer = sum(r["cer"] for r in rows) / n if n else 0.0
            avg_f1 = sum(r["word_f1"] for r in rows) / n if n else 0.0
            avg_kf = sum(r["key_field_recall"] for r in rows) / n if n else 0.0
            lines.append(
                f"| {f.stem} | {d.get('field_metric', 'legacy')} | {d['workers']} | {n} | {wall_s:.1f} | {pps:.2f} | "
                f"${cost_per_1k:.2f} | {avg_cer:.3f} | {avg_f1:.3f} | {avg_kf * 100:.1f}% |"
            )
        lines.append("")
        lines.append(
            f"FDE cost anchor: Frontier Vision API ~${GPT4O_VISION_USD_PER_1K_PAGES:.2f}/1k pages."
        )

    if not lines:
        return f"No benchmark JSON files found in {results_dir}."
    return "\n".join(lines)


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results")
    print(render_report(target))
