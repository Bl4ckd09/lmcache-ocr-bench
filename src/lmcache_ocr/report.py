"""FDE Markdown report generator for Track A (LMCache TTFT) and Track B (Parallel Batch OCR)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from lmcache_ocr.metrics import percentile

GPT4O_VISION_USD_PER_1K_PAGES = 4.00  # ~1k input vision tokens + 400 output tokens per page


def render_report(results_dir: Path) -> str:
    lines: list[str] = []

    lmcache_path = results_dir / "lmcache_ttft.json"
    if lmcache_path.exists():
        data = json.loads(lmcache_path.read_text())
        lines.append("## Track A: Multi-tenant Agent KV Offload (vLLM + LMCache)")
        lines.append("")
        lines.append("| Arm | Cold TTFT ms | Hot TTFT ms | Post-evict Return ms | GPU $ |")
        lines.append("|---|---:|---:|---:|---:|")
        for arm in data.get("arms", []):
            turns = arm["turns"]
            cold = percentile([t["ttft_ms"] for t in turns if t["phase"] == "cold"], 0.5)
            hot = percentile([t["ttft_ms"] for t in turns if t["phase"] == "hot"], 0.5)
            ret = percentile([t["ttft_ms"] for t in turns if t["phase"] == "return_after_evict"], 0.5)
            lines.append(
                f"| {arm['arm']} | {cold:.0f} | {hot:.0f} | {ret:.0f} | ${arm['gpu_cost_usd']:.3f} |"
            )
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
