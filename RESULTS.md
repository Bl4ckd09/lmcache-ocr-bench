# Results: Multi-Tenant Agent KV Offload & Parallel Batch OCR on Modal L40S

> Updated 27 December 2026. Track B was rerun with a scorer that requires each key field's label and value together. The first scorer accepted a value anywhere on the page. Both give 93.7% on the new transcriptions.

Two enterprise FDE serving benchmarks run on Modal L40S (`$1.99/hr`, `test-for-sun`). Total GPU spend across both tracks and the OCR rerun: **$0.32**.

## Track A: Multi-Tenant Agent KV Offload (`Qwen/Qwen2.5-7B-Instruct`, vLLM 0.33.0)

Workload: 6 distinct tenants x **11,060 prompt tokens** each (`66,360` total prefix tokens) against a constrained `58,144`-token GPU HBM KV cache (`gpu_memory_utilization=0.42`, `max_model_len=12288`). Tenant 0 runs cold, repeats hot, gets evicted from GPU HBM by Tenants 1-5, then Tenant 0 and Tenant 1 return.

| Arm | Cold TTFT ms | Hot TTFT ms | Post-Eviction Return ms | Return Speedup | GPU $ |
|---|---:|---:|---:|---:|---:|
| `cold_no_prefix` | 908 | 903 | 917 | 1.0x | $0.063 |
| `vllm_gpu_prefix` (GPU HBM only) | 922 | 70 | 785 | 1.2x | $0.012 |
| `vllm_cpu_offload` (16 GB CPU RAM) | 931 | 72 | **87** | **10.5x** | $0.017 |

**FDE takeaway:** GPU-only prefix caching collapses once active tenant prefixes exceed HBM (70 ms -> 785 ms on return). Adding 16 GB CPU RAM KV offload (`OffloadingConnector` / `CPUOffloadingSpec`) keeps post-eviction TTFT at **87-99 ms** (**9.0x faster** than GPU-only prefix cache, **10.5x faster** than cold prefill) with only ~10-20 ms overhead over a hot HBM hit.

*Note:* `lmcache 0.5.9` removed `lmcache.integration.vllm.vllm_v1_adapter` expected by `vllm 0.33.0`, so Track A used vLLM 0.33.0's native `OffloadingConnector` (`CPUOffloadingSpec`, 16 GB `/dev/shm` mmap) for the CPU offload arm.

## Track B: Parallel Batch OCR Fan-out (`Qwen/Qwen2.5-VL-3B-Instruct`, 32 enterprise docs)

Workload: 32 deterministic synthetic enterprise documents (invoices, SaaS contracts, quarterly financial tables, incident postmortems) rendered to 1024x1280 PNGs with exact ground-truth text and key fields.

| Run | Workers | Pages | Wall s | Pages/s | $/1k pages | CER | Word F1 | Key-Field % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ocr_labeled_v2_1w` | 1 | 32 | 86.6 | 0.37 | $1.36 | 0.084 | 0.916 | 93.7% |
| `ocr_labeled_v2_4w` | 4 | 32 | **37.0** | **0.86** | $1.72 | 0.084 | 0.916 | 93.7% |

Four workers cut wall time 2.3x, from 86.6 to 37.0 seconds, and cost 26% more per page because each worker loads the model. In the first run, four workers were cheaper than one ($1.86 vs $2.13), so container startup and model loading move these costs from run to run. No other OCR service was measured.

All six missed fields come from three of the eight financial pages. On those pages the model transcribed the metrics table and skipped the heading, business unit and quarter. Every field on the invoices, contracts and postmortems was correct.

## Reproduce

```bash
uv run --extra dev pytest -v
PYTHONPATH=src modal-pick run modal_app.py --mode lmcache
PYTHONPATH=src modal-pick run modal_app.py --mode ocr --workers 1 --pages 32
PYTHONPATH=src modal-pick run modal_app.py --mode ocr --workers 4 --pages 32
PYTHONPATH=src uv run python -m lmcache_ocr.report results/
```
