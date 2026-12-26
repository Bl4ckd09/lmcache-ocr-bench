# Results: Multi-Tenant Agent KV Offload & Parallel Batch OCR on Modal L40S

Two enterprise FDE serving benchmarks run on Modal L40S (`$1.99/hr`, `test-for-sun`). Total GPU spend across both tracks: **$0.22**.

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
| `ocr_1w` | 1 | 32 | 131.9 | 0.24 | $2.13 | 0.084 | 0.916 | 93.7% |
| `ocr_4w` | 4 | 32 | **74.3** | **0.43** | **$1.86** | 0.084 | 0.916 | 93.7% |

**FDE takeaway:** Fanning out across 4 Modal L40S workers via `.map()` cut wall time 1.8x (including cold container startup) and hit **$1.86 / 1k pages** vs ~$4.00/1k pages for a frontier Vision API (~2.15x cheaper), with 93.7% key-field exact recall and zero failed jobs. Larger batches (500+ pages) amortize container startup further toward ~$1.00-$1.30/1k pages.

## Reproduce

```bash
uv run --extra dev pytest -v
PYTHONPATH=src modal-pick run modal_app.py --mode lmcache
PYTHONPATH=src modal-pick run modal_app.py --mode ocr --workers 1 --pages 32
PYTHONPATH=src modal-pick run modal_app.py --mode ocr --workers 4 --pages 32
PYTHONPATH=src uv run python -m lmcache_ocr.report results/
```
