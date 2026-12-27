# Results: Multi-Tenant Agent KV Offload & Parallel Batch OCR on Modal L40S

> Updated 27 December 2026. Track A was rerun with a real LMCache arm. Track B was rerun with a scorer that requires each key field's label and value together. The first scorer accepted a value anywhere on the page. Both give 93.7% on the new transcriptions.

Two enterprise FDE serving benchmarks run on Modal L40S (`$1.99/hr`, `test-for-sun`). Total GPU spend across both tracks and the OCR rerun: **$0.62**.

## Track A: Multi-Tenant Agent KV Offload (`Qwen/Qwen2.5-7B-Instruct`, vLLM 0.33.0)

Workload: 6 tenants with prompts of 11,060 to 11,229 tokens (67,030 in total). The GPU KV cache is capped at 58,144 tokens with `kv_cache_memory_bytes`. Tenant 0 runs cold, repeats hot and is evicted by tenants 1 to 5. Tenants 0 and 1 then return.

| Arm | Cold TTFT ms | Hot TTFT ms | Post-Eviction Return ms | Return Speedup | Cached tokens on return | GPU $ |
|---|---:|---:|---:|---:|---:|---:|
| `cold_no_prefix` | 916 | 931 | 940 | 1.0x | 0 | $0.057 |
| `vllm_gpu_prefix` (GPU only) | 904 | 61 | 775 | 1.2x | 2,336 | $0.055 |
| `vllm_cpu_offload` (vLLM connector, 16 GB CPU RAM) | 904 | 63 | 94 | 10.0x | 11,216 | $0.063 |
| `lmcache_cpu_offload` (LMCache 0.5.9, 16 GB CPU RAM) | 908 | 70 | 88 | 10.7x | 11,008 | $0.060 |

Both CPU offload options restored an evicted prefix in under 100 ms. The GPU-only cache took about 775 ms. LMCache returned in 88 ms on both evicted tenants, and vLLM's own connector in 89 and 94 ms. With one run and two return requests per arm, that gap is too small to rank them.

Return times use only the first return of each tenant, because a second return hits the GPU cache again. With two values, the table shows the higher one.

LMCache 0.5.9 removed the `vllm_v1_adapter` module that vLLM 0.33.0's built-in LMCache connector imports. This arm loads LMCache's own multiprocess connector through `kv_connector_module_path`.

Checks on this run:

- The cached token counts show that both offload arms restored nearly the whole prompt. The GPU-only arm kept about a fifth of it.
- After the timed requests, each arm answered a new question about an evicted tenant. All four gave the same correct answer, token for token.
- An earlier LMCache run is excluded. It set only `gpu_memory_utilization=0.42`, which gave an 81,600-token cache on that run, so nothing was evicted. The report now marks such a run as invalid.
- The four arms ran at the same time on separate L40S containers. `results/lmcache_ttft_v2.json` joins their outputs.

The first version of this benchmark is in `results/lmcache_ttft.json`. It had no LMCache arm and measured 87 ms for vLLM's connector as the median of all three return requests.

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
