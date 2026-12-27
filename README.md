# lmcache-ocr-bench

> Updated 27 December 2026. Track A was rerun with a real LMCache arm. Track B was rerun with a scorer that requires each key field's label and value together. The first scorer accepted a value anywhere on the page. Both give 93.7% on the new transcriptions.

Two enterprise FDE GPU serving benchmarks run on Modal L40S (`$1.99/hr`, $0.62 total GPU spend). Full methodology and takeaways live in [RESULTS.md](RESULTS.md).

## Key Results

### Track A: Multi-Tenant Agent KV Offload (`Qwen/Qwen2.5-7B-Instruct`, vLLM 0.33.0)
6 tenants with prompts of about 11,000 tokens (67,030 in total) and a GPU KV cache capped at 58,144 tokens:

| Arm | Cold TTFT ms | Hot TTFT ms | Post-Eviction Return ms | Return Speedup | Cached tokens on return | GPU $ |
|---|---:|---:|---:|---:|---:|---:|
| `cold_no_prefix` | 916 | 931 | 940 | 1.0x | 0 | $0.057 |
| `vllm_gpu_prefix` (GPU only) | 904 | 61 | 775 | 1.2x | 2,336 | $0.055 |
| `vllm_cpu_offload` (vLLM connector, 16 GB CPU RAM) | 904 | 63 | 94 | 10.0x | 11,216 | $0.063 |
| `lmcache_cpu_offload` (LMCache 0.5.9, 16 GB CPU RAM) | 908 | 70 | 88 | 10.7x | 11,008 | $0.060 |

Both CPU offload options restored an evicted prefix in under 100 ms. The GPU-only cache took about 775 ms. LMCache returned in 88 ms on both evicted tenants, and vLLM's own connector in 89 and 94 ms. With one run and two return requests per arm, that gap is too small to rank them.

LMCache 0.5.9 removed the `vllm_v1_adapter` module that vLLM 0.33.0's built-in LMCache connector imports. This arm loads LMCache's own multiprocess connector through `kv_connector_module_path`.

### Track B: Parallel Batch OCR Fan-out (`Qwen/Qwen2.5-VL-3B-Instruct`, 32 enterprise docs)

| Run | Workers | Pages | Wall s | Pages/s | $/1k pages | CER | Word F1 | Key-Field % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ocr_labeled_v2_1w` | 1 | 32 | 86.6 | 0.37 | $1.36 | 0.084 | 0.916 | 93.7% |
| `ocr_labeled_v2_4w` | 4 | 32 | **37.0** | **0.86** | $1.72 | 0.084 | 0.916 | 93.7% |

Four workers cut wall time 2.3x, from 86.6 to 37.0 seconds, and cost 26% more per page because each worker loads the model. In the first run, four workers were cheaper than one ($1.86 vs $2.13), so container startup and model loading move these costs from run to run. No other OCR service was measured.

All six missed fields come from three of the eight financial pages. On those pages the model transcribed the metrics table and skipped the heading, business unit and quarter. Every field on the invoices, contracts and postmortems was correct.

## Quickstart

Install [uv](https://docs.astral.sh/uv/) and use Python 3.11 or newer. The tests and report run locally. To run the benchmarks, install the [Modal CLI](https://modal.com/docs/guide), run `modal setup`, and use a workspace with L40S access. GPU runs incur charges.

```bash
uv run --locked --extra dev pytest -v
PYTHONPATH=src uv run --locked python -m lmcache_ocr.report results/

# GPU benchmarks
PYTHONPATH=src modal run modal_app.py --mode lmcache
PYTHONPATH=src modal run modal_app.py --mode ocr --workers 1 --pages 32
PYTHONPATH=src modal run modal_app.py --mode ocr --workers 4 --pages 32
```

The tenant traces and OCR documents are generated from fixed inputs. No customer records or real session logs are included.

## License

[MIT](LICENSE)
