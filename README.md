# lmcache-ocr-bench

> Updated 27 December 2026. Track B was rerun with a scorer that requires each key field's label and value together. The first scorer accepted a value anywhere on the page. Both give 93.7% on the new transcriptions.

Two enterprise FDE GPU serving benchmarks run on Modal L40S (`$1.99/hr`, $0.32 total GPU spend). Full methodology and takeaways live in [RESULTS.md](RESULTS.md).

## Key Results

### Track A: Multi-Tenant Agent KV Offload (`Qwen/Qwen2.5-7B-Instruct`, vLLM 0.33.0)
6 tenants x 11,060-token prefixes (`66,360` total tokens) vs a `58,144`-token GPU HBM KV cache:

| Arm | Cold TTFT ms | Hot TTFT ms | Post-Eviction Return ms | Return Speedup | GPU $ |
|---|---:|---:|---:|---:|---:|
| `cold_no_prefix` | 908 | 903 | 917 | 1.0x | $0.063 |
| `vllm_gpu_prefix` (GPU HBM only) | 922 | 70 | 785 | 1.2x | $0.012 |
| `vllm_cpu_offload` (16 GB CPU RAM) | 931 | 72 | **87** | **10.5x** | $0.017 |

*Note:* Used vLLM 0.33.0's native `OffloadingConnector` (`CPUOffloadingSpec`, 16 GB `/dev/shm` mmap) because `lmcache 0.5.9` removed `vllm_v1_adapter`.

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
