# lmcache-ocr-bench

Two enterprise FDE GPU serving benchmarks run on Modal L40S (`$1.99/hr`, $0.22 total GPU spend). Full methodology and takeaways live in [RESULTS.md](RESULTS.md).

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
| `ocr_1w` | 1 | 32 | 131.9 | 0.24 | $2.13 | 0.084 | 0.916 | 93.7% |
| `ocr_4w` | 4 | 32 | **74.3** | **0.43** | **$1.86** | 0.084 | 0.916 | 93.7% |

4x parallel Modal L40S `.map()` workers cut wall time 1.8x and ran ~2.15x cheaper than a ~$4.00/1k-page frontier Vision API with zero failed jobs.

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
