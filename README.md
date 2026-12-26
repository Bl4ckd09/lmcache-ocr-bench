# lmcache-ocr-bench

Two enterprise FDE GPU serving benchmarks on Modal L40S (`$1.99/hr`):

1. **Track A — Multi-tenant Agent KV Offload (vLLM + LMCache)**: Measures TTFT (cold, hot, and post-eviction return) on ~8k-token multi-tenant agent prefixes across `cold_no_prefix`, `vllm_gpu_prefix`, and `vllm_lmcache_cpu`.
2. **Track B — Parallel Batch OCR Fan-out**: Renders 32 deterministic enterprise documents (invoices, SaaS contracts, financial tables, incident reports) with exact ground truth, then benchmarks 1x vs 4x parallel Modal L40S VLM workers on pages/sec, $/1k pages, CER, Word F1, and key-field exact match.

## Quickstart

```bash
uv run --extra dev pytest -v
PYTHONPATH=src modal-pick run modal_app.py --mode lmcache
PYTHONPATH=src modal-pick run modal_app.py --mode ocr --workers 1
PYTHONPATH=src modal-pick run modal_app.py --mode ocr --workers 4
PYTHONPATH=src uv run python -m lmcache_ocr.report results/
```
