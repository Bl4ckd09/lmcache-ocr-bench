"""Modal L40S runners for Track A (vLLM + LMCache multi-tenant KV offload) and Track B (parallel batch OCR).

Usage:
    PYTHONPATH=src modal-pick run modal_app.py --mode lmcache
    PYTHONPATH=src modal-pick run modal_app.py --mode ocr --workers 1
    PYTHONPATH=src modal-pick run modal_app.py --mode ocr --workers 4
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import modal

APP_NAME = "lmcache-ocr-bench"
app = modal.App(APP_NAME)

hf_cache = modal.Volume.from_name("lmcache-ocr-hf-cache", create_if_missing=True)

L40S_RATE_PER_HR = 1.99
LLM_MODEL = "Qwen/Qwen2.5-7B-Instruct"
OCR_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"

lmcache_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.11")
    .pip_install(
        "vllm>=0.8.5",
        "lmcache>=0.2.1",
        "pillow>=10.0",
    )
    .add_local_python_source("lmcache_ocr")
)

ocr_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "torchvision==0.20.1",
        "transformers>=4.49.0,<5.0.0",
        "accelerate>=1.2.0",
        "qwen-vl-utils>=0.0.10",
        "pillow>=10.0",
    )
    .add_local_python_source("lmcache_ocr")
)


@app.function(
    image=lmcache_image,
    gpu="L40S",
    memory=32768,
    timeout=1800,
    volumes={"/root/.cache/huggingface": hf_cache},
)
def run_lmcache_arm(arm: str, num_tenants: int = 6, target_words: int = 1500) -> dict:
    """Benchmark TTFT across cold, hot, evict_fill, and return_after_evict turns on one L40S."""
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig
    from lmcache_ocr.traces import build_multitenant_workload

    t0_arm = time.perf_counter()
    turns = build_multitenant_workload(num_tenants=num_tenants, target_words=target_words)

    kwargs: dict = {
        "model": LLM_MODEL,
        "dtype": "bfloat16",
        "max_model_len": 12288,
        "gpu_memory_utilization": 0.42,  # Constrains GPU KV cache so 6x ~7.5k-tok tenants trigger HBM eviction
        "enforce_eager": True,
    }

    if arm == "cold_no_prefix":
        kwargs["enable_prefix_caching"] = False
    elif arm == "vllm_gpu_prefix":
        kwargs["enable_prefix_caching"] = True
    elif arm == "vllm_cpu_offload":
        kwargs["enable_prefix_caching"] = True
        kwargs["kv_transfer_config"] = KVTransferConfig(
            kv_connector="OffloadingConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "cpu_bytes_to_use": 16 * (1 << 30),
                "spec_name": "CPUOffloadingSpec",
            },
        )
    else:
        raise ValueError(f"Unknown arm: {arm}")

    llm = LLM(**kwargs)
    # Warm up engine with a tiny prompt so CUDA kernels are initialized
    llm.generate(["Hello"], SamplingParams(temperature=0.0, max_tokens=1), use_tqdm=False)

    ttft_params = SamplingParams(temperature=0.0, max_tokens=1)
    turn_results = []
    for turn in turns:
        t0 = time.perf_counter()
        out = llm.generate([turn.prompt], ttft_params, use_tqdm=False)[0]
        ttft_ms = (time.perf_counter() - t0) * 1000.0
        prompt_toks = len(out.prompt_token_ids)
        turn_results.append(
            {
                "turn_id": turn.turn_id,
                "tenant_id": turn.tenant_id,
                "phase": turn.phase,
                "prompt_tokens": prompt_toks,
                "ttft_ms": round(ttft_ms, 1),
            }
        )

    elapsed_s = time.perf_counter() - t0_arm
    gpu_cost = round((elapsed_s / 3600.0) * L40S_RATE_PER_HR, 4)
    hf_cache.commit()
    return {
        "arm": arm,
        "model": LLM_MODEL,
        "gpu": "L40S",
        "num_tenants": num_tenants,
        "elapsed_s": round(elapsed_s, 1),
        "gpu_cost_usd": gpu_cost,
        "turns": turn_results,
    }


@app.function(
    image=ocr_image,
    gpu="L40S",
    timeout=1200,
    volumes={"/root/.cache/huggingface": hf_cache},
)
def run_ocr_shard(shard_indices: list[int], total_pages: int = 32, model_id: str = OCR_MODEL) -> dict:
    """Process one shard of deterministic document PNGs on a single Modal L40S worker."""
    import io
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from lmcache_ocr.docs import build_doc_corpus
    from lmcache_ocr.metrics import char_error_rate, key_field_recall, word_f1

    t0_worker = time.perf_counter()
    corpus = build_doc_corpus(n_pages=total_pages)
    shard = [corpus[i] for i in shard_indices]

    processor = AutoProcessor.from_pretrained(model_id)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="auto"
    )
    model.eval()
    t_load = time.perf_counter() - t0_worker

    prompt_text = (
        "Transcribe all text and table values from this document image into plain text/Markdown. "
        "Preserve exact numbers, IDs, and dollar amounts."
    )
    page_results = []
    t0_infer = time.perf_counter()

    for item in shard:
        img = Image.open(io.BytesIO(item.png_bytes)).convert("RGB")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[img], padding=True, return_tensors="pt").to(model.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=384, do_sample=False)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        gen_trimmed = gen[:, inputs["input_ids"].shape[1] :]
        pred = processor.batch_decode(gen_trimmed, skip_special_tokens=True)[0]

        gt = item.ground_truth_text
        kf = item.key_fields
        page_results.append(
            {
                "doc_id": item.doc_id,
                "doc_type": item.doc_type,
                "latency_ms": round(dt_ms, 1),
                "cer": round(char_error_rate(pred, gt), 4),
                "word_f1": round(word_f1(pred, gt), 4),
                "key_field_recall": round(key_field_recall(pred, kf), 4),
                "pred": pred,
            }
        )

    infer_s = time.perf_counter() - t0_infer
    total_s = time.perf_counter() - t0_worker
    hf_cache.commit()
    return {
        "load_s": round(t_load, 1),
        "infer_s": round(infer_s, 1),
        "total_s": round(total_s, 1),
        "gpu_cost_usd": round((total_s / 3600.0) * L40S_RATE_PER_HR, 4),
        "pages": page_results,
    }


@app.local_entrypoint()
def main(mode: str = "lmcache", workers: int = 4, pages: int = 32):
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)

    if mode == "lmcache":
        arms = []
        for arm_name in ("cold_no_prefix", "vllm_gpu_prefix", "vllm_cpu_offload"):
            print(f"Running Track A arm: {arm_name}...")
            res = run_lmcache_arm.remote(arm=arm_name)
            arms.append(res)
            print(f"  done {arm_name} | elapsed={res['elapsed_s']}s | cost=${res['gpu_cost_usd']:.4f}")
        path = out_dir / "lmcache_ttft.json"
        path.write_text(json.dumps({"arms": arms}, indent=2))
        print(f"Saved {path}")
    elif mode == "ocr":
        indices = list(range(pages))
        shards = [indices[i::workers] for i in range(workers) if indices[i::workers]]
        t0_wall = time.perf_counter()
        shard_results = list(run_ocr_shard.map(shards, kwargs={"total_pages": pages}))
        wall_s = time.perf_counter() - t0_wall

        all_pages = [p for sr in shard_results for p in sr["pages"]]
        total_gpu_cost = round(sum(sr["gpu_cost_usd"] for sr in shard_results), 4)
        out = {
            "workers": len(shards),
            "field_metric": "labeled_v2",
            "model": OCR_MODEL,
            "gpu": "L40S",
            "wall_s": round(wall_s, 1),
            "gpu_cost_usd": total_gpu_cost,
            "shards": [{k: v for k, v in sr.items() if k != "pages"} for sr in shard_results],
            "pages": all_pages,
        }
        path = out_dir / f"ocr_labeled_v2_{len(shards)}w.json"
        path.write_text(json.dumps(out, indent=2))
        print(f"Saved {path} | workers={len(shards)} | wall={wall_s:.1f}s | cost=${total_gpu_cost:.4f}")
    else:
        raise ValueError(f"Unknown mode: {mode}")
