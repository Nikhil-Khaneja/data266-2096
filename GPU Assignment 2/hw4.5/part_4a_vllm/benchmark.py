"""HW4.a -- vLLM inference vs a plain Hugging Face pipeline baseline.

Runs inside the official vllm/vllm-openai Docker image (has vllm, torch,
transformers preinstalled). Uses a small causal LM (gpt2) from the Hub,
different from the BERT classifier used in part_4a_bert, plus one custom
prompt of our own.

Benchmarks:
- HF pipeline, batch size 1 (baseline)
- vLLM, batch sizes 1, 8, 32
Same total number of prompts (64) at every configuration, for a fair
throughput comparison. max_new_tokens fixed at 50 for all configurations.
"""
import csv
import json
import os
import time

import torch
from transformers import pipeline
from vllm import LLM, SamplingParams

MODEL_NAME = "gpt2"
MAX_NEW_TOKENS = 50
TOTAL_PROMPTS = 64
OUT_DIR = "/workspace/results/part_4a_vllm"

PROMPTS = [
    "The future of artificial intelligence is",
    "In a quiet village by the sea, the fishermen",
    "The quarterly earnings report showed that",
    "My favorite recipe for a rainy day is",
    "The history of the Roman Empire began when",
    "Scientists recently discovered that the ocean",
    "The best way to learn a new language is",
    "When the spaceship landed on the red planet,",
]


def build_prompt_list(total):
    prompts = []
    while len(prompts) < total:
        prompts.extend(PROMPTS)
    return prompts[:total]


def percentile(values, pct):
    values_sorted = sorted(values)
    index = int(round((pct / 100.0) * (len(values_sorted) - 1)))
    return values_sorted[index]


def summarize(name, latencies_seconds, total_tokens, total_wall_seconds, rows):
    p50 = percentile(latencies_seconds, 50) * 1000.0
    p95 = percentile(latencies_seconds, 95) * 1000.0
    tokens_per_sec = total_tokens / total_wall_seconds
    print(name, "tokens/sec:", tokens_per_sec, "p50_ms:", p50, "p95_ms:", p95)
    rows.append({
        "configuration": name,
        "tokens_per_sec": tokens_per_sec,
        "p50_latency_ms": p50,
        "p95_latency_ms": p95,
        "total_wall_seconds": total_wall_seconds,
        "total_requests": len(latencies_seconds),
    })


def run_hf_pipeline_baseline(prompts, rows):
    device = 0 if torch.cuda.is_available() else -1
    generator = pipeline("text-generation", model=MODEL_NAME, device=device)
    latencies = []
    total_tokens = 0
    start_all = time.time()
    for prompt in prompts:
        start = time.time()
        output = generator(prompt, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        elapsed = time.time() - start
        latencies.append(elapsed)
        generated_text = output[0]["generated_text"]
        total_tokens += len(generator.tokenizer(generated_text)["input_ids"])
    total_wall = time.time() - start_all
    summarize("HF pipeline, batch 1", latencies, total_tokens, total_wall, rows)
    del generator
    torch.cuda.empty_cache()


def run_vllm_at_batch_size(llm, prompts, batch_size, rows):
    sampling_params = SamplingParams(max_tokens=MAX_NEW_TOKENS, temperature=0.0)
    latencies = []
    total_tokens = 0
    start_all = time.time()
    for start_idx in range(0, len(prompts), batch_size):
        batch = prompts[start_idx:start_idx + batch_size]
        round_start = time.time()
        outputs = llm.generate(batch, sampling_params)
        round_elapsed = time.time() - round_start
        # vLLM processes a submitted batch together; we assign the whole
        # round's wall time to each request in it as the per-request
        # latency approximation (documented simplification -- true
        # per-request arrival/finish timestamps would need the async
        # engine API).
        for output in outputs:
            latencies.append(round_elapsed)
            total_tokens += len(output.outputs[0].token_ids)
    total_wall = time.time() - start_all
    summarize("vLLM, batch " + str(batch_size), latencies, total_tokens, total_wall, rows)


def run_custom_prompt_demo(llm):
    custom_prompt = "Write a one-sentence review of a GPU that can train BERT in under a minute:"
    sampling_params = SamplingParams(max_tokens=60, temperature=0.7)
    outputs = llm.generate([custom_prompt], sampling_params)
    generated = outputs[0].outputs[0].text
    print("custom prompt:", custom_prompt)
    print("generated:", generated)
    with open(os.path.join(OUT_DIR, "custom_prompt_demo.txt"), "w") as f:
        f.write("prompt: " + custom_prompt + "\n")
        f.write("generated: " + generated + "\n")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    prompts = build_prompt_list(TOTAL_PROMPTS)
    rows = []

    run_hf_pipeline_baseline(prompts, rows)

    llm = LLM(model=MODEL_NAME, gpu_memory_utilization=0.5)
    for batch_size in [1, 8, 32]:
        run_vllm_at_batch_size(llm, prompts, batch_size, rows)
    run_custom_prompt_demo(llm)

    csv_path = os.path.join(OUT_DIR, "serving_comparison.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(os.path.join(OUT_DIR, "config.json"), "w") as f:
        json.dump({
            "model_name": MODEL_NAME,
            "max_new_tokens": MAX_NEW_TOKENS,
            "total_prompts": TOTAL_PROMPTS,
        }, f, indent=2)
    print("done")


if __name__ == "__main__":
    main()
