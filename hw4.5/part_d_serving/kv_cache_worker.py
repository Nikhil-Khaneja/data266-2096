"""HW4.5 Part D -- one trial of the KV-cache-vs-context-length sweep.
Takes a context length as argv[1], builds a fresh vLLM engine sized for
it, runs batch size 8 at that context length, and prints peak GPU memory.
Run once per context length (in its own container) so a failure at one
length cannot corrupt the measurement of another -- same reasoning as
Part A's batch-size sweep.
"""
import subprocess
import sys

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
BATCH_SIZE = 8


def gpu_memory_used_gb():
    # vLLM's actual GPU work runs in a separate EngineCore subprocess, so
    # torch.cuda's in-process memory counters in this (main) process see
    # nothing -- query nvidia-smi directly instead, which reports real
    # device-wide usage regardless of which process allocated it.
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    )
    return float(out.stdout.strip().split("\n")[0]) / 1024.0


def main():
    context_length = int(sys.argv[1])

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    base_ids = tokenizer.encode("the quick brown fox jumps over the lazy dog ")
    token_ids = []
    while len(token_ids) < context_length:
        token_ids.extend(base_ids)
    token_ids = token_ids[:context_length]

    # Small, fixed utilization budget (not 0.85+) so vLLM's own upfront KV
    # cache pool allocation scales with context_length instead of always
    # claiming most of the card regardless of how long the context is.
    baseline_gb = gpu_memory_used_gb()
    llm = LLM(model=MODEL_NAME, gpu_memory_utilization=0.3, max_model_len=context_length + 16)
    sampling_params = SamplingParams(max_tokens=1, temperature=0.0)

    prompts = [{"prompt_token_ids": token_ids} for _ in range(BATCH_SIZE)]
    llm.generate(prompts, sampling_params)
    peak_memory_gb = gpu_memory_used_gb() - baseline_gb

    print("RESULT context_length=" + str(context_length) + " peak_memory_gb=" + str(peak_memory_gb))


if __name__ == "__main__":
    main()
