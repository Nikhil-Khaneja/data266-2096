"""HW4.5 Part D -- one trial of the KV-cache-vs-context-length sweep.
Takes a context length as argv[1], builds a fresh vLLM engine sized for
it, runs batch size 8 at that context length, and prints peak GPU memory.
Run once per context length (in its own container) so a failure at one
length cannot corrupt the measurement of another -- same reasoning as
Part A's batch-size sweep.
"""
import sys

import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
BATCH_SIZE = 8


def main():
    context_length = int(sys.argv[1])

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    base_ids = tokenizer.encode("the quick brown fox jumps over the lazy dog ")
    token_ids = []
    while len(token_ids) < context_length:
        token_ids.extend(base_ids)
    token_ids = token_ids[:context_length]

    llm = LLM(model=MODEL_NAME, gpu_memory_utilization=0.85, max_model_len=context_length + 16)
    sampling_params = SamplingParams(max_tokens=1, temperature=0.0)

    torch.cuda.reset_peak_memory_stats()
    prompts = [{"prompt_token_ids": token_ids} for _ in range(BATCH_SIZE)]
    llm.generate(prompts, sampling_params)
    peak_memory_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

    print("RESULT context_length=" + str(context_length) + " peak_memory_gb=" + str(peak_memory_gb))


if __name__ == "__main__":
    main()
