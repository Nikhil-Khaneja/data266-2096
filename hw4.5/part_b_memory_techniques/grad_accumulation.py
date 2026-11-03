"""HW4.5 Part B -- Gradient accumulation, measured alone.

Physical batch size stays at the HW4.a baseline (16); gradients are
accumulated over 16 micro-batches before each optimizer step, reaching
the same effective batch size (256) and the same number of optimiser
steps per epoch as Part A's real batch-256 run -- so wall-clock time and
peak memory can be compared directly against that real batch-256 row in
results/part_a_batch_scaling/batch_scaling.csv.
"""
import json
import os
import sys
import time

import torch
from torch.utils.data import DataLoader
from transformers import BertTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.gpu_info import get_gpu_identity
from common.run_log import log
from part_b_memory_techniques.common_train import (
    EPOCHS, build_model, build_optimizer, evaluate_accuracy, load_datasets,
)

PHYSICAL_BATCH_SIZE = 16
ACCUMULATION_STEPS = 16
EFFECTIVE_BATCH_SIZE = PHYSICAL_BATCH_SIZE * ACCUMULATION_STEPS

HW_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(HW_DIR, "results", "part_b_memory_techniques")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda")
    gpu_identity = get_gpu_identity(0)
    print("GPU:", gpu_identity.get("name"))

    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    train_dataset, test_dataset = load_datasets(tokenizer)

    model = build_model(device)
    optimizer = build_optimizer(model)
    loader = DataLoader(train_dataset, batch_size=PHYSICAL_BATCH_SIZE, shuffle=True)

    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    optimizer_steps = 0
    model.train()
    for epoch in range(EPOCHS):
        optimizer.zero_grad()
        for micro_step, batch in enumerate(loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss / ACCUMULATION_STEPS
            loss.backward()
            if (micro_step + 1) % ACCUMULATION_STEPS == 0:
                optimizer.step()
                optimizer.zero_grad()
                optimizer_steps += 1
        optimizer.step()
        optimizer.zero_grad()
        optimizer_steps += 1
    wall_clock_seconds = time.time() - start
    peak_memory_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

    accuracy = evaluate_accuracy(model, test_dataset, device)

    result = {
        "technique": "gradient_accumulation",
        "physical_batch_size": PHYSICAL_BATCH_SIZE,
        "accumulation_steps": ACCUMULATION_STEPS,
        "effective_batch_size": EFFECTIVE_BATCH_SIZE,
        "optimizer_steps": optimizer_steps,
        "peak_memory_gb": peak_memory_gb,
        "final_eval_accuracy": accuracy,
        "wall_clock_seconds": wall_clock_seconds,
    }
    print(result)
    with open(os.path.join(OUT_DIR, "grad_accumulation_result.json"), "w") as f:
        json.dump(result, f, indent=2)

    log("part_b grad_accumulation: effective_batch=" + str(EFFECTIVE_BATCH_SIZE) + " acc=" + str(accuracy), gpu_identity.get("uuid"))
    print("done")


if __name__ == "__main__":
    main()
