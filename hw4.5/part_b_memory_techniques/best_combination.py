"""HW4.5 Part B -- best combination: AMP + 8-bit optimizer.

Picked because, measured alone, these two showed real and independent
memory savings (AMP cuts activation/compute memory, the 8-bit optimizer
cuts optimizer-state memory) without hurting accuracy or throughput.
Gradient checkpointing showed ~0 benefit at this sequence length, and
gradient accumulation is an alternative strategy for reaching a larger
effective batch rather than something that stacks cleanly with batch-size
scaling, so neither is included here.
"""
import csv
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
    BASELINE_BATCH_SIZE, EPOCHS, build_model, build_optimizer,
    evaluate_accuracy, load_datasets, sweep_max_batch,
)

HW_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(HW_DIR, "results", "part_b_memory_techniques")


def amp_step(model, optimizer, batch, device, scaler):
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    labels = batch["labels"].to(device)
    optimizer.zero_grad()
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda")
    gpu_identity = get_gpu_identity(0)
    print("GPU:", gpu_identity.get("name"))

    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    train_dataset, test_dataset = load_datasets(tokenizer)

    scaler = torch.amp.GradScaler("cuda")

    def run_step_fn(model, optimizer, batch, device_):
        amp_step(model, optimizer, batch, device_, scaler)

    rows, max_batch = sweep_max_batch(
        train_dataset, device, gpu_identity.get("vram_total_mib"),
        run_step_fn,
        lambda d: build_model(d),
        lambda m: build_optimizer(m, eight_bit=True),
        start_batch=BASELINE_BATCH_SIZE,
    )
    print("max batch:", max_batch)

    with open(os.path.join(OUT_DIR, "best_combination_batch_sweep.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["batch_size", "throughput_samples_per_sec", "peak_memory_gb", "epoch_seconds"])
        writer.writeheader()
        writer.writerows(rows)

    model = build_model(device)
    optimizer = build_optimizer(model, eight_bit=True)
    scaler = torch.amp.GradScaler("cuda")
    loader = DataLoader(train_dataset, batch_size=max_batch, shuffle=True)

    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    samples_processed = 0
    for epoch in range(EPOCHS):
        for batch in loader:
            amp_step(model, optimizer, batch, device, scaler)
            samples_processed += batch["labels"].size(0)
    wall_clock_seconds = time.time() - start
    peak_memory_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    throughput = samples_processed / wall_clock_seconds

    accuracy = evaluate_accuracy(model, test_dataset, device)

    result = {
        "technique": "best_combination_amp_plus_8bit",
        "max_batch_size": max_batch,
        "throughput_samples_per_sec": throughput,
        "peak_memory_gb": peak_memory_gb,
        "final_eval_accuracy": accuracy,
        "wall_clock_seconds": wall_clock_seconds,
    }
    print(result)
    with open(os.path.join(OUT_DIR, "best_combination_result.json"), "w") as f:
        json.dump(result, f, indent=2)

    log("part_b best_combination: max_batch=" + str(max_batch) + " acc=" + str(accuracy), gpu_identity.get("uuid"))
    print("done")


if __name__ == "__main__":
    main()
