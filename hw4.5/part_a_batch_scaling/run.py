"""HW4.5 Part A -- batch scaling to the memory wall.

Takes the HW4.a fine-tune unchanged (same model, data, SLICE, SEED,
max_length, learning rate) and scales batch size by powers of two,
starting at HW4.a's baseline batch size, until CUDA runs out of memory.
Reports the largest batch that runs, throughput (samples/sec), peak
memory and time per epoch at each batch size that did run.

Only one GPU (this machine's RTX 5090) was available for this run --
per the instructor's own clarification that one GPU is enough, this
part reports single-card results only and does not compute a cross-card
ratio. See METRICS.md for that note.
"""
import csv
import os
import sys
import time

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import BertForSequenceClassification, BertTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.gpu_info import get_gpu_identity
from common.run_log import log

SID4 = 2096
SEED = SID4
SLICE = 796000 + (SID4 % 1000)  # see part_4a_bert/train.py for why this offset, not SID4 % 1000 directly
NUM_ROWS = 5000
MAX_LENGTH = 128
LEARNING_RATE = 2e-5
BASELINE_BATCH_SIZE = 16

HW_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(HW_DIR, "local_data", "training.1600000.processed.noemoticon.csv")
OUT_DIR = os.path.join(HW_DIR, "results", "part_a_batch_scaling")


class SentimentDataset(Dataset):
    def __init__(self, input_ids, attention_mask, labels):
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }


def load_train_dataset(tokenizer):
    columns = ["target", "id", "date", "flag", "user", "text"]
    df = pd.read_csv(CSV_PATH, encoding="latin-1", names=columns, header=None)
    end_row = min(SLICE + NUM_ROWS, len(df))
    subset = df.iloc[SLICE:end_row].copy()
    subset["label"] = subset["target"].map({0: 0, 4: 1})
    subset = subset.dropna(subset=["label", "text"])
    subset["label"] = subset["label"].astype(int)

    texts = subset["text"].tolist()
    labels = subset["label"].tolist()
    train_texts, _, train_labels, _ = train_test_split(
        texts, labels, test_size=0.30, random_state=SEED, stratify=labels
    )

    encoded = tokenizer(
        train_texts, padding="max_length", truncation=True, max_length=MAX_LENGTH, return_tensors="pt"
    )
    return SentimentDataset(encoded["input_ids"], encoded["attention_mask"], torch.tensor(train_labels))


def try_batch_size(train_dataset, batch_size, device):
    torch.manual_seed(SEED)
    model = BertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    samples_processed = 0
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        optimizer.zero_grad()
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        outputs.loss.backward()
        optimizer.step()
        samples_processed += labels.size(0)
    epoch_seconds = time.time() - start
    peak_memory_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    throughput = samples_processed / epoch_seconds

    del model, optimizer, loader
    torch.cuda.empty_cache()

    return {
        "batch_size": batch_size,
        "throughput_samples_per_sec": throughput,
        "peak_memory_gb": peak_memory_gb,
        "epoch_seconds": epoch_seconds,
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_identity = get_gpu_identity(0) if device.type == "cuda" else {"uuid": "cpu", "name": "cpu"}
    print("GPU:", gpu_identity.get("name"))

    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    train_dataset = load_train_dataset(tokenizer)
    print("train set size:", len(train_dataset))

    rows = []
    batch_size = BASELINE_BATCH_SIZE
    largest_ok_batch = None
    oom_batch = None
    while True:
        print("trying batch size", batch_size)
        try:
            result = try_batch_size(train_dataset, batch_size, device)
            print(result)
            # On Windows, exceeding the card's dedicated VRAM does not always
            # raise a clean OutOfMemoryError -- the WDDM driver can silently
            # spill into "shared GPU memory" (system RAM over PCIe) instead,
            # which still "succeeds" but at a catastrophic throughput cost.
            # Treat that as having hit the memory wall too, and stop here.
            if result["peak_memory_gb"] > gpu_identity.get("vram_total_mib", 0) / 1024.0:
                print("batch size", batch_size, "exceeded native VRAM (shared-memory fallback); stopping")
                rows.append(result)
                largest_ok_batch = batch_size
                break
            rows.append(result)
            largest_ok_batch = batch_size
            batch_size *= 2
        except (torch.cuda.OutOfMemoryError, RuntimeError):
            print("OOM/failure at batch size", batch_size)
            oom_batch = batch_size
            torch.cuda.empty_cache()
            break
        if batch_size > len(train_dataset) * 4:
            print("stopping: batch size far exceeds dataset size without OOM")
            break

    csv_path = os.path.join(OUT_DIR, "batch_scaling.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["batch_size", "throughput_samples_per_sec", "peak_memory_gb", "epoch_seconds"])
        writer.writeheader()
        writer.writerows(rows)

    with open(os.path.join(OUT_DIR, "summary.txt"), "w") as f:
        f.write("gpu_name: " + str(gpu_identity.get("name")) + "\n")
        f.write("gpu_uuid: " + str(gpu_identity.get("uuid")) + "\n")
        f.write("vram_total_mib: " + str(gpu_identity.get("vram_total_mib")) + "\n")
        f.write("largest_batch_that_ran: " + str(largest_ok_batch) + "\n")
        f.write("first_oom_batch: " + str(oom_batch) + "\n")

    log("part_a_batch_scaling: largest_ok_batch=" + str(largest_ok_batch) + " oom_batch=" + str(oom_batch), gpu_identity.get("uuid"))
    print("done. largest_ok_batch:", largest_ok_batch, "oom_batch:", oom_batch)


if __name__ == "__main__":
    main()
