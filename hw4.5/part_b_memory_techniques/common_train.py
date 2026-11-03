"""Shared data loading, model/optimizer builders and training/eval helpers
for HW4.5 Part B (memory techniques measured one at a time). Same dataset,
SLICE, SEED and split as HW4.a / Part A.
"""
import os
import sys
import time

import pandas as pd
import torch
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import BertForSequenceClassification, BertTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.gpu_info import get_gpu_identity

SID4 = 2096
SEED = SID4
SLICE = 796000 + (SID4 % 1000)  # see part_4a_bert/train.py for why this offset, not SID4 % 1000 directly
NUM_ROWS = 5000
MAX_LENGTH = 128
LEARNING_RATE = 2e-5
BASELINE_BATCH_SIZE = 16
EPOCHS = 5

HW_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(HW_DIR, "local_data", "training.1600000.processed.noemoticon.csv")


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


def load_datasets(tokenizer):
    columns = ["target", "id", "date", "flag", "user", "text"]
    df = pd.read_csv(CSV_PATH, encoding="latin-1", names=columns, header=None)
    end_row = min(SLICE + NUM_ROWS, len(df))
    subset = df.iloc[SLICE:end_row].copy()
    subset["label"] = subset["target"].map({0: 0, 4: 1})
    subset = subset.dropna(subset=["label", "text"])
    subset["label"] = subset["label"].astype(int)

    texts = subset["text"].tolist()
    labels = subset["label"].tolist()
    train_texts, rest_texts, train_labels, rest_labels = train_test_split(
        texts, labels, test_size=0.30, random_state=SEED, stratify=labels
    )
    _, test_texts, _, test_labels = train_test_split(
        rest_texts, rest_labels, test_size=0.50, random_state=SEED, stratify=rest_labels
    )

    train_encoded = tokenizer(train_texts, padding="max_length", truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
    test_encoded = tokenizer(test_texts, padding="max_length", truncation=True, max_length=MAX_LENGTH, return_tensors="pt")

    train_dataset = SentimentDataset(train_encoded["input_ids"], train_encoded["attention_mask"], torch.tensor(train_labels))
    test_dataset = SentimentDataset(test_encoded["input_ids"], test_encoded["attention_mask"], torch.tensor(test_labels))
    return train_dataset, test_dataset


def build_model(device, gradient_checkpointing=False):
    torch.manual_seed(SEED)
    model = BertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2)
    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
    model.to(device)
    return model


def build_optimizer(model, eight_bit=False):
    if eight_bit:
        import bitsandbytes as bnb
        return bnb.optim.AdamW8bit(model.parameters(), lr=LEARNING_RATE)
    return torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)


def evaluate_accuracy(model, test_dataset, device, batch_size=16):
    model.eval()
    loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs.logits, dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
    return accuracy_score(all_labels, all_preds)


def sweep_max_batch(train_dataset, device, gpu_vram_mib, run_step_fn, build_model_fn, build_optimizer_fn, start_batch=16):
    """Doubles batch size (same approach as Part A) until peak memory
    exceeds native VRAM or a RuntimeError/OOM is raised. Returns
    (rows, largest_clean_batch) -- rows includes the over-VRAM
    fallback row (if any) for the record, but largest_clean_batch is
    the last one that stayed within native VRAM, which is what should
    be used for any subsequent full training run (the fallback batch
    is 10-100x slower, same artifact as Part A, not representative)."""
    rows = []
    batch_size = start_batch
    largest_clean_batch = None
    while True:
        try:
            model = build_model_fn(device)
            optimizer = build_optimizer_fn(model)
            loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            torch.cuda.reset_peak_memory_stats()
            start = time.time()
            samples_processed = 0
            for batch in loader:
                run_step_fn(model, optimizer, batch, device)
                samples_processed += batch["labels"].size(0)
            epoch_seconds = time.time() - start
            peak_memory_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            throughput = samples_processed / epoch_seconds
            del model, optimizer, loader
            torch.cuda.empty_cache()

            result = {
                "batch_size": batch_size,
                "throughput_samples_per_sec": throughput,
                "peak_memory_gb": peak_memory_gb,
                "epoch_seconds": epoch_seconds,
            }
            print(result)
            rows.append(result)
            if peak_memory_gb > gpu_vram_mib / 1024.0:
                break
            largest_clean_batch = batch_size
            batch_size *= 2
        except (torch.cuda.OutOfMemoryError, RuntimeError):
            torch.cuda.empty_cache()
            break
        if batch_size > len(train_dataset) * 4:
            break
    return rows, largest_clean_batch
