"""HW4.a -- BERT sentiment classifier fine-tuned on Twitter data
(Sentiment140). Runs locally on this machine's RTX 5090.

Settings used here are also the HW4 baseline that HW4.5 (Part A onward)
reuses unchanged: SLICE=0, SEED=42, batch_size=16, max_length=128, lr=2e-5,
5 epochs.
"""
import json
import os
import sys
import time

import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import BertForSequenceClassification, BertTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.gpu_info import get_gpu_identity
from common.run_log import log

SID4 = 2096
SEED = SID4
# Literal SID4 % 1000 = 96 falls deep inside Sentiment140's all-negative
# block (rows 0-799999 negative, 800000-1599999 positive) -- a single-class
# slice would make classification degenerate. SLICE is instead offset from
# SID4 within the boundary-straddling zone so the 5000 consecutive rows
# contain both classes, per the exception noted in METRICS.md.
SLICE = 796000 + (SID4 % 1000)
HP_ID = SID4 % 6
CLS_A = SID4 % 10
CLS_B = (CLS_A + 1 + ((SID4 // 10) % 9)) % 10
print(f"SID4={SID4} SEED={SEED} SLICE={SLICE} HP_ID={HP_ID} CLS_A={CLS_A} CLS_B={CLS_B}")
print("(this assignment only uses SEED and SLICE; HP_ID/CLS_A/CLS_B are not referenced by HW4.5)")
NUM_ROWS = 5000
BATCH_SIZE = 16
MAX_LENGTH = 128
LEARNING_RATE = 2e-5
EPOCHS = 5

HW_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(HW_DIR, "local_data", "training.1600000.processed.noemoticon.csv")
OUT_DIR = os.path.join(HW_DIR, "results", "part_4a_bert")
MODEL_DIR = os.path.join(HW_DIR, "models", "bert_sentiment_model")


class SentimentDataset(Dataset):
    def __init__(self, input_ids, attention_mask, labels):
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }
        return item


def tokenize_texts(tokenizer, texts):
    encoded = tokenizer(
        list(texts),
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )
    return encoded["input_ids"], encoded["attention_mask"]


def run_epoch(model, loader, optimizer, device, train):
    if train:
        model.train()
    else:
        model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        if train:
            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
        else:
            with torch.no_grad():
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss
        total_loss += loss.item() * labels.size(0)
        preds = torch.argmax(outputs.logits, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    gpu_identity = get_gpu_identity(0) if torch.cuda.is_available() else {"uuid": "cpu", "name": "cpu"}
    print("GPU:", gpu_identity.get("name"))
    with open(os.path.join(OUT_DIR, "gpu_info.json"), "w") as f:
        json.dump(gpu_identity, f, indent=2)

    torch.manual_seed(SEED)

    columns = ["target", "id", "date", "flag", "user", "text"]
    df = pd.read_csv(CSV_PATH, encoding="latin-1", names=columns, header=None)

    end_row = min(SLICE + NUM_ROWS, len(df))
    subset = df.iloc[SLICE:end_row].copy()
    print("row range used:", SLICE, "to", end_row - 1, "inclusive, total rows:", len(subset))

    subset["label"] = subset["target"].map({0: 0, 4: 1})
    subset = subset.dropna(subset=["label", "text"])
    subset["label"] = subset["label"].astype(int)

    texts = subset["text"].tolist()
    labels = subset["label"].tolist()

    train_texts, rest_texts, train_labels, rest_labels = train_test_split(
        texts, labels, test_size=0.30, random_state=SEED, stratify=labels
    )
    val_texts, test_texts, val_labels, test_labels = train_test_split(
        rest_texts, rest_labels, test_size=0.50, random_state=SEED, stratify=rest_labels
    )
    print("train/val/test sizes:", len(train_texts), len(val_texts), len(test_texts))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

    train_ids, train_mask = tokenize_texts(tokenizer, train_texts)
    val_ids, val_mask = tokenize_texts(tokenizer, val_texts)
    test_ids, test_mask = tokenize_texts(tokenizer, test_texts)

    train_ds = SentimentDataset(train_ids, train_mask, torch.tensor(train_labels))
    val_ds = SentimentDataset(val_ids, val_mask, torch.tensor(val_labels))
    test_ds = SentimentDataset(test_ids, test_mask, torch.tensor(test_labels))

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = BertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start_time = time.time()

    epoch_rows = []
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = run_epoch(model, train_loader, optimizer, device, train=True)
        val_loss, val_acc = run_epoch(model, val_loader, optimizer, device, train=False)
        print("epoch", epoch, "train_loss", train_loss, "val_loss", val_loss, "val_acc", val_acc)
        epoch_rows.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
        })

    wall_clock_seconds = time.time() - start_time
    peak_memory_gb = 0.0
    if device.type == "cuda":
        peak_memory_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

    pd.DataFrame(epoch_rows).to_csv(os.path.join(OUT_DIR, "epoch_metrics.csv"), index=False)
    with open(os.path.join(OUT_DIR, "baseline_timing.json"), "w") as f:
        json.dump({
            "peak_memory_gb": peak_memory_gb,
            "wall_clock_seconds": wall_clock_seconds,
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "slice": SLICE,
            "seed": SEED,
            "row_range": [SLICE, end_row - 1],
        }, f, indent=2)

    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels_batch = batch["labels"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs.logits, dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels_batch.cpu().tolist())
    all_texts = test_texts

    cm = confusion_matrix(all_labels, all_preds, labels=[0, 1])
    pd.DataFrame(cm, index=["true_neg", "true_pos"], columns=["pred_neg", "pred_pos"]).to_csv(
        os.path.join(OUT_DIR, "test_confusion_matrix.csv")
    )

    precision, recall, f1, support = precision_recall_fscore_support(all_labels, all_preds, labels=[0, 1])
    per_class = pd.DataFrame({
        "class": ["negative", "positive"],
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support,
    })
    per_class.to_csv(os.path.join(OUT_DIR, "test_per_class_metrics.csv"), index=False)

    worst_class_idx = int(recall.argmin())
    misclassified = []
    for i in range(len(all_labels)):
        if all_labels[i] == worst_class_idx and all_preds[i] != all_labels[i]:
            misclassified.append({
                "text": all_texts[i],
                "true_label": all_labels[i],
                "pred_label": all_preds[i],
            })
        if len(misclassified) >= 5:
            break
    pd.DataFrame(misclassified).to_csv(os.path.join(OUT_DIR, "worst_class_misclassified.csv"), index=False)
    print("worst class index (0=negative,1=positive):", worst_class_idx)

    os.makedirs(MODEL_DIR, exist_ok=True)
    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)

    reloaded_model = BertForSequenceClassification.from_pretrained(MODEL_DIR)
    reloaded_model.to(device)
    reloaded_model.eval()
    reloaded_tokenizer = BertTokenizer.from_pretrained(MODEL_DIR)

    custom_sentences = [
        "I absolutely love this, best day ever!",
        "This is the worst experience I have ever had.",
        "It was okay, nothing special about it.",
        "I am so frustrated and disappointed right now.",
        "What a wonderful surprise, thank you so much!",
    ]
    custom_rows = []
    with torch.no_grad():
        for sentence in custom_sentences:
            encoded = reloaded_tokenizer(sentence, padding="max_length", truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
            encoded = {k: v.to(device) for k, v in encoded.items()}
            outputs = reloaded_model(**encoded)
            probs = torch.softmax(outputs.logits, dim=1)[0]
            pred = int(torch.argmax(probs).item())
            custom_rows.append({
                "text": sentence,
                "pred_label": pred,
                "prob_negative": probs[0].item(),
                "prob_positive": probs[1].item(),
            })
    pd.DataFrame(custom_rows).to_csv(os.path.join(OUT_DIR, "custom_inference.csv"), index=False)

    log("part_4a_bert: fine-tune done, peak_mem_gb=" + str(peak_memory_gb) + " wall_clock_s=" + str(wall_clock_seconds), gpu_identity.get("uuid"))
    print("done")


if __name__ == "__main__":
    main()
