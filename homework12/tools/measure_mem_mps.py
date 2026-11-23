"""Peak-ish memory for one model on MPS in a fresh process: driver-allocated bytes after inference on 1024 AG News test samples (batch 128).
usage: python tools/measure_mem_mps.py <model_dir>"""
import sys, torch, numpy as np
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from datasets import load_dataset
d = sys.argv[1]
tok = AutoTokenizer.from_pretrained("teacher_model"); test = load_dataset("fancyzhx/ag_news")["test"]
ids = tok(list(test["text"][:1024]), truncation=True, max_length=128, padding=True, return_tensors="pt")
torch.mps.empty_cache(); base = torch.mps.driver_allocated_memory()
m = AutoModelForSequenceClassification.from_pretrained(d).to("mps").eval()
peak_cur = 0
with torch.no_grad():
    for s in range(0, 1024, 128):
        m(input_ids=ids["input_ids"][s:s+128].to("mps"), attention_mask=ids["attention_mask"][s:s+128].to("mps")); torch.mps.synchronize()
        peak_cur = max(peak_cur, torch.mps.current_allocated_memory())
print(f"{d}: current_allocated_max {peak_cur/1e9:.3f} GB | driver_allocated delta {(torch.mps.driver_allocated_memory()-base)/1e9:.3f} GB")
