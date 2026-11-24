"""Run the Part 2 sweep notebook locally, because the Colab T4 quota was exhausted (CUDA with all data, or Apple MPS with a subset).
Executes the code cells of hw12_part2_sweeps_colab.ipynb in order with small patches:
  - training subset of N_TRAIN samples (seeded), teacher logits extracted for that subset only
  - MPS-compatible memory measurement (no CUDA peak counter on MPS)
Usage: N_TRAIN=20000 EPOCHS=2 python tools/run_sweeps_local.py      (the superseded results in results/reduced_budget_20k/, Apple MPS)
       N_TRAIN=0 EPOCHS=2 python tools/run_sweeps_local.py          (the committed results: full 120k training set on a CUDA GPU; keeps the notebook's CUDA memory code)
N_TRAIN=0 means no subsetting. The MPS memory patch below is applied only when CUDA is not available.
"""
import json, os, sys, matplotlib
matplotlib.use("Agg")
nb = json.load(open("hw12_part2_sweeps_colab.ipynb"))
N_TRAIN = int(os.environ.get("N_TRAIN", 20000))
import torch
USE_MPS_PATCH = (not torch.cuda.is_available()) and torch.backends.mps.is_available()
src = [("".join(c["source"])) for c in nb["cells"] if c["cell_type"] == "code"][1:]   # skip pip cell
g = {"__name__": "__main__"}
for i, s in enumerate(src):
    if s.startswith("MAX_LEN") or "MAX_LEN, BATCH, EPOCHS" in s:
        s = s.replace("MAX_LEN, BATCH, EPOCHS, LR, ALPHA = 128, 64, 2, 5e-5, 0.5",
                      f"MAX_LEN, BATCH, EPOCHS, LR, ALPHA = 128, 64, int(os.environ.get('EPOCHS', 2)), 5e-5, 0.5")
    if N_TRAIN > 0 and "train_ids, test_ids = tokenize(train), tokenize(test)" in s:
        s = s.replace("train_y, test_y = np.array(list(train[\"label\"])), np.array(list(test[\"label\"]))",
            "train_y, test_y = np.array(list(train[\"label\"])), np.array(list(test[\"label\"]))\n"
            f"_sub = np.sort(np.random.default_rng(SEED).choice(len(train_ids), {N_TRAIN}, replace=False))\n"
            "train_ids = [train_ids[i] for i in _sub]; train_y = train_y[_sub]\n"
            "print('TRAIN SUBSET', len(train_ids), np.bincount(train_y))")
    if N_TRAIN > 0 and "LOGIT_FILE = " in s:
        s = s.replace('"teacher_train_logits.npy"', f'"teacher_train_logits_{N_TRAIN}.npy"')
    if USE_MPS_PATCH and "def peak_gb(m):" in s:
        s = s.replace("""    for o in (teacher, best): o.to("cpu")
    gc.collect(); torch.cuda.empty_cache(); m.to(DEVICE); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    predict(m, test_ids[:1024]); torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 1e9""",
"""    for o in (teacher, best): o.to("cpu")
    gc.collect(); torch.mps.empty_cache(); base = torch.mps.driver_allocated_memory(); m.to(DEVICE)
    predict(m, test_ids[:1024]); torch.mps.synchronize()
    return (torch.mps.driver_allocated_memory() - base) / 1e9   # MPS: driver-allocated delta (weights + activations), no peak counter""")
    if s.startswith("t2 = pd.DataFrame(rows)"):
        s += "\nprint(t2.round(4).to_string())"
    print(f"\n===== cell {i} =====", flush=True)
    exec(compile(s, f"cell{i}", "exec"), g)
