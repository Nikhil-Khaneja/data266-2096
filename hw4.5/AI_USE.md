# AI Use Disclosure -- HW4.5

AI assistance (Claude, via Claude Code) was used for this assignment as
follows:

- Scaffolding the repo layout and shared helper scripts (`common/`).
- Setting up the local environment: bootstrapping a working Python (the
  system install was broken) and installing torch/transformers/scikit-learn/
  bitsandbytes; setting up Docker Desktop with GPU passthrough to run vLLM
  (which has no native Windows build) via the official `vllm/vllm-openai`
  image.
- Writing every training/benchmarking script for HW4.a and HW4.5 Parts
  A, B, D and E, run on this machine's real RTX 5090.
- Debugging real issues hit along the way, documented in `CONTEXT.md`:
  Sentiment140's raw file being sorted by class (fixed the SLICE choice),
  Windows' WDDM driver silently falling back to shared GPU memory instead
  of raising a clean OOM, a bug in the batch-sweep helper that picked the
  wrong (pathological) batch size for a full training run, verifying
  gradient checkpointing was genuinely active despite showing no memory
  benefit, vLLM's GPU work running in a separate subprocess (so
  `torch.cuda` memory counters read 0 and `nvidia-smi` had to be used
  instead), and vLLM's eager KV-cache pool reservation masking the
  context-length-vs-memory relationship.
- Drafting this documentation (README, CONTEXT, METRICS.md, this file).

All numerical results (losses, accuracies, confusion matrices, throughput,
latency, memory, GPU-hours) come from actual runs on this machine's RTX
5090, not from AI estimation -- see `RUN_LOG.txt` and `results/` for the
raw records behind every number in `METRICS.md`. Kaggle was tried first
for compute (see `common/kaggle_api.py`), but its GPU/internet access was
silently disabled at runtime for this account even after phone
verification, so the project moved to local execution instead; that
investigation and decision is recorded in `CONTEXT.md`.

## Retrofit: SID4-derived SEED and SLICE

`part_4a_bert/train.py`, `part_a_batch_scaling/run.py`, and
`part_b_memory_techniques/common_train.py` originally used placeholder
`SEED = 42` and a hand-picked `SLICE = 797500`. After finding the course's
Section 0 standing requirements (personal parameters derived from SID4,
the last four digits of the SJSU ID), these were patched to
`SID4=2096, SEED=2096`. SLICE could not simply become the literal
`SID4 % 1000 = 96`, because that value falls deep inside Sentiment140's
all-negative block (rows 0-799999) and would produce a single-class,
degenerate training set -- so SLICE was instead set to
`796000 + (SID4 % 1000) = 796096`, staying inside the class-straddling
zone the original choice already used, while still being derived from and
unique to SID4. This was flagged to the user as a real conflict (not
silently resolved) before being applied.

The BERT fine-tune, Part A batch scaling, and Part B memory techniques were
all rerun end to end under the new SEED/SLICE on this machine's RTX 5090.
One real environment issue was hit and fixed along the way: the BERT
retrain failed with `OSError: The paging file is too small`, caused by
WSL2 (`vmmemWSL`) holding ~28GB of RAM and leaving only ~6GB free; running
`wsl --shutdown` freed the memory and the retrain succeeded on retry. Every
retrofitted number in `METRICS.md` (per-epoch losses, confusion matrix,
per-class precision/recall, batch-scaling table, all five Part B
techniques, Part E's GPU-hours calculation) was pulled from the actual
re-run's output files, not estimated -- including one genuinely interesting
result: the new SID4-derived slice is class-imbalanced (585 negative vs.
165 positive in the test set, vs. the original's roughly 50/50 split),
which widens the positive-class recall gap (0.642 vs. 0.945) compared to
the original run (0.784 vs. 0.837). This is reported honestly as a real
consequence of the slice change, not smoothed over.
