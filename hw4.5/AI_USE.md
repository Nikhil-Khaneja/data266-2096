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
