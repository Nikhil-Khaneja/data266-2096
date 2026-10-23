# AI Use Disclosure -- HW4.5

AI assistance (Claude, via Claude Code) was used for this assignment as
follows:

- Scaffolding the repo layout and shared helper scripts (`common/`).
- Writing the Kaggle REST API client (`common/kaggle_api.py`) used to push
  kernels, poll run status, and pull results, since no local Python/CUDA
  toolchain is usable on this machine.
- Writing the training/benchmarking scripts for each part of HW4.a and
  HW4.5, run unmodified on Kaggle GPUs.
- Drafting this documentation (README, CONTEXT, this file).

All numerical results (losses, accuracies, confusion matrices, throughput,
latency, memory, GPU-hours) come from actual runs on Kaggle GPU hardware,
not from AI estimation -- see `RUN_LOG.txt` and `results/` for the raw
records behind every number in `METRICS.md`.
