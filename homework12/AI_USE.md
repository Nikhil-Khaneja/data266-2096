# AI Use Disclosure -- HW12

AI assistance (Claude, via Claude Code) was used for this assignment as follows:

- **Planning and structure.** Splitting the work into tested sections (Step 0 -> GPTQ data/base model -> quantization -> benchmark ->
  teacher logits -> training -> evaluation) with one git commit per section, following the layout of the earlier homeworks.
- **Environment and execution.** Building the Colab notebook, driving the Colab session in the author's Chrome (upload, T4 runtime,
  running cells, reading outputs), and debugging three environment problems found along the way:
  - a torch/torchaudio CUDA mismatch after `pip install gptqmodel` that broke `import transformers`;
  - GPTQModel's CPU worker default (1) being below its model-loader pool size (2) on Colab's 2-vCPU VMs;
  - `datasets` 5.x returning a lazy column object that the tokenizer rejects.
  Google Drive access for the teacher archive was granted by the author in the Colab consent dialog.
- **Design choices not dictated by the assignment** (each documented in the notebook):
  - base model `facebook/opt-125m` at a pinned revision (the assignment did not name a model; this is the standard small GPTQ exercise
    model) with 4-bit / group-size-128 GPTQ, 128 x 512-token calibration windows and 2048-token perplexity blocks;
  - latency protocol (batch-1 `generate` of 64 tokens plus a 512-token forward pass; 5 warm-up, 50 timed calls);
  - distillation setup: alpha = 0.5, T in {1, 4}, a CE-only control, 2 epochs, AdamW 5e-5, batch 64, max length 128;
  - fp16 mixed-precision *training* (not evaluation), adopted after fp32 training measured ~1.7 steps/s on the T4.
- **Iterations driven by real output.** The torch/torchaudio, CPU-worker and `datasets` fixes above, and the fp16 training switch, were
  each made after observing the failure or the measured speed, not chosen in advance.
- **Write-up.** Findings, README, METRICS, RUN_LOG and this file were written from the executed notebook's outputs. The write-up
  reports the results that do not favour the more complex method: GPTQ was 1.7x *slower* than fp16 on this tiny model on a T4, and
  distillation gave no accuracy gain distinguishable from noise (CE-only student 94.67 % vs distilled 94.59 / 94.62 %, standard error
  ~0.26 points, one seed). Causes offered for both are labelled as untested hypotheses.

All metric values come from executing the notebook on a Colab T4, not from AI estimation. Some tables were transcribed from notebook
output (read from the page) into `results/`; the notebook cells themselves are the source of truth.

## Sweeps session addendum

- Claude Code built `tools/build_sweeps_nb.py` (sweeps notebook) and `tools/run_sweeps_local.py`, drove Colab through the browser, and when the
  Colab GPU quota ran out ran the same cells locally on MPS with a 20k-sample training subset (a budget cut chosen to finish quickly, disclosed in
  `results/SWEEPS.md` and the README). The user had asked to finish quickly, was told about the 20k-sample budget and its lower accuracies once the first run finished, and chose to keep going.
- An MPS memory column that read the allocator pool (identical for both models) was caught on review, discarded and re-measured.
- The analysis text (best T, per-class explanation, comparison) was written from the printed outputs; the explanations for why T did not help and
  why the student fails on WORLD items (this refers to the superseded 20k-sample run) are labelled as untested hypotheses. All numbers come from executed runs.

## Sweeps rerun addendum (2026-11-24)

- Claude Code reran the sweeps with the full training set on the author's RTX 4090 (Windows), checked the runner on a small slice first, and regenerated the tables and
  text in `results/SWEEPS.md`, `README.md`, `METRICS.md` and `RUN_LOG.txt` from the new CSV files. The 20k-sample results were moved to `results/reduced_budget_20k/`.
- It also tried Part 1 on that machine. Only GPTQModel's slow PyTorch kernel could run there, so the author compared old and new results and decided to keep the Colab T4 numbers.
