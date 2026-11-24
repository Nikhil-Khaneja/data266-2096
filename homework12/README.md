# HW12 -- GPTQ Quantization and Knowledge Distillation

Full assignment text is in `task.md`. Everything lives in one notebook,
`hw12_gptq_distillation_colab.ipynb` (code, markdown, and the real outputs of
the recorded run on a Google Colab Tesla T4). Figures extracted from it are in
`figures/`; numbers are tabulated in `METRICS.md`, the run environment in
`RUN_LOG.txt`, and AI usage in `AI_USE.md`.

## What's in the notebook

- **Step 0** -- SID4-derived parameters (SID4=2096, SEED=2096). Only SEED applies.
- **Part 1 (GPTQ)** -- `facebook/opt-125m` (revision recorded in the notebook),
  GPTQModel 4-bit, group size 128. Calibration (128 x 512-token windows) and
  perplexity evaluation use Wikitext2 only. The same base model gives the fp16
  and the quantized run. Metrics: perplexity, p50/p95 latency, peak GPU memory,
  on-disk size.
- **Part 2 (distillation)** -- instructor teacher (BERT, AG News), logits
  extracted for all 120,000 train samples, `distilbert-base-uncased` student,
  loss `alpha*CE + (1-alpha)*T^2*KL`, alpha=0.5. Three runs: CE-only control,
  T=1 baseline, T=4. Training logs, loss trends, test accuracy, inference time
  and model size are compared against the teacher.

## Results

| Part 1 | fp16 | GPTQ int4 | change |
|---|---|---|---|
| Wikitext2 perplexity | 27.66 | 30.98 | +12.0 % |
| generate p50 / p95 (ms) | 582 / 777 | 986 / 1370 | 1.69x / 1.76x slower |
| peak GPU memory (MB) | 1412 | 1155 | -18.2 % |
| disk size (MB) | 250.5 | 125.1 | -50.1 % |

| Part 2 | accuracy | test-set time (s) | size (MB) |
|---|---|---|---|
| teacher | 0.9443 | 22.18 | 438 |
| student CE-only | 0.9467 | 12.15 | 268 |
| distilled T=1 | 0.9459 | 11.72 | 268 |
| distilled T=4 | 0.9462 | 11.51 | 268 |

Short version:

- **GPTQ halves the disk size and cuts peak memory 18 %, at +3.3 perplexity,
  but was slower than fp16** on this 125M model on a T4 (no Marlin kernel on
  Turing; the likely cause is dequantization overhead dominating at this small
  size -- a hypothesis, not measured). Reported as measured.
- **The students match the teacher** (94.6 % vs 94.4 %) at 61 % of the size and
  ~1.9x faster.
- **Distillation gain over a plain CE student is not distinguishable from
  noise**: the accuracy standard error is ~0.26 points on 7,600 test samples
  and only one seed was run.

## Measurement and analysis: sweeps (full data, RTX 4090)

Full write-up, tables HW12.1 / HW12.2, per-class analysis and the five examples are in `results/SWEEPS.md`. The sweeps were rerun on an **RTX 4090
with all 120,000 training samples** (fp16 AMP training, fp32 evaluation, SEED 2096). The earlier 20,000-sample Apple MPS (fp32) sweeps are superseded and kept in
`results/reduced_budget_20k/`. Part 1 (Table HW12.1) is still the Colab T4 run; the two tables are on different GPUs.

- Temperature sweep (alpha = 0.5): T=1 94.72 %, T=2 94.67 %, T=5 94.72 %, T=10 94.74 %; best T = 10, but the 0.07-pt spread is inside the ~0.26-pt
  standard error, only one seed was run and T was chosen on the test set.
- Loss weighting (T = 10): alpha 0.25 / 0.5 / 0.75 = 94.86 / 94.74 / 94.70 %; no measurable effect.
- Per-class: no class gets worse (smallest change BUSINESS +0.11 pts, largest SCI/TECH +1.11); the five teacher-right/student-wrong samples are BUSINESS
  items, four of them about technology companies (student says SCI/TECH) and one about a meeting of two heads of government (WORLD).
- Table HW12.2: teacher 94.43 %, 5.69 / 6.19 ms, 0.995 GB, 438 MB; best student (T=10, alpha=0.25) 94.86 %, 2.80 / 2.96 ms, 0.825 GB, 268 MB. The student
  matches the teacher; its 0.42-pt lead is the best of seven runs selected on the test set.
- Outputs: `hw12_part2_sweeps_colab.ipynb` carries the captured run output and loss figure; raw log: `results/sweeps_full_run.log`.
- Code: `tools/run_sweeps_local.py` with `N_TRAIN=0 EPOCHS=2` (runs the notebook's cells). The same configuration trained twice gave the same accuracy, which measures
  determinism, not seed variance.

## Deviations

- Student training uses fp16 mixed precision (fp32 ran 1.7 steps/s); evaluation
  is fp32.
- Part 1 base model is `facebook/opt-125m` because the assignment names none.
- The sweeps (above) were run on a local RTX 4090 (native Windows), not on Colab, because Colab GPU quota was exhausted; see `results/SWEEPS.md`.
- Part 1 was also tried on the 4090, but on native Windows GPTQModel could only run its slow PyTorch kernel, so the Colab T4 result is kept (see `RUN_LOG.txt`).
- Three cells were patched live in Colab (GPTQ load, tokenizer fix, AMP step)
  and mirrored in `tools/build_colab_nb.py`.

## How to run

Upload the notebook to Colab (T4 GPU), put `teacher_model.7z` in Drive as
referenced in the teacher-location cell, and run top to bottom. Restart the
runtime once after the install cell. `requirements.txt` lists the packages.
`tools/` holds the scripts that build the notebook.
