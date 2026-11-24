# HW12 Part 2 sweeps -- measurement and analysis (distillation)

**Read this first.** Every sweep number in this file comes from one run of `N_TRAIN=0 EPOCHS=2 python tools/run_sweeps_local.py` on an **NVIDIA
RTX 4090** (native Windows, Python 3.13.18, torch 2.15.0+cu132, transformers 5.24.0, datasets 5.2.0), which executes the cells of
`hw12_part2_sweeps_colab.ipynb` on the **full 120,000-sample** AG News training set: DistilBERT-base-uncased from the same checkpoint for every run,
2 epochs (3,750 steps), batch 64, AdamW lr 5e-5, 6 % warm-up, max length 128, loss = alpha*CE + (1-alpha)*T^2*KL(softmax(teacher/T) ||
softmax(student/T)), `SEED=2096`, evaluation on the full 7,600-sample test set. Training uses **fp16 mixed precision (AMP)**; evaluation is fp32.
The earlier sweeps (20,000-sample subset, Apple MPS, fp32) are superseded and kept in `results/reduced_budget_20k/`; do not compare them with
these. Table HW12.1 (GPTQ) is still the Colab T4 run. The two parts (GPTQ, distillation) are kept separate: no table here mixes quantised and
distilled models, or different GPUs.

## 1. Temperature sweep (alpha = 0.5), fresh student per T

| T | test accuracy | epoch-1 accuracy | train time |
|---|---|---|---|
| 1 | 94.72 % | 94.30 % | 2.1 min |
| 2 | 94.67 % | 94.30 % | 2.1 min |
| 5 | 94.72 % | 94.03 % | 2.1 min |
| 10 | **94.74 %** | 94.41 % | 2.1 min |

**Best temperature: T = 10** (94.74 %, 7200 of 7,600 correct). Caveats: (a) T = 1 and T = 5 are one sample behind (7199); the whole
spread is 0.07 points (5 samples), far smaller than the binomial standard error of one accuracy (about 0.26 pts), so the four temperatures are not
statistically distinguishable and "best" is a tie-break on a single seed; (b) T is chosen on the test set (the assignment gives no validation
split), so it is an optimistically selected number. Temperature made no measurable difference here. A possible reason, which we did not test, is
that the teacher agrees with 98.95 % of the training labels, so its soft targets carry little beyond the hard labels.

## 2. Loss-weighting sweep (T fixed at the best value, T = 10), fresh student per alpha

| alpha (CE weight) | test accuracy | epoch-1 accuracy |
|---|---|---|
| 0.25 | **94.86 %** | 94.09 % |
| 0.50 | 94.74 % | 94.41 % |
| 0.75 | 94.70 % | 94.41 % |

alpha = 0.25 is highest (7209 of 7,600), 9 samples above alpha = 0.5 and 12 above alpha = 0.75. The 0.16-pt spread is inside the ~0.26-pt
standard error, so **the loss weighting made no measurable difference** either. T = 10, alpha = 0.25 is used below as the best student because it
has the highest test accuracy of the seven runs; being picked as the best of seven on the test set, its accuracy is optimistic.

Reproducibility check: the identical configuration (T = 10, alpha = 0.5) was trained twice from the same seed, once in each sweep, with the same
accuracy (94.74 % and 94.74 %). With a fixed seed, data order and initialisation this measures determinism, **not** seed-to-seed variance
(which would need several seeds and was not measured). Loss curves for all seven runs: `figures/sweep_loss_trends.png`.

## 3. Per-class accuracy, teacher vs best student (T = 10, alpha = 0.25; 1,900 test samples per class)

| class | teacher | student | change | teacher right / student wrong | student right / teacher wrong |
|---|---|---|---|---|---|
| WORLD    | 94.89 % | 95.16 % | +0.26 pts | 19 | 24 |
| SPORTS   | 98.84 % | 99.05 % | +0.21 pts | 2 | 6 |
| BUSINESS | 91.37 % | 91.47 % | +0.11 pts | 39 | 41 |
| SCI/TECH | 92.63 % | 93.74 % | +1.11 pts | 26 | 47 |

**No class degrades** in this run; the smallest change is BUSINESS (+0.11 pts, i.e. 2 samples) and the largest gain is SCI/TECH
(+1.11). With 1,900 samples per class these differences are small and their ordering is not reliable. The notebook's selection rule
(class with the lowest change) therefore picks BUSINESS for the examples, although it did not actually get worse.

Five test samples (random draw, `SEED = 2096`, from the 39 BUSINESS samples the teacher gets right and the student gets wrong; full output in
`results/per_class_examples.txt`):

1. #7051 -- "Amazon's UK DVD Rentals Might Presage War with Netflix ..." -- teacher BUSINESS (0.93), student SCI/TECH (0.98)
2. #7413 -- "Bush Pledges Strong-Dollar Policy ... meets with Italian Prime Minister Silvio Berlusconi ..." -- teacher BUSINESS (0.99), student WORLD (0.97)
3. #7241 -- "Software revenue pushes up Oracle's Q2 earnings ..." -- teacher BUSINESS (0.57), student SCI/TECH (0.53)
4. #110 -- "Yahoo! Ups Ante for Small Businesses ... price cuts on its domain name registration and Web hosting products ..." -- teacher BUSINESS (0.97), student SCI/TECH (0.99)
5. #1124 -- "Judge: Geico can sue Google, Overture over ads ..." -- teacher BUSINESS (0.93), student SCI/TECH (0.94)

**What they have in common.** All five are labelled BUSINESS, but four are business news *about technology companies* (Amazon, Oracle, Yahoo!,
Google/Overture) and the student calls those SCI/TECH; the fifth is a dollar-policy story framed around a meeting of two heads of government, and
the student calls it WORLD. So the student predicts the class of the companies or people mentioned. It is confident in four of the five
(0.94-0.99), unlike the Oracle item, where both models are unsure (0.57 vs 0.53). Over all 86 teacher-right/student-wrong samples the errors concentrate
in the BUSINESS<->SCI/TECH pair (31 + 17); the teacher makes the same kind of error (125 BUSINESS samples called SCI/TECH vs the student's 130).
The five items have 42-59 tokens (test mean 52.5), so length does not set them apart; the mean over all 86 such samples is 47.5. A plausible reading, which
five examples cannot establish, is that these items sit on the boundary between the two labels.

## 4. Tables HW12.1 and HW12.2 (the assignment text numbers them "HW11.x"; renamed to this homework's number)

**Table HW12.1 -- Base LLM vs GPTQ LLM** (facebook/opt-125m, Colab T4, CUDA; measured in the earlier Part 1 run, `results/part1_gptq_summary.csv`).
Quality metric = Wikitext2 perplexity (lower is better). Latency = batch-1 generation latency per request, ms.

| Configuration | Quality metric (Wikitext2 perplexity, lower is better) | p50 / p95 latency (ms) | Peak memory (GB) | Size on disk (MB) |
|---|---|---|---|---|
| Base LLM (opt-125m, fp16) | 27.656 | 582.4 / 776.5 | 1.412 | 250.5 |
| GPTQ-quantized LLM (4-bit, g128) | 30.976 | 985.7 / 1369.8 | 1.155 | 125.1 |

*Table HW12.1 -- GPTQ comparison on the same LLM/task.* (Assignment text says HW11.1.)

**Table HW12.2 -- Teacher BERT-base vs best distilled student** (RTX 4090 run; batch-1 forward latency over 200 test samples, ms;
`results/table_hw12_2.csv`). The student is the T = 10, alpha = 0.25 model trained on all 120,000 samples.

| Configuration | Accuracy | p50 / p95 latency (ms) | Peak memory (GB) | Size on disk (MB) |
|---|---|---|---|---|
| Teacher (BERT-base) | 94.43 % | 5.69 / 6.19 | 0.995 | 438.0 |
| Best distilled student (DistilBERT, T = 10, alpha = 0.25) | 94.86 % | 2.80 / 2.96 | 0.825 | 267.8 |

*Table HW12.2 -- the separate distillation comparison on AG News.* (Assignment text says HW11.2.)

Measurement notes: the two tables are on different GPUs (Table HW12.1: Colab Tesla T4; Table HW12.2: RTX 4090), so use each table's *ratios*, not
cross-table absolute values. Peak memory in Table HW12.2 is `torch.cuda.max_memory_allocated` during a batch-128 fp32 pass over 1,024 test samples with
only that model on the GPU, so it includes activations as well as weights and cannot be compared with the MPS figures in
`results/reduced_budget_20k/` (0.439 / 0.268 GB). The student is 0.42 points above the teacher. On the same 7,600 samples the student alone is right on
118 and the teacher alone on 86 (McNemar z = 2.24, before any correction), but the student is the best of seven runs selected on this
test set, so this is not evidence that the student is better; "matches the teacher" is the supported claim.

## 5. Quantization vs distillation (measurements, not cross-task accuracy comparisons)

GPTQ 4-bit (Colab T4) halved the opt-125m checkpoint (250.5 -> 125.1 MB, -50.1 %) and cut peak GPU memory by 18.2 % (1.412 -> 1.155 GB), at a cost of
+3.3 perplexity (+12.0 % relative to its own baseline) and a *slower* generation on the T4 (p50 582 -> 986 ms, 1.69x; p95 1.76x); the likely cause,
not profiled, is that the 4-bit kernels dequantise on the fly and this model is too small for memory traffic to dominate. Distillation (RTX 4090)
replaced BERT-base with a 6-layer DistilBERT that is 38.8 % smaller on disk (438 -> 268 MB), uses 17.1 % less peak inference memory
(0.995 -> 0.825 GB) and about halves batch-1 latency (p50 5.69 -> 2.80 ms, 2.03x; p95 6.19 -> 2.96 ms, 2.09x), with no measurable accuracy
loss relative to its own teacher (94.43 -> 94.86 %, optimistic because of the selection above). The costs differ in kind: quantization needs no training
and keeps the architecture, but bought no speed here; distillation needs a training run and a teacher, and changes the model. For a
**latency-bound** deployment I would try distillation first, since it is the only one of the two that made inference faster in our measurements;
for a **memory-bound** deployment I would try GPTQ first, since it gave the larger cut in checkpoint size (-50.1 % vs -38.8 %) with no retraining and a
slightly larger peak-memory cut (-18.2 % vs -17.1 %), although the two peak-memory figures come from different GPUs, models and workloads, so that
ordering rests mainly on checkpoint size and is not a strong result.
