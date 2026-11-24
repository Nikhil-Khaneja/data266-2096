# HW12 Metrics

Personal parameters: SID4=2096, SEED=2096, SLICE=96, HP_ID=2, CLS_A=6, CLS_B=9.
Only SEED is used (there is no data slice, hyperparameter arm or class focus in this assignment).
Hardware (Part 1 and the first Part 2 run): Google Colab Tesla T4, Python 3.13.16, torch 2.15.0+cu132, transformers 5.24.0, gptqmodel 7.12.2.

## Part 1 -- GPTQ (facebook/opt-125m @ 27dcfa74d334bc871f3234de431e71c6eeba5dd6)

4-bit, group size 128, 128 calibration windows x 512 tokens from Wikitext2 train; perplexity on Wikitext2 test (140 x 2048 tokens).
Latency: batch 1, greedy, 128-token prompt + 64 new tokens (`generate`), 5 warm-up + 50 timed calls; forward = one 512-token pass.

| | base fp16 | GPTQ int4 g128 | change |
|---|---|---|---|
| Wikitext2 perplexity | 27.656 | 30.976 | +3.320 (+12.0 %) |
| generate p50 (ms) | 582.4 | 985.7 | 1.69x slower |
| generate p95 (ms) | 776.5 | 1369.8 | 1.76x slower |
| forward p50 / p95 (ms) | 10.19 / 13.19 | 19.20 / 24.21 | 1.88x / 1.84x slower |
| throughput (tok/s) | 109.9 | 64.9 | 0.59x |
| peak GPU memory (MB) | 1412.4 | 1155.0 | -18.2 % |
| on-disk size (MB) | 250.5 | 125.1 | -50.1 % |
| quantization time | n/a | 105 s (peak 0.50 GiB VRAM) | |

## Part 2 -- distillation (teacher: instructor BERT-base; student: distilbert-base-uncased)

AG News: 120,000 train / 7,600 test. Teacher logits extracted for all 120,000 training samples.
Loss: `alpha*CE + (1-alpha)*T^2*KL(softmax(teacher/T) || softmax(student/T))`, alpha = 0.5 (alpha = 1 for the CE-only control).
Inference time = median of 3 full passes over the test set, batch 128, fp32, length-sorted; batch-1 = 200 single-sample calls.

| model | accuracy | macro-F1 | test-set time (s) | batch-1 p50 / p95 (ms) | params (M) | size (MB) | train (min) |
|---|---|---|---|---|---|---|---|
| teacher | 0.9443 | 0.9444 | 22.18 | 9.01 / 10.83 | 109.49 | 437.96 | n/a |
| student CE-only | 0.9467 | 0.9467 | 12.15 | 5.75 / 7.81 | 66.96 | 267.84 | 10.90 |
| distilled T=1 | 0.9459 | 0.9459 | 11.72 | 4.34 / 5.69 | 66.96 | 267.84 | 10.89 |
| distilled T=4 | 0.9462 | 0.9462 | 11.51 | 4.50 / 5.71 | 66.96 | 267.84 | 10.90 |

Student vs teacher: size 0.612x, test-set time 0.52-0.55x (1.83-1.93x faster).
Standard error of an accuracy near 0.945 on 7,600 samples is ~0.26 points, so none of the four accuracies differ significantly.
Agreement with the teacher on test: CE-only 96.91 %, T=1 97.18 %, T=4 97.16 %.
Test accuracy after epoch 1 / 2: CE-only 0.9409 / 0.9467, T=1 0.9383 / 0.9459, T=4 0.9424 / 0.9462.
Sample training log: `results/part2_train_log_sample.csv` (every 500 steps + epoch evals).

## Sweeps (RTX 4090, full 120,000-sample training set, fp16 AMP, 2 epochs; see results/SWEEPS.md)

| run | T | alpha | test acc ep1 / ep2 | train (min) |
|---|---|---|---|---|
| T1_a0.5 | 1 | 0.5 | 0.9430 / 0.9472 | 2.1 |
| T2_a0.5 | 2 | 0.5 | 0.9430 / 0.9467 | 2.1 |
| T5_a0.5 | 5 | 0.5 | 0.9403 / 0.9472 | 2.1 |
| T10_a0.5 | 10 | 0.5 | 0.9441 / 0.9474 | 2.1 |
| a0.25_T10 | 10 | 0.25 | 0.9409 / 0.9486 | 2.1 |
| a0.5_T10 | 10 | 0.5 | 0.9441 / 0.9474 | 2.1 |
| a0.75_T10 | 10 | 0.75 | 0.9441 / 0.9470 | 2.1 |

Binomial SE at 94.8 % on 7,600 samples is ~0.26 points. Per-class (teacher -> student T=10, alpha=0.25): WORLD 94.89 -> 95.16, SPORTS 98.84 -> 99.05, BUSINESS 91.37 -> 91.47, SCI/TECH 92.63 -> 93.74.
Table HW12.2: teacher 94.43 %, 5.69 / 6.19 ms, 0.995 GB, 438.0 MB; student 94.86 %, 2.80 / 2.96 ms, 0.825 GB, 267.8 MB.
Tables HW12.1 / HW12.2: results/table_hw12_1.csv (Colab T4), results/table_hw12_2.csv (RTX 4090). Earlier 20,000-sample MPS sweeps: results/reduced_budget_20k/.
