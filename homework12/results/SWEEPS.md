# HW12 Part 2 sweeps -- measurement and analysis (distillation)

**Read this first -- reduced budget.** The Colab T4 quota ran out before any sweep run finished, so every number in this file comes from a
*local* run on an Apple-silicon Mac (MPS), `tools/run_sweeps_local.py`, which executes the cells of `hw12_part2_sweeps_colab.ipynb` with two
changes: (1) the student trains on a **20,000-sample, class-stratified-by-chance random subset** of AG News train (seeded, `SEED=2096`; teacher
logits extracted for that subset only) instead of all 120,000; (2) memory is measured with MPS counters. Everything else is as in the earlier
Colab Part 2 run: DistilBERT-base-uncased from the same checkpoint for every run, 2 epochs, batch 64, AdamW lr 5e-5, 6 % warm-up, max length 128,
fp32 (no AMP on MPS), loss = alpha*CE + (1-alpha)*T^2*KL(softmax(teacher/T) || softmax(student/T)), evaluation on the full 7,600-sample test set.
Because of the smaller training set, absolute accuracies (about 92.6-92.8 %) are ~2 points below the full-budget Colab students (94.6 %) and **must
not be compared to them**; only comparisons *within* this file are meaningful. The teacher (BERT-base, 94.43 %) is the same model in both.
The two parts (GPTQ, distillation) are kept separate: no table here mixes quantised and distilled models.

## 1. Temperature sweep (alpha = 0.5), fresh student per T

| T | test accuracy | epoch-1 accuracy | train time |
|---|---|---|---|
| 1  | **92.75 %** | 92.18 % | 11.8 min |
| 2  | 92.71 % | 92.00 % | 13.8 min |
| 5  | 92.57 % | 91.64 % | 16.0 min |
| 10 | 92.62 % | 91.79 % | 15.4 min |

**Best temperature: T = 1** (92.75 %). Caveats: (a) the whole spread is 0.18 points, smaller than the binomial standard error of one accuracy on
7,600 test samples (about 0.30 pts at 92.7 %), so the four temperatures are not statistically distinguishable and "best" is a tie-break on a
single seed; (b) T is chosen on the test set (the assignment gives no validation split), so 92.75 % is an optimistically selected number;
(c) at T = 1 the soft-target term is the plain KL to the teacher's probabilities. Higher T did not help here, which is plausible at this
size: the teacher is already ~99 % accurate on the train subset and its T=1 distribution is confident but not one-hot (e.g. 0.977/0.022), so
the extra "dark knowledge" exposed by T>1 adds little over the hard labels. We did not test that explanation.

## 2. Loss-weighting sweep (T fixed at the best value, T = 1), fresh student per alpha

| alpha (CE weight) | test accuracy | epoch-1 accuracy |
|---|---|---|
| 0.25 | 92.66 % | 92.11 % |
| 0.50 | 92.76 % | 92.18 % |
| 0.75 | 92.76 % | 92.09 % |

alpha = 0.5 and 0.75 tie at 92.76 % (7,050 of 7,600 correct); alpha = 0.25 is 0.10 pt (8 samples) lower. That gap is far inside the ~0.30-pt
standard error, so **the loss weighting made no measurable difference** in this setup; "best" is alpha = 0.5 only by a tie with 0.75
(we keep 0.5, the assignment's default, and it is the model used below).

Reproducibility check: the identical configuration (T = 1, alpha = 0.5) was trained twice from the same seed, once as part of the T sweep
and once as part of the alpha sweep: 92.75 % vs 92.76 %, i.e. one test sample apart. With a fixed seed, data order and initialisation, the run is
close to deterministic, so this is **not** an estimate of seed-to-seed variance (which we did not measure; it would require several seeds).
Loss curves for all seven runs: `figures/sweep_loss_trends.png` (the KL term falls to about 0.13 and CE to about 0.16 in every run).

## 3. Per-class accuracy, teacher vs best student (T = 1, alpha = 0.5; 1,900 test samples per class)

| class | teacher | student | change | teacher right / student wrong | student right / teacher wrong |
|---|---|---|---|---|---|
| WORLD    | 94.89 % | 92.32 % | **-2.58 pts** | 74 | 25 |
| SPORTS   | 98.84 % | 98.21 % | -0.63 pts | 17 | 5 |
| BUSINESS | 91.37 % | 88.89 % | -2.47 pts | 89 | 42 |
| SCI/TECH | 92.63 % | 91.63 % | -1.00 pts | 78 | 59 |

**Class that degrades most: WORLD (-2.58 pts)**, but BUSINESS is within 0.1 pt of it (-2.47) -- with 1,900 samples per class that ordering is
not reliable; both are the classes that lose most. SPORTS, the easiest class for both models, loses least.

Five test samples (random draw, `SEED = 2096`, from the 74 WORLD samples the teacher gets right and the student gets wrong; full output in
`results/per_class_examples.txt`):

1. #6965 -- "Justices hear cases on shipping wine ... States that block direct shipments of wine to consumers ... faced skeptical comments from Supreme Court justices" -- teacher WORLD (1.00), student BUSINESS (0.56)
2. #7238 -- "Bangladesh boss slams detractors -- Bangladesh's coach says they still deserve Test status after their 30th defeat, to India." -- teacher WORLD (1.00), student SPORTS (0.96)
3. #7344 -- "Briefly: Israel, Egypt and US trade pact ... allows Egyptian industry to sell products using Israeli parts duty free in America." -- teacher WORLD (0.99), student BUSINESS (0.71)
4. #295 -- "Producer sues for Rings profits -- Hollywood producer Saul Zaentz sues the producers of The Lord of the Rings for $20m in royalties." -- teacher WORLD (1.00), student BUSINESS (0.41)
5. #1149 -- "Alert shuts Los Angeles airport -- Parts of Los Angeles international airport are temporarily closed down amid reports of a security breach." -- teacher WORLD (0.92), student BUSINESS (0.73)

**What they have in common.** All five are labelled WORLD, but four of them are *about* another class's subject matter: commerce and law (wine
shipments, a trade pact, a royalties lawsuit) or sport (Test cricket); the fifth is a US airport security alert. Three of the five (the Supreme
Court case, the Hollywood lawsuit, the Los Angeles airport) are US-domestic stories, so the WORLD label reflects the news section they came from
rather than their topic. The student predicts BUSINESS for four of the five and SPORTS for one, i.e. the class whose vocabulary the text uses.
The teacher is confident on all five (0.92-1.00), whereas the student is mostly unsure (0.41-0.73 in four of five; the cricket item is the exception
at 0.96). They are also short headline-plus-one-sentence items
(25-48 tokens vs a test mean of 52.5), but that is a weak signal -- the mean over all 258 teacher-right/student-wrong samples is 49.8 tokens.
Over all 258 such samples, the student's errors concentrate in the BUSINESS<->SCI/TECH pair (71 + 46) and WORLD->BUSINESS (29). A plausible reading,
which these examples do not prove, is that the smaller student relies more on topic words and less on the style or source cues the teacher
learned, so it fails when a label is only weakly tied to the topic. Five examples cannot establish that.

## 4. Tables HW12.1 and HW12.2 (the assignment text numbers them "HW11.x"; renamed to this homework's number)

**Table HW12.1 -- Base LLM vs GPTQ LLM** (facebook/opt-125m, Colab T4, CUDA; measured in the earlier Part 1 run, `results/part1_gptq_summary.csv`).
Quality metric = Wikitext2 perplexity (lower is better). Latency = batch-1 generation latency per request, ms.

| Configuration | Quality metric (Wikitext2 perplexity, lower is better) | p50 / p95 latency (ms) | Peak memory (GB) | Size on disk (MB) |
|---|---|---|---|---|
| Base LLM (opt-125m, fp16) | 27.656 | 582.4 / 776.5 | 1.412 | 250.5 |
| GPTQ-quantized LLM (4-bit, g128) | 30.976 | 985.7 / 1369.8 | 1.155 | 125.1 |

*Table HW12.1 -- GPTQ comparison on the same LLM/task.* (Assignment text says HW11.1.)

**Table HW12.2 -- Teacher BERT-base vs best distilled student** (this local MPS run; batch-1 forward latency over 200 test samples, ms;
`results/table_hw12_2.csv`). The student is the T = 1, alpha = 0.5 model trained on the 20k-sample budget.

| Configuration | Accuracy | p50 / p95 latency (ms) | Peak memory (GB) | Size on disk (MB) |
|---|---|---|---|---|
| Teacher (BERT-base) | 94.43 % | 8.70 / 13.03 | 0.439 | 438.0 |
| Best distilled student (DistilBERT, T = 1, alpha = 0.5) | 92.76 % | 4.38 / 6.48 | 0.268 | 267.8 |

*Table HW12.2 -- the separate distillation comparison on AG News.* (Assignment text says HW11.2.)

Measurement notes: the two tables are on different hardware (CUDA T4 vs Apple MPS) and different memory counters (`torch.cuda.max_memory_allocated`
vs the largest `torch.mps.current_allocated_memory()` seen during inference on 1,024 samples, measured in a fresh process per model by
`tools/measure_mem_mps.py`; MPS has no peak counter). Use each table's *ratios*, not cross-table absolute values. An earlier in-notebook
MPS memory column (2.156 GB for both models) was discarded: it read the allocator's driver pool, not the model's use. The student's accuracy
is from the reduced 20k-sample budget (full-budget Colab students scored 94.6 %, see the README), so its 1.67-pt gap to the teacher here is
partly a training-budget effect.

## 5. Quantization vs distillation (measurements, not cross-task accuracy comparisons)

GPTQ 4-bit halved the opt-125m checkpoint (250.5 -> 125.1 MB, -50.1 %) and cut peak GPU memory by 18.2 % (1.412 -> 1.155 GB), at a cost of
+3.3 perplexity (+12.0 % relative to its own baseline) and a *slower* generation on the T4 (p50 582 -> 986 ms, 1.69x; p95 1.76x), because the
4-bit kernels dequantise on the fly and this model is too small for memory traffic to dominate. Distillation replaced BERT-base with a 6-layer
DistilBERT that is 38.8 % smaller on disk (438 -> 268 MB), uses 39 % less inference memory (0.439 -> 0.268 GB) and halves batch-1 latency
(p50 8.70 -> 4.38 ms, p95 13.03 -> 6.48 ms), at a cost of 1.7 accuracy points relative to its own teacher in this reduced-budget run (the earlier
full-budget run showed no measurable gap, within noise). The costs differ in kind: quantization needs no training and keeps the architecture, but
bought no speed here; distillation needs a training run and a teacher, and changes the model. For a **latency-bound** deployment I would try
distillation first, since it is the only one of the two that made inference faster in our measurements; for a **memory- or storage-bound**
deployment I would try GPTQ first, since it gave the largest reduction in checkpoint size (-50.1 % vs -38.8 %) with no retraining, while
remembering that its measured peak-memory saving was only 18 % and that the two memory numbers come from different hardware and counters.
