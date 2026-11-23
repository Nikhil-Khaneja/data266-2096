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
