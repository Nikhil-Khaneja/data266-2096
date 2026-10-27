# METRICS -- HW4.5 Summary

Filled in as each part completes. Do not label anything here as an HW5
baseline (per task.md, no HW4.5 number carries forward to HW5).

## Dataset and split

- Dataset: `kazanova/sentiment140` (same dataset used for HW4.a and every
  part of HW4.5, per instructor clarification -- never re-sampled)
- SLICE: 797500, rows 797500-802499 inclusive (5000 rows). Sentiment140's
  raw file is sorted by class (rows 0-799999 are all negative, rows
  800000-1599999 are all positive); SLICE=0 would give an all-negative,
  single-class subset, so SLICE was chosen to straddle that boundary and
  give a real two-class problem.
- SEED: 42
- Split: 70% train (3500) / 15% validation (750) / 15% test (750), same
  split/SEED reused for every part
- GPU used: NVIDIA GeForce RTX 5090, 32GB VRAM, driver 610.60, CUDA 12.8,
  torch 2.11.0+cu128 (see `results/part_4a_bert/gpu_info.json`)

## HW4.a -- per-epoch training

| Epoch | Train loss | Val loss | Val accuracy |
|---|---|---|---|
| 1 | 0.4787 | 0.3900 | 0.828 |
| 2 | 0.2639 | 0.3827 | 0.837 |
| 3 | 0.1092 | 0.5809 | 0.841 |
| 4 | 0.0486 | 0.6832 | 0.835 |
| 5 | 0.0461 | 0.6391 | 0.827 |

Validation loss stopped improving after epoch 2 (0.3827, the lowest). The
3 extra epochs trained past that point cost a 67% increase in val loss
(0.383 -> 0.639, clear overfitting -- train loss kept falling to 0.046)
while validation accuracy did not durably improve: it peaked at epoch 3
(0.841) then fell back to 0.827 by epoch 5, below epoch 2's 0.837.

## HW4.a -- test set confusion matrix (750 test examples)

| | pred negative | pred positive |
|---|---|---|
| true negative | 314 | 61 |
| true positive | 81 | 294 |

## HW4.a -- per-class precision/recall

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| negative | 0.795 | 0.837 | 0.816 | 375 |
| positive | 0.828 | 0.784 | 0.805 | 375 |

Worst class: **positive** (lower recall, 0.784 vs 0.837). Five misclassified
positive examples (true=positive, predicted=negative) with a one-line
diagnosis each:

1. "Well she's going into hospital this morning. (jumps up and down with
   excitement)" -- model likely keyed on the negative-associated word
   "hospital" and missed the explicit positive emotion word "excitement".
2. "Back from school. NO MORE SCHOOL FOR TWO WEEKS" -- the negation phrase
   "NO MORE" was likely read as negative despite expressing relief/joy
   about a break.
3. "I saw them live a few years ago, surprised at how calm they looked on
   stage." -- low-intensity sentiment with no strong positive lexical
   cues; genuinely hard to call positive from the words alone.
4. "lol! you counted 15 times! Yeah, it was a drag today...wasn't sure if
   my tweets were going out. seems to behave now though" -- mixed-sentiment
   tweet; the explicit negative clause ("it was a drag today") likely
   outweighed the positive resolution in the model's view.
5. "I wish they are all ex red arrows and I have had the privilege of
   flying with them" -- the counterfactual framing "I wish" was likely
   read as wistful/negative despite the positive word "privilege".

## HW4.a -- save/reload + custom inference

Model saved to and reloaded from `models/bert_sentiment_model/`. Reloaded
model's predictions on 5 custom sentences (all correct):

| Text | Predicted | P(negative) | P(positive) |
|---|---|---|---|
| "I absolutely love this, best day ever!" | positive | 0.0007 | 0.9993 |
| "This is the worst experience I have ever had." | negative | 0.9991 | 0.0009 |
| "It was okay, nothing special about it." | positive | 0.0646 | 0.9354 |
| "I am so frustrated and disappointed right now." | negative | 0.9994 | 0.0006 |
| "What a wonderful surprise, thank you so much!" | positive | 0.0012 | 0.9988 |

## Table HW4.1 -- Serving comparison (HW4.a)

| Configuration | Tokens/sec | p50 latency (ms) | p95 latency (ms) |
|---|---|---|---|
| HF pipeline, batch 1 | | | |
| vLLM, batch 1 | | | |
| vLLM, batch 8 | | | |
| vLLM, batch 32 | | | |

## HW4 baseline (carried into HW4.5 only)

- Peak GPU memory: 2.48 GB (RTX 5090, batch size 16, max_length 128, 5 epochs)
- Wall-clock training time: 40.3 seconds (5 epochs, 3500 training rows)

## Table HW4.5.1 -- Memory techniques (one row set per card)

| Technique | Max batch | Throughput (samp/s) | Peak memory (GB) | Eval accuracy |
|---|---|---|---|---|
| Baseline (HW4 settings) | | | | |
| Mixed precision | | | | |
| Gradient checkpointing | | | | |
| Gradient accumulation | | | | |
| 8-bit optimiser | | | | |
| Best combination | | | | |

## Part C -- Multi-GPU (optional per instructor clarification)

- Pairing used: Kaggle "GPU T4 x2" (homogeneous, single-node, PCIe), or
  "Part C skipped (optional)" if not completed
- Throughput vs single-GPU baseline:
- Scaling efficiency:
- Communication overhead per step:

## Part E -- Analysis

- GPU-hours for one full fine-tune:
- Recommended configuration:
