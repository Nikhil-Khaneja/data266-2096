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

Model: `gpt2` (different from the BERT classifier in part_4a_bert), on the
local RTX 5090, inside the official `vllm/vllm-openai` Docker image.
64 prompts per configuration, `max_new_tokens=50`.

| Configuration | Tokens/sec | p50 latency (ms) | p95 latency (ms) |
|---|---|---|---|
| HF pipeline, batch 1 | 171.0 | 344.6 | 588.7 |
| vLLM, batch 1 | 732.9 | 65.7 | 79.3 |
| vLLM, batch 8 | 5153.6 | 77.0 | 90.4 |
| vLLM, batch 32 | 9984.9 | 169.0 | 169.0 |

(vLLM batch 32's p50 and p95 are identical because 64 prompts fit in
exactly 2 rounds of 32 -- see part_4a_vllm/benchmark.py's documented
per-round latency approximation.)

Custom prompt/model demo: prompt "Write a one-sentence review of a GPU
that can train BERT in under a minute:" -> gpt2 (a base, non-instruct
model) continued with a rambling multi-sentence completion rather than a
single review sentence, which is expected -- full output in
`results/part_4a_vllm/custom_prompt_demo.txt`.

**At which batch size does per-request latency become worse than the
baseline while total throughput is still improving, and which number
matters for an interactive application?** Never, in this run: vLLM's p50
latency stays at or below the HF pipeline baseline at every batch size
tested (65.7-169.0ms vs. the baseline's 344.6ms), even as batch size
climbs from 1 to 32 and throughput rises almost 60x (732.9 to 9984.9
tok/s). Batch 32 does start to cost latency relative to vLLM's own batch
1 (169.0ms vs 65.7ms, from queuing more requests per round), so if this
trend continued to larger batches, per-request latency would eventually
exceed the baseline while throughput kept climbing. For an interactive
application, p50/p95 **latency** is what matters (the user feels each
response), not aggregate throughput, which only matters for a batch/
offline workload or overall serving cost.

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

## Part A -- Batch scaling to the memory wall

Only one GPU was available for this assignment (RTX 5090, 32GB) -- per the
instructor's clarification that one GPU is enough, this section reports
single-card results and does not compute a cross-card VRAM/batch-size
ratio (there is no second card's numbers to form one from).

| Batch size | Throughput (samples/sec) | Peak memory (GB) | Time/epoch (s) |
|---|---|---|---|
| 16 | 450.4 | 2.44 | 7.77 |
| 32 | 566.8 | 3.65 | 6.17 |
| 64 | 667.1 | 5.99 | 5.25 |
| 128 | 715.6 | 10.71 | 4.89 |
| 256 | 782.6 | 20.09 | 4.47 |
| 512 | 5.8 | 38.76 | 601.89 |

Largest batch that ran within native 32GB VRAM: **256**. Batch 512
technically completed, but `peak_memory_gb` (38.76) exceeds the card's
physical VRAM -- Windows' WDDM driver silently spilled into "shared GPU
memory" (system RAM over PCIe) instead of raising a clean out-of-memory
error, which collapsed throughput by ~135x (782.6 -> 5.8 samples/sec) and
epoch time from 4.47s to 601.9s. Batch 1024 then hard-crashed the process
(exit code 255, no Python traceback -- not a catchable
`torch.cuda.OutOfMemoryError`) once even that fallback was exhausted.

Throughput stops improving (and in fact collapses) beyond **batch 256**
-- see `figures/part_a_throughput_vs_batch_size.png`. Since only one card
was tested, whether this is "the same on both cards" cannot be answered
here.

## Part C -- Multi-GPU (optional per instructor clarification)

- Pairing used: Kaggle "GPU T4 x2" (homogeneous, single-node, PCIe), or
  "Part C skipped (optional)" if not completed
- Throughput vs single-GPU baseline:
- Scaling efficiency:
- Communication overhead per step:

## Part E -- Analysis

- GPU-hours for one full fine-tune:
- Recommended configuration:
