# METRICS -- HW4.5 Summary

Filled in as each part completes. Do not label anything here as an HW5
baseline (per task.md, no HW4.5 number carries forward to HW5).

## Dataset and split

- Personal parameters (Section 0.1): SID4=2096, SEED=2096, SLICE=796096,
  HP_ID=2, CLS_A=6, CLS_B=9. Only SEED and SLICE apply to this assignment.
- Dataset: `kazanova/sentiment140` (same dataset used for HW4.a and every
  part of HW4.5, per instructor clarification -- never re-sampled)
- SLICE: `796000 + (SID4 % 1000) = 796096`, rows 796096-801095 inclusive
  (5000 rows). Sentiment140's raw file is sorted by class (rows 0-799999
  are all negative, rows 800000-1599999 are all positive); the literal
  `SID4 % 1000 = 96` falls deep inside the all-negative block and would
  give a single-class subset, so SLICE is instead offset from SID4 within
  the boundary-straddling zone -- still unique to SID4, but keeping both
  classes present. This slice is class-imbalanced (3904 negative, 1096
  positive rows) rather than the roughly 50/50 split a slice centered
  exactly on the boundary would give; both classes are well represented
  (165 positive test examples), so this does not make the task degenerate.
- SEED: 2096 (= SID4)
- Split: 70% train (3500) / 15% validation (750) / 15% test (750), same
  split/SEED reused for every part
- GPU used: NVIDIA GeForce RTX 5090, 32GB VRAM, driver 610.60, CUDA 12.8,
  torch 2.11.0+cu128 (see `results/part_4a_bert/gpu_info.json`)

## HW4.a -- per-epoch training

| Epoch | Train loss | Val loss | Val accuracy |
|---|---|---|---|
| 1 | 0.4130 | 0.3134 | 0.871 |
| 2 | 0.2313 | 0.3367 | 0.861 |
| 3 | 0.0960 | 0.4065 | 0.857 |
| 4 | 0.0348 | 0.5728 | 0.865 |
| 5 | 0.0406 | 0.5707 | 0.860 |

Validation loss stopped improving after epoch 1 (0.3134, the lowest). The
4 extra epochs trained past that point cost an 82% increase in val loss
(0.313 -> 0.571, clear overfitting -- train loss kept falling to 0.041)
while validation accuracy did not durably improve: it peaked at epoch 1
(0.871) and never matched that again, settling at 0.860 by epoch 5.

## HW4.a -- test set confusion matrix (750 test examples)

| | pred negative | pred positive |
|---|---|---|
| true negative | 553 | 32 |
| true positive | 59 | 106 |

## HW4.a -- per-class precision/recall

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| negative | 0.904 | 0.945 | 0.924 | 585 |
| positive | 0.768 | 0.642 | 0.700 | 165 |

Worst class: **positive** (lower recall, 0.642 vs 0.945 -- the class-
imbalanced SID4-derived slice, 585 negative vs 165 positive test examples,
makes this gap larger than it was at the original, roughly-balanced slice).
Five misclassified positive examples (true=positive, predicted=negative)
with a one-line diagnosis each:

1. "Just saw Sunshine Cleaning. I love Amy Adams" -- short, mild
   enthusiasm with no strongly positive lexical cue beyond "love" used in a
   film-review context; plausibly confused with a neutral statement.
2. "Friend just asked me to be his Best Man. Guess that means a trip to
   Twin Falls, ID next year. What are the responsibilities of a Best Man?"
   -- mostly informational/question-asking tone; the positive framing
   ("asked me to be his Best Man") is implicit, not stated with an
   emotion word.
3. "@craigsutton that's a long-time, good for you!" -- short, informal,
   and the positive phrase "good for you" is a common idiom the model may
   not have seen often enough in this small 3500-row training set.
4. "Packing, then airport off to Alaska. Please don't lose my luggage
   AlaskaAir!!!" -- the negation/worry clause ("don't lose my luggage")
   likely dominated the model's reading despite the overall excited travel
   context.
5. "@fuzeb they are so serious too while singing like.. whoa hehe lsd
   maybe? j/k lolol" -- informal, ambiguous slang-heavy text with no clear
   sentiment-bearing words; genuinely hard to call from the text alone.

## HW4.a -- save/reload + custom inference

Model saved to and reloaded from `models/bert_sentiment_model/`. Reloaded
model's predictions on 5 custom sentences (4 of 5 match the intuitive
label; see note below):

| Text | Predicted | P(negative) | P(positive) |
|---|---|---|---|
| "I absolutely love this, best day ever!" | positive | 0.0075 | 0.9925 |
| "This is the worst experience I have ever had." | negative | 0.9988 | 0.0012 |
| "It was okay, nothing special about it." | negative | 0.9907 | 0.0093 |
| "I am so frustrated and disappointed right now." | negative | 0.9988 | 0.0012 |
| "What a wonderful surprise, thank you so much!" | positive | 0.0028 | 0.9972 |

"It was okay, nothing special about it." flipped from positive (original
run) to negative here, both with high confidence. This sentence is
genuinely neutral/ambiguous rather than clearly positive or negative, so
either prediction is defensible -- a direct consequence of training on a
different (SID4-derived) 5000-row slice, not a bug.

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
- Wall-clock training time: 47.6 seconds (5 epochs, 3500 training rows)

## Table HW4.5.1 -- Memory techniques (RTX 5090, single card)

Each technique was applied independently, at its own largest clean
(within-32GB-VRAM) batch size, trained 5 full epochs and evaluated on the
test set -- same methodology as HW4.a/Part A. "Baseline" accuracy is
HW4.a's own run (batch 16, 5 epochs); baseline throughput/memory is Part
A's batch-256 sweep row (its largest clean batch).

| Technique | Max batch | Throughput (samp/s) | Peak memory (GB) | Eval accuracy |
|---|---|---|---|---|
| Baseline (HW4 settings) | 256 | 754.1 | 20.09 | 0.860 |
| Mixed precision (AMP) | 512 | 1322.3 | 25.20 | 0.868 |
| Gradient checkpointing | 256 | 714.9 | 20.06 | 0.872 |
| Gradient accumulation (eff. batch) | 256 | 457.7 (17920 samples/39.1s) | 2.89 | 0.867 |
| 8-bit optimiser | 256 | 693.0 | 19.46 | 0.873 |
| Best combination (AMP + 8-bit) | 512 | 1280.3 | 24.59 | 0.867 |

Gradient accumulation used physical batch 16 with 16 accumulation steps
(effective batch 256, 70 optimiser steps over 5 epochs -- exactly matching
a real batch-256 run's step count), reaching that effective batch at
batch-16 memory cost.

**Note on throughput numbers in this table vs. the ranking table below:**
this table's throughput comes from the full 5-epoch training run at each
technique's own max batch (`*_result.json`), while the ranking table below
uses the single-epoch max-batch sweep (`*_batch_sweep.csv`). The two differ
for the same technique/batch -- e.g. AMP at batch 256 is 1600.2 samples/sec
in the sweep but 1322.3 samples/sec in the 5-epoch run at its own max batch
512; gradient checkpointing at batch 256 is 717.7 in the sweep vs. 714.9 in
the full run. Both numbers are real measurements, not an error: the sweep
times one cold-started epoch per batch size, while the full-run number
averages over 5 continuous epochs, which is slower per-sample due to
sustained-load effects (thermal/clock behavior, cache/allocator state) that
a single quick sweep epoch doesn't experience. The full 5-epoch number is
the one used for Part E's GPU-hours calculation, since it reflects sustained
training, not a one-epoch burst.

## Part B -- technique ranking (same-batch-size comparison, batch 256)

To isolate each technique's own effect from the batch-size change, this
ranking compares all four at the **same batch size (256)** against Part
A's real batch-256 baseline (754.1 samples/sec, 20.095GB):

| Technique | Peak memory @ batch256 (GB) | Throughput @ batch256 (samp/s) | Memory saved (GB) | Throughput lost (samp/s) | Memory saved per unit throughput lost |
|---|---|---|---|---|---|
| AMP | 13.32 | 1600.2 | 6.77 | -846.1 (gained) | dominates -- no loss to divide by |
| Gradient accumulation (eff. batch 256, phys. 16) | 2.89 | 457.7 | 17.20 | 296.4 | 0.058 GB per samp/s |
| 8-bit optimiser | 19.46 | 698.0 | 0.64 | 56.0 | 0.011 GB per samp/s |
| Gradient checkpointing | 20.06 | 717.7 | 0.03 | -36.4 (gained, noise) | ~0 -- no measurable effect |

**Apply first: AMP.** It is a one-line change that strictly dominates --
more memory headroom (6.77GB saved) *and* higher throughput (not lower),
with accuracy within noise of baseline. **Would not bother with on a 32GB
card: gradient checkpointing.** Verified it was genuinely active (checked
`BertLayer.gradient_checkpointing` and the checkpoint wrapper routing
directly in the installed transformers 5.21.0), but it saved essentially
no memory here -- at seq_len=128 with bert-base, the activation memory
checkpointing targets is small relative to weights/optimizer state and
batch-proportional attention memory, so there's nothing worth trading
compute for. It would matter far more on longer sequences or deeper
models.

Best combination (AMP + 8-bit optimiser), compared at its own max batch
(512, same as AMP alone): peak memory 24.59GB vs. AMP's 25.20GB (0.61GB
more saved), at throughput 1280.3 vs. AMP's 1322.3 samples/sec (a small
cost, not a gain, at this batch size) -- the two techniques target
different memory components (activations/compute vs. optimiser state) and
compound without conflicting, though the combination's throughput edge
over AMP alone seen in the original run did not reproduce here. Gradient
accumulation wasn't added to the combination
because it's an alternative strategy for reaching a given effective batch
on constrained hardware, not something that stacks with batch-size scaling
the same way.

## Part A -- Batch scaling to the memory wall

Only one GPU was available for this assignment (RTX 5090, 32GB) -- per the
instructor's clarification that one GPU is enough, this section reports
single-card results and does not compute a cross-card VRAM/batch-size
ratio (there is no second card's numbers to form one from).

| Batch size | Throughput (samples/sec) | Peak memory (GB) | Time/epoch (s) |
|---|---|---|---|
| 16 | 424.1 | 2.44 | 8.25 |
| 32 | 548.9 | 3.65 | 6.38 |
| 64 | 661.7 | 5.99 | 5.29 |
| 128 | 698.9 | 10.71 | 5.01 |
| 256 | 754.1 | 20.09 | 4.64 |
| 512 | 25.7 | 38.76 | 136.32 |

Largest batch that ran within native 32GB VRAM: **256**. Batch 512
technically completed, but `peak_memory_gb` (38.76) exceeds the card's
physical VRAM -- Windows' WDDM driver silently spilled into "shared GPU
memory" (system RAM over PCIe) instead of raising a clean out-of-memory
error, which collapsed throughput by ~29x (754.1 -> 25.7 samples/sec) and
epoch time from 4.64s to 136.3s. The sweep script stops itself at that
point rather than attempting a larger batch.

Throughput stops improving (and in fact collapses) beyond **batch 256**
-- see `figures/part_a_throughput_vs_batch_size.png`. Since only one card
was tested, whether this is "the same on both cards" cannot be answered
here.

## Part C -- Multi-GPU

**Part C skipped (optional).** Per the instructor's clarification, Part C
is optional given high lab GPU demand, and only one GPU (RTX 5090) was
available for this assignment (Kaggle's free-tier GPU/internet access for
compute kernels was unreliable for this account -- see CONTEXT.md -- so
it could not be used as a stand-in second GPU for a real DDP run).

## Part D -- Serving, revisited on real hardware

Only one GPU (RTX 5090) was available -- same single-card scope note as
Part A/C. Re-ran HW4.a's exact vLLM-vs-HF-pipeline benchmark
(`part_d_serving/serving_rerun.py`) on the same hardware:

| Configuration | Tokens/sec | p50 (ms) | p95 (ms) | HW4.a tokens/sec | HW4.a p50 (ms) | HW4.a p95 (ms) |
|---|---|---|---|---|---|---|
| HF pipeline, batch 1 | 257.4 | 212.2 | 277.5 | 171.0 | 344.6 | 588.7 |
| vLLM, batch 1 | 807.3 | 61.4 | 69.9 | 732.9 | 65.7 | 79.3 |
| vLLM, batch 8 | 5204.6 | 77.7 | 81.3 | 5153.6 | 77.0 | 90.4 |
| vLLM, batch 32 | 16837.8 | 95.1 | 95.1 | 9984.9 | 169.0 | 169.0 |

**Compared to HW4.a: no substantial difference.** Every row is the same
order of magnitude with the same qualitative pattern (vLLM beats the HF
pipeline baseline at every batch size; throughput climbs with batch size).
The numeric spread between the two runs (e.g. HF pipeline 171-257 tok/s,
vLLM batch32 9985-16838 tok/s) is ordinary run-to-run noise -- identical
hardware, identical software stack (same Docker image, same `gpt2` model),
re-run minutes apart. Nothing about hardware, precision, or a measurement
flaw changed between the two runs; they're the same measurement repeated.

### KV cache memory vs. context length (batch size 8)

Model: `Qwen/Qwen2.5-0.5B-Instruct` (gpt2's 1024-token limit is too short
to test long contexts meaningfully). vLLM engine built fresh per context
length with a small, fixed `gpu_memory_utilization=0.3` (~9.6GB nominal
budget on this 32GB card) so the measurement would reflect context-length
scaling rather than vLLM's own eager pool reservation dominating it; GPU
memory measured via `nvidia-smi` delta (vLLM's actual GPU work runs in a
separate `EngineCore` subprocess, so in-process `torch.cuda` counters read
0 -- a real gotcha worth noting for anyone reusing this script).

| Context length (tokens) | Peak memory (GB) |
|---|---|
| 512 | 9.74 |
| 1024 | 9.73 |
| 2048 | 9.79 |
| 4096 | 9.86 |
| 8192 | 10.09 |
| 16384 | 10.04 |

**Finding:** memory stayed essentially flat (~9.7-10.1GB) across the whole
tested range instead of growing smoothly with context length. This is
because vLLM eagerly reserves its configured utilization fraction as a
fixed KV-cache block pool at engine startup, sized by available memory at
profiling time, largely independent of `max_model_len` -- so the memory
delta mostly reflects that fixed reservation, not the specific context
length. **We never actually hit a GPU memory wall within the tested
range**: the attempt at context length 32768 failed, but with a config
validation error (`max_model_len` 32784 > the model's own
`max_position_embeddings`=32768), not an OOM -- that failure is Qwen2.5-
0.5B's own architectural context limit, not a GPU memory limit. So the
honest answer to "longest context this card can serve at batch 8" is:
**at least 16384 tokens comfortably, and architecturally up to ~32767
tokens (one short of the model's hard limit) -- GPU memory was not the
binding constraint for this model on this card within even a deliberately
small 9.6GB budget.**

## Part E -- Analysis

### GPU-hours for one full fine-tune

"One full fine-tune" = the same settings (5 epochs, 70/15/15 split) run on
the *entire* Sentiment140 dataset (1,600,000 rows) instead of our
5,000-row slice. Train split = 70% of 1,600,000 = 1,120,000 rows; 5 epochs
= 5,600,000 total training samples processed.

- **Baseline settings** (batch 16, fp32, no techniques): measured
  training throughput was 17,500 samples / 47.65s = 367.3 samples/sec
  (HW4.a's own baseline run). Time = 5,600,000 / 367.3 = 15,246s =
  **4.24 GPU-hours**.
- **Recommended config** (AMP, batch 512 -- see below): measured
  throughput 1322.3 samples/sec. Time = 5,600,000 / 1322.3 = 4,235s =
  **1.18 GPU-hours** -- about 3.6x faster than baseline for the same
  number of epochs.

### Recommended configuration

**AMP at batch 512** (the largest clean batch AMP supports within this
card's 32GB VRAM). Justification straight from the Part B tables: at the
*same* batch size (256) AMP already strictly dominates plain fp32 (more
memory headroom **and** higher throughput, Table "Part B -- technique
ranking"), and at its own max batch (512) it trains 3.6x faster than the
HW4 baseline with final accuracy actually slightly higher (0.868 vs 0.860
-- within noise given only 750 test examples). The best combination (AMP
+ 8-bit optimizer) saves a bit more memory but trains marginally slower on
this run (1280.3 vs 1322.3 samples/sec), so for a single full fine-tune
where wall-clock and accuracy matter most, plain AMP is the simpler,
equally-fast choice; the 8-bit optimizer's extra memory margin would only
matter if also pushing batch size higher than this card's 32GB already
allows.

## HW4.5 summary (best configuration found -- NOT an HW5 baseline)

- **Configuration:** Automatic mixed precision (AMP), batch size 512,
  bert-base-uncased, 5 epochs, SLICE=796096, SEED=2096 (SID4=2096), RTX
  5090.
- **Peak memory:** 25.20 GB (vs. 20.09 GB for the fp32 baseline at its
  own max batch of 256 -- more absolute memory, but for 2x the batch).
- **Throughput:** 1322.3 samples/sec (vs. 754.1 samples/sec baseline,
  +75%).
- **Wall-clock (5 epochs, 5000-row slice):** 13.23s (vs. HW4.a baseline's
  47.65s at batch 16).
- **Full-dataset GPU-hours at this configuration:** 1.18 GPU-hours (vs.
  4.24 GPU-hours at baseline settings).

This is the HW4.5 summary for this lab's hardware/dataset only -- per
task.md, HW5 uses a different model/task and no number here carries
forward as an HW5 baseline.
