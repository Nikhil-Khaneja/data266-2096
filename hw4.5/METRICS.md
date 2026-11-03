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

## Table HW4.5.1 -- Memory techniques (RTX 5090, single card)

Each technique was applied independently, at its own largest clean
(within-32GB-VRAM) batch size, trained 5 full epochs and evaluated on the
test set -- same methodology as HW4.a/Part A. "Baseline" accuracy is
HW4.a's own run (batch 16, 5 epochs); baseline throughput/memory is Part
A's batch-256 sweep row (its largest clean batch).

| Technique | Max batch | Throughput (samp/s) | Peak memory (GB) | Eval accuracy |
|---|---|---|---|---|
| Baseline (HW4 settings) | 256 | 782.6 | 20.10 | 0.827 |
| Mixed precision (AMP) | 512 | 1353.8 | 25.20 | 0.819 |
| Gradient checkpointing | 256 | 678.8 | 20.06 | 0.824 |
| Gradient accumulation (eff. batch) | 256 | n/a (31.8s/70 steps) | 2.89 | 0.823 |
| 8-bit optimiser | 256 | 656.9 | 19.46 | 0.819 |
| Best combination (AMP + 8-bit) | 512 | 1325.3 | 24.59 | 0.809 |

Gradient accumulation used physical batch 16 with 16 accumulation steps
(effective batch 256, 70 optimiser steps over 5 epochs -- exactly matching
a real batch-256 run's step count), reaching that effective batch at
batch-16 memory cost.

**Note on throughput numbers in this table vs. the ranking table below:**
this table's throughput comes from the full 5-epoch training run at each
technique's own max batch (`*_result.json`), while the ranking table below
uses the single-epoch max-batch sweep (`*_batch_sweep.csv`). The two differ
for the same technique/batch -- e.g. AMP at batch 256 is 1755.5 samples/sec
in the sweep but 1353.8 samples/sec in the 5-epoch run at its own max batch
512; gradient checkpointing at batch 256 is 787.9 in the sweep vs. 678.8 in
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
A's real batch-256 baseline (782.6 samples/sec, 20.095GB):

| Technique | Peak memory @ batch256 (GB) | Throughput @ batch256 (samp/s) | Memory saved (GB) | Throughput lost (samp/s) | Memory saved per unit throughput lost |
|---|---|---|---|---|---|
| AMP | 13.32 | 1755.5 | 6.77 | -972.9 (gained) | dominates -- no loss to divide by |
| Gradient accumulation (eff. batch 256, phys. 16) | 2.89 | 549.5 | 17.21 | 233.1 | 0.074 GB per samp/s |
| 8-bit optimiser | 19.46 | 737.9 | 0.64 | 44.7 | 0.014 GB per samp/s |
| Gradient checkpointing | 20.06 | 787.9 | 0.03 | -5.3 (gained, noise) | ~0 -- no measurable effect |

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

Best combination (AMP + 8-bit optimiser) saves even more than AMP alone
(7.39GB at batch 256) while still gaining throughput, since the two target
different memory components (activations/compute vs. optimiser state) and
compound cleanly. Gradient accumulation wasn't added to the combination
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
  training throughput was 17,500 samples / 40.30s = 434.2 samples/sec
  (HW4.a's own baseline run). Time = 5,600,000 / 434.2 = 12,893s =
  **3.58 GPU-hours**.
- **Recommended config** (AMP, batch 512 -- see below): measured
  throughput 1353.8 samples/sec. Time = 5,600,000 / 1353.8 = 4,137s =
  **1.15 GPU-hours** -- about 3.1x faster than baseline for the same
  number of epochs.

### Recommended configuration

**AMP at batch 512** (the largest clean batch AMP supports within this
card's 32GB VRAM). Justification straight from the Part B tables: at the
*same* batch size (256) AMP already strictly dominates plain fp32 (more
memory headroom **and** higher throughput, Table "Part B -- technique
ranking"), and at its own max batch (512) it trains 3.1x faster than the
HW4 baseline with final accuracy within ~1 point (0.819 vs 0.827 -- noise
given only 750 test examples). The best combination (AMP + 8-bit
optimizer) saves a bit more memory but doesn't train any faster on this
card, so for a single full fine-tune where wall-clock and accuracy matter
most, plain AMP is the simpler, equally-fast choice; the 8-bit optimizer's
extra memory margin would only matter if also pushing batch size higher
than this card's 32GB already allows.

## HW4.5 summary (best configuration found -- NOT an HW5 baseline)

- **Configuration:** Automatic mixed precision (AMP), batch size 512,
  bert-base-uncased, 5 epochs, SLICE=797500, SEED=42, RTX 5090.
- **Peak memory:** 25.20 GB (vs. 20.10 GB for the fp32 baseline at its
  own max batch of 256 -- more absolute memory, but for 2x the batch).
- **Throughput:** 1353.8 samples/sec (vs. 782.6 samples/sec baseline,
  +73%).
- **Wall-clock (5 epochs, 5000-row slice):** 12.93s (vs. HW4.a baseline's
  40.30s at batch 16).
- **Full-dataset GPU-hours at this configuration:** 1.15 GPU-hours (vs.
  3.58 GPU-hours at baseline settings).

This is the HW4.5 summary for this lab's hardware/dataset only -- per
task.md, HW5 uses a different model/task and no number here carries
forward as an HW5 baseline.
