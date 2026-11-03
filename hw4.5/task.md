HW4.5 — GPU Assignment II: Training Throughput and Memory Engineering
 

4.a BERT Fine-Tuning and vLLM Inference
1. BERT sentiment classifier on Twitter data
Data preprocessing using BertTokenizer; create tensor datasets; initialise BertForSequenceClassification for fine-tuning; train and evaluate; save and reload the model for custom inference.
2. vLLM inference
Implement model inference using vLLM. Try a different model from the Hugging Face Model Hub and experiment with your own prompt.

Training curves, class behavior, and serving throughput
Use up to 5,000 consecutive Twitter rows beginning at SLICE and report the exact row range. If fewer than 5,000 rows remain, use all remaining rows. Split the working subset 70% train, 15% validation, and 15% test using SEED, and use SEED for training initialization.
Report per-epoch training and validation loss and validation accuracy, and state the epoch at which validation stopped improving. If you trained past that point, say what it cost you.
Report a confusion matrix and per-class precision and recall. Identify your worst class and paste five misclassified examples from it, with a one-line diagnosis of each.
Record peak GPU memory and wall-clock training time for this HW4 fine-tune. These values are used as the baseline for HW4.5 only.
vLLM throughput: measure tokens per second and request latency at batch sizes 1, 8 and 32, against a plain Hugging Face pipeline baseline at batch size 1. Report p50 and p95 latency and total throughput.
Answer in three or four sentences: at which batch size does per-request latency become worse than the baseline while total throughput is still improving, and which of those two numbers matters for an interactive application?
 

Configuration

Tokens/sec

p50 latency (ms)

p95 latency (ms)

HF pipeline, batch 1

vLLM, batch 1

vLLM, batch 8

vLLM, batch 32

Table HW4.1 — Serving comparison. Keep the HW4 training memory/time measurements with this assignment for use in HW4.5.

 

4.5

GPU system required: RTX 5090, RTX 4090, own GPU system, Kaggle or colab. Two weeks. It uses the fine-tune Bert from HW4.a to study training throughput and memory engineering on real hardware.

In HW4.a you fine-tuned models and recorded peak memory and wall-clock time. This lab asks how those same HW4 settings change under different memory and scaling techniques. HW5 uses a different model/task, so no HW4.5 number is carried forward as an HW5 baseline.

Part A — Batch scaling to the memory wall
Take the HW4.a fine-tune unchanged. On each card, scale batch size by powers of two until you hit an out-of-memory error. Report the largest batch that runs, throughput in samples per second, peak memory and time per epoch at each batch size.
Plot throughput against batch size for both cards. Identify the batch size beyond which throughput stops improving, and state whether it is the same on both cards.
Report the ratio of maximum batch sizes between the two cards and compare it to the ratio of their VRAM. Explain in two or three sentences why these two ratios are not equal.
Part B — Memory techniques, measured one at a time
Apply each of the following independently, not together, so that you can attribute the effect. Then apply your best combination.

Automatic mixed precision. Report maximum batch size, throughput, peak memory and final evaluation accuracy against your Part A baseline.
Gradient checkpointing. Same four measurements. This one trades compute for memory, and your throughput number should show it; say by how much.
Gradient accumulation to reach a large effective batch on a small physical batch. Report the effective batch achieved, wall-clock time to the same number of optimiser steps, and accuracy.
An 8-bit or memory-efficient optimiser. Same four measurements.
Produce one table ranking the four techniques by memory saved per unit of throughput lost. State which you would apply first, and which you would not bother with on a 32 GB card.
Part C — Two cards at once (use any 1 GPU) 
Run distributed data parallel training using the two-GPU pairing designated by the instructor for your lab slot. Record whether it is homogeneous or heterogeneous and whether it is single-node or multi-node. Report throughput against the corresponding single-GPU baseline and compute scaling efficiency. If the lab cannot provide a supported two-GPU pairing, obtain an instructor-approved alternative before the deadline rather than choosing a different topology yourself.
Measure and report communication overhead per step. State the actual interconnect path used by your run (for example, PCIe within one node or the lab network between nodes), report the effective communication bandwidth you observed, and state whether communication or computation dominates at your batch size.
Explain the scaling behavior of the pairing you actually used. For a heterogeneous pair, discuss synchronization and waiting on the slower worker; for a homogeneous pair, discuss the measured communication overhead. Do not add a second pairing unless the instructor explicitly assigns it.
State the batch size at which multi-GPU becomes worth the overhead on your setup, with the evidence.
Part D — Serving, revisited on real hardware
Re-run your HW.4a vLLM benchmark on both cards. Report tokens per second and p50 and p95 latency at batch sizes 1, 8 and 32.
Measure KV cache memory as a function of context length at a fixed batch size, and report the longest context each card can serve at batch size 8 before exhausting memory.
Compare against the numbers you reported in HW4. If they differ substantially, explain what changed: hardware, precision, or a measurement flaw in your earlier run. All three are acceptable answers if evidenced.
Part E — Analysis and summary
Using the training speed you measured, how many GPU-hours does one full fine-tune take on your GPU? Show how you calculated it.
State the single configuration you would use for a full fine-tune given the lab's hardware, with justification from your tables.
Record the best peak-memory, throughput, and wall-clock configuration clearly in METRICS.md as the HW4.5 summary. Do not label it as an HW5 baseline.
 

Technique

Max batch

Throughput (samp/s)

Peak memory (GB)

Eval accuracy

Baseline (HW4 settings)

Mixed precision

Gradient checkpointing

Gradient accumulation

8-bit optimiser

Best combination

Table HW4.5.1 — Report this table once per card.

Deliverables. Repository tagged hw4-5, both UUID captures, all figures, METRICS.md with the HW4.5 summary, RUN_LOG.txt, AI_USE.md, reservation record, and GPU-hour record.