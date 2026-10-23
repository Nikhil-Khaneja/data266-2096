# METRICS -- HW4.5 Summary

Filled in as each part completes. Do not label anything here as an HW5
baseline (per task.md, no HW4.5 number carries forward to HW5).

## Dataset and split

- Dataset: `kazanova/sentiment140`
- SLICE: 0 (rows 0-4999, or fewer if the dataset has fewer remaining -- see
  part_4a_bert output for the exact row range used)
- SEED: 42
- Split: 70% train / 15% validation / 15% test

## Table HW4.1 -- Serving comparison (HW4.a)

| Configuration | Tokens/sec | p50 latency (ms) | p95 latency (ms) |
|---|---|---|---|
| HF pipeline, batch 1 | | | |
| vLLM, batch 1 | | | |
| vLLM, batch 8 | | | |
| vLLM, batch 32 | | | |

## HW4 baseline (carried into HW4.5 only)

- Peak GPU memory:
- Wall-clock training time:

## Table HW4.5.1 -- Memory techniques (one row set per card)

| Technique | Max batch | Throughput (samp/s) | Peak memory (GB) | Eval accuracy |
|---|---|---|---|---|
| Baseline (HW4 settings) | | | | |
| Mixed precision | | | | |
| Gradient checkpointing | | | | |
| Gradient accumulation | | | | |
| 8-bit optimiser | | | | |
| Best combination | | | | |

## Part C -- Multi-GPU

- Pairing used: Kaggle "GPU T4 x2" (homogeneous, single-node, PCIe)
- Throughput vs single-GPU baseline:
- Scaling efficiency:
- Communication overhead per step:

## Part E -- Analysis

- GPU-hours for one full fine-tune:
- Recommended configuration:
