# HW2.5 -- Precision, Bandwidth, and the Cost of Attention

Benchmark suite for the assignment. Everything here was written and
syntax/logic-checked on a CPU-only machine (no CUDA locally) -- the actual
runs happen on the RTX 4090 / RTX 5090 GPU lab machines.

## Layout

```
common/                  shared helpers: GPU identity, timing, CSV, run log, card specs
part_a_provenance/       nvidia-smi capture + vendor spec cross-check
part_b_precision/        Part B: matmul throughput across N and precision
part_c_bandwidth_compute/Part C: memory-bound vs compute-bound roofline
part_d_attention/        Part D: naive vs fused attention, OOM boundary, memory scaling
part_e_thermal/          Part E: 20-minute sustained load + thermal log
part_f_analysis/         Part F: auto-built summary table
results/                 CSV outputs (git-trackable, small)
figures/                 PNG plots
METRICS.md               fill in as you go; Part F table auto-pastes here
AI_USE.md                disclosure template
RUN_LOG.txt              auto-appended by every script (UUID-labelled)
run_all.sh                driver script -- read it, don't blindly run it
```

## Setup on the GPU machine

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
nvidia-smi   # sanity check the driver/card is visible
```

## Order of operations

1. **Part A**: `bash part_a_provenance/capture_nvidia_smi.sh` then
   `python part_a_provenance/record_card_specs.py`. Verify the numbers in
   `common/peak_specs.py` against NVIDIA's actual spec sheet for your card
   and update the `source` field -- the assignment wants your own citation,
   not a scraped secondary source.
2. **Part B**: `python part_b_precision/benchmark_matmul.py --try-fp8`,
   then `python part_b_precision/plot_matmul.py`.
3. **Part C**: `python part_c_bandwidth_compute/benchmark_bandwidth_compute.py`.
   Defaults to a 2^28-element fp32 elementwise add and an 8192x8192 fp32
   matmul; both are large enough to be past the launch-overhead regime.
4. **Part D**: `python part_d_attention/benchmark_attention.py`. This will
   deliberately OOM at some seq_len and print the coarse boundary, then
   bisect to single-token resolution. That takes a while on the largest
   sizes since we cleanly retry -- let it run. Then
   `python part_d_attention/plot_attention_memory.py`.
5. **Part E**: `python part_e_thermal/sustained_load.py --minutes 20`
   (twenty real minutes), then `python part_e_thermal/plot_thermal.py`.
6. **Part F**: `python part_f_analysis/build_metrics_table.py`, paste its
   output into `METRICS.md` between the auto-generated-table markers.

Repeat steps 1-6 on both the RTX 4090 and RTX 5090 machines if your
assignment wants both; every CSV row and log line is labelled with the GPU
UUID it came from so the two runs' results/ and RUN_LOG.txt can be merged
safely.

## Design notes worth knowing before you defend this in the writeup

- **Timing**: `common/timing.py` warms up, then times a batch of
  repetitions between two `torch.cuda.Event`s per trial (rather than
  synchronizing every iteration), across multiple trials, so per-iteration
  CPU dispatch jitter doesn't inflate the variance you report.
- **TF32** is not a separate storage dtype -- it's a compute mode on fp32
  tensors, enabled via `torch.backends.cuda.matmul.allow_tf32`. The
  benchmark reflects that: TF32 and FP32 allocate identical fp32 tensors.
- **FP8** support is probed via `torch._scaled_mm`, which is genuinely
  fragile across PyTorch builds/hardware -- if it fails, the script records
  the exception message rather than crashing. That failure message *is*
  your Part B answer to "what did you try and what was the failure."
- **Attention config** is fixed at batch=1, heads=16, head_dim=64, bf16 by
  default (override with `--batch/--heads/--head-dim/--dtype`). State
  whatever you actually run in METRICS.md, per the assignment's instruction.
- **OOM boundary refinement** (Part D) is a real bisection search between
  the largest seq_len that ran and the smallest that OOM'd, not a guess --
  see `refine_oom_boundary()` in `benchmark_attention.py`.
- **Throttle detection** (Part E) reads nvidia-smi's own
  `clocks_throttle_reasons.*` flags rather than inferring throttling from a
  clock-drop heuristic, so "at what temperature or power ceiling" has a
  ground-truth answer instead of an inferred one.
- **Roofline** (Part C) arithmetic intensity for the matmul uses bytes
  touched from/to HBM assuming each of A, B, C is read/written once -- a
  lower bound that ignores on-chip reuse. It's enough to show the intensity
  scales with N (unlike the elementwise kernel, which is flat), which is
  the point Part C is making.

## What's still on you

- Reserving GPU time and recording GPU-hours consumed (Part A) -- not
  something a script can do.
- Citing vendor documentation for your card's specs with your own source.
- The prose: why each precision plateaus where it does, what the fused
  attention kernel avoids doing (Part D asks for 3-4 sentences), and
  interpreting the thermal curve (Part E).
- `git init`, committing results/figures/logs, and tagging `hw2-5`.
