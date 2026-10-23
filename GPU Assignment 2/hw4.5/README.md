# HW4.5 -- BERT Fine-Tuning, vLLM Serving, and GPU Memory/Throughput Engineering

Full assignment text: `task.md`. This repo builds HW4.a (BERT sentiment
fine-tune + vLLM inference) from scratch, then uses that exact fine-tune for
HW4.5 (batch-size scaling, memory techniques, multi-GPU DDP, and serving, on
real hardware).

## Why everything runs on Kaggle

This machine has a real NVIDIA driver (RTX 5090 visible via `nvidia-smi`),
but no working local Python install -- the Microsoft Store Python stub is
the only thing on PATH, and even a fresh `winget install Python` writes no
files to disk in this environment. A local embeddable Python (no installer,
just unzipped files) does work and is used purely as a thin REST client; no
GPU code runs locally. All actual training/benchmarking runs on Kaggle,
which is one of the assignment's own sanctioned GPU systems and gives free
access to both a single GPU and a two-GPU ("GPU T4 x2") machine -- covering
Part A/D's two-card comparison and Part C's two-GPU DDP requirement without
needing a physical second card.

Dataset: `kazanova/sentiment140` (1.6M tweets, binary sentiment), attached
directly to each Kaggle kernel as a dataset source -- no local download.
No SLICE/SEED was instructor-assigned, so this repo uses `SLICE = 0` and
`SEED = 42`, stated explicitly as our own choice in the report.

## Layout

```
common/                   gpu_info.py (GPU identity/UUID), kaggle_api.py
                           (push/status/output over Kaggle's REST API,
                           stdlib-only), csv_utils.py, run_log.py
part_4a_bert/              HW4.a: BERT fine-tune on Twitter sentiment
part_4a_vllm/              HW4.a: vLLM inference + HF pipeline baseline
part_a_batch_scaling/      HW4.5 Part A: batch doubling to OOM
part_b_memory_techniques/  HW4.5 Part B: AMP, grad checkpointing,
                           grad accumulation, 8-bit optimizer
part_c_multi_gpu/          HW4.5 Part C: DDP on Kaggle's two T4s
part_d_serving/            HW4.5 Part D: vLLM re-run + KV-cache scaling
part_e_analysis/           HW4.5 Part E: GPU-hours, recommended config
kaggle_kernels/            push-ready scripts, one per kernel run
results/                   CSVs pulled back from Kaggle, GPU-UUID tagged
figures/                   PNGs pulled back from Kaggle
METRICS.md                 HW4.5 summary tables
AI_USE.md                  AI-use disclosure
RUN_LOG.txt                append-only, GPU-UUID-tagged run log
```

## Running a part

Each part follows the same shape:

1. Write/update the script under `kaggle_kernels/<part>.py`.
2. Push it with `common/kaggle_api.push_kernel(...)` (GPU single card or
   `machine_shape="NvidiaTeslaT4"` which Kaggle maps to the two-T4 machine
   for Part C).
3. Poll with `common/kaggle_api.wait_for_completion(...)`.
4. Pull results with `common/kaggle_api.get_output(...)` into `results/`
   and `figures/`.
5. Append to `RUN_LOG.txt`, update `METRICS.md`.

Orchestration runs locally with the embeddable Python at
`C:\Users\nikhil3.ADS-A51-836-10\pytools\python312\python.exe` (stdlib only,
no pip packages needed for the client side).

## Credentials

The Kaggle bearer token lives at
`C:\Users\nikhil3.ADS-A51-836-10\.kaggle\kaggle_token.json`, outside this
repo and gitignored -- never committed.
