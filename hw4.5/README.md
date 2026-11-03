# HW4.5 -- BERT Fine-Tuning, vLLM Serving, and GPU Memory/Throughput Engineering

Full assignment text: `task.md`. This repo builds HW4.a (BERT sentiment
fine-tune + vLLM inference) from scratch, then uses that exact fine-tune for
HW4.5 (batch-size scaling, memory techniques, multi-GPU DDP, and serving, on
real hardware).

## Where this runs

Everything runs locally on this machine's RTX 5090. The system Python was
broken (only the Microsoft Store stub on PATH, and even a fresh
`winget install Python` silently wrote no files), but a local embeddable
Python (no installer, just unzipped files) works fine; pip was bootstrapped
onto it (`python312._pth` with `import site` uncommented, then
`get-pip.py`), and it now has torch 2.11.0+cu128 (correctly detects the
RTX 5090 / compute capability 12.0), transformers, pandas, scikit-learn,
and matplotlib installed. This is the interpreter used for everything:
`C:\Users\nikhil3.ADS-A51-836-10\pytools\python312\python.exe`.

Kaggle was tried first (one of the assignment's own sanctioned GPU
systems), but pushed kernels got GPU/internet access silently downgraded
to CPU-only at actual execution time despite the account being phone-
verified -- so per the instructor's own clarification that one GPU is
enough, this repo runs everything locally instead. `common/kaggle_api.py`
is kept around in case it's useful later (e.g. Part C needing a second
GPU), but is not on the critical path.

Dataset: `kazanova/sentiment140` (1.6M tweets, binary sentiment),
downloaded once to `local_data/` (gitignored) via Kaggle's datasets REST
endpoint. Personal parameters (Section 0.1): SID4=2096, SEED=2096,
SLICE=796096, HP_ID=2, CLS_A=6, CLS_B=9 -- only SEED and SLICE apply here.
SLICE is `796000 + (SID4 % 1000)`, not the literal `SID4 % 1000`: the
literal value falls deep inside Sentiment140's all-negative block (rows
0-799999 negative, 800000-1599999 positive), so SLICE is instead offset
from SID4 within the boundary-straddling zone to keep both classes present
(see CONTEXT.md and METRICS.md for the full reasoning). SLICE/SEED are
fixed for every part of HW4.a and HW4.5 per the instructor's clarification
that the data must not change between them.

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
part_d_serving/            HW4.5 Part D: vLLM re-run + KV-cache scaling
results/                   CSVs from each run, GPU-UUID tagged
figures/                   PNGs from each run
METRICS.md                 HW4.5 summary tables
AI_USE.md                  AI-use disclosure
RUN_LOG.txt                append-only, GPU-UUID-tagged run log
```

## Running a part

Most parts (`part_4a_bert`, `part_a_batch_scaling`, `part_b_memory_techniques`)
run directly with the local embeddable Python, which has torch/transformers/
bitsandbytes installed:

```
C:\Users\nikhil3.ADS-A51-836-10\pytools\python312\python.exe part_<name>\<script>.py
```

The vLLM parts (`part_4a_vllm`, `part_d_serving`) run inside the official
`vllm/vllm-openai` Docker image instead, since vLLM has no native Windows
wheel at all. Docker Desktop must be running (`Start-Process` it if
`docker ps` fails), then:

```
docker run --rm --gpus all -v "<hw4.5 path>:/workspace" -v "<hw4.5 path>\local_data\hf_cache:/root/.cache/huggingface" --entrypoint python3 vllm/vllm-openai:latest /workspace/part_<name>/<script>.py
```

Either way: check the output under `results/part_<name>/`, append to
`RUN_LOG.txt` (done automatically by `common/run_log.log(...)` for the
non-Docker scripts), update `METRICS.md`.

## Credentials

The Kaggle bearer token (used only to download datasets, not for compute)
lives at `C:\Users\nikhil3.ADS-A51-836-10\.kaggle\kaggle_token.json`,
outside this repo and gitignored -- never committed.
