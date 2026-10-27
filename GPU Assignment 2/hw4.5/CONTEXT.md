# Context -- HW4.5 GPU Assignment

Read this once before picking the work back up. It's a status snapshot, not
a log -- see `RUN_LOG.txt` for the chronological record of actual runs.

## What this is

Solo assignment. Build HW4.a (BERT sentiment fine-tune on Twitter data +
vLLM inference) from scratch, then use that exact fine-tune for HW4.5
(batch-scaling to OOM, memory techniques measured one at a time, two-GPU
DDP, serving re-benchmark, analysis). Full text: `task.md`.

## Where things stand

- **Pivoted away from Kaggle for compute.** Kaggle's REST client (push/
  status/output) works fine, but real pushed runs (`hw4-5-part-4a-bert-
  finetune`) got `enableGpu`/`enableInternet` accepted in the metadata yet
  silently downgraded to CPU + no internet at actual execution time (phone
  verification was confirmed already done on that account, so the exact
  cause -- most likely weekly GPU quota -- was not fully pinned down).
  Per instructor's own clarification that one GPU/any system is fine, and
  on the user's instruction, this repo now runs everything **locally** on
  this machine's RTX 5090.
- **Local Python now works.** The embeddable zip distribution at
  `C:\Users\nikhil3.ADS-A51-836-10\pytools\python312\python.exe` has pip
  bootstrapped (`site` enabled in `python312._pth`, then `get-pip.py`) and
  has torch 2.11.0+cu128 (correctly detects the RTX 5090, compute
  capability 12.0/Blackwell), transformers, pandas, scikit-learn,
  matplotlib installed. This is now the main interpreter for everything,
  not just orchestration. `common/kaggle_api.py` is kept (unused for now,
  may still be useful for Part C if a second local GPU isn't available).
- **Sentiment140 downloaded locally** to `hw4.5/local_data/` (gitignored,
  84MB zip -> 239MB csv) via the Kaggle datasets REST endpoint (same
  bearer token, datasets download doesn't hit the GPU/internet-in-kernel
  restriction since it's just a file download to this machine).
- **HW4.a BERT fine-tune done** (`part_4a_bert/train.py`). Found and fixed
  a real data bug first: Sentiment140's raw file is sorted by class (rows
  0-799999 negative, 800000-1599999 positive), so SLICE=0 gave an
  all-negative, single-class subset (trivial 100% val accuracy, broken
  1x1 confusion matrix). Fixed by moving SLICE to 797500 (straddles the
  class boundary) and hardening `confusion_matrix(..., labels=[0,1])`.
  Real results are in `METRICS.md` and `results/part_4a_bert/`.
- **HW4.a vLLM inference done** (`part_4a_vllm/benchmark.py`). vLLM has no
  native Windows wheel at all (confirmed: `pip install vllm --only-binary`
  finds zero versions), so it runs via Docker Desktop's WSL2 backend using
  the official `vllm/vllm-openai` image with `--gpus all` passthrough
  (confirmed working: `nvidia-smi` inside a test container sees the RTX
  5090 fine). Model used: `gpt2`. Real results in `METRICS.md` and
  `results/part_4a_vllm/`. The container image lacks pandas -- the script
  writes CSV with the stdlib `csv` module instead.
- **HW4.5 Part A done** (`part_a_batch_scaling/run.py` + `plot.py`). Found
  a genuine platform quirk: at batch 512, Windows' WDDM driver silently
  fell back to "shared GPU memory" (system RAM over PCIe) instead of
  raising a clean OOM, reporting peak memory of 38.76GB on a 32GB card
  and collapsing throughput ~135x. Batch 1024 then hard-crashed the
  process (exit 255, no catchable Python exception). Real memory wall
  (native VRAM) is batch 256. Hardened `run.py`'s exception handling
  (catches `RuntimeError` too, and treats peak_memory exceeding VRAM as
  hitting the wall) for future reruns, though the data already collected
  from the original run's log was used directly (no need to re-run).
- **HW4.5 Part B done** (`part_b_memory_techniques/`: `amp.py`,
  `grad_checkpointing.py`, `grad_accumulation.py`, `eight_bit_optimizer.py`,
  `best_combination.py`, shared helpers in `common_train.py`). Real
  findings: AMP strictly dominates (more memory *and* more throughput at
  the same batch size); gradient checkpointing verified genuinely active
  but saves ~0 memory at this short sequence length (not a bug -- real
  result); gradient accumulation trades wall-clock for a huge memory cut
  (17GB saved) at the same effective batch/step count; 8-bit optimizer
  gives a modest, precisely-explained saving (~0.64GB, matching the
  expected fp32->int8 optimizer-state math for bert-base's 110M params).
  Best combination = AMP + 8-bit optimizer (compounds cleanly, 7.39GB
  saved at batch 256 with a throughput *gain*). Full ranking table in
  METRICS.md.
- **Part C marked skipped (optional)** in METRICS.md -- instructor made
  it optional, and only one GPU is available here.
- **HW4.5 Part D done** (`part_d_serving/serving_rerun.py`,
  `kv_cache_worker.py`). Serving re-run matches HW4.a within normal
  run-to-run noise (same hardware/software, no substantial difference).
  KV-cache-vs-context-length sweep (Qwen2.5-0.5B-Instruct, batch 8, one
  fresh vLLM engine per context length in its own container run) found
  memory stayed flat (~9.7-10.1GB) from 512 up through 16384 tokens --
  vLLM eagerly reserves its configured `gpu_memory_utilization` fraction
  as a fixed KV-cache pool at startup rather than growing with context
  length, so we never actually hit a GPU memory wall; 32768 failed on the
  model's own `max_position_embeddings` limit, not OOM. Also found a real
  gotcha: vLLM's GPU work runs in a separate `EngineCore` subprocess, so
  `torch.cuda.max_memory_allocated()` in the main process reads 0 --
  measured via `nvidia-smi` delta instead.
- **HW4.5 Part E done.** GPU-hours for a full fine-tune (full 1.6M-row
  Sentiment140, same settings): 3.58 GPU-hours at baseline settings, 1.15
  GPU-hours with the recommended config (AMP, batch 512). Recommended
  configuration = AMP at batch 512, justified directly from Part B's
  tables. HW4.5 summary block written in METRICS.md, explicitly marked
  not an HW5 baseline per task.md.
- **All of HW4.a and HW4.5 done** (Part C skipped, optional, single GPU).
  Remaining before tagging `hw4-5`: final AI_USE.md/README.md pass, verify
  `git status` clean, tag and push.

## Plan for next session

Follow the build order in the approved plan, now entirely local instead of
via Kaggle: part_4a_vllm -> part_a_batch_scaling -> part_b_memory_techniques
-> part_c_multi_gpu -> part_d_serving -> part_e_analysis -> tag `hw4-5`.
Each part: write script, commit, run locally on the RTX 5090, commit
results + docs.

## Instructor clarifications (received after scaffold was built)

- Part C (two GPUs at once) is **optional** -- lab GPU demand is high. We
  still attempt it via Kaggle's free "GPU T4 x2" since it costs nothing,
  but it does not block the rest of the submission; if it can't be
  completed, `METRICS.md` gets "Part C skipped (optional)".
- HW4.a and HW4.5 **must use the same data**: same dataset, same row range
  (SLICE), same 70/15/15 split with the same SEED, no reshuffling. Our
  choice of `kazanova/sentiment140`, `SLICE=0`, `SEED=42` is therefore
  locked in for every part of both HW4.a and HW4.5 -- it is picked once in
  `part_4a_bert` and reused everywhere, never re-sampled.
- GPU: one GPU is enough for the whole assignment (lab 5090/4090, Colab,
  Kaggle, or own GPU all acceptable). Must record which GPU was used via
  `nvidia-smi -L` output or a screenshot -- every Kaggle kernel script
  prints this and it's captured in `results/`/`RUN_LOG.txt`.

## Known decisions (don't re-litigate these)

- Dataset = `kazanova/sentiment140`, `SLICE = 797500`, `SEED = 42` -- no
  instructor value was given; documented as our own choice, and fixed for
  every part of HW4.a and HW4.5 per the instructor's clarification.
- Single GPU (RTX 5090) is sufficient per the instructor's own
  clarification ("one GPU is enough"). Part A's "both cards" comparison
  will be addressed using whatever second GPU option is actually
  available when we reach that part (TBD -- Kaggle is unreliable right
  now, see above).
- Part C (two GPUs at once) is optional per instructor clarification; will
  attempt it if a usable second GPU is available, otherwise
  "Part C skipped (optional)" in `METRICS.md`.
