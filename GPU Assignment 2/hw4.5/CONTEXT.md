# Context -- HW4.5 GPU Assignment

Read this once before picking the work back up. It's a status snapshot, not
a log -- see `RUN_LOG.txt` for the chronological record of actual runs.

## What this is

Solo assignment. Build HW4.a (BERT sentiment fine-tune on Twitter data +
vLLM inference) from scratch, then use that exact fine-tune for HW4.5
(batch-scaling to OOM, memory techniques measured one at a time, two-GPU
DDP, serving re-benchmark, analysis). Full text: `task.md`.

## Where things stand

- **Scaffold built.** Folder layout, `common/` helpers, docs. Nothing has
  been trained or benchmarked yet.
- **Kaggle REST client verified end-to-end**: push, status-poll, and output
  endpoints all confirmed working against the live API with a smoke-test
  kernel (`khanejanikhil/hw45-smoke-test`), using a bearer token (no
  local `kaggle` CLI/pip install needed).
- **Local Python**: this machine's only working Python is the embeddable
  zip distribution at `C:\Users\nikhil3.ADS-A51-836-10\pytools\python312\`
  (stdlib only). It is the orchestration client only -- no GPU code runs on
  it. All training/benchmarking happens inside Kaggle kernels.
- **Not yet done:** HW4.a itself (tokenizer, fine-tune, eval, vLLM
  inference), and all of HW4.5 Parts A-E.

## Plan for next session

Follow the build order in the approved plan: part_4a_bert -> part_4a_vllm
-> part_a_batch_scaling -> part_b_memory_techniques -> part_c_multi_gpu ->
part_d_serving -> part_e_analysis -> tag `hw4-5`. Each part: write script,
commit, push to Kaggle, poll, pull results, commit results + docs.

## Known decisions (don't re-litigate these)

- Dataset = `kazanova/sentiment140`, `SLICE = 0`, `SEED = 42` -- no
  instructor value was given; documented as our own choice.
- "Two cards" for Part A/D = Kaggle single-GPU run vs. one GPU within
  Kaggle's "GPU T4 x2" machine (two genuinely different VRAM/arch configs
  from this machine's RTX 5090 are not required by the assignment -- any
  two cards with different VRAM satisfy the ratio comparison).
- "Two-GPU pairing" for Part C = Kaggle's "GPU T4 x2" (homogeneous,
  single-node, PCIe) -- used explicitly as the instructor-approved
  alternative since there is no live instructor assigning a lab-slot
  pairing here.
