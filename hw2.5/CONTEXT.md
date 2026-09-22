# Context — HW2.5 GPU Assignment

Read this once before picking the work back up. It's a status snapshot, not a log —
see `RUN_LOG.txt` for the chronological record of actual runs.

## What this is

Solo assignment (no team workflow — unlike `lab1/CONTEXT.md`, don't confuse the two).
Benchmark suite for HW2.5: precision/throughput, bandwidth-vs-compute roofline, cost of
naive vs. fused attention, and sustained-load thermal behavior, on an RTX 4090 or RTX 5090.
Full assignment text: `GPU_assignment1 copy.rtf`. Full design notes: `README.md`.

## Where things stand

- **All code written and working.** Parts A-F implemented under `common/` +
  `part_a_provenance/` ... `part_f_analysis/`.
- **Smoke-tested end-to-end on real CUDA hardware** — not just syntax-checked. Used an
  HP ZGX Nano (`hp2@100.86.223.47`, hostname `zgx-4686`), an NVIDIA GB10 unified-memory
  box, as a dry-run testbed via SSH (`~/gpu-assignment-1` on that machine still has the
  test artifacts — not deliverables, just proof the code runs).
- **Four real bugs found and fixed** during that dry run (all already applied to this
  local copy):
  1. `common/gpu_info.py` crashed on `nvidia-smi` fields reported as `[N/A]` (unified-memory
     systems don't report VRAM total / power limit the way discrete cards do).
  2. `benchmark_matmul.py`, `benchmark_bandwidth_compute.py`, `record_card_specs.py` hard-crashed
     via `KeyError` on any GPU not in `common/peak_specs.py`. Now degrade gracefully / accept
     `--peak-bandwidth-gbps` / `--peak-tflops` overrides. **Not an issue for the real run** —
     the 4090 and 5090 both already have entries.
  3. `plot_attention_memory.py` silently mixed rows from different `--batch/--heads` configs
     across reruns (CSVs are append-only by design), corrupting the quadratic memory fit. Now
     filters to only the most recently-run config.
  4. `build_metrics_table.py` picked the *first* matching OOM-boundary row instead of the most
     recent — same append-only-CSV staleness issue, same fix.
- **Not yet done:** any run on the actual RTX 4090/5090. No `git init` yet (deliberately holding
  off until there are real results to commit alongside the code — see chat history). No
  `results/`/`figures/` in this local copy (those only exist on the GB10 dry-run box right now).

## Plan for tomorrow (GPU lab)

1. `scp`/`rsync` this folder to the lab machine (same approach as the GB10 box — ask for
   SSH details if not already known).
2. `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`.
   Sanity check `nvidia-smi` and `python3 -c "import torch; print(torch.cuda.is_available())"`
   before running anything else.
3. Run parts in order — see README.md "Order of operations". Don't blindly fire `run_all.sh`;
   Part E alone is a fixed 20 minutes, and Part D is *expected* to OOM at some seq length (that's
   the point, not a bug — see chat history on why).
4. **Verify the vendor spec numbers in `common/peak_specs.py`** against NVIDIA's actual spec
   sheet for whichever card you're on, and update the `source` field with your own citation —
   the numbers currently in there are from secondary sources (see the file's docstring).
5. One thing to expect differently from the GB10 dry run: on discrete VRAM, a real CUDA OOM
   should raise a clean, fast, catchable exception — no unified-memory reclaim stalling, no risk
   of the kernel `SIGKILL`-ing the process the way it did on the GB10 under extreme pressure.
   Part D's OOM bisection should be faster and cleaner here than it was in the dry run.
6. Budget ~1-1.5 hours total (Part E's 20 min is the hard floor; see chat history for the
   full per-part time estimate).
7. Fill in `METRICS.md` and `AI_USE.md` as you go. Once there are real results: `git init`,
   commit, tag `hw2-5`.

## Known non-issues (don't re-debug these)

- Part D OOM at large seq length on naive attention = expected, correct behavior, not a bug.
- No `%` of peak reported for a GPU not in `common/peak_specs.py` = expected on non-4090/5090
  hardware only; irrelevant on the real lab machine.
