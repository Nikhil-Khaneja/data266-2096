# AI Use Disclosure

Fill this in per your course's AI-use policy. Suggested starting point below --
edit it to reflect what you actually did (ran as-is, modified, debugged, etc.).

## What was AI-assisted

The benchmark harness (common/ utilities, and the Part A-F scripts) was
drafted with Claude Code, working from the assignment text, before running
on GPU hardware. This covers:
- timing methodology (CUDA events, warmup, batched-repetition timing)
- CSV/plotting/logging scaffolding
- the OOM-boundary bisection search in Part D
- the throttle-detection logic in Part E (reads nvidia-smi's own
  clocks_throttle_reasons flags rather than inferring from clock drops)

## What was not AI-assisted / what you should describe yourself

- Actually reserving and running on the GPU hardware
- Verifying the vendor spec numbers in `common/peak_specs.py` against
  NVIDIA's official documentation (the assignment requires you to do this
  and cite your own source)
- Interpreting the results: why each precision plateaus where it does, what
  the fused attention kernel avoids doing, whether/why throttling occurred
- Any debugging you did against the actual hardware (dtype mismatches,
  OOM at unexpected sizes, driver quirks, etc.)

## Verification

Describe how you checked the AI-assisted code was correct, e.g.:
- Cross-checked achieved TFLOPS against known ballpark figures for your card
- Sanity-checked the elementwise-add arithmetic intensity by hand
  (1 FLOP / (3 * itemsize) bytes for a fp32 add is ~0.083 FLOPs/byte)
- Confirmed OOM boundary bisection converges by rerunning with a coarser
  --refine-resolution and checking the bracket is consistent
