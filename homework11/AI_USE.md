# AI Use Disclosure -- HW11

AI assistance (Claude, via Claude Code) was used for this assignment as follows:

- **Environment.** Setting up an isolated venv at `homework11/.venv` on the RTX 4090 machine with CUDA PyTorch
  and `transformers`. Also a short smoke test, which found that in transformers 5.x `get_image_features` /
  `get_text_features` return a `ModelOutput` (the projected embedding is `.pooler_output`) rather than a tensor.
- **Code.** Writing the notebook code: embedding helpers, scoring, figures, confusion matrices and result files.
  Also a check that the manual cosine pipeline matches CLIP's own `logits_per_image`.
- **Iterations driven by real output.** After the first run, the image grids were respaced because titles
  overlapped, and a grid of the highest-scoring non-frog images was added to explain the precision@100.
- **Write-up.** Writing the findings sections, README, METRICS, RUN_LOG and this file from the actual outputs,
  including the results that do not favour the "better" method: ensembling lowered accuracy on dog, truck, bird,
  cat and ship. It also covers the standard-error caveat on per-class differences.

All scores, accuracies, counts and timings come from executing the notebook on this machine, not from AI estimation.
