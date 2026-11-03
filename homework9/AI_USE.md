# AI Use Disclosure -- HW9

AI assistance (Claude, via Claude Code) was used for this assignment as
follows:

- Installing `diffusers`, `transformers`, `accelerate`, `safetensors`, and
  `huggingface_hub` into the existing local Python environment (the same one
  used for HW8), and verifying `stabilityai/sd-vae-ft-mse` loads and runs a
  real encode/decode on this machine's RTX 5090 before building anything on
  top of it.
- Resolving an ambiguity in the assignment: the architecture spec calls for
  self-attention "at 16x16 + bottleneck" with channel multipliers `(1, 2,
  4)` (3 resolution levels), which only resolves to concrete tensor shapes
  if the latent map starts at 32x32. Since the VAE's spatial downsample is
  fixed at 8x, that meant choosing to resize FashionMNIST images to 256x256
  before encoding (rather than, say, 32x32 or 128x128), which was not
  explicitly stated in the assignment text. This reasoning is documented in
  `README.md`.
- Writing all of the notebook's code: step 0 (GPU/env verification, fixed
  seed), the FashionMNIST load/resize/normalize pipeline, VAE encode-and-
  cache-latents routine, the reconstruction-MSE check, the forward-diffusion
  visualization, the conditional U-Net (ResBlocks with GroupNorm+SiLU,
  self-attention blocks, skip connections, combined time+label embedding),
  the classifier-free-guidance training loop (0.1 label dropout to a null
  class), and the CFG-guided DDPM sampling function (batching the
  conditional/unconditional passes into one model call per step).
- Writing a small script (`nbformat`-based) to assemble the notebook cells,
  and another to execute the notebook end to end via `nbclient` so every
  number and image in `latent_diffusion.ipynb` (VAE reconstruction MSE,
  training loss curve, the 64-image CFG sample grid, timing) is a real run
  on this machine's RTX 5090, not fabricated or hand-written.
- Looking at the actual output images (VAE reconstruction pairs, forward
  diffusion decode sequence, and the 64-image CFG sample grid) before
  writing the discussion section, and reporting what they show honestly --
  including that the generated samples came out clearly better and more
  class-recognizable than HW8's plain pixel-space MNIST DDPM, and why
  (latent-space denoising + classifier-free guidance), rather than assuming
  a result before the run completed.

All numbers in the notebook (VAE reconstruction MSE, training loss per
epoch, sampling timing, generated images) come from an actual run on this
machine's RTX 5090, not from AI estimation.

## Retrofit: SID4-derived SEED

The notebook originally used a placeholder `SEED = 42`. After finding the
course's Section 0 standing requirements (personal parameters derived from
SID4, the last four digits of the SJSU ID), the seed cell was patched to
declare `SID4=2096, SEED=2096, SLICE=96, HP_ID=2, CLS_A=6, CLS_B=9` (noting
that only `SEED` applies to this assignment), the stale cached latents
(encoded under the old seed) were deleted, and the notebook was re-run end
to end under the new seed -- including a full VAE re-encode of the dataset,
50 epochs of training, and CFG sampling. `RUN_LOG.txt` and `METRICS.md` were
also added, since neither existed before -- both were missing standing
artifacts under Section 0.3. The retrofit reproduced the same qualitative
result as the original run (VAE reconstruction MSE essentially identical,
final loss within 0.0002, similarly strong class-recognizable CFG samples),
with exact numbers differing only slightly as expected for a different
seed.
