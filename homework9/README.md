# HW9 -- Latent Diffusion Model (VAE latent space + conditional U-Net + CFG)

Full assignment text is in `task.md`. Everything lives in a single notebook:
`latent_diffusion.ipynb`.

## What's in the notebook

- **Step 0** -- GPU/environment verification (torch/CUDA version, GPU name
  and VRAM) and a fixed seed (`SEED = 42`) set everywhere, same convention
  used across this repo's other GPU assignments. Personal parameters
  (Section 0.1): SID4=2096, SEED=2096, SLICE=96, HP_ID=2, CLS_A=6, CLS_B=9.
  Only SEED is referenced by this assignment.
- **VAE compression** -- `stabilityai/sd-vae-ft-mse` (via `diffusers`),
  frozen, loaded once. FashionMNIST images are resized to 256x256, replicated
  to 3 channels, and normalized to `[-1, 1]` before encoding; the VAE's fixed
  8x downsample factor turns that into a 32x32x4 latent, scaled by
  `s = 0.18215`. Reconstruction is verified by decoding scaled latents back
  and measuring MSE against the originals on a held-out slice of the test
  set -- **MSE = 0.000118** (normalized [-1,1] space), essentially lossless
  despite the VAE being pretrained on natural photos, not clothing
  silhouettes.
- **Forward diffusion in latent space** -- `q(zt|z0)` with `T=1000`, linear
  beta schedule in `[1e-4, 0.02]`, visualized by decoding noisy latents at
  `t = 0, 200, 500, 800, 999` back to images.
- **U-Net denoiser** -- base channels 64, multipliers `(1, 2, 4)` ->
  64/128/256 channels across 3 resolution levels (32x32 -> 16x16 -> 8x8
  bottleneck), residual blocks with GroupNorm + SiLU, self-attention at
  16x16 and at the 8x8 bottleneck, skip connections, sinusoidal time
  embedding + MLP, label embedding table (10 classes + 1 null) added to the
  time embedding.
- **Classifier-free guidance training** -- labels dropped to the null index
  with probability 0.1 during training. Trained for 50 epochs, LR `2e-5`,
  Adam, loss `MSE(eps, eps_theta(zt, t, y))` on the full 60,000-image
  FashionMNIST train split (latents cached once up front so the 50-epoch
  loop runs on tensors, not repeated VAE passes).
- **CFG sampling** -- standard DDPM ancestral reverse sampling over all 1000
  steps, conditional and unconditional passes batched into one U-Net call
  per step, combined via `eps = (1 + w) * eps_cond - w * eps_uncond` with
  `w = 3`. Generates a 64-image grid conditioned on FashionMNIST labels 0-9
  repeated, decoded back to pixel space through the VAE. Full 1000-step
  sampling for all 64 images took 9.4 seconds on this machine's RTX 5090.

## Results

- Model: 5,587,588 parameters.
- Training: 50 epochs, full 60,000-image train split, loss 0.0597 by epoch
  50, 886.0 seconds (~14.8 min) wall clock.
- VAE reconstruction MSE: 0.000118.
- Generated samples are clearly recognizable per conditioned class (trousers
  look like trousers, sneakers/sandals/boots are visually distinct, bags
  show handles) -- a clear step up from HW8's pixel-space MNIST DDPM, mainly
  attributable to denoising in a compact, VAE-compressed latent space and to
  classifier-free guidance actively steering each sample toward its class.
  Full discussion is in the notebook's final cell.

## Why 256x256 input / 32x32x4 latent

The assignment's architecture spec calls for self-attention "at 16x16 +
bottleneck" with 3 resolution levels (`multipliers (1, 2, 4)`). That only
resolves to concrete shapes if the latent map itself starts at 32x32 --
one downsample lands exactly on 16x16 (matching the spec), the next lands on
8x8 for the bottleneck. Since the pretrained SD VAE has a fixed 8x spatial
downsample, a 256x256 input is what produces that 32x32x4 latent. This was a
deliberate choice to make the architecture description resolve cleanly, not
an assignment requirement.

## Where this runs

Same local setup as HW8: the embeddable Python distribution at
`C:\Users\nikhil3.ADS-A51-836-10\pytools\python312\python.exe`, which already
has `torch 2.11.0+cu128`, `torchvision`, `nbformat`, `nbclient`, `ipykernel`.
Added for this assignment: `diffusers`, `transformers`, `accelerate`,
`safetensors`, `huggingface_hub` (to load the public `stabilityai/sd-vae-ft-mse`
checkpoint, no token needed). GPU: this machine's RTX 5090.

## Running it

Open `latent_diffusion.ipynb` in Jupyter (or VS Code) using the above
interpreter and run all cells top to bottom. FashionMNIST downloads
automatically into `local_data/` (gitignored) on first run; the cached latent
tensor is also written there.

## Layout

```
task.md                     the assignment text
latent_diffusion.ipynb      the whole assignment: code + markdown + real outputs
README.md                   this file
AI_USE.md                   AI-use disclosure
requirements.txt
results_training_loss.csv   per-epoch loss, written by the training cell
figures/                    PNG copies of each plot/grid
local_data/                 FashionMNIST download + cached latents (gitignored)
```
