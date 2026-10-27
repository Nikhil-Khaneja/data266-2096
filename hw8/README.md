# HW8 -- Mini Diffusion Model (DDPM -> DDIM)

Full assignment text is in the task prompt (not reproduced here). Everything
lives in a single notebook: `ddpm_ddim.ipynb`.

## What's in the notebook

- **(a) Forward diffusion** -- `q_sample` implements
  `x_t = sqrt(alpha_bar_t) * x0 + sqrt(1 - alpha_bar_t) * eps`, visualized on
  one MNIST image at t = 0, 10, 30, 60, 100.
- **(b) Mini DDPM** -- a small U-Net (`UNetNoisePredictor`, 586,817
  parameters): two downsampling stages (28x28 -> 14x14 -> 7x7) with a
  bottleneck, then two upsampling stages with skip connections back to
  28x28, so the output shape always matches the input shape. 10 conv
  layers total (well over the assignment's minimum of 4), each followed
  by ReLU, conditioned on the timestep via a sinusoidal embedding
  projected to a per-layer channel bias. Trained with
  `MSE(eps, eps_theta(x_t, t))` for 50 epochs, batch size 128, on the full
  60,000-image MNIST train set. An earlier, simpler flat 4-conv CNN (no
  downsampling) was tried first and is discussed in the notebook's
  comparison table -- the U-Net gives visibly smoother, more coherent
  strokes for a real but modest cost in training/sampling time.
- **(c) DDPM sampling** -- standard ancestral reverse sampling (DDPM paper
  Algorithm 2), 100 steps.
- **(d) DDIM sampling** -- deterministic (eta=0) sampling over a strided
  subsequence of timesteps, run at 50 and 20 steps using the same trained
  model, compared against the 100-step DDPM result.

Config: T=100, beta linear 0.0001 -> 0.02, batch size 128, 50 epochs, same
as specified in the assignment. GPU used: this machine's RTX 5090 (see the
notebook's first output cell for the device/GPU name it ran on).

## Where this runs

Same local setup as the other GPU-assignment work in this repo: the
embeddable Python distribution at
`C:\\Users\\nikhil3.ADS-A51-836-10\\pytools\\python312\\python.exe`, which
already has torch 2.11.0+cu128. `torchvision` (for MNIST), `nbformat`,
`nbclient`, and `ipykernel` were added for this assignment. No Docker/vLLM
needed here -- this is plain PyTorch training and sampling.

## Running it

Open `ddpm_ddim.ipynb` in Jupyter (or VS Code) using the above interpreter
and run all cells top to bottom. MNIST downloads automatically on first run
into `local_data/` (gitignored, ~63MB, not committed). Figures are also
saved to `figures/` as a secondary copy of what's embedded in the notebook's
own cell outputs.

## Layout

```
ddpm_ddim.ipynb         the whole assignment: code + markdown + real outputs
figures/                PNG copies of each plot (forward diffusion, loss
                         curve, DDPM/DDIM sample grids)
results_training_loss.csv   per-epoch loss, written by the training cell
local_data/              MNIST download (gitignored)
```
