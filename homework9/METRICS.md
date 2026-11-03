# HW9 Metrics

Personal parameters: SID4=2096, SEED=2096, SLICE=96, HP_ID=2, CLS_A=6, CLS_B=9.
This assignment only references SEED (no dataset slicing, hyperparameter
arm, or class-focus requirement in the HW9 spec).

## VAE compression

| Metric | Value |
|---|---|
| Model | `stabilityai/sd-vae-ft-mse` (frozen) |
| Input | 256x256x3 (FashionMNIST resized, grayscale replicated to RGB) |
| Latent shape | 32x32x4, scaled by s=0.18215 |
| Reconstruction MSE (100 test images, [-1,1] space) | 0.000118 |

## U-Net training

| Metric | Value |
|---|---|
| Architecture | base 64ch, multipliers (1,2,4), self-attention at 16x16 + bottleneck |
| Parameters | 5,587,588 |
| Dataset | full 60,000-image FashionMNIST train split |
| Epochs | 50, LR 2e-5, label dropout p=0.1 |
| Final training loss (epoch 50) | 0.0597 |
| Training wall-clock time | 886.0 s (~14.8 min), RTX 5090 |

## Classifier-free guidance sampling

| Metric | Value |
|---|---|
| Sampler | DDPM ancestral, T=1000 steps |
| Guidance scale w | 3 |
| Images generated | 64 (FashionMNIST labels 0-9 repeated) |
| Sampling wall-clock time | 9.4 s |

## Image quality

Generated samples are clearly recognizable per conditioned class in the
large majority of the 64-image grid (`figures/cfg_sample_grid.png`) --
trousers, sneakers, sandals, ankle boots, bags, and dresses are visually
distinct from one another. A clear improvement over HW8's pixel-space MNIST
DDPM, attributed to denoising in a compact VAE-compressed latent space and
to classifier-free guidance. Full discussion is in the notebook's final
cell.
