# HW8 Metrics

Personal parameters: SID4=2096, SEED=2096, SLICE=96, HP_ID=2, CLS_A=6, CLS_B=9.
This assignment only references SEED (no dataset slicing, hyperparameter
arm, or class-focus requirement in the HW8 spec).

## Training

| Metric | Value |
|---|---|
| Model | flat 4-conv CNN noise predictor, ~95K parameters |
| Dataset | full MNIST train split, 60,000 images |
| Epochs | 50 |
| Final training loss (epoch 50) | 0.06552 |
| Training wall-clock time | 550.6 s (~9.2 min), RTX 5090 |

## Sampling (8 images per sampler, same trained model)

| Sampler | Steps | Time (s) | Speedup vs. DDPM-100 |
|---|---|---|---|
| DDPM | 100 | 0.334 | 1.0x |
| DDIM | 50 | 0.251 | ~1.3x |
| DDIM | 20 | 0.099 | ~3.4x |

## Image quality

Generated samples (DDPM and both DDIM configurations) produce digit-like
stroke texture but do not resolve into clearly recognizable MNIST digits --
see `figures/ddpm_100_steps.png`, `figures/ddim_50_steps.png`,
`figures/ddim_20_steps.png`. Attributed to the small (~95K parameter), flat
(no down/upsampling or skip connections) model architecture and the short
100-step training schedule, not to a bug. Full discussion is in the
notebook's final cell.
