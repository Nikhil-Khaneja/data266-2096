# METRICS — HW7 (SID4=2096, SEED=2096, CLS_A=6 Shirt, CLS_B=9 Ankle boot)

Dataset: FashionMNIST (28x28 grayscale, 10 classes). Train 54,000 / validation 6,000 (random split with SEED) / test 10,000.
Pixels scaled to 0-1 and flattened to 784.

## Setup

| | FC-AE | VAE |
|---|---|---|
| encoder | 784-512-256-16, ReLU | 784-512-256, then two 16-d heads (mean, log-variance) |
| decoder | 16-256-512-784, sigmoid output | same |
| parameters | 1,075,488 | 1,079,600 |
| loss | BCE summed over pixels | BCE + KL to N(0, I) (negative ELBO) |
| optimizer | Adam lr 1e-3, batch 128 | same |
| chosen training (picked on validation) | 100 epochs, cosine LR decay | 100 epochs, cosine LR decay, KL warm-up over 10 epochs |
| training time (Apple M5, mps) | 174 s | 240 s |

HP_ID is not used: the assignment skips the second hyperparameter model because two different models are trained.

## Tuning (validation set, 6,000 images)

Final-epoch values. The VAE val MSE uses a random code from q(z|x), as in training.

| model | epochs | cosine LR | KL warm-up | val loss | val MSE / pixel | train-val gap | active dims | time |
|---|---|---|---|---|---|---|---|---|
| FC-AE | 30 | no | - | 212.25 | 0.00987 | 1.27 | 16 | 40 s |
| FC-AE | 60 | no | - | 211.45 | 0.00960 | 2.00 | 16 | 78 s |
| FC-AE | 60 | yes | - | 211.04 | 0.00939 | 1.85 | 16 | 81 s |
| **FC-AE** | **100** | **yes** | - | **210.54** | **0.00918** | 2.45 | 16 | 174 s |
| VAE | 30 | no | 0 | 238.00 | 0.01569 | 1.26 | 7 | 54 s |
| VAE | 60 | yes | 0 | 236.08 | 0.01466 | 1.63 | 7 | 73 s |
| VAE | 30 | no | 10 | 237.42 | 0.01432 | 1.25 | 11 | 58 s |
| VAE | 60 | yes | 10 | 235.50 | 0.01348 | 1.49 | 10 | 156 s |
| **VAE** | **100** | **yes** | **10** | **234.97** | **0.01328** | 1.99 | 10 | 240 s |

Rule: lowest final validation loss (the model's own objective). Both chosen models had their best validation loss at
or near the last epoch (FC-AE epoch 100, VAE epoch 95), so no overfitting.

## Baseline (30 epochs) vs tuned, test set

| | FC-AE baseline | FC-AE tuned | VAE baseline | VAE tuned |
|---|---|---|---|---|
| MSE / pixel | 0.00984 | **0.00916** (-6.9%) | 0.01412 | **0.01140** (-19.3%) |
| SSIM | 0.7103 | **0.7271** | 0.6509 | **0.6893** |
| VAE test loss (BCE + KL) | - | - | 239.33 | **236.25** |
| VAE active dims | - | - | 7 | **10** |
| FD-FMNIST, samples from N(0, I) | - | - | 86.36 | **75.81** |

## Reconstruction on the test set (10,000 images, tuned models, VAE uses the mean code)

| | BCE / image | MSE / pixel | PSNR | SSIM |
|---|---|---|---|---|
| **FC-AE** | **211.91** | **0.00916** | **21.71 dB** | **0.7271** |
| VAE | 217.08 | 0.01140 | 20.49 dB | 0.6893 |

VAE full test loss (random code, as in training): 236.25 = BCE 221.22 + KL 15.03.

## Reconstructions judged by a FashionMNIST CNN classifier

Classifier trained on the same 54,000 real images: validation accuracy 0.9248, test accuracy 0.9117.

| | classifier accuracy on rebuilt test images | class flips | FD-FMNIST (rebuilt vs test) | sharpness |
|---|---|---|---|---|
| FC-AE | 0.8290 | 1,015 | 20.12 | 0.0584 |
| VAE | 0.8072 | 1,246 | 36.54 | 0.0534 |
| real test images | 0.9117 | - | - | 0.0780 |

## Generation (10,000 decoded random codes)

FD-FMNIST = Fréchet distance on the classifier's 128-d features (the FID formula with my FashionMNIST CNN instead of
Inception, so it is only comparable within this file).

| source | FD-FMNIST | mean confidence | class entropy (max 2.303) | classes > 2% | sharpness |
|---|---|---|---|---|---|
| VAE, codes from N(0, I) | 75.81 | 0.773 | 2.248 | 10 | 0.0504 |
| FC-AE, codes from N(0, I) | 215.86 | 0.602 | 2.052 | 9 | 0.0320 |
| FC-AE, Gaussian fitted to its train codes | 68.40 | 0.733 | 2.267 | 10 | 0.0622 |
| real validation images (reference) | 0.52 | 0.925 | 2.302 | 10 | 0.0778 |
| (baseline 30-epoch VAE, N(0, I)) | 86.36 | 0.765 | - | - | 0.0481 |

FC-AE codes: average |mean| 1.043, spread per dimension 1.48-2.70. VAE codes: average |mean| 0.006, spread 0.003-1.04.

## Latent space

| | linear probe accuracy | 5-NN accuracy |
|---|---|---|
| FC-AE | **0.8107** | **0.8671** |
| VAE | 0.7792 | 0.8480 |

VAE active dimensions (test-average KL > 0.01): **10 of 16** (baseline: 7). KL per dimension:
0.66, 0, 0, 0, 2.63, 1.04, 0.42, 1.37, 0, 2.20, 1.44, 1.82, 0, 1.45, 0, 1.97.

## Interpolation Shirt (test #9868) -> Ankle boot (test #1678), 10 steps

| path | lowest classifier confidence | first step classified as Ankle boot |
|---|---|---|
| pixel blend | 0.72 | step 8 |
| FC-AE | 0.71 | step 5 |
| VAE | 0.43 (steps 4-5 classified as Coat / Pullover) | step 6 |

## Per-class test reconstruction (tuned models)

| class | FC-AE MSE | VAE MSE | VAE/AE | FC-AE SSIM | VAE SSIM |
|---|---|---|---|---|---|
| T-shirt/top | 0.00855 | 0.01073 | 1.26 | 0.6920 | 0.6622 |
| Trouser | 0.00375 | 0.00533 | 1.42 | 0.9263 | 0.9073 |
| Pullover | 0.00834 | 0.01075 | 1.29 | 0.6823 | 0.6418 |
| Dress | 0.00834 | 0.01057 | 1.27 | 0.7786 | 0.7451 |
| Coat | 0.00773 | 0.00999 | 1.29 | 0.6694 | 0.6285 |
| Sandal | 0.01493 | 0.01774 | 1.19 | 0.7051 | 0.6350 |
| **Shirt (CLS_A)** | 0.00946 | 0.01140 | 1.21 | 0.6400 | 0.6037 |
| Sneaker | 0.00698 | 0.00913 | 1.31 | 0.8380 | 0.7909 |
| Bag | 0.01496 | 0.01735 | 1.16 | 0.5698 | 0.5438 |
| **Ankle boot (CLS_B)** | 0.00859 | 0.01099 | 1.28 | 0.7692 | 0.7350 |

## Error analysis

Most common class flips (true -> class of the rebuilt image):

| FC-AE | count | VAE | count |
|---|---|---|---|
| Coat -> Pullover | 164 | Sandal -> Ankle boot | 219 |
| Sandal -> Ankle boot | 157 | Coat -> Pullover | 167 |
| Shirt -> Pullover | 95 | Shirt -> T-shirt/top | 115 |
| Shirt -> T-shirt/top | 80 | Shirt -> Pullover | 104 |
| Sneaker -> Ankle boot | 69 | Sneaker -> Ankle boot | 101 |
| Coat -> Shirt | 60 | Sandal -> Sneaker | 87 |

817 test images flip with both models.

Worst 8 reconstructions (highest MSE): FC-AE #3953, 1286, 9067, 7348, 4392, 3485, 3192, 1878; VAE #7348, 1286, 9067,
3953, 4392, 3485, 2973, 4193. Six are in both lists (1286, 3485, 3953, 4392, 7348, 9067). Most are striped or
patterned clothes rebuilt as flat gray. The rest are unusual or cluttered images pulled toward a typical item of the
class. Failure categories and diagnoses are in the notebook's conclusions.

## Summary

- Tuning on validation: 100 epochs + cosine LR for both, plus KL warm-up for the VAE. Test MSE improved 6.9% (FC-AE)
  and 19.3% (VAE). Warm-up raised the VAE's active code dimensions from 7 to 10. More epochs without warm-up did not.
- The FC-AE still rebuilds images better on every metric and in every class (VAE MSE 1.16-1.42x higher).
- The VAE generates recognizable images of all 10 classes directly from N(0, I) (FD 75.8). The same codes through the
  FC-AE give broken images (FD 215.9). The FC-AE only catches up (FD 68.4) after fitting a Gaussian to its codes.
- Single seed. Repeated runs on the same machine gave identical baseline metrics.

## Checkpoints

- `checkpoints/fc_ae.pt`, `checkpoints/vae.pt`: the chosen (tuned) models.
- `checkpoints/fc_ae_baseline_30ep.pt`, `checkpoints/vae_baseline_30ep.pt`: the 30-epoch baselines.
- `checkpoints/fmnist_cnn_evaluator.pt`: SmallCNN used only for evaluation.
- All are `state_dict`s for the classes defined in the notebook.
- Command that trained them (run inside homework7/): `python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 HW7_Autoencoders.ipynb`
- `results.json`: all numbers above, including the tuning runs and per-epoch histories. `figures/`: samples, tuning
  curves, training curves, reconstructions, generated samples, class histogram, latent space, interpolation, worst
  reconstructions, class flips.
