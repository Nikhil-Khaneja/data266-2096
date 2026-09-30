# METRICS — HW6 (SID4=2096, SEED=2096, SLICE=96, CLS_A=6 horse, CLS_B=9 truck)

Dataset: STL-10 (96x96, 10 classes). Labeled data: 500 train images (10%, 50 per class, picked with SEED,
indices in `labeled_subset_idx.json`), the same 500 for all three parts. Test: all 8,000 test images.
Backbone for every part: torchvision ResNet-18, `weights=None`, `fc` removed -> 512-d embedding.
Device: NVIDIA RTX 5090 (cuda). Augmentations and pretraining optimizer follow Demo 6.

## Training setup

| part | pretraining data | pretext / objective | pretraining | classifier training (500 labels) |
|---|---|---|---|---|
| A supervised | - | - | - | whole network, 15 epochs, Adam 1e-3 cosine, wd 5e-4, bs 32 |
| B rotation SSL | 100,000 unlabeled | predict 0/90/180/270 (crop + flip, then rotate) | 15 epochs, Adam 3e-4, wd 1e-4, bs 128 | frozen encoder, linear only, 20 epochs, Adam 1e-3 cosine, bs 32 |
| C SimCLR | 20,000 unlabeled (index 96-20095) | NT-Xent, cosine similarity, τ = 0.2, projection MLP 512-512-128 | 20 epochs, Adam 3e-4, wd 1e-4, bs 128 (256 views) | frozen encoder, linear only, 20 epochs, Adam 1e-3 cosine, bs 32 |

SimCLR augmentations (two views per image): RandomResizedCrop(96, scale=(0.6, 1.0)), RandomHorizontalFlip(0.5),
ColorJitter(0.4, 0.4, 0.4, 0.1), RandomGrayscale(0.2). Labeled-image augmentation: RandomCrop(96, padding=12) + flip.
Frozen check: the checksum of every encoder parameter and BatchNorm buffer is identical before and after the
linear training for both B and C (trainable parameters during linear eval: 5,130).

## Test accuracy (8,000 test images)

| model | test accuracy | last-epoch train accuracy (500 images) |
|---|---|---|
| A supervised, end-to-end | 0.4530 | 0.798 |
| B rotation SSL + linear (frozen) | 0.4041 | 0.424 |
| **C SimCLR + linear (frozen)** | **0.5069** | 0.630 |

## Embedding quality (Part D, cosine similarity on L2-normalized 512-d embeddings)

| encoder | precision@5 (all 8,000 test queries) | 5-NN accuracy (500 labeled images as bank) |
|---|---|---|
| Supervised (Part A without fc) | 0.3873 | 0.4371 |
| Rotation SSL | 0.3858 | 0.3638 |
| SimCLR | 0.4542 | 0.4321 |

Random retrieval gives precision@5 = 0.1.

Same-class neighbors in the top-5 for the 4 queries (same query images for all encoders):

| query (test index) | Supervised | Rotation SSL | SimCLR |
|---|---|---|---|
| horse (7586) | 0/5 | 0/5 | 3/5 |
| truck (131) | 1/5 | 1/5 | 3/5 |
| monkey (3021) | 0/5 | 1/5 | 2/5 |
| bird (2497) | 0/5 | 1/5 | 0/5 |

## Per-class test accuracy

| class | A sup | B rot | C SimCLR |
|---|---|---|---|
| airplane | 0.723 | 0.603 | 0.656 |
| bird | 0.412 | 0.292 | 0.311 |
| car | 0.463 | 0.594 | 0.594 |
| cat | 0.233 | 0.351 | 0.290 |
| deer | 0.411 | 0.190 | 0.522 |
| dog | 0.292 | 0.121 | 0.287 |
| horse | 0.550 | 0.539 | 0.691 |
| monkey | 0.415 | 0.516 | 0.620 |
| ship | 0.619 | 0.569 | 0.565 |
| truck | 0.412 | 0.266 | 0.531 |

Most confused pairs (true -> predicted): A car->truck (189), cat->deer (168), ship->airplane (159);
B deer->horse (281), truck->car (214), truck->ship (208); C dog->monkey (179), ship->airplane (173), cat->dog (167).

## Pretext tasks

| | value |
|---|---|
| rotation train accuracy, last epoch | 0.826 (loss 0.455) |
| rotation accuracy on test images (4 rotations each) | 0.8642 |
| SimCLR NT-Xent loss, epoch 1 -> 20 | 3.107 -> 1.561 (5.50 on one batch before training, ln 255 = 5.54) |
| SimCLR contrastive accuracy (positive is the top match), last epoch | 0.992 |

## Time (RTX 5090)

| | time |
|---|---|
| Part A training | 4.7 s |
| rotation pretraining | 248.8 s |
| SimCLR pretraining | 706.6 s (CPU augmentation is the bottleneck) |
| whole notebook | about 17 min |

## Summary

- SimCLR + linear is the best classifier (50.7%), 5.4 points above training on the 500 labels end to end and
  10.3 points above rotation. It also gives the best retrieval (precision@5 0.454).
- Rotation SSL solves its pretext task well (86% on test images) but its last-layer features transfer worst:
  it groups images by scene/layout (grass, water, snow) more than by object class.
- The supervised model overfits (80% train vs 45% test), its 5-NN accuracy is about the same as SimCLR's but its
  neighbors over the whole test set are less often the same class.
- Full discussion in the notebook's "Comparison and conclusions" section. Single seed, so differences of a few
  points should be read as indicative.

## Checkpoints

- `checkpoints/supervised_resnet18.pt` (Part A, encoder + fc), `checkpoints/rotation_encoder.pt` +
  `checkpoints/rotation_linear_head.pt` (Part B), `checkpoints/simclr_encoder.pt` + `checkpoints/simclr_linear_head.pt` (Part C).
  Encoders load into `torchvision.models.resnet18(weights=None)` with `fc = nn.Identity()`, the heads into `nn.Linear(512, 10)`.
- Command that trained them (run inside homework6/): `python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 HW6_SSL.ipynb`
- `results.json`: all numbers above plus the per-epoch histories. `figures/`: subset samples, rotations, SimCLR views,
  training curves, confusion matrices and the 4 nearest-neighbor figures.
