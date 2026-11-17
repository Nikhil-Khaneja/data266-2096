# METRICS -- HW11 (SID4=2096, SEED=2096, SLICE=96, HP_ID=2, CLS_A=6 frog, CLS_B=9 truck)

Model: CLIP ViT-B/32 (`openai/clip-vit-base-patch32`, transformers 5.23.0), frozen, fp32, 512-d embeddings.
Data: CIFAR-10 test split. SLICE and HP_ID are not used: nothing is trained, Part 1 samples per class with SEED and
Part 2 uses all 10,000 images. Device: NVIDIA GeForce RTX 4090. Everything is deterministic: there is no sampling
at inference, so reruns give identical numbers.

## Part 1 -- caption vs 1,000 images (100 per class, seeded)

Pipeline check: every embedding has L2 norm 1.0000. The largest difference between `100 * cosine` and CLIP's
`logits_per_image` is 1.14e-05.

| | `'a photo of a frog.'` | `'a photo of a truck.'` (control) |
|---|---|---|
| mean cosine, target class | 0.2476 | 0.2549 |
| mean cosine, other 9 classes | 0.1867 | 0.1986 |
| gap | 0.0609 | 0.0562 |
| ROC-AUC, target vs rest | 0.9728 | 0.9787 |
| precision@10 | 1.00 | 1.00 |
| precision@100 (random 0.10) | 0.79 | 0.87 |
| first non-target image | rank 34 | rank 23 |
| non-targets in top 100 | bird 12, deer 6, cat 3 | automobile 12, airplane 1 |
| worst-ranked target image | rank 356 (21 frogs below rank 100) | rank 714 (13 trucks below rank 100) |

Cosine similarity per class, frog caption, sorted by mean:

| class | mean | std | min | max |
|---|---|---|---|---|
| **frog** | **0.2476** | 0.0222 | 0.2016 | 0.2929 |
| bird | 0.2140 | 0.0148 | 0.1824 | 0.2533 |
| dog | 0.2051 | 0.0138 | 0.1663 | 0.2315 |
| cat | 0.2040 | 0.0146 | 0.1554 | 0.2442 |
| deer | 0.1946 | 0.0202 | 0.1568 | 0.2580 |
| airplane | 0.1833 | 0.0176 | 0.1441 | 0.2219 |
| automobile | 0.1777 | 0.0132 | 0.1394 | 0.2128 |
| truck | 0.1716 | 0.0131 | 0.1367 | 0.1993 |
| horse | 0.1650 | 0.0151 | 0.1295 | 0.2036 |
| ship | 0.1647 | 0.0158 | 0.1232 | 0.2091 |

Cosine similarity per class, truck caption, sorted by mean: truck 0.2549, automobile 0.2215, bird 0.1995,
airplane 0.1984, deer 0.1980, frog 0.1977, dog 0.1948, ship 0.1935, horse 0.1925, cat 0.1919. The full table is
in `results/part1_class_stats.csv`.

## Part 2 -- zero-shot classification, 10,000 CIFAR-10 test images

| text classifier | top-1 | top-5 | errors |
|---|---|---|---|
| single prompt `"a photo of a {class}."` | **0.8833** | 0.9924 | 1,167 |
| 18-template ensemble (CLIP paper's CIFAR-10 templates, mean of normalized embeddings) | **0.8982** | 0.9963 | 1,018 |

The classes are balanced (1,000 images each), so mean per-class accuracy equals top-1.

### Per-class accuracy (recall)

| class | single | ensemble | diff | most confused as (single) |
|---|---|---|---|---|
| airplane | 0.890 | 0.915 | +0.025 | bird (60) |
| automobile | 0.933 | 0.943 | +0.010 | truck (61) |
| bird | 0.898 | 0.891 | -0.007 | horse (30) |
| cat | 0.857 | 0.852 | -0.005 | dog (83) |
| deer | 0.769 | 0.824 | +0.055 | horse (137) |
| dog | 0.891 | 0.874 | -0.017 | cat (63) |
| frog | 0.715 | 0.816 | +0.101 | bird (104) |
| horse | 0.971 | 0.975 | +0.004 | dog (9) |
| ship | 0.959 | 0.954 | -0.005 | airplane (24) |
| truck | 0.950 | 0.938 | -0.012 | automobile (37) |

### Confusion matrix, single prompt (rows = true, columns = predicted)

| true \ pred | airplane | automobile | bird | cat | deer | dog | frog | horse | ship | truck |
|---|---|---|---|---|---|---|---|---|---|---|
| airplane | **890** | 7 | 60 | 0 | 0 | 1 | 0 | 0 | 31 | 11 |
| automobile | 2 | **933** | 0 | 0 | 0 | 1 | 0 | 0 | 3 | 61 |
| bird | 10 | 1 | **898** | 19 | 22 | 16 | 3 | 30 | 1 | 0 |
| cat | 2 | 4 | 24 | **857** | 7 | 83 | 6 | 10 | 6 | 1 |
| deer | 2 | 1 | 36 | 17 | **769** | 31 | 4 | 137 | 3 | 0 |
| dog | 0 | 1 | 22 | 63 | 7 | **891** | 1 | 12 | 3 | 0 |
| frog | 1 | 3 | 104 | 85 | 14 | 57 | **715** | 8 | 13 | 0 |
| horse | 2 | 1 | 5 | 4 | 5 | 9 | 0 | **971** | 3 | 0 |
| ship | 24 | 8 | 2 | 0 | 0 | 2 | 0 | 0 | **959** | 5 |
| truck | 0 | 37 | 0 | 0 | 0 | 0 | 0 | 0 | 13 | **950** |

The ensemble matrix is in `results/part2_confusion_ensemble.csv` and `figures/confusion_matrix_ensemble.png`.

### Largest confusions (true -> predicted)

| single prompt | count | ensemble | count |
|---|---|---|---|
| deer -> horse | 137 | deer -> horse | 121 |
| frog -> bird | 104 | cat -> dog | 81 |
| frog -> cat | 85 | dog -> cat | 63 |
| cat -> dog | 83 | frog -> cat | 61 |
| dog -> cat | 63 | airplane -> bird | 52 |
| automobile -> truck | 61 | automobile -> truck | 52 |
| airplane -> bird | 60 | frog -> bird | 50 |
| frog -> dog | 57 | truck -> automobile | 49 |

Errors that cross between the animal classes and the vehicle classes: single 124 of 1,167 (58 animal->vehicle,
66 vehicle->animal); ensemble 110 of 1,018.

## Time (RTX 4090)

| | time |
|---|---|
| encode 1,000 images (Part 1) | 0.9 s (0.9-1.8 s across runs; includes CUDA warm-up) |
| encode 10,000 images (Part 2) | 7.7 s (about 1,300 img/s, CPU preprocessing included; 7.7-10.2 s across runs) |
| whole notebook (after the model and data are cached) | 16.4 s of in-notebook time, 25.3 s of nbclient wall time |

## Summary

- One caption ranks its class well (AUC 0.97-0.98, precision@10 = 1.0) even though raw cosines only span about
  0.12-0.29. The gap to the other classes follows semantic similarity.
- CLIP ViT-B/32 zero-shot gets 88.3% on CIFAR-10 with one prompt and 89.8% with prompt ensembling.
- Frog and deer are the weak classes. Most errors are between near-neighbour classes (deer/horse, cat/dog,
  automobile/truck, frog to other small animals).
- With 1,000 images per class, per-class accuracies carry about 1-1.5 points of standard error, so per-class
  differences under 2-3 points are not meaningful.
