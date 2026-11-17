# HW11 -- CLIP: caption-image similarity and zero-shot CIFAR-10

The full assignment text is in `task.md`. Everything is in one notebook, `HW11_CLIP.ipynb`, which holds the code,
the markdown and the real outputs of the recorded run.

## What's in the notebook

- **Step 0**: SID4-derived personal parameters (SID4=2096, SEED=2096, SLICE=96, HP_ID=2, CLS_A=6, CLS_B=9),
  using the same formulas as HW6, plus an environment printout.
  - `SEED` seeds everything and picks the Part 1 images.
  - `CLS_A` = 6 = **frog** is the class the Part 1 caption describes.
  - `CLS_B` = 9 = **truck** is the class of the control caption.
  - `SLICE` and `HP_ID` are not used: nothing is trained, and Part 2 uses the full test split.
- **Model**: `openai/clip-vit-base-patch32` (CLIP ViT-B/32, 512-d joint embedding) through Hugging Face
  `transformers`, frozen, fp32.
- **Part 1, caption vs images**:
  - Caption `"a photo of a frog."` scored against 1,000 CIFAR-10 test images (100 per class, seeded; indices in
    `results/part1_image_indices.json`).
  - Steps: CLIPProcessor preprocessing, then image and text embeddings, L2 normalization, and cosine similarity.
  - Check: `100 * cosine` matches CLIP's own `logits_per_image` to 1e-5.
  - Visuals: the top-24, bottom-12 and top non-frog images with their scores, 6 random images per class with
    scores, and per-class score distributions. The truck caption is run as a control.
- **Part 2, zero-shot CIFAR-10**: all 10,000 test images are assigned to the class whose prompt embedding is most
  similar. Two text classifiers are compared: the single prompt `"a photo of a {class}."` and the CLIP paper's
  18 CIFAR-10 templates, averaged. Outputs are per-class accuracy, both confusion matrices, the top confusions
  and the most confident errors.

## Results

| Part 1 (1,000 images) | frog caption | truck caption |
|---|---|---|
| mean cosine, target / others | 0.248 / 0.187 | 0.255 / 0.199 |
| ROC-AUC, target vs rest | 0.973 | 0.979 |
| precision@10 / @100 | 1.00 / 0.79 | 1.00 / 0.87 |

| Part 2 (10,000 test images) | top-1 | top-5 | worst classes | top confusion |
|---|---|---|---|---|
| single prompt | **88.33%** | 99.24% | frog 71.5%, deer 76.9% | deer->horse (137) |
| 18-template ensemble | **89.82%** | 99.63% | frog 81.6%, deer 82.4% | deer->horse (121) |

Short version:

- **CLIP ranks the target class well even though the raw scores are close.** Cosines span only 0.12-0.29 and
  the frog-vs-rest gap is 0.06, yet the first 33 images are all frogs and the AUC is 0.97. The order of the other
  classes is semantic: other small animals score next, and vehicles, ships and horses score last.
- **Frog is the hard class in both parts.** Brown, camouflaged toads get low frog scores in Part 1 and are
  classified as bird, cat or dog in Part 2.
- **Zero-shot errors stay within a semantic group.** Only 11% of errors cross between animals and vehicles. The
  largest are deer->horse, frog->bird, cat<->dog and automobile->truck. The deer->horse confusion is very
  asymmetric: 137 errors one way, 5 the other.
- **Prompt ensembling adds 1.5 points overall**, mostly on the weakest classes (frog +10.1, deer +5.5), with small
  losses on dog, truck and bird.

Full discussion is in sections 1.7 and 2.1 of the notebook. All numbers are also in `METRICS.md` and `results/`.

## Where this runs

It runs on an NVIDIA GeForce RTX 4090 (24 GB) under Windows 11, using Python 3.12.10 in a venv at
`homework11/.venv` (gitignored). There is no training: the whole notebook runs in about 20 s, and encoding the
10,000 test images takes about 10 s. No API keys are needed. CLIP downloads from the Hugging Face Hub on first use
and CIFAR-10 through torchvision into `data/` (gitignored).

## Running it

```powershell
cd homework11
python -m venv .venv
.venv\Scripts\python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 HW11_CLIP.ipynb
# or open the notebook in Jupyter / VS Code with .venv as the kernel and Run All
```

## Layout

```
task.md              the assignment text
HW11_CLIP.ipynb      the whole assignment: code + markdown + real outputs
README.md            this file
METRICS.md           all metric tables
AI_USE.md            AI-use disclosure
RUN_LOG.txt          record of the recorded run
requirements.txt
figures/             preprocessing example, top/bottom/non-target grids, per-class samples, score distributions,
                     confusion matrices, per-class accuracy, misclassified examples
results/             Part 1 scores + class stats + image indices, Part 2 per-class accuracy + confusion CSVs, results.json
data/                CIFAR-10 download (gitignored)
```
