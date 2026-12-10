# PCA Experiments (EfficientNet-B0)

Goal: raise macro F1 (and the Priority-Weighted Score) of EfficientNet-B0 by testing PCA-based changes, documenting each change's gain against the frozen preliminary baseline, and then combining only the changes that helped.

Entry point: `notebooks/04_pca_experiments.ipynb`.

## Baseline (frozen reference)

Preliminary protocol 1.0, seed 42, random initialization, T4 GPU (`results/preliminary/efficientnet_b0/`).

| Group | Test macro F1 | Weakest classes (test F1) |
| --- | --- | --- |
| High | 0.566 | baryte 0.374, beryl 0.529 |
| Medium | 0.805 | smithsonite 0.608, cerussite 0.701 |
| Low | 0.584 | gypsum 0.285, calcite 0.582 |
| **PWS** | **0.641** | cross-group SD 0.109 |

The high-group confusion matrix already shows the main problem: 322 quartz test images are predicted as baryte.

## What PCA means here

PCA (Principal Component Analysis) finds the few directions along which data varies the most, so the data can be described with fewer numbers while keeping most of the information. It is applied in three places:

### A. PCA diagnostic (`scripts/pca_diagnostic.py`)
The network turns every image into 1280 numbers (an *embedding*) just before its last layer. PCA is fitted on the training embeddings, and for each validation image the script checks whether its nearest training images belong to the same mineral (*neighbor purity*). Low purity means the network describes that mineral almost the same way as another one. The script also reports how many components keep 80/90/95/99% of the variance and saves a PC1-vs-PC2 scatter plot.

This changes nothing about the model; it explains the confusions and guides experiment B.

### B. PCA head (`scripts/pca_head.py`)
The network is frozen. Its embeddings are compressed with PCA and a class-balanced logistic regression replaces the original last layer. Three variants are reported:

| Variant | Purpose |
| --- | --- |
| `source` | Original network (reference) |
| `head_no_pca` | Logistic regression on the full embeddings (**control**) |
| `head_pca` | PCA + logistic regression (**experiment**) |

The control separates the effect of PCA from the effect of simply re-fitting the last layer. Number of components (8–512) and regularization C (0.01, 0.1, 1) are chosen by validation macro F1 only.

### C. PCA color augmentation (`configs/experiments/pca_color_augmentation.json`), retrains B0
"Fancy PCA" (Krizhevsky et al., 2012). PCA is run on the RGB values of a seeded sample of 2,000 training images per group, excluding the gray letterbox padding. During training each image is shifted by a small random amount along those color directions (`alpha_std = 0.1`), imitating different lighting and white balance. The only difference from the baseline config is the `data.augmentation.pca_color` entry, which is checked by `tests/test_pca.py`. The computed color directions are saved in each run's `summary.json`.

## Running order and decision rule

1. **A**, then **B**.
2. **C**.
3. `scripts/compare_experiments.py` writes `results/experiments/efficientnet_b0_ledger.md` with every experiment's per-group and per-class change versus the baseline.
4. **Keep a change only if it improves validation PWS by at least 0.01** ("Helps?" column). Test numbers are reported for documentation but are not used to choose, so the final test result stays an honest estimate. Gains smaller than 0.01 are within normal run-to-run variation for a single seed.
5. **Combine** the changes that helped (for example, the PCA head on the color-augmented network; see notebook step E) and add the combination to the ledger.

## Isolation from the preliminary results

- Experiment outputs go to `results/experiments/<experiment>/`.
- Retraining experiments save checkpoints under `<checkpoint-dir>/experiments/<experiment>/`, so the preliminary `best_model.pt` files cannot be overwritten.
- Experiments that reuse a checkpoint verify its SHA-256 against the source `summary.json` and re-compute its test macro F1 before using it.
- The preliminary config, protocol, and `run_preliminary.py` are unchanged. Without a `pca_color` entry, the data pipeline behaves exactly as before.

## Final model

Both changes (PCA color augmentation and the PCA + logistic regression head) are combined in the single 15-class model; see [`docs/final-model.md`](../final-model.md).
