# Final Model (EfficientNet-B0, 15 classes)

The final model is one EfficientNet-B0 that classifies all 15 minerals. It replaces the three per-group models of the preliminary protocol and combines both PCA changes from the [PCA experiments](research/pca-experiments.md). Issue #24.

Entry points:

- Build: `notebooks/05_final_model.ipynb`, which runs `scripts/train_final_model.py`.
- Use: `model.final_model.load_final_model` (see [Loading the model](#loading-the-model)).
- Results: `results/final/efficientnet_b0/seed_42/report.md` (written by the script).

## How the model is built

All steps use seed 42 and the split and cache from `01_make_splits` and `02_make_cache` (`notebooks/splits/splits_meta.json`, `notebooks/cache_224_v2/cache_meta.json`). Settings are in `configs/final_model.json`, which is the PCA color experiment's config plus a `final_model` block; `tests/test_final_model.py` checks that nothing else changed.

1. **Train the network.** EfficientNet-B0 from random initialization, 15 outputs, 20 epochs, AdamW with cosine schedule, class-weighted cross-entropy, 224×224 letterboxed images, flips and ±10° rotation. **PCA color augmentation** ("Fancy PCA", `alpha_std = 0.1`): the main color directions are computed from a seeded sample of 2,000 training images (padding excluded), and each training image is shifted by a small random amount along them. The best epoch is chosen by validation macro F1. The test split is not used.
2. **Extract embeddings.** The 1,280 numbers the network computes for each image just before its last layer, for train, val and test, without augmentation.
3. **Fit the head.** The network's last layer is replaced by standardize → PCA → class-balanced logistic regression, fitted on the training embeddings. The number of components (8 to 512) and the regularization C (0.01, 0.1, 1) are chosen by validation macro F1; ties go to fewer components, then smaller C.
4. **Choose the low-confidence threshold** on validation: the lowest threshold at which the predictions that are not flagged are at least 80% correct (`final_model.confidence.target_accuracy`). A lower threshold flags fewer predictions, so this flags as few as possible while keeping the unflagged answers at the target.
5. **Evaluate the test split once** with the final model (network + head): 15-class macro F1, accuracy, top-3 accuracy (target ≥ 0.85, SO-4), ECE with 10 bins (target ≤ 0.1), per-class precision, recall and F1, confusion matrix, macro F1 per priority group and the Priority-Weighted Score (high 0.5, medium 0.3, low 0.2).
6. **Save, reload and check.** The model is saved, loaded back through the inference path, and its probabilities on 200 validation images are compared with the evaluation's. Small differences are expected because the cached JPEG is re-encoded during preprocessing. CPU latency per image is measured on 100 test images.

The trained checkpoint, a `training.json` record and the embeddings are kept in `<checkpoint-dir>/final/efficientnet_b0/seed_42/`. If the session disconnects after training, running the script again reuses them; `--retrain` starts over.

**Comparing with earlier results.** With one 15-class model, a mistake into another group (for example quartz predicted as calcite) now counts, so the per-group macro F1 and PWS are not directly comparable with the preliminary per-group results.

## Saved files

One folder, by default `CSE_Capstone_Data/final_model/efficientnet_b0_15class/` on Drive:

| File | Contents |
| --- | --- |
| `network.pt` | EfficientNet-B0 weights (`state_dict`) of the best validation epoch |
| `head.npz` | The head as arrays: scaler mean and scale, PCA mean and components, logistic regression coefficients and intercepts |
| `model.json` | Class list (label order), priority groups, preprocessing settings, PCA color statistics, confidence threshold and how it was chosen, selected components and C, training checkpoint SHA-256, split and cache SHA-256, test summary, versions, and the SHA-256 of `network.pt` and `head.npz` |

The head is stored as plain arrays rather than a pickled scikit-learn object, so loading the model does not need pickle or a matching scikit-learn version. `load_final_model` refuses files whose SHA-256 does not match `model.json`.

## Loading the model

```python
from model.final_model import load_final_model

classifier = load_final_model("/content/drive/MyDrive/CSE_Capstone_Data/final_model/efficientnet_b0_15class", device="cpu")
result = classifier.predict("photo.jpg")    # a path, raw bytes, a file object, or a PIL image
batch = classifier.predict_batch([image_a, image_b])
probabilities = classifier.predict_proba([image_a])   # (N, 15), columns in classifier.classes order
```

`predict` applies the evaluation preprocessing to any photo, exactly as `02_make_cache` prepared the training images: EXIF rotation, long side scaled to 224 px (bicubic), centered on a square padded with the ImageNet mean color (124, 116, 104), JPEG re-encoding at quality 95 (4:4:4), then normalization. No augmentation is applied.

## Output format

```json
{
  "predictions": [
    {"mineral": "quartz", "confidence": 0.71, "group": "high"},
    {"mineral": "fluorite", "confidence": 0.12, "group": "high"},
    {"mineral": "calcite", "confidence": 0.06, "group": "low"}
  ],
  "low_confidence": false,
  "threshold": 0.43
}
```

- `predictions`: the three most likely minerals, most likely first. `confidence` is the head's probability (all 15 add up to 1).
- `low_confidence`: `true` when the top confidence is below `threshold`. The app should then show the three options as uncertain instead of a single answer.
- Every value is a plain Python type, so the result can be returned as JSON by the API.

## Results

See `results/final/efficientnet_b0/seed_42/report.md` for the test results, the threshold and the per-class table, and `summary.json` in the same folder for every number, including the head search trials and the validation metrics.
