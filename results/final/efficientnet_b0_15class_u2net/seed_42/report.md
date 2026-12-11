# Final model: efficientnet_b0_15class_u2net

EfficientNet-B0 trained from scratch on 15 classes with PCA color augmentation; best epoch 37 (validation macro F1 0.4910). Head: standardize -> PCA (256 components, 100.0% of variance) -> logistic regression (C = 0.1). Split SHA-256 `48bae7c58d36…`.

## Test results (evaluated once)

| Metric | Value | Target |
| --- | --- | --- |
| Macro F1 (15 classes) | 0.5115 | ≥ 0.8 |
| Accuracy | 0.5068 | |
| Top-3 accuracy | 0.7703 | ≥ 0.85 |
| ECE (10 bins) | 0.0804 | ≤ 0.1 |
| Priority-Weighted Score | 0.5116 | |
| High / medium / low macro F1 | 0.4875 / 0.5842 / 0.4627 | |
| Cross-group SD | 0.0524 | ≤ 0.1 |
| CPU latency, mean per image (original photos) | 2.602 s | ≤ 3.0 s |

Low-confidence threshold: **0.6861** (validation: 36.4% of predictions not flagged, 80.0% of those correct). On test: 63.1% flagged; accuracy 81.2% when not flagged, 32.8% when flagged.

Single 15-class model: mistakes across groups count, so these numbers are not directly comparable with the per-group preliminary results.

## Per class (test)

| Mineral | Group | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- | --- |
| azurite | medium | 0.870 | 0.928 | 0.898 | 374 |
| baryte | high | 0.161 | 0.168 | 0.164 | 333 |
| beryl | high | 0.520 | 0.645 | 0.576 | 380 |
| calcite | low | 0.506 | 0.317 | 0.390 | 985 |
| cerussite | medium | 0.167 | 0.429 | 0.241 | 205 |
| copper | high | 0.690 | 0.804 | 0.743 | 377 |
| fluorite | high | 0.649 | 0.523 | 0.579 | 990 |
| gypsum | low | 0.146 | 0.320 | 0.201 | 206 |
| hematite | low | 0.482 | 0.667 | 0.559 | 375 |
| malachite | medium | 0.776 | 0.861 | 0.817 | 375 |
| pyrite | low | 0.481 | 0.590 | 0.530 | 376 |
| pyromorphite | medium | 0.647 | 0.736 | 0.689 | 254 |
| quartz | high | 0.610 | 0.271 | 0.375 | 1372 |
| smithsonite | medium | 0.210 | 0.409 | 0.277 | 181 |
| wulfenite | low | 0.575 | 0.706 | 0.634 | 374 |
