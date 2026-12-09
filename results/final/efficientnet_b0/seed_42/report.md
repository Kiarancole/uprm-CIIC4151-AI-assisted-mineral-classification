# Final model: efficientnet_b0_15class

EfficientNet-B0 trained from scratch on 15 classes with PCA color augmentation; best epoch 18 (validation macro F1 0.4896). Head: standardize -> PCA (16 components, 99.7% of variance) -> logistic regression (C = 0.01). Split SHA-256 `48bae7c58d36…`.

## Test results (evaluated once)

| Metric | Value | Target |
| --- | --- | --- |
| Macro F1 (15 classes) | 0.4989 | ≥ 0.8 |
| Accuracy | 0.4924 | |
| Top-3 accuracy | 0.7569 | ≥ 0.85 |
| ECE (10 bins) | 0.0566 | ≤ 0.1 |
| Priority-Weighted Score | 0.4960 | |
| High / medium / low macro F1 | 0.4632 / 0.5774 / 0.4560 | |
| Cross-group SD | 0.0556 | ≤ 0.1 |
| CPU latency, mean per image | 0.057 s | ≤ 3.0 s |

Low-confidence threshold: **0.6552** (validation: 34.3% of predictions not flagged, 80.0% of those correct). On test: 64.8% flagged; accuracy 80.9% when not flagged, 32.1% when flagged.

Single 15-class model: mistakes across groups count, so these numbers are not directly comparable with the per-group preliminary results.

## Per class (test)

| Mineral | Group | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- | --- |
| azurite | medium | 0.858 | 0.920 | 0.888 | 374 |
| baryte | high | 0.137 | 0.171 | 0.152 | 333 |
| beryl | high | 0.504 | 0.608 | 0.551 | 380 |
| calcite | low | 0.466 | 0.297 | 0.363 | 985 |
| cerussite | medium | 0.166 | 0.420 | 0.238 | 205 |
| copper | high | 0.649 | 0.769 | 0.704 | 377 |
| fluorite | high | 0.658 | 0.497 | 0.566 | 990 |
| gypsum | low | 0.117 | 0.233 | 0.156 | 206 |
| hematite | low | 0.507 | 0.696 | 0.587 | 375 |
| malachite | medium | 0.791 | 0.888 | 0.837 | 375 |
| pyrite | low | 0.486 | 0.670 | 0.563 | 376 |
| pyromorphite | medium | 0.659 | 0.724 | 0.690 | 254 |
| quartz | high | 0.557 | 0.247 | 0.342 | 1372 |
| smithsonite | medium | 0.181 | 0.331 | 0.234 | 181 |
| wulfenite | low | 0.556 | 0.679 | 0.611 | 374 |
