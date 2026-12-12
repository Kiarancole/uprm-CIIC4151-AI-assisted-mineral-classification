# Experiment Results

This directory stores training histories, evaluation results, and experiment summaries produced by the shared training pipeline. Dataset archives, intermediate checkpoints, and embedding caches are maintained in Google Drive.

## Preliminary Experiments

Expected layout:

```text
results/preliminary/<model>/<group>/seed_42/
├── history.json
└── summary.json
```

After all three groups finish, the model folder also contains `aggregate_preliminary.json`.

Smoke-test outputs use a `seed_42_smoke/` directory and `aggregate_smoke.json`; do not include them in the comparison.


## Post-Preliminary experiments

Live under `results/experiments/`:

```text
results/experiments/<experiment>/<model>/
├── aggregate.json
└── <group>/seed_42/summary.json
```

`scripts/compare_experiments.py` writes `<model>_ledger.json` and `<model>_ledger.md`, which compare every experiment with the frozen baseline in `results/preliminary/`. Keep embedding caches (`.npz`) and checkpoints in Drive.


## Final Model Results

The `final/` directory contains the evaluation results for the combined 15-class EfficientNet-B0 model.

- `efficientnet_b0/`: 20-epoch model trained without background removal.
- `efficientnet_b0_15class_u2net/`: 40-epoch model trained with background removal.

Each experiment includes its training history, evaluation summary, model metadata, and performance report.

The selected inference artifacts are stored in `artifacts/final_model/`.

