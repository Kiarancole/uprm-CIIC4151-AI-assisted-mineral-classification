# Experiment Results

Commit the small JSON result files produced by the shared training pipeline. Do not commit dataset archives or PyTorch checkpoints.

Expected layout:

```text
results/preliminary/<model>/<group>/seed_42/
├── history.json
└── summary.json
```

After all three groups finish, the model folder also contains `aggregate_preliminary.json`.

Smoke-test outputs use a `seed_42_smoke/` directory and `aggregate_smoke.json`; do not include them in the comparison.


## Post-preliminary experiments

Live under `results/experiments/`:

```text
results/experiments/<experiment>/<model>/
├── aggregate.json
└── <group>/seed_42/summary.json
```

`scripts/compare_experiments.py` writes `<model>_ledger.json` and `<model>_ledger.md`, which compare every experiment with the frozen baseline in `results/preliminary/`. Keep embedding caches (`.npz`) and checkpoints in Drive.
