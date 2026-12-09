# Model Component

This directory contains the single shared pipeline used for all preliminary model experiments.

- `config.py`: loads and validates the frozen experiment configuration.
- `data.py`: verifies and extracts the shared 224x224 caches and builds data loaders.
- `models.py`: constructs ResNet-18, EfficientNet-B0, or EfficientNet-B3 with random weights.
- `reproducibility.py`: applies the shared random seed and deterministic settings.
- `metrics.py`: calculates the same metrics for every experiment.
- `trainer.py`: contains the common training, validation, checkpoint, timing, and result logic.
- `preprocess.py`: letterboxes any photo the same way `02_make_cache` prepared the training images.
- `final_head.py`: the final model's PCA + logistic regression head as plain arrays, the low-confidence threshold, and the top-3 output format.
- `final_model.py`: saves and loads the final 15-class model and runs inference (`load_final_model(...).predict(image)`).

The final 15-class model is built with `scripts/train_final_model.py`; see [`docs/final-model.md`](../../docs/final-model.md).

Team members should not create separate training implementations. Select the assigned model through `scripts/run_preliminary.py` or the shared Colab notebook.

See [`docs/research/preliminary-training-protocol.md`](../../docs/research/preliminary-training-protocol.md) for the comparison rules.
