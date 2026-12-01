import json
import unittest
from pathlib import Path

import numpy as np

from model.config import load_config
from model.pca import (
    class_separability,
    components_for_variance,
    fancy_pca_shift,
    non_padding_pixels,
    rgb_pca_statistics,
    select_pca_head,
)


ROOT = Path(__file__).resolve().parents[1]


class ColorPCATests(unittest.TestCase):
    def test_strongest_color_direction_is_recovered(self):
        rng = np.random.default_rng(0)
        direction = np.array([1.0, 1.0, 1.0]) / np.sqrt(3)
        # Mostly brightness changes plus a little noise.
        pixels = 0.5 + rng.normal(0, 0.2, size=(5000, 1)) * direction + rng.normal(0, 0.01, size=(5000, 3))
        statistics = rgb_pca_statistics(pixels)
        first = np.asarray(statistics["eigenvectors"])[:, 0]
        self.assertGreater(abs(first @ direction), 0.99)
        self.assertGreater(statistics["explained_variance_ratio"][0], 0.95)
        self.assertTrue(np.all(np.diff(statistics["eigenvalues"]) <= 0))

    def test_shift_is_zero_without_randomness(self):
        statistics = rgb_pca_statistics(np.random.default_rng(1).random((100, 3)))
        np.testing.assert_allclose(fancy_pca_shift(statistics, np.zeros(3)), np.zeros(3))

    def test_padding_pixels_are_removed(self):
        image = np.zeros((2, 2, 3), dtype=np.uint8)
        image[:] = [124, 116, 104]
        image[0, 0] = [126, 118, 101]  # JPEG-shifted padding, still padding
        image[1, 1] = [200, 30, 30]  # real mineral pixel
        kept = non_padding_pixels(image, [124, 116, 104])
        self.assertEqual(kept.tolist(), [[200, 30, 30]])

    def test_experiment_config_only_adds_color_pca(self):
        baseline = load_config(ROOT / "configs/preliminary_experiment.json")
        experiment = load_config(ROOT / "configs/experiments/pca_color_augmentation.json")
        self.assertEqual(experiment["experiment"]["name"], "pca_color")
        experiment = json.loads(json.dumps(experiment))
        del experiment["experiment"]
        del experiment["data"]["augmentation"]["pca_color"]
        experiment["protocol_version"] = baseline["protocol_version"]
        self.assertEqual(experiment, baseline)


class EmbeddingPCATests(unittest.TestCase):
    @staticmethod
    def blobs(seed, n=300, overlap=False):
        # Fixed class centers; `seed` only changes the per-image noise, so
        # different seeds act like different splits of the same dataset.
        centers = np.random.default_rng(100).normal(0, 4, size=(3, 40))
        rng = np.random.default_rng(seed)
        if overlap:
            centers[2] = centers[1]
        labels = np.repeat(np.arange(3), n)
        return centers[labels] + rng.normal(0, 1, size=(len(labels), 40)), labels

    def test_components_for_variance(self):
        ratios = np.array([0.5, 0.3, 0.15, 0.05])
        self.assertEqual(components_for_variance(ratios), {"0.80": 2, "0.90": 3, "0.95": 3, "0.99": 4})

    def test_overlapping_classes_are_reported(self):
        train_x, train_y = self.blobs(2, overlap=True)
        val_x, val_y = self.blobs(2, n=50, overlap=True)
        result = class_separability(train_x, train_y, val_x, val_y, ["a", "b", "c"], n_neighbors=10)
        self.assertGreater(result["per_class"]["a"]["neighbor_purity"], 0.95)
        self.assertEqual(result["per_class"]["b"]["most_overlapping_class"], "c")
        self.assertLess(result["per_class"]["b"]["neighbor_purity"], 0.8)

    def test_head_selection_never_needs_test_data(self):
        train_x, train_y = self.blobs(3)
        val_x, val_y = self.blobs(4)
        selection = select_pca_head(train_x, train_y, val_x, val_y, [2, 8, None], [0.1, 1.0], seed=42)
        self.assertEqual(len(selection["trials"]), 6)
        self.assertIsNone(selection["best_without_pca"]["n_components"])
        self.assertIn(selection["best_with_pca"]["n_components"], {2, 8})
        self.assertGreater(selection["best_with_pca"]["val_macro_f1"], 0.9)

    def test_components_larger_than_data_are_skipped(self):
        train_x, train_y = self.blobs(5, n=10)
        selection = select_pca_head(train_x, train_y, train_x, train_y, [4, 1000], [1.0], seed=42)
        self.assertEqual([trial["n_components"] for trial in selection["trials"]], [4])


if __name__ == "__main__":
    unittest.main()
