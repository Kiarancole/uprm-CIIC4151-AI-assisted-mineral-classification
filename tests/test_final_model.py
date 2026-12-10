"""Tests for the final 15-class model (issue #24).

The head, threshold, output format, metrics, preprocessing and config tests
need only NumPy, scikit-learn and Pillow. The dataset, save/load and inference
tests need torch and torchvision and are skipped where those are missing
(run them in Colab: `python -m unittest discover -s tests -v`).
"""

import importlib.util
import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from model.config import load_config, load_final_config
from model.final_head import (
    confidence_report,
    export_head,
    head_probabilities,
    select_confidence_threshold,
    top_k_predictions,
)
from model.metrics import group_macro_f1, priority_weighted_score
from model.pca import fit_head
from model.preprocess import letterbox, open_image


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
HAS_TORCH = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("torchvision") is not None
PAD = [124, 116, 104]
GROUPS = {
    "high": ["baryte", "beryl", "copper", "fluorite", "quartz"],
    "medium": ["azurite", "cerussite", "malachite", "pyromorphite", "smithsonite"],
    "low": ["calcite", "gypsum", "hematite", "pyrite", "wulfenite"],
}
CLASSES = sorted(name for names in GROUPS.values() for name in names)
GROUP_OF = {name: group for group, names in GROUPS.items() for name in names}


def blobs(n_per_class=20, n_features=64, n_classes=15, seed=0):
    rng = np.random.default_rng(seed)
    centers = np.random.default_rng(123).normal(0, 3, size=(n_classes, n_features))
    labels = np.repeat(np.arange(n_classes), n_per_class)
    features = centers[labels] + rng.normal(0, 1, size=(len(labels), n_features))
    return features.astype(np.float32), labels


class HeadExportTests(unittest.TestCase):
    def test_exported_head_matches_pipeline_with_pca(self):
        features, labels = blobs()
        pipeline = fit_head(features, labels, n_components=8, regularization=0.1, seed=42)
        arrays = export_head(pipeline)
        query = blobs(seed=1)[0].astype(np.float64)
        np.testing.assert_allclose(head_probabilities(arrays, query), pipeline.predict_proba(query), atol=1e-10)

    def test_exported_head_matches_pipeline_without_pca(self):
        features, labels = blobs()
        pipeline = fit_head(features, labels, n_components=None, regularization=1.0, seed=42)
        arrays = export_head(pipeline)
        self.assertNotIn("pca_components", arrays)
        query = blobs(seed=2)[0].astype(np.float64)
        np.testing.assert_allclose(head_probabilities(arrays, query), pipeline.predict_proba(query), atol=1e-10)


class ConfidenceThresholdTests(unittest.TestCase):
    def test_lowest_threshold_that_meets_the_target(self):
        # Ten predictions, most confident first: 8 right, then 2 wrong.
        confidence = np.linspace(0.95, 0.50, 10)
        correct = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0, 0], dtype=bool)
        # Keeping all 10 gives 80% accuracy, so nothing needs to be flagged.
        result = select_confidence_threshold(confidence, correct, 0.80)
        self.assertTrue(result["target_reached"])
        self.assertAlmostEqual(result["threshold"], 0.50)
        self.assertEqual(result["val_flagged_count"], 0)
        # A 90% target must drop the two wrong ones: threshold = 8th confidence.
        result = select_confidence_threshold(confidence, correct, 0.90)
        self.assertAlmostEqual(result["threshold"], confidence[7])
        self.assertEqual(result["val_flagged_count"], 2)
        self.assertAlmostEqual(result["val_accuracy_not_flagged"], 1.0)

    def test_ties_are_kept_together(self):
        confidence = np.array([0.9, 0.6, 0.6, 0.6, 0.3])
        correct = np.array([1, 1, 0, 0, 0], dtype=bool)
        # Keeping the top two (both right) would mean splitting the 0.6 block,
        # which one threshold cannot do; keeping the whole block is only 50% right.
        result = select_confidence_threshold(confidence, correct, 0.6)
        self.assertAlmostEqual(result["threshold"], 0.9)
        report = confidence_report(confidence, correct, result["threshold"])
        self.assertEqual(report["flagged_count"], 4)

    def test_unreachable_target_flags_everything(self):
        confidence = np.array([0.9, 0.8, 0.7])
        correct = np.array([0, 1, 0], dtype=bool)
        result = select_confidence_threshold(confidence, correct, 0.99)
        self.assertFalse(result["target_reached"])
        self.assertGreater(result["threshold"], 0.9)
        self.assertEqual(result["val_flagged_count"], 3)


class OutputFormatTests(unittest.TestCase):
    def test_top3_sorted_with_groups_and_flag(self):
        probabilities = np.full(15, 0.01)
        probabilities[CLASSES.index("quartz")] = 0.55
        probabilities[CLASSES.index("fluorite")] = 0.20
        probabilities[CLASSES.index("calcite")] = 0.12
        result = top_k_predictions(probabilities, CLASSES, GROUP_OF, threshold=0.5)
        self.assertEqual([p["mineral"] for p in result["predictions"]], ["quartz", "fluorite", "calcite"])
        self.assertEqual([p["group"] for p in result["predictions"]], ["high", "high", "low"])
        self.assertFalse(result["low_confidence"])
        self.assertTrue(top_k_predictions(probabilities, CLASSES, GROUP_OF, threshold=0.6)["low_confidence"])
        json.dumps(result)  # plain Python types, ready for the API


class GroupMetricTests(unittest.TestCase):
    def test_group_macro_f1_and_pws(self):
        per_class = {name: {"f1": {"high": 0.8, "medium": 0.6, "low": 0.4}[GROUP_OF[name]]} for name in CLASSES}
        groups = group_macro_f1(per_class, GROUPS)
        self.assertAlmostEqual(groups["high"], 0.8)
        self.assertAlmostEqual(priority_weighted_score(groups, {"high": 0.5, "medium": 0.3, "low": 0.2}), 0.66)


class PreprocessTests(unittest.TestCase):
    def test_wide_image_is_padded_top_and_bottom(self):
        image = Image.new("RGB", (400, 200), (200, 30, 30))
        out = letterbox(image)
        self.assertEqual(out.size, (224, 224))
        array = np.asarray(out, dtype=int)
        self.assertLess(np.abs(array[5, 112] - PAD).max(), 8)        # top band is padding
        self.assertLess(np.abs(array[112, 5] - [200, 30, 30]).max(), 12)  # left edge is the image

    def test_exif_rotation_is_applied(self):
        # Stored wide, but EXIF orientation 6 means the camera was rotated 90 degrees.
        image = Image.new("RGB", (400, 200), (30, 200, 30))
        exif = Image.Exif()
        exif[0x0112] = 6
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", exif=exif.tobytes())
        out = np.asarray(letterbox(open_image(buffer.getvalue())), dtype=int)
        # After rotation it is tall, so padding is on the left and right instead.
        self.assertLess(np.abs(out[112, 5] - PAD).max(), 8)
        self.assertLess(np.abs(out[5, 112] - [30, 200, 30]).max(), 12)


class FinalConfigTests(unittest.TestCase):
    def test_final_config_keeps_the_experiment_protocol(self):
        final = load_final_config(ROOT / "configs/final_model.json")
        color = load_config(ROOT / "configs/experiments/pca_color_augmentation.json")
        self.assertEqual(final["final_model"]["model"], "efficientnet_b0")
        self.assertEqual(final["data"]["augmentation"]["pca_color"]["alpha_std"], 0.1)
        self.assertEqual(final["final_model"]["confidence"]["target_accuracy"], 0.8)
        self.assertEqual(final["data"]["background_removal"]["model"], "u2net")
        final = json.loads(json.dumps(final))
        for key in ("final_model", "protocol_version"):
            del final[key]
        del final["data"]["background_removal"]
        # The final model trains longer: the first 20-epoch run was still improving at the end.
        self.assertEqual(final["training"]["epochs"], 40)
        final["training"]["epochs"] = color["training"]["epochs"]
        del color["experiment"], color["protocol_version"]
        self.assertEqual(final, color)


def _jpeg(color) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (224, 224), color).save(buffer, format="JPEG", quality=95)
    return buffer.getvalue()


def make_tiny_archive(folder: Path, splits_sha: str = "abc") -> tuple[Path, Path]:
    """A 15-class all15_224.zip with 2 train, 1 val and 1 test image per class."""
    rng = np.random.default_rng(0)
    counts = {"train": 2, "val": 1, "test": 1}
    zip_path = folder / "all15_224.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        image_id = 0
        for split, n in counts.items():
            for name in CLASSES:
                for _ in range(n):
                    color = tuple(int(value) for value in rng.integers(0, 255, 3))
                    archive.writestr(f"{split}/{name}/{image_id:06d}.jpg", _jpeg(color))
                    image_id += 1
    import hashlib

    cache_meta = {
        "archive": {
            "zip": zip_path.name,
            "zip_sha256": hashlib.sha256(zip_path.read_bytes()).hexdigest(),
            "counts": {split: n * 15 for split, n in counts.items()},
        },
        "labels": {name: index for index, name in enumerate(CLASSES)},
        "groups": GROUPS,
        "splits_csv_sha256": splits_sha,
        "img_size": 224,
        "pad_color": PAD,
    }
    splits_meta = {"seed": 42, "groups": GROUPS, "splits_csv_sha256": splits_sha}
    (folder / "cache_meta.json").write_text(json.dumps(cache_meta))
    (folder / "splits_meta.json").write_text(json.dumps(splits_meta))
    return folder / "cache_meta.json", folder / "splits_meta.json"


@unittest.skipUnless(HAS_TORCH, "torch and torchvision are not installed")
class DatasetBuildTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def config(self):
        config = load_final_config(ROOT / "configs/final_model.json")
        config["data"]["num_workers"] = 0
        config["data"]["batch_size"] = 4
        config["data"]["augmentation"]["pca_color"].update(sample_images=10, pixels_per_image=50)
        return config

    def test_builds_15_class_loaders(self):
        from model.data import build_dataloaders, prepare_full_cache

        cache_meta, splits_meta = make_tiny_archive(self.folder)
        root, meta = prepare_full_cache(self.folder, cache_meta, splits_meta, self.folder / "extract", 42, 224, PAD)
        config = self.config()
        loaders, class_names, weights = build_dataloaders(root, meta, config)
        self.assertEqual(class_names, CLASSES)
        self.assertEqual(len(weights), 15)
        self.assertEqual({split: len(loader.dataset) for split, loader in loaders.items()}, {"train": 30, "val": 15, "test": 15})
        self.assertEqual(meta["groups"]["high"], GROUPS["high"])
        self.assertIn("computed_statistics", config["data"]["augmentation"]["pca_color"])
        images, labels = next(iter(loaders["train"]))
        self.assertEqual(tuple(images.shape[1:]), (3, 224, 224))

    def test_rejects_cache_from_another_split(self):
        from model.data import prepare_full_cache

        cache_meta, splits_meta = make_tiny_archive(self.folder)
        meta = json.loads(splits_meta.read_text())
        meta["splits_csv_sha256"] = "different"
        splits_meta.write_text(json.dumps(meta))
        with self.assertRaises(ValueError):
            prepare_full_cache(self.folder, cache_meta, splits_meta, self.folder / "extract", 42, 224, PAD)

    def test_rejects_cache_with_other_background_removal(self):
        from model.data import prepare_full_cache

        cache_meta, splits_meta = make_tiny_archive(self.folder)
        expected = {"model": "u2net", "post_process_mask": False, "min_foreground": 0.02}
        # The cache was built without background removal
        with self.assertRaises(ValueError):
            prepare_full_cache(self.folder, cache_meta, splits_meta, self.folder / "extract", 42, 224, PAD, expected)
        meta = json.loads(cache_meta.read_text())
        meta["background_removal"] = {**expected, "rembg_version": "x", "n_original_kept": 3}   # extra details are ignored
        cache_meta.write_text(json.dumps(meta))
        _, dataset_meta = prepare_full_cache(self.folder, cache_meta, splits_meta, self.folder / "extract", 42, 224, PAD, expected)
        self.assertEqual(dataset_meta["background_removal"]["model"], "u2net")
        with self.assertRaises(ValueError):
            prepare_full_cache(
                self.folder, cache_meta, splits_meta, self.folder / "extract", 42, 224, PAD, {**expected, "model": "isnet-general-use"}
            )

    def test_rejects_per_group_cache_metadata(self):
        from model.data import prepare_full_cache

        _, splits_meta = make_tiny_archive(self.folder)
        old = ROOT / "notebooks/cache_224/cache_meta.json"
        with self.assertRaises(ValueError):
            prepare_full_cache(self.folder, old, splits_meta, self.folder / "extract", 42, 224, PAD)


@unittest.skipUnless(HAS_TORCH, "torch and torchvision are not installed")
class SaveLoadInferenceTests(unittest.TestCase):
    def setUp(self):
        import torch

        from model.models import build_model

        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        torch.manual_seed(0)
        network = build_model("efficientnet_b0", num_classes=15)
        self.checkpoint = self.folder / "best_model.pt"
        torch.save(network.state_dict(), self.checkpoint)
        features, labels = blobs(n_features=1280)
        self.head = export_head(fit_head(features, labels, n_components=8, regularization=0.1, seed=42))

    def tearDown(self):
        self.tmp.cleanup()

    def save(self, threshold):
        from model.final_model import save_final_model

        config = load_final_config(ROOT / "configs/final_model.json")
        metadata = {
            "model_name": "efficientnet_b0",
            "classes": CLASSES,
            "groups": GROUPS,
            "confidence_threshold": threshold,
            "preprocessing": {
                "image_size": 224,
                "pad_color": PAD,
                "jpeg_quality": 95,
                "normalization_mean": config["data"]["normalization_mean"],
                "normalization_std": config["data"]["normalization_std"],
            },
        }
        return save_final_model(self.folder / f"model_{threshold}", network_checkpoint=self.checkpoint, head_arrays=self.head, metadata=metadata)

    def test_round_trip_and_top3_output(self):
        from model.final_model import load_final_model

        classifier = load_final_model(self.save(0.0))
        image = Image.new("RGB", (300, 180), (90, 140, 200))
        result = classifier.predict(image)
        self.assertEqual(len(result["predictions"]), 3)
        confidences = [p["confidence"] for p in result["predictions"]]
        self.assertEqual(confidences, sorted(confidences, reverse=True))
        self.assertTrue(all(p["mineral"] in CLASSES and p["group"] == GROUP_OF[p["mineral"]] for p in result["predictions"]))
        self.assertFalse(result["low_confidence"])
        self.assertIsNone(result["background_removed"])          # this model uses no background removal
        probabilities = classifier.predict_proba([image])
        self.assertEqual(probabilities.shape, (1, 15))
        self.assertAlmostEqual(float(probabilities.sum()), 1.0, places=6)
        # Bytes input gives the same answer as the PIL image.
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        np.testing.assert_allclose(classifier.predict_proba([buffer.getvalue()]), probabilities, atol=1e-6)

    def test_background_removal_runs_before_prediction(self):
        from test_background import CenterBoxRemover

        from model.final_model import MineralClassifier, load_final_model

        plain = load_final_model(self.save(0.0))
        remover = CenterBoxRemover(side_share=0.5)
        classifier = MineralClassifier(plain.backbone, plain.head_arrays, plain.metadata, "cpu", remover)
        image = Image.new("RGB", (300, 200), (200, 60, 60))
        result = classifier.predict(image)
        self.assertTrue(result["background_removed"])
        self.assertEqual(remover.seen_sizes, [(300, 200)])
        tensor, info = classifier.preprocess(image)
        self.assertEqual(tuple(tensor.shape), (3, 224, 224))
        self.assertAlmostEqual(info["foreground_share"], 0.25, places=2)

    def test_low_confidence_flag(self):
        from model.final_model import load_final_model

        classifier = load_final_model(self.save(1.01))
        self.assertTrue(classifier.predict(Image.new("RGB", (224, 224), (10, 10, 10)))["low_confidence"])

    def test_tampered_files_are_rejected(self):
        from model.final_model import load_final_model

        directory = self.save(0.5)
        with (directory / "head.npz").open("ab") as stream:
            stream.write(b"x")
        with self.assertRaises(ValueError):
            load_final_model(directory)


if __name__ == "__main__":
    unittest.main()
