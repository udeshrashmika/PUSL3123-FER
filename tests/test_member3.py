"""Regression tests for FER2013 model optimization and final evaluation."""

import json
import math
import unittest

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from PIL import Image
from sklearn.metrics import classification_report

from src.data.augmentation import (
    build_training_augmentation,
    augmentation_config,
)

from src.data.dataset import FERDataset

from src.data.test_dataset import (
    FERTestDataset,
    load_frozen_selection,
)

from src.training.class_weights import (
    get_training_class_counts,
    calculate_class_weights,
    build_class_weighted_loss,
)

from src.training.experiments import EXPERIMENTS

from src.training.compare_models import (
    audit_model,
    sha256_file,
)

from src.training.metrics import calculate_metrics


ROOT = Path(__file__).resolve().parents[1]

MODELS = (
    "baseline",
    "deeper",
    "dropout",
    "augmentation",
    "class_weighted",
    "combined",
)

RESULTS = ROOT / "results/test"


def load_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


class Member3Tests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.selection = load_frozen_selection(ROOT)

        cls.summary = load_json(
            RESULTS / "evaluation_summary.json"
        )

        cls.training = FERDataset("train")

    def test_01_augmentation(self):

        pixels = np.zeros(
            (48, 48),
            dtype=np.uint8,
        )

        pixels[5:20, 10:30] = 255

        image = Image.fromarray(pixels)

        transform = build_training_augmentation()

        torch.manual_seed(42)

        first = transform(image)

        torch.manual_seed(42)

        second = transform(image)

        self.assertTrue(torch.equal(first, second))

        self.assertEqual(
            tuple(first.shape),
            (1, 48, 48),
        )

        self.assertEqual(
            first.dtype,
            torch.float32,
        )

        self.assertTrue(
            torch.isfinite(first).all().item()
        )

        self.assertTrue(
            augmentation_config()["training_only"]
        )

        with self.assertRaises(ValueError):

            FERDataset(
                "validation",
                transform=transform,
            )

    def test_02_class_weighted_loss(self):

        counts = get_training_class_counts(
            self.training
        )

        self.assertEqual(
            counts,
            (
                3066, 303, 3108, 5668,
                3894, 3773, 2135,
            ),
        )

        weights = calculate_class_weights(counts)

        self.assertEqual(
            weights.argmax().item(),
            1,
        )

        self.assertEqual(
            weights.argmin().item(),
            3,
        )

        criterion = build_class_weighted_loss(
            self.training
        )

        self.assertTrue(
            torch.equal(
                criterion.weight,
                weights,
            )
        )

        with self.assertRaises(ValueError):

            get_training_class_counts(
                FERDataset("validation")
            )

    def test_03_experiment_isolation(self):

        self.assertEqual(
            set(EXPERIMENTS),
            set(MODELS),
        )

        expected = {
            "baseline": (False, False),
            "deeper": (False, False),
            "dropout": (False, False),
            "augmentation": (True, False),
            "class_weighted": (False, True),
            "combined": (True, True),
        }

        for name, (augmentation, weighting) in expected.items():

            experiment = EXPERIMENTS[name]

            self.assertEqual(
                experiment.train_transform_factory is not None,
                augmentation,
            )

            self.assertEqual(
                experiment.training_criterion_factory is not None,
                weighting,
            )

    def test_04_all_six_saved_experiments(self):

        for name in MODELS:

            row, _, _, config = audit_model(name)

            self.assertEqual(
                row["epochs_completed"],
                40,
            )

            self.assertEqual(
                config["training_samples"],
                21947,
            )

            self.assertEqual(
                config["validation_samples"],
                5487,
            )

            self.assertFalse(
                config["test_dataset_used"]
            )

    def test_05_frozen_model_selection(self):

        comparison = pd.read_csv(
            ROOT / "results/comparison/final/model_comparison.csv"
        )

        candidate = comparison.sort_values(
            "rank"
        ).iloc[0]

        self.assertEqual(
            self.selection["selected_model"],
            candidate["model"],
        )

        self.assertAlmostEqual(
            self.selection["selection_metric_value"],
            float(candidate["macro_f1"]),
            places=10,
        )

        self.assertTrue(
            self.selection["selection_frozen"]
        )

        self.assertFalse(
            self.selection["test_dataset_used_for_selection"]
        )

        self.assertEqual(
            self.selection["selected_epoch"],
            int(candidate["selected_epoch"]),
        )

    def test_06_checkpoint_restoration(self):

        checkpoint_path = (
            ROOT / self.selection["checkpoint_path"]
        )

        self.assertEqual(
            sha256_file(checkpoint_path),
            self.selection["checkpoint_sha256"],
        )

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        model = EXPERIMENTS[
            self.selection["selected_model"]
        ].model_builder()

        model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True,
        )

        self.assertEqual(
            checkpoint["epoch"],
            self.selection["selected_epoch"],
        )

        self.assertEqual(
            sum(
                parameter.numel()
                for parameter in model.parameters()
                if parameter.requires_grad
            ),
            self.selection["trainable_parameters"],
        )

    def test_07_test_inventory_and_overlap(self):

        dataset = FERTestDataset(ROOT)

        self.assertEqual(
            len(dataset),
            self.summary["num_samples"],
        )

        self.assertEqual(
            dataset.inventory_sha256,
            self.summary["test_inventory_sha256"],
        )

        self.assertEqual(
            dataset.overlap_audit,
            self.summary["overlap_audit"],
        )

        self.assertEqual(
            dataset.overlap_audit[
                "test_images_with_development_pixel_overlap"
            ],
            556,
        )

        self.assertEqual(
            dataset.overlap_audit[
                "development_test_path_overlap"
            ],
            0,
        )

        self.assertEqual(
            dataset.overlap_audit["test_images_excluded"],
            0,
        )

    def test_08_final_test_metrics(self):

        partitions = [
            (RESULTS, self.summary["full_test"]),
            (
                RESULTS / "exact_nonoverlap",
                self.summary["exact_nonoverlap_test"],
            ),
        ]

        names = self.selection["class_names"]

        for directory, record in partitions:

            frame = pd.read_csv(
                directory / "confusion_matrix.csv",
                index_col=0,
            )

            self.assertEqual(
                frame.index.tolist(),
                names,
            )

            self.assertEqual(
                frame.columns.tolist(),
                names,
            )

            matrix = frame.to_numpy()

            self.assertTrue(
                np.equal(matrix, matrix.astype(int)).all()
            )

            self.assertTrue(
                (matrix >= 0).all()
            )

            matrix = matrix.astype(int)

            self.assertEqual(
                int(matrix.sum()),
                record["num_samples"],
            )

            self.assertEqual(
                int(matrix.trace()),
                record["correct_predictions"],
            )

            self.assertEqual(
                matrix.sum(axis=1).tolist(),
                [
                    record["class_counts"][name]
                    for name in names
                ],
            )

            targets = np.repeat(
                np.repeat(np.arange(7), 7),
                matrix.ravel(),
            )

            predictions = np.repeat(
                np.tile(np.arange(7), 7),
                matrix.ravel(),
            )

            metrics = calculate_metrics(
                targets,
                predictions,
            )

            for name, value in metrics.items():

                self.assertAlmostEqual(
                    value,
                    record["metrics"][name],
                    places=7,
                )

            report = classification_report(
                targets,
                predictions,
                labels=list(range(7)),
                target_names=names,
                zero_division=0,
                output_dict=True,
            )

            saved_report = pd.read_csv(
                directory / "classification_report.csv"
            ).set_index("class_name")

            for name in names:

                for metric in (
                    "precision",
                    "recall",
                    "f1-score",
                    "support",
                ):

                    self.assertAlmostEqual(
                        float(saved_report.loc[name, metric]),
                        float(report[name][metric]),
                        places=7,
                    )

            self.assertTrue(
                math.isfinite(record["metrics"]["loss"])
            )

            self.assertGreaterEqual(
                record["metrics"]["loss"],
                0,
            )

    def test_09_frozen_research_records(self):

        self.assertEqual(
            self.summary["selection_record_sha256"],
            sha256_file(
                ROOT / "results/selection/final_model.json"
            ),
        )

        self.assertEqual(
            self.summary["checkpoint_sha256"],
            self.selection["checkpoint_sha256"],
        )

        self.assertEqual(
            self.summary["manifest_sha256"],
            self.selection["manifest_sha256"],
        )

        self.assertTrue(
            self.summary["test_evaluation_completed"]
        )

        self.assertFalse(
            self.summary["model_retrained"]
        )

        self.assertFalse(
            self.summary["model_selection_changed"]
        )

        self.assertFalse(
            self.summary["model_parameters_changed"]
        )

        self.assertEqual(
            self.summary["test_predictions_generated"],
            7178,
        )

        self.assertEqual(
            self.summary["exact_nonoverlap_test"]["num_samples"],
            6622,
        )

    def test_10_required_result_files(self):

        required = [
            "classification_report.csv",
            "classification_report.txt",
            "confusion_matrix.csv",
            "confusion_matrix.png",
            "per_class_f1.png",
            "evaluation_summary.json",
            "overlap_audit.json",
            "validation_vs_test.csv",
            "exact_nonoverlap/classification_report.csv",
            "exact_nonoverlap/classification_report.txt",
            "exact_nonoverlap/confusion_matrix.csv",
            "exact_nonoverlap/confusion_matrix.png",
            "exact_nonoverlap/per_class_f1.png",
        ]

        for filename in required:

            path = RESULTS / filename

            self.assertTrue(
                path.is_file(),
                filename,
            )

            self.assertGreater(
                path.stat().st_size,
                0,
            )

        audit = load_json(
            RESULTS / "overlap_audit.json"
        )

        self.assertEqual(
            audit,
            self.summary["overlap_audit"],
        )


if __name__ == "__main__":

    unittest.main()
