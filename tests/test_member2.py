"""Regression tests for model training and controlled FER2013 experiments."""

import json
import unittest

from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

from src.models.baseline_cnn import (
    build_baseline_model,
    count_parameters,
)

from src.models.deeper_cnn import build_deeper_model

from src.models.dropout_cnn import build_dropout_model

from src.training.config import (
    TrainingConfig,
    set_random_seed,
    build_optimizer,
    build_scheduler,
)

from src.training.metrics import (
    calculate_metrics,
    calculate_confusion_matrix,
)

from src.training.engine import (
    train_one_epoch,
    evaluate_one_epoch,
)

from src.training.experiments import EXPERIMENTS

from src.training.compare_models import audit_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MEMBER2_MODELS = (
    "baseline",
    "deeper",
    "dropout",
)


class Member2Tests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        print("\nTesting device:", cls.device)


    def test_01_training_configuration(self):

        config = TrainingConfig()

        self.assertEqual(config.seed, 42)

        self.assertEqual(config.epochs, 40)

        self.assertEqual(config.batch_size, 64)

        self.assertEqual(
            config.selection_metric,
            "macro_f1",
        )

        self.assertEqual(
            config.learning_rate,
            0.001,
        )

        with self.assertRaises(ValueError):

            TrainingConfig(epochs=0)

        with self.assertRaises(ValueError):

            TrainingConfig(batch_size=0)


    def test_02_experiment_registry(self):

        self.assertTrue(
            set(MEMBER2_MODELS).issubset(EXPERIMENTS)
        )

        self.assertIsNone(
            EXPERIMENTS["baseline"].train_transform_factory
        )

        for name in MEMBER2_MODELS:

            self.assertIsNone(
                EXPERIMENTS[name].training_criterion_factory
            )


    def test_03_model_architectures(self):

        expected = {
            "baseline": (1199495, 2, 0),
            "deeper": (877287, 6, 0),
            "dropout": (1199495, 2, 1),
        }

        for name, counts in expected.items():

            model = EXPERIMENTS[name].model_builder()

            _, parameters = count_parameters(model)

            convolutions = sum(
                isinstance(layer, nn.Conv2d)
                for layer in model.modules()
            )

            dropout_layers = sum(
                isinstance(layer, nn.Dropout)
                for layer in model.modules()
            )

            self.assertEqual(
                (
                    parameters,
                    convolutions,
                    dropout_layers,
                ),
                counts,
            )

            model.eval()

            with torch.inference_mode():

                outputs = model(
                    torch.randn(2, 1, 48, 48)
                )

            self.assertEqual(
                outputs.shape,
                (2, 7),
            )


    def test_04_matching_initial_weights(self):

        set_random_seed(42)

        baseline = build_baseline_model()

        set_random_seed(42)

        dropout = build_dropout_model()

        base_parameters = list(
            baseline.parameters()
        )

        dropout_parameters = list(
            dropout.parameters()
        )

        self.assertEqual(
            len(base_parameters),
            len(dropout_parameters),
        )

        for first, second in zip(
            base_parameters,
            dropout_parameters,
        ):

            self.assertTrue(
                torch.equal(first, second)
            )


    def test_05_dropout_training_and_evaluation(self):

        set_random_seed(42)

        layer = nn.Dropout(p=0.5)

        inputs = torch.ones(1024, 128)

        layer.train()

        outputs = layer(inputs)

        proportion = (
            outputs == 0
        ).float().mean().item()

        self.assertGreater(proportion, 0.4)

        self.assertLess(proportion, 0.6)

        layer.eval()

        self.assertTrue(
            torch.equal(
                inputs,
                layer(inputs),
            )
        )


    def test_06_classification_metrics(self):

        labels = list(range(7))

        metrics = calculate_metrics(
            labels,
            labels,
        )

        for value in metrics.values():

            self.assertAlmostEqual(
                value,
                1.0,
            )

        matrix = calculate_confusion_matrix(
            labels,
            labels,
        )

        self.assertEqual(matrix.shape, (7, 7))

        self.assertEqual(int(matrix.sum()), 7)

        incomplete = calculate_metrics(
            [0, 0, 0],
            [0, 0, 0],
        )

        self.assertAlmostEqual(
            incomplete["macro_f1"],
            1 / 7,
        )

        with self.assertRaises(ValueError):

            calculate_metrics([0, 1], [0])


    def test_07_weighted_loss_aggregation(self):

        set_random_seed(42)

        inputs = torch.randn(5, 7)

        labels = torch.tensor(
            [0, 0, 1, 2, 1]
        )

        weights = torch.tensor(
            [1.0, 4.0, 2.0, 1.0, 1.0, 1.0, 1.0]
        )

        criterion = nn.CrossEntropyLoss(
            weight=weights
        )

        model = nn.Linear(
            7,
            7,
            bias=False,
        )

        with torch.no_grad():

            model.weight.copy_(torch.eye(7))

        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=0.0,
        )

        expected_loss = criterion(
            inputs,
            labels,
        ).item()

        loader = DataLoader(
            TensorDataset(inputs, labels),
            batch_size=3,
            shuffle=False,
        )

        metrics = train_one_epoch(
            model,
            loader,
            criterion,
            optimizer,
            torch.device("cpu"),
        )

        self.assertAlmostEqual(
            metrics["loss"],
            expected_loss,
            places=5,
        )

        self.assertEqual(
            metrics["num_samples"],
            5,
        )


    def test_08_optimizer_updates(self):

        set_random_seed(42)

        model = build_baseline_model().to(
            self.device
        )

        optimizer = build_optimizer(
            model,
            TrainingConfig(),
        )

        criterion = nn.CrossEntropyLoss()

        inputs = torch.randn(
            8, 1, 48, 48,
        )

        targets = torch.arange(8) % 7

        loader = DataLoader(
            TensorDataset(inputs, targets),
            batch_size=8,
        )

        previous = [
            parameter.detach().clone()
            for parameter in model.parameters()
        ]

        metrics = train_one_epoch(
            model,
            loader,
            criterion,
            optimizer,
            self.device,
        )

        self.assertEqual(
            metrics["num_samples"],
            8,
        )

        self.assertTrue(
            any(
                not torch.equal(old, new)
                for old, new in zip(
                    previous,
                    model.parameters(),
                )
            )
        )


    def test_09_validation_state_protection(self):

        model = nn.Sequential(

            nn.BatchNorm1d(7),

            nn.Dropout(0.5),

            nn.Linear(7, 7),
        )

        inputs = torch.randn(8, 7)

        labels = torch.arange(8) % 7

        loader = DataLoader(
            TensorDataset(inputs, labels),
            batch_size=4,
        )

        before = {
            key: value.detach().clone()
            for key, value in model.state_dict().items()
        }

        criterion = nn.CrossEntropyLoss()

        evaluate_one_epoch(
            model,
            loader,
            criterion,
            torch.device("cpu"),
        )

        self.assertFalse(model.training)

        for key, value in model.state_dict().items():

            self.assertTrue(
                torch.equal(before[key], value)
            )

        weighted_criterion = nn.CrossEntropyLoss(
            weight=torch.ones(7)
        )

        with self.assertRaises(ValueError):

            evaluate_one_epoch(
                model,
                loader,
                weighted_criterion,
                torch.device("cpu"),
            )


    def test_10_learning_rate_scheduler(self):

        model = nn.Linear(7, 7)

        config = TrainingConfig()

        optimizer = build_optimizer(
            model,
            config,
        )

        scheduler = build_scheduler(
            optimizer,
            config,
        )

        initial_lr = optimizer.param_groups[0]["lr"]

        optimizer.zero_grad()

        model(torch.ones(1, 7)).sum().backward()

        optimizer.step()

        scheduler.step()

        self.assertLess(
            optimizer.param_groups[0]["lr"],
            initial_lr,
        )


    def test_11_saved_experiment_integrity(self):

        for name in MEMBER2_MODELS:

            row, classes, history, config = audit_model(
                name
            )

            self.assertEqual(row["epochs_completed"], 40)

            self.assertEqual(len(history), 40)

            self.assertEqual(len(classes), 7)

            self.assertFalse(
                config["test_dataset_used"]
            )


    def test_12_comparison_records(self):

        folder = (
            PROJECT_ROOT / "results"
            / "comparison" / "member2"
        )

        summary = json.loads(
            (
                folder / "comparison_summary.json"
            ).read_text(encoding="utf-8")
        )

        frame = pd.read_csv(
            folder / "model_comparison.csv"
        )

        self.assertEqual(
            set(frame["model"]),
            set(MEMBER2_MODELS),
        )

        self.assertEqual(
            summary["total_completed_epochs"],
            120,
        )

        self.assertFalse(
            summary["final_model_selected"]
        )

        self.assertFalse(
            summary["test_dataset_used"]
        )

        self.assertEqual(
            len(frame),
            3,
        )

        for row in frame.itertuples(index=False):

            result = json.loads(
                (
                    PROJECT_ROOT / "results"
                    / "experiments" / row.model
                    / "evaluation"
                    / "evaluation_summary.json"
                ).read_text(encoding="utf-8")
            )

            self.assertAlmostEqual(
                row.macro_f1,
                result["metrics"]["macro_f1"],
            )

            self.assertAlmostEqual(
                row.accuracy,
                result["metrics"]["accuracy"],
            )

            self.assertEqual(
                row.checkpoint_sha256,
                summary["checkpoint_sha256"][row.model],
            )

        leading = frame.sort_values(
            "rank"
        ).iloc[0]

        self.assertEqual(
            leading["model"],
            summary["current_highest_macro_f1_model"],
        )

        required = [
            "model_comparison.csv",
            "per_class_comparison.csv",
            "comparison_summary.json",
            "validation_accuracy_comparison.png",
            "validation_macro_f1_comparison.png",
            "macro_f1_epoch_comparison.png",
            "validation_loss_comparison.png",
            "per_class_f1_comparison.png",
        ]

        for filename in required:

            self.assertTrue(
                (folder / filename).is_file(),
                filename,
            )


if __name__ == "__main__":

    unittest.main(verbosity=2)
