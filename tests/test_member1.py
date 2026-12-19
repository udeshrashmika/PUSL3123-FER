"""Regression tests for the FER2013 data pipeline and baseline CNN."""

import hashlib
import json
import unittest

from pathlib import Path

import torch
import torch.nn as nn

from PIL import Image
from torch.utils.data import RandomSampler, SequentialSampler

from src.data.preprocessing import preprocess_image

from src.data.dataset import (
    FERDataset,
    build_dataloaders,
    CLASS_NAMES,
)

from src.models.baseline_cnn import (
    build_baseline_model,
    count_parameters,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Member1Tests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        cls.train_loader, cls.validation_loader = build_dataloaders()

        cls.train_dataset = cls.train_loader.dataset
        cls.validation_dataset = cls.validation_loader.dataset

        print("\nTesting device:", cls.device)


    def test_01_preprocessing(self):

        image = Image.new("RGB", (100, 100), "white")

        tensor = preprocess_image(image)

        self.assertEqual(tensor.shape, (1, 48, 48))
        self.assertEqual(tensor.dtype, torch.float32)

        self.assertTrue(torch.isfinite(tensor).all())

        black = preprocess_image(
            Image.new("L", (48, 48), 0)
        )

        white = preprocess_image(
            Image.new("L", (48, 48), 255)
        )

        self.assertTrue(torch.all(black == -1.0))
        self.assertTrue(torch.all(white == 1.0))


    def test_02_dataset_sizes(self):

        self.assertEqual(
            len(self.train_dataset),
            21947,
        )

        self.assertEqual(
            len(self.validation_dataset),
            5487,
        )


    def test_03_partition_integrity(self):

        train = self.train_dataset.records
        validation = self.validation_dataset.records

        for column in (
            "image_path",
            "file_sha256",
            "pixel_sha256",
        ):

            training_values = set(train[column])
            validation_values = set(validation[column])

            self.assertTrue(
                training_values.isdisjoint(validation_values)
            )

            self.assertEqual(
                len(training_values | validation_values),
                27434,
            )


    def test_04_class_mapping(self):

        self.assertEqual(len(CLASS_NAMES), 7)

        self.assertEqual(
            set(self.train_dataset.targets),
            set(range(7)),
        )

        self.assertEqual(
            set(self.validation_dataset.targets),
            set(range(7)),
        )


    def test_05_validation_determinism(self):

        image_a, label_a = self.validation_dataset[0]

        image_b, label_b = self.validation_dataset[0]

        self.assertEqual(label_a, label_b)

        self.assertTrue(
            torch.equal(image_a, image_b)
        )


    def test_06_dataloader_configuration(self):

        self.assertIsInstance(
            self.train_loader.sampler,
            RandomSampler,
        )

        self.assertIsInstance(
            self.validation_loader.sampler,
            SequentialSampler,
        )

        self.assertEqual(
            self.train_loader.batch_size,
            64,
        )

        self.assertEqual(
            self.validation_loader.batch_size,
            64,
        )

        self.assertFalse(self.train_loader.drop_last)
        self.assertFalse(self.validation_loader.drop_last)

        self.assertEqual(len(self.train_loader), 343)
        self.assertEqual(len(self.validation_loader), 86)


    def test_07_actual_image_batches(self):

        for loader in (
            self.train_loader,
            self.validation_loader,
        ):

            images, labels = next(iter(loader))

            self.assertEqual(
                images.shape,
                (64, 1, 48, 48),
            )

            self.assertEqual(labels.shape, (64,))

            self.assertEqual(
                images.dtype,
                torch.float32,
            )

            self.assertEqual(
                labels.dtype,
                torch.int64,
            )

            self.assertTrue(
                torch.isfinite(images).all()
            )

            self.assertGreaterEqual(
                images.min().item(),
                -1.0,
            )

            self.assertLessEqual(
                images.max().item(),
                1.0,
            )


    def test_08_batch_reproducibility(self):

        train_a, _ = build_dataloaders(seed=42)

        train_b, _ = build_dataloaders(seed=42)

        images_a, labels_a = next(iter(train_a))

        images_b, labels_b = next(iter(train_b))

        self.assertTrue(
            torch.equal(images_a, images_b)
        )

        self.assertTrue(
            torch.equal(labels_a, labels_b)
        )


    def test_09_baseline_architecture(self):

        model = build_baseline_model().to(self.device)

        total, trainable = count_parameters(model)

        self.assertEqual(total, 1199495)
        self.assertEqual(trainable, 1199495)

        convolution_count = sum(
            isinstance(layer, nn.Conv2d)
            for layer in model.modules()
        )

        self.assertEqual(convolution_count, 2)

        self.assertFalse(
            any(
                isinstance(layer, (
                    nn.Dropout,
                    nn.Dropout2d,
                    nn.BatchNorm2d,
                ))
                for layer in model.modules()
            )
        )

        inputs = torch.randn(
            8, 1, 48, 48,
            device=self.device,
        )

        model.eval()

        with torch.inference_mode():

            features = model.features(inputs)
            outputs = model(inputs)

        self.assertEqual(
            features.shape,
            (8, 64, 12, 12),
        )

        self.assertEqual(outputs.shape, (8, 7))

        self.assertTrue(
            torch.isfinite(outputs).all()
        )


    def test_10_forward_backward_optimizer(self):

        torch.manual_seed(42)

        model = build_baseline_model().to(self.device)

        images, labels = next(iter(self.train_loader))

        images = images.to(self.device)
        labels = labels.to(self.device)

        criterion = nn.CrossEntropyLoss()

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=0.001,
        )

        before = [
            parameter.detach().clone()
            for parameter in model.parameters()
        ]

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        self.assertTrue(torch.isfinite(loss))

        loss.backward()

        for parameter in model.parameters():

            self.assertIsNotNone(parameter.grad)

            self.assertTrue(
                torch.isfinite(parameter.grad).all()
            )

        optimizer.step()

        self.assertTrue(
            any(
                not torch.equal(previous, current)
                for previous, current
                in zip(before, model.parameters())
            )
        )


    @unittest.skipUnless(
        torch.cuda.is_available(),
        "CUDA is not available.",
    )
    def test_11_cpu_gpu_compatibility(self):

        torch.manual_seed(42)

        cpu_model = build_baseline_model().eval()

        gpu_model = build_baseline_model().cuda().eval()

        gpu_model.load_state_dict(
            cpu_model.state_dict()
        )

        images, _ = next(
            iter(self.validation_loader)
        )

        with torch.inference_mode():

            cpu_outputs = cpu_model(images)

            gpu_outputs = gpu_model(
                images.cuda()
            ).cpu()

        self.assertTrue(
            torch.allclose(
                cpu_outputs,
                gpu_outputs,
                rtol=1e-3,
                atol=1e-4,
            )
        )


    def test_12_audit_and_test_partition_protection(self):

        config_path = (
            PROJECT_ROOT
            / "results"
            / "splits"
            / "split_config.json"
        )

        config = json.loads(
            config_path.read_text(encoding="utf-8")
        )

        candidate_path = (
            PROJECT_ROOT
            / "data"
            / "_audit"
            / "development_candidates.csv"
        )

        candidate_hash = hashlib.sha256(
            candidate_path.read_bytes()
        ).hexdigest()

        self.assertEqual(
            candidate_hash,
            config["candidate_manifest_sha256"],
        )

        self.assertFalse(config["test_dataset_used"])

        with self.assertRaises(ValueError):

            FERDataset("test")

        with self.assertRaises(ValueError):

            FERDataset(
                "validation",
                transform=preprocess_image,
            )


if __name__ == "__main__":

    unittest.main(verbosity=2)
