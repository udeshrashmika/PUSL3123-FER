"""Training-only class-balanced cross-entropy for FER2013."""

from numbers import Integral

import torch
from torch import nn

from src.data.dataset import FERDataset
from src.data.data_analysis import CLASS_NAMES, CLASS_TO_IDX


NUM_CLASSES = len(CLASS_NAMES)


def get_training_class_counts(dataset):
    """Count labels from the verified training partition only."""

    if not isinstance(dataset, FERDataset):
        raise TypeError("Expected a verified FERDataset.")

    if dataset.partition != "train":
        raise ValueError(
            "Class weights must use training data only."
        )

    if tuple(dataset.class_names) != tuple(CLASS_NAMES):
        raise ValueError("Class name mismatch.")

    if dataset.class_to_idx != CLASS_TO_IDX:
        raise ValueError("Class mapping mismatch.")

    targets = tuple(dataset.targets)

    if not targets or len(targets) != len(dataset):
        raise ValueError("Invalid training targets.")

    if any(
        isinstance(label, bool)
        or not isinstance(label, Integral)
        or not 0 <= label < NUM_CLASSES

        for label in targets
    ):
        raise ValueError("Invalid training class label.")

    counts = [0] * NUM_CLASSES

    for label in targets:
        counts[label] += 1

    if any(count <= 0 for count in counts):
        raise ValueError("Every class must be represented.")

    return tuple(counts)


def calculate_class_weights(counts):
    """Return balanced inverse-frequency weights N / (K * n_i)."""

    counts = tuple(counts)

    if len(counts) != NUM_CLASSES:
        raise ValueError("Expected seven class counts.")

    if any(
        isinstance(count, bool)
        or not isinstance(count, Integral)
        or count <= 0

        for count in counts
    ):
        raise ValueError("Invalid class counts.")

    total = sum(counts)

    weights = torch.tensor(
        [
            total / (NUM_CLASSES * count)
            for count in counts
        ],
        dtype=torch.float32,
    )

    if not torch.isfinite(weights).all():
        raise ValueError("Non-finite class weights.")

    return weights


def build_class_weighted_loss(dataset):
    """Build the training criterion for a verified training dataset."""

    counts = get_training_class_counts(dataset)

    return nn.CrossEntropyLoss(
        weight=calculate_class_weights(counts),
        reduction="mean",
    )


def class_weight_config(dataset):
    """Return class counts, weights and experimental metadata."""

    counts = get_training_class_counts(dataset)

    weights = calculate_class_weights(counts)

    return {
        "strategy": "class_weighted_loss",
        "formula": "N / (K * n_i)",
        "training_only": True,
        "training_samples": sum(counts),
        "class_names": list(CLASS_NAMES),
        "class_counts": {
            name: count
            for name, count in zip(CLASS_NAMES, counts)
        },
        "class_weights": {
            name: float(weight)
            for name, weight in zip(CLASS_NAMES, weights)
        },
        "validation_loss": "unweighted_cross_entropy",
        "test_loss": "unweighted_cross_entropy",
    }
