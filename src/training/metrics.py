"""Classification metrics using the fixed FER2013 label ordering."""

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)


NUM_CLASSES = 7

LABELS = list(range(NUM_CLASSES))


def calculate_metrics(targets, predictions):

    targets = np.asarray(targets)

    predictions = np.asarray(predictions)

    if targets.ndim != 1 or predictions.ndim != 1:
        raise ValueError("Expected one-dimensional labels.")

    if len(targets) == 0:
        raise ValueError("No classification samples.")

    if len(targets) != len(predictions):
        raise ValueError("Prediction count mismatch.")

    if not np.isin(targets, LABELS).all():
        raise ValueError("Invalid target labels.")

    if not np.isin(predictions, LABELS).all():
        raise ValueError("Invalid predicted labels.")

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            targets,
            predictions,
            labels=LABELS,
            average="macro",
            zero_division=0,
        )
    )

    _, _, weighted_f1, _ = (
        precision_recall_fscore_support(
            targets,
            predictions,
            labels=LABELS,
            average="weighted",
            zero_division=0,
        )
    )

    return {
        "accuracy": float(
            accuracy_score(targets, predictions)
        ),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "weighted_f1": float(weighted_f1),
    }


def calculate_confusion_matrix(targets, predictions):

    calculate_metrics(targets, predictions)

    return confusion_matrix(
        targets,
        predictions,
        labels=LABELS,
    )
