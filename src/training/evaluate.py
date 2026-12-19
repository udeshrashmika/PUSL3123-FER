"""Evaluate validation-selected FER2013 models without retraining."""

import argparse
import hashlib
import json
import math

from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import classification_report

from torch.utils.data import DataLoader

from src.data.dataset import FERDataset, CLASS_NAMES

from src.training.experiments import (
    EXPERIMENTS,
    get_experiment,
)

from src.training.metrics import (
    calculate_metrics,
    calculate_confusion_matrix,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def sha256_file(path):

    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def save_json(path, content):

    with path.open(
        "w",
        encoding="utf-8",
        newline="\n",
    ) as file:

        json.dump(
            content,
            file,
            indent=4,
            allow_nan=False,
        )

        file.write("\n")


def verify_close(actual, expected, name):

    if not math.isclose(
        float(actual),
        float(expected),
        rel_tol=1e-5,
        abs_tol=1e-7,
    ):

        raise RuntimeError(
            f"Metric mismatch: {name}: "
            f"{actual} != {expected}"
        )


def save_learning_curve(
    history,
    metric,
    ylabel,
    title,
    selected_epoch,
    output_path,
):

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        history["epoch"],
        history[f"train_{metric}"],
        color="#2563EB",
        label="Training",
        linewidth=1.8,
    )

    ax.plot(
        history["epoch"],
        history[f"validation_{metric}"],
        color="#EA580C",
        label="Validation",
        linewidth=1.8,
    )

    ax.axvline(
        selected_epoch,
        color="#64748B",
        linestyle="--",
        label=f"Selected epoch {selected_epoch}",
    )

    ax.set_xlabel("Epoch")

    ax.set_ylabel(ylabel)

    ax.set_title(title)

    ax.grid(alpha=0.2)

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("Saved:", output_path.name)


def save_confusion_matrix(matrix, output_dir):

    table = pd.DataFrame(
        matrix,
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    )

    table.to_csv(
        output_dir / "confusion_matrix.csv",
        index_label="Actual",
        lineterminator="\n",
    )

    fig, ax = plt.subplots(figsize=(9, 7))

    image = ax.imshow(
        matrix,
        cmap="Blues",
    )

    fig.colorbar(image, ax=ax)

    ax.set_xticks(range(7))

    ax.set_yticks(range(7))

    ax.set_xticklabels(
        CLASS_NAMES,
        rotation=40,
        ha="right",
    )

    ax.set_yticklabels(CLASS_NAMES)

    threshold = matrix.max() / 2

    for row in range(7):

        for column in range(7):

            value = matrix[row, column]

            ax.text(
                column,
                row,
                str(value),
                ha="center",
                va="center",
                color=(
                    "white"
                    if value > threshold
                    else "black"
                ),
            )

    ax.set_xlabel("Predicted expression")

    ax.set_ylabel("Actual expression")

    ax.set_title("Validation Confusion Matrix")

    fig.tight_layout()

    fig.savefig(
        output_dir / "confusion_matrix.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("Saved: confusion_matrix.csv")
    print("Saved: confusion_matrix.png")


def evaluate_model(model_name):

    experiment = get_experiment(model_name)

    results_dir = (
        PROJECT_ROOT / "results"
        / "experiments" / model_name
    )

    checkpoint_path = (
        PROJECT_ROOT / "checkpoints"
        / model_name / "best_model.pth"
    )

    output_dir = results_dir / "evaluation"

    if output_dir.exists():

        raise FileExistsError(
            "Evaluation results already exist. "
            "Existing records will not be overwritten."
        )

    config = load_json(
        results_dir / "training_config.json"
    )

    summary = load_json(
        results_dir / "training_summary.json"
    )

    split_config = load_json(
        PROJECT_ROOT / "results" / "splits"
        / "split_config.json"
    )

    history = pd.read_csv(
        results_dir / "history.csv"
    )

    if config["run_type"] != "full":

        raise RuntimeError(
            "Only full training runs may be evaluated."
        )

    if config["model_name"] != model_name:

        raise RuntimeError("Model identity mismatch.")

    if summary["model_name"] != model_name:

        raise RuntimeError("Training summary mismatch.")

    expected_epochs = config["training"]["epochs"]

    if history["epoch"].tolist() != list(
        range(1, expected_epochs + 1)
    ):

        raise RuntimeError("Incomplete epoch history.")

    if summary["epochs_completed"] != expected_epochs:

        raise RuntimeError("Epoch count mismatch.")

    if config["manifest_sha256"] != split_config["manifest_sha256"]:

        raise RuntimeError("Dataset fingerprint mismatch.")

    if config["class_names"] != list(CLASS_NAMES):

        raise RuntimeError("Class mapping mismatch.")

    if config["test_dataset_used"] or summary["test_dataset_used"]:

        raise RuntimeError("Unexpected test dataset access.")

    checkpoint_hash = sha256_file(checkpoint_path)

    if checkpoint_hash != summary["checkpoint_sha256"]:

        raise RuntimeError("Checkpoint fingerprint mismatch.")

    best_index = history["validation_macro_f1"].idxmax()

    best_row = history.loc[best_index]

    selected_epoch = int(best_row["epoch"])

    if selected_epoch != summary["best_epoch"]:

        raise RuntimeError("Incorrect checkpoint selection.")

    verify_close(
        best_row["validation_macro_f1"],
        summary["best_validation_macro_f1"],
        "best_validation_macro_f1",
    )

    print("Training history: VERIFIED")
    print("Checkpoint SHA-256: VERIFIED")
    print("Manifest fingerprints: VERIFIED")
    print("Best epoch selection: VERIFIED")

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if (
        checkpoint["model_name"] != model_name
        or checkpoint["run_type"] != "full"
        or checkpoint["epoch"] != selected_epoch
        or checkpoint["class_names"] != list(CLASS_NAMES)
        or checkpoint["training_config"] != config
    ):

        raise RuntimeError("Checkpoint metadata mismatch.")

    print("Checkpoint metadata: VERIFIED")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = experiment.model_builder().to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.eval()

    dataset = FERDataset("validation")

    loader = DataLoader(
        dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=0,
    )

    criterion = nn.CrossEntropyLoss()

    targets = []

    predictions = []

    loss_sum = 0.0

    print("\nDevice:", device)

    print("Selected epoch:", selected_epoch)

    print("Validation images:", len(dataset))

    print("\nRunning validation inference...")

    with torch.inference_mode():

        for images, labels in loader:

            images = images.to(device)

            labels = labels.to(device)

            logits = model(images)

            if not torch.isfinite(logits).all():

                raise RuntimeError(
                    "Non-finite predictions."
                )

            loss = criterion(logits, labels)

            loss_sum += loss.item() * len(labels)

            targets.extend(
                labels.cpu().tolist()
            )

            predictions.extend(
                logits.argmax(dim=1).cpu().tolist()
            )

    if len(targets) != len(dataset):

        raise RuntimeError("Incomplete validation inference.")

    metrics = {
        "loss": loss_sum / len(targets),
        **calculate_metrics(targets, predictions),
    }

    for name, value in metrics.items():

        verify_close(
            value,
            checkpoint["validation_metrics"][name],
            name,
        )

        verify_close(
            value,
            best_row[f"validation_{name}"],
            f"history_{name}",
        )

        verify_close(
            value,
            summary["best_epoch_metrics"][
                f"validation_{name}"
            ],
            f"summary_{name}",
        )

    print("Restored validation metrics: VERIFIED")

    matrix = calculate_confusion_matrix(
        targets,
        predictions,
    )

    if int(matrix.sum()) != len(targets):

        raise RuntimeError(
            "Invalid confusion matrix sample count."
        )

    report = classification_report(
        targets,
        predictions,
        labels=list(range(7)),
        target_names=list(CLASS_NAMES),
        zero_division=0,
        digits=4,
    )

    report_dict = classification_report(
        targets,
        predictions,
        labels=list(range(7)),
        target_names=list(CLASS_NAMES),
        zero_division=0,
        output_dict=True,
    )

    evaluation = {
        "model_name": model_name,
        "run_type": "full",
        "partition": "validation",
        "selected_epoch": selected_epoch,
        "num_samples": len(targets),
        "class_names": list(CLASS_NAMES),
        "metrics": metrics,
        "trainable_parameters": config["trainable_parameters"],
        "checkpoint_sha256": checkpoint_hash,
        "manifest_sha256": split_config["manifest_sha256"],
        "test_dataset_used": False,
    }

    # Prepare all outputs before publishing the directory.

    with TemporaryDirectory(
        prefix="evaluation_",
        dir=results_dir,
    ) as temp:

        staging = Path(temp) / "evaluation"

        staging.mkdir()

        for metric, ylabel, title in (
            ("loss", "Cross-entropy loss", "Training and Validation Loss"),
            ("accuracy", "Accuracy", "Training and Validation Accuracy"),
            ("macro_f1", "Macro F1", "Training and Validation Macro F1"),
        ):

            filename = (
                "macro_f1_curves.png"
                if metric == "macro_f1"
                else f"{metric}_curves.png"
            )

            save_learning_curve(
                history,
                metric,
                ylabel,
                title,
                selected_epoch,
                staging / filename,
            )

        save_confusion_matrix(
            matrix,
            staging,
        )

        rows = []

        for label in (
            *CLASS_NAMES,
            "macro avg",
            "weighted avg",
        ):

            rows.append({
                "class_name": label,
                **report_dict[label],
            })

        pd.DataFrame(rows).to_csv(
            staging / "classification_report.csv",
            index=False,
            lineterminator="\n",
        )

        (staging / "classification_report.txt").write_text(
            report,
            encoding="utf-8",
            newline="\n",
        )

        save_json(
            staging / "evaluation_summary.json",
            evaluation,
        )

        staging.rename(output_dir)

    print("\nCLASSIFICATION REPORT")
    print("-" * 65)
    print(report)

    print("\nEVALUATION SUMMARY")
    print("=" * 65)

    for name, value in metrics.items():

        print(f"{name}: {value:.6f}")

    print("Evaluated samples:", len(targets))

    print("Output directory:", output_dir)

    print("\nMODEL EVALUATION SUCCESSFUL")
    print("Model retrained: NO")
    print("Test dataset accessed: NO")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=sorted(EXPERIMENTS),
        required=True,
    )

    args = parser.parse_args()

    evaluate_model(args.model)


if __name__ == "__main__":

    main()
