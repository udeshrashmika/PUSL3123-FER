"""Evaluate the frozen FER2013 model on the reserved test dataset."""

import hashlib
import json

from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from sklearn.metrics import classification_report

from src.data.test_dataset import (
    build_test_dataloader,
    load_frozen_selection,
)

from src.data.data_analysis import CLASS_NAMES

from src.training.experiments import get_experiment

from src.training.metrics import (
    calculate_metrics,
    calculate_confusion_matrix,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIRECTORY = PROJECT_ROOT / "results/test"

SELECTION_FILE = (
    PROJECT_ROOT / "results/selection/final_model.json"
)


def sha256_file(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def save_json(path, content):

    path.write_text(
        json.dumps(
            content,
            indent=4,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def save_partition_results(
    targets,
    predictions,
    losses,
    output,
    title,
):

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    metrics = {
        "loss": float(np.mean(losses)),
        **calculate_metrics(targets, predictions),
    }

    matrix = calculate_confusion_matrix(
        targets,
        predictions,
    )

    assert int(matrix.sum()) == len(targets)

    pd.DataFrame(
        matrix,
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    ).to_csv(
        output / "confusion_matrix.csv",
        index_label="Actual",
        lineterminator="\n",
    )

    report = classification_report(
        targets,
        predictions,
        labels=list(range(7)),
        target_names=list(CLASS_NAMES),
        zero_division=0,
        output_dict=True,
    )

    report_text = classification_report(
        targets,
        predictions,
        labels=list(range(7)),
        target_names=list(CLASS_NAMES),
        zero_division=0,
        digits=4,
    )

    (output / "classification_report.txt").write_text(
        report_text,
        encoding="utf-8",
        newline="\n",
    )

    pd.DataFrame([
        {"class_name": name, **report[name]}
        for name in [
            *CLASS_NAMES,
            "macro avg",
            "weighted avg",
        ]
    ]).to_csv(
        output / "classification_report.csv",
        index=False,
        lineterminator="\n",
    )

    fig, ax = plt.subplots(figsize=(9, 7))

    graphic = ax.imshow(matrix, cmap="Blues")

    fig.colorbar(graphic, ax=ax)

    ax.set_xticks(range(7))
    ax.set_yticks(range(7))

    ax.set_xticklabels(
        CLASS_NAMES,
        rotation=40,
        ha="right",
    )

    ax.set_yticklabels(CLASS_NAMES)

    for row in range(7):

        for column in range(7):

            value = int(matrix[row, column])

            ax.text(
                column,
                row,
                str(value),
                ha="center",
                va="center",
                color=(
                    "white"
                    if value > matrix.max() / 2
                    else "black"
                ),
            )

    ax.set_xlabel("Predicted expression")
    ax.set_ylabel("Actual expression")
    ax.set_title(title + " - Confusion Matrix")

    fig.tight_layout()

    fig.savefig(
        output / "confusion_matrix.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))

    bars = ax.bar(
        CLASS_NAMES,
        [
            report[name]["f1-score"]
            for name in CLASS_NAMES
        ],
        color="#2563EB",
    )

    ax.bar_label(
        bars,
        fmt="%.3f",
        padding=3,
    )

    ax.set_ylim(0, 1.1)

    ax.set_ylabel("F1 score")

    ax.set_title(title + " - Per-Class F1")

    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        output / "per_class_f1.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    correct = int(np.sum(targets == predictions))

    print("\n===== " + title.upper() + " =====")

    print(report_text)

    print("Evaluation metrics:")

    for name, value in metrics.items():

        print(f"{name}: {value:.6f}")

    return {
        "num_samples": int(len(targets)),
        "correct_predictions": correct,
        "incorrect_predictions": int(len(targets) - correct),
        "class_counts": {
            name: int(np.sum(targets == label))
            for label, name in enumerate(CLASS_NAMES)
        },
        "metrics": metrics,
    }


def evaluate_final_model():

    print("=" * 65)
    print("MEMBER 3 - FINAL TEST EVALUATION")
    print("=" * 65)

    if OUTPUT_DIRECTORY.exists():

        raise FileExistsError(
            "Existing final results will not be overwritten."
        )

    selection_hash = sha256_file(SELECTION_FILE)

    selection = load_frozen_selection()

    model_name = selection["selected_model"]

    checkpoint_path = (
        PROJECT_ROOT / selection["checkpoint_path"]
    )

    config_path = (
        PROJECT_ROOT / "results/experiments"
        / model_name / "training_config.json"
    )

    assert sha256_file(config_path) == (
        selection["training_config_sha256"]
    )

    config = json.loads(
        config_path.read_text(encoding="utf-8")
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    assert checkpoint["model_name"] == model_name

    assert checkpoint["epoch"] == selection["selected_epoch"]

    assert checkpoint["run_type"] == "full"

    assert checkpoint["training_config"] == config

    assert checkpoint["class_names"] == list(CLASS_NAMES)

    print("TEST 1 PASSED: Frozen model identity")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = get_experiment(
        model_name
    ).model_builder()

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    assert parameters == selection["trainable_parameters"]

    model = model.to(device)

    model.eval()

    original_state = {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }

    print("TEST 2 PASSED: Strict checkpoint restoration")

    loader = build_test_dataloader()

    dataset = loader.dataset

    assert len(dataset) == 7178

    assert len(loader) == 113

    print("TEST 3 PASSED: Original reserved test inventory")

    split_manifest = (
        PROJECT_ROOT / "data/_splits/split_manifest.csv"
    )

    assert sha256_file(split_manifest) == (
        selection["manifest_sha256"]["split_manifest.csv"]
    )

    development = pd.read_csv(split_manifest)

    development_pixels = set(
        development["pixel_sha256"]
    )

    nonoverlap_mask = np.array(
        [
            record["pixel_sha256"]
            not in development_pixels

            for record in dataset.records
        ],
        dtype=bool,
    )

    overlap_count = int((~nonoverlap_mask).sum())

    assert overlap_count == (
        dataset.overlap_audit[
            "test_images_with_development_pixel_overlap"
        ]
    )

    print("TEST 4 PASSED: Exact-content overlap identified")

    print("Model:", model_name)

    print("Selected epoch:", selection["selected_epoch"])

    print("Device:", device)

    print("Full test images:", len(dataset))

    print("Exact development overlap:", overlap_count)

    print("Exact non-overlap images:", int(nonoverlap_mask.sum()))

    all_targets = []
    all_predictions = []
    all_losses = []

    print("\n===== RUNNING FROZEN MODEL INFERENCE =====")

    with torch.inference_mode():

        for batch_index, (images, labels) in enumerate(
            loader,
            start=1,
        ):

            images = images.to(device)

            labels = labels.to(device)

            logits = model(images)

            assert logits.shape == (
                labels.shape[0],
                7,
            )

            assert torch.isfinite(logits).all()

            losses = F.cross_entropy(
                logits,
                labels,
                reduction="none",
            )

            predictions = logits.argmax(dim=1)

            all_targets.extend(
                labels.cpu().tolist()
            )

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_losses.extend(
                losses.cpu().tolist()
            )

            if batch_index % 20 == 0:

                print(
                    f"Processed {len(all_targets):,}/7,178"
                )

    targets = np.asarray(
        all_targets,
        dtype=np.int64,
    )

    predictions = np.asarray(
        all_predictions,
        dtype=np.int64,
    )

    losses = np.asarray(
        all_losses,
        dtype=np.float64,
    )

    assert len(targets) == len(predictions) == len(losses) == 7178

    assert np.isfinite(losses).all()

    assert targets.tolist() == [
        record["label"]
        for record in dataset.records
    ]

    print("TEST 5 PASSED: All test predictions verified")

    for name, value in model.state_dict().items():

        assert torch.equal(
            value.detach().cpu(),
            original_state[name],
        )

    assert sha256_file(SELECTION_FILE) == selection_hash

    assert load_frozen_selection() == selection

    print("TEST 6 PASSED: Model and frozen selection unchanged")

    full = save_partition_results(
        targets,
        predictions,
        losses,
        OUTPUT_DIRECTORY,
        "Full Original Test Dataset",
    )

    nonoverlap = save_partition_results(
        targets[nonoverlap_mask],
        predictions[nonoverlap_mask],
        losses[nonoverlap_mask],
        OUTPUT_DIRECTORY / "exact_nonoverlap",
        "Exact Development Non-Overlap Subset",
    )

    subset_hashes = Counter(
        record["pixel_sha256"]

        for record, keep in zip(
            dataset.records,
            nonoverlap_mask,
        )

        if keep
    )

    nonoverlap["internal_duplicate_pixel_groups"] = sum(
        count > 1
        for count in subset_hashes.values()
    )

    nonoverlap["internal_surplus_duplicate_images"] = (
        nonoverlap["num_samples"] - len(subset_hashes)
    )

    summary = {
        "model_name": model_name,
        "selected_epoch": selection["selected_epoch"],
        "selection_metric": "validation_macro_f1",
        "selection_metric_value": (
            selection["selection_metric_value"]
        ),
        "class_names": list(CLASS_NAMES),
        "trainable_parameters": parameters,
        "partition": "test",
        "num_samples": full["num_samples"],
        "correct_predictions": full["correct_predictions"],
        "incorrect_predictions": full["incorrect_predictions"],
        "metrics": full["metrics"],
        "validation_metrics": selection["validation_metrics"],
        "full_test": full,
        "exact_nonoverlap_test": nonoverlap,
        "overlap_audit": dataset.overlap_audit,
        "test_inventory_sha256": dataset.inventory_sha256,
        "checkpoint_sha256": selection["checkpoint_sha256"],
        "selection_record_sha256": selection_hash,
        "manifest_sha256": selection["manifest_sha256"],
        "device": str(device),
        "torch_version": str(torch.__version__),
        "test_dataset_used": True,
        "test_predictions_generated": len(targets),
        "test_evaluation_completed": True,
        "model_retrained": False,
        "model_parameters_changed": False,
        "model_selection_changed": False,
        "statistical_significance_established": False,
        "limitations": [
            "Original test data overlaps development content.",
            "The full original test results include those overlaps.",
            "The secondary subset excludes exact development pixel matches.",
            "Internal test duplicates are retained and reported.",
            "Near-duplicate and identity-level independence is not established.",
            "The test partition was used in an earlier separate project.",
        ],
    }

    save_json(
        OUTPUT_DIRECTORY / "evaluation_summary.json",
        summary,
    )

    save_json(
        OUTPUT_DIRECTORY / "overlap_audit.json",
        dataset.overlap_audit,
    )

    comparison_rows = []

    for metric, validation_value in (
        selection["validation_metrics"].items()
    ):

        comparison_rows.append({
            "metric": metric,
            "validation": validation_value,
            "full_test": full["metrics"][metric],
            "exact_nonoverlap_test": (
                nonoverlap["metrics"][metric]
            ),
            "full_test_difference_pp": (
                (full["metrics"][metric] - validation_value) * 100
                if metric != "loss"
                else None
            ),
            "nonoverlap_difference_pp": (
                (nonoverlap["metrics"][metric] - validation_value) * 100
                if metric != "loss"
                else None
            ),
        })

    pd.DataFrame(
        comparison_rows
    ).to_csv(
        OUTPUT_DIRECTORY / "validation_vs_test.csv",
        index=False,
        lineterminator="\n",
    )

    print("\nTEST 7 PASSED: Both test result sets saved")

    print("\n===== VALIDATION AND TEST COMPARISON =====")

    print(
        pd.DataFrame(
            comparison_rows
        ).to_string(index=False)
    )

    print("\n" + "=" * 65)
    print("FINAL TEST EVALUATION COMPLETED")
    print("=" * 65)

    print("Selected model:", model_name)

    print("Selected epoch:", selection["selected_epoch"])

    print("Full test samples:", full["num_samples"])

    print(
        "Full test accuracy:",
        f"{full['metrics']['accuracy'] * 100:.2f}%",
    )

    print(
        "Full test Macro F1:",
        full["metrics"]["macro_f1"],
    )

    print(
        "Exact non-overlap test samples:",
        nonoverlap["num_samples"],
    )

    print(
        "Exact non-overlap accuracy:",
        f"{nonoverlap['metrics']['accuracy'] * 100:.2f}%",
    )

    print(
        "Exact non-overlap Macro F1:",
        nonoverlap["metrics"]["macro_f1"],
    )

    print("Model retrained: NO")
    print("Model selection changed: NO")
    print("Output:", OUTPUT_DIRECTORY)
    print("=" * 65)

    return summary


if __name__ == "__main__":

    evaluate_final_model()
