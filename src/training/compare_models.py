"""Audit and compare controlled FER2013 model experiments."""

import argparse
import hashlib
import json
import math
import re

from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from sklearn.metrics import classification_report

from src.data.dataset import CLASS_NAMES

from src.training.experiments import get_experiment

from src.training.metrics import calculate_metrics


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_MODELS = [
    "baseline",
    "deeper",
    "dropout",
]


def load_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def sha256_file(path):

    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_close(first, second, name):

    if not math.isclose(
        float(first),
        float(second),
        rel_tol=1e-5,
        abs_tol=1e-7,
    ):

        raise RuntimeError(
            f"Metric mismatch: {name}"
        )


def audit_model(model_name):

    root = (
        PROJECT_ROOT / "results"
        / "experiments" / model_name
    )

    config = load_json(
        root / "training_config.json"
    )

    summary = load_json(
        root / "training_summary.json"
    )

    evaluation = load_json(
        root / "evaluation" / "evaluation_summary.json"
    )

    history = pd.read_csv(
        root / "history.csv"
    )

    split_config = load_json(
        PROJECT_ROOT / "results"
        / "splits" / "split_config.json"
    )

    for record in (config, summary, evaluation):

        if record["model_name"] != model_name:

            raise RuntimeError("Model identity mismatch.")

        if record["run_type"] != "full":

            raise RuntimeError("Incomplete experimental run.")

        if record["test_dataset_used"]:

            raise RuntimeError("Unexpected test dataset access.")

    if evaluation["partition"] != "validation":

        raise RuntimeError("Unexpected evaluation partition.")

    expected_epochs = config["training"]["epochs"]

    if history["epoch"].tolist() != list(
        range(1, expected_epochs + 1)
    ):

        raise RuntimeError("Incomplete epoch history.")

    if summary["epochs_completed"] != expected_epochs:

        raise RuntimeError("Incorrect epoch count.")

    for record in (config, evaluation):

        if record["manifest_sha256"] != split_config["manifest_sha256"]:

            raise RuntimeError("Dataset fingerprint mismatch.")

        if record["class_names"] != list(CLASS_NAMES):

            raise RuntimeError("Class mapping mismatch.")

    if evaluation["num_samples"] != split_config["validation_images"]:

        raise RuntimeError("Incorrect validation sample count.")

    best_row = history.loc[
        history["validation_macro_f1"].idxmax()
    ]

    selected_epoch = int(best_row["epoch"])

    if not (
        selected_epoch
        == summary["best_epoch"]
        == evaluation["selected_epoch"]
    ):

        raise RuntimeError("Incorrect selected epoch.")

    verify_close(
        best_row["validation_macro_f1"],
        summary["best_validation_macro_f1"],
        "best_validation_macro_f1",
    )

    for metric, value in evaluation["metrics"].items():

        verify_close(
            value,
            best_row[f"validation_{metric}"],
            metric,
        )

        verify_close(
            value,
            summary["best_epoch_metrics"][
                f"validation_{metric}"
            ],
            metric,
        )

    print("History and configuration: VERIFIED")

    checkpoint_path = (
        PROJECT_ROOT / "checkpoints"
        / model_name / "best_model.pth"
    )

    checkpoint_hash = sha256_file(checkpoint_path)

    if not (
        checkpoint_hash
        == summary["checkpoint_sha256"]
        == evaluation["checkpoint_sha256"]
    ):

        raise RuntimeError("Checkpoint fingerprint mismatch.")

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if (
        checkpoint["model_name"] != model_name
        or checkpoint["run_type"] != "full"
        or checkpoint["epoch"] != selected_epoch
        or checkpoint["training_config"] != config
    ):

        raise RuntimeError("Incorrect checkpoint metadata.")

    for metric, value in evaluation["metrics"].items():

        verify_close(
            value,
            checkpoint["validation_metrics"][metric],
            metric,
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

    if not (
        parameters
        == config["trainable_parameters"]
        == evaluation["trainable_parameters"]
    ):

        raise RuntimeError("Parameter count mismatch.")

    print("Checkpoint identity and model state: VERIFIED")

    matrix_df = pd.read_csv(
        root / "evaluation" / "confusion_matrix.csv",
        index_col=0,
    )

    if (
        matrix_df.index.tolist() != list(CLASS_NAMES)
        or matrix_df.columns.tolist() != list(CLASS_NAMES)
    ):

        raise RuntimeError("Confusion matrix label mismatch.")

    matrix = matrix_df.to_numpy()

    if (
        matrix.shape != (7, 7)
        or (matrix < 0).any()
        or not np.equal(matrix, matrix.astype(int)).all()
    ):

        raise RuntimeError("Invalid confusion matrix.")

    matrix = matrix.astype(int)

    if matrix.sum() != evaluation["num_samples"]:

        raise RuntimeError("Confusion matrix total mismatch.")

    split_summary = pd.read_csv(
        PROJECT_ROOT / "results" / "splits"
        / "split_summary.csv"
    ).set_index("class_name")

    expected_support = split_summary.loc[
        list(CLASS_NAMES),
        "validation_images",
    ].to_numpy()

    if not np.array_equal(
        matrix.sum(axis=1),
        expected_support,
    ):

        raise RuntimeError("Incorrect class support.")

    labels = np.arange(7)

    actual = np.repeat(
        np.repeat(labels, 7),
        matrix.ravel(),
    )

    predicted = np.repeat(
        np.tile(labels, 7),
        matrix.ravel(),
    )

    reconstructed = calculate_metrics(
        actual,
        predicted,
    )

    for metric, value in reconstructed.items():

        verify_close(
            value,
            evaluation["metrics"][metric],
            metric,
        )

    report = classification_report(
        actual,
        predicted,
        labels=list(range(7)),
        target_names=list(CLASS_NAMES),
        zero_division=0,
        output_dict=True,
    )

    report_csv = pd.read_csv(
        root / "evaluation"
        / "classification_report.csv"
    ).set_index("class_name")

    class_rows = []

    for name in CLASS_NAMES:

        for metric in (
            "precision",
            "recall",
            "f1-score",
            "support",
        ):

            verify_close(
                report[name][metric],
                report_csv.loc[name, metric],
                f"{name}_{metric}",
            )

        class_rows.append({
            "model": model_name,
            "class_name": name,
            **report[name],
        })

    print("Confusion matrix and class metrics: VERIFIED")

    row = {
        "model": model_name,
        "selected_epoch": selected_epoch,
        "epochs_completed": expected_epochs,
        **evaluation["metrics"],
        "trainable_parameters": parameters,
        "training_seconds": summary["total_training_seconds"],
        "peak_gpu_memory_mib": summary["peak_gpu_memory_mib"],
        "checkpoint_sha256": checkpoint_hash,
    }

    return row, class_rows, history, config


def save_bar_chart(
    frame,
    metric,
    title,
    output_path,
):

    fig, ax = plt.subplots(figsize=(9, 5))

    values = frame[metric] * 100

    bars = ax.bar(
        frame["model"],
        values,
        color="#2563EB",
    )

    ax.bar_label(
        bars,
        labels=[
            f"{value:.2f}%"
            for value in values
        ],
        padding=4,
    )

    ax.set_ylim(0, 100)

    ax.set_ylabel("Percentage")

    ax.set_title(title)

    ax.grid(axis="y", alpha=0.2)

    ax.set_axisbelow(True)

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)


def save_history_chart(
    histories,
    metric,
    title,
    ylabel,
    output_path,
):

    fig, ax = plt.subplots(figsize=(10, 5))

    for model_name, history in histories.items():

        ax.plot(
            history["epoch"],
            history[f"validation_{metric}"],
            label=model_name,
            linewidth=1.8,
        )

    ax.set_xlabel("Epoch")

    ax.set_ylabel(ylabel)

    ax.set_title(title)

    ax.legend()

    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)


def save_per_class_chart(frame, models, output_path):

    fig, ax = plt.subplots(figsize=(11, 6))

    positions = np.arange(len(CLASS_NAMES))

    width = 0.8 / len(models)

    for index, model_name in enumerate(models):

        selected = frame[
            frame["model"] == model_name
        ].set_index("class_name")

        values = selected.loc[
            list(CLASS_NAMES),
            "f1-score",
        ]

        offset = (
            index - (len(models) - 1) / 2
        ) * width

        ax.bar(
            positions + offset,
            values,
            width=width,
            label=model_name,
        )

    ax.set_xticks(positions)

    ax.set_xticklabels(CLASS_NAMES)

    ax.set_ylabel("F1 Score")

    ax.set_ylim(0, 1)

    ax.set_title("Per-Class Validation F1 Comparison")

    ax.legend()

    ax.grid(axis="y", alpha=0.2)

    ax.set_axisbelow(True)

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)


def compare_models(models, output_name="member2"):

    if not re.fullmatch(
        r"[A-Za-z0-9_-]+",
        output_name,
    ):

        raise ValueError("Invalid comparison directory name.")

    if (
        not models
        or len(models) != len(set(models))
        or "baseline" not in models
    ):

        raise ValueError("Invalid experiment list.")

    output = (
        PROJECT_ROOT / "results"
        / "comparison" / output_name
    )

    if output.exists():

        raise FileExistsError(
            "Comparison already exists."
        )

    rows = []

    class_rows = []

    histories = {}

    configs = {}

    print("=" * 65)
    print("FER2013 - CONSOLIDATED EXPERIMENT AUDIT")
    print("=" * 65)

    for model_name in models:

        print("\nAUDITING:", model_name.upper())

        row, classes, history, config = audit_model(
            model_name
        )

        rows.append(row)

        class_rows.extend(classes)

        histories[model_name] = history

        configs[model_name] = config

        print(model_name.upper(), ": ALL CHECKS PASSED")

    reference = configs["baseline"]

    shared_fields = (
        "training",
        "optimizer",
        "scheduler",
        "class_names",
        "preprocessing",
        "validation_loss",
        "manifest_sha256",
        "training_samples",
        "validation_samples",
    )

    for name, config in configs.items():

        for field in shared_fields:

            if config[field] != reference[field]:

                raise RuntimeError(
                    f"Experimental condition mismatch: "
                    f"{name}/{field}"
                )

    print("\nShared experimental conditions: VERIFIED")

    frame = pd.DataFrame(rows)

    baseline = frame.loc[
        frame["model"] == "baseline"
    ].iloc[0]

    frame["accuracy_difference_pp"] = (
        frame["accuracy"] - baseline["accuracy"]
    ) * 100

    frame["macro_f1_difference_pp"] = (
        frame["macro_f1"] - baseline["macro_f1"]
    ) * 100

    frame["rank"] = frame["macro_f1"].rank(
        method="first",
        ascending=False,
    ).astype(int)

    class_frame = pd.DataFrame(class_rows)

    highest_f1 = frame.loc[
        frame["macro_f1"].idxmax()
    ]

    highest_accuracy = frame.loc[
        frame["accuracy"].idxmax()
    ]

    summary = {
        "models_verified": models,
        "epochs_per_model": reference["training"]["epochs"],
        "total_completed_epochs": int(
            frame["epochs_completed"].sum()
        ),
        "training_samples": reference["training_samples"],
        "validation_samples": reference["validation_samples"],
        "selection_metric": "validation_macro_f1",
        "current_highest_macro_f1_model": highest_f1["model"],
        "current_highest_macro_f1": float(highest_f1["macro_f1"]),
        "current_highest_accuracy_model": highest_accuracy["model"],
        "manifest_sha256": reference["manifest_sha256"],
        "checkpoint_sha256": {
            row["model"]: row["checkpoint_sha256"]
            for row in rows
        },
        "final_model_selected": False,
        "statistical_significance_established": False,
        "model_inference_performed": False,
        "test_dataset_used": False,
    }

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with TemporaryDirectory(
        prefix="comparison_",
        dir=output.parent,
    ) as temp:

        staging = Path(temp) / output_name

        staging.mkdir()

        frame.to_csv(
            staging / "model_comparison.csv",
            index=False,
            lineterminator="\n",
        )

        class_frame.to_csv(
            staging / "per_class_comparison.csv",
            index=False,
            lineterminator="\n",
        )

        save_bar_chart(
            frame,
            "accuracy",
            "Validation Accuracy Comparison",
            staging / "validation_accuracy_comparison.png",
        )

        save_bar_chart(
            frame,
            "macro_f1",
            "Validation Macro F1 Comparison",
            staging / "validation_macro_f1_comparison.png",
        )

        save_history_chart(
            histories,
            "macro_f1",
            "Validation Macro F1 Across Epochs",
            "Macro F1",
            staging / "macro_f1_epoch_comparison.png",
        )

        save_history_chart(
            histories,
            "loss",
            "Validation Loss Across Epochs",
            "Cross-entropy loss",
            staging / "validation_loss_comparison.png",
        )

        save_per_class_chart(
            class_frame,
            models,
            staging / "per_class_f1_comparison.png",
        )

        (staging / "comparison_summary.json").write_text(
            json.dumps(
                summary,
                indent=4,
                allow_nan=False,
            ) + "\n",
            encoding="utf-8",
            newline="\n",
        )

        staging.rename(output)

    print("\n===== FINAL MODEL COMPARISON =====")

    print(
        frame[
            [
                "rank",
                "model",
                "selected_epoch",
                "accuracy",
                "macro_f1",
                "macro_f1_difference_pp",
            ]
        ].sort_values("rank").to_string(index=False)
    )

    print("\n" + "=" * 65)
    print("ALL EXPERIMENT AUDITS PASSED")
    print("=" * 65)

    print("Models verified:", len(models))

    print(
        "Total completed epochs:",
        summary["total_completed_epochs"],
    )

    print(
        "Current leading model:",
        summary["current_highest_macro_f1_model"],
    )

    print("Comparison directory:", output)

    print("Final model selection: PENDING")

    print("Model retraining performed: NO")

    print("Model inference performed: NO")

    print("Test dataset accessed: NO")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
    )

    parser.add_argument(
        "--output-name",
        default="member2",
    )

    args = parser.parse_args()

    compare_models(
        args.models,
        args.output_name,
    )


if __name__ == "__main__":

    main()
