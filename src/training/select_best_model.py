"""Freeze the final FER2013 model using validation Macro F1."""

import json
from pathlib import Path

import pandas as pd

from src.training.compare_models import (
    audit_model,
    sha256_file,
    verify_close,
)

from src.data.preprocessing import preprocessing_config


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_ORDER = (
    "baseline",
    "deeper",
    "dropout",
    "augmentation",
    "class_weighted",
    "combined",
)

COMPARISON_DIRECTORY = (
    PROJECT_ROOT / "results/comparison/final"
)

SELECTION_FILE = (
    PROJECT_ROOT / "results/selection/final_model.json"
)


def load_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def select_best_model():
    """Audit all candidates and freeze the validation-selected model."""

    print("=" * 65)
    print("MEMBER 3 - FINAL MODEL SELECTION")
    print("=" * 65)

    summary_path = (
        COMPARISON_DIRECTORY / "comparison_summary.json"
    )

    comparison_path = (
        COMPARISON_DIRECTORY / "model_comparison.csv"
    )

    summary = load_json(summary_path)

    comparison = pd.read_csv(comparison_path)

    split = load_json(
        PROJECT_ROOT / "results/splits/split_config.json"
    )

    assert summary["models_verified"] == list(MODEL_ORDER)

    assert summary["selection_metric"] == "validation_macro_f1"

    assert summary["epochs_per_model"] == 40

    assert summary["total_completed_epochs"] == 240

    assert summary["test_dataset_used"] is False

    assert summary["manifest_sha256"] == split["manifest_sha256"]

    assert comparison["model"].is_unique

    assert set(comparison["model"]) == set(MODEL_ORDER)

    print("TEST 1 PASSED: Original selection protocol")

    for filename, expected in split["manifest_sha256"].items():

        path = (
            PROJECT_ROOT / "data/_splits" / filename
        )

        assert sha256_file(path) == expected

    print("TEST 2 PASSED: Original dataset manifest integrity")

    rows = []

    configurations = {}

    for name in MODEL_ORDER:

        print(f"\nAUDITING: {name.upper()}")

        row, _, _, config = audit_model(name)

        recorded = comparison.loc[
            comparison["model"] == name
        ].iloc[0]

        assert row["epochs_completed"] == 40

        assert (
            row["checkpoint_sha256"]
            == recorded["checkpoint_sha256"]
            == summary["checkpoint_sha256"][name]
        )

        assert row["selected_epoch"] == int(
            recorded["selected_epoch"]
        )

        for metric in (
            "accuracy",
            "macro_f1",
            "loss",
            "macro_precision",
            "macro_recall",
            "weighted_f1",
        ):

            verify_close(
                row[metric],
                recorded[metric],
                f"{name}/{metric}",
            )

        rows.append(row)

        configurations[name] = config

    print("\nTEST 3 PASSED: All six candidate models")

    reference = configurations["baseline"]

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

    for name, config in configurations.items():

        for field in shared_fields:

            assert config[field] == reference[field], (
                f"Controlled condition mismatch: {name}/{field}"
            )

    print("TEST 4 PASSED: Shared experimental conditions")

    # Python sorting is stable: ties retain the declared model order.

    ranking = sorted(
        rows,
        key=lambda row: row["macro_f1"],
        reverse=True,
    )

    winner = ranking[0]

    model_name = winner["model"]

    print("\n===== VALIDATION RANKING =====")

    for rank, row in enumerate(ranking, start=1):

        print(
            f"{rank}. {row['model']:16} "
            f"Macro F1: {row['macro_f1']:.12f}"
        )

        recorded_rank = int(
            comparison.loc[
                comparison["model"] == row["model"],
                "rank",
            ].iloc[0]
        )

        assert recorded_rank == rank

    assert (
        model_name
        == summary["current_highest_macro_f1_model"]
    )

    verify_close(
        winner["macro_f1"],
        summary["current_highest_macro_f1"],
        "selected_macro_f1",
    )

    print("TEST 5 PASSED: Validation-only selection")

    checkpoint_relative = (
        f"checkpoints/{model_name}/best_model.pth"
    )

    checkpoint = PROJECT_ROOT / checkpoint_relative

    assert sha256_file(checkpoint) == (
        winner["checkpoint_sha256"]
    )

    config = configurations[model_name]

    assert config["preprocessing"] == preprocessing_config()

    selection = {
        "schema_version": 1,
        "selected_model": model_name,
        "selected_epoch": winner["selected_epoch"],
        "selection_metric": "validation_macro_f1",
        "selection_metric_value": winner["macro_f1"],
        "tie_break": "earlier_model_in_declared_order",
        "candidate_models": list(MODEL_ORDER),
        "checkpoint_path": checkpoint_relative,
        "checkpoint_sha256": winner["checkpoint_sha256"],
        "trainable_parameters": winner["trainable_parameters"],
        "class_names": config["class_names"],
        "inference_preprocessing": config["preprocessing"],
        "training_augmentation": config.get(
            "training_augmentation"
        ),
        "class_weighting": config.get(
            "class_weighting"
        ),
        "validation_metrics": {
            metric: winner[metric]
            for metric in (
                "loss",
                "accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
                "weighted_f1",
            )
        },
        "training_samples": split["training_images"],
        "validation_samples": split["validation_images"],
        "reserved_test_samples": 7178,
        "manifest_sha256": split["manifest_sha256"],
        "comparison_summary_sha256": sha256_file(
            summary_path
        ),
        "model_comparison_sha256": sha256_file(
            comparison_path
        ),
        "training_config_sha256": sha256_file(
            PROJECT_ROOT
            / "results/experiments"
            / model_name
            / "training_config.json"
        ),
        "final_model_selected": True,
        "selection_frozen": True,
        "test_dataset_used_for_selection": False,
        "statistical_significance_established": False,
    }

    content = (
        json.dumps(
            selection,
            indent=4,
            allow_nan=False,
        ) + "\n"
    ).encode("utf-8")

    SELECTION_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if SELECTION_FILE.exists():

        assert SELECTION_FILE.read_bytes() == content, (
            "Frozen model selection cannot be overwritten."
        )

    else:

        with SELECTION_FILE.open("xb") as file:

            file.write(content)

    assert load_json(SELECTION_FILE) == selection

    print("TEST 6 PASSED: Frozen selection record saved")

    print("\n" + "=" * 65)
    print("FINAL MODEL SELECTION COMPLETED")
    print("=" * 65)

    print("Selected model:", model_name)

    print("Selected epoch:", winner["selected_epoch"])

    print(
        "Validation accuracy:",
        f"{winner['accuracy'] * 100:.2f}%",
    )

    print("Validation Macro F1:", winner["macro_f1"])

    print("Checkpoint SHA-256:", winner["checkpoint_sha256"])

    print("Selection record SHA-256:", sha256_file(SELECTION_FILE))

    print("Selection frozen: YES")

    print("Held-out test dataset used: NO")

    print("Model retraining performed: NO")

    print("Output:", SELECTION_FILE)

    print("=" * 65)

    return selection


if __name__ == "__main__":

    select_best_model()
