"""Audit FER2013 development images and exclude exact duplicates."""

import hashlib
import json
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from PIL import Image
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_DIR = PROJECT_ROOT / "data" / "train"
AUDIT_DIR = PROJECT_ROOT / "data" / "_audit"
RESULTS_DIR = PROJECT_ROOT / "results" / "data_analysis"

CLASS_NAMES = (
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise",
)

CLASS_TO_IDX = {
    name: index
    for index, name in enumerate(CLASS_NAMES)
}

EXPECTED_COUNTS = {
    "angry": 3995,
    "disgust": 436,
    "fear": 4097,
    "happy": 7215,
    "neutral": 4965,
    "sad": 4830,
    "surprise": 3171,
}

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def scan_training_dataset():

    if not TRAIN_DIR.is_dir():
        raise FileNotFoundError(TRAIN_DIR)

    actual_classes = {
        path.name
        for path in TRAIN_DIR.iterdir()
        if path.is_dir()
    }

    if actual_classes != set(CLASS_NAMES):
        raise RuntimeError("Unexpected training class mapping.")

    paths = []

    for class_name in CLASS_NAMES:

        images = sorted(
            path
            for path in (TRAIN_DIR / class_name).iterdir()
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        )

        if len(images) != EXPECTED_COUNTS[class_name]:
            raise RuntimeError(
                f"Incorrect image count: {class_name}"
            )

        paths.extend(images)

    print("TEST 1 PASSED: Training dataset inventory")

    records = []

    for path in tqdm(paths, desc="Auditing images", unit="image"):

        raw = path.read_bytes()

        with Image.open(BytesIO(raw)) as image:

            image.load()

            if image.size != (48, 48):
                raise RuntimeError(
                    f"Unexpected dimensions: {path}"
                )

            if image.mode != "L":
                raise RuntimeError(
                    f"Unexpected image mode: {path}"
                )

            pixel_hash = sha256(image.tobytes())

        class_name = path.parent.name

        records.append({
            "image_path": path.relative_to(
                PROJECT_ROOT
            ).as_posix(),
            "class_name": class_name,
            "label": CLASS_TO_IDX[class_name],
            "file_sha256": sha256(raw),
            "pixel_sha256": pixel_hash,
        })

    inventory = pd.DataFrame(records)

    inventory = inventory.sort_values(
        ["label", "image_path"]
    ).reset_index(drop=True)

    if len(inventory) != 28709:
        raise RuntimeError("Unexpected dataset size.")

    if not inventory["image_path"].is_unique:
        raise RuntimeError("Duplicate image paths.")

    print("TEST 2 PASSED: All images valid")

    return inventory


def filter_duplicates(inventory):

    inventory = inventory.copy()

    inventory["status"] = "retained"

    label_counts = inventory.groupby(
        "pixel_sha256"
    )["label"].transform("nunique")

    conflict_mask = label_counts > 1

    inventory.loc[
        conflict_mask,
        "status"
    ] = "conflicting_label_excluded"

    duplicate_mask = inventory[
        "pixel_sha256"
    ].duplicated(keep="first")

    inventory.loc[
        ~conflict_mask & duplicate_mask,
        "status"
    ] = "duplicate_excluded"

    eligible = inventory.loc[
        inventory["status"] == "retained"
    ].copy().reset_index(drop=True)

    if not eligible["pixel_sha256"].is_unique:
        raise RuntimeError("Duplicate pixel content remains.")

    if not eligible["file_sha256"].is_unique:
        raise RuntimeError("Duplicate file content remains.")

    if set(eligible["class_name"]) != set(CLASS_NAMES):
        raise RuntimeError("One or more classes missing.")

    print("TEST 3 PASSED: Exact duplicates filtered")

    return inventory, eligible


def build_class_distribution(inventory):

    records = []

    for class_name in CLASS_NAMES:

        rows = inventory[
            inventory["class_name"] == class_name
        ]

        records.append({
            "class_name": class_name,
            "label": CLASS_TO_IDX[class_name],
            "original_images": len(rows),
            "conflicting_label_exclusions": int(
                (rows["status"] ==
                 "conflicting_label_excluded").sum()
            ),
            "duplicate_exclusions": int(
                (rows["status"] ==
                 "duplicate_excluded").sum()
            ),
            "eligible_images": int(
                (rows["status"] == "retained").sum()
            ),
        })

    return pd.DataFrame(records)


def save_distribution_graph(distribution):

    fig, ax = plt.subplots(figsize=(11, 6))

    positions = list(range(len(CLASS_NAMES)))

    ax.bar(
        [x - 0.2 for x in positions],
        distribution["original_images"],
        width=0.4,
        color="#94A3B8",
        label="Original training images",
    )

    ax.bar(
        [x + 0.2 for x in positions],
        distribution["eligible_images"],
        width=0.4,
        color="#2563EB",
        label="Eligible development images",
    )

    ax.set_xticks(positions)
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_ylabel("Number of images")
    ax.set_title("FER2013 Class Distribution Before and After Filtering")

    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / "class_distribution.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)


def main():

    print("=" * 65)
    print("FER2013 - DEVELOPMENT DATASET AUDIT")
    print("=" * 65)

    inventory = scan_training_dataset()

    inventory, eligible = filter_duplicates(inventory)

    distribution = build_class_distribution(inventory)

    file_counts = inventory["file_sha256"].value_counts()
    pixel_counts = inventory["pixel_sha256"].value_counts()

    conflicting = inventory[
        inventory["status"] == "conflicting_label_excluded"
    ]

    duplicate_exclusions = int(
        (inventory["status"] == "duplicate_excluded").sum()
    )

    if (
        len(eligible) +
        len(conflicting) +
        duplicate_exclusions
        != len(inventory)
    ):
        raise RuntimeError("Audit totals do not match.")

    summary = {
        "original_training_images": len(inventory),
        "valid_training_images": len(inventory),
        "invalid_images": 0,
        "unique_file_hashes": int(len(file_counts)),
        "unique_pixel_hashes": int(len(pixel_counts)),
        "duplicate_file_groups": int(
            (file_counts > 1).sum()
        ),
        "duplicate_pixel_groups": int(
            (pixel_counts > 1).sum()
        ),
        "surplus_duplicate_images": int(
            len(inventory) - len(pixel_counts)
        ),
        "conflicting_label_groups": int(
            conflicting["pixel_sha256"].nunique()
        ),
        "conflicting_label_exclusions": len(conflicting),
        "same_label_duplicate_exclusions": duplicate_exclusions,
        "eligible_development_images": len(eligible),
        "original_imbalance_ratio": float(
            distribution["original_images"].max()
            / distribution["original_images"].min()
        ),
        "eligible_imbalance_ratio": float(
            distribution["eligible_images"].max()
            / distribution["eligible_images"].min()
        ),
        "representative_selection": "lexicographically_first",
        "original_images_modified": False,
        "test_dataset_used": False,
        "dataset_split_performed": False,
    }

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    inventory.to_csv(
        AUDIT_DIR / "training_inventory.csv",
        index=False,
        lineterminator="\n",
    )

    eligible.to_csv(
        AUDIT_DIR / "development_candidates.csv",
        index=False,
        lineterminator="\n",
    )

    distribution.to_csv(
        RESULTS_DIR / "class_distribution.csv",
        index=False,
        lineterminator="\n",
    )

    with (RESULTS_DIR / "integrity_summary.json").open(
        "w",
        encoding="utf-8",
        newline="\n",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False,
        )

        file.write("\n")

    save_distribution_graph(distribution)

    print("TEST 4 PASSED: Audit files generated")

    print("\n===== CLASS DISTRIBUTION =====")
    print(distribution.to_string(index=False))

    print("\n===== AUDIT SUMMARY =====")
    print(json.dumps(summary, indent=4))

    print("\n" + "=" * 65)
    print("DATASET AUDIT COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print("Original images:", len(inventory))
    print("Conflicting-label exclusions:", len(conflicting))
    print("Same-label duplicate exclusions:", duplicate_exclusions)
    print("Eligible development images:", len(eligible))

    print("Original dataset files preserved.")
    print("Test image content not accessed.")
    print("No model training performed.")
    print("=" * 65)


if __name__ == "__main__":
    main()
