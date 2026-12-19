"""Create reproducible, stratified FER2013 development partitions."""

import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.data_analysis import CLASS_NAMES, CLASS_TO_IDX


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CANDIDATES_FILE = (
    PROJECT_ROOT / "data" / "_audit" / "development_candidates.csv"
)

AUDIT_SUMMARY = (
    PROJECT_ROOT / "results" / "data_analysis" / "integrity_summary.json"
)

MANIFEST_DIR = PROJECT_ROOT / "data" / "_splits"
RESULTS_DIR = PROJECT_ROOT / "results" / "splits"

RANDOM_SEED = 42
VALIDATION_RATIO = 0.20

EXPECTED_DEVELOPMENT_IMAGES = 27434
EXPECTED_TRAIN_IMAGES = 21947
EXPECTED_VALIDATION_IMAGES = 5487

MANIFEST_COLUMNS = [
    "image_path",
    "class_name",
    "label",
    "file_sha256",
    "pixel_sha256",
]


def file_sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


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


def load_candidates():

    if not CANDIDATES_FILE.is_file():
        raise FileNotFoundError(CANDIDATES_FILE)

    summary = json.loads(
        AUDIT_SUMMARY.read_text(encoding="utf-8")
    )

    candidates = pd.read_csv(
        CANDIDATES_FILE,
        dtype={
            "file_sha256": str,
            "pixel_sha256": str,
        },
    )

    if not set(MANIFEST_COLUMNS).issubset(candidates.columns):
        raise RuntimeError("Missing manifest columns.")

    if len(candidates) != EXPECTED_DEVELOPMENT_IMAGES:
        raise RuntimeError("Unexpected development dataset size.")

    if len(candidates) != summary["eligible_development_images"]:
        raise RuntimeError("Audit summary mismatch.")

    if candidates["image_path"].duplicated().any():
        raise RuntimeError("Duplicate image paths.")

    if candidates["pixel_sha256"].duplicated().any():
        raise RuntimeError("Duplicate pixel content.")

    if candidates["file_sha256"].duplicated().any():
        raise RuntimeError("Duplicate file content.")

    if not candidates["status"].eq("retained").all():
        raise RuntimeError("Excluded images found.")

    if set(candidates["class_name"]) != set(CLASS_NAMES):
        raise RuntimeError("Class mapping mismatch.")

    for row in candidates.itertuples(index=False):

        relative = Path(row.image_path)

        if (
            relative.is_absolute()
            or ".." in relative.parts
            or len(relative.parts) != 4
            or relative.parts[:3] != (
                "data", "train", row.class_name
            )
        ):
            raise RuntimeError(
                f"Invalid development path: {row.image_path}"
            )

        if row.label != CLASS_TO_IDX[row.class_name]:
            raise RuntimeError("Incorrect class label.")

        if not (PROJECT_ROOT / relative).is_file():
            raise FileNotFoundError(row.image_path)

    return candidates[MANIFEST_COLUMNS].sort_values(
        ["label", "image_path"]
    ).reset_index(drop=True)


def create_split(candidates):

    train, validation = train_test_split(
        candidates,
        test_size=VALIDATION_RATIO,
        random_state=RANDOM_SEED,
        stratify=candidates["label"],
        shuffle=True,
    )

    train = train.sort_values(
        ["label", "image_path"]
    ).reset_index(drop=True)

    validation = validation.sort_values(
        ["label", "image_path"]
    ).reset_index(drop=True)

    train["partition"] = "train"
    validation["partition"] = "validation"

    return train, validation


def verify_split(candidates, train, validation):

    if len(train) != EXPECTED_TRAIN_IMAGES:
        raise RuntimeError("Incorrect training size.")

    if len(validation) != EXPECTED_VALIDATION_IMAGES:
        raise RuntimeError("Incorrect validation size.")

    print("TEST 2 PASSED: Partition sizes")

    for column in (
        "image_path",
        "file_sha256",
        "pixel_sha256",
    ):

        overlap = set(train[column]) & set(validation[column])

        if overlap:
            raise RuntimeError(
                f"Partition overlap detected: {column}"
            )

        if set(train[column]) | set(validation[column]) != set(
            candidates[column]
        ):
            raise RuntimeError(
                f"Incomplete dataset coverage: {column}"
            )

    print("TEST 3 PASSED: No path or exact-content overlap")

    if len(train) + len(validation) != len(candidates):
        raise RuntimeError("Incomplete dataset coverage.")

    print("TEST 4 PASSED: All eligible images assigned")

    for partition in (train, validation):

        if set(partition["class_name"]) != set(CLASS_NAMES):
            raise RuntimeError("Missing class in partition.")

    print("TEST 5 PASSED: All seven classes preserved")

    second_train, second_validation = create_split(candidates)

    pd.testing.assert_frame_equal(train, second_train)

    pd.testing.assert_frame_equal(
        validation,
        second_validation,
    )

    print("TEST 6 PASSED: Fixed-seed reproducibility")


def build_summary(candidates, train, validation):

    records = []

    for name in CLASS_NAMES:

        total = int(
            candidates["class_name"].eq(name).sum()
        )

        training = int(
            train["class_name"].eq(name).sum()
        )

        validating = int(
            validation["class_name"].eq(name).sum()
        )

        if training + validating != total:
            raise RuntimeError("Class distribution mismatch.")

        records.append({
            "class_name": name,
            "label": CLASS_TO_IDX[name],
            "training_images": training,
            "validation_images": validating,
            "total_images": total,
        })

    return pd.DataFrame(records)


def main():

    print("=" * 65)
    print("FER2013 - STRATIFIED DATASET PARTITIONING")
    print("=" * 65)

    original_audit_hash = file_sha256(CANDIDATES_FILE)

    candidates = load_candidates()

    print("Eligible development images:", len(candidates))
    print("TEST 1 PASSED: Audited development dataset")

    train, validation = create_split(candidates)

    verify_split(candidates, train, validation)

    summary = build_summary(
        candidates,
        train,
        validation,
    )

    MANIFEST_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifests = {
        "train_manifest.csv": train,
        "validation_manifest.csv": validation,
        "split_manifest.csv": pd.concat(
            [train, validation],
            ignore_index=True,
        ),
    }

    fingerprints = {}

    for filename, dataframe in manifests.items():

        path = MANIFEST_DIR / filename

        content = dataframe.to_csv(
            index=False,
            lineterminator="\n",
        ).encode("utf-8")

        if path.exists() and path.read_bytes() != content:
            raise RuntimeError(
                f"Existing manifest differs: {filename}"
            )

        path.write_bytes(content)

        fingerprints[filename] = file_sha256(path)

        print(f"Saved: {filename}")

    summary.to_csv(
        RESULTS_DIR / "split_summary.csv",
        index=False,
        lineterminator="\n",
    )

    class_mapping = pd.DataFrame([
        {"class_name": name, "label": index}
        for name, index in CLASS_TO_IDX.items()
    ])

    class_mapping.to_csv(
        RESULTS_DIR / "class_mapping.csv",
        index=False,
        lineterminator="\n",
    )

    config = {
        "random_seed": RANDOM_SEED,
        "validation_ratio": VALIDATION_RATIO,
        "stratified": True,
        "eligible_development_images": len(candidates),
        "training_images": len(train),
        "validation_images": len(validation),
        "image_path_overlap": 0,
        "pixel_hash_overlap": 0,
        "file_hash_overlap": 0,
        "candidate_manifest_sha256": original_audit_hash,
        "manifest_directory": "data/_splits",
        "manifest_sha256": fingerprints,
        "class_mapping": CLASS_TO_IDX,
        "test_dataset_used": False,
    }

    save_json(
        RESULTS_DIR / "split_config.json",
        config,
    )

    if file_sha256(CANDIDATES_FILE) != original_audit_hash:
        raise RuntimeError("Original audit manifest changed.")

    print("TEST 7 PASSED: Audit manifest integrity")

    print("\n===== CLASS DISTRIBUTION =====")
    print(summary.to_string(index=False))

    print("\n===== MANIFEST SHA-256 =====")

    for name, fingerprint in fingerprints.items():
        print(name)
        print(fingerprint)

    print("\n" + "=" * 65)
    print("DATASET PARTITIONING COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print("Training images:", len(train))
    print("Validation images:", len(validation))
    print("Random seed:", RANDOM_SEED)
    print("Exact duplicate overlap: 0")
    print("Test dataset accessed: NO")
    print("Original images modified: NO")
    print("Model training performed: NO")
    print("=" * 65)


if __name__ == "__main__":
    main()
