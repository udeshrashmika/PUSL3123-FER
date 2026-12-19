"""Read-only reserved FER2013 test dataset for final evaluation."""

import hashlib
import json

from collections import Counter
from io import BytesIO
from pathlib import Path

import pandas as pd
import torch

from PIL import Image
from torch.utils.data import Dataset, DataLoader

from src.data.data_analysis import CLASS_NAMES, CLASS_TO_IDX

from src.data.preprocessing import (
    build_preprocessing,
    preprocessing_config,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

EXPECTED_TEST_COUNTS = {
    "angry": 958,
    "disgust": 111,
    "fear": 1024,
    "happy": 1774,
    "neutral": 1233,
    "sad": 1247,
    "surprise": 831,
}

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def load_frozen_selection(project_root=PROJECT_ROOT):

    root = Path(project_root).resolve()

    selection_path = (
        root / "results/selection/final_model.json"
    )

    selection = json.loads(
        selection_path.read_text(encoding="utf-8")
    )

    if (
        selection["final_model_selected"] is not True
        or selection["selection_frozen"] is not True
        or selection["test_dataset_used_for_selection"] is not False
    ):

        raise RuntimeError("Final model selection must be frozen.")

    if selection["class_names"] != list(CLASS_NAMES):
        raise RuntimeError("Class mapping mismatch.")

    if selection["inference_preprocessing"] != preprocessing_config():
        raise RuntimeError("Preprocessing configuration mismatch.")

    if selection["reserved_test_samples"] != 7178:
        raise RuntimeError("Incorrect reserved test size.")

    checkpoint_relative = (
        f"checkpoints/{selection['selected_model']}/best_model.pth"
    )

    if selection["checkpoint_path"] != checkpoint_relative:
        raise RuntimeError("Invalid selected checkpoint path.")

    checkpoint = root / checkpoint_relative

    if sha256(checkpoint.read_bytes()) != selection["checkpoint_sha256"]:
        raise RuntimeError("Selected checkpoint fingerprint mismatch.")

    protected = {
        "results/comparison/final/comparison_summary.json":
            selection["comparison_summary_sha256"],
        "results/comparison/final/model_comparison.csv":
            selection["model_comparison_sha256"],
    }

    for filename, expected in protected.items():

        if sha256((root / filename).read_bytes()) != expected:
            raise RuntimeError(f"Frozen record changed: {filename}")

    return selection


class FERTestDataset(Dataset):

    def __init__(self, project_root=PROJECT_ROOT):

        self.project_root = Path(project_root).resolve()

        self.selection = load_frozen_selection(
            self.project_root
        )

        self.class_names = CLASS_NAMES
        self.class_to_idx = CLASS_TO_IDX.copy()

        self.transform = build_preprocessing()

        self.records = []

        self.class_counts = {}

        test_root = self.project_root / "data/test"

        if not test_root.is_dir():
            raise FileNotFoundError(test_root)

        directories = {
            path.name
            for path in test_root.iterdir()
            if path.is_dir()
        }

        if directories != set(CLASS_NAMES):
            raise RuntimeError("Unexpected test class directories.")

        for class_name in CLASS_NAMES:

            paths = sorted(
                path
                for path in (test_root / class_name).iterdir()
                if path.is_file()
                and path.suffix.lower() in IMAGE_EXTENSIONS
            )

            if len(paths) != EXPECTED_TEST_COUNTS[class_name]:

                raise RuntimeError(
                    f"Invalid test count: {class_name}"
                )

            self.class_counts[class_name] = len(paths)

            for path in paths:

                raw = path.read_bytes()

                with Image.open(BytesIO(raw)) as image:

                    image.load()

                    if image.size != (48, 48) or image.mode != "L":

                        raise RuntimeError(
                            f"Unexpected image format: {path}"
                        )

                    pixel_hash = sha256(image.tobytes())

                self.records.append({
                    "image_path": path.relative_to(
                        self.project_root
                    ).as_posix(),
                    "class_name": class_name,
                    "label": self.class_to_idx[class_name],
                    "file_sha256": sha256(raw),
                    "pixel_sha256": pixel_hash,
                })

        if len(self.records) != 7178:
            raise RuntimeError("Invalid test dataset size.")

        self.inventory_sha256 = sha256(
            json.dumps(
                self.records,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        )

        self.overlap_audit = self.audit_development_overlap()

    def audit_development_overlap(self):

        manifests = {}

        for filename, expected in (
            self.selection["manifest_sha256"].items()
        ):

            path = (
                self.project_root / "data/_splits" / filename
            )

            raw = path.read_bytes()

            if sha256(raw) != expected:

                raise RuntimeError(
                    f"Development manifest changed: {filename}"
                )

            manifests[filename] = pd.read_csv(
                BytesIO(raw)
            )

        train = manifests["train_manifest.csv"]
        validation = manifests["validation_manifest.csv"]

        dev = manifests["split_manifest.csv"]

        development_paths = set(dev["image_path"])

        development_files = set(dev["file_sha256"])

        development_pixels = set(dev["pixel_sha256"])

        train_pixels = set(train["pixel_sha256"])

        validation_pixels = set(validation["pixel_sha256"])

        test_pixels = Counter(
            row["pixel_sha256"]
            for row in self.records
        )

        path_overlap = sum(
            row["image_path"] in development_paths
            for row in self.records
        )

        if path_overlap != 0:
            raise RuntimeError("Development/test path overlap.")

        return {
            "test_images": len(self.records),
            "development_test_path_overlap": path_overlap,
            "test_images_with_development_file_overlap": sum(
                row["file_sha256"] in development_files
                for row in self.records
            ),
            "test_images_with_development_pixel_overlap": sum(
                row["pixel_sha256"] in development_pixels
                for row in self.records
            ),
            "test_images_with_training_pixel_overlap": sum(
                row["pixel_sha256"] in train_pixels
                for row in self.records
            ),
            "test_images_with_validation_pixel_overlap": sum(
                row["pixel_sha256"] in validation_pixels
                for row in self.records
            ),
            "test_duplicate_pixel_groups": sum(
                count > 1
                for count in test_pixels.values()
            ),
            "test_surplus_duplicate_images": (
                len(self.records) - len(test_pixels)
            ),
            "test_images_excluded": 0,
        }

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):

        record = self.records[index]

        path = self.project_root / record["image_path"]

        raw = path.read_bytes()

        if sha256(raw) != record["file_sha256"]:

            raise RuntimeError(
                f"Test image changed: {path}"
            )

        with Image.open(BytesIO(raw)) as image:

            image.load()

            tensor = self.transform(image)

        return tensor, record["label"]


def build_test_dataloader(
    batch_size=64,
    project_root=PROJECT_ROOT,
):

    dataset = FERTestDataset(
        project_root=project_root
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
