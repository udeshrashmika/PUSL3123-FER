"""Verified FER2013 development datasets and DataLoaders."""

import hashlib
import json
import random

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from PIL import Image
from torch.utils.data import Dataset, DataLoader

from src.data.data_analysis import CLASS_NAMES, CLASS_TO_IDX
from src.data.preprocessing import build_preprocessing


PROJECT_ROOT = Path(__file__).resolve().parents[2]

BATCH_SIZE = 64
RANDOM_SEED = 42
NUM_WORKERS = 0
NUM_CLASSES = len(CLASS_NAMES)


class FERDataset(Dataset):

    def __init__(
        self,
        partition,
        transform=None,
        project_root=PROJECT_ROOT,
    ):

        if partition not in ("train", "validation"):
            raise ValueError("Unsupported development partition.")

        if partition == "validation" and transform is not None:
            raise ValueError("Validation preprocessing must remain fixed.")

        self.partition = partition
        self.project_root = Path(project_root).resolve()

        self.transform = (
            transform if transform is not None
            else build_preprocessing()
        )

        self.class_names = CLASS_NAMES
        self.class_to_idx = CLASS_TO_IDX.copy()

        config_path = (
            self.project_root / "results" / "splits"
            / "split_config.json"
        )

        self.config = json.loads(
            config_path.read_text(encoding="utf-8")
        )

        if self.config["class_mapping"] != CLASS_TO_IDX:
            raise RuntimeError("Class mapping mismatch.")

        filename = (
            "train_manifest.csv"
            if partition == "train"
            else "validation_manifest.csv"
        )

        manifest = (
            self.project_root / "data" / "_splits" / filename
        )

        self.manifest_sha256 = hashlib.sha256(
            manifest.read_bytes()
        ).hexdigest()

        if self.manifest_sha256 != self.config["manifest_sha256"][filename]:
            raise RuntimeError("Manifest fingerprint mismatch.")

        self.records = pd.read_csv(manifest)

        size_key = (
            "training_images" if partition == "train"
            else "validation_images"
        )

        if len(self.records) != self.config[size_key]:
            raise RuntimeError("Dataset size mismatch.")

        if not self.records["partition"].eq(partition).all():
            raise RuntimeError("Incorrect partition.")

        for column in ("image_path", "file_sha256", "pixel_sha256"):

            if not self.records[column].is_unique:
                raise RuntimeError(f"Duplicate manifest field: {column}")

        self.paths = []
        self.targets = []

        for row in self.records.itertuples(index=False):

            relative = Path(row.image_path)

            if (
                relative.is_absolute()
                or ".." in relative.parts
                or len(relative.parts) != 4
                or relative.parts[:3] != ("data", "train", row.class_name)
            ):
                raise RuntimeError("Invalid development image path.")

            if row.label != CLASS_TO_IDX[row.class_name]:
                raise RuntimeError("Invalid class label.")

            self.paths.append(self.project_root / relative)
            self.targets.append(int(row.label))

    def __len__(self):

        return len(self.paths)

    def __getitem__(self, index):

        with Image.open(self.paths[index]) as image:

            image.load()

            if image.size != (48, 48) or image.mode != "L":
                raise RuntimeError("Unexpected image format.")

            tensor = self.transform(image)

        return tensor, self.targets[index]


def seed_worker(worker_id):

    seed = torch.initial_seed() % (2**32)

    random.seed(seed)
    np.random.seed(seed)


def build_dataloaders(
    batch_size=BATCH_SIZE,
    seed=RANDOM_SEED,
    num_workers=NUM_WORKERS,
    train_transform=None,
    pin_memory=None,
    project_root=PROJECT_ROOT,
):

    train_dataset = FERDataset(
        "train",
        transform=train_transform,
        project_root=project_root,
    )

    validation_dataset = FERDataset(
        "validation",
        project_root=project_root,
    )

    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        generator=torch.Generator().manual_seed(seed),
        worker_init_fn=seed_worker,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        generator=torch.Generator().manual_seed(seed + 1),
        worker_init_fn=seed_worker,
    )

    return train_loader, validation_loader
