"""Train controlled FER2013 experiments and preserve validation-selected models."""

import argparse
import csv
import hashlib
import json
import math
import platform
import subprocess
import time

from dataclasses import replace
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn as nn

from torch.utils.data import DataLoader, Subset

from src.data.dataset import build_dataloaders, CLASS_NAMES

from src.data.preprocessing import preprocessing_config

from src.training.config import (
    TrainingConfig,
    set_random_seed,
    build_optimizer,
    build_scheduler,
)

from src.training.engine import (
    train_one_epoch,
    evaluate_one_epoch,
)

from src.training.experiments import (
    EXPERIMENTS,
    get_experiment,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def sha256_file(path):

    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, data):

    with path.open(
        "w",
        encoding="utf-8",
        newline="\n",
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            allow_nan=False,
        )

        file.write("\n")


def save_history(path, history):

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(history[0]),
            lineterminator="\n",
        )

        writer.writeheader()

        writer.writerows(history)


def git_information():

    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_ROOT,
        text=True,
    ).strip()

    status = subprocess.check_output(
        ["git", "status", "--porcelain"],
        cwd=PROJECT_ROOT,
        text=True,
    ).strip()

    return {
        "commit": commit,
        "working_tree_clean": not bool(status),
    }


def dependency_information():

    actual = {}

    differences = {}

    requirements = (
        PROJECT_ROOT / "requirements-training.txt"
    )

    for line in requirements.read_text().splitlines():

        line = line.strip()

        if "==" not in line or line.startswith("#"):
            continue

        name, expected = line.split("==", 1)

        try:

            installed = version(name)

        except PackageNotFoundError:

            installed = None

        actual[name] = installed

        if installed != expected:

            differences[name] = {
                "expected": expected,
                "installed": installed,
            }

    return actual, differences


def smoke_loader(loader, samples_per_class, shuffle, seed):

    dataset = loader.dataset

    indices = []

    for label in range(7):

        selected = [
            index
            for index, target in enumerate(dataset.targets)
            if target == label
        ][:samples_per_class]

        if len(selected) != samples_per_class:

            raise RuntimeError(
                "Insufficient class samples."
            )

        indices.extend(selected)

    return DataLoader(
        Subset(dataset, indices),
        batch_size=64,
        shuffle=shuffle,
        num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )


def save_checkpoint(path, model, metadata):

    state = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }

    checkpoint = {
        **metadata,
        "model_state_dict": state,
    }

    temporary = path.with_suffix(".tmp")

    torch.save(checkpoint, temporary)

    temporary.replace(path)


def run_training(
    experiment_name,
    run_type,
    results_dir,
    checkpoint_dir,
):

    experiment = get_experiment(experiment_name)

    config = TrainingConfig()

    if run_type == "smoke":

        config = replace(config, epochs=1)

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA is required for this training run."
        )

    git_info = git_information()

    if run_type == "full" and not git_info["working_tree_clean"]:

        raise RuntimeError(
            "Commit existing project changes before full training."
        )

    actual_versions, differences = dependency_information()

    critical = {
        "torch",
        "torchvision",
        "numpy",
        "pandas",
        "scikit-learn",
        "scipy",
        "pillow",
    }

    critical_differences = {
        name: values
        for name, values in differences.items()
        if name.lower() in critical
    }

    if run_type == "full" and critical_differences:

        raise RuntimeError(
            f"Critical dependency mismatch: {critical_differences}"
        )

    set_random_seed(config.seed)

    device = torch.device("cuda")

    torch.cuda.reset_peak_memory_stats()

    train_transform = (
        experiment.train_transform_factory()
        if experiment.train_transform_factory is not None
        else None
    )

    train_loader, validation_loader = build_dataloaders(
        batch_size=config.batch_size,
        seed=config.seed,
        num_workers=config.num_workers,
        train_transform=train_transform,
    )

    original_train_dataset = train_loader.dataset

    train_criterion = (
        experiment.training_criterion_factory(
            original_train_dataset
        )
        if experiment.training_criterion_factory is not None
        else nn.CrossEntropyLoss()
    )

    validation_criterion = nn.CrossEntropyLoss()

    if run_type == "smoke":

        train_loader = smoke_loader(
            train_loader, 16, True, config.seed
        )

        validation_loader = smoke_loader(
            validation_loader, 8, False, config.seed + 1
        )

    split_config = json.loads(
        (
            PROJECT_ROOT / "results" / "splits"
            / "split_config.json"
        ).read_text(encoding="utf-8")
    )

    model = experiment.model_builder().to(device)

    optimizer = build_optimizer(model, config)

    scheduler = build_scheduler(optimizer, config)

    parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    metadata = {
        "model_name": experiment_name,
        "description": experiment.description,
        "run_type": run_type,
        "training": config.to_dict(),
        "optimizer": "AdamW",
        "scheduler": "CosineAnnealingLR",
        "class_names": list(CLASS_NAMES),
        "preprocessing": preprocessing_config(),
        "custom_training_transform": train_transform is not None,
        "training_class_weights": (
            train_criterion.weight.detach().cpu().tolist()
            if train_criterion.weight is not None
            else None
        ),
        "validation_loss": "unweighted_cross_entropy",
        "manifest_sha256": split_config["manifest_sha256"],
        "training_samples": len(train_loader.dataset),
        "validation_samples": len(validation_loader.dataset),
        "trainable_parameters": parameters,
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "installed_dependencies": actual_versions,
        "dependency_differences": differences,
        "source_git": git_info,
        "tie_break": "earliest_epoch",
        "test_dataset_used": False,
    }

    if experiment.reference_model is not None:

        metadata["reference_model"] = experiment.reference_model

    if experiment.train_transform_config_factory is not None:

        metadata["training_augmentation"] = (
            experiment.train_transform_config_factory()
        )

    if experiment.training_criterion_config_factory is not None:

        metadata["class_weighting"] = (
            experiment.training_criterion_config_factory(
                original_train_dataset
            )
        )

    if results_dir.exists() or checkpoint_dir.exists():

        raise FileExistsError(
            "Experiment outputs already exist. "
            "Existing records will not be overwritten."
        )

    results_dir.mkdir(parents=True)

    checkpoint_dir.mkdir(parents=True)

    save_json(
        results_dir / "training_config.json",
        metadata,
    )

    print("=" * 65)
    print("FER2013 - MODEL TRAINING")
    print("=" * 65)

    print("Experiment:", experiment_name)
    print("Run type:", run_type)
    print("GPU:", torch.cuda.get_device_name(0))
    print("Epochs:", config.epochs)
    print("Training samples:", len(train_loader.dataset))
    print("Validation samples:", len(validation_loader.dataset))
    print("Trainable parameters:", parameters)

    if differences:

        print("\nDependency differences:")

        print(json.dumps(differences, indent=4))

    history = []

    best_score = -1.0

    best_epoch = None

    best_row = None

    best_validation = None

    checkpoint_path = checkpoint_dir / "best_model.pth"

    training_start = time.perf_counter()

    for epoch in range(1, config.epochs + 1):

        epoch_start = time.perf_counter()

        learning_rate = optimizer.param_groups[0]["lr"]

        train_metrics = train_one_epoch(
            model,
            train_loader,
            train_criterion,
            optimizer,
            device,
        )

        validation_metrics = evaluate_one_epoch(
            model,
            validation_loader,
            validation_criterion,
            device,
        )

        scheduler.step()

        row = {
            "epoch": epoch,
            "learning_rate": learning_rate,
            **{
                f"train_{key}": value
                for key, value in train_metrics.items()
            },
            **{
                f"validation_{key}": value
                for key, value in validation_metrics.items()
            },
            "epoch_seconds": (
                time.perf_counter() - epoch_start
            ),
        }

        history.append(row)

        print(f"\nEpoch {epoch:02d}/{config.epochs}")

        print(f"Train Loss: {train_metrics['loss']:.4f}")

        print(
            f"Train Accuracy: "
            f"{train_metrics['accuracy'] * 100:.2f}%"
        )

        print(
            f"Validation Loss: "
            f"{validation_metrics['loss']:.4f}"
        )

        print(
            f"Validation Accuracy: "
            f"{validation_metrics['accuracy'] * 100:.2f}%"
        )

        print(
            f"Validation Macro F1: "
            f"{validation_metrics['macro_f1']:.4f}"
        )

        print(
            f"Epoch duration: "
            f"{row['epoch_seconds']:.2f}s"
        )

        score = validation_metrics["macro_f1"]

        if score > best_score:

            best_score = score

            best_epoch = epoch

            best_row = row.copy()

            best_validation = validation_metrics.copy()

            save_checkpoint(
                checkpoint_path,
                model,
                {
                    "model_name": experiment_name,
                    "run_type": run_type,
                    "epoch": epoch,
                    "validation_metrics": best_validation,
                    "training_config": metadata,
                    "class_names": list(CLASS_NAMES),
                },
            )

            print("Best checkpoint saved.")

        save_history(
            results_dir / "history.csv",
            history,
        )

    # Restore the exact validation-selected model.

    restored = experiment.model_builder().to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    restored.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    if checkpoint["epoch"] != best_epoch:

        raise RuntimeError("Checkpoint epoch mismatch.")

    restored_metrics = evaluate_one_epoch(
        restored,
        validation_loader,
        validation_criterion,
        device,
    )

    for key, value in best_validation.items():

        if not math.isclose(
            value,
            restored_metrics[key],
            rel_tol=1e-5,
            abs_tol=1e-7,
        ):

            raise RuntimeError(
                f"Restored checkpoint metric mismatch: {key}"
            )

    print("\nCheckpoint reload: PASSED")

    print("Restored validation metrics: VERIFIED")

    summary = {
        "model_name": experiment_name,
        "run_type": run_type,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_score,
        "best_epoch_metrics": best_row,
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "total_training_seconds": (
            time.perf_counter() - training_start
        ),
        "peak_gpu_memory_mib": (
            torch.cuda.max_memory_allocated() / 1024**2
        ),
        "test_dataset_used": False,
    }

    save_json(
        results_dir / "training_summary.json",
        summary,
    )

    print("\n" + "=" * 65)
    print("TRAINING COMPLETED")
    print("=" * 65)

    print("Best epoch:", best_epoch)

    print(
        f"Best validation Macro F1: {best_score:.4f}"
    )

    print(
        f"Best validation accuracy: "
        f"{best_row['validation_accuracy'] * 100:.2f}%"
    )

    print(
        "Checkpoint SHA-256:",
        summary["checkpoint_sha256"],
    )

    print("Checkpoint:", checkpoint_path)

    print("Test dataset accessed: NO")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=sorted(EXPERIMENTS),
        default="baseline",
    )

    parser.add_argument(
        "--run-type",
        choices=("smoke", "full"),
        required=True,
    )

    args = parser.parse_args()

    if args.run_type == "smoke":

        with TemporaryDirectory(
            prefix="fer_training_smoke_",
            dir=PROJECT_ROOT.parent,
        ) as directory:

            root = Path(directory)

            run_training(
                args.model,
                "smoke",
                root / "results",
                root / "checkpoints",
            )

        print("Temporary smoke outputs removed.")

    else:

        run_training(
            args.model,
            "full",
            PROJECT_ROOT / "results" / "experiments" / args.model,
            PROJECT_ROOT / "checkpoints" / args.model,
        )


if __name__ == "__main__":
    main()
