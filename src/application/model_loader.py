"""Restore and verify the frozen facial expression classification model."""

import hashlib
import json
from pathlib import Path

import torch

from src.application.config import (
    CHECKPOINT_PATH,
    CHECKPOINT_SHA256,
    CLASS_NAMES,
    CPU_THREADS,
    DEVICE,
    IMAGE_SIZE,
    INPUT_CHANNELS,
    MODEL_NAME,
    NUM_CLASSES,
    PROJECT_ROOT,
    SELECTED_EPOCH,
    SELECTION_PATH,
    TRAINABLE_PARAMETERS,
)

from src.data.preprocessing import preprocessing_config

from src.models.deeper_cnn import build_deeper_model


def calculate_sha256(path: Path) -> str:
    """Calculate the SHA-256 fingerprint of a local file."""

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def load_selection() -> dict:
    """Load and validate the frozen model selection record."""

    if not SELECTION_PATH.is_file():
        raise FileNotFoundError(
            f"Selection record missing: {SELECTION_PATH}"
        )

    selection = json.loads(
        SELECTION_PATH.read_text(encoding="utf-8")
    )

    expected = {
        "selected_model": MODEL_NAME,
        "selected_epoch": SELECTED_EPOCH,
        "selection_metric": "validation_macro_f1",
        "selection_frozen": True,
        "final_model_selected": True,
        "test_dataset_used_for_selection": False,
        "trainable_parameters": TRAINABLE_PARAMETERS,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "checkpoint_path": CHECKPOINT_PATH.relative_to(
            PROJECT_ROOT
        ).as_posix(),
        "class_names": list(CLASS_NAMES),
    }

    for key, value in expected.items():

        if selection.get(key) != value:
            raise ValueError(
                f"Invalid selection metadata: {key}"
            )

    if (
        selection.get("inference_preprocessing")
        != preprocessing_config()
    ):
        raise ValueError(
            "Inference preprocessing configuration mismatch."
        )

    return selection


def verify_checkpoint() -> str:
    """Verify the selected checkpoint before deserialization."""

    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"Model checkpoint missing: {CHECKPOINT_PATH}"
        )

    fingerprint = calculate_sha256(CHECKPOINT_PATH)

    if fingerprint != CHECKPOINT_SHA256:
        raise ValueError(
            "Checkpoint SHA-256 verification failed."
        )

    return fingerprint


def load_model() -> torch.nn.Module:
    """Restore the original trained CNN for CPU inference."""

    selection = load_selection()

    verify_checkpoint()

    torch.set_num_threads(CPU_THREADS)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )

    if not isinstance(checkpoint, dict):
        raise TypeError("Invalid checkpoint structure.")

    required_metadata = {
        "model_name": selection["selected_model"],
        "run_type": "full",
        "epoch": selection["selected_epoch"],
    }

    for key, expected in required_metadata.items():

        if checkpoint.get(key) != expected:
            raise ValueError(
                f"Checkpoint metadata mismatch: {key}"
            )

    if tuple(checkpoint.get("class_names", ())) != CLASS_NAMES:
        raise ValueError("Checkpoint class mapping mismatch.")

    state = checkpoint.get("model_state_dict")

    if not isinstance(state, dict) or not state:
        raise ValueError("Missing model state dictionary.")

    model = build_deeper_model(
        num_classes=NUM_CLASSES
    )

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    if parameter_count != TRAINABLE_PARAMETERS:
        raise ValueError(
            f"Unexpected parameter count: {parameter_count}"
        )

    model.load_state_dict(
        state,
        strict=True,
    )

    for name, tensor in model.state_dict().items():

        if not torch.isfinite(tensor).all():
            raise ValueError(
                f"Invalid model tensor: {name}"
            )

    model.to(DEVICE)

    model.eval()

    model.requires_grad_(False)

    return model


@torch.inference_mode()
def verify_inference(model: torch.nn.Module) -> torch.Tensor:
    """Verify output dimensions and numerical validity."""

    inputs = torch.zeros(
        1,
        INPUT_CHANNELS,
        IMAGE_SIZE,
        IMAGE_SIZE,
        dtype=torch.float32,
        device=DEVICE,
    )

    logits = model(inputs)

    if logits.shape != (1, NUM_CLASSES):
        raise RuntimeError(
            f"Unexpected model output shape: {logits.shape}"
        )

    if not torch.isfinite(logits).all():
        raise RuntimeError("Invalid inference output.")

    probabilities = torch.softmax(logits, dim=1)

    if not torch.allclose(
        probabilities.sum(dim=1),
        torch.ones(1, device=DEVICE),
        atol=1e-6,
    ):
        raise RuntimeError("Invalid probability distribution.")

    return probabilities


def main():
    """Run standalone model restoration verification."""

    print("=" * 65)
    print("FER2013 - APPLICATION MODEL LOADER")
    print("=" * 65)

    selection = load_selection()

    print("Frozen selection: VERIFIED")
    print("Model:", MODEL_NAME)
    print("Selected epoch:", SELECTED_EPOCH)
    print("Device:", DEVICE)
    print("CPU threads:", CPU_THREADS)

    print(
        "Validation accuracy:",
        f"{selection['validation_metrics']['accuracy']:.2%}",
    )

    print(
        "Validation Macro F1:",
        f"{selection['validation_metrics']['macro_f1']:.6f}",
    )

    print("Checkpoint SHA-256:", verify_checkpoint())

    model = load_model()

    print("Strict state restoration: PASSED")
    print("Evaluation mode:", not model.training)

    probabilities = verify_inference(model)

    print("Output shape:", tuple(probabilities.shape))
    print("Probability sum:", probabilities.sum().item())

    print("\nExpression classes:")

    for index, name in enumerate(CLASS_NAMES):
        print(f"{index}: {name}")

    print("\n" + "=" * 65)
    print("APPLICATION MODEL LOADING SUCCESSFUL")
    print("=" * 65)
    print("CPU inference: PASSED")
    print("Model parameters frozen: YES")
    print("Model retraining performed: NO")
    print("Dataset accessed: NO")
    print("Webcam accessed: NO")
    print("=" * 65)


if __name__ == "__main__":
    main()
