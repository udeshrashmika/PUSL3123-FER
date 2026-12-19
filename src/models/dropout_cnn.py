"""Baseline CNN with classifier dropout for a controlled ablation."""

import torch
import torch.nn as nn

from src.models.baseline_cnn import (
    BaselineCNN,
    NUM_CLASSES,
    build_baseline_model,
    count_parameters,
)


DROPOUT_PROBABILITY = 0.5


class DropoutCNN(BaselineCNN):

    def __init__(
        self,
        num_classes=NUM_CLASSES,
        dropout_probability=DROPOUT_PROBABILITY,
    ):

        if not 0 < dropout_probability < 1:

            raise ValueError(
                "Dropout probability must be between zero and one."
            )

        super().__init__(
            num_classes=num_classes
        )

        self.dropout_probability = dropout_probability

        flatten, hidden, activation, output = self.classifier

        self.classifier = nn.Sequential(

            flatten,

            hidden,

            activation,

            nn.Dropout(
                p=dropout_probability,
            ),

            output,
        )


def build_dropout_model(num_classes=NUM_CLASSES):

    return DropoutCNN(
        num_classes=num_classes
    )


def main():

    print("=" * 65)
    print("FER2013 - DROPOUT CNN ARCHITECTURE")
    print("=" * 65)

    torch.manual_seed(42)

    baseline = build_baseline_model()

    torch.manual_seed(42)

    dropout = build_dropout_model()

    baseline_total, _ = count_parameters(baseline)

    dropout_total, _ = count_parameters(dropout)

    assert baseline_total == dropout_total == 1199495

    print("TEST 1 PASSED: Matching parameter count")

    baseline_parameters = list(
        baseline.parameters()
    )

    dropout_parameters = list(
        dropout.parameters()
    )

    assert len(baseline_parameters) == len(dropout_parameters)

    for first, second in zip(
        baseline_parameters,
        dropout_parameters,
    ):

        assert torch.equal(first, second)

    print("TEST 2 PASSED: Matching initialized model weights")

    dropout_layers = [
        layer
        for layer in dropout.modules()
        if isinstance(layer, nn.Dropout)
    ]

    assert len(dropout_layers) == 1

    layer = dropout_layers[0]

    assert layer.p == 0.5

    layer.train()

    activations = torch.ones(
        64,
        128,
    )

    dropped = layer(activations)

    proportion = (
        dropped == 0
    ).float().mean().item()

    assert 0.4 < proportion < 0.6

    print(
        "Dropped activations:",
        f"{proportion * 100:.2f}%"
    )

    print("TEST 3 PASSED: Training mode dropout")

    layer.eval()

    assert torch.equal(
        layer(activations),
        activations,
    )

    print("TEST 4 PASSED: Dropout disabled during evaluation")

    baseline.eval()

    dropout.eval()

    inputs = torch.randn(64, 1, 48, 48)

    with torch.inference_mode():

        baseline_outputs = baseline(inputs)

        dropout_outputs = dropout(inputs)

    assert torch.equal(
        baseline_outputs,
        dropout_outputs,
    )

    print("TEST 5 PASSED: Initial evaluation compatibility")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    dropout = dropout.to(device)

    with torch.inference_mode():

        outputs = dropout(inputs.to(device))

    assert outputs.shape == (64, 7)

    assert torch.isfinite(outputs).all()

    print("TEST 6 PASSED: Device forward pass")

    print("\nMODEL INFORMATION")

    print("Device:", device)

    print("Trainable parameters:", dropout_total)

    print("Dropout probability:", layer.p)

    print("Output shape:", tuple(outputs.shape))

    print("\nALL 6 DROPOUT CNN TESTS PASSED")

    print("Full model training performed: NO")


if __name__ == "__main__":

    main()
