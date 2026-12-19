"""Baseline convolutional neural network for FER2013."""

import torch
import torch.nn as nn

from src.data.preprocessing import IMAGE_SIZE, INPUT_CHANNELS


NUM_CLASSES = 7


class BaselineCNN(nn.Module):
    """Two-block CNN providing a controlled experimental baseline."""

    def __init__(self, num_classes=NUM_CLASSES):

        super().__init__()

        if num_classes <= 0:
            raise ValueError("Number of classes must be positive.")

        self.features = nn.Sequential(

            nn.Conv2d(
                in_channels=INPUT_CHANNELS,
                out_channels=32,
                kernel_size=3,
                stride=1,
                padding=1,
            ),

            nn.ReLU(),

            nn.MaxPool2d(
                kernel_size=2,
                stride=2,
            ),

            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                stride=1,
                padding=1,
            ),

            nn.ReLU(),

            nn.MaxPool2d(
                kernel_size=2,
                stride=2,
            ),
        )

        feature_size = IMAGE_SIZE // 4

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(
                64 * feature_size * feature_size,
                128,
            ),

            nn.ReLU(),

            nn.Linear(
                128,
                num_classes,
            ),
        )

    def forward(self, x):

        x = self.features(x)

        return self.classifier(x)


def build_baseline_model(num_classes=NUM_CLASSES):

    return BaselineCNN(num_classes=num_classes)


def count_parameters(model):

    total = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    return total, trainable


def main():

    print("=" * 65)
    print("FER2013 - BASELINE CNN")
    print("=" * 65)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = build_baseline_model().to(device)

    print("\nMODEL ARCHITECTURE")
    print(model)

    total, trainable = count_parameters(model)

    print("\nMODEL INFORMATION")

    print("Device:", device)
    print("Total parameters:", f"{total:,}")
    print("Trainable parameters:", f"{trainable:,}")

    inputs = torch.randn(
        64,
        INPUT_CHANNELS,
        IMAGE_SIZE,
        IMAGE_SIZE,
        device=device,
    )

    model.eval()

    with torch.inference_mode():

        outputs = model(inputs)

    print("\nInput shape:", tuple(inputs.shape))
    print("Output shape:", tuple(outputs.shape))

    assert outputs.shape == (64, NUM_CLASSES)
    assert torch.isfinite(outputs).all()
    assert total == 1199495

    print("\nBASELINE CNN ARCHITECTURE VERIFIED")
    print("Model training performed: NO")


if __name__ == "__main__":
    main()
