"""Deeper CNN architecture for the controlled FER2013 experiment."""

import torch
import torch.nn as nn

from src.data.preprocessing import IMAGE_SIZE, INPUT_CHANNELS


NUM_CLASSES = 7


def convolution_block(in_channels, out_channels):

    return nn.Sequential(

        nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
        ),

        nn.ReLU(),

        nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
        ),

        nn.ReLU(),

        nn.MaxPool2d(
            kernel_size=2,
            stride=2,
        ),
    )


class DeeperCNN(nn.Module):

    def __init__(self, num_classes=NUM_CLASSES):

        super().__init__()

        if num_classes <= 0:

            raise ValueError(
                "Number of classes must be positive."
            )

        self.features = nn.Sequential(

            convolution_block(
                INPUT_CHANNELS,
                32,
            ),

            convolution_block(
                32,
                64,
            ),

            convolution_block(
                64,
                128,
            ),
        )

        feature_size = IMAGE_SIZE // 8

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(
                128 * feature_size * feature_size,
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


def build_deeper_model(num_classes=NUM_CLASSES):

    return DeeperCNN(
        num_classes=num_classes
    )


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = build_deeper_model().to(device)

    model.eval()

    inputs = torch.randn(
        64, INPUT_CHANNELS, IMAGE_SIZE, IMAGE_SIZE,
        device=device,
    )

    with torch.inference_mode():

        features = model.features(inputs)

        outputs = model(inputs)

    parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    convolution_count = sum(
        isinstance(layer, nn.Conv2d)
        for layer in model.modules()
    )

    assert convolution_count == 6

    assert features.shape == (64, 128, 6, 6)

    assert outputs.shape == (64, 7)

    assert parameters == 877287

    assert torch.isfinite(outputs).all()

    assert not any(
        isinstance(layer, (
            nn.BatchNorm2d,
            nn.Dropout,
            nn.Dropout2d,
        ))
        for layer in model.modules()
    )

    print("=" * 65)
    print("FER2013 - DEEPER CNN ARCHITECTURE")
    print("=" * 65)

    print(model)

    print("\nDevice:", device)

    print("Convolutional layers:", convolution_count)

    print("Feature shape:", tuple(features.shape))

    print("Output shape:", tuple(outputs.shape))

    print("Trainable parameters:", parameters)

    print("\nDEEPER CNN ARCHITECTURE VERIFIED")

    print("Batch normalization: Disabled")

    print("Dropout: Disabled")

    print("Model training performed: NO")


if __name__ == "__main__":

    main()
