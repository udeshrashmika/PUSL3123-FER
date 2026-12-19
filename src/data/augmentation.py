"""Training-only augmentation for FER2013 expression classification."""

from torchvision import transforms
from torchvision.transforms import InterpolationMode

from src.data.preprocessing import (
    IMAGE_SIZE,
    NORMALIZATION_MEAN,
    NORMALIZATION_STD,
)


FLIP_PROBABILITY = 0.5
ROTATION_DEGREES = 10
TRANSLATION = (0.10, 0.10)
SCALE_RANGE = (0.95, 1.05)
BRIGHTNESS = 0.10
CONTRAST = 0.10
FILL_VALUE = 127


def build_training_augmentation():
    """Create stochastic training preprocessing."""

    return transforms.Compose([
        transforms.Grayscale(num_output_channels=1),

        transforms.Resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=InterpolationMode.BILINEAR,
        ),

        transforms.RandomHorizontalFlip(
            p=FLIP_PROBABILITY,
        ),

        transforms.RandomAffine(
            degrees=ROTATION_DEGREES,
            translate=TRANSLATION,
            scale=SCALE_RANGE,
            interpolation=InterpolationMode.BILINEAR,
            fill=FILL_VALUE,
        ),

        transforms.ColorJitter(
            brightness=BRIGHTNESS,
            contrast=CONTRAST,
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=NORMALIZATION_MEAN,
            std=NORMALIZATION_STD,
        ),
    ])


def augmentation_config():
    """Return the reproducible augmentation configuration."""

    return {
        "strategy": "data_augmentation",
        "training_only": True,
        "image_size": [IMAGE_SIZE, IMAGE_SIZE],
        "horizontal_flip_probability": FLIP_PROBABILITY,
        "rotation_degrees": ROTATION_DEGREES,
        "translation": list(TRANSLATION),
        "scale_range": list(SCALE_RANGE),
        "brightness": BRIGHTNESS,
        "contrast": CONTRAST,
        "interpolation": "bilinear",
        "fill": FILL_VALUE,
        "normalization_mean": list(NORMALIZATION_MEAN),
        "normalization_std": list(NORMALIZATION_STD),
        "validation_augmentation": False,
        "test_augmentation": False,
    }
