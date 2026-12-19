"""Shared image preprocessing for facial expression recognition."""

from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode


IMAGE_SIZE = 48
INPUT_CHANNELS = 1
NORMALIZATION_MEAN = (0.5,)
NORMALIZATION_STD = (0.5,)


def build_preprocessing():

    return transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=InterpolationMode.BILINEAR,
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=NORMALIZATION_MEAN,
            std=NORMALIZATION_STD,
        ),
    ])


def preprocess_image(image):

    if not isinstance(image, Image.Image):
        raise TypeError("Expected a PIL image.")

    return build_preprocessing()(image)


def preprocessing_config():

    return {
        "image_size": [48, 48],
        "input_channels": 1,
        "colour_mode": "grayscale",
        "interpolation": "bilinear",
        "tensor_dtype": "float32",
        "normalization_mean": [0.5],
        "normalization_std": [0.5],
        "normalized_range": [-1.0, 1.0],
        "data_augmentation": False,
    }
