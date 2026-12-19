"""Batch facial expression classification using the frozen CNN."""

from dataclasses import dataclass

import numpy as np
import torch

from PIL import Image

from src.application.config import (
    CLASS_NAMES,
    DEVICE,
    IMAGE_SIZE,
    INPUT_CHANNELS,
    MIN_PREDICTION_CONFIDENCE,
    NUM_CLASSES,
)

from src.application.model_loader import load_model

from src.data.preprocessing import build_preprocessing


@dataclass(frozen=True)
class EmotionPrediction:
    """Represent one facial expression classification result."""

    class_index: int
    label: str
    confidence: float
    probabilities: tuple
    is_confident: bool

    @property
    def display_label(self):
        """Return a suitable label for the application interface."""

        if not self.is_confident:
            return "Uncertain"

        return self.label.capitalize()

    @property
    def confidence_percentage(self):
        """Return the highest softmax score as a percentage."""

        return self.confidence * 100.0

    @property
    def probability_map(self):
        """Return all seven class scores in the training class order."""

        return dict(
            zip(CLASS_NAMES, self.probabilities)
        )


class EmotionPredictor:
    """Classify grayscale facial crops with the selected CNN."""

    def __init__(
        self,
        confidence_threshold=MIN_PREDICTION_CONFIDENCE,
    ):

        if not isinstance(
            confidence_threshold,
            (int, float),
        ):
            raise TypeError(
                "Confidence threshold must be numeric."
            )

        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError(
                "Confidence threshold must be between zero and one."
            )

        self.confidence_threshold = float(
            confidence_threshold
        )

        self.device = DEVICE

        self.model = load_model()

        self.transform = build_preprocessing()

        self.model.eval()

        self.model.requires_grad_(False)

    @staticmethod
    def validate_crop(crop):
        """Validate an unsigned 8-bit grayscale facial crop."""

        if not isinstance(crop, np.ndarray):
            raise TypeError(
                "Expected a NumPy facial image."
            )

        if crop.ndim != 2:
            raise ValueError(
                "Expected a grayscale facial crop."
            )

        if crop.size == 0:
            raise ValueError(
                "Facial crop cannot be empty."
            )

        if crop.dtype != np.uint8:
            raise ValueError(
                "Expected an unsigned 8-bit facial crop."
            )

    def preprocess(self, crop):
        """Apply the original development preprocessing pipeline."""

        self.validate_crop(crop)

        image = Image.fromarray(
            np.ascontiguousarray(crop)
        )

        tensor = self.transform(image)

        expected_shape = (
            INPUT_CHANNELS,
            IMAGE_SIZE,
            IMAGE_SIZE,
        )

        if tuple(tensor.shape) != expected_shape:

            raise RuntimeError(
                f"Unexpected image shape: {tensor.shape}"
            )

        if tensor.dtype != torch.float32:

            raise RuntimeError(
                "Unexpected preprocessed datatype."
            )

        if not torch.isfinite(tensor).all():

            raise RuntimeError(
                "Non-finite preprocessed image."
            )

        if tensor.min().item() < -1.00001:

            raise RuntimeError(
                "Image normalization below expected range."
            )

        if tensor.max().item() > 1.00001:

            raise RuntimeError(
                "Image normalization above expected range."
            )

        return tensor

    def result_from_probabilities(self, probabilities):
        """Convert one seven-class probability vector into a result."""

        values = np.asarray(
            probabilities,
            dtype=np.float64,
        )

        if values.shape != (NUM_CLASSES,):

            raise ValueError(
                "Expected exactly seven probabilities."
            )

        if not np.isfinite(values).all():

            raise ValueError(
                "Invalid probability values."
            )

        if np.any(values < 0) or np.any(values > 1):

            raise ValueError(
                "Probabilities must be between zero and one."
            )

        if not np.isclose(
            values.sum(),
            1.0,
            atol=1e-5,
            rtol=0.0,
        ):

            raise ValueError(
                "Probability sum must equal one."
            )

        class_index = int(
            np.argmax(values)
        )

        confidence = float(
            values[class_index]
        )

        return EmotionPrediction(
            class_index=class_index,
            label=CLASS_NAMES[class_index],
            confidence=confidence,
            probabilities=tuple(
                float(value)
                for value in values
            ),
            is_confident=(
                confidence >= self.confidence_threshold
            ),
        )

    @torch.inference_mode()
    def predict_batch(self, crops):
        """Predict expressions for multiple detected facial regions."""

        if not isinstance(crops, (list, tuple)):

            raise TypeError(
                "Expected a list or tuple of facial crops."
            )

        if len(crops) == 0:
            return []

        tensors = [
            self.preprocess(crop)
            for crop in crops
        ]

        batch = torch.stack(
            tensors,
            dim=0,
        ).to(self.device)

        logits = self.model(batch)

        expected_shape = (
            len(crops),
            NUM_CLASSES,
        )

        if tuple(logits.shape) != expected_shape:

            raise RuntimeError(
                f"Unexpected CNN output shape: {logits.shape}"
            )

        if not torch.isfinite(logits).all():

            raise RuntimeError(
                "Non-finite CNN prediction."
            )

        probabilities = torch.softmax(
            logits,
            dim=1,
        )

        probabilities = (
            probabilities.cpu().numpy()
        )

        return [
            self.result_from_probabilities(row)
            for row in probabilities
        ]

    def predict(self, crop):
        """Predict the expression of a single detected face."""

        return self.predict_batch(
            [crop]
        )[0]


def main():
    """Verify the expression prediction pipeline using synthetic input."""

    print("=" * 65)
    print("FER2013 - EMOTION PREDICTION ENGINE")
    print("=" * 65)

    predictor = EmotionPredictor()

    print("Device:", predictor.device)
    print("Classes:", len(CLASS_NAMES))

    print(
        "Confidence threshold:",
        predictor.confidence_threshold,
    )

    synthetic_image = np.full(
        (100, 100),
        127,
        dtype=np.uint8,
    )

    result = predictor.predict(
        synthetic_image
    )

    print("\nSynthetic input pipeline verification")

    print(
        "Probability count:",
        len(result.probabilities),
    )

    print(
        "Probability sum:",
        round(sum(result.probabilities), 6),
    )

    print("Synthetic inference completed.")

    print("\n" + "=" * 65)
    print("EMOTION PREDICTION ENGINE INITIALIZED")
    print("=" * 65)
    print("Actual webcam accessed: NO")
    print("Dataset accessed: NO")
    print("Model retraining performed: NO")
    print("Facial expression accuracy measured: NO")
    print("=" * 65)


if __name__ == "__main__":
    main()
