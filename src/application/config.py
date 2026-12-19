"""Central configuration for real-time facial expression recognition."""

from pathlib import Path

import torch


# Project paths

PROJECT_ROOT = Path(__file__).resolve().parents[2]

APPLICATION_DIR = PROJECT_ROOT / "src" / "application"

ASSETS_DIR = APPLICATION_DIR / "assets"

SELECTION_PATH = (
    PROJECT_ROOT
    / "results"
    / "selection"
    / "final_model.json"
)

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "checkpoints"
    / "augmentation"
    / "best_model.pth"
)

YUNET_PATH = (
    ASSETS_DIR
    / "yunet"
    / "face_detection_yunet_2023mar.onnx"
)


# Frozen model configuration

MODEL_NAME = "augmentation"

MODEL_ARCHITECTURE = "Deeper CNN"

SELECTED_EPOCH = 31

TRAINABLE_PARAMETERS = 877287

CHECKPOINT_SHA256 = (
    "e73b50cb2d60cd00c1fa1b4ddea94624"
    "f6239e92cb8e7e8166a6f3ac942e7e18"
)

CLASS_NAMES = (
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise",
)

NUM_CLASSES = len(CLASS_NAMES)

IMAGE_SIZE = 48

INPUT_CHANNELS = 1


# CPU inference configuration

DEVICE = torch.device("cpu")

CPU_THREADS = max(
    1,
    min(4, torch.get_num_threads()),
)


# Webcam configuration

CAMERA_INDEX = 0

CAMERA_WIDTH = 640

CAMERA_HEIGHT = 480

CAMERA_FPS = 30

MIRROR_CAMERA = True


# Face detection configuration

DETECTION_CONFIDENCE = 0.85

NMS_THRESHOLD = 0.3

DETECTION_TOP_K = 5000

MIN_FACE_SIZE = 60

MAX_FACES = 4


# Prediction configuration

SMOOTHING_ALPHA = 0.35

MIN_PREDICTION_CONFIDENCE = 0.40


# Display configuration

WINDOW_TITLE = "FER2013 - Facial Expression Recognition"

DISPLAY_WIDTH = 1280

DISPLAY_HEIGHT = 720

QUIT_KEY = "q"
