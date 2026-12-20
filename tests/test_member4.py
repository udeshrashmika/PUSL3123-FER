"""Member 4 CPU regression tests. No webcam, network, dataset or training."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from src.application import display
from src.application.main import analyze, detect_scaled

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "checkpoints/augmentation/best_model.pth"
DIGEST = "e73b50cb2d60cd00c1fa1b4ddea94624f6239e92cb8e7e8166a6f3ac942e7e18"
LABELS = "angry disgust fear happy neutral sad surprise".split()


@dataclass(frozen=True)
class Detection:
    x: int = 65
    y: int = 65
    width: int = 130
    height: int = 130
    landmarks: tuple = ((130, 130), (156, 104))

    @property
    def box(self):
        return self.x, self.y, self.width, self.height


class FrameTests(TestCase):
    def setUp(self):
        self.frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self.detector = Mock()
        self.detector.detect.return_value = [Detection()]

    def test_scaled_box_and_landmarks(self):
        face, = detect_scaled(self.frame, self.detector, 416)
        self.assertEqual(self.detector.detect.call_args.args[0].shape, (312, 416, 3))
        self.assertEqual(face.box, (100, 100, 200, 200))
        np.testing.assert_allclose(face.landmarks, ((200, 200), (240, 160)))

    def test_native_and_small_frames_are_not_resized(self):
        for width in (0, 640, 800):
            with self.subTest(width=width):
                faces = detect_scaled(self.frame, self.detector, width)
                self.assertIs(self.detector.detect.call_args.args[0], self.frame)
                self.assertEqual(faces, [Detection()])

    def test_fast_mode_crops_native_grayscale(self):
        gray = self.frame[:, :, 0]
        self.detector.to_grayscale.return_value = gray
        crop = gray[100:300, 100:300]
        self.detector.crop_face.return_value = crop
        predictor, tracker = Mock(), Mock()
        analyze(self.frame, self.detector, predictor, tracker, 416)
        self.assertIs(self.detector.to_grayscale.call_args.args[0], self.frame)
        image, face = self.detector.crop_face.call_args.args
        self.assertIs(image, gray)
        self.assertEqual(face.box, (100, 100, 200, 200))
        self.assertIs(predictor.predict_batch.call_args.args[0][0], crop)
        tracker.update.assert_called_once_with([face], predictor.predict_batch.return_value)

    def test_lost_face_clears_even_if_tracker_retains_history(self):
        self.detector.detect.side_effect = [[Detection()], []]
        predictor, tracker = Mock(), Mock()
        tracker.update.return_value = ["previous"]
        analyze(self.frame, self.detector, predictor, tracker, 416)
        tracks, _, ms = analyze(self.frame, self.detector, predictor, tracker, 416)
        self.assertEqual((tracks, ms), ([], 0.0))
        tracker.update.assert_called_with([], [])
        self.assertEqual(predictor.predict_batch.call_count, 1)
        self.assertEqual(self.detector.crop_face.call_count, 1)


class PanelTests(TestCase):
    def setUp(self):
        self.ui = display.ApplicationDisplay()
        self.frame = np.zeros((480, 640, 3), np.uint8)
        self.face = SimpleNamespace(
            track_id=1, box=(50, 50, 100, 120), is_confident=True,
            class_index=3, display_label="Happy", confidence_percentage=58.1,
            probability_map={"happy": 0.581, "neutral": 0.419},
        )

    def test_badge_and_panel_refresh_together(self):
        with patch.object(display, "monotonic") as clock, \
                patch.object(display, "badge", wraps=display.badge) as badge, \
                patch.object(display, "text", wraps=display.text) as text:
            for now, raw, shown in [(1, 58.1, "58.1%"), (1.05, 56, "58.1%"),
                                    (1.22, 56, "56.0%")]:
                clock.return_value = now
                self.face.confidence_percentage = raw
                self.ui.render(self.frame, [self.face])
                self.assertTrue(badge.call_args.args[0].endswith(shown))
                scores = [c.args[3] for c in text.call_args_list
                          if c.args[1:3] == (1176, 200)]
                self.assertEqual(scores[-1], shown)

    def test_live_video_not_cached(self):
        with patch.object(display, "monotonic", return_value=1):
            first = self.ui.render(self.frame, [self.face])
            second = self.ui.render(self.frame + 95, [self.face])
            self.assertEqual(first[500, 500].tolist(), [0] * 3)
            self.assertEqual(second[500, 500].tolist(), [95] * 3)

    def test_immediate_label_change(self):
        with patch.object(display, "monotonic", return_value=1), \
                patch.object(display, "text", wraps=display.text) as text:
            self.ui.render(self.frame, [self.face])
            self.face.is_confident = False
            self.face.display_label = "Uncertain"
            text.reset_mock()
            self.ui.render(self.frame, [self.face])
            self.assertIn("Uncertain", [c.args[3] for c in text.call_args_list])
            self.assertIn("Low confidence", [c.args[3] for c in text.call_args_list])


class RuntimeTests(TestCase):
    def test_selection_and_checkpoint(self):
        record = json.loads((ROOT / "results/selection/final_model.json").read_text(
            encoding="utf-8-sig"))
        self.assertIs(record["selection_frozen"], True)
        self.assertIs(record["test_dataset_used_for_selection"], False)
        self.assertEqual(record["selected_model"], "augmentation")
        self.assertEqual(record["selected_epoch"], 31)
        self.assertEqual(record["class_names"], LABELS)
        self.assertEqual(ROOT / record["checkpoint_path"], MODEL)
        self.assertEqual(record["checkpoint_sha256"], DIGEST)
        self.assertEqual(hashlib.sha256(MODEL.read_bytes()).hexdigest(), DIGEST)

    def test_preprocessing_boundaries(self):
        import torch
        from src.data.preprocessing import build_preprocessing

        transform = build_preprocessing()
        for intensity, expected in [(0, -1.0), (255, 1.0)]:
            tensor = transform(Image.new("RGB", (91, 73), (intensity,) * 3))
            self.assertEqual(tuple(tensor.shape), (1, 48, 48))
            self.assertEqual(tensor.dtype, torch.float32)
            torch.testing.assert_close(tensor, torch.full_like(tensor, expected))

    def test_cpu_checkpoint_batch_equivalence(self):
        import torch
        from src.models.deeper_cnn import build_deeper_model

        self.assertEqual(hashlib.sha256(MODEL.read_bytes()).hexdigest(), DIGEST)
        state = torch.load(MODEL, map_location="cpu", weights_only=True)
        self.assertEqual(state["epoch"], 31)
        self.assertEqual(list(state["class_names"]), LABELS)
        model = build_deeper_model(num_classes=7)
        model.load_state_dict(state["model_state_dict"], strict=True)
        model.eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 877287)
        x = torch.linspace(-1, 1, 4 * 48 * 48).reshape(4, 1, 48, 48)
        with torch.inference_mode():
            scores = model(x).softmax(1)
            single = model(x[:1]).softmax(1)
        self.assertEqual(tuple(scores.shape), (4, 7))
        self.assertTrue(torch.isfinite(scores).all().item())
        torch.testing.assert_close(scores.sum(1), torch.ones(4))
        torch.testing.assert_close(scores[:1], single, atol=1e-5, rtol=1e-4)

    def test_real_predictor_batch(self):
        from src.application.emotion_predictor import EmotionPredictor

        self.assertEqual(hashlib.sha256(MODEL.read_bytes()).hexdigest(), DIGEST)
        predictor = EmotionPredictor()
        crops = [np.full((80, 80), v, np.uint8) for v in (0, 64, 128, 255)]
        self.assertEqual(len(predictor.predict_batch(crops)), 4)
        self.assertEqual(len(predictor.predict_batch([])), 0)

    def test_yunet_blank_frame_and_tracker(self):
        from src.application.config import CAMERA_WIDTH, MIN_FACE_SIZE
        from src.application.face_detector import FaceDetector
        from src.application.face_tracker import FaceTracker

        detector = FaceDetector(min_size=round(MIN_FACE_SIZE * 416 / CAMERA_WIDTH))
        tracker, predictor = FaceTracker(), Mock()
        for width in (0, 416):
            tracks, _, cnn_ms = analyze(
                np.zeros((480, 640, 3), np.uint8), detector, predictor, tracker, width
            )
            self.assertEqual(tracks, [])
            self.assertEqual(cnn_ms, 0)
        predictor.predict_batch.assert_not_called()
        tracker.reset()


if __name__ == "__main__":
    main()
