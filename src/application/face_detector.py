"""YuNet face detection and live webcam diagnostics."""

import hashlib
import time
from dataclasses import dataclass

import cv2
import numpy as np

from src.application.config import (
    YUNET_PATH,
    DETECTION_CONFIDENCE,
    NMS_THRESHOLD,
    DETECTION_TOP_K,
    MIN_FACE_SIZE,
    MAX_FACES,
    MIRROR_CAMERA,
    QUIT_KEY,
)

from src.application.webcam import Webcam


YUNET_SHA256 = (
    "8f2383e4dd3cfbb4553ea8718107fc04"
    "23210dc964f9f4280604804ed2552fa4"
)


@dataclass(frozen=True)
class FaceDetection:
    """Store a validated face and its facial landmarks."""

    x: int
    y: int
    width: int
    height: int
    confidence: float
    landmarks: tuple

    @property
    def box(self):
        """Return an OpenCV-style bounding box."""

        return (
            self.x,
            self.y,
            self.width,
            self.height,
        )

    @property
    def area(self):
        """Return bounding box area."""

        return self.width * self.height


class FaceDetector:
    """Detect facial regions using the official YuNet model."""

    def __init__(
        self,
        confidence=DETECTION_CONFIDENCE,
        min_size=MIN_FACE_SIZE,
        max_faces=MAX_FACES,
    ):

        if not 0 < confidence <= 1:
            raise ValueError("Invalid confidence threshold.")

        if min_size <= 0:
            raise ValueError("Invalid minimum face size.")

        if max_faces <= 0:
            raise ValueError("Invalid maximum face count.")

        if not YUNET_PATH.is_file():
            raise FileNotFoundError(
                f"YuNet model missing: {YUNET_PATH}"
            )

        fingerprint = hashlib.sha256(
            YUNET_PATH.read_bytes()
        ).hexdigest()

        if fingerprint != YUNET_SHA256:
            raise ValueError(
                "YuNet model integrity verification failed."
            )

        self.confidence = float(confidence)
        self.min_size = int(min_size)
        self.max_faces = int(max_faces)

        self._input_size = (320, 320)

        if hasattr(cv2, "FaceDetectorYN"):

            create_detector = cv2.FaceDetectorYN.create

        elif hasattr(cv2, "FaceDetectorYN_create"):

            create_detector = cv2.FaceDetectorYN_create

        else:

            raise RuntimeError(
                "OpenCV YuNet detector is unavailable."
            )

        self.detector = create_detector(
            str(YUNET_PATH),
            "",
            self._input_size,
            self.confidence,
            NMS_THRESHOLD,
            DETECTION_TOP_K,
        )

        if self.detector is None:
            raise RuntimeError(
                "Unable to initialize YuNet."
            )

    @staticmethod
    def _validate_frame(frame):
        """Validate an OpenCV BGR camera frame."""

        if not isinstance(frame, np.ndarray):
            raise TypeError("Expected a NumPy image.")

        if (
            frame.ndim != 3
            or frame.shape[2] != 3
            or frame.size == 0
        ):
            raise ValueError("Expected a non-empty BGR image.")

        if frame.dtype != np.uint8:
            raise ValueError("Expected an unsigned 8-bit image.")

    @staticmethod
    def to_grayscale(frame):
        """Convert BGR image to grayscale."""

        FaceDetector._validate_frame(frame)

        return cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY,
        )

    @staticmethod
    def _valid_landmarks(points, x, y, width, height):
        """Reject implausible facial landmark configurations."""

        if points.shape != (5, 2):
            return False

        if not np.isfinite(points).all():
            return False

        eye_a = points[0]
        eye_b = points[1]

        mouth_a = points[3]
        mouth_b = points[4]

        eye_distance = float(
            np.linalg.norm(eye_a - eye_b)
        )

        if eye_distance < 0.10 * width:
            return False

        if eye_distance > 0.90 * width:
            return False

        eye_center = (eye_a + eye_b) / 2.0

        mouth_center = (mouth_a + mouth_b) / 2.0

        if mouth_center[1] <= eye_center[1]:
            return False

        margin_x = width * 0.20
        margin_y = height * 0.20

        if np.any(points[:, 0] < x - margin_x):
            return False

        if np.any(points[:, 0] > x + width + margin_x):
            return False

        if np.any(points[:, 1] < y - margin_y):
            return False

        if np.any(points[:, 1] > y + height + margin_y):
            return False

        return True

    def detect(self, frame):
        """Return validated detections for the current frame."""

        self._validate_frame(frame)

        frame_height, frame_width = frame.shape[:2]

        input_size = (
            frame_width,
            frame_height,
        )

        if input_size != self._input_size:

            self.detector.setInputSize(input_size)

            self._input_size = input_size

        _, raw_faces = self.detector.detect(frame)

        if raw_faces is None or len(raw_faces) == 0:
            return []

        detections = []

        for row in raw_faces:

            if len(row) < 15:
                continue

            if not np.isfinite(row).all():
                continue

            confidence = float(row[14])

            if confidence < self.confidence:
                continue

            x, y, width, height = map(
                float,
                row[:4],
            )

            if width <= 0 or height <= 0:
                continue

            if min(width, height) < self.min_size:
                continue

            aspect_ratio = width / height

            if not 0.45 <= aspect_ratio <= 1.50:
                continue

            points = np.asarray(
                row[4:14],
                dtype=np.float32,
            ).reshape(5, 2)

            if not self._valid_landmarks(
                points,
                x,
                y,
                width,
                height,
            ):
                continue

            x1 = max(
                0,
                int(np.floor(x)),
            )

            y1 = max(
                0,
                int(np.floor(y)),
            )

            x2 = min(
                frame_width,
                int(np.ceil(x + width)),
            )

            y2 = min(
                frame_height,
                int(np.ceil(y + height)),
            )

            clipped_width = x2 - x1
            clipped_height = y2 - y1

            if min(
                clipped_width,
                clipped_height,
            ) < self.min_size:
                continue

            landmarks = tuple(
                (float(px), float(py))
                for px, py in points
            )

            detections.append(
                FaceDetection(
                    x=x1,
                    y=y1,
                    width=clipped_width,
                    height=clipped_height,
                    confidence=confidence,
                    landmarks=landmarks,
                )
            )

        detections.sort(
            key=lambda face: face.area,
            reverse=True,
        )

        return detections[:self.max_faces]

    @staticmethod
    def crop_face(gray, face):
        """Extract a grayscale facial region without distortion."""

        if not isinstance(gray, np.ndarray):
            raise TypeError("Expected a NumPy image.")

        if gray.ndim != 2 or gray.dtype != np.uint8:
            raise ValueError("Expected an 8-bit grayscale image.")

        if not isinstance(face, FaceDetection):
            raise TypeError("Expected a FaceDetection object.")

        height, width = gray.shape

        x, y, w, h = face.box

        x1 = max(0, x)
        y1 = max(0, y)

        x2 = min(width, x + w)
        y2 = min(height, y + h)

        if x2 <= x1 or y2 <= y1:
            raise ValueError("Invalid facial crop boundaries.")

        crop = gray[y1:y2, x1:x2]

        if crop.size == 0:
            raise ValueError("Empty facial crop.")

        return crop.copy()


def draw_detection_preview(
    frame,
    faces,
    fps,
    show_landmarks,
    test_mode,
):
    """Draw a diagnostic preview without modifying the source."""

    screen = frame.copy()

    height, width = screen.shape[:2]

    for index, face in enumerate(faces, start=1):

        x, y, w, h = face.box

        color = (120, 235, 100)

        cv2.rectangle(
            screen,
            (x, y),
            (x + w - 1, y + h - 1),
            color,
            2,
        )

        label = (
            f"Face {index} | "
            f"{face.confidence * 100:.1f}%"
        )

        label_y = max(25, y - 10)

        cv2.putText(
            screen,
            label,
            (x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            color,
            2,
            cv2.LINE_AA,
        )

        if show_landmarks:

            for px, py in face.landmarks:

                cv2.circle(
                    screen,
                    (round(px), round(py)),
                    3,
                    (0, 210, 255),
                    -1,
                    cv2.LINE_AA,
                )

    overlay = screen.copy()

    cv2.rectangle(
        overlay,
        (0, 0),
        (width, 63),
        (24, 20, 18),
        -1,
    )

    cv2.rectangle(
        overlay,
        (0, height - 55),
        (width, height),
        (24, 20, 18),
        -1,
    )

    cv2.addWeighted(
        overlay,
        0.83,
        screen,
        0.17,
        0,
        screen,
    )

    status = (
        f"FACE DETECTED: {len(faces)}"
        if faces
        else "NO FACE DETECTED"
    )

    status_color = (
        (120, 235, 100)
        if faces
        else (100, 170, 255)
    )

    cv2.putText(
        screen,
        status,
        (15, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        status_color,
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        screen,
        "YUNET | REAL-TIME FACE DETECTION",
        (15, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (210, 210, 210),
        1,
        cv2.LINE_AA,
    )

    cv2.putText(
        screen,
        f"{fps:.1f} FPS",
        (max(10, width - 125), 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        screen,
        f"Test mode: {test_mode}",
        (15, height - 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        (100, 220, 255),
        1,
        cv2.LINE_AA,
    )

    cv2.putText(
        screen,
        "F: Face | B: Background | N: Normal | L: Points | Q: Exit",
        (15, height - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )

    return screen


def main():
    """Run a user-labelled live face detection diagnostic."""

    print("=" * 65)
    print("MEMBER 4 - LIVE YUNET FACE DETECTION")
    print("=" * 65)

    detector = FaceDetector()

    print("TEST 1 PASSED: YuNet model integrity")
    print("TEST 2 PASSED: Detector initialization")

    blank = np.zeros(
        (480, 640, 3),
        dtype=np.uint8,
    )

    if detector.detect(blank):
        raise RuntimeError(
            "Unexpected blank-image detection."
        )

    print("TEST 3 PASSED: Blank-image rejection")

    camera = Webcam()

    window = "FER2013 - Face Detection Diagnostics"

    frames = 0
    face_frames = 0
    valid_crops = 0
    maximum_faces = 0

    detection_seconds = 0.0

    fps = 0.0

    show_landmarks = True

    test_mode = "NORMAL"

    expected_face_frames = 0
    missed_face_frames = 0

    background_frames = 0
    false_positive_frames = 0

    start = None
    duration = 0.0

    print("\n===== KEYBOARD CONTROLS =====")
    print("F - Face should be visible")
    print("B - Background without a face")
    print("N - Normal preview")
    print("L - Toggle facial landmarks")
    print("Q or ESC - Exit")

    try:

        with camera:

            print("\nTEST 4 PASSED: Webcam initialization")

            print("Camera:", camera.get_camera_info())

            cv2.namedWindow(
                window,
                cv2.WINDOW_NORMAL,
            )

            cv2.resizeWindow(
                window,
                800,
                600,
            )

            start = time.perf_counter()

            previous = start

            while True:

                frame = camera.read()

                if MIRROR_CAMERA:

                    frame = cv2.flip(
                        frame,
                        1,
                    )

                inference_start = time.perf_counter()

                faces = detector.detect(frame)

                detection_seconds += (
                    time.perf_counter() - inference_start
                )

                if faces:

                    face_frames += 1

                    gray = detector.to_grayscale(frame)

                    for face in faces:

                        crop = detector.crop_face(
                            gray,
                            face,
                        )

                        if crop.ndim != 2 or crop.size == 0:

                            raise RuntimeError(
                                "Invalid grayscale face crop."
                            )

                        valid_crops += 1

                maximum_faces = max(
                    maximum_faces,
                    len(faces),
                )

                if test_mode == "FACE":

                    expected_face_frames += 1

                    if not faces:
                        missed_face_frames += 1

                elif test_mode == "BACKGROUND":

                    background_frames += 1

                    if faces:
                        false_positive_frames += 1

                now = time.perf_counter()

                interval = now - previous

                previous = now

                if interval > 0:

                    current_fps = 1.0 / interval

                    fps = (
                        current_fps
                        if frames == 0
                        else 0.9 * fps + 0.1 * current_fps
                    )

                frames += 1

                screen = draw_detection_preview(
                    frame,
                    faces,
                    fps,
                    show_landmarks,
                    test_mode,
                )

                cv2.imshow(
                    window,
                    screen,
                )

                key = cv2.waitKey(1) & 0xFF

                if key in (
                    ord(QUIT_KEY),
                    ord(QUIT_KEY.upper()),
                    27,
                ):
                    break

                if key in (ord("l"), ord("L")):

                    show_landmarks = not show_landmarks

                elif key in (ord("f"), ord("F")):

                    test_mode = "FACE"

                    print("FACE test mode enabled.")

                elif key in (ord("b"), ord("B")):

                    test_mode = "BACKGROUND"

                    print("BACKGROUND test mode enabled.")

                elif key in (ord("n"), ord("N")):

                    test_mode = "NORMAL"

                    print("NORMAL preview mode enabled.")

                if cv2.getWindowProperty(
                    window,
                    cv2.WND_PROP_VISIBLE,
                ) < 1:

                    break

    except KeyboardInterrupt:

        print("\nPreview interrupted.")

    finally:

        if start is not None:

            duration = time.perf_counter() - start

        camera.release()

        cv2.destroyAllWindows()

    if frames == 0:

        raise RuntimeError(
            "No webcam frames processed."
        )

    print("\n" + "=" * 65)
    print("FACE DETECTION SESSION SUMMARY")
    print("=" * 65)

    print("Total frames:", frames)
    print("Frames with detected faces:", face_frames)
    print("Frames without detected faces:", frames - face_frames)
    print("Maximum simultaneous faces:", maximum_faces)
    print("Valid face crops:", valid_crops)

    print("Duration:", round(duration, 2), "seconds")

    if duration > 0:

        print(
            "Average FPS:",
            round(frames / duration, 2),
        )

    print(
        "Average detection time:",
        round(
            detection_seconds * 1000 / frames,
            3,
        ),
        "ms",
    )

    print("\n===== USER-LABELLED FACE TEST =====")

    print("Face-present frames:", expected_face_frames)

    print("Missed face frames:", missed_face_frames)

    if expected_face_frames > 0:

        detection_rate = (
            100
            * (expected_face_frames - missed_face_frames)
            / expected_face_frames
        )

        print(
            "Face-present detection rate:",
            f"{detection_rate:.2f}%",
        )

    else:

        print("Face-present test: NOT PERFORMED")

    print("\n===== USER-LABELLED BACKGROUND TEST =====")

    print("Background frames:", background_frames)

    print("False positive frames:", false_positive_frames)

    if background_frames > 0:

        false_positive_rate = (
            100
            * false_positive_frames
            / background_frames
        )

        print(
            "Background false positive rate:",
            f"{false_positive_rate:.2f}%",
        )

    else:

        print("Background test: NOT PERFORMED")

    if camera.is_open():

        raise RuntimeError(
            "Camera release failed."
        )

    print("\n===== RESOURCE VERIFICATION =====")

    print("Camera released:", not camera.is_open())
    print("Frame read failures:", camera.read_failures)
    print("Images saved: NO")
    print("Video recorded: NO")
    print("Emotion classification performed: NO")
    print("Dataset accessed: NO")
    print("Model retraining performed: NO")

    print("\n" + "=" * 65)
    print("LIVE FACE DETECTION DIAGNOSTICS COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
