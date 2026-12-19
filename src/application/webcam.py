"""Real-time webcam capture and camera resource management."""

import platform
import time

import cv2
import numpy as np

from src.application.config import (
    CAMERA_INDEX,
    CAMERA_WIDTH,
    CAMERA_HEIGHT,
    CAMERA_FPS,
    MIRROR_CAMERA,
    QUIT_KEY,
)


class Webcam:
    """Manage webcam initialization, frame capture and cleanup."""

    def __init__(
        self,
        index=CAMERA_INDEX,
        width=CAMERA_WIDTH,
        height=CAMERA_HEIGHT,
        fps=CAMERA_FPS,
    ):

        if not isinstance(index, int) or index < 0:
            raise ValueError("Invalid camera index.")

        if width <= 0 or height <= 0 or fps <= 0:
            raise ValueError("Invalid webcam configuration.")

        self.index = index
        self.width = width
        self.height = height
        self.fps = fps

        self._capture = None
        self._backend = None

        self.frames_read = 0
        self.read_failures = 0

    @staticmethod
    def _available_backends():
        """Return camera backends in preferred order."""

        backends = []

        if platform.system() == "Windows":

            if hasattr(cv2, "CAP_DSHOW"):
                backends.append(
                    ("DirectShow", cv2.CAP_DSHOW)
                )

            if hasattr(cv2, "CAP_MSMF"):
                backends.append(
                    ("Media Foundation", cv2.CAP_MSMF)
                )

        backends.append(
            ("Automatic", cv2.CAP_ANY)
        )

        return backends

    @staticmethod
    def _valid_frame(frame):
        """Check that a captured BGR frame is usable."""

        return (
            isinstance(frame, np.ndarray)
            and frame.size > 0
            and frame.ndim == 3
            and frame.shape[2] == 3
            and frame.dtype == np.uint8
        )

    def open(self):
        """Open the camera using an available backend."""

        if self.is_open():
            return self

        self.release()

        errors = []

        for name, backend in self._available_backends():

            print(f"Trying camera backend: {name}")

            capture = None
            accepted = False

            try:

                capture = cv2.VideoCapture(
                    self.index,
                    backend,
                )

                if not capture.isOpened():

                    errors.append(
                        f"{name}: unable to open camera"
                    )

                    continue

                capture.set(
                    cv2.CAP_PROP_FRAME_WIDTH,
                    self.width,
                )

                capture.set(
                    cv2.CAP_PROP_FRAME_HEIGHT,
                    self.height,
                )

                capture.set(
                    cv2.CAP_PROP_FPS,
                    self.fps,
                )

                capture.set(
                    cv2.CAP_PROP_BUFFERSIZE,
                    1,
                )

                for _ in range(10):

                    success, frame = capture.read()

                    if success and self._valid_frame(frame):

                        self._capture = capture
                        self._backend = name

                        self.frames_read = 0
                        self.read_failures = 0

                        accepted = True

                        print(
                            f"Camera initialized using {name}."
                        )

                        return self

                    time.sleep(0.1)

                errors.append(
                    f"{name}: no valid startup frame"
                )

            except cv2.error as error:

                errors.append(
                    f"{name}: {error}"
                )

            finally:

                if capture is not None and not accepted:
                    capture.release()

        raise RuntimeError(
            "Unable to initialize webcam. "
            "Check Windows camera permissions and close "
            "other applications using the camera.\n"
            + "\n".join(errors)
        )

    def is_open(self):
        """Return whether the webcam is currently open."""

        return (
            self._capture is not None
            and self._capture.isOpened()
        )

    def read(self):
        """Capture a frame with limited automatic retries."""

        if not self.is_open():
            raise RuntimeError("Webcam is not open.")

        for _ in range(3):

            try:

                success, frame = self._capture.read()

            except cv2.error:

                success = False
                frame = None

            if success and self._valid_frame(frame):

                self.frames_read += 1

                return frame

            self.read_failures += 1

            time.sleep(0.03)

        raise RuntimeError(
            "Unable to capture a valid webcam frame. "
            "The camera may have been disconnected."
        )

    def get_camera_info(self):
        """Return the camera's reported configuration."""

        if not self.is_open():
            raise RuntimeError("Webcam is not open.")

        return {
            "camera_index": self.index,
            "backend": self._backend,
            "width": int(
                self._capture.get(
                    cv2.CAP_PROP_FRAME_WIDTH
                )
            ),
            "height": int(
                self._capture.get(
                    cv2.CAP_PROP_FRAME_HEIGHT
                )
            ),
            "reported_fps": round(
                self._capture.get(
                    cv2.CAP_PROP_FPS
                ),
                2,
            ),
        }

    def release(self):
        """Release the camera safely."""

        if self._capture is not None:

            self._capture.release()

            self._capture = None

        self._backend = None

    def __enter__(self):
        """Open the webcam when entering a context manager."""

        return self.open()

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):
        """Release camera resources when leaving the context."""

        self.release()

        return False


def draw_preview(frame, fps, frame_count):
    """Render a diagnostic live camera preview."""

    preview = frame.copy()

    height, width = preview.shape[:2]

    overlay = preview.copy()

    cv2.rectangle(
        overlay,
        (0, 0),
        (width, 65),
        (23, 20, 17),
        -1,
    )

    cv2.rectangle(
        overlay,
        (0, height - 45),
        (width, height),
        (23, 20, 17),
        -1,
    )

    cv2.addWeighted(
        overlay,
        0.8,
        preview,
        0.2,
        0,
        preview,
    )

    cv2.circle(
        preview,
        (24, 23),
        6,
        (100, 230, 100),
        -1,
    )

    cv2.putText(
        preview,
        "LIVE CAMERA",
        (40, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        preview,
        "FER2013 | CAMERA DIAGNOSTICS",
        (18, 53),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (190, 190, 190),
        1,
        cv2.LINE_AA,
    )

    cv2.putText(
        preview,
        f"{fps:.1f} FPS",
        (max(10, width - 135), 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (100, 230, 100),
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        preview,
        f"{width} x {height} | Frames: {frame_count}",
        (15, height - 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )

    cv2.putText(
        preview,
        "Q / ESC  Exit",
        (max(10, width - 135), height - 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )

    return preview


def main():
    """Run an interactive webcam verification session."""

    print("=" * 65)
    print("MEMBER 4 - LIVE WEBCAM VERIFICATION")
    print("=" * 65)

    print("OpenCV:", cv2.__version__)
    print("Camera index:", CAMERA_INDEX)
    print("Requested resolution:", CAMERA_WIDTH, CAMERA_HEIGHT)
    print("Requested FPS:", CAMERA_FPS)

    camera = Webcam()

    window = "FER2013 - Webcam Verification"

    frames = 0
    fps = 0.0
    start = None
    duration = 0.0

    try:

        with camera:

            print("\nTEST 1 PASSED: Webcam initialization")

            info = camera.get_camera_info()

            print("\n===== CAMERA INFORMATION =====")

            for key, value in info.items():
                print(f"{key}: {value}")

            frame = camera.read()

            if not camera._valid_frame(frame):
                raise RuntimeError("Invalid webcam frame.")

            print("\nTEST 2 PASSED: Actual frame capture")

            print("Frame shape:", frame.shape)
            print("Frame datatype:", frame.dtype)

            gray = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY,
            )

            if gray.shape != frame.shape[:2]:
                raise RuntimeError(
                    "Grayscale conversion failed."
                )

            print("TEST 3 PASSED: Grayscale conversion")

            mirrored = cv2.flip(frame, 1)

            if not np.array_equal(
                mirrored,
                frame[:, ::-1],
            ):
                raise RuntimeError(
                    "Frame mirroring failed."
                )

            print("TEST 4 PASSED: Frame mirroring")

            cv2.namedWindow(
                window,
                cv2.WINDOW_NORMAL,
            )

            cv2.resizeWindow(
                window,
                800,
                600,
            )

            print("\n===== LIVE CAMERA PREVIEW =====")
            print("Keep the preview open for 15-20 seconds.")
            print("Press Q or ESC to exit.")
            print("No images or videos will be saved.")

            start = time.perf_counter()
            previous = start

            while True:

                frame = camera.read()

                if MIRROR_CAMERA:

                    frame = cv2.flip(
                        frame,
                        1,
                    )

                now = time.perf_counter()

                interval = now - previous

                previous = now

                if interval > 0:

                    current_fps = 1.0 / interval

                    if frames == 0:
                        fps = current_fps
                    else:
                        fps = (
                            0.9 * fps
                            + 0.1 * current_fps
                        )

                frames += 1

                preview = draw_preview(
                    frame,
                    fps,
                    frames,
                )

                cv2.imshow(
                    window,
                    preview,
                )

                key = cv2.waitKey(1) & 0xFF

                if key in (
                    ord(QUIT_KEY),
                    ord(QUIT_KEY.upper()),
                    27,
                ):
                    break

                if cv2.getWindowProperty(
                    window,
                    cv2.WND_PROP_VISIBLE,
                ) < 1:
                    break

    except KeyboardInterrupt:

        print("\nCamera test interrupted.")

    finally:

        if start is not None:
            duration = time.perf_counter() - start

        camera.release()

        cv2.destroyAllWindows()

    if frames < 10:
        raise RuntimeError(
            "Insufficient frames for continuous capture verification."
        )

    print("\nTEST 5 PASSED: Continuous frame capture")
    print("TEST 6 PASSED: Live preview rendering")

    if camera.is_open():
        raise RuntimeError("Camera release failed.")

    print("TEST 7 PASSED: Camera resource cleanup")

    print("\n" + "=" * 65)
    print("WEBCAM SESSION SUMMARY")
    print("=" * 65)

    print("Frames processed:", frames)
    print("Duration:", round(duration, 2), "seconds")

    if duration > 0:

        print(
            "Average preview FPS:",
            round(frames / duration, 2),
        )

    print("Frame read failures:", camera.read_failures)
    print("Camera released:", not camera.is_open())

    print("Images saved: NO")
    print("Video recorded: NO")
    print("Model inference performed: NO")
    print("Dataset accessed: NO")

    print("\n" + "=" * 65)
    print("ALL 7 WEBCAM TESTS PASSED")
    print("=" * 65)


if __name__ == "__main__":
    main()
