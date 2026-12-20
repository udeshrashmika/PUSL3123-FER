import cv2
import numpy as np


class ApplicationDisplay:
    """Display live webcam frames and facial expression predictions."""

    WIDTH = 640
    HEIGHT = 480

    def __init__(self):
        pass

    def action(self, x, y):
        return None

    def render(
        self,
        frame,
        tracks,
        fps=0,
        detect_ms=0,
        cnn_ms=0,
        cycle=False,
    ):

        if frame is None:

            screen = np.zeros(
                (self.HEIGHT, self.WIDTH, 3),
                dtype=np.uint8,
            )

            cv2.putText(
                screen,
                "Camera off - Press C to start",
                (35, self.HEIGHT // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            return screen

        screen = frame.copy()

        height, width = screen.shape[:2]

        if not tracks:

            cv2.putText(
                screen,
                "No face detected",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 200, 255),
                2,
                cv2.LINE_AA,
            )

            return screen

        for track in tracks:

            x, y, w, h = track.box

            x1 = max(0, int(x))
            y1 = max(0, int(y))

            x2 = min(width - 1, int(x + w))
            y2 = min(height - 1, int(y + h))

            if x2 <= x1 or y2 <= y1:
                continue

            if track.is_confident:

                color = (0, 255, 0)

                label = (
                    f"{track.display_label}: "
                    f"{track.confidence_percentage:.1f}%"
                )

            else:

                color = (0, 200, 255)

                label = "Uncertain"

            cv2.rectangle(
                screen,
                (x1, y1),
                (x2, y2),
                color,
                2,
            )

            text_size, baseline = cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                2,
            )

            text_width, text_height = text_size

            text_x = max(
                0,
                min(x1, width - text_width - 5),
            )

            text_y = (
                y1 - 10
                if y1 > text_height + 10
                else y1 + text_height + 10
            )

            text_y = min(
                text_y,
                height - baseline - 2,
            )

            cv2.putText(
                screen,
                label,
                (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
                cv2.LINE_AA,
            )

        return screen
