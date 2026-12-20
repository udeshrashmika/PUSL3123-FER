"""Launch with python -m src.application.main from the repository root."""

import time
import argparse
from dataclasses import replace
import numpy as np
from collections import deque

import cv2

from .display import ApplicationDisplay


def detect_scaled(frame, detector, width):
    """Use a smaller image only for detection. Return native-frame coordinates."""
    h, w = frame.shape[:2]
    if width <= 0 or w <= width:
        return detector.detect(frame)
    height = max(1, round(h * width / w))
    small = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    sx, sy = w / width, h / height
    found = []
    for face in detector.detect(small):
        x, y, bw, bh = face.box
        left, top = round(x * sx), round(y * sy)
        right, bottom = round((x + bw) * sx), round((y + bh) * sy)
        found.append(
            replace(
                face,
                x=left,
                y=top,
                width=right - left,
                height=bottom - top,
                landmarks=tuple((u * sx, v * sy) for u, v in face.landmarks),
            )
        )
    return found


def analyze(frame, detector, predictor, tracker, width=0):
    """Clear visible predictions immediately on an empty detection."""
    start = time.perf_counter()
    faces = detect_scaled(frame, detector, width)
    detection_ms = (time.perf_counter() - start) * 1000
    if not faces:
        tracker.update([], [])
        return [], detection_ms, 0.0
    gray = detector.to_grayscale(frame)
    crops = [detector.crop_face(gray, face) for face in faces]
    start = time.perf_counter()
    predictions = predictor.predict_batch(crops)
    cnn_ms = (time.perf_counter() - start) * 1000
    return tracker.update(faces, predictions), detection_ms, cnn_ms


def run_application(fast=False, threads=2):
    from .config import WINDOW_TITLE, MIRROR_CAMERA
    from .webcam import Webcam
    from .face_detector import FaceDetector
    from .emotion_predictor import EmotionPredictor
    from .face_tracker import FaceTracker

    from .config import MIN_FACE_SIZE, CAMERA_WIDTH
    import torch

    cv2.setNumThreads(threads)
    width = 416 if fast else 0
    stats = deque(maxlen=1800)
    print("Detector input width:", width or "native", "CPU threads:", threads)
    print("Loading YuNet and the frozen CNN on CPU...")
    minimum = round(MIN_FACE_SIZE * width / CAMERA_WIDTH) if fast else MIN_FACE_SIZE
    detector, predictor = FaceDetector(min_size=minimum), EmotionPredictor()
    torch.set_num_threads(threads)
    tracker, camera, ui = FaceTracker(), Webcam(), ApplicationDisplay()
    actions = deque()
    frames = predictions = 0
    fps = active = 0.0
    started = previous = None
    cycle = False

    def click(event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONUP:
            action = ui.action(x, y)
            if action:
                actions.append(action)

    try:
        cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_TITLE, 1120, 630)
        cv2.setMouseCallback(WINDOW_TITLE, click)
        actions.append("camera")
        while True:
            if actions:
                action = actions.popleft()
                if action == "exit":
                    break
                if action == "next":
                    cycle = True
                if action == "camera":
                    tracker.reset()
                    fps = 0.0
                    previous = None
                    if camera.is_open():
                        active += time.perf_counter() - started
                        started = None
                        camera.release()
                    else:
                        try:
                            camera.open()
                            started = time.perf_counter()
                        except (RuntimeError, cv2.error) as error:
                            camera.release()
                            print(error, "Press C to retry.")
            frame, tracks, detect_ms, cnn_ms = None, [], 0.0, 0.0
            if camera.is_open():
                try:
                    before_read = time.perf_counter()
                    frame = camera.read()
                    read_ms = 1000 * (time.perf_counter() - before_read)
                except (RuntimeError, cv2.error) as error:
                    print(error, "Press C to retry.")
                    active += time.perf_counter() - started
                    started = None
                    camera.release()
                    tracker.reset()
                if frame is not None:
                    if MIRROR_CAMERA:
                        frame = cv2.flip(frame, 1)
                    tracks, detect_ms, cnn_ms = analyze(
                        frame, detector, predictor, tracker, width
                    )
                    frames += 1
                    predictions += len(tracks)
                    now = time.perf_counter()
                    if previous is not None and now > previous:
                        rate = 1 / (now - previous)
                        fps = rate if not fps else fps * 0.9 + rate * 0.1
                    previous = now
            render_start = time.perf_counter()
            screen = ui.render(frame, tracks, fps, detect_ms, cnn_ms, cycle)
            cycle = False
            render_ms = (time.perf_counter() - render_start) * 1000
            show_start = time.perf_counter()
            cv2.imshow(WINDOW_TITLE, screen)
            key = cv2.waitKey(1 if frame is not None else 60) & 255
            if frame is not None:
                stats.append(
                    (
                        read_ms,
                        detect_ms,
                        cnn_ms,
                        render_ms,
                        (time.perf_counter() - show_start) * 1000,
                    )
                )
            if key in (27, ord("q"), ord("Q")):
                break
            if key in (ord("c"), ord("C")):
                actions.append("camera")
            elif key == 9:
                actions.append("next")
            if cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        print("Interrupted")
    finally:
        if started is not None:
            active += time.perf_counter() - started
        camera.release()
        cv2.destroyAllWindows()
        print("Frames:", frames, "Predictions:", predictions)
        print("Average active FPS:", round(frames / active, 2) if active else 0)
        print("Camera released:", not camera.is_open())
        if stats:
            print("Stage timings (last", len(stats), "frames, milliseconds)")
            for name, times in zip(
                ("Camera read", "YuNet", "CNN when used", "Dashboard", "Show + events"),
                np.asarray(stats).T,
            ):
                if name.startswith("CNN"):
                    times = times[times > 0]
                if len(times):
                    print(
                        f"{name:15} mean {times.mean():6.2f}   p95 {np.percentile(times,95):6.2f}"
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Detect at 416px wide, classify native crops",
    )
    parser.add_argument("--threads", type=int, choices=(1, 2, 3, 4), default=2)
    args = parser.parse_args()
    run_application(args.fast, args.threads)
