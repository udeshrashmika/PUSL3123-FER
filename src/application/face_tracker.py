"""Short-term face tracking and facial expression stabilization."""

from dataclasses import dataclass

import numpy as np

from src.application.config import (
    CLASS_NAMES,
    MAX_FACES,
    MIN_PREDICTION_CONFIDENCE,
    NUM_CLASSES,
    SMOOTHING_ALPHA,
)


@dataclass(frozen=True)
class TrackedFace:
    """Represent a currently visible tracked facial region."""

    track_id: int
    box: tuple
    detection_confidence: float
    probabilities: tuple
    class_index: int
    confidence: float
    is_confident: bool
    visible_frames: int

    @property
    def label(self):

        return CLASS_NAMES[self.class_index]

    @property
    def display_label(self):

        if not self.is_confident:
            return "Uncertain"

        return self.label.capitalize()

    @property
    def confidence_percentage(self):

        return self.confidence * 100.0

    @property
    def probability_map(self):

        return dict(
            zip(CLASS_NAMES, self.probabilities)
        )


@dataclass
class _Track:
    """Maintain temporary tracking state between adjacent frames."""

    track_id: int
    raw_box: tuple
    smooth_box: np.ndarray
    probabilities: np.ndarray
    class_index: int
    visible_frames: int = 1
    missed_frames: int = 0


def intersection_over_union(box_a, box_b):
    """Calculate overlap between two rectangular facial regions."""

    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b

    if min(aw, ah, bw, bh) <= 0:
        return 0.0

    x1 = max(ax, bx)
    y1 = max(ay, by)

    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)

    intersection = (
        max(0, x2 - x1)
        * max(0, y2 - y1)
    )

    union = (
        aw * ah
        + bw * bh
        - intersection
    )

    if union <= 0:
        return 0.0

    return float(intersection / union)


class FaceTracker:
    """Track detections without storing biometric identity information."""

    def __init__(
        self,
        probability_alpha=SMOOTHING_ALPHA,
        box_alpha=0.45,
        minimum_iou=0.30,
        max_missed_frames=5,
        switch_margin=0.08,
        confidence_threshold=MIN_PREDICTION_CONFIDENCE,
    ):

        if not 0 < probability_alpha <= 1:

            raise ValueError(
                "Invalid probability smoothing coefficient."
            )

        if not 0 < box_alpha <= 1:

            raise ValueError(
                "Invalid bounding box smoothing coefficient."
            )

        if not 0 < minimum_iou <= 1:

            raise ValueError(
                "Invalid tracking IoU threshold."
            )

        if (
            not isinstance(max_missed_frames, int)
            or max_missed_frames < 0
        ):

            raise ValueError(
                "Invalid maximum missed frame count."
            )

        if not 0 <= switch_margin <= 1:

            raise ValueError(
                "Invalid label switching margin."
            )

        if not 0 <= confidence_threshold <= 1:

            raise ValueError(
                "Invalid prediction confidence threshold."
            )

        self.probability_alpha = float(
            probability_alpha
        )

        self.box_alpha = float(box_alpha)

        self.minimum_iou = float(minimum_iou)

        self.max_missed_frames = max_missed_frames

        self.switch_margin = float(switch_margin)

        self.confidence_threshold = float(
            confidence_threshold
        )

        self._tracks = {}

        self._next_id = 1

    @property
    def active_track_count(self):

        return len(self._tracks)

    def reset(self):
        """Clear all temporary tracking information."""

        self._tracks.clear()

        self._next_id = 1

    @staticmethod
    def _validate_probabilities(probabilities):

        values = np.asarray(
            probabilities,
            dtype=np.float64,
        )

        if values.shape != (NUM_CLASSES,):

            raise ValueError(
                "Expected seven expression probabilities."
            )

        if not np.isfinite(values).all():

            raise ValueError(
                "Non-finite expression probabilities."
            )

        if np.any(values < 0) or np.any(values > 1):

            raise ValueError(
                "Invalid expression probability range."
            )

        if not np.isclose(
            values.sum(),
            1.0,
            atol=1e-5,
            rtol=0.0,
        ):

            raise ValueError(
                "Probability distribution must sum to one."
            )

        return values / values.sum()

    def _create_track(self, face, probabilities):

        track_id = self._next_id

        self._next_id += 1

        track = _Track(
            track_id=track_id,
            raw_box=tuple(face.box),
            smooth_box=np.asarray(
                face.box,
                dtype=np.float64,
            ),
            probabilities=probabilities.copy(),
            class_index=int(
                np.argmax(probabilities)
            ),
        )

        self._tracks[track_id] = track

        return track

    def _update_track(
        self,
        track,
        face,
        probabilities,
    ):

        current_box = np.asarray(
            face.box,
            dtype=np.float64,
        )

        if track.missed_frames > 0:

            track.smooth_box = current_box.copy()

            track.probabilities = probabilities.copy()

            track.class_index = int(
                np.argmax(probabilities)
            )

        else:

            track.smooth_box = (
                self.box_alpha * current_box
                + (1.0 - self.box_alpha)
                * track.smooth_box
            )

            track.probabilities = (
                self.probability_alpha
                * probabilities
                + (1.0 - self.probability_alpha)
                * track.probabilities
            )

            track.probabilities /= (
                track.probabilities.sum()
            )

            candidate = int(
                np.argmax(track.probabilities)
            )

            previous = track.class_index

            candidate_score = float(
                track.probabilities[candidate]
            )

            previous_score = float(
                track.probabilities[previous]
            )

            if candidate != previous:

                if (
                    candidate_score
                    >= previous_score + self.switch_margin
                    or previous_score
                    < self.confidence_threshold
                ):

                    track.class_index = candidate

        track.raw_box = tuple(face.box)

        track.visible_frames += 1

        track.missed_frames = 0

        return track

    def _match(self, faces):
        """Assign each detection to at most one existing track."""

        candidates = []

        for face_index, face in enumerate(faces):

            for track_id, track in self._tracks.items():

                overlap = intersection_over_union(
                    face.box,
                    track.raw_box,
                )

                if overlap >= self.minimum_iou:

                    candidates.append(
                        (
                            -overlap,
                            track.missed_frames,
                            face_index,
                            track_id,
                        )
                    )

        candidates.sort()

        matched = {}

        used_tracks = set()

        for _, _, face_index, track_id in candidates:

            if face_index in matched:
                continue

            if track_id in used_tracks:
                continue

            matched[face_index] = track_id

            used_tracks.add(track_id)

        return matched

    def _expire_missing_tracks(self, matched_ids):

        expired = []

        for track_id, track in self._tracks.items():

            if track_id not in matched_ids:

                track.missed_frames += 1

                if (
                    track.missed_frames
                    > self.max_missed_frames
                ):

                    expired.append(track_id)

        for track_id in expired:

            del self._tracks[track_id]

    def _result(self, track, face):

        box = tuple(
            int(round(value))
            for value in track.smooth_box
        )

        confidence = float(
            track.probabilities[
                track.class_index
            ]
        )

        return TrackedFace(
            track_id=track.track_id,
            box=box,
            detection_confidence=float(
                face.confidence
            ),
            probabilities=tuple(
                float(value)
                for value in track.probabilities
            ),
            class_index=track.class_index,
            confidence=confidence,
            is_confident=(
                confidence
                >= self.confidence_threshold
            ),
            visible_frames=track.visible_frames,
        )

    def update(self, faces, predictions):
        """Return stabilized results for currently visible faces only."""

        if len(faces) != len(predictions):

            raise ValueError(
                "Face and prediction counts differ."
            )

        if len(faces) > MAX_FACES:

            raise ValueError(
                "Maximum simultaneous face count exceeded."
            )

        probabilities = [
            self._validate_probabilities(
                prediction.probabilities
            )
            for prediction in predictions
        ]

        for face in faces:

            if (
                len(face.box) != 4
                or not np.isfinite(face.box).all()
                or face.box[2] <= 0
                or face.box[3] <= 0
            ):

                raise ValueError(
                    "Invalid facial bounding box."
                )

        matches = self._match(faces)

        self._expire_missing_tracks(
            set(matches.values())
        )

        visible = []

        for index, face in enumerate(faces):

            if index in matches:

                track = self._tracks[
                    matches[index]
                ]

                track = self._update_track(
                    track,
                    face,
                    probabilities[index],
                )

            else:

                track = self._create_track(
                    face,
                    probabilities[index],
                )

            visible.append(
                self._result(track, face)
            )

        return visible
