"""Real motion/audio candidates and conservative multimodal hit fusion."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from itertools import pairwise
from math import hypot
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol, runtime_checkable

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from badminton_highlight.domain import ParticipantTrack, SignalEvent, TrackObservation
from badminton_highlight.media import MediaError, probe_media
from badminton_highlight.model_identity import (
    VerifiedWeightSource,
)

_MOTION_FPS = 10.0
_AUDIO_SAMPLE_RATE = 16_000
_AUDIO_FRAME_S = 0.020
_AUDIO_FRAME_SAMPLES = int(_AUDIO_SAMPLE_RATE * _AUDIO_FRAME_S)


class SignalExtractionError(MediaError):
    """Raised when a signal decoder fails after media probing succeeded."""


class PersonDetectorError(RuntimeError):
    """A controlled optional-person-provider construction or inference failure."""


@dataclass(frozen=True)
class PersonCandidate:
    """A detector output in normalized full-source coordinates before association."""

    time_s: float
    bounds: tuple[float, float, float, float]
    confidence: float
    source: str
    action_strength: float = 0.0

    @property
    def center(self) -> tuple[float, float]:
        x, y, width, height = self.bounds
        return (x + width / 2, y + height / 2)


@dataclass(frozen=True)
class PersonDetection:
    """A detector-native pixel-space person box."""

    bounds: tuple[float, float, float, float]
    confidence: float
    source: str


@dataclass(frozen=True)
class MotionExtractionResult:
    events: tuple[SignalEvent, ...]
    participant_tracks: tuple[ParticipantTrack, ...]
    warnings: tuple[str, ...] = ()

    def __iter__(self) -> Iterator[SignalEvent]:
        return iter(self.events)

    def __len__(self) -> int:
        return len(self.events)

    def __getitem__(self, index: int) -> SignalEvent:
        return self.events[index]


class UltralyticsPersonDetector:
    """Lazy YOLO person-only detector; model construction happens on first use."""

    def __init__(
        self,
        model_name: str | Path = "yolo11n.pt",
        *,
        device: str = "cpu",
        model_factory: Callable[[str], object] | None = None,
        weight_source: VerifiedWeightSource | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self._model_factory = model_factory
        self.weight_source = weight_source
        self._model: object | None = None

    def _load(self) -> object:
        if self._model is None:
            factory = self._model_factory
            verified_source = self.weight_source
            if verified_source is not None:
                self._model = _construct_from_verified_source(
                    verified_source, factory or _construct_ultralytics_model
                )
            elif factory is not None:
                self._model = factory(str(self.model_name))
            else:
                raise RuntimeError(
                    "Ultralytics loading requires a verified weight source"
                )
        return self._model

    def detect(self, frame: np.ndarray) -> tuple[PersonDetection, ...]:
        try:
            results = self._load().predict(  # type: ignore[attr-defined]
                source=frame, verbose=False, device=self.device
            )
        except Exception as error:
            raise PersonDetectorError("person detector failed") from error
        if not results or getattr(results[0], "boxes", None) is None:
            return ()
        boxes = results[0].boxes
        coordinates = boxes.xyxy.cpu().numpy()
        classes = boxes.cls.cpu().numpy()
        confidences = boxes.conf.cpu().numpy()
        detections: list[PersonDetection] = []
        for raw, class_id, confidence in zip(coordinates, classes, confidences, strict=True):
            if int(class_id) != 0 or float(confidence) < 0.25:
                continue
            x1, y1, x2, y2 = (float(value) for value in raw)
            if x2 <= x1 or y2 <= y1:
                continue
            detections.append(
                PersonDetection((x1, y1, x2 - x1, y2 - y1), float(confidence), "yolo_person")
            )
        return tuple(detections)


def _construct_from_verified_source(
    source: VerifiedWeightSource, factory: Callable[[str], object]
) -> object:
    """Eagerly construct a model from an exact private ``.pt`` staging file."""
    model_name = source.model_name
    if Path(model_name).name != model_name or Path(model_name).suffix.lower() != ".pt":
        raise RuntimeError("verified Ultralytics model must use a logical .pt basename")
    with TemporaryDirectory(prefix="badminton-yolo-") as directory:
        staged_path = Path(directory) / model_name
        with source.open() as verified, staged_path.open("xb") as staged:
            while chunk := verified.read(1024 * 1024):
                staged.write(chunk)
            staged.flush()
            os.fsync(staged.fileno())
        staged_path.chmod(0o400)
        return factory(str(staged_path))


def _construct_ultralytics_model(path: str) -> object:
    """Import and eagerly construct the pinned Ultralytics model."""
    from ultralytics import YOLO

    return YOLO(path)


@dataclass
class _ActiveTrack:
    track_id: str
    candidates: list[PersonCandidate]
    last_frame_index: int
    velocity: tuple[float, float] = (0.0, 0.0)


def _intersection_over_union(
    left: tuple[float, float, float, float],
    right: tuple[float, float, float, float],
) -> float:
    lx, ly, lw, lh = left
    rx, ry, rw, rh = right
    overlap_w = max(0.0, min(lx + lw, rx + rw) - max(lx, rx))
    overlap_h = max(0.0, min(ly + lh, ry + rh) - max(ly, ry))
    intersection = overlap_w * overlap_h
    return intersection / max(lw * lh + rw * rh - intersection, 1e-9)


def associate_person_candidates(
    frames: Sequence[Sequence[PersonCandidate]],
    *,
    duration_s: float,
    sample_fps: float,
    max_occlusion_s: float = 0.35,
) -> MotionExtractionResult:
    """Associate all candidates with deterministic velocity/distance/IoU gates."""
    if duration_s <= 0 or sample_fps <= 0:
        raise ValueError("duration and sample fps must be positive")
    max_missing_frames = max(1, round(max_occlusion_s * sample_fps))
    active: list[_ActiveTrack] = []
    completed: list[_ActiveTrack] = []
    warnings: list[str] = []
    next_id = 1
    for frame_index, raw_frame_candidates in enumerate(frames):
        frame_candidates = tuple(
            sorted(
                raw_frame_candidates,
                key=lambda item: (
                    item.bounds,
                    item.source,
                    -item.confidence,
                    -item.action_strength,
                ),
            )
        )
        still_active: list[_ActiveTrack] = []
        for track in active:
            if frame_index - track.last_frame_index <= max_missing_frames + 1:
                still_active.append(track)
            else:
                completed.append(track)
        active = still_active
        costs = np.full((len(active), len(frame_candidates)), np.inf)
        for track_index, track in enumerate(active):
            previous = track.candidates[-1]
            elapsed = max(
                1.0 / sample_fps,
                frame_candidates[0].time_s - previous.time_s if frame_candidates else 1.0 / sample_fps,
            )
            predicted = (
                previous.center[0] + track.velocity[0] * elapsed,
                previous.center[1] + track.velocity[1] * elapsed,
            )
            for candidate_index, item in enumerate(frame_candidates):
                distance = hypot(item.center[0] - predicted[0], item.center[1] - predicted[1])
                iou = _intersection_over_union(previous.bounds, item.bounds)
                speed = hypot(
                    (item.center[0] - previous.center[0]) / elapsed,
                    (item.center[1] - previous.center[1]) / elapsed,
                )
                if distance > min(0.34, 0.12 + 0.11 * elapsed * sample_fps):
                    continue
                if speed > 3.0:
                    continue
                velocity_delta = hypot(
                    (item.center[0] - previous.center[0]) / elapsed - track.velocity[0],
                    (item.center[1] - previous.center[1]) / elapsed - track.velocity[1],
                )
                # At a crossing, the other participant can momentarily have the
                # higher IoU. Predicted position and velocity continuity must
                # therefore dominate raw overlap instead of swapping identities.
                cost = 6.0 * distance + 0.10 * (1.0 - iou) + 0.35 * velocity_delta
                costs[track_index, candidate_index] = cost
        assigned_tracks: set[int] = set()
        assigned_candidates: set[int] = set()
        ambiguous_candidates: set[int] = set()
        assignments: list[tuple[int, int]] = []
        for candidate_index in range(len(frame_candidates)):
            finite_costs = sorted(
                float(value) for value in costs[:, candidate_index] if np.isfinite(value)
            )
            if len(finite_costs) >= 2 and finite_costs[1] - finite_costs[0] < 0.25:
                ambiguous_candidates.add(candidate_index)
                warnings.append(
                    "participant association ambiguous during merge or split; "
                    "uncertain observations were not assigned"
                )
        if active:
            unmatched_cost = 1.35
            augmented = np.full(
                (len(active), len(frame_candidates) + len(active)),
                unmatched_cost,
            )
            if frame_candidates:
                augmented[:, : len(frame_candidates)] = np.where(
                    np.isfinite(costs), costs, 1e6
                )
            rows, columns = linear_sum_assignment(augmented)
            baseline = float(augmented[rows, columns].sum())
            for track_index, column in zip(rows, columns, strict=True):
                candidate_index = int(column)
                if (
                    candidate_index >= len(frame_candidates)
                    or candidate_index in ambiguous_candidates
                    or not np.isfinite(costs[track_index, candidate_index])
                    or costs[track_index, candidate_index] >= unmatched_cost
                ):
                    continue
                alternative = augmented.copy()
                alternative[track_index, candidate_index] = 1e6
                alt_rows, alt_columns = linear_sum_assignment(alternative)
                margin = float(alternative[alt_rows, alt_columns].sum()) - baseline
                if margin < 0.12:
                    ambiguous_candidates.add(candidate_index)
                    warnings.append(
                        "participant association ambiguous during merge or split; "
                        "uncertain observations were not assigned"
                    )
                    continue
                assignments.append((int(track_index), candidate_index))
        for track_index, candidate_index in assignments:
            track = active[track_index]
            item = frame_candidates[candidate_index]
            previous = track.candidates[-1]
            elapsed = max(item.time_s - previous.time_s, 1.0 / sample_fps)
            observed_velocity = (
                (item.center[0] - previous.center[0]) / elapsed,
                (item.center[1] - previous.center[1]) / elapsed,
            )
            if len(track.candidates) == 1:
                track.velocity = observed_velocity
            else:
                track.velocity = (
                    0.65 * track.velocity[0] + 0.35 * observed_velocity[0],
                    0.65 * track.velocity[1] + 0.35 * observed_velocity[1],
                )
            track.candidates.append(item)
            track.last_frame_index = frame_index
            assigned_tracks.add(track_index)
            assigned_candidates.add(candidate_index)
        for candidate_index, item in enumerate(frame_candidates):
            if candidate_index in assigned_candidates or candidate_index in ambiguous_candidates:
                continue
            track = _ActiveTrack(f"participant-{next_id:04d}", [item], frame_index)
            next_id += 1
            active.append(track)
    completed.extend(active)
    summaries: list[ParticipantTrack] = []
    events: list[SignalEvent] = []
    for track in completed:
        observations = tuple(
            TrackObservation(item.time_s, item.bounds, item.confidence, item.source)
            for item in track.candidates
        )
        first_frame = round(track.candidates[0].time_s * sample_fps)
        last_frame = round(track.candidates[-1].time_s * sample_fps)
        expected = max(1, last_frame - first_frame + 1)
        continuity = min(1.0, len(observations) / expected)
        coverage = min(1.0, len(observations) / max(1, round(duration_s * sample_fps)))
        confidence = float(np.clip(
            np.mean([item.confidence for item in track.candidates]) * (0.6 + 0.4 * continuity),
            0.0,
            1.0,
        ))
        source_set = {item.source for item in track.candidates}
        source = next(iter(source_set)) if len(source_set) == 1 else "mixed"
        summaries.append(
            ParticipantTrack(
                track.track_id,
                observations,
                len(observations),
                continuity,
                coverage,
                source,
                confidence,
            )
        )
        strengths = np.asarray([item.action_strength for item in track.candidates])
        positive = strengths[strengths > 0]
        if positive.size == 0:
            continue
        threshold = max(
            0.12,
            float(np.median(positive) + 0.75 * np.median(np.abs(positive - np.median(positive)))),
        )
        for index, strength in enumerate(strengths):
            if strength < threshold or not _local_peak(strengths, index):
                continue
            events.append(
                SignalEvent(
                    "person_action",
                    track.candidates[index].time_s,
                    float(np.clip(0.45 + 0.20 * strength, 0.45, 0.95)),
                    track.track_id,
                    float(strength),
                    "motion",
                )
            )
    summaries.sort(key=lambda item: item.track_id)
    events.sort(key=lambda item: (item.time_s, item.actor_id or ""))
    return MotionExtractionResult(
        tuple(events), tuple(summaries), tuple(dict.fromkeys(warnings))
    )


@runtime_checkable
class PoseProvider(Protocol):
    """Optional pose event source; the base package never requires an ML runtime."""

    def extract(
        self,
        path: Path,
        start_s: float,
        end_s: float,
        roi: tuple[int, int, int, int],
    ) -> tuple[SignalEvent, ...]: ...


class UltralyticsPoseProvider:
    """Lazy optional Ultralytics adapter.

    Importing :mod:`badminton_highlight.signals` therefore remains safe without
    the ``ml`` extra. Pose semantics are intentionally left to a later model
    integration instead of fabricating joint coordinates.
    """

    def __init__(self, model_name: str = "yolo11n-pose.pt") -> None:
        self.model_name = model_name

    def extract(
        self,
        path: Path,
        start_s: float,
        end_s: float,
        roi: tuple[int, int, int, int],
    ) -> tuple[SignalEvent, ...]:
        try:
            from ultralytics import YOLO  # type: ignore[import-not-found]
        except ModuleNotFoundError as error:
            raise RuntimeError(
                "Ultralytics pose is unavailable; install the ml extra to enable it"
            ) from error
        return _extract_pose_swing_events(
            YOLO(self.model_name), path, start_s, end_s, roi
        )


def _validate_window(start_s: float, end_s: float, duration_s: float) -> None:
    if not np.isfinite(start_s) or not np.isfinite(end_s):
        raise ValueError("start_s and end_s must be finite")
    if start_s < 0:
        raise ValueError("start_s must be non-negative")
    if end_s <= start_s:
        raise ValueError("end_s must be greater than start_s")
    if start_s >= duration_s or end_s > duration_s + 1e-3:
        raise ValueError("start_s/end_s must lie within the media duration")


def _validate_roi(
    roi: tuple[int, int, int, int], width: int, height: int
) -> tuple[int, int, int, int]:
    x, y, roi_width, roi_height = roi
    if x < 0 or y < 0 or roi_width <= 0 or roi_height <= 0:
        raise ValueError("ROI must have non-negative origin and positive size")
    if x + roi_width > width or y + roi_height > height:
        raise ValueError("ROI extends outside the video frame")
    return roi


def _extract_pose_swing_events(
    model: object,
    path: Path,
    start_s: float,
    end_s: float,
    roi: tuple[int, int, int, int],
    *,
    fps: float = _MOTION_FPS,
) -> tuple[SignalEvent, ...]:
    """Map real COCO wrist keypoint displacement to conservative pose swings."""
    info = probe_media(path)
    _validate_window(start_s, end_s, info.duration_s)
    x, y, roi_width, roi_height = _validate_roi(roi, info.width, info.height)
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise MediaError(f"failed to open video for pose extraction: {path}")
    capture.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000.0)
    next_sample = start_s
    samples: list[tuple[float, np.ndarray | None, float | None]] = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            position_s = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if position_s + 1e-6 < next_sample:
                continue
            if position_s >= end_s:
                break
            crop = frame[y : y + roi_height, x : x + roi_width]
            results = model.predict(source=crop, verbose=False)  # type: ignore[attr-defined]
            keypoints = None
            if results and getattr(results[0], "keypoints", None) is not None:
                raw = results[0].keypoints.xy.cpu().numpy()
                if raw.ndim == 3 and raw.shape[0] and raw.shape[1] >= 13:
                    # Prefer the most visible/largest person; keep the actor label generic.
                    body_sizes = np.linalg.norm(raw[:, 11] - raw[:, 5], axis=1) + np.linalg.norm(
                        raw[:, 12] - raw[:, 6], axis=1
                    )
                    person = raw[int(np.argmax(body_sizes))]
                    required = person[[5, 6, 9, 10, 11, 12]]
                    if np.all(np.isfinite(required)) and np.all(required != 0):
                        wrist = np.mean(person[[9, 10]], axis=0)
                        torso = max(float(np.mean(body_sizes) / 2.0), 1.0)
                        keypoints = wrist
                        samples.append((position_s, keypoints, torso))
                    else:
                        samples.append((position_s, None, None))
                else:
                    samples.append((position_s, None, None))
            else:
                samples.append((position_s, None, None))
            next_sample += 1.0 / fps
    finally:
        capture.release()

    strengths = np.zeros(len(samples), dtype=np.float64)
    for index in range(1, len(samples)):
        _, previous_wrist, previous_scale = samples[index - 1]
        _, wrist, scale = samples[index]
        if previous_wrist is None or wrist is None or previous_scale is None or scale is None:
            continue
        strengths[index] = float(
            np.linalg.norm(wrist - previous_wrist) / max((previous_scale + scale) / 2.0, 1.0)
        )
    events: list[SignalEvent] = []
    for index, strength in enumerate(strengths):
        if strength < 0.45 or not _local_peak(strengths, index):
            continue
        events.append(
            SignalEvent(
                "swing",
                samples[index][0],
                float(np.clip(0.45 + 0.18 * strength, 0.45, 0.95)),
                actor_id="person-0",
                value=float(strength),
                source="pose",
            )
        )
    return tuple(events)


def _robust_z(values: np.ndarray, radius: int) -> np.ndarray:
    """Return local median/MAD z-scores without treating silence as certainty."""
    scores = np.zeros_like(values, dtype=np.float64)
    for index in range(len(values)):
        window = values[max(0, index - radius) : min(len(values), index + radius + 1)]
        median = float(np.median(window))
        mad = float(np.median(np.abs(window - median)))
        scale = max(1.4826 * mad, float(np.std(window)) * 0.25, 1e-9)
        scores[index] = (float(values[index]) - median) / scale
    return scores


def _local_peak(values: np.ndarray, index: int) -> bool:
    left = values[index - 1] if index else -np.inf
    right = values[index + 1] if index + 1 < len(values) else -np.inf
    return bool(values[index] >= left and values[index] > right)


def extract_motion_events(
    path: Path,
    start_s: float,
    end_s: float,
    roi: tuple[int, int, int, int],
    *,
    fps: float = _MOTION_FPS,
    person_detector: object | None = None,
    require_person_detector: bool = False,
) -> MotionExtractionResult:
    """Extract local person-action candidates after removing global ROI motion."""
    info = probe_media(path)
    _validate_window(start_s, end_s, info.duration_s)
    x, y, roi_width, roi_height = _validate_roi(roi, info.width, info.height)
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive")

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise MediaError(f"failed to open video for motion extraction: {path}")
    capture.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000.0)
    sample_step = 1.0 / fps
    next_sample = start_s
    grays: list[np.ndarray] = []
    crops: list[np.ndarray] = []
    times: list[float] = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            position_s = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if position_s <= 0:
                position_s = start_s + len(times) / max(info.frame_rate, fps)
            if position_s + 1e-6 < next_sample:
                continue
            if position_s >= end_s:
                break
            crop = frame[y : y + roi_height, x : x + roi_width]
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            crops.append(crop)
            grays.append(cv2.GaussianBlur(gray, (5, 5), 0))
            times.append(max(start_s, min(position_s, end_s)))
            next_sample += sample_step
    finally:
        capture.release()

    if require_person_detector and not crops:
        raise PersonDetectorError("person detector received no decodable frames")

    detector_results: list[tuple[PersonDetection, ...]] | None = None
    warnings: list[str] = []
    if person_detector is not None:
        detector_crops = crops[1:]
        if require_person_detector and len(crops) == 1:
            detector_crops = crops
        try:
            detector_results = [
                tuple(person_detector.detect(crop))  # type: ignore[attr-defined]
                for crop in detector_crops
            ]
        except RuntimeError as error:
            if require_person_detector:
                if isinstance(error, PersonDetectorError):
                    raise
                raise PersonDetectorError("person detector failed") from error
            warnings.append(
                "YOLO person detection unavailable; using motion-component fallback"
            )
    if detector_results is None:
        warnings.append("person detection uses motion-component fallback")
    if len(grays) < 3:
        return MotionExtractionResult((), (), tuple(warnings))

    candidate_frames: list[tuple[PersonCandidate, ...]] = []
    for frame_index, (previous, current) in enumerate(pairwise(grays)):
        flow = cv2.calcOpticalFlowFarneback(
            previous, current, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )
        global_vector = np.median(flow.reshape(-1, 2), axis=0)
        residual = flow - global_vector
        magnitude = np.linalg.norm(residual, axis=2)
        foreground = cv2.absdiff(previous, current)
        active = np.uint8((magnitude > 0.45) & (foreground > 10))
        active = cv2.morphologyEx(active, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(active, connectivity=8)
        frame_area = active.size
        candidates: list[PersonCandidate] = []
        if detector_results is not None:
            for detection in detector_results[frame_index]:
                bx, by, box_width, box_height = detection.bounds
                x1 = max(0, min(roi_width - 1, round(bx)))
                y1 = max(0, min(roi_height - 1, round(by)))
                x2 = max(x1 + 1, min(roi_width, round(bx + box_width)))
                y2 = max(y1 + 1, min(roi_height, round(by + box_height)))
                box_magnitude = magnitude[y1:y2, x1:x2]
                speed = float(np.percentile(box_magnitude, 85)) if box_magnitude.size else 0.0
                candidates.append(
                    PersonCandidate(
                        times[frame_index + 1],
                        (
                            (x + x1) / info.width,
                            (y + y1) / info.height,
                            (x2 - x1) / info.width,
                            (y2 - y1) / info.height,
                        ),
                        detection.confidence,
                        detection.source,
                        speed * ((x2 - x1) * (y2 - y1) / frame_area) ** 0.5,
                    )
                )
        else:
            for component in range(1, count):
                area = int(stats[component, cv2.CC_STAT_AREA])
                area_fraction = area / frame_area
                box_width = int(stats[component, cv2.CC_STAT_WIDTH])
                box_height = int(stats[component, cv2.CC_STAT_HEIGHT])
                if not (
                    0.003 <= area_fraction <= 0.35
                    and box_width < 0.75 * roi_width
                    and box_height < 0.75 * roi_height
                ):
                    continue
                component_mask = labels == component
                speed = float(np.percentile(magnitude[component_mask], 85))
                if speed < 0.65:
                    continue
                bx = int(stats[component, cv2.CC_STAT_LEFT])
                by = int(stats[component, cv2.CC_STAT_TOP])
                candidates.append(
                    PersonCandidate(
                        times[frame_index + 1],
                        (
                            (x + bx) / info.width,
                            (y + by) / info.height,
                            box_width / info.width,
                            box_height / info.height,
                        ),
                        float(np.clip(0.35 + 2.0 * area_fraction, 0.35, 0.75)),
                        "motion_component",
                        speed * area_fraction**0.5,
                    )
                )
        candidate_frames.append(tuple(candidates))

    associated = associate_person_candidates(
        candidate_frames,
        duration_s=end_s - start_s,
        sample_fps=fps,
    )
    return MotionExtractionResult(
        associated.events,
        associated.participant_tracks,
        tuple(dict.fromkeys((*warnings, *associated.warnings))),
    )


def extract_audio_events(
    path: Path, start_s: float, end_s: float
) -> tuple[SignalEvent, ...]:
    """Decode mono PCM and extract 20 ms RMS/high-frequency flux transients."""
    info = probe_media(path)
    _validate_window(start_s, end_s, info.duration_s)
    if not info.has_audio:
        return ()
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-ss",
        f"{start_s:.6f}",
        "-t",
        f"{end_s - start_s:.6f}",
        "-i",
        str(path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(_AUDIO_SAMPLE_RATE),
        "-f",
        "s16le",
        "pipe:1",
    ]
    try:
        process = subprocess.run(command, capture_output=True, check=False)
    except OSError as error:
        raise SignalExtractionError(f"failed to run ffmpeg for audio extraction: {error}") from error
    if process.returncode != 0:
        message = process.stderr.decode("utf-8", errors="replace").strip()
        detail = f": {message}" if message else ""
        raise SignalExtractionError(f"ffmpeg audio decode failed{detail}")
    samples = np.frombuffer(process.stdout, dtype="<i2").astype(np.float64) / 32768.0
    frame_count = samples.size // _AUDIO_FRAME_SAMPLES
    if frame_count < 3:
        return ()
    frames = samples[: frame_count * _AUDIO_FRAME_SAMPLES].reshape(
        frame_count, _AUDIO_FRAME_SAMPLES
    )
    windowed = frames * np.hanning(_AUDIO_FRAME_SAMPLES)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    spectrum = np.abs(np.fft.rfft(windowed, axis=1))
    frequencies = np.fft.rfftfreq(_AUDIO_FRAME_SAMPLES, 1 / _AUDIO_SAMPLE_RATE)
    high = spectrum[:, frequencies >= 2_000]
    flux = np.zeros(frame_count)
    if high.shape[1]:
        flux[1:] = np.mean(np.maximum(high[1:] - high[:-1], 0.0), axis=1)
    rms_z = _robust_z(rms, radius=25)
    flux_z = _robust_z(flux, radius=25)
    score = 0.45 * rms_z + 0.55 * flux_z
    events: list[SignalEvent] = []
    for index, value in enumerate(score):
        if value < 3.0 or not _local_peak(score, index):
            continue
        events.append(
            SignalEvent(
                "audio_impact",
                start_s + (index + 0.5) * _AUDIO_FRAME_S,
                float(np.clip(0.45 + 0.08 * value, 0.45, 0.98)),
                value=float(value),
                source="audio",
            )
        )
    return tuple(events)


def fuse_hit_candidates(
    motion_events: Sequence[SignalEvent],
    audio_events: Sequence[SignalEvent],
    shuttle_events: Sequence[SignalEvent],
    *,
    tolerance_s: float = 0.2,
    participant_tracks: Sequence[ParticipantTrack] = (),
    minimum_actor_span_s: float = 0.0,
) -> tuple[SignalEvent, ...]:
    """Confirm hits from vision; synchronized audio can only add confidence."""
    if tolerance_s < 0 or not np.isfinite(tolerance_s):
        raise ValueError("tolerance_s must be finite and non-negative")
    if minimum_actor_span_s < 0 or not np.isfinite(minimum_actor_span_s):
        raise ValueError("minimum_actor_span_s must be finite and non-negative")
    tracks_by_id = {track.track_id: track for track in participant_tracks}

    def stable_motion_actor(event: SignalEvent) -> bool:
        if event.kind != "person_action" or event.source != "motion":
            return True
        track = tracks_by_id.get(event.actor_id or "")
        if track is None or track.source != "yolo_person":
            return True
        observations = track.observations
        return (
            len(observations) >= 2
            and observations[-1].time_s - observations[0].time_s
            >= minimum_actor_span_s
            and track.continuity >= 0.5
        )

    visual = sorted(
        (
            event
            for event in (*motion_events, *shuttle_events)
            if (
                event.kind == "person_action"
                and event.source == "motion"
                and stable_motion_actor(event)
            )
            or (event.kind == "swing" and event.source == "pose")
            or (event.kind == "shuttle_direction_change" and event.source == "shuttle")
        ),
        key=lambda event: event.time_s,
    )
    audio = tuple(sorted(audio_events, key=lambda event: event.time_s))
    hits: list[SignalEvent] = []
    for event in visual:
        if hits and event.time_s - hits[-1].time_s < 0.12:
            if event.confidence <= hits[-1].confidence:
                continue
            hits.pop()
        matched = [item for item in audio if abs(item.time_s - event.time_s) <= tolerance_s]
        if matched:
            strongest = max(matched, key=lambda item: item.confidence)
            confidence = 1.0 - (1.0 - event.confidence) * (1.0 - 0.35 * strongest.confidence)
            source = "fusion"
        else:
            confidence = event.confidence
            source = event.source
        hits.append(
            SignalEvent(
                "confirmed_hit",
                event.time_s,
                float(np.clip(confidence, 0.0, 1.0)),
                actor_id=event.actor_id,
                value=event.value,
                source=source,
            )
        )
    return tuple(hits)
