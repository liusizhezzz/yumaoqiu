from __future__ import annotations

import builtins
import subprocess
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest

import badminton_highlight.signals as signals_module
from badminton_highlight.cli import main
from badminton_highlight.domain import ParticipantTrack, SignalEvent, TrackObservation
from badminton_highlight.media import MediaInfo
from badminton_highlight.model_identity import resolve_person_detector
from badminton_highlight.signals import (
    MotionExtractionResult,
    PersonCandidate,
    PersonDetectorError,
    UltralyticsPersonDetector,
    UltralyticsPoseProvider,
    associate_person_candidates,
    extract_audio_events,
    extract_motion_events,
    fuse_hit_candidates,
)


def candidate(
    time_s: float,
    x: float,
    *,
    strength: float,
    width: float = 0.12,
) -> PersonCandidate:
    return PersonCandidate(
        time_s=time_s,
        bounds=(x, 0.25, width, 0.5),
        confidence=0.85,
        source="motion_component",
        action_strength=strength,
    )


class _ExactFrameCapture:
    def __init__(self, frames: tuple[np.ndarray, ...]) -> None:
        self.frames = frames
        self.index = 0

    def isOpened(self) -> bool:
        return True

    def set(self, _property: int, _value: float) -> bool:
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.index >= len(self.frames):
            return False, None
        frame = self.frames[self.index]
        self.index += 1
        return True, frame.copy()

    def get(self, _property: int) -> float:
        return 0.0

    def release(self) -> None:
        return None


def test_simultaneous_alternating_candidates_keep_two_stable_track_ids() -> None:
    result = associate_person_candidates(
        (
            (candidate(0.0, 0.08, strength=0.2), candidate(0.0, 0.78, strength=1.0)),
            (candidate(0.1, 0.18, strength=1.2), candidate(0.1, 0.68, strength=0.2)),
            (candidate(0.2, 0.28, strength=0.2), candidate(0.2, 0.58, strength=1.3)),
            (candidate(0.3, 0.38, strength=1.4), candidate(0.3, 0.48, strength=0.2)),
            (candidate(0.4, 0.48, strength=0.2), candidate(0.4, 0.38, strength=1.5)),
            (candidate(0.5, 0.58, strength=1.6), candidate(0.5, 0.28, strength=0.2)),
        ),
        duration_s=0.6,
        sample_fps=10.0,
    )

    assert isinstance(result, MotionExtractionResult)
    assert [track.track_id for track in result.participant_tracks] == [
        "participant-0001",
        "participant-0002",
    ]
    centers = {
        track.track_id: [observation.center[0] for observation in track.observations]
        for track in result.participant_tracks
    }
    assert centers["participant-0001"] == sorted(centers["participant-0001"])
    assert centers["participant-0002"] == sorted(
        centers["participant-0002"], reverse=True
    )
    assert {event.actor_id for event in result.events} == {
        "participant-0001",
        "participant-0002",
    }


def test_short_occlusion_preserves_identity_and_later_entrant_gets_new_id() -> None:
    result = associate_person_candidates(
        (
            (candidate(0.0, 0.08, strength=0.2),),
            (candidate(0.1, 0.16, strength=1.0),),
            (),
            (),
            (candidate(0.4, 0.40, strength=0.3),),
            (candidate(0.5, 0.48, strength=1.1),),
            (),
            (),
            (),
            (),
            (),
            (),
            (candidate(1.2, 0.10, strength=1.3),),
        ),
        duration_s=1.3,
        sample_fps=10.0,
    )

    assert [track.track_id for track in result.participant_tracks] == [
        "participant-0001",
        "participant-0002",
    ]
    assert [item.time_s for item in result.participant_tracks[0].observations] == [
        0.0,
        0.1,
        0.4,
        0.5,
    ]
    assert result.participant_tracks[1].observations[0].time_s == pytest.approx(1.2)


def test_merge_occlusion_split_preserves_uncertainty_and_candidate_order() -> None:
    chronological = (
        (candidate(0.0, 0.12, strength=0.2), candidate(0.0, 0.72, strength=0.3)),
        (candidate(0.1, 0.20, strength=0.4), candidate(0.1, 0.64, strength=0.5)),
        (candidate(0.2, 0.39, strength=0.1, width=0.18),),
        (candidate(0.3, 0.39, strength=0.1, width=0.18),),
        (candidate(0.4, 0.44, strength=0.7), candidate(0.4, 0.40, strength=0.8)),
        (candidate(0.5, 0.52, strength=1.2), candidate(0.5, 0.32, strength=1.3)),
    )

    forward = associate_person_candidates(
        chronological, duration_s=0.6, sample_fps=10.0
    )
    perturbed = associate_person_candidates(
        tuple(tuple(reversed(frame)) for frame in chronological),
        duration_s=0.6,
        sample_fps=10.0,
    )

    def signature(result: MotionExtractionResult) -> list[tuple[str, list[float], list[float]]]:
        return [
            (
                track.track_id,
                [observation.time_s for observation in track.observations],
                [observation.center[0] for observation in track.observations],
            )
            for track in result.participant_tracks
        ]

    assert signature(forward) == signature(perturbed)
    assert len(forward.participant_tracks) == 2
    assert [item.time_s for item in forward.participant_tracks[0].observations] == [
        0.0,
        0.1,
        0.4,
        0.5,
    ]
    assert [item.time_s for item in forward.participant_tracks[1].observations] == [
        0.0,
        0.1,
        0.4,
        0.5,
    ]
    assert [item.center[0] for item in forward.participant_tracks[0].observations] == sorted(
        item.center[0] for item in forward.participant_tracks[0].observations
    )
    assert [item.center[0] for item in forward.participant_tracks[1].observations] == sorted(
        (item.center[0] for item in forward.participant_tracks[1].observations),
        reverse=True,
    )


def test_ultralytics_person_detector_is_lazy_and_filters_non_people() -> None:
    constructed: list[str] = []

    class FakeTensor:
        def __init__(self, values: np.ndarray) -> None:
            self.values = values

        def cpu(self) -> FakeTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self.values

    class FakeModel:
        def predict(
            self, *, source: np.ndarray, verbose: bool, device: str
        ) -> list[object]:
            assert source.shape == (40, 60, 3)
            assert verbose is False
            assert device == "cpu"
            boxes = types.SimpleNamespace(
                xyxy=FakeTensor(np.array([[1, 2, 20, 35], [22, 3, 55, 36]])),
                cls=FakeTensor(np.array([0, 38])),
                conf=FakeTensor(np.array([0.91, 0.99])),
            )
            return [types.SimpleNamespace(boxes=boxes)]

    detector = UltralyticsPersonDetector(
        model_name="fake.pt",
        model_factory=lambda name: constructed.append(name) or FakeModel(),
    )

    assert constructed == []
    detections = detector.detect(np.zeros((40, 60, 3), dtype=np.uint8))

    assert constructed == ["fake.pt"]
    assert len(detections) == 1
    assert detections[0].bounds == pytest.approx((1, 2, 19, 33))
    assert detections[0].source == "yolo_person"


def test_detector_passes_cpu_device_to_ultralytics() -> None:
    predict_kwargs: dict[str, object] = {}

    class FakeModel:
        def predict(self, **kwargs: object) -> list[object]:
            predict_kwargs.update(kwargs)
            return [types.SimpleNamespace(boxes=None)]

    detector = UltralyticsPersonDetector(
        Path("weights.pt"),
        device="cpu",
        model_factory=lambda _: FakeModel(),
    )

    detector.detect(np.zeros((48, 64, 3), dtype=np.uint8))

    assert predict_kwargs["device"] == "cpu"


def test_default_loader_consumes_verified_bytes_under_logical_pt_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_root = tmp_path / "models"
    model_root.mkdir()
    expected_bytes = b"exact verified checkpoint bytes"
    (model_root / "person-a.pt").write_bytes(expected_bytes)
    resolved = resolve_person_detector(
        {
            "person_detector": {
                "provider": "ultralytics",
                "model": "person-a.pt",
                "device": "cpu",
            }
        },
        model_root,
    )
    assert resolved is not None
    constructed_paths: list[Path] = []
    model = object()

    def fake_yolo(path: str) -> object:
        staged = Path(path)
        constructed_paths.append(staged)
        assert staged.name == "person-a.pt"
        assert staged.read_bytes() == expected_bytes
        return model

    fake_ultralytics = types.ModuleType("ultralytics")
    monkeypatch.setattr(fake_ultralytics, "YOLO", fake_yolo, raising=False)
    monkeypatch.setitem(sys.modules, "ultralytics", fake_ultralytics)
    try:
        detector = UltralyticsPersonDetector(
            resolved.weight_path,
            device=resolved.device,
            weight_source=resolved.weight_source,
        )

        assert detector._load() is model
        assert len(constructed_paths) == 1
        assert not constructed_paths[0].exists()
    finally:
        resolved.close()


def test_ultralytics_person_detector_wraps_model_factory_failure() -> None:
    def fail_factory(_: str) -> object:
        raise ValueError("corrupt local weights")

    detector = UltralyticsPersonDetector(model_factory=fail_factory)

    with pytest.raises(PersonDetectorError, match="person detector failed"):
        detector.detect(np.zeros((40, 60, 3), dtype=np.uint8))


def test_failed_person_detector_uses_explicit_motion_component_fallback(
    tmp_path: Path,
) -> None:
    video = tmp_path / "motion.mp4"
    _write_motion_video(video)

    class FailedDetector:
        def detect(self, frame: np.ndarray) -> tuple[object, ...]:
            raise PersonDetectorError("model unavailable")

    result = extract_motion_events(
        video,
        0.0,
        1.9,
        (0, 0, 64, 48),
        person_detector=FailedDetector(),
    )

    assert isinstance(result, MotionExtractionResult)
    assert result.participant_tracks
    assert {track.source for track in result.participant_tracks} == {
        "motion_component"
    }
    assert any("motion-component" in warning for warning in result.warnings)
    assert all("YOLO" not in track.source for track in result.participant_tracks)


def test_required_detector_failure_does_not_fallback(tmp_path: Path) -> None:
    video = tmp_path / "motion.mp4"
    _write_motion_video(video)

    class BrokenDetector:
        def detect(self, frame: np.ndarray) -> tuple[()]:
            raise PersonDetectorError("inference failed")

    with pytest.raises(PersonDetectorError, match="inference failed"):
        extract_motion_events(
            video,
            0.0,
            1.0,
            (0, 0, 64, 48),
            person_detector=BrokenDetector(),
            require_person_detector=True,
        )


def test_required_detector_is_used_for_short_window_without_fallback_warning(
    tmp_path: Path,
) -> None:
    video = tmp_path / "motion.mp4"
    _write_motion_video(video)
    calls = 0

    class EmptyDetector:
        def detect(self, frame: np.ndarray) -> tuple[()]:
            nonlocal calls
            calls += 1
            return ()

    result = extract_motion_events(
        video,
        0.0,
        0.15,
        (0, 0, 64, 48),
        person_detector=EmptyDetector(),
        require_person_detector=True,
    )

    assert calls == 1
    assert result.warnings == ()


def test_required_detector_fails_closed_when_decoder_yields_zero_crops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "motion.mp4"
    _write_motion_video(video)
    monkeypatch.setattr(
        signals_module.cv2, "VideoCapture", lambda _: _ExactFrameCapture(())
    )

    with pytest.raises(PersonDetectorError, match="no decodable frames"):
        extract_motion_events(
            video,
            0.0,
            1.0,
            (0, 0, 64, 48),
            person_detector=object(),
            require_person_detector=True,
        )


def test_required_detector_runs_and_propagates_failure_with_one_crop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "motion.mp4"
    _write_motion_video(video)
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    monkeypatch.setattr(
        signals_module.cv2,
        "VideoCapture",
        lambda _: _ExactFrameCapture((frame,)),
    )
    calls = 0

    class BrokenDetector:
        def detect(self, decoded: np.ndarray) -> tuple[()]:
            nonlocal calls
            calls += 1
            assert decoded.shape == (48, 64, 3)
            raise PersonDetectorError("one-crop inference failed")

    with pytest.raises(PersonDetectorError, match="one-crop inference failed"):
        extract_motion_events(
            video,
            0.0,
            1.0,
            (0, 0, 64, 48),
            person_detector=BrokenDetector(),
            require_person_detector=True,
        )

    assert calls == 1


def test_unconfigured_zero_crop_window_retains_warned_motion_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "motion.mp4"
    _write_motion_video(video)
    monkeypatch.setattr(
        signals_module.cv2, "VideoCapture", lambda _: _ExactFrameCapture(())
    )

    result = extract_motion_events(video, 0.0, 1.0, (0, 0, 64, 48))

    assert result.events == ()
    assert result.participant_tracks == ()
    assert result.warnings == ("person detection uses motion-component fallback",)


def test_optional_detector_one_crop_retains_legacy_no_inference_behavior(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "motion.mp4"
    _write_motion_video(video)
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    monkeypatch.setattr(
        signals_module.cv2,
        "VideoCapture",
        lambda _: _ExactFrameCapture((frame,)),
    )
    calls = 0

    class OptionalDetector:
        def detect(self, decoded: np.ndarray) -> tuple[()]:
            nonlocal calls
            calls += 1
            raise PersonDetectorError("optional inference should not run")

    result = extract_motion_events(
        video,
        0.0,
        1.0,
        (0, 0, 64, 48),
        person_detector=OptionalDetector(),
    )

    assert calls == 0
    assert result.warnings == ()


def test_audio_without_swing_is_not_a_hit() -> None:
    audio = (SignalEvent("audio_impact", 1.0, 0.95, value=0.9, source="audio"),)

    assert fuse_hit_candidates((), audio, ()) == ()


def test_synchronized_audio_and_swing_confirm_hit() -> None:
    motion = (SignalEvent("swing", 1.08, 0.8, "near", source="pose"),)
    audio = (SignalEvent("audio_impact", 1.0, 0.95, value=0.9, source="audio"),)

    hits = fuse_hit_candidates(motion, audio, (), tolerance_s=0.2)

    assert hits[0].kind == "confirmed_hit"
    assert hits[0].time_s == pytest.approx(1.08)
    assert hits[0].confidence > motion[0].confidence


def test_unsynchronized_audio_does_not_inflate_visual_hit() -> None:
    motion = (SignalEvent("swing", 1.0, 0.6, "near", source="pose"),)
    audio = (SignalEvent("audio_impact", 1.5, 0.99, value=1.0, source="audio"),)

    hit = fuse_hit_candidates(motion, audio, (), tolerance_s=0.2)[0]

    assert hit.confidence == pytest.approx(0.6)
    assert hit.source == "pose"


def test_non_pose_swing_cannot_bypass_person_action_gate() -> None:
    generic_swing = (SignalEvent("swing", 1.0, 0.99, source="motion"),)

    assert fuse_hit_candidates(generic_swing, (), ()) == ()


@pytest.mark.parametrize("source", ["audio", "unknown"])
def test_person_action_requires_motion_source(source: str) -> None:
    forged_action = (SignalEvent("person_action", 1.0, 0.99, source=source),)

    assert fuse_hit_candidates(forged_action, (), ()) == ()


@pytest.mark.parametrize(
    ("continuity", "expected_times"),
    [(0.49, ()), (0.5, (1.0,))],
)
def test_yolo_motion_hit_continuity_boundary_is_inclusive_at_one_half(
    continuity: float, expected_times: tuple[float, ...]
) -> None:
    """Catch the 0.5 stable-track boundary shifting or becoming exclusive."""
    observations = (
        TrackObservation(0.0, (0.2, 0.2, 0.2, 0.5), 0.9, "yolo_person"),
        TrackObservation(2.0, (0.3, 0.2, 0.2, 0.5), 0.9, "yolo_person"),
    )
    track = ParticipantTrack(
        "participant-0001",
        observations,
        len(observations),
        continuity,
        0.5,
        "yolo_person",
        0.9,
    )
    action = (
        SignalEvent(
            "person_action",
            1.0,
            0.8,
            track.track_id,
            2.0,
            "motion",
        ),
    )

    hits = fuse_hit_candidates(
        action,
        (),
        (),
        participant_tracks=(track,),
        minimum_actor_span_s=1.0,
    )

    assert tuple(hit.time_s for hit in hits) == expected_times


def test_shuttle_direction_change_can_confirm_without_audio() -> None:
    shuttle = (
        SignalEvent("shuttle_direction_change", 2.0, 0.75, value=1.1, source="shuttle"),
    )

    hit = fuse_hit_candidates((), (), shuttle)[0]

    assert hit.kind == "confirmed_hit"
    assert hit.source == "shuttle"


def test_optional_pose_import_is_delayed(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = UltralyticsPoseProvider()
    real_import = builtins.__import__

    def missing_ultralytics(name: str, *args: object, **kwargs: object) -> object:
        if name == "ultralytics":
            raise ModuleNotFoundError("No module named 'ultralytics'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing_ultralytics)

    with pytest.raises(RuntimeError, match="ml extra"):
        provider.extract(Path("unused.mp4"), 0.0, 1.0, (0, 0, 10, 10))


def test_ultralytics_pose_provider_uses_real_keypoints_when_available(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    video = tmp_path / "motion.mp4"
    _write_motion_video(video)

    class FakeTensor:
        def __init__(self, values: np.ndarray) -> None:
            self._values = values

        def cpu(self) -> FakeTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self._values

    class FakeModel:
        calls = 0

        def predict(self, source: np.ndarray, verbose: bool) -> list[object]:
            assert source.shape == (48, 64, 3)
            assert verbose is False
            points = np.zeros((1, 17, 2), dtype=np.float32)
            points[0, 5] = (20, 12)
            points[0, 6] = (40, 12)
            points[0, 11] = (22, 34)
            points[0, 12] = (38, 34)
            wrist_x = 12 if FakeModel.calls % 3 != 1 else 58
            points[0, 9] = (wrist_x, 20)
            points[0, 10] = (wrist_x, 20)
            FakeModel.calls += 1
            return [types.SimpleNamespace(keypoints=types.SimpleNamespace(xy=FakeTensor(points)))]

    fake_module = types.SimpleNamespace(YOLO=lambda _: FakeModel())
    monkeypatch.setitem(sys.modules, "ultralytics", fake_module)

    events = UltralyticsPoseProvider().extract(video, 0.0, 1.9, (0, 0, 64, 48))

    assert events
    assert all(event.kind == "swing" and event.source == "pose" for event in events)
    assert [event.time_s for event in events] == sorted(event.time_s for event in events)


def _write_motion_video(path: Path) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    assert writer.isOpened()
    for index in range(20):
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        x = 5 + index * 2 if index < 10 else 43 - (index - 10) * 2
        cv2.rectangle(frame, (x, 14), (x + 12, 34), (255, 255, 255), -1)
        writer.write(frame)
    writer.release()


def _write_global_translation_video(path: Path) -> None:
    rng = np.random.default_rng(20260812)
    base = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    assert writer.isOpened()
    offsets = (0, 2, 4, 6, 8, 6, 4, 2, 0, -2, -4, -6, -8, -6, -4, -2, 0, 2, 4, 6)
    for offset in offsets:
        matrix = np.float32([[1, 0, offset], [0, 1, 0]])
        writer.write(cv2.warpAffine(base, matrix, (64, 48), borderMode=cv2.BORDER_REFLECT))
    writer.release()


def _write_distributed_activity_video(path: Path) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    assert writer.isOpened()
    for index in range(20):
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        if index in {5, 6, 12, 13}:
            for y in range(2, 48, 8):
                for x in range(2, 64, 8):
                    shift = 3 if index in {5, 12} else -3
                    cv2.circle(frame, (max(1, min(62, x + shift)), y), 2, (255, 255, 255), -1)
        writer.write(frame)
    writer.release()


def test_motion_extraction_uses_real_frames_and_monotonic_times(tmp_path: Path) -> None:
    video = tmp_path / "motion.mp4"
    _write_motion_video(video)

    result = extract_motion_events(video, 0.0, 2.0, (0, 0, 64, 48))
    events = result.events

    assert events
    assert all(event.source == "motion" for event in events)
    assert [event.time_s for event in events] == sorted(event.time_s for event in events)
    assert all(0 <= event.time_s <= 2.0 for event in events)
    assert all(event.kind == "person_action" for event in events)
    assert all(event.actor_id for event in events)
    assert {event.actor_id for event in events} <= {
        track.track_id for track in result.participant_tracks
    }
    assert "motion-track-0" not in {event.actor_id for event in events}


def test_motion_track_identity_survives_short_occlusion(tmp_path: Path) -> None:
    video = tmp_path / "occlusion.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    assert writer.isOpened()
    for index in range(30):
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        if index not in {13, 14}:
            x = 5 + (index % 12) * 3
            cv2.rectangle(frame, (x, 14), (x + 12, 34), (255, 255, 255), -1)
        writer.write(frame)
    writer.release()

    result = extract_motion_events(video, 0.0, 2.9, (0, 0, 64, 48))
    events = result.events

    assert len(events) >= 2
    assert all(event.actor_id for event in events)
    assert {event.actor_id for event in events} <= {
        track.track_id for track in result.participant_tracks
    }


def test_roi_strictly_excludes_adjacent_motion(tmp_path: Path) -> None:
    video = tmp_path / "two-courts.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    assert writer.isOpened()
    for index in range(20):
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        x = 40 + (index % 6) * 3
        cv2.rectangle(frame, (x, 12), (min(63, x + 10), 32), (255, 255, 255), -1)
        writer.write(frame)
    writer.release()

    assert extract_motion_events(video, 0.0, 1.9, (0, 0, 32, 48)).events == ()


def test_non_full_roi_tracks_use_full_source_normalized_coordinates(tmp_path: Path) -> None:
    video = tmp_path / "roi-source-coordinates.mp4"
    _write_motion_video(video)

    class RoiDetector:
        def detect(self, frame: np.ndarray) -> tuple[object, ...]:
            assert frame.shape == (48, 32, 3)
            return (signals_module.PersonDetection((8, 10, 8, 24), 0.9, "yolo_person"),)

    result = extract_motion_events(
        video,
        0.0,
        1.9,
        (32, 0, 32, 48),
        person_detector=RoiDetector(),
    )

    assert result.participant_tracks
    observation = result.participant_tracks[0].observations[0]
    assert observation.bounds == pytest.approx((0.625, 10 / 48, 0.125, 0.5))


def test_global_camera_translation_is_not_person_action(tmp_path: Path) -> None:
    video = tmp_path / "camera-pan.mp4"
    _write_global_translation_video(video)

    assert extract_motion_events(video, 0.0, 1.9, (0, 0, 64, 48)).events == ()


def test_distributed_full_roi_activity_is_not_person_action(tmp_path: Path) -> None:
    video = tmp_path / "distributed.mp4"
    _write_distributed_activity_video(video)

    assert extract_motion_events(video, 0.0, 1.9, (0, 0, 64, 48)).events == ()


def test_local_fast_reversal_is_person_action_and_audio_can_boost_it(tmp_path: Path) -> None:
    video = tmp_path / "local-action.mp4"
    _write_motion_video(video)

    actions = extract_motion_events(video, 0.0, 1.9, (0, 0, 64, 48)).events
    action = actions[0]
    audio = (
        SignalEvent("audio_impact", action.time_s + 0.05, 0.9, value=1.0, source="audio"),
    )

    hit = fuse_hit_candidates(actions, audio, (), tolerance_s=0.2)[0]

    assert action.kind == "person_action"
    assert hit.kind == "confirmed_hit"
    assert hit.confidence > action.confidence


def test_generic_activity_cannot_open_visual_hit_gate() -> None:
    activity = (SignalEvent("activity", 1.0, 0.99, source="motion"),)
    audio = (SignalEvent("audio_impact", 1.0, 0.99, source="audio"),)

    assert fuse_hit_candidates(activity, audio, ()) == ()


@pytest.mark.parametrize(
    "roi",
    [(-1, 0, 20, 20), (0, 0, 0, 20), (50, 0, 20, 20), (0, 40, 20, 20)],
)
def test_motion_extraction_rejects_invalid_or_out_of_bounds_roi(
    tmp_path: Path, roi: tuple[int, int, int, int]
) -> None:
    video = tmp_path / "motion.mp4"
    _write_motion_video(video)

    with pytest.raises(ValueError, match="ROI"):
        extract_motion_events(video, 0.0, 1.0, roi)


def test_extractors_reject_invalid_time_window(tmp_path: Path) -> None:
    video = tmp_path / "motion.mp4"
    _write_motion_video(video)

    with pytest.raises(ValueError, match="end_s"):
        extract_motion_events(video, 1.0, 1.0, (0, 0, 64, 48))
    with pytest.raises(ValueError, match="end_s"):
        extract_audio_events(video, 2.0, 1.0)


def test_audio_extraction_returns_empty_for_file_without_audio(tmp_path: Path) -> None:
    video = tmp_path / "motion.mp4"
    _write_motion_video(video)

    assert extract_audio_events(video, 0.0, 1.0) == ()


def test_audio_extraction_reports_ffmpeg_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    video = tmp_path / "decode-fails.mp4"
    video.write_bytes(b"probe is deliberately isolated")

    media = MediaInfo(video, 2.0, 64, 48, 10.0, "h264", True, 48_000, 2)
    monkeypatch.setattr(signals_module, "probe_media", lambda _: media)

    def failed(*args: object, **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess([], 1, b"", b"decode exploded")

    monkeypatch.setattr(signals_module.subprocess, "run", failed)

    with pytest.raises(
        signals_module.SignalExtractionError,
        match="ffmpeg audio decode failed.*decode exploded",
    ):
        extract_audio_events(video, 0.0, 1.0)


def test_extract_signals_cli_emits_monotonic_json_and_disabled_warnings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    video = tmp_path / "motion.mp4"
    _write_motion_video(video)

    exit_code = main(
        [
            "extract-signals",
            str(video),
            "--start",
            "0",
            "--end",
            "1.9",
            "--roi",
            "0,0,64,48",
        ]
    )
    payload = __import__("json").loads(capsys.readouterr().out)

    assert exit_code == 0
    assert payload["warnings"] == ["pose: disabled", "shuttle: disabled"]
    assert payload["counts"]["motion"] == len(payload["motion_events"])
    assert payload["counts"]["audio"] == 0
    assert payload["counts"]["hits"] == len(payload["hit_events"])
    all_times = [event["time_s"] for event in payload["events"]]
    assert all_times == sorted(all_times)


def test_extract_signals_cli_reports_invalid_roi(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    video = tmp_path / "motion.mp4"
    _write_motion_video(video)

    exit_code = main(
        [
            "extract-signals",
            str(video),
            "--start",
            "0",
            "--end",
            "1",
            "--roi",
            "0,0,999,48",
        ]
    )

    assert exit_code == 2
    assert "ROI" in capsys.readouterr().err
