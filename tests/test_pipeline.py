from __future__ import annotations

import json
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from threading import Event, RLock

import pytest

from badminton_highlight.domain import (
    JobStatus,
    ParticipantTrack,
    Rally,
    ScoreWeights,
    SignalEvent,
    TimeRange,
    TrackObservation,
)
from badminton_highlight.edl import (
    EditDecisionList,
    EdlSegment,
    ReferenceEdlResult,
    ReferenceMatch,
    RenderReport,
)
from badminton_highlight.media import (
    MediaError,
    MediaInfo,
    VerificationResult,
    probe_media,
)
from badminton_highlight.model_identity import ResolvedPersonDetector
from badminton_highlight.pipeline import (
    AnalysisPipeline,
    PipelineCancelled,
    PipelineConflict,
    _feature_vectors,
    _participant_tracks_from_json,
    _rally_revision,
    _resolve_target_selection,
    _SignalBundle,
)
from badminton_highlight.scoring import DurationSelection, ScoredRally
from badminton_highlight.signals import MotionExtractionResult, PersonDetectorError
from badminton_highlight.storage import JobRepository, JobWorkspace


def media_info(
    path: Path, *, duration_s: float = 3.0, has_audio: bool = True
) -> MediaInfo:
    return MediaInfo(
        path=path,
        duration_s=duration_s,
        width=64,
        height=48,
        frame_rate=10.0,
        video_codec="h264",
        has_audio=has_audio,
        audio_sample_rate=48_000 if has_audio else None,
        audio_channels=1 if has_audio else None,
    )


def participant_track(
    track_id: str,
    observations: tuple[tuple[float, tuple[float, float, float, float]], ...],
    *,
    continuity: float = 0.9,
    coverage: float = 0.7,
) -> ParticipantTrack:
    evidence = tuple(
        TrackObservation(time_s, bounds, 0.9, "motion_component")
        for time_s, bounds in observations
    )
    return ParticipantTrack(
        track_id,
        evidence,
        len(evidence),
        continuity,
        coverage,
        "motion_component",
        0.85,
    )


def test_target_point_locks_containing_track_and_filters_track_events() -> None:
    tracks = (
        participant_track(
            "participant-0001",
            (
                (0.8, (0.08, 0.2, 0.2, 0.5)),
                (1.0, (0.1, 0.2, 0.2, 0.5)),
                (1.2, (0.12, 0.2, 0.2, 0.5)),
            ),
        ),
        participant_track(
            "participant-0002",
            (
                (0.8, (0.67, 0.2, 0.2, 0.5)),
                (1.0, (0.65, 0.2, 0.2, 0.5)),
                (1.2, (0.63, 0.2, 0.2, 0.5)),
            ),
        ),
    )
    selection = _resolve_target_selection(
        tracks,
        {"mode": "target_player", "target_point": {"x": 0.2, "y": 0.45, "time_s": 1.0}},
    )

    assert selection.status == "locked"
    assert selection.track_id == "participant-0001"
    assert selection.confidence > 0.7


def test_ambiguous_or_absent_target_never_silently_selects_actor() -> None:
    tracks = (
        participant_track("participant-0001", ((1.0, (0.35, 0.2, 0.2, 0.5)),)),
        participant_track("participant-0002", ((1.0, (0.45, 0.2, 0.2, 0.5)),)),
    )

    ambiguous = _resolve_target_selection(
        tracks,
        {"mode": "target_player", "target_point": {"x": 0.5, "y": 0.45, "time_s": 1.0}},
    )
    absent = _resolve_target_selection(
        tracks,
        {"mode": "target_player", "target_point": {"x": 0.98, "y": 0.05, "time_s": 1.0}},
    )

    assert ambiguous.status == "review_required" and ambiguous.track_id is None
    assert absent.status == "review_required" and absent.track_id is None
    assert "ambiguous" in ambiguous.reason
    assert "no participant" in absent.reason


def test_target_lock_rejects_single_weak_observation_and_nearby_runner_up() -> None:
    weak = ParticipantTrack(
        "participant-0001",
        (TrackObservation(1.0, (0.40, 0.2, 0.10, 0.5), 0.35, "motion_component"),),
        1,
        1.0,
        0.01,
        "motion_component",
        0.35,
    )
    nearby = participant_track(
        "participant-0002",
        (
            (0.8, (0.51, 0.2, 0.10, 0.5)),
            (1.0, (0.51, 0.2, 0.10, 0.5)),
            (1.2, (0.51, 0.2, 0.10, 0.5)),
        ),
    )

    selection = _resolve_target_selection(
        (weak, nearby),
        {"mode": "target_player", "target_point": {"x": 0.45, "y": 0.45, "time_s": 1.0}},
    )

    assert selection.status == "review_required"
    assert selection.track_id is None
    assert "weak" in selection.reason


def test_target_point_uses_full_source_coordinates_for_non_full_roi() -> None:
    left = participant_track(
        "participant-0001",
        (
            (0.8, (0.58, 0.2, 0.10, 0.5)),
            (1.0, (0.60, 0.2, 0.10, 0.5)),
            (1.2, (0.62, 0.2, 0.10, 0.5)),
        ),
    )
    right = participant_track(
        "participant-0002",
        (
            (0.8, (0.77, 0.2, 0.10, 0.5)),
            (1.0, (0.79, 0.2, 0.10, 0.5)),
            (1.2, (0.81, 0.2, 0.10, 0.5)),
        ),
    )

    selection = _resolve_target_selection(
        (left, right),
        {
            "roi": [640, 0, 640, 1080],
            "mode": "target_player",
            "target_point": {"x": 0.82, "y": 0.45, "time_s": 1.0},
        },
    )

    assert selection.status == "locked"
    assert selection.track_id == "participant-0002"


def controlled_renderer(
    edl: EditDecisionList, output: Path, clips: Path
) -> RenderReport:
    """Write controlled files while leaving publication behavior real."""
    output.parent.mkdir(parents=True, exist_ok=True)
    clips.mkdir(parents=True, exist_ok=True)
    output.write_bytes(
        (
            "highlight:" + ",".join(segment.segment_id for segment in edl.segments)
        ).encode()
    )
    rendered_clips = []
    for index, segment in enumerate(edl.segments, start=1):
        clip = clips / f"{index:03d}-{segment.segment_id}.mp4"
        clip.write_bytes(f"clip:{segment.segment_id}".encode())
        rendered_clips.append(clip)
    return RenderReport(
        output,
        tuple(rendered_clips),
        edl.expected_duration_s,
        VerificationResult(True, edl.expected_duration_s, True, ()),
    )


def controlled_media_verifier(
    path: Path, expected_duration_s: float, require_audio: bool
) -> VerificationResult:
    """Validate controlled renderer paths without invoking external FFprobe."""
    return VerificationResult(True, expected_duration_s, require_audio, ())


def complete_generation_mapping(
    workspace: JobWorkspace, generation_id: str, *, clip_count: int = 1
) -> dict[str, str]:
    """Create one hand-checked complete immutable generation fixture."""
    prefix = f"generations/{generation_id}"
    artifacts = {
        "selection": f"{prefix}/analysis/selection.json",
        "edl": f"{prefix}/analysis/edl.json",
        "report": f"{prefix}/analysis/report.json",
        "render": f"{prefix}/analysis/render.json",
        "highlight": f"{prefix}/exports/highlight.mp4",
        **{
            f"clip-{index:04d}": (
                f"{prefix}/clips/{index:03d}-manual-{index:04d}.mp4"
            )
            for index in range(1, clip_count + 1)
        },
    }
    for name, relative in artifacts.items():
        path = workspace.resolve_artifact(relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"{generation_id}:{name}".encode())
    return artifacts


@pytest.fixture
def pipeline_job(
    tmp_path: Path,
) -> tuple[AnalysisPipeline, JobRepository, str, Path, list[str]]:
    source = tmp_path / "match.mp4"
    source.write_bytes(b"stable source bytes")
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(
        source, 1.0, ScoreWeights(multishot=1), {"roi": [0, 0, 64, 48]}
    )
    extraction_calls: list[str] = []

    def motion(*_: object, **__: object) -> MotionExtractionResult:
        extraction_calls.append("motion")
        actor_id = "participant-0001"
        return MotionExtractionResult(
            (
                SignalEvent("person_action", 0.5, 0.8, actor_id, 2.0, "motion"),
                SignalEvent("person_action", 0.9, 0.85, actor_id, 3.0, "motion"),
            ),
            (
                participant_track(
                    actor_id,
                    (
                        (0.5, (0.2, 0.2, 0.2, 0.5)),
                        (0.9, (0.25, 0.2, 0.2, 0.5)),
                    ),
                ),
            ),
        )

    def audio(*_: object, **__: object) -> tuple[SignalEvent, ...]:
        extraction_calls.append("audio")
        return (
            SignalEvent("audio_impact", 0.51, 0.9, value=4.0, source="audio"),
            SignalEvent("audio_impact", 0.91, 0.92, value=5.0, source="audio"),
        )

    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: media_info(path),
        motion_extractor=motion,
        audio_extractor=audio,
    )
    return pipeline, repository, job.job_id, source, extraction_calls


def test_weight_change_reuses_complete_signal_cache(
    pipeline_job: tuple[AnalysisPipeline, JobRepository, str, Path, list[str]],
) -> None:
    pipeline, repository, job_id, _, calls = pipeline_job

    first = pipeline.analyze(job_id)
    first_revision = repository.get(job_id).analysis_revision
    repository.update_weights(job_id, ScoreWeights(smash=1))
    second = pipeline.analyze(job_id)

    assert first.signal_cache_key == second.signal_cache_key
    assert first.cache_hits == 0
    assert second.cache_hits == 1
    assert calls == ["motion", "audio"]
    assert first_revision == 1
    assert repository.get(job_id).analysis_revision == 2
    assert repository.get(job_id).status == JobStatus.REVIEW_READY
    assert repository.get(job_id).status != JobStatus.SUCCEEDED


def test_fragmented_yolo_tracks_cannot_bridge_stable_rally_gap(tmp_path: Path) -> None:
    """Catch short-lived detector fragments turning a real rest into pseudo-hits."""
    source = tmp_path / "match.mp4"
    source.write_bytes(b"stable source bytes")
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(
        source,
        4.0,
        ScoreWeights(multishot=1),
        {"roi": [0, 0, 64, 48]},
    )

    def yolo_track(track_id: str, times: tuple[float, ...]) -> ParticipantTrack:
        observations = tuple(
            TrackObservation(
                time_s,
                (0.2, 0.2, 0.2, 0.5),
                0.9,
                "yolo_person",
            )
            for time_s in times
        )
        return ParticipantTrack(
            track_id,
            observations,
            len(observations),
            0.8,
            0.1,
            "yolo_person",
            0.85,
        )

    stable_tracks = (
        yolo_track("stable-near", (0.5, 1.0, 1.5, 2.5)),
        yolo_track("stable-far", (5.5, 6.0, 6.5, 7.5)),
    )
    pseudo_times = (2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5)
    pseudo_tracks = tuple(
        yolo_track(f"fragment-{index:02d}", (time_s,))
        for index, time_s in enumerate(pseudo_times, start=1)
    )
    events = (
        SignalEvent("person_action", 1.0, 0.8, "stable-near", 2.0, "motion"),
        SignalEvent("person_action", 1.5, 0.8, "stable-near", 2.0, "motion"),
        *(
            SignalEvent(
                "person_action",
                time_s,
                0.8,
                track.track_id,
                2.0,
                "motion",
            )
            for track, time_s in zip(pseudo_tracks, pseudo_times, strict=True)
        ),
        SignalEvent("person_action", 6.0, 0.8, "stable-far", 2.0, "motion"),
        SignalEvent("person_action", 6.5, 0.8, "stable-far", 2.0, "motion"),
    )
    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: media_info(path, duration_s=9.0, has_audio=False),
        motion_extractor=lambda *_: MotionExtractionResult(
            events,
            (*stable_tracks, *pseudo_tracks),
        ),
        audio_extractor=lambda *_: (),
    )

    result = pipeline.analyze(job.job_id)

    assert [rally.hit_times for rally in result.rallies] == [
        (1.0, 1.5),
        (6.0, 6.5),
    ]


def test_each_successful_analysis_publishes_an_immutable_revision_bound_artifact(
    pipeline_job: tuple[AnalysisPipeline, JobRepository, str, Path, list[str]],
) -> None:
    pipeline, repository, job_id, _, _ = pipeline_job

    pipeline.analyze(job_id)
    first_path = repository.get_artifact(job_id, "analysis")
    first_payload = json.loads(
        JobWorkspace.create(pipeline.workspace_root, job_id)
        .resolve_artifact(first_path)
        .read_text(encoding="utf-8")
    )
    pipeline.analyze(job_id)
    second_path = repository.get_artifact(job_id, "analysis")
    second_payload = json.loads(
        JobWorkspace.create(pipeline.workspace_root, job_id)
        .resolve_artifact(second_path)
        .read_text(encoding="utf-8")
    )

    assert first_path == "analysis/revisions/0000000001/result.json"
    assert second_path == "analysis/revisions/0000000002/result.json"
    assert first_payload["analysis_revision"] == 1
    assert second_payload["analysis_revision"] == 2
    assert first_path != second_path


def test_analysis_cancellation_accepted_before_commit_wins_without_publication(
    pipeline_job: tuple[AnalysisPipeline, JobRepository, str, Path, list[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cancellation accepted before commit ownership may not be silently discarded."""
    pipeline, repository, job_id, _, _ = pipeline_job
    real_write = pipeline._write_analysis_artifacts

    def cancel_after_staging(*args: object, **kwargs: object) -> object:
        staged = real_write(*args, **kwargs)
        pipeline.request_cancel(job_id)
        return staged

    monkeypatch.setattr(pipeline, "_write_analysis_artifacts", cancel_after_staging)

    with pytest.raises(PipelineCancelled, match="cancelled"):
        pipeline.analyze(job_id)

    assert repository.get(job_id).status == JobStatus.CANCELLED
    assert repository.get(job_id).analysis_revision == 0
    assert repository.list_artifacts(job_id) == {}


def test_target_change_reuses_signal_cache(
    pipeline_job: tuple[AnalysisPipeline, JobRepository, str, Path, list[str]],
) -> None:
    pipeline, repository, job_id, _, calls = pipeline_job

    first = pipeline.analyze(job_id)
    repository.update_target_duration(job_id, 2.0)
    second = pipeline.analyze(job_id)

    assert first.signal_cache_key == second.signal_cache_key
    assert second.cache_hits == 1
    assert calls == ["motion", "audio"]


def test_target_point_and_mode_change_reuses_tracks_but_roi_change_misses_cache(
    tmp_path: Path,
) -> None:
    source = tmp_path / "match.mp4"
    source.write_bytes(b"source")
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(
        source,
        1.0,
        ScoreWeights(multishot=1),
        {"roi": [0, 0, 64, 48], "mode": "whole_match"},
    )
    calls: list[str] = []
    track = participant_track(
        "participant-0001",
        ((1.0, (0.1, 0.2, 0.2, 0.5)), (1.2, (0.12, 0.2, 0.2, 0.5))),
    )

    def motion(*_: object) -> MotionExtractionResult:
        calls.append("motion")
        return MotionExtractionResult(
            (
                SignalEvent("person_action", 1.0, 0.9, track.track_id, 2.0, "motion"),
                SignalEvent("person_action", 1.2, 0.9, track.track_id, 2.0, "motion"),
            ),
            (track,),
            ("person detection uses motion-component fallback",),
        )

    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: media_info(path),
        motion_extractor=motion,
        audio_extractor=lambda *_: (),
    )

    first = pipeline.analyze(job.job_id)
    repository.update_config(
        job.job_id,
        {
            "roi": [0, 0, 64, 48],
            "mode": "target_player",
            "target_point": {"x": 0.2, "y": 0.4, "time_s": 1.0},
        },
    )
    locked = pipeline.analyze(job.job_id)
    repository.update_config(
        job.job_id,
        {
            "roi": [0, 0, 63, 48],
            "mode": "target_player",
            "target_point": {"x": 0.2, "y": 0.4, "time_s": 1.0},
        },
    )
    missed = pipeline.analyze(job.job_id)

    assert first.cache_hits == 0
    assert locked.cache_hits == 1
    assert locked.signal_cache_key == first.signal_cache_key
    assert locked.target_selection.status == "locked"
    assert locked.target_selection.track_id == track.track_id
    assert missed.cache_hits == 0
    assert missed.signal_cache_key != first.signal_cache_key
    assert calls == ["motion", "motion"]


def test_person_detector_configuration_is_wired_and_part_of_cache_identity(
    tmp_path: Path,
) -> None:
    source = tmp_path / "match.mp4"
    source.write_bytes(b"source")
    model_root = tmp_path / "models"
    model_root.mkdir()
    weight = model_root / "person-a.pt"
    weight.write_bytes(b"first weights")
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(
        source,
        1.0,
        ScoreWeights(multishot=1),
        {
            "roi": [0, 0, 64, 48],
            "person_detector": {
                "provider": "ultralytics",
                "model": "person-a.pt",
                "device": "cpu",
            },
        },
    )
    detector_requests: list[ResolvedPersonDetector] = []
    motion_calls: list[str] = []

    class FakeDetector:
        def __init__(self, model: str) -> None:
            self.model = model

    def detector_factory(spec: ResolvedPersonDetector) -> object:
        detector_requests.append(spec)
        return FakeDetector(spec.model_name)

    def motion(
        *_: object,
        person_detector: object | None = None,
        require_person_detector: bool = False,
    ) -> MotionExtractionResult:
        assert isinstance(person_detector, FakeDetector)
        assert require_person_detector is True
        motion_calls.append(person_detector.model)
        return MotionExtractionResult((), ())

    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: media_info(path),
        motion_extractor=motion,
        audio_extractor=lambda *_: (),
        person_detector_factory=detector_factory,
        model_root=model_root,
    )

    first = pipeline.analyze(job.job_id)
    cached = pipeline.analyze(job.job_id)
    first_artifacts = repository.list_artifacts(job.job_id)
    first_result = json.loads(
        (tmp_path / "workspaces" / job.job_id / first_artifacts["analysis"]).read_text()
    )
    first_report = json.loads(
        (tmp_path / "workspaces" / job.job_id / first_artifacts["report"]).read_text()
    )
    weight.write_bytes(b"replacement weights")
    repository.update_config(
        job.job_id,
        {
            "roi": [0, 0, 64, 48],
            "person_detector": {
                "provider": "ultralytics",
                "model": "person-a.pt",
                "device": "cpu",
            },
        },
    )
    changed = pipeline.analyze(job.job_id)

    assert first.cache_hits == 0
    assert cached.cache_hits == 1
    assert changed.cache_hits == 0
    assert first.signal_cache_key != changed.signal_cache_key
    assert str(model_root.resolve()) not in json.dumps(first_result)
    assert str(model_root.resolve()) not in json.dumps(first_report)
    assert first_result["models"] == {
        "person_detector": {
            "provider": "ultralytics",
            "model": "person-a.pt",
            "device": "cpu",
            "digest": f"sha256:{sha256(b'first weights').hexdigest()}",
            "available": True,
        }
    }
    assert [request.public_manifest() for request in detector_requests] == [
        {
            "provider": "ultralytics",
            "model": "person-a.pt",
            "device": "cpu",
            "digest": f"sha256:{sha256(b'first weights').hexdigest()}",
        },
        {
            "provider": "ultralytics",
            "model": "person-a.pt",
            "device": "cpu",
            "digest": f"sha256:{sha256(b'replacement weights').hexdigest()}",
        },
    ]
    assert motion_calls == ["person-a.pt", "person-a.pt"]


def test_required_person_detector_failure_publishes_no_fallback_analysis(
    tmp_path: Path,
) -> None:
    source = tmp_path / "match.mp4"
    source.write_bytes(b"source")
    model_root = tmp_path / "models"
    model_root.mkdir()
    (model_root / "person-a.pt").write_bytes(b"configured weights")
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(
        source,
        1.0,
        ScoreWeights(multishot=1),
        {
            "roi": [0, 0, 64, 48],
            "person_detector": {
                "provider": "ultralytics",
                "model": "person-a.pt",
                "device": "cpu",
            },
        },
    )

    def motion(
        *_: object,
        person_detector: object | None = None,
        require_person_detector: bool = False,
    ) -> MotionExtractionResult:
        assert person_detector is not None
        assert require_person_detector is True
        raise PersonDetectorError("inference failed")

    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: media_info(path),
        motion_extractor=motion,
        audio_extractor=lambda *_: (),
        person_detector_factory=lambda _: object(),
        model_root=model_root,
    )

    with pytest.raises(PersonDetectorError, match="inference failed"):
        pipeline.analyze(job.job_id)

    failed = repository.get(job.job_id)
    assert failed.status == JobStatus.FAILED
    assert repository.list_artifacts(job.job_id) == {}


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("observation_count", True),
        ("observation_count", 1.5),
        ("source", None),
    ],
)
def test_track_cache_parser_rejects_coerced_raw_types(
    field: str, bad_value: object
) -> None:
    raw: dict[str, object] = {
        "track_id": "participant-0001",
        "observations": [
            {
                "time_s": 0.5,
                "bounds": [0.1, 0.2, 0.2, 0.5],
                "confidence": 0.9,
                "source": "motion_component",
            }
        ],
        "observation_count": 1,
        "continuity": 1.0,
        "coverage": 0.2,
        "source": "motion_component",
        "confidence": 0.9,
    }
    raw[field] = bad_value

    with pytest.raises((TypeError, ValueError)):
        _participant_tracks_from_json([raw], duration_s=3.0)


def test_track_cache_rejects_unknown_actor_and_inconsistent_source(
    tmp_path: Path,
) -> None:
    source = tmp_path / "match.mp4"
    source.write_bytes(b"source")
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(
        source, 1.0, ScoreWeights(multishot=1), {"roi": [0, 0, 64, 48]}
    )
    calls: list[str] = []
    track = participant_track(
        "participant-0001",
        ((0.5, (0.1, 0.2, 0.2, 0.5)), (0.9, (0.2, 0.2, 0.2, 0.5))),
    )

    def motion(*_: object) -> MotionExtractionResult:
        calls.append("motion")
        return MotionExtractionResult(
            (SignalEvent("person_action", 0.5, 0.9, track.track_id, 2.0, "motion"),),
            (track,),
        )

    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: media_info(path),
        motion_extractor=motion,
        audio_extractor=lambda *_: (),
    )
    pipeline.analyze(job.job_id)
    cache = next(
        JobWorkspace.create(pipeline.workspace_root, job.job_id)
        .directory("cache")
        .glob("signals-*.json")
    )
    payload = json.loads(cache.read_text())
    payload["signals"]["motion"][0]["actor_id"] = "participant-missing"
    cache.write_text(json.dumps(payload))
    assert pipeline.analyze(job.job_id).cache_hits == 0

    payload = json.loads(cache.read_text())
    payload["participant_tracks"][0]["observations"][0]["source"] = "yolo_person"
    cache.write_text(json.dumps(payload))
    assert pipeline.analyze(job.job_id).cache_hits == 0
    assert calls == ["motion", "motion", "motion"]


def test_track_cache_round_trip_and_invalid_duplicate_or_out_of_frame_recomputes(
    tmp_path: Path,
) -> None:
    source = tmp_path / "match.mp4"
    source.write_bytes(b"source")
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(
        source, 1.0, ScoreWeights(multishot=1), {"roi": [0, 0, 64, 48]}
    )
    calls: list[str] = []
    track = participant_track(
        "participant-0001", ((0.5, (0.1, 0.2, 0.2, 0.5)), (0.9, (0.2, 0.2, 0.2, 0.5)))
    )

    def motion(*_: object) -> MotionExtractionResult:
        calls.append("motion")
        return MotionExtractionResult(
            (
                SignalEvent("person_action", 0.5, 0.9, track.track_id, 2.0, "motion"),
                SignalEvent("person_action", 0.9, 0.9, track.track_id, 2.0, "motion"),
            ),
            (track,),
        )

    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: media_info(path),
        motion_extractor=motion,
        audio_extractor=lambda *_: (),
    )
    pipeline.analyze(job.job_id)
    cache = next(JobWorkspace.create(pipeline.workspace_root, job.job_id).directory("cache").glob("signals-*.json"))
    payload = json.loads(cache.read_text())
    assert payload["version"] == 3
    assert payload["participant_tracks"][0]["track_id"] == track.track_id
    payload["participant_tracks"].append(payload["participant_tracks"][0])
    payload["participant_tracks"][0]["observations"][0]["bounds"] = [0.9, 0.2, 0.2, 0.5]
    cache.write_text(json.dumps(payload))

    result = pipeline.analyze(job.job_id)

    assert result.cache_hits == 0
    assert result.participant_tracks == (track,)
    assert calls == ["motion", "motion"]


def test_analysis_artifact_exposes_tracks_and_target_state_without_local_paths(
    tmp_path: Path,
) -> None:
    source = tmp_path / "operator-private" / "match.mp4"
    source.parent.mkdir()
    source.write_bytes(b"source")
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(
        source,
        1.0,
        ScoreWeights(multishot=1),
        {
            "roi": [0, 0, 64, 48],
            "mode": "target_player",
            "target_point": {"x": 0.2, "y": 0.4, "time_s": 0.5},
        },
    )
    track = participant_track(
        "participant-0001", ((0.5, (0.1, 0.2, 0.2, 0.5)), (0.9, (0.2, 0.2, 0.2, 0.5)))
    )
    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: media_info(path),
        motion_extractor=lambda *_: MotionExtractionResult(
            (
                SignalEvent("person_action", 0.5, 0.9, track.track_id, 2.0, "motion"),
                SignalEvent("person_action", 0.9, 0.9, track.track_id, 2.0, "motion"),
            ),
            (track,),
        ),
        audio_extractor=lambda *_: (),
    )

    result = pipeline.analyze(job.job_id)
    artifact = json.loads(
        JobWorkspace.create(pipeline.workspace_root, job.job_id)
        .resolve_artifact(repository.get_artifact(job.job_id, "analysis"))
        .read_text()
    )
    serialized = json.dumps(artifact)

    assert artifact["version"] == 2
    assert artifact["participant_tracks"][0]["track_id"] == track.track_id
    assert artifact["target_selection"]["status"] == "locked"
    assert artifact["target_selection"]["track_id"] == track.track_id
    assert result.target_selection.status == "locked"
    assert str(tmp_path) not in serialized
    assert str(source) not in serialized


def test_reference_is_consumed_and_complete_analysis_artifacts_are_registered(
    tmp_path: Path,
) -> None:
    source = tmp_path / "match.mp4"
    reference = tmp_path / "reference.mp4"
    source.write_bytes(b"source")
    reference.write_bytes(b"reference")
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(
        source, 1.0, ScoreWeights(multishot=1), {"roi": [0, 0, 64, 48]}
    )
    repository.register_artifact(job.job_id, "reference", "source/reference.mp4")
    workspace = JobWorkspace.create(tmp_path / "workspaces", job.job_id)
    (workspace.directory("source") / "reference.mp4").write_bytes(b"reference")
    recover_calls: list[tuple[Path, Path]] = []

    def recover(
        source_path: Path, reference_path: Path, work: Path
    ) -> ReferenceEdlResult:
        recover_calls.append((source_path, reference_path))
        return ReferenceEdlResult(
            source_path,
            reference_path,
            (ReferenceMatch("ref-1", TimeRange(0.4, 1.2), TimeRange(0.0, 0.8), 0.9),),
            (),
            0.8,
        )

    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: media_info(path),
        motion_extractor=lambda *_: (
            SignalEvent("person_action", 0.5, 0.8, value=2.0, source="motion"),
            SignalEvent("person_action", 0.9, 0.8, value=2.0, source="motion"),
        ),
        audio_extractor=lambda *_: (),
        reference_recoverer=recover,
    )

    result = pipeline.analyze(job.job_id)
    artifacts = repository.list_artifacts(job.job_id)

    assert recover_calls == [(source, workspace.directory("source") / "reference.mp4")]
    assert {
        "reference_edl",
        "rallies",
        "features",
        "selection",
        "edl",
        "report",
    } <= set(artifacts)
    assert result.reference_evidence is not None
    assert result.reference_evidence["coverage"] == pytest.approx(0.8)
    assert "recall" not in json.dumps(result.reference_evidence).lower()
    for key in ("reference_edl", "rallies", "features", "selection", "edl", "report"):
        assert workspace.resolve_artifact(artifacts[key]).is_file()


def test_target_mode_never_silently_switches_identity(tmp_path: Path) -> None:
    source = tmp_path / "match.mp4"
    source.write_bytes(b"source")
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(
        source,
        1.0,
        ScoreWeights(multishot=1),
        {
            "roi": [0, 0, 64, 48],
            "mode": "target_player",
            "target_point": {"x": 0.5, "y": 0.5, "time_s": 0.5},
        },
    )
    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: media_info(path),
        motion_extractor=lambda *_: (
            SignalEvent("person_action", 0.5, 0.9, "other", 2.0, "motion"),
            SignalEvent("person_action", 0.9, 0.9, "other", 2.0, "motion"),
        ),
        audio_extractor=lambda *_: (),
    )

    result = pipeline.analyze(job.job_id)

    assert result.target_selection.status == "review_required"
    assert result.target_selection.track_id is None
    # Whole-match evidence remains visible, but is explicitly not personal.
    assert result.rallies
    assert any(
        "target identity review required" in warning for warning in result.warnings
    )
    assert any("unpersonalized" in warning for warning in result.warnings)


def test_incomplete_cache_entry_is_discarded_and_recomputed(
    pipeline_job: tuple[AnalysisPipeline, JobRepository, str, Path, list[str]],
) -> None:
    pipeline, _, job_id, _, calls = pipeline_job
    first = pipeline.analyze(job_id)
    cache_file = next(
        JobWorkspace.create(pipeline.workspace_root, job_id)
        .directory("cache")
        .glob("signals-*.json")
    )
    payload = json.loads(cache_file.read_text(encoding="utf-8"))
    payload["complete"] = False
    cache_file.write_text(json.dumps(payload), encoding="utf-8")

    second = pipeline.analyze(job_id)

    assert second.signal_cache_key == first.signal_cache_key
    assert second.cache_hits == 0
    assert calls == ["motion", "audio", "motion", "audio"]


def test_unconfigured_legacy_v2_cache_remains_hit_without_reextraction(
    pipeline_job: tuple[AnalysisPipeline, JobRepository, str, Path, list[str]],
) -> None:
    pipeline, _, job_id, _, calls = pipeline_job
    first = pipeline.analyze(job_id)
    cache_file = next(
        JobWorkspace.create(pipeline.workspace_root, job_id)
        .directory("cache")
        .glob("signals-*.json")
    )
    payload = json.loads(cache_file.read_text(encoding="utf-8"))
    payload["version"] = 2
    cache_file.write_text(json.dumps(payload), encoding="utf-8")

    second = pipeline.analyze(job_id)

    assert second.signal_cache_key == first.signal_cache_key
    assert second.cache_hits == 1
    assert calls == ["motion", "audio"]
    assert cache_file.is_file()
    assert json.loads(cache_file.read_text(encoding="utf-8"))["version"] == 2


@pytest.mark.parametrize(
    "cache_case",
    ["legacy-v2-fallback", "current-fallback-warning", "current-fallback-track"],
)
def test_configured_detector_rejects_legacy_or_fallback_provenance_cache(
    tmp_path: Path, cache_case: str
) -> None:
    source = tmp_path / "match.mp4"
    source.write_bytes(b"source")
    model_root = tmp_path / "models"
    model_root.mkdir()
    (model_root / "person-a.pt").write_bytes(b"configured weights")
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(
        source,
        1.0,
        ScoreWeights(multishot=1),
        {
            "roi": [0, 0, 64, 48],
            "person_detector": {
                "provider": "ultralytics",
                "model": "person-a.pt",
                "device": "cpu",
            },
        },
    )
    calls: list[str] = []

    def motion(
        *_: object,
        person_detector: object | None = None,
        require_person_detector: bool = False,
    ) -> MotionExtractionResult:
        assert person_detector is not None
        assert require_person_detector is True
        calls.append("motion")
        return MotionExtractionResult((), ())

    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: media_info(path),
        motion_extractor=motion,
        audio_extractor=lambda *_: (),
        person_detector_factory=lambda _: object(),
        model_root=model_root,
    )
    pipeline.analyze(job.job_id)
    cache_file = next(
        JobWorkspace.create(pipeline.workspace_root, job.job_id)
        .directory("cache")
        .glob("signals-*.json")
    )
    payload = json.loads(cache_file.read_text(encoding="utf-8"))
    if cache_case == "legacy-v2-fallback":
        payload["version"] = 2
        payload["warnings"].append(
            "YOLO person detection unavailable; using motion-component fallback"
        )
    elif cache_case == "current-fallback-warning":
        payload["warnings"].append("person detection uses motion-component fallback")
    else:
        payload["participant_tracks"] = [
            {
                "track_id": "participant-0001",
                "observations": [
                    {
                        "time_s": 0.5,
                        "bounds": [0.1, 0.2, 0.2, 0.5],
                        "confidence": 0.8,
                        "source": "motion_component",
                    }
                ],
                "observation_count": 1,
                "continuity": 1.0,
                "coverage": 0.1,
                "source": "motion_component",
                "confidence": 0.8,
            }
        ]
    cache_file.write_text(json.dumps(payload), encoding="utf-8")

    result = pipeline.analyze(job.job_id)

    assert result.cache_hits == 0
    assert calls == ["motion", "motion"]


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda payload: payload["signals"]["motion"][0].__setitem__(
            "value", float("nan")
        ),
        lambda payload: payload["signals"]["motion"][0].__setitem__(
            "time_s", float("inf")
        ),
        lambda payload: payload["signals"]["motion"][0].__setitem__("time_s", -0.1),
        lambda payload: payload["signals"]["motion"][0].__setitem__("confidence", 2.0),
        lambda payload: payload["signals"].__setitem__(
            "motion", list(reversed(payload["signals"]["motion"]))
        ),
    ],
    ids=["nan", "infinity", "negative-time", "confidence", "out-of-order"],
)
def test_semantically_invalid_signal_cache_is_recomputed(
    pipeline_job: tuple[AnalysisPipeline, JobRepository, str, Path, list[str]],
    corrupt: object,
) -> None:
    pipeline, _, job_id, _, calls = pipeline_job
    pipeline.analyze(job_id)
    cache_file = next(
        JobWorkspace.create(pipeline.workspace_root, job_id)
        .directory("cache")
        .glob("signals-*.json")
    )
    payload = json.loads(cache_file.read_text(encoding="utf-8"))
    corrupt(payload)  # type: ignore[operator]
    cache_file.write_text(json.dumps(payload), encoding="utf-8")

    result = pipeline.analyze(job_id)

    assert result.cache_hits == 0
    assert calls == ["motion", "audio", "motion", "audio"]


def test_cache_write_is_atomic_and_leaves_no_partial_temp(
    monkeypatch: pytest.MonkeyPatch,
    pipeline_job: tuple[AnalysisPipeline, JobRepository, str, Path, list[str]],
) -> None:
    pipeline, _, job_id, _, _ = pipeline_job
    replacements: list[tuple[Path, Path]] = []
    real_replace = __import__("os").replace

    def replacing(source: str | Path, destination: str | Path) -> None:
        replacements.append((Path(source), Path(destination)))
        real_replace(source, destination)

    monkeypatch.setattr("badminton_highlight.pipeline.os.replace", replacing)

    pipeline.analyze(job_id)

    cache_directory = JobWorkspace.create(pipeline.workspace_root, job_id).directory(
        "cache"
    )
    assert any(destination.parent == cache_directory for _, destination in replacements)
    assert not list(cache_directory.glob("*.tmp"))


def test_unavailable_models_are_reported_not_fabricated(
    pipeline_job: tuple[AnalysisPipeline, JobRepository, str, Path, list[str]],
) -> None:
    pipeline, _, job_id, _, _ = pipeline_job

    result = pipeline.analyze(job_id)

    assert "pose model unavailable" in result.warnings
    assert "shuttle model unavailable" in result.warnings
    assert result.features
    assert all(vector.values["shuttle_speed"] is None for vector in result.features)
    assert all(vector.reliability["shuttle_speed"] == 0 for vector in result.features)
    assert all(vector.values["placement"] is None for vector in result.features)
    assert all(vector.reliability["placement"] == 0 for vector in result.features)
    assert all(vector.values["movement"] is not None for vector in result.features)
    assert all(vector.values["smash"] is not None for vector in result.features)


def test_smash_uses_only_audio_gated_by_visual_hit_evidence() -> None:
    rally = Rally("r1", TimeRange(0.5, 2.0), 0.8, (1.0, 1.5))
    motion = (
        SignalEvent("person_action", 1.0, 0.8, value=2.0, source="motion"),
        SignalEvent("person_action", 1.5, 0.8, value=2.5, source="motion"),
    )
    unsynchronized = _SignalBundle(
        motion,
        (SignalEvent("audio_impact", 0.55, 0.99, value=100.0, source="audio"),),
        (),
        (),
        ("pose model unavailable", "shuttle model unavailable"),
    )
    synchronized = _SignalBundle(
        motion,
        (SignalEvent("audio_impact", 1.51, 0.9, value=6.0, source="audio"),),
        (),
        (),
        ("pose model unavailable", "shuttle model unavailable"),
    )

    ungated = _feature_vectors((rally,), unsynchronized)[0]
    gated = _feature_vectors((rally,), synchronized)[0]

    assert ungated.values["smash"] == pytest.approx(2.5)
    assert gated.values["smash"] > ungated.values["smash"]
    assert gated.reliability["smash"] > ungated.reliability["smash"]


def test_smash_missingness_is_explicit_without_person_action_coverage() -> None:
    rally = Rally("r1", TimeRange(0.5, 2.0), 0.8, (1.0, 1.5))
    bundle = _SignalBundle(
        (),
        (SignalEvent("audio_impact", 1.0, 0.99, value=100.0, source="audio"),),
        (),
        (),
        ("pose model unavailable", "shuttle model unavailable"),
    )

    feature = _feature_vectors((rally,), bundle)[0]

    assert feature.values["smash"] is None
    assert feature.reliability["smash"] == 0


def test_analysis_failure_is_persisted_without_false_success(tmp_path: Path) -> None:
    source = tmp_path / "match.mp4"
    source.write_bytes(b"source")
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source, 1, ScoreWeights(multishot=1))

    def explode(*_: object, **__: object) -> tuple[SignalEvent, ...]:
        raise RuntimeError("extractor exploded")

    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: media_info(path),
        motion_extractor=explode,
        audio_extractor=lambda *_: (),
    )

    with pytest.raises(RuntimeError, match="extractor exploded"):
        pipeline.analyze(job.job_id)

    failed = repository.get(job.job_id)
    assert failed.status == JobStatus.FAILED
    assert failed.error == "extractor exploded"


def test_persisted_failure_redacts_paths_traceback_and_newlines(tmp_path: Path) -> None:
    source = tmp_path / "match.mp4"
    source.write_bytes(b"source")
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source, 1, ScoreWeights(multishot=1))

    def explode(*_: object, **__: object) -> tuple[SignalEvent, ...]:
        raise RuntimeError("decode /Users/example/secret.mp4\nTraceback: private stack")

    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: media_info(path),
        motion_extractor=explode,
        audio_extractor=lambda *_: (),
    )

    with pytest.raises(RuntimeError):
        pipeline.analyze(job.job_id)

    error = repository.get(job.job_id).error or ""
    assert error == "RuntimeError: operation failed"
    assert "/Users/" not in error
    assert "Traceback" not in error
    assert "\n" not in error


@pytest.mark.parametrize("status", [JobStatus.SUCCEEDED, JobStatus.CANCELLED])
def test_terminal_job_cannot_be_reanalyzed(tmp_path: Path, status: JobStatus) -> None:
    source = tmp_path / "match.mp4"
    source.write_bytes(b"source")
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source, 1, ScoreWeights(multishot=1))
    repository.update_status(
        job.job_id, status, 100 if status == JobStatus.SUCCEEDED else 0
    )
    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: media_info(path),
    )

    with pytest.raises(PipelineConflict):
        pipeline.analyze(job.job_id)

    assert repository.get(job.job_id).status == status


def test_cancellation_is_observed_at_extractor_stage_boundary(tmp_path: Path) -> None:
    source = tmp_path / "match.mp4"
    source.write_bytes(b"source")
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source, 1, ScoreWeights(multishot=1))
    holder: dict[str, AnalysisPipeline] = {}

    def cancel_after_batch(*_: object, **__: object) -> tuple[SignalEvent, ...]:
        holder["pipeline"].request_cancel(job.job_id)
        return ()

    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: media_info(path),
        motion_extractor=cancel_after_batch,
        audio_extractor=lambda *_: (),
    )
    holder["pipeline"] = pipeline

    with pytest.raises(PipelineCancelled):
        pipeline.analyze(job.job_id)

    cancelled = repository.get(job.job_id)
    assert cancelled.status == JobStatus.CANCELLED
    assert cancelled.error is None


def test_render_requires_review_ready_and_complete_legal_intervals(
    pipeline_job: tuple[AnalysisPipeline, JobRepository, str, Path, list[str]],
) -> None:
    pipeline, repository, job_id, _, _ = pipeline_job

    with pytest.raises(PipelineConflict):
        pipeline.render(job_id, (TimeRange(0.1, 0.5),))

    pipeline.analyze(job_id)
    with pytest.raises(ValueError, match="overlap"):
        pipeline.render(job_id, (TimeRange(0.1, 0.8), TimeRange(0.7, 1.0)))
    assert repository.get(job_id).status == JobStatus.FAILED

    pipeline.analyze(job_id)
    with pytest.raises(ValueError, match="source duration"):
        pipeline.render(job_id, (TimeRange(2.5, 3.1),))
    assert repository.get(job_id).status == JobStatus.FAILED


def _migration_selection() -> tuple[tuple[Rally, ...], DurationSelection]:
    rallies = (
        Rally("rally-0001", TimeRange(1.0, 2.0), 0.8, (1.2, 1.8)),
        Rally("rally-0002", TimeRange(3.0, 4.0), 0.8, (3.2, 3.8)),
    )
    return rallies, DurationSelection(
        (
            ScoredRally("rally-0001", 1.0, 0.8, 1.0),
            ScoredRally("rally-0002", 1.0, 0.7, 3.0),
        )
    )


def test_adopt_analysis_selection_preserves_compatible_identified_edit(
    tmp_path: Path,
) -> None:
    """Catch a migration that discards an unchanged `(rally_id, revision)` edit."""
    source = tmp_path / "match.mp4"
    source.write_bytes(b"source")
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source, 1, ScoreWeights(multishot=1))
    rallies, selection = _migration_selection()
    repository.update_review(
        job.job_id,
        {
            "boundary_edits": [
                {
                    "rally_id": "rally-0001",
                    "revision": _rally_revision(rallies[0]),
                    "start": 1.1,
                    "end": 2.1,
                }
            ]
        },
    )
    pipeline = AnalysisPipeline(repository, tmp_path / "workspaces")

    review, warnings = pipeline._adopt_analysis_selection(
        job.job_id, rallies, selection, 10.0
    )

    assert warnings == ()
    assert review == {
        "boundary_edits": [
            {
                "rally_id": "rally-0001",
                "revision": _rally_revision(rallies[0]),
                "start": 1.1,
                "end": 2.1,
            }
        ],
        "selection_override": [
            {"start": 1.1, "end": 2.1},
            {"start": 3.0, "end": 4.0},
        ],
    }


@pytest.mark.parametrize(
    ("edit", "warning_fragment"),
    [
        ({"start": 1.1, "end": 3.2}, "overlap"),
        ({"start": 1.1, "end": 10.1}, "source duration"),
    ],
    ids=["overlap", "past-eof"],
)
def test_adopt_analysis_selection_drops_incompatible_edit_with_durable_warning(
    tmp_path: Path, edit: dict[str, float], warning_fragment: str
) -> None:
    """Catch individually legal migrated edits that invalidate the full selection."""
    source = tmp_path / "match.mp4"
    source.write_bytes(b"source")
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source, 1, ScoreWeights(multishot=1))
    rallies, selection = _migration_selection()
    repository.update_review(
        job.job_id,
        {
            "boundary_edits": [
                {
                    "rally_id": "rally-0001",
                    "revision": _rally_revision(rallies[0]),
                    **edit,
                }
            ]
        },
    )
    pipeline = AnalysisPipeline(repository, tmp_path / "workspaces")

    review, warnings = pipeline._adopt_analysis_selection(
        job.job_id, rallies, selection, 10.0
    )

    assert len(warnings) == 1
    assert warning_fragment in warnings[0]
    assert review == {
        "boundary_edits": [],
        "selection_override": [
            {"start": 1.0, "end": 2.0},
            {"start": 3.0, "end": 4.0},
        ],
    }


def test_adopt_analysis_selection_rejects_empty_selection_at_analysis_time(
    tmp_path: Path,
) -> None:
    """Catch boundary migration that persisted an empty, non-renderable selection."""
    source = tmp_path / "match.mp4"
    source.write_bytes(b"source")
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source, 1, ScoreWeights(multishot=1))
    repository.update_review(job.job_id, {"boundary_edits": []})
    pipeline = AnalysisPipeline(repository, tmp_path / "workspaces")

    with pytest.raises(ValueError, match="at least one complete reviewed rally"):
        pipeline._adopt_analysis_selection(job.job_id, (), DurationSelection(()), 10.0)

    assert repository.get_review(job.job_id) == {"boundary_edits": []}


def test_adopt_analysis_selection_keeps_complete_compatible_edit_set(
    tmp_path: Path,
) -> None:
    """Catch a first edit rejected only because a later compatible edit was not applied yet."""
    source = tmp_path / "match.mp4"
    source.write_bytes(b"source")
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source, 1, ScoreWeights(multishot=1))
    rallies = (
        Rally("rally-0001", TimeRange(1.0, 2.0), 0.8, (1.2, 1.8)),
        Rally("rally-0002", TimeRange(3.0, 4.0), 0.8, (3.2, 3.8)),
    )
    selection = DurationSelection(
        (
            ScoredRally("rally-0001", 1.0, 0.8, 1.0),
            ScoredRally("rally-0002", 1.0, 0.7, 3.0),
        )
    )
    repository.update_review(
        job.job_id,
        {
            "boundary_edits": [
                {
                    "rally_id": "rally-0001",
                    "revision": _rally_revision(rallies[0]),
                    "start": 1.0,
                    "end": 3.4,
                },
                {
                    "rally_id": "rally-0002",
                    "revision": _rally_revision(rallies[1]),
                    "start": 3.5,
                    "end": 4.0,
                },
            ]
        },
    )
    pipeline = AnalysisPipeline(repository, tmp_path / "workspaces")

    review, warnings = pipeline._adopt_analysis_selection(
        job.job_id, rallies, selection, 10.0
    )

    assert warnings == ()
    assert review == {
        "boundary_edits": [
            {
                "rally_id": "rally-0001",
                "revision": _rally_revision(rallies[0]),
                "start": 1.0,
                "end": 3.4,
            },
            {
                "rally_id": "rally-0002",
                "revision": _rally_revision(rallies[1]),
                "start": 3.5,
                "end": 4.0,
            },
        ],
        "selection_override": [
            {"start": 1.0, "end": 3.4},
            {"start": 3.5, "end": 4.0},
        ],
    }


def test_analysis_persists_migration_warning_in_normal_analysis_and_report_artifacts(
    tmp_path: Path,
) -> None:
    """Catch migration warnings that are returned internally but hidden from review surfaces."""
    source = tmp_path / "match.mp4"
    source.write_bytes(b"source")
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source, 7, ScoreWeights(multishot=1))
    rally = Rally("rally-0001", TimeRange(0.65, 3.2), 0.8, (1.0, 1.5))
    repository.update_review(
        job.job_id,
        {
            "boundary_edits": [
                {
                    "rally_id": rally.rally_id,
                    "revision": _rally_revision(rally),
                    "start": 1.1,
                    "end": 4.0,
                }
            ]
        },
    )
    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: media_info(path, duration_s=10.0),
        motion_extractor=lambda *_: tuple(
            SignalEvent("person_action", time_s, 0.8, value=2.0, source="motion")
            for time_s in (1.0, 1.5, 4.0, 4.5)
        ),
        audio_extractor=lambda *_: (),
    )

    result = pipeline.analyze(job.job_id)
    workspace = JobWorkspace.create(tmp_path / "workspaces", job.job_id)
    report = json.loads(
        workspace.resolve_artifact(repository.get_artifact(job.job_id, "report")).read_text()
    )

    assert any(
        "dropped migrated boundary edit" in warning for warning in result.warnings
    )
    assert any(
        "dropped migrated boundary edit" in warning for warning in report["warnings"]
    )
    assert repository.get_review(job.job_id) == {
        "boundary_edits": [],
        "selection_override": [
            {"start": 0.65, "end": 3.2},
            {"start": 3.65, "end": 6.2},
        ],
    }


def test_analysis_report_captures_complete_public_reproducibility_contract(
    pipeline_job: tuple[AnalysisPipeline, JobRepository, str, Path, list[str]],
) -> None:
    """Catch reports that omit the inputs needed to interpret one analysis revision."""
    pipeline, repository, job_id, source, _ = pipeline_job

    pipeline.analyze(job_id)
    job = repository.get(job_id)
    workspace = JobWorkspace.create(pipeline.workspace_root, job_id)
    report_relative = repository.get_artifact(job_id, "report")
    report = json.loads(
        workspace.resolve_artifact(report_relative).read_text(encoding="utf-8")
    )
    analysis = json.loads(
        workspace.resolve_artifact(repository.get_artifact(job_id, "analysis")).read_text(
            encoding="utf-8"
        )
    )

    prefix = "analysis/revisions/0000000001"
    expected_artifacts = {
        "analysis": f"{prefix}/result.json",
        "rallies": f"{prefix}/rallies.json",
        "features": f"{prefix}/features.jsonl",
        "selection": f"{prefix}/selection.json",
        "edl": f"{prefix}/edl.json",
        "report": f"{prefix}/report.json",
    }
    assert report["schema"] == "badminton-highlight-report"
    assert report["version"] == 3
    assert report["complete"] is True
    assert report["final"] is False
    assert report["status"] == "review_ready"
    assert report["task"] == {
        "job_id": job_id,
        "analysis_revision": 1,
        "analysis_request_revision": 0,
        "render_request_revision": 0,
    }
    assert report["source"] == {
        "identity": {
            "algorithm": "sha256",
            "digest": sha256(source.read_bytes()).hexdigest(),
        },
        "media": {
            "duration_s": 3.0,
            "width": 64,
            "height": 48,
            "frame_rate": 10.0,
            "video_codec": "h264",
            "pixel_format": None,
            "has_audio": True,
            "audio_codec": None,
            "audio_sample_rate": 48_000,
            "audio_channels": 1,
            "video_stream_count": 1,
            "audio_stream_count": None,
            "unexpected_stream_types": [],
        },
    }
    assert "path" not in json.dumps(report["source"]).lower()
    assert report["effective_config"] == {
        "analysis": {"roi": [0, 0, 64, 48]},
        "signal_extraction": {"roi": [0, 0, 64, 48]},
        "rally_thresholds": {
            "pre_roll_s": 0.35,
            "post_roll_s": 0.5,
            "max_hit_gap_s": 2.0,
            "end_silence_s": 1.2,
            "min_hits": 2,
        },
    }
    assert report["models"] == {
        "available": {
            "motion": {"identity": "opencv-farneback-v1", "digest": None},
            "audio": {"identity": "ffmpeg-transient-v1", "digest": None},
            "person_detector": {
                "identity": {"provider": "motion_component", "model": "none"},
                "digest": None,
            },
        },
        "unavailable": ["pose", "shuttle"],
    }
    assert analysis["models"] == {
        "person_detector": {
            "provider": "motion_component",
            "model": "none",
            "device": "cpu",
            "digest": None,
            "available": False,
        }
    }
    assert report["selection_parameters"] == {
        "target_duration_s": 1.0,
        "weights": {
            "multishot": 1.0,
            "smash": 0.0,
            "movement": 0.0,
            "shuttle_speed": 0.0,
            "transition": 0.0,
            "placement": 0.0,
        },
    }
    assert report["metrics"] == {
        "accuracy": {
            "status": "not_evaluated",
            "recall": None,
            "boundary_median_abs_error_s": None,
            "boundary_p90_abs_error_s": None,
            "reason": "human rally truth was not provided",
        },
        "reference_coverage": {
            "status": "not_evaluated",
            "value": None,
            "definition": "fraction of reference-highlight time confidently aligned",
            "is_recall": False,
        },
    }
    assert report["verification"] == {"final_highlight": None, "clips": []}
    assert report["artifacts"] == expected_artifacts
    assert repository.list_artifacts(job_id) == expected_artifacts
    assert Path(job.source_path).name not in json.dumps(report)
    assert str(source.resolve()) not in json.dumps(report)


def test_analysis_report_validates_the_entire_payload_before_publication(
    tmp_path: Path,
) -> None:
    """A path hidden in a newly added report field must fail before registration."""
    source = tmp_path / "match.mp4"
    source.write_bytes(b"source")
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source, 1, ScoreWeights(multishot=1))
    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: media_info(path),
        motion_extractor=lambda *_: (),
        audio_extractor=lambda *_: (),
        model_manifest={"motion": "source=/private/secret.pt"},
    )

    with pytest.raises(ValueError, match="public evidence"):
        pipeline.analyze(job.job_id)

    assert repository.get(job.job_id).status == JobStatus.FAILED
    assert repository.list_artifacts(job.job_id) == {}


def test_render_verification_failure_is_persisted(
    source_video: Path, tmp_path: Path
) -> None:
    source = source_video
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source, 1, ScoreWeights(multishot=1))
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)

    def unverified(edl: object, output: Path, clips: Path) -> RenderReport:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"unverified")
        return RenderReport(
            output,
            (),
            0.25,
            VerificationResult(False, 0.25, True, ("duration mismatch",)),
        )

    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: media_info(path),
        renderer=unverified,
    )

    with pytest.raises(RuntimeError, match="verification"):
        pipeline.render(job.job_id, (TimeRange(0.1, 0.8),))

    failed = repository.get(job.job_id)
    assert failed.status == JobStatus.FAILED
    assert "verification" in (failed.error or "")


def test_verified_report_without_output_file_is_failed(
    source_video: Path, tmp_path: Path
) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source_video, 1, ScoreWeights(multishot=1))
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)

    def missing_output(edl: object, output: Path, clips: Path) -> RenderReport:
        return RenderReport(
            output,
            (),
            0.7,
            VerificationResult(True, 0.7, True, ()),
        )

    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        renderer=missing_output,
    )

    with pytest.raises(RuntimeError, match="output artifact"):
        pipeline.render(job.job_id, (TimeRange(0.1, 0.8),))

    assert repository.get(job.job_id).status == JobStatus.FAILED
    with pytest.raises(KeyError):
        repository.get_artifact(job.job_id, "highlight")


def test_verified_render_registers_each_contained_clip(
    source_video: Path, tmp_path: Path
) -> None:
    source = source_video
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source, 1, ScoreWeights(multishot=1))
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)

    def rendered(edl: object, output: Path, clips: Path) -> RenderReport:
        output.parent.mkdir(parents=True, exist_ok=True)
        clips.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"highlight")
        clip = clips / "001-manual-0001.mp4"
        clip.write_bytes(b"clip")
        return RenderReport(
            output,
            (clip,),
            0.7,
            VerificationResult(True, 0.7, True, ()),
        )

    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: media_info(path),
        renderer=rendered,
        media_verifier=controlled_media_verifier,
    )

    pipeline.render(job.job_id, (TimeRange(0.1, 0.8),))

    assert repository.get_artifact(job.job_id, "clip-0001").endswith(
        "/clips/001-manual-0001.mp4"
    )


def test_final_render_manifests_reproduce_reviewed_generation(
    source_video: Path, tmp_path: Path
) -> None:
    """Catch final manifests that still describe the automatic analysis selection."""
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(
        source_video,
        9,
        ScoreWeights(smash=1, movement=3),
    )
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)
    workspace = JobWorkspace.create(tmp_path / "workspaces", job.job_id)
    analysis = workspace.directory("analysis")
    (analysis / "result.json").write_text('{"complete":true}', encoding="utf-8")
    (analysis / "reference_edl.json").write_text('{"coverage":0.5}', encoding="utf-8")
    prior_evidence = {
        "warnings": ["pose model unavailable"],
        "reference_evidence": {"coverage": 0.5, "matches": []},
        "evidence_boundary": "Reference coverage is not recall.",
        "task": {
            "job_id": job.job_id,
            "analysis_revision": 7,
            "analysis_request_revision": 3,
            "render_request_revision": 0,
        },
        "source": {
            "identity": {
                "algorithm": "sha256",
                "digest": sha256(source_video.read_bytes()).hexdigest(),
            },
            "media": {"duration_s": 3.0, "width": 64, "height": 48},
        },
        "effective_config": {
            "analysis": {},
            "signal_extraction": {},
            "rally_thresholds": {"min_hits": 2},
        },
        "models": {"available": {}, "unavailable": ["pose"]},
        "metrics": {
            "accuracy": {"status": "not_evaluated", "recall": None},
            "reference_coverage": {
                "status": "evaluated",
                "value": 0.5,
                "is_recall": False,
            },
        },
    }
    (analysis / "report.json").write_text(json.dumps(prior_evidence), encoding="utf-8")
    repository.register_artifact(job.job_id, "analysis", "analysis/result.json")
    repository.register_artifact(
        job.job_id, "reference_edl", "analysis/reference_edl.json"
    )
    repository.register_artifact(job.job_id, "report", "analysis/report.json")
    renderer_edls: list[EditDecisionList] = []

    def rendering(edl: EditDecisionList, output: Path, clips: Path) -> RenderReport:
        renderer_edls.append(edl)
        return controlled_renderer(edl, output, clips)

    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: media_info(path),
        renderer=rendering,
        media_verifier=controlled_media_verifier,
    )
    reviewed = (TimeRange(0.2, 0.8), TimeRange(1.2, 2.1))

    rendered = pipeline.render(job.job_id, reviewed)

    artifacts = repository.list_artifacts(job.job_id)
    selection = json.loads(
        workspace.resolve_artifact(artifacts["selection"]).read_text(encoding="utf-8")
    )
    edl_payload = json.loads(
        workspace.resolve_artifact(artifacts["edl"]).read_text(encoding="utf-8")
    )
    report = json.loads(
        workspace.resolve_artifact(artifacts["report"]).read_text(encoding="utf-8")
    )
    render = json.loads(
        workspace.resolve_artifact(artifacts["render"]).read_text(encoding="utf-8")
    )
    generation_id = selection["generation_id"]
    prefix = f"generations/{generation_id}"
    expected_boundaries = [
        {"segment_id": "manual-0001", "start": 0.2, "end": 0.8},
        {"segment_id": "manual-0002", "start": 1.2, "end": 2.1},
    ]
    expected_artifacts = {
        "analysis": "analysis/result.json",
        "clip-0001": f"{prefix}/clips/001-manual-0001.mp4",
        "clip-0002": f"{prefix}/clips/002-manual-0002.mp4",
        "edl": f"{prefix}/analysis/edl.json",
        "highlight": f"{prefix}/exports/highlight.mp4",
        "reference_edl": "analysis/reference_edl.json",
        "render": f"{prefix}/analysis/render.json",
        "report": f"{prefix}/analysis/report.json",
        "selection": f"{prefix}/analysis/selection.json",
    }
    assert selection == {
        "schema": "badminton-highlight-selection",
        "version": 2,
        "complete": True,
        "final": True,
        "selection_method": "manual_review",
        "generation_id": generation_id,
        "target_duration_s": 9.0,
        "weights": {
            "multishot": 0.0,
            "smash": 0.25,
            "movement": 0.75,
            "shuttle_speed": 0.0,
            "transition": 0.0,
            "placement": 0.0,
        },
        "total_selected_duration_s": pytest.approx(1.5),
        "segments": [
            {**expected_boundaries[0], "duration_s": pytest.approx(0.6)},
            {**expected_boundaries[1], "duration_s": pytest.approx(0.9)},
        ],
    }
    assert edl_payload["schema"] == "badminton-highlight-edl"
    assert edl_payload["version"] == 2
    assert edl_payload["generation_id"] == generation_id
    assert edl_payload["source_identity"] == {
        "algorithm": "sha256",
        "digest": sha256(source_video.read_bytes()).hexdigest(),
    }
    assert edl_payload["expected_duration_s"] == pytest.approx(1.5)
    assert edl_payload["output"] == {
        "artifact_key": "highlight",
        "path": f"{prefix}/exports/highlight.mp4",
    }
    assert [
        {key: segment[key] for key in ("segment_id", "start", "end")}
        for segment in edl_payload["segments"]
    ] == expected_boundaries
    assert [segment["clip"] for segment in edl_payload["segments"]] == [
        {
            "segment_id": "manual-0001",
            "artifact_key": "clip-0001",
            "path": f"{prefix}/clips/001-manual-0001.mp4",
        },
        {
            "segment_id": "manual-0002",
            "artifact_key": "clip-0002",
            "path": f"{prefix}/clips/002-manual-0002.mp4",
        },
    ]
    reconstructed = EditDecisionList(
        source_video,
        tuple(
            EdlSegment(
                segment["segment_id"], TimeRange(segment["start"], segment["end"])
            )
            for segment in edl_payload["segments"]
        ),
    )
    assert renderer_edls == [reconstructed]
    assert reconstructed.expected_duration_s == pytest.approx(1.5)
    assert report["job_id"] == job.job_id
    assert report["status"] == "succeeded"
    assert report["final"] is True
    assert report["generation_id"] == generation_id
    assert report["task"] == {
        **prior_evidence["task"],
        "render_request_revision": 0,
    }
    assert report["source"] == prior_evidence["source"]
    assert report["effective_config"] == prior_evidence["effective_config"]
    assert report["models"] == prior_evidence["models"]
    assert report["metrics"] == prior_evidence["metrics"]
    assert report["target_duration_s"] == 9.0
    assert report["weights"] == selection["weights"]
    assert report["manual_review_boundaries"] == expected_boundaries
    assert report["expected_duration_s"] == pytest.approx(1.5)
    assert report["actual_duration_s"] == pytest.approx(1.5)
    assert report["verification"] == {"ok": True, "has_audio": True, "errors": []}
    assert report["clip_verification"] == [
        {
            "artifact_key": "clip-0001",
            "segment_id": "manual-0001",
            "expected_duration_s": pytest.approx(0.6),
            "ok": True,
            "has_audio": True,
            "errors": [],
        },
        {
            "artifact_key": "clip-0002",
            "segment_id": "manual-0002",
            "expected_duration_s": pytest.approx(0.9),
            "ok": True,
            "has_audio": True,
            "errors": [],
        },
    ]
    assert report["warnings"] == prior_evidence["warnings"]
    assert report["reference_evidence"] == prior_evidence["reference_evidence"]
    assert report["evidence_boundary"] == prior_evidence["evidence_boundary"]
    assert report["artifacts"] == expected_artifacts
    assert render["generation_id"] == generation_id
    assert render["selection"] == {
        "artifact_key": "selection",
        "path": f"{prefix}/analysis/selection.json",
    }
    assert render["edl"] == {
        "artifact_key": "edl",
        "path": f"{prefix}/analysis/edl.json",
    }
    assert render["highlight"] == edl_payload["output"]
    assert render["clips"] == [segment["clip"] for segment in edl_payload["segments"]]
    assert repository.list_artifacts(job.job_id) == expected_artifacts
    assert rendered.output == workspace.resolve_artifact(
        expected_artifacts["highlight"]
    )
    assert rendered.clips == (
        workspace.resolve_artifact(expected_artifacts["clip-0001"]),
        workspace.resolve_artifact(expected_artifacts["clip-0002"]),
    )
    for manifest in (selection, edl_payload, report, render):
        encoded = json.dumps(manifest)
        assert str(source_video.resolve()) not in encoded
        assert str(workspace.path.resolve()) not in encoded


def test_second_render_with_fewer_segments_removes_stale_clip_mapping_and_file(
    source_video: Path, tmp_path: Path
) -> None:
    """Catch successful rerenders that leave prior generated clips downloadable."""
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source_video, 1, ScoreWeights(multishot=1))
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)
    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: media_info(path),
        renderer=controlled_renderer,
        media_verifier=controlled_media_verifier,
    )
    pipeline.render(job.job_id, (TimeRange(0.1, 0.6), TimeRange(1.0, 1.5)))
    stale_relative = repository.get_artifact(job.job_id, "clip-0002")
    workspace = JobWorkspace.create(tmp_path / "workspaces", job.job_id)
    stale_clip = workspace.resolve_artifact(stale_relative)
    assert stale_clip.is_file()
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)

    pipeline.render(job.job_id, (TimeRange(0.2, 0.9),))

    artifacts = repository.list_artifacts(job.job_id)
    assert {key for key in artifacts if key.startswith("clip-")} == {"clip-0001"}
    assert artifacts["clip-0001"].endswith("/clips/001-manual-0001.mp4")
    assert not stale_clip.exists()


def test_clip_count_mismatch_preserves_prior_generation_and_cleans_staging(
    source_video: Path, tmp_path: Path
) -> None:
    """Catch publication when returned clips do not map one-to-one to the EDL."""
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source_video, 1, ScoreWeights(multishot=1))
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)
    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: media_info(path),
        renderer=controlled_renderer,
        media_verifier=controlled_media_verifier,
    )
    pipeline.render(job.job_id, (TimeRange(0.1, 0.6), TimeRange(1.0, 1.5)))
    workspace = JobWorkspace.create(tmp_path / "workspaces", job.job_id)
    prior_mapping = repository.list_artifacts(job.job_id)
    prior_bytes = {
        relative: workspace.resolve_artifact(relative).read_bytes()
        for relative in prior_mapping.values()
        if workspace.resolve_artifact(relative).is_file()
    }
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)

    def missing_clip(edl: EditDecisionList, output: Path, clips: Path) -> RenderReport:
        report = controlled_renderer(edl, output, clips)
        report.clips[-1].unlink()
        return RenderReport(
            report.output,
            report.clips[:-1],
            report.actual_duration_s,
            report.verification,
        )

    pipeline.renderer = missing_clip
    with pytest.raises(RuntimeError, match="clip count"):
        pipeline.render(job.job_id, (TimeRange(0.2, 0.7), TimeRange(1.2, 1.7)))

    assert repository.get(job.job_id).status == JobStatus.FAILED
    assert repository.list_artifacts(job.job_id) == prior_mapping
    assert {
        relative: workspace.resolve_artifact(relative).read_bytes()
        for relative in prior_mapping.values()
        if workspace.resolve_artifact(relative).is_file()
    } == prior_bytes
    assert not list(workspace.path.glob(".render-generation-*"))


def test_independent_clip_verification_failure_preserves_prior_generation(
    source_video: Path, tmp_path: Path
) -> None:
    """Publication must probe each clip instead of trusting the renderer summary."""
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source_video, 1, ScoreWeights(multishot=1))
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)
    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: media_info(path),
        renderer=controlled_renderer,
        media_verifier=controlled_media_verifier,
    )
    pipeline.render(job.job_id, (TimeRange(0.1, 0.6), TimeRange(1.0, 1.5)))
    workspace = JobWorkspace.create(tmp_path / "workspaces", job.job_id)
    prior_mapping = repository.list_artifacts(job.job_id)
    prior_bytes = {
        relative: workspace.resolve_artifact(relative).read_bytes()
        for relative in prior_mapping.values()
        if workspace.resolve_artifact(relative).is_file()
    }
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)

    def reject_second_clip(
        path: Path, expected_duration_s: float, require_audio: bool
    ) -> VerificationResult:
        if path.name == "002-manual-0002.mp4":
            return VerificationResult(
                False,
                expected_duration_s,
                require_audio,
                ("pixel format mismatch",),
            )
        return controlled_media_verifier(path, expected_duration_s, require_audio)

    pipeline.media_verifier = reject_second_clip

    with pytest.raises(RuntimeError, match="clip.*002-manual-0002.*pixel format"):
        pipeline.render(job.job_id, (TimeRange(0.2, 0.7), TimeRange(1.2, 1.7)))

    assert repository.list_artifacts(job.job_id) == prior_mapping
    assert {
        relative: workspace.resolve_artifact(relative).read_bytes()
        for relative in prior_mapping.values()
        if workspace.resolve_artifact(relative).is_file()
    } == prior_bytes


def test_unreported_extra_clip_fails_without_publication(
    source_video: Path, tmp_path: Path
) -> None:
    """Catch an extra staged media clip omitted from the renderer report."""
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source_video, 1, ScoreWeights(multishot=1))
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)

    def extra_clip(edl: EditDecisionList, output: Path, clips: Path) -> RenderReport:
        report = controlled_renderer(edl, output, clips)
        (clips / "unreported.mp4").write_bytes(b"extra")
        return report

    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: media_info(path),
        renderer=extra_clip,
        media_verifier=controlled_media_verifier,
    )

    with pytest.raises(RuntimeError, match="extra clip"):
        pipeline.render(job.job_id, (TimeRange(0.2, 0.9),))

    workspace = JobWorkspace.create(tmp_path / "workspaces", job.job_id)
    assert repository.list_artifacts(job.job_id) == {}
    assert not list(workspace.path.glob(".render-generation-*"))


def test_cancellation_before_publication_preserves_prior_generation(
    source_video: Path, tmp_path: Path
) -> None:
    """Catch cancellation publishing media produced by the just-cancelled render."""
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source_video, 1, ScoreWeights(multishot=1))
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)
    holder: dict[str, AnalysisPipeline] = {}
    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: media_info(path),
        renderer=controlled_renderer,
        media_verifier=controlled_media_verifier,
    )
    pipeline.render(job.job_id, (TimeRange(0.1, 0.6), TimeRange(1.0, 1.5)))
    workspace = JobWorkspace.create(tmp_path / "workspaces", job.job_id)
    prior_mapping = repository.list_artifacts(job.job_id)
    prior_bytes = {
        relative: workspace.resolve_artifact(relative).read_bytes()
        for relative in prior_mapping.values()
        if workspace.resolve_artifact(relative).is_file()
    }
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)

    def cancelling(edl: EditDecisionList, output: Path, clips: Path) -> RenderReport:
        report = controlled_renderer(edl, output, clips)
        holder["pipeline"].request_cancel(job.job_id)
        return report

    pipeline.renderer = cancelling
    holder["pipeline"] = pipeline

    with pytest.raises(PipelineCancelled):
        pipeline.render(job.job_id, (TimeRange(0.2, 0.9),))

    assert repository.get(job.job_id).status == JobStatus.CANCELLED
    assert repository.list_artifacts(job.job_id) == prior_mapping
    assert {
        relative: workspace.resolve_artifact(relative).read_bytes()
        for relative in prior_mapping.values()
        if workspace.resolve_artifact(relative).is_file()
    } == prior_bytes
    assert not list(workspace.path.glob(".render-generation-*"))


def test_cancellation_at_immutable_generation_commit_preserves_prior_generation(
    monkeypatch: pytest.MonkeyPatch, source_video: Path, tmp_path: Path
) -> None:
    """Catch a cancellation arriving between the file swap and registry commit."""
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source_video, 1, ScoreWeights(multishot=1))
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)
    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: media_info(path),
        renderer=controlled_renderer,
        media_verifier=controlled_media_verifier,
    )
    pipeline.render(job.job_id, (TimeRange(0.1, 0.6), TimeRange(1.0, 1.5)))
    workspace = JobWorkspace.create(tmp_path / "workspaces", job.job_id)
    prior_mapping = repository.list_artifacts(job.job_id)
    prior_bytes = {
        relative: workspace.resolve_artifact(relative).read_bytes()
        for relative in prior_mapping.values()
        if workspace.resolve_artifact(relative).is_file()
    }
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)
    check_count = 0
    real_check = pipeline._check_cancel

    def cancel_on_publication(job_id: str) -> None:
        nonlocal check_count
        check_count += 1
        if check_count == 3:
            pipeline.request_cancel(job_id)
        real_check(job_id)

    monkeypatch.setattr(pipeline, "_check_cancel", cancel_on_publication)

    with pytest.raises(PipelineCancelled):
        pipeline.render(job.job_id, (TimeRange(0.2, 0.9),))

    assert repository.get(job.job_id).status == JobStatus.CANCELLED
    assert repository.list_artifacts(job.job_id) == prior_mapping
    assert {
        relative: workspace.resolve_artifact(relative).read_bytes()
        for relative in prior_mapping.values()
        if workspace.resolve_artifact(relative).is_file()
    } == prior_bytes
    assert not list(workspace.path.glob(".render-generation-*"))


def test_source_change_during_render_fails_before_publication(
    source_video: Path,
    tmp_path: Path,
) -> None:
    """Catch a final EDL identity that hashes different bytes than were rendered."""
    source = source_video
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source, 1, ScoreWeights(multishot=1))
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)

    def mutating_source(
        edl: EditDecisionList, output: Path, clips: Path
    ) -> RenderReport:
        report = controlled_renderer(edl, output, clips)
        with edl.source.open("ab") as handle:
            handle.write(b"source-v2")
        return report

    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: media_info(path),
        renderer=mutating_source,
        media_verifier=controlled_media_verifier,
    )

    with pytest.raises(RuntimeError, match="source changed"):
        pipeline.render(job.job_id, (TimeRange(0.2, 0.9),))

    workspace = JobWorkspace.create(tmp_path / "workspaces", job.job_id)
    assert repository.get(job.job_id).status == JobStatus.FAILED
    assert repository.list_artifacts(job.job_id) == {}
    assert not list(workspace.path.glob(".render-generation-*"))


def test_rerender_keeps_prior_generation_immutable_until_registry_switch(
    source_video: Path, tmp_path: Path
) -> None:
    """Catch publication that mutates the prior authoritative generation in place."""
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source_video, 1, ScoreWeights(multishot=1))
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)
    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: media_info(path),
        renderer=controlled_renderer,
        media_verifier=controlled_media_verifier,
    )
    pipeline.render(job.job_id, (TimeRange(0.1, 0.6), TimeRange(1.0, 1.5)))
    workspace = JobWorkspace.create(tmp_path / "workspaces", job.job_id)
    final_paths = {
        workspace.resolve_artifact(relative)
        for name, relative in repository.list_artifacts(job.job_id).items()
        if name in {"selection", "edl", "report", "render", "highlight"}
        or name.startswith("clip-")
    }
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)
    prior_bytes = {path: path.read_bytes() for path in final_paths}

    pipeline.render(job.job_id, (TimeRange(0.2, 0.9),))

    assert all(not path.exists() for path in final_paths)
    assert prior_bytes


@pytest.mark.parametrize("failure", ["verification", "manifest", "registry"])
def test_failed_rerender_preserves_prior_generation_and_cleans_staging(
    failure: str,
    monkeypatch: pytest.MonkeyPatch,
    source_video: Path,
    tmp_path: Path,
) -> None:
    """Catch each post-render failure boundary replacing the last good generation."""
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source_video, 1, ScoreWeights(multishot=1))
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)
    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: media_info(path),
        renderer=controlled_renderer,
        media_verifier=controlled_media_verifier,
    )
    pipeline.render(job.job_id, (TimeRange(0.1, 0.6), TimeRange(1.0, 1.5)))
    workspace = JobWorkspace.create(tmp_path / "workspaces", job.job_id)
    prior_mapping = repository.list_artifacts(job.job_id)
    prior_bytes = {
        relative: workspace.resolve_artifact(relative).read_bytes()
        for relative in prior_mapping.values()
        if workspace.resolve_artifact(relative).is_file()
    }
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)
    if failure == "verification":

        def unverified(
            edl: EditDecisionList, output: Path, clips: Path
        ) -> RenderReport:
            report = controlled_renderer(edl, output, clips)
            return RenderReport(
                report.output,
                report.clips,
                report.actual_duration_s,
                VerificationResult(
                    False, report.actual_duration_s, True, ("bad output",)
                ),
            )

        pipeline.renderer = unverified
    elif failure == "manifest":
        from badminton_highlight import pipeline as pipeline_module

        real_atomic_json = pipeline_module._atomic_json

        def failed_manifest(path: Path, payload: object) -> None:
            if path.name == "render.json":
                raise OSError("simulated manifest write failure")
            real_atomic_json(path, payload)  # type: ignore[arg-type]

        monkeypatch.setattr(pipeline_module, "_atomic_json", failed_manifest)
    else:

        def failed_registry(*_: object, **__: object) -> None:
            raise RuntimeError("simulated registry failure")

        monkeypatch.setattr(
            repository, "publish_artifacts", failed_registry, raising=False
        )

    with pytest.raises((OSError, RuntimeError)):
        pipeline.render(job.job_id, (TimeRange(0.2, 0.9),))

    assert repository.get(job.job_id).status == JobStatus.FAILED
    assert repository.list_artifacts(job.job_id) == prior_mapping
    assert {
        relative: workspace.resolve_artifact(relative).read_bytes()
        for relative in prior_mapping.values()
        if workspace.resolve_artifact(relative).is_file()
    } == prior_bytes
    assert not list(workspace.path.glob(".render-generation-*"))


@pytest.mark.parametrize(
    "durability_target",
    [
        "highlight",
        "exports-directory",
        "generation-directory",
        "generations-root",
        "job-workspace",
        "workspace-root",
        "workspace-parent",
        "filesystem-root",
    ],
)
def test_generation_durability_failure_prevents_registry_commit(
    durability_target: str,
    monkeypatch: pytest.MonkeyPatch,
    source_video: Path,
    tmp_path: Path,
) -> None:
    """Catch SQLite selecting generation bytes that were not durably flushed."""
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source_video, 1, ScoreWeights(multishot=1))
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)
    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: media_info(path),
        renderer=controlled_renderer,
        media_verifier=controlled_media_verifier,
    )
    pipeline.render(job.job_id, (TimeRange(0.1, 0.6),))
    workspace = JobWorkspace.create(tmp_path / "workspaces", job.job_id)
    prior_mapping = repository.list_artifacts(job.job_id)
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)
    target_inode: int | None = None

    def identify_target(
        edl: EditDecisionList, output: Path, clips: Path
    ) -> RenderReport:
        nonlocal target_inode
        report = controlled_renderer(edl, output, clips)
        targets = {
            "highlight": output,
            "exports-directory": output.parent,
            "generation-directory": output.parent.parent,
            "generations-root": output.parent.parent.parent,
            "job-workspace": output.parents[3],
            "workspace-root": output.parents[4],
            "workspace-parent": output.parents[5],
            "filesystem-root": Path(output.anchor),
        }
        target_inode = targets[durability_target].stat().st_ino
        return report

    pipeline.renderer = identify_target
    real_fsync = os.fsync

    def fail_selected_fsync(file_descriptor: int) -> None:
        if target_inode is not None and os.fstat(file_descriptor).st_ino == target_inode:
            raise OSError(f"simulated {durability_target} fsync failure")
        real_fsync(file_descriptor)

    monkeypatch.setattr("badminton_highlight.pipeline.os.fsync", fail_selected_fsync)

    with pytest.raises(OSError, match="fsync failure"):
        pipeline.render(job.job_id, (TimeRange(0.2, 0.9),))

    assert repository.list_artifacts(job.job_id) == prior_mapping
    assert all(
        workspace.resolve_artifact(relative).is_file()
        for relative in prior_mapping.values()
    )
    assert repository.get(job.job_id).status == JobStatus.FAILED


@pytest.mark.parametrize("order", ["reversed", "renamed", "duplicate-identity"])
def test_renderer_clip_identity_must_match_edl_segments(
    order: str, source_video: Path, tmp_path: Path
) -> None:
    """Catch positional clip assignment without verified segment identity."""
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source_video, 1, ScoreWeights(multishot=1))
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)

    def wrong_identity(
        edl: EditDecisionList, output: Path, clips: Path
    ) -> RenderReport:
        report = controlled_renderer(edl, output, clips)
        expected = list(report.clips)
        if order == "reversed":
            expected.reverse()
        elif order == "renamed":
            renamed = clips / "wrong-name.mp4"
            expected[0].rename(renamed)
            expected[0] = renamed
        else:
            duplicate = clips / "002-manual-0001.mp4"
            expected[1].rename(duplicate)
            expected[1] = duplicate
        return RenderReport(
            report.output,
            tuple(expected),
            report.actual_duration_s,
            report.verification,
        )

    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: media_info(path),
        renderer=wrong_identity,
        media_verifier=controlled_media_verifier,
    )

    with pytest.raises(RuntimeError, match="clip identity"):
        pipeline.render(job.job_id, (TimeRange(0.2, 0.7), TimeRange(1.2, 1.7)))

    assert repository.list_artifacts(job.job_id) == {}


def test_corrupt_clip_alias_never_grants_generated_file_ownership(
    source_video: Path, tmp_path: Path
) -> None:
    """Catch cleanup treating a clip key alias as permission to remove source/reference."""
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source_video, 1, ScoreWeights(multishot=1))
    workspace = JobWorkspace.create(tmp_path / "workspaces", job.job_id)
    reference = workspace.directory("source") / "reference.mp4"
    unrelated = workspace.directory("analysis") / "notes.json"
    reference.write_bytes(b"reference")
    unrelated.write_bytes(b"notes")
    repository.register_artifact(job.job_id, "clip-0001", "source/reference.mp4")
    repository.register_artifact(job.job_id, "notes", "analysis/notes.json")
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)
    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: media_info(path),
        renderer=controlled_renderer,
        media_verifier=controlled_media_verifier,
    )

    with pytest.raises(ValueError, match="generated ownership"):
        pipeline.render(job.job_id, (TimeRange(0.2, 0.9),))

    assert source_video.is_file()
    assert reference.read_bytes() == b"reference"
    assert unrelated.read_bytes() == b"notes"


@pytest.mark.parametrize("corruption", ["missing", "symlink", "duplicate"])
def test_preserved_artifacts_are_validated_before_final_publication(
    corruption: str, source_video: Path, tmp_path: Path
) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source_video, 1, ScoreWeights(multishot=1))
    workspace = JobWorkspace.create(tmp_path / "workspaces", job.job_id)
    valid = workspace.directory("analysis") / "notes.json"
    valid.write_bytes(b"notes")
    if corruption == "missing":
        relative = "analysis/missing.json"
    elif corruption == "symlink":
        linked = workspace.directory("analysis") / "linked.json"
        linked.symlink_to(valid)
        relative = "analysis/linked.json"
    else:
        relative = "analysis/notes.json"
        repository.register_artifact(job.job_id, "other", relative)
    repository.register_artifact(job.job_id, "notes", relative)
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)
    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: media_info(path),
        renderer=controlled_renderer,
        media_verifier=controlled_media_verifier,
    )

    with pytest.raises(ValueError, match="preserved artifact"):
        pipeline.render(job.job_id, (TimeRange(0.2, 0.9),))

    assert repository.get(job.job_id).status == JobStatus.FAILED


def test_preserved_artifact_rejects_an_intermediate_symlink(
    source_video: Path, tmp_path: Path
) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source_video, 1, ScoreWeights(multishot=1))
    workspace = JobWorkspace.create(tmp_path / "workspaces", job.job_id)
    target = workspace.resolve_artifact("generations/deadbeef/analysis")
    target.mkdir(parents=True)
    (target / "notes.json").write_bytes(b"notes")
    linked_directory = workspace.directory("analysis") / "linked"
    linked_directory.symlink_to(target, target_is_directory=True)
    repository.register_artifact(job.job_id, "notes", "analysis/linked/notes.json")
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)
    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: media_info(path),
        renderer=controlled_renderer,
        media_verifier=controlled_media_verifier,
    )

    with pytest.raises(ValueError, match="preserved artifact"):
        pipeline.render(job.job_id, (TimeRange(0.2, 0.9),))

    assert target.joinpath("notes.json").read_bytes() == b"notes"
    assert repository.get(job.job_id).status == JobStatus.FAILED


@pytest.mark.parametrize("position", ["key", "value"])
@pytest.mark.parametrize(
    "path_text",
    [
        "source=/data/private.mp4",
        'source="/data/private.mp4"',
        "source='/srv/file.mp4'",
        "see /srv/match/file.mp4",
        "root file /private.mp4",
        r"source=C:\Users\cls\private.mp4",
        "source=D:/clips/private.mp4",
        r"source=\\server\share\file.mp4",
        "source=//server/share/file.mp4",
    ],
    ids=[
        "posix-data",
        "posix-double-quoted",
        "posix-single-quoted",
        "posix-srv",
        "posix-root-file",
        "windows-backslash",
        "windows-slash",
        "unc",
        "forward-slash-unc",
    ],
)
def test_inherited_public_evidence_rejects_embedded_paths_in_keys_and_values(
    position: str, path_text: str, source_video: Path, tmp_path: Path
) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source_video, 1, ScoreWeights(multishot=1))
    workspace = JobWorkspace.create(tmp_path / "workspaces", job.job_id)
    report = workspace.directory("analysis") / "report.json"
    path_bearing_evidence = (
        {path_text: "nested key"}
        if position == "key"
        else {"nested": {"deep": [path_text]}}
    )
    report.write_text(
        json.dumps(
            {
                "warnings": ["safe", path_bearing_evidence],
                "reference_evidence": {"deep": ["safe"]},
                "evidence_boundary": "safe",
            }
        ),
        encoding="utf-8",
    )
    repository.register_artifact(job.job_id, "report", "analysis/report.json")
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)
    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: media_info(path),
        renderer=controlled_renderer,
        media_verifier=controlled_media_verifier,
    )

    with pytest.raises(ValueError, match="public evidence"):
        pipeline.render(job.job_id, (TimeRange(0.2, 0.9),))

    assert repository.get(job.job_id).status == JobStatus.FAILED


@pytest.mark.parametrize("position", ["key", "value"])
@pytest.mark.parametrize(
    "benign_text",
    [
        "https://host/var/docs",
        "http://example.com/data/file",
        "s3://bucket/data",
        "file format / duration",
        "ordinary prose with wins/losses",
    ],
    ids=["https", "http", "s3", "spaced-slash", "prose-slash"],
)
def test_inherited_public_evidence_accepts_uri_and_non_path_slash_text(
    position: str, benign_text: str, source_video: Path, tmp_path: Path
) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source_video, 1, ScoreWeights(multishot=1))
    workspace = JobWorkspace.create(tmp_path / "workspaces", job.job_id)
    report = workspace.directory("analysis") / "report.json"
    benign_evidence = (
        {benign_text: "nested key"}
        if position == "key"
        else {"nested": {"deep": [benign_text]}}
    )
    report.write_text(
        json.dumps(
            {
                "warnings": ["safe", benign_evidence],
                "reference_evidence": {"deep": ["safe"]},
                "evidence_boundary": "safe",
            }
        ),
        encoding="utf-8",
    )
    repository.register_artifact(job.job_id, "report", "analysis/report.json")
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)
    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: media_info(path),
        renderer=controlled_renderer,
        media_verifier=controlled_media_verifier,
    )

    rendered = pipeline.render(job.job_id, (TimeRange(0.2, 0.9),))

    assert rendered.output.is_file()
    assert repository.get(job.job_id).status == JobStatus.SUCCEEDED


def test_explicit_review_is_atomically_persisted_with_successful_generation(
    source_video: Path, tmp_path: Path
) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source_video, 1, ScoreWeights(multishot=1))
    repository.update_review(job.job_id, {"boundary_edits": [{"rally_id": "obsolete"}]})
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)
    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: media_info(path),
        renderer=controlled_renderer,
        media_verifier=controlled_media_verifier,
    )

    pipeline.render(job.job_id, (TimeRange(0.25, 0.85),))

    assert repository.get_review(job.job_id) == {
        "rallies": [{"start": 0.25, "end": 0.85}]
    }


@pytest.mark.parametrize(
    "crash_phase",
    [
        "before-generation-creation",
        "partial-media-generation",
        "complete-generation-before-commit",
        "after-commit-before-cleanup",
    ],
)
def test_startup_recovery_keeps_one_complete_authoritative_generation(
    crash_phase: str, source_video: Path, tmp_path: Path
) -> None:
    """Catch a crash window exposing a partial or mismatched authoritative generation."""
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source_video, 1, ScoreWeights(multishot=1))
    workspace = JobWorkspace.create(tmp_path / "workspaces", job.job_id)
    old_mapping = complete_generation_mapping(workspace, "aabbccdd")
    repository.update_status(job.job_id, JobStatus.RENDERING, 80)
    repository.queue_preparation(job.job_id, "generations/aabbccdd")
    repository.publish_artifacts(
        job.job_id,
        old_mapping,
        generation_id="aabbccdd",
        review={"rallies": [{"start": 0.1, "end": 0.6}]},
    )
    repository.update_status(job.job_id, JobStatus.RENDERING, 80)
    new_directory = workspace.resolve_artifact("generations/deadbeef")
    new_mapping: dict[str, str] | None = None
    repository.queue_preparation(job.job_id, "generations/deadbeef")
    if crash_phase == "partial-media-generation":
        partial = new_directory / "exports" / "highlight.mp4"
        partial.parent.mkdir(parents=True)
        partial.write_bytes(b"partial-new-highlight")
    elif crash_phase in {
        "complete-generation-before-commit",
        "after-commit-before-cleanup",
    }:
        new_mapping = complete_generation_mapping(workspace, "deadbeef")
    if crash_phase == "after-commit-before-cleanup":
        assert new_mapping is not None
        repository.publish_artifacts(
            job.job_id,
            new_mapping,
            generation_id="deadbeef",
            review={"rallies": [{"start": 0.2, "end": 0.9}]},
            stale_generation_dirs=("generations/aabbccdd",),
        )

    AnalysisPipeline(repository, tmp_path / "workspaces").generation_store(
        job.job_id
    ).recover()

    expected = new_mapping if crash_phase == "after-commit-before-cleanup" else old_mapping
    assert expected is not None
    assert repository.list_artifacts(job.job_id) == expected
    assert all(
        workspace.resolve_artifact(relative).is_file()
        for relative in expected.values()
    )
    assert repository.list_cleanup(job.job_id) == ()
    assert repository.list_preparations(job.job_id) == ()
    assert not (
        workspace.resolve_artifact("generations/aabbccdd")
        if expected is new_mapping
        else new_directory
    ).exists()


def test_startup_recovers_uncommitted_and_committed_immutable_generations(
    source_video: Path, tmp_path: Path
) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source_video, 1, ScoreWeights(multishot=1))
    workspace = JobWorkspace.create(tmp_path / "workspaces", job.job_id)
    pipeline = AnalysisPipeline(repository, tmp_path / "workspaces")
    orphan = workspace.resolve_artifact("generations/deadbeef")
    orphan.mkdir(parents=True)
    (orphan / "orphan.mp4").write_bytes(b"orphan")
    repository.queue_preparation(job.job_id, "generations/deadbeef")
    active_mapping = complete_generation_mapping(workspace, "aabbccdd")
    active = workspace.resolve_artifact("generations/aabbccdd")
    for name, relative in active_mapping.items():
        repository.register_artifact(job.job_id, name, relative)
    repository.update_status(job.job_id, JobStatus.RENDERING, 80)

    pipeline.generation_store(job.job_id).recover()

    assert not orphan.exists()
    assert active.is_dir()
    assert all(
        workspace.resolve_artifact(relative).is_file()
        for relative in active_mapping.values()
    )
    assert repository.get(job.job_id).status == JobStatus.FAILED


def test_unjournaled_generation_is_retained_during_startup_recovery(
    source_video: Path, tmp_path: Path
) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source_video, 1, ScoreWeights(multishot=1))
    workspace = JobWorkspace.create(tmp_path / "workspaces", job.job_id)
    unjournaled = workspace.resolve_artifact("generations/deadbeef")
    unjournaled.mkdir(parents=True)
    payload = unjournaled / "unowned.mp4"
    payload.write_bytes(b"retain without explicit deletion authority")

    AnalysisPipeline(repository, tmp_path / "workspaces").generation_store(
        job.job_id
    ).recover()

    assert payload.read_bytes() == b"retain without explicit deletion authority"
    assert repository.list_cleanup(job.job_id) == ()


def test_render_journals_preparation_before_generation_becomes_eligible(
    source_video: Path, tmp_path: Path
) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source_video, 1, ScoreWeights(multishot=1))
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)

    def journal_observing_renderer(
        edl: EditDecisionList, output: Path, clips: Path
    ) -> RenderReport:
        relative = output.parent.parent.relative_to(
            JobWorkspace.create(tmp_path / "workspaces", job.job_id).path
        ).as_posix()
        assert repository.list_preparations(job.job_id) == (relative,)
        return controlled_renderer(edl, output, clips)

    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: media_info(path),
        renderer=journal_observing_renderer,
        media_verifier=controlled_media_verifier,
    )

    pipeline.render(job.job_id, (TimeRange(0.2, 0.9),))

    assert repository.list_preparations(job.job_id) == ()
    assert repository.get(job.job_id).status == JobStatus.SUCCEEDED


@pytest.mark.parametrize(
    "corruption",
    [
        "mixed-generations",
        "missing-core-key",
        "noncontiguous-clips",
        "generated-path-outside-generations",
        "duplicate-path-alias",
    ],
)
def test_corrupt_registry_preserves_every_unjournaled_generation_and_other_file(
    corruption: str, source_video: Path, tmp_path: Path
) -> None:
    """Catch one matching path being mistaken for an authoritative generation."""
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source_video, 1, ScoreWeights(multishot=1))
    workspace = JobWorkspace.create(tmp_path / "workspaces", job.job_id)
    reference = workspace.directory("source") / "reference.mp4"
    unrelated = workspace.directory("analysis") / "notes.json"
    reference.write_bytes(b"reference")
    unrelated.write_bytes(b"notes")
    corrupt = complete_generation_mapping(workspace, "deadbeef")
    if corruption == "mixed-generations":
        corrupt["clip-0001"] = (
            "generations/aabbccdd/clips/001-manual-0001.mp4"
        )
    elif corruption == "missing-core-key":
        corrupt.pop("report")
    elif corruption == "noncontiguous-clips":
        corrupt["clip-0002"] = corrupt.pop("clip-0001")
    elif corruption == "generated-path-outside-generations":
        corrupt["highlight"] = "source/reference.mp4"
    else:
        corrupt["report"] = corrupt["selection"]
    generation_files = {
        path.relative_to(workspace.path).as_posix(): path.read_bytes()
        for path in workspace.resolve_artifact("generations/deadbeef").rglob("*")
        if path.is_file()
    }
    for name, relative in corrupt.items():
        repository.register_artifact(job.job_id, name, relative)
    repository.update_status(job.job_id, JobStatus.RENDERING, 80)

    AnalysisPipeline(repository, tmp_path / "workspaces").generation_store(
        job.job_id
    ).recover()

    assert workspace.resolve_artifact("generations/deadbeef").is_dir()
    assert {
        path.relative_to(workspace.path).as_posix(): path.read_bytes()
        for path in workspace.resolve_artifact("generations/deadbeef").rglob("*")
        if path.is_file()
    } == generation_files
    assert source_video.is_file()
    assert reference.read_bytes() == b"reference"
    assert unrelated.read_bytes() == b"notes"
    assert repository.get(job.job_id).status == JobStatus.FAILED


def test_cleanup_never_recursively_removes_generation_symlink_or_file(
    source_video: Path, tmp_path: Path
) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source_video, 1, ScoreWeights(multishot=1))
    workspace = JobWorkspace.create(tmp_path / "workspaces", job.job_id)
    reference = workspace.directory("source") / "reference.mp4"
    reference.write_bytes(b"reference")
    masquerading_file = workspace.directory("generations") / "cafebabe"
    masquerading_file.write_bytes(b"not-a-directory")
    masquerading_link = workspace.directory("generations") / "deadbeef"
    masquerading_link.symlink_to(workspace.directory("source"), target_is_directory=True)
    repository.queue_cleanup(job.job_id, "generations/cafebabe")
    repository.queue_cleanup(job.job_id, "generations/deadbeef")

    AnalysisPipeline(repository, tmp_path / "workspaces").generation_store(
        job.job_id
    ).recover()

    assert masquerading_file.read_bytes() == b"not-a-directory"
    assert masquerading_link.is_symlink()
    assert reference.read_bytes() == b"reference"
    assert repository.list_cleanup(job.job_id) == (
        "generations/cafebabe",
        "generations/deadbeef",
    )


def test_failed_immediate_cleanup_leaves_durable_recovery_work(
    monkeypatch: pytest.MonkeyPatch, source_video: Path, tmp_path: Path
) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source_video, 1, ScoreWeights(multishot=1))
    workspace = JobWorkspace.create(tmp_path / "workspaces", job.job_id)
    stale = workspace.resolve_artifact("generations/deadbeef")
    stale.mkdir(parents=True)
    (stale / "old.mp4").write_bytes(b"old")
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)
    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: media_info(path),
        renderer=controlled_renderer,
        media_verifier=controlled_media_verifier,
    )
    repository.queue_cleanup(job.job_id, "generations/deadbeef")
    real_rmtree = __import__("shutil").rmtree

    failures_remaining = 1

    def fail_once(path: Path, *args: object, **kwargs: object) -> None:
        nonlocal failures_remaining
        if Path(path) == stale and failures_remaining:
            failures_remaining -= 1
            raise OSError("simulated cleanup failure")
        real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr("badminton_highlight.pipeline.shutil.rmtree", fail_once)

    pipeline.generation_store(job.job_id).recover()

    assert stale.is_dir()
    assert repository.list_cleanup(job.job_id) == ("generations/deadbeef",)

    pipeline.generation_store(job.job_id).recover()

    assert not stale.exists()
    assert repository.list_cleanup(job.job_id) == ()


def test_recovery_claim_wins_before_publication_and_prevents_g2_promotion(
    monkeypatch: pytest.MonkeyPatch, source_video: Path, tmp_path: Path
) -> None:
    """Catch recovery deleting G2 after publication consumes its preparation."""
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source_video, 1, ScoreWeights(multishot=1))
    workspace = JobWorkspace.create(tmp_path / "workspaces", job.job_id)
    g1 = complete_generation_mapping(workspace, "aabbccdd")
    repository.update_status(job.job_id, JobStatus.RENDERING, 80)
    repository.queue_preparation(job.job_id, "generations/aabbccdd")
    repository.publish_artifacts(
        job.job_id,
        g1,
        generation_id="aabbccdd",
        review={"rallies": [{"start": 0.1, "end": 0.6}]},
    )
    repository.update_status(job.job_id, JobStatus.RENDERING, 80)
    g2 = complete_generation_mapping(workspace, "deadbeef")
    repository.queue_preparation(job.job_id, "generations/deadbeef")
    deletion_entered = Event()
    allow_deletion = Event()
    real_rmtree = __import__("shutil").rmtree

    def pause_before_delete(path: Path, *args: object, **kwargs: object) -> None:
        if Path(path) == workspace.resolve_artifact("generations/deadbeef"):
            deletion_entered.set()
            assert allow_deletion.wait(5), "recovery deletion barrier timed out"
        real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr("badminton_highlight.pipeline.shutil.rmtree", pause_before_delete)

    with ThreadPoolExecutor(max_workers=1) as executor:
        recovery = executor.submit(
            AnalysisPipeline(repository, tmp_path / "workspaces")
            .generation_store(job.job_id)
            .recover
        )
        assert deletion_entered.wait(5), "recovery never reached deletion phase"
        try:
            with pytest.raises(ValueError, match="preparation"):
                repository.publish_artifacts(
                    job.job_id,
                    g2,
                    generation_id="deadbeef",
                    review={"rallies": [{"start": 0.2, "end": 0.9}]},
                    stale_generation_dirs=("generations/aabbccdd",),
                )
        finally:
            allow_deletion.set()
        recovery.result(timeout=5)

    assert repository.list_artifacts(job.job_id) == g1
    assert not workspace.resolve_artifact("generations/deadbeef").exists()


def test_publication_wins_before_recovery_claim_and_keeps_authoritative_g2(
    monkeypatch: pytest.MonkeyPatch, source_video: Path, tmp_path: Path
) -> None:
    """Catch recovery deleting G2 from a stale preparation snapshot."""
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source_video, 1, ScoreWeights(multishot=1))
    workspace = JobWorkspace.create(tmp_path / "workspaces", job.job_id)
    g1 = complete_generation_mapping(workspace, "aabbccdd")
    repository.update_status(job.job_id, JobStatus.RENDERING, 80)
    repository.queue_preparation(job.job_id, "generations/aabbccdd")
    repository.publish_artifacts(
        job.job_id,
        g1,
        generation_id="aabbccdd",
        review={"rallies": [{"start": 0.1, "end": 0.6}]},
    )
    repository.update_status(job.job_id, JobStatus.RENDERING, 80)
    g2 = complete_generation_mapping(workspace, "deadbeef")
    repository.queue_preparation(job.job_id, "generations/deadbeef")
    preparation_snapshotted = Event()
    allow_claim = Event()
    real_list_preparations = repository.list_preparations

    def pause_after_preparation_snapshot(job_id: str) -> tuple[str, ...]:
        pending = real_list_preparations(job_id)
        preparation_snapshotted.set()
        assert allow_claim.wait(5), "recovery claim barrier timed out"
        return pending

    monkeypatch.setattr(repository, "list_preparations", pause_after_preparation_snapshot)

    with ThreadPoolExecutor(max_workers=1) as executor:
        recovery = executor.submit(
            AnalysisPipeline(repository, tmp_path / "workspaces")
            .generation_store(job.job_id)
            .recover
        )
        assert preparation_snapshotted.wait(5), "preparation was not snapshotted"
        try:
            repository.publish_artifacts(
                job.job_id,
                g2,
                generation_id="deadbeef",
                review={"rallies": [{"start": 0.2, "end": 0.9}]},
                stale_generation_dirs=("generations/aabbccdd",),
            )
        finally:
            allow_claim.set()
        recovery.result(timeout=5)

    assert repository.list_artifacts(job.job_id) == g2
    assert all(workspace.resolve_artifact(relative).is_file() for relative in g2.values())


@pytest.mark.parametrize("journal", ["preparation", "cleanup"])
def test_in_progress_deletion_claim_resumes_after_repository_restart(
    journal: str, source_video: Path, tmp_path: Path
) -> None:
    database = tmp_path / "jobs.sqlite3"
    repository = JobRepository(database)
    job = repository.create(source_video, 1, ScoreWeights(multishot=1))
    workspace = JobWorkspace.create(tmp_path / "workspaces", job.job_id)
    relative = "generations/deadbeef"
    target = workspace.resolve_artifact(relative)
    target.mkdir(parents=True)
    (target / "pending.mp4").write_bytes(b"pending deletion")
    if journal == "preparation":
        repository.queue_preparation(job.job_id, relative)
    else:
        repository.queue_cleanup(job.job_id, relative)
    assert repository.claim_generation_deletion(job.job_id, relative)
    repository.close()

    reopened = JobRepository(database)
    AnalysisPipeline(reopened, tmp_path / "workspaces").generation_store(
        job.job_id
    ).recover()

    assert not target.exists()
    assert reopened.list_preparations(job.job_id) == ()
    assert reopened.list_cleanup(job.job_id) == ()


def test_cancel_is_explicitly_rejected_after_commit_ownership_is_acquired(
    monkeypatch: pytest.MonkeyPatch, source_video: Path, tmp_path: Path
) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source_video, 1, ScoreWeights(multishot=1))
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)
    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: media_info(path),
        renderer=controlled_renderer,
        media_verifier=controlled_media_verifier,
    )
    real_publish = repository.publish_artifacts
    rejection_messages: list[str] = []

    def cancel_at_publish_entry(*args: object, **kwargs: object) -> None:
        with pytest.raises(PipelineConflict) as raised:
            pipeline.request_cancel(job.job_id)
        rejection_messages.append(str(raised.value))
        real_publish(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(repository, "publish_artifacts", cancel_at_publish_entry)

    pipeline.render(job.job_id, (TimeRange(0.2, 0.9),))

    assert rejection_messages == ["final generation commit already owns the job"]
    assert repository.get(job.job_id).status == JobStatus.SUCCEEDED


def test_cancel_revalidates_durable_success_after_a_stale_status_read(
    source_video: Path, tmp_path: Path
) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source_video, 1, ScoreWeights(multishot=1))
    repository.update_status(job.job_id, JobStatus.RENDERING, 80)
    pipeline = AnalysisPipeline(repository, tmp_path / "workspaces")
    cancel_decision_entered = Event()
    allow_cancel_decision = Event()

    class BarrierLock:
        def __init__(self) -> None:
            self._lock = RLock()

        def __enter__(self) -> None:
            cancel_decision_entered.set()
            assert allow_cancel_decision.wait(5), "cancel lock barrier timed out"
            self._lock.acquire()

        def __exit__(self, *_: object) -> None:
            self._lock.release()

    pipeline._cancel_lock = BarrierLock()  # type: ignore[assignment]

    with ThreadPoolExecutor(max_workers=1) as executor:
        cancellation = executor.submit(pipeline.request_cancel, job.job_id)
        assert cancel_decision_entered.wait(5), "cancel never reached its decision lock"
        repository.update_status(job.job_id, JobStatus.SUCCEEDED, 100)
        allow_cancel_decision.set()
        with pytest.raises(PipelineConflict, match="final generation commit"):
            cancellation.result(timeout=5)

    assert job.job_id not in pipeline._cancelled


@pytest.mark.parametrize("phase", ["post-commit-cleanup", "before-return"])
def test_cancel_is_rejected_through_the_end_of_successful_render(
    phase: str,
    monkeypatch: pytest.MonkeyPatch,
    source_video: Path,
    tmp_path: Path,
) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source_video, 1, ScoreWeights(multishot=1))
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)
    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: media_info(path),
        renderer=controlled_renderer,
        media_verifier=controlled_media_verifier,
    )
    rejection_messages: list[str] = []

    def assert_rejected() -> None:
        with pytest.raises(PipelineConflict) as raised:
            pipeline.request_cancel(job.job_id)
        rejection_messages.append(str(raised.value))

    if phase == "post-commit-cleanup":
        real_store = pipeline.generation_store

        def hooked_store(job_id: str) -> object:
            store = real_store(job_id)

            class HookedStore:
                def recover(self) -> None:
                    assert_rejected()
                    store.recover()

            return HookedStore()

        monkeypatch.setattr(pipeline, "generation_store", hooked_store)
    else:
        real_clear = pipeline._clear_cancel

        def hooked_clear(job_id: str) -> None:
            real_clear(job_id)
            assert_rejected()

        monkeypatch.setattr(pipeline, "_clear_cancel", hooked_clear)

    pipeline.render(job.job_id, (TimeRange(0.2, 0.9),))

    assert rejection_messages == ["final generation commit already owns the job"]
    assert repository.get(job.job_id).status == JobStatus.SUCCEEDED


@pytest.mark.parametrize(
    "error_type", [OSError, sqlite3.OperationalError, RuntimeError]
)
def test_post_commit_cleanup_failure_leaves_success_and_pending_journal(
    error_type: type[Exception],
    monkeypatch: pytest.MonkeyPatch,
    source_video: Path,
    tmp_path: Path,
) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source_video, 1, ScoreWeights(multishot=1))
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)
    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: media_info(path),
        renderer=controlled_renderer,
        media_verifier=controlled_media_verifier,
    )
    pipeline.render(job.job_id, (TimeRange(0.1, 0.6),))
    old_generation = next(
        relative.rsplit("/", 2)[0]
        for name, relative in repository.list_artifacts(job.job_id).items()
        if name == "highlight"
    )
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)
    real_store = pipeline.generation_store

    def failing_store(job_id: str) -> object:
        real_store(job_id)

        class FailingStore:
            def recover(self) -> None:
                raise error_type("simulated post-commit cleanup failure")

        return FailingStore()

    monkeypatch.setattr(pipeline, "generation_store", failing_store)

    rendered = pipeline.render(job.job_id, (TimeRange(0.2, 0.9),))

    assert rendered.output.is_file()
    assert repository.get(job.job_id).status == JobStatus.SUCCEEDED
    assert repository.list_cleanup(job.job_id) == (old_generation,)


def test_render_edl_construction_failure_is_persisted(tmp_path: Path) -> None:
    source = tmp_path / "missing-source.mp4"
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source, 1, ScoreWeights(multishot=1))
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)
    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: media_info(path),
    )

    with pytest.raises(MediaError):
        pipeline.render(job.job_id, (TimeRange(0.1, 0.8),))

    failed = repository.get(job.job_id)
    assert failed.status == JobStatus.FAILED
    assert failed.error


def test_render_probe_failure_is_persisted(tmp_path: Path) -> None:
    source = tmp_path / "match.mp4"
    source.write_bytes(b"source")
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source, 1, ScoreWeights(multishot=1))
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)

    def failed_probe(_: Path) -> MediaInfo:
        raise MediaError("probe failed")

    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=failed_probe,
    )

    with pytest.raises(MediaError, match="probe failed"):
        pipeline.render(job.job_id, (TimeRange(0.1, 0.8),))

    failed = repository.get(job.job_id)
    assert failed.status == JobStatus.FAILED
    assert failed.error == "probe failed"


def test_real_extract_and_render_boundary_integration(
    source_video: Path, tmp_path: Path
) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source_video, 0.6, ScoreWeights(multishot=1))
    pipeline = AnalysisPipeline(repository, tmp_path / "workspaces")

    analysis = pipeline.analyze(job.job_id)
    rendered = pipeline.render(job.job_id, (TimeRange(0.2, 0.8),))

    assert analysis.signal_cache_key
    assert repository.get(job.job_id).status == JobStatus.SUCCEEDED
    assert rendered.verification.ok
    assert probe_media(rendered.output).duration_s == pytest.approx(0.6, abs=0.15)
    assert repository.get_artifact(job.job_id, "highlight").endswith(
        "/exports/highlight.mp4"
    )
