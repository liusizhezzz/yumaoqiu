from __future__ import annotations

import json
import subprocess
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
import pytest

from badminton_highlight.cli import main
from badminton_highlight.domain import TimeRange
from badminton_highlight.edl import (
    EditDecisionList,
    EdlSegment,
    ReferenceEdlResult,
    ReferenceMatch,
    _render_segment,
    recover_reference_edl,
    render_edl,
)
from badminton_highlight.media import (
    MediaError,
    MediaInfo,
    VerificationResult,
    probe_media,
)


@pytest.fixture
def repeated_source(tmp_path: Path) -> Path:
    """Create three identical visual cycles so single-frame lookup is ambiguous."""
    cycle = tmp_path / "cycle.mp4"
    source = tmp_path / "repeated-source.mp4"
    commands = (
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=320x180:r=30:d=3",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-an",
            str(cycle),
        ],
        [
            "ffmpeg",
            "-y",
            "-stream_loop",
            "2",
            "-i",
            str(cycle),
            "-t",
            "9",
            "-c",
            "copy",
            str(source),
        ],
    )
    for command in commands:
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise RuntimeError(result.stderr)
    return source


def render_ranges(source: Path, ranges: tuple[TimeRange, ...], output: Path) -> Path:
    """Render an independent hard-cut reference from literal source ranges."""
    filters: list[str] = []
    inputs: list[str] = []
    for index, interval in enumerate(ranges):
        filters.append(
            f"[0:v]trim=start={interval.start}:end={interval.end},setpts=PTS-STARTPTS[v{index}]"
        )
        inputs.append(f"[v{index}]")
    filters.append(f"{''.join(inputs)}concat=n={len(ranges)}:v=1:a=0[outv]")
    result = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(source),
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[outv]",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(output),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr)
    return output


def render_solid_video(output: Path, duration_s: float = 1.0) -> Path:
    result = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c=red:s=320x180:r=30:d={duration_s}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-an",
            str(output),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr)
    return output


def render_fractional_marker_video(output: Path) -> Path:
    """Create 18 short source intervals with independently recognizable luminance."""
    filters = []
    for index in range(18):
        start = index * 0.15
        end = start + 0.11
        level = 24 + index * 12
        filters.append(
            "drawbox=x=0:y=0:w=iw:h=ih:"
            f"color=0x{level:02x}{level:02x}{level:02x}:t=fill:"
            f"enable=between(t\\,{start:.2f}\\,{end:.2f})"
        )
    result = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=320x180:r=30:d=3",
            "-vf",
            ",".join(filters),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-an",
            str(output),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr)
    return output


def render_half_black_half_white_video(output: Path, frame_rate: int) -> Path:
    """Create a one-second source whose temporal halves are visually distinct."""
    result = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c=black:s=320x180:r={frame_rate}:d=1",
            "-vf",
            "drawbox=x=0:y=0:w=iw:h=ih:color=white:t=fill:enable=gte(t\\,0.5)",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-an",
            str(output),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr)
    return output


def assert_highlight_partition(
    result: ReferenceEdlResult, duration_s: float, *, epsilon: float = 1e-6
) -> None:
    """Assert matches and unmatched form one non-overlapping highlight partition."""
    intervals = sorted(
        [match.highlight_range for match in result.matches] + list(result.unmatched),
        key=lambda interval: interval.start,
    )
    assert intervals[0].start == pytest.approx(0.0, abs=epsilon)
    for previous, current in pairwise(intervals):
        assert previous.end == pytest.approx(current.start, abs=epsilon)
    assert intervals[-1].end == pytest.approx(duration_s, abs=epsilon)


def test_recovery_uses_sequence_and_monotonic_order(
    repeated_source: Path, tmp_path: Path
) -> None:
    """Repeated frames must be resolved by sequence order, never backward jumps."""
    expected = (TimeRange(1.0, 2.0), TimeRange(4.0, 5.2), TimeRange(7.0, 8.0))
    manual = render_ranges(repeated_source, expected, tmp_path / "manual.mp4")

    result = recover_reference_edl(repeated_source, manual, tmp_path / "work")

    assert result.coverage > 0.9
    assert [match.interval.start for match in result.matches] == pytest.approx(
        [1, 4, 7], abs=0.3
    )
    assert all(
        left.interval.end <= right.interval.start for left, right in pairwise(result.matches)
    )
    assert_highlight_partition(result, probe_media(manual).duration_s)


def test_recovery_monotonizes_backward_fine_cuts_before_building_intervals(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A later fine cut may not restart highlight time before an accepted boundary."""
    source = tmp_path / "source.mp4"
    highlight = tmp_path / "highlight.mp4"

    def fake_probe(path: Path) -> MediaInfo:
        duration_s = 30.0 if path == source else 10.0
        return MediaInfo(path, duration_s, 320, 180, 30.0, "h264", False, None, None)

    fine_points = iter(
        ((0.0, 0.0, 0.99), (6.0, 5.4, 0.99), (12.0, 5.2, 0.99), (18.0, 8.0, 0.99))
    )
    monkeypatch.setattr("badminton_highlight.edl.probe_media", fake_probe)
    monkeypatch.setattr(
        "badminton_highlight.edl._extract_descriptors",
        lambda *_: np.zeros((4, 2)),
    )
    monkeypatch.setattr(
        "badminton_highlight.edl._monotonic_alignment",
        lambda *_: np.array((0, 1, 2, 3)),
    )
    monkeypatch.setattr(
        "badminton_highlight.edl._path_segments", lambda _: [(0, 1), (1, 2), (2, 3), (3, 4)]
    )
    monkeypatch.setattr("badminton_highlight.edl._fine_start", lambda *_: next(fine_points))

    result = recover_reference_edl(source, highlight, tmp_path / "work")

    assert [match.highlight_range for match in result.matches] == [
        TimeRange(0.0, 5.4),
        TimeRange(5.4, 8.0),
        TimeRange(8.0, 10.0),
    ]
    assert result.coverage == 1.0
    assert_highlight_partition(result, 10.0)


def test_reference_result_rejects_overlapping_highlight_matches(tmp_path: Path) -> None:
    """The result contract must reject overlapping highlight intervals independently."""
    matches = (
        ReferenceMatch("a", TimeRange(0, 5), TimeRange(0, 5.4), 0.9),
        ReferenceMatch("b", TimeRange(6, 9), TimeRange(5.2, 8), 0.9),
    )

    with pytest.raises(ValueError, match="highlight matches"):
        ReferenceEdlResult(tmp_path / "source", tmp_path / "highlight", matches, (), 0.82)


def test_reference_result_rejects_match_unmatched_highlight_overlap(tmp_path: Path) -> None:
    """Unmatched time must never cover highlight time already assigned to a match."""
    matches = (ReferenceMatch("a", TimeRange(0, 5), TimeRange(0, 5), 0.9),)

    with pytest.raises(ValueError, match="matches and unmatched"):
        ReferenceEdlResult(
            tmp_path / "source",
            tmp_path / "highlight",
            matches,
            (TimeRange(4.9, 8),),
            0.625,
        )


def test_recovery_leaves_low_confidence_highlight_time_unmatched(
    repeated_source: Path, tmp_path: Path
) -> None:
    """Unrelated footage must not receive an invented source interval."""
    unrelated = render_solid_video(tmp_path / "unrelated.mp4")

    result = recover_reference_edl(repeated_source, unrelated, tmp_path / "work")

    assert result.matches == ()
    assert result.unmatched == (TimeRange(0.0, 1.0),)
    assert result.coverage == 0.0
    assert_highlight_partition(result, 1.0)


def test_recovery_keeps_proven_match_to_source_eof_and_only_unmatches_extra_tail(
    tmp_path: Path,
) -> None:
    """Container tail past source EOF must not discard the preceding proven sequence."""
    unique_source = tmp_path / "unique-source.mp4"
    source_result = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "mandelbrot=s=320x180:r=30",
            "-t",
            "9",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-an",
            str(unique_source),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if source_result.returncode != 0:
        raise RuntimeError(source_result.stderr)
    final_cut = render_ranges(
        unique_source, (TimeRange(8.0, 9.0),), tmp_path / "final-cut.mp4"
    )
    padded = tmp_path / "padded-final-cut.mp4"
    result = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(final_cut),
            "-vf",
            "tpad=stop_mode=clone:stop_duration=0.3",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(padded),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr)

    recovery = recover_reference_edl(unique_source, padded, tmp_path / "work")

    assert recovery.matches
    assert recovery.matches[-1].source_range.end == pytest.approx(9.0, abs=0.05)
    assert recovery.unmatched
    assert recovery.unmatched[-1].end == pytest.approx(probe_media(padded).duration_s)
    assert recovery.coverage > 0.7
    assert_highlight_partition(recovery, probe_media(padded).duration_s)


def test_recover_edl_cli_creates_parent_and_writes_machine_readable_json(
    repeated_source: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Automation must get stable JSON both on disk and standard output."""
    expected = (TimeRange(1.0, 2.0), TimeRange(4.0, 5.2), TimeRange(7.0, 8.0))
    manual = render_ranges(repeated_source, expected, tmp_path / "manual.mp4")
    output = tmp_path / "nested" / "reference-edl.json"

    exit_code = main(
        [
            "recover-edl",
            "--source",
            str(repeated_source),
            "--highlight",
            str(manual),
            "--output",
            str(output),
        ]
    )

    stdout_payload = json.loads(capsys.readouterr().out)
    file_payload = json.loads(output.read_text(encoding="utf-8"))
    assert exit_code == 0
    assert stdout_payload == file_payload
    assert file_payload["coverage"] > 0.9
    assert len(file_payload["matches"]) == 3
    assert all(0 <= match["confidence"] <= 1 for match in file_payload["matches"])
    assert file_payload["unmatched"] == []


def test_edl_rejects_overlap(source_video: Path) -> None:
    """Overlapping source intervals would duplicate footage in the highlight."""
    with pytest.raises(ValueError, match="overlap"):
        EditDecisionList(
            source_video,
            (EdlSegment("a", TimeRange(0, 1)), EdlSegment("b", TimeRange(0.5, 2))),
        )


def test_edl_sorts_source_ranges(source_video: Path) -> None:
    """Out-of-order caller input must render deterministically by source time."""
    edl = EditDecisionList(
        source_video,
        (EdlSegment("late", TimeRange(1.5, 2.0)), EdlSegment("early", TimeRange(0.1, 0.5))),
    )

    assert [segment.segment_id for segment in edl.segments] == ["early", "late"]


def test_edl_rejects_ranges_beyond_source_duration(source_video: Path) -> None:
    """A cut past EOF must fail before ffmpeg creates a truncated highlight."""
    with pytest.raises(ValueError, match="source duration"):
        EditDecisionList(source_video, (EdlSegment("past-end", TimeRange(2.5, 3.1)),))


def test_edl_accepts_segment_ending_at_exact_source_eof(source_video: Path) -> None:
    """The half-open source interval may end at, but never after, the source EOF."""
    edl = EditDecisionList(source_video, (EdlSegment("to-eof", TimeRange(2.5, 3.0)),))

    assert edl.segments[0].source_range.end == 3.0


def test_edl_rejects_even_sub_millisecond_range_past_source_duration(source_video: Path) -> None:
    """A tolerance would let FFmpeg silently truncate a nominally full rally."""
    with pytest.raises(ValueError, match="source duration"):
        EditDecisionList(source_video, (EdlSegment("past-eof", TimeRange(2.5, 3.0005)),))


def test_render_segment_hands_ffmpeg_30ms_fade_at_both_audio_boundaries(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A normal rally clip must be handed to FFmpeg with 30ms fade-in/out."""
    captured: list[list[str]] = []
    monkeypatch.setattr(
        "badminton_highlight.edl._run_ffmpeg", lambda arguments: captured.append(arguments)
    )

    _render_segment(
        tmp_path / "source.mp4",
        EdlSegment("one-second", TimeRange(0, 1)),
        tmp_path / "clip.mp4",
        has_audio=True,
    )

    arguments = captured[0]
    assert arguments[arguments.index("-af") + 1] == (
        "afade=t=in:st=0:d=0.030000,afade=t=out:st=0.970000:d=0.030000"
    )


def test_render_preserves_audio_and_duration(source_video: Path, tmp_path: Path) -> None:
    """Rendered clips must concatenate selected audio and source-time duration."""
    edl = EditDecisionList(
        source_video,
        (EdlSegment("a", TimeRange(0.1, 0.8)), EdlSegment("b", TimeRange(1.4, 2.2))),
    )

    report = render_edl(edl, tmp_path / "highlight.mp4", tmp_path / "clips")

    assert report.verification.ok
    assert report.actual_duration_s == pytest.approx(1.5, abs=0.15)
    assert probe_media(report.output).has_audio is True
    assert probe_media(report.output).width == 1280
    assert probe_media(report.output).height == 720


def test_render_rejects_one_invalid_independent_clip_before_returning(
    monkeypatch: pytest.MonkeyPatch, source_video: Path, tmp_path: Path
) -> None:
    """One bad clip must fail the render even when the final highlight is valid."""
    edl = EditDecisionList(
        source_video,
        (EdlSegment("a", TimeRange(0.1, 0.8)), EdlSegment("b", TimeRange(1.4, 2.2))),
    )

    def reject_second_clip(
        path: Path, expected_duration_s: float, require_audio: bool
    ) -> VerificationResult:
        if path.name == "002-b.mp4":
            return VerificationResult(
                False,
                expected_duration_s,
                require_audio,
                ("pixel format mismatch",),
            )
        return VerificationResult(True, expected_duration_s, require_audio, ())

    monkeypatch.setattr("badminton_highlight.edl.verify_media", reject_second_clip)

    with pytest.raises(MediaError, match="clip.*002-b.mp4.*pixel format"):
        render_edl(edl, tmp_path / "highlight.mp4", tmp_path / "clips")


def test_render_normalizes_accumulated_fractional_frame_durations(
    tmp_path: Path,
) -> None:
    """Duration correction must preserve every selected interval, including the tail."""
    marked_source = render_fractional_marker_video(tmp_path / "marked-source.mp4")
    intervals = tuple(
        TimeRange(index * 0.15, index * 0.15 + 0.11) for index in range(18)
    )
    edl = EditDecisionList(
        marked_source,
        tuple(
            EdlSegment(f"fractional-{index:02d}", interval)
            for index, interval in enumerate(intervals, start=1)
        ),
    )

    report = render_edl(edl, tmp_path / "fractional.mp4", tmp_path / "clips")

    assert report.verification.ok
    assert report.actual_duration_s == pytest.approx(edl.expected_duration_s, abs=1 / 30)
    assert probe_media(report.output).has_audio is False

    capture = cv2.VideoCapture(str(report.output))
    observed_levels: list[float] = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        observed_levels.append(float(frame.mean()))
    capture.release()

    expected_levels = [24 + index * 12 for index in range(18)]
    missing = [
        level
        for level in expected_levels
        if not any(abs(observed - level) <= 6 for observed in observed_levels)
    ]
    assert missing == []


@pytest.mark.parametrize("source_frame_rate", [60, 24])
def test_render_resamples_full_source_interval_before_applying_30fps_budget(
    tmp_path: Path, source_frame_rate: int
) -> None:
    """30 fps budgeting must retain both temporal halves at supported input rates."""
    source = render_half_black_half_white_video(
        tmp_path / f"source-{source_frame_rate}fps.mp4", source_frame_rate
    )
    edl = EditDecisionList(source, (EdlSegment("whole-second", TimeRange(0, 1)),))

    report = render_edl(
        edl,
        tmp_path / f"rendered-{source_frame_rate}fps.mp4",
        tmp_path / f"clips-{source_frame_rate}fps",
    )
    info = probe_media(report.output)
    capture = cv2.VideoCapture(str(report.output))
    frame_means: list[float] = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frame_means.append(float(frame.mean()))
    capture.release()

    assert report.verification.ok
    assert report.actual_duration_s == pytest.approx(1.0, abs=1 / 30)
    assert info.frame_rate == pytest.approx(30.0)
    assert len(frame_means) == 30
    assert min(frame_means) < 10
    assert max(frame_means) > 240


def test_render_silent_source_succeeds_without_audio(
    silent_source_video: Path, tmp_path: Path
) -> None:
    """A video-only source must render rather than forcing a nonexistent audio stream."""
    edl = EditDecisionList(silent_source_video, (EdlSegment("a", TimeRange(0.2, 1.0)),))

    report = render_edl(edl, tmp_path / "silent-highlight.mp4", tmp_path / "clips")

    assert report.verification.ok
    assert report.verification.has_audio is False
