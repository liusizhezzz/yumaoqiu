"""Validated edit decision lists and FFmpeg rendering for full rally segments."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from itertools import pairwise
from math import floor, isfinite
from pathlib import Path

import cv2
import numpy as np

from badminton_highlight.domain import TimeRange
from badminton_highlight.media import (
    MediaError,
    VerificationResult,
    probe_media,
    verify_media,
)

_OUTPUT_WIDTH = 1280
_OUTPUT_HEIGHT = 720
_AUDIO_FADE_S = 0.03
_COARSE_FPS = 2.0
_FINE_FPS = 30.0
_MATCH_CONFIDENCE = 0.80
_JUMP_PENALTY = 0.05
_TIME_EPSILON_S = 1e-6


@dataclass(frozen=True)
class EdlSegment:
    segment_id: str
    source_range: TimeRange

    @property
    def interval(self) -> TimeRange:
        """Compatibility name for the selected source-time interval."""
        return self.source_range


@dataclass(frozen=True)
class EditDecisionList:
    source: Path
    segments: tuple[EdlSegment, ...]

    def __post_init__(self) -> None:
        if not self.segments:
            raise ValueError("EDL must contain at least one segment")
        source_info = probe_media(self.source)
        ordered = tuple(sorted(self.segments, key=lambda segment: segment.source_range.start))
        for previous, current in pairwise(ordered):
            if current.source_range.start < previous.source_range.end:
                raise ValueError("EDL segments overlap in source time")
        for segment in ordered:
            if segment.source_range.end > source_info.duration_s:
                raise ValueError("EDL segment exceeds source duration")
        object.__setattr__(self, "segments", ordered)

    @property
    def expected_duration_s(self) -> float:
        return sum(segment.source_range.duration for segment in self.segments)


@dataclass(frozen=True)
class RenderReport:
    output: Path
    clips: tuple[Path, ...]
    actual_duration_s: float
    verification: VerificationResult


@dataclass(frozen=True)
class ReferenceMatch:
    """A confident mapping from highlight time back to source time."""

    segment_id: str
    source_range: TimeRange
    highlight_range: TimeRange
    confidence: float

    def __post_init__(self) -> None:
        if not isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be between zero and one")

    @property
    def interval(self) -> TimeRange:
        """Compatibility name for the matched source-time interval."""
        return self.source_range


@dataclass(frozen=True)
class ReferenceEdlResult:
    """Recovered confident cuts plus explicitly unassigned highlight time."""

    source: Path
    highlight: Path
    matches: tuple[ReferenceMatch, ...]
    unmatched: tuple[TimeRange, ...]
    coverage: float

    def __post_init__(self) -> None:
        if not isfinite(self.coverage) or not 0 <= self.coverage <= 1:
            raise ValueError("coverage must be between zero and one")
        for previous, current in pairwise(self.matches):
            if previous.source_range.end > current.source_range.start:
                raise ValueError("reference matches must be monotonic and non-overlapping")
            if previous.highlight_range.end > current.highlight_range.start + _TIME_EPSILON_S:
                raise ValueError("highlight matches must be monotonic and non-overlapping")
        for previous, current in pairwise(self.unmatched):
            if previous.end > current.start + _TIME_EPSILON_S:
                raise ValueError("unmatched highlight ranges must be ordered and non-overlapping")
        highlight_intervals = sorted(
            [match.highlight_range for match in self.matches] + list(self.unmatched),
            key=lambda interval: interval.start,
        )
        for previous, current in pairwise(highlight_intervals):
            if previous.end > current.start + _TIME_EPSILON_S:
                raise ValueError("matches and unmatched must not overlap on highlight time")


def frame_descriptor(frame: np.ndarray) -> np.ndarray:
    """Return a compact luminance-and-edge descriptor for one video frame."""
    if frame.ndim == 2:
        gray = frame
    else:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    edges = cv2.Sobel(small, cv2.CV_32F, 1, 1)
    vector = np.concatenate((small.ravel(), np.abs(edges).ravel()))
    normalized = (vector - vector.mean()) / (vector.std() + 1e-6)
    return normalized / (np.linalg.norm(normalized) + 1e-6)


def _extract_descriptors(path: Path, fps: float) -> np.ndarray:
    """Decode a continuous fixed-rate frame sequence without random seeks."""
    try:
        process = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(path),
                "-vf",
                f"fps={fps},scale=32:18,format=gray",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "gray",
                "pipe:1",
            ],
            capture_output=True,
            check=False,
        )
    except OSError as error:
        raise MediaError(f"failed to run ffmpeg: {error}") from error
    if process.returncode != 0:
        message = process.stderr.decode("utf-8", errors="replace").strip()
        raise MediaError(message or f"failed to decode descriptors for {path}")
    pixels = np.frombuffer(process.stdout, dtype=np.uint8)
    frame_size = 32 * 18
    if pixels.size == 0 or pixels.size % frame_size:
        raise MediaError(f"failed to decode complete video frames from {path}")
    frames = pixels.reshape((-1, 18, 32))
    return np.stack([frame_descriptor(frame) for frame in frames])


def _monotonic_alignment(source: np.ndarray, highlight: np.ndarray) -> np.ndarray:
    """Viterbi alignment allowing contiguous playback or penalized forward cuts."""
    similarities = np.clip(highlight @ source.T, -1.0, 1.0)
    costs = 1.0 - similarities
    highlight_count, source_count = costs.shape
    if highlight_count == 0 or source_count < highlight_count:
        raise MediaError("source/highlight descriptor sequences cannot be aligned")
    back = np.full((highlight_count, source_count), -1, dtype=np.int32)
    previous = costs[0].copy()
    for row in range(1, highlight_count):
        prefix_cost = np.minimum.accumulate(previous)
        prefix_arg = np.empty(source_count, dtype=np.int32)
        best_index = 0
        for index in range(source_count):
            if previous[index] < previous[best_index]:
                best_index = index
            prefix_arg[index] = best_index

        current = np.full(source_count, np.inf, dtype=np.float32)
        for source_index in range(1, source_count):
            contiguous_cost = previous[source_index - 1]
            predecessor = source_index - 1
            if source_index >= 2:
                jump_cost = prefix_cost[source_index - 2] + _JUMP_PENALTY
                if jump_cost < contiguous_cost:
                    contiguous_cost = jump_cost
                    predecessor = int(prefix_arg[source_index - 2])
            current[source_index] = costs[row, source_index] + contiguous_cost
            back[row, source_index] = predecessor
        previous = current

    path = np.empty(highlight_count, dtype=np.int32)
    path[-1] = int(np.argmin(previous))
    for row in range(highlight_count - 1, 0, -1):
        path[row - 1] = back[row, path[row]]
    return path


def _path_segments(path: np.ndarray) -> list[tuple[int, int]]:
    """Split a coarse alignment at every non-contiguous source transition."""
    boundaries = [0]
    boundaries.extend(index for index in range(1, len(path)) if path[index] != path[index - 1] + 1)
    boundaries.append(len(path))
    return list(pairwise(boundaries))


def _fine_start(
    source: Path,
    highlight: Path,
    coarse_source_s: float,
    coarse_highlight_s: float,
) -> tuple[float, float, float]:
    """Detect the highlight hard cut, then match its sequence near the coarse source time."""

    def extract_window(path: Path, start: float, duration: float) -> np.ndarray:
        try:
            process = subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-ss",
                    f"{start:.6f}",
                    "-i",
                    str(path),
                    "-t",
                    f"{duration:.6f}",
                    "-vf",
                    "fps=30,scale=32:18,format=gray",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "gray",
                    "pipe:1",
                ],
                capture_output=True,
                check=False,
            )
        except OSError as error:
            raise MediaError(f"failed to run ffmpeg: {error}") from error
        if process.returncode != 0:
            message = process.stderr.decode("utf-8", errors="replace").strip()
            raise MediaError(message or f"failed to refine alignment for {path}")
        pixels = np.frombuffer(process.stdout, dtype=np.uint8)
        frames = pixels[: pixels.size // 576 * 576].reshape((-1, 18, 32))
        if not len(frames):
            raise MediaError(f"no frames decoded while refining {path}")
        return np.stack([frame_descriptor(frame) for frame in frames])

    if coarse_highlight_s == 0:
        highlight_cut_s = 0.0
    else:
        cut_window_start = max(0.0, coarse_highlight_s - 0.5)
        cut_descriptors = extract_window(highlight, cut_window_start, 1.0)
        adjacent_similarity = np.sum(cut_descriptors[:-1] * cut_descriptors[1:], axis=1)
        cut_index = int(np.argmin(adjacent_similarity)) + 1
        highlight_cut_s = cut_window_start + cut_index / _FINE_FPS

    source_window_start = max(0.0, coarse_source_s - 0.65)
    source_descriptors = extract_window(source, source_window_start, 1.7)
    highlight_descriptors = extract_window(highlight, highlight_cut_s, 0.5)
    sample_count = min(12, len(highlight_descriptors), len(source_descriptors))
    best_score = -1.0
    best_source_index = 0
    high_sequence = highlight_descriptors[:sample_count]
    for source_index in range(max(1, len(source_descriptors) - sample_count + 1)):
        source_sequence = source_descriptors[source_index : source_index + sample_count]
        score = float(np.mean(np.sum(high_sequence * source_sequence, axis=1)))
        if score > best_score:
            best_score = score
            best_source_index = source_index
    return (
        source_window_start + best_source_index / _FINE_FPS,
        highlight_cut_s,
        max(0.0, min(1.0, best_score)),
    )


def _merge_ranges(ranges: list[TimeRange]) -> tuple[TimeRange, ...]:
    if not ranges:
        return ()
    merged = [ranges[0]]
    for interval in ranges[1:]:
        previous = merged[-1]
        if interval.start <= previous.end + 1e-6:
            merged[-1] = TimeRange(previous.start, max(previous.end, interval.end))
        else:
            merged.append(interval)
    return tuple(merged)


def _union_duration(ranges: list[TimeRange]) -> float:
    """Return covered time once even if a caller accidentally supplies overlap."""
    if not ranges:
        return 0.0
    ordered = sorted(ranges, key=lambda interval: interval.start)
    total = 0.0
    current_start = ordered[0].start
    current_end = ordered[0].end
    for interval in ordered[1:]:
        if interval.start <= current_end + _TIME_EPSILON_S:
            current_end = max(current_end, interval.end)
        else:
            total += current_end - current_start
            current_start = interval.start
            current_end = interval.end
    return total + current_end - current_start


def recover_reference_edl(
    source: Path, highlight: Path, work_dir: Path
) -> ReferenceEdlResult:
    """Recover a pure-cut reference EDL with monotonic, confidence-gated matches."""
    source = Path(source)
    highlight = Path(highlight)
    source_info = probe_media(source)
    highlight_info = probe_media(highlight)
    work_dir.mkdir(parents=True, exist_ok=True)
    source_descriptors = _extract_descriptors(source, _COARSE_FPS)
    highlight_descriptors = _extract_descriptors(highlight, _COARSE_FPS)
    np.save(work_dir / "source-descriptors.npy", source_descriptors)
    np.save(work_dir / "highlight-descriptors.npy", highlight_descriptors)
    path = _monotonic_alignment(source_descriptors, highlight_descriptors)
    coarse_segments = _path_segments(path)

    refined: list[tuple[float, float, float]] = []
    for high_start_index, _ in coarse_segments:
        refined.append(
            _fine_start(
                source,
                highlight,
                float(path[high_start_index]) / _COARSE_FPS,
                float(high_start_index) / _COARSE_FPS,
            )
        )
    monotonic_refined: list[tuple[float, float, float]] = []
    last_highlight_start = 0.0
    for source_start, highlight_start, confidence in refined:
        highlight_start = max(last_highlight_start, highlight_start)
        monotonic_refined.append((source_start, highlight_start, confidence))
        last_highlight_start = highlight_start
    refined = monotonic_refined
    matches: list[ReferenceMatch] = []
    unmatched: list[TimeRange] = []
    for index, (source_start, highlight_start, confidence) in enumerate(refined):
        highlight_end = (
            refined[index + 1][1] if index + 1 < len(refined) else highlight_info.duration_s
        )
        if highlight_end <= highlight_start:
            continue
        duration = highlight_end - highlight_start
        source_end = min(source_info.duration_s, source_start + duration)
        matched_duration = source_end - source_start
        if confidence < _MATCH_CONFIDENCE or matched_duration <= 0:
            unmatched.append(TimeRange(highlight_start, highlight_end))
            continue
        matched_highlight_end = highlight_start + matched_duration
        candidate = ReferenceMatch(
            segment_id=f"reference-{index + 1:03d}",
            source_range=TimeRange(source_start, source_end),
            highlight_range=TimeRange(highlight_start, matched_highlight_end),
            confidence=confidence,
        )
        if matches and matches[-1].source_range.end > candidate.source_range.start:
            unmatched.append(TimeRange(highlight_start, highlight_end))
            continue
        matches.append(candidate)
        if matched_highlight_end < highlight_end - 1e-6:
            unmatched.append(TimeRange(matched_highlight_end, highlight_end))

    covered = _union_duration([match.highlight_range for match in matches])
    coverage = min(1.0, covered / highlight_info.duration_s)
    return ReferenceEdlResult(
        source=source,
        highlight=highlight,
        matches=tuple(matches),
        unmatched=_merge_ranges(unmatched),
        coverage=coverage,
    )


def _run_ffmpeg(arguments: list[str]) -> None:
    try:
        result = subprocess.run(
            ["ffmpeg", "-y", *arguments], capture_output=True, text=True, check=False
        )
    except OSError as error:
        raise MediaError(f"failed to run ffmpeg: {error}") from error
    if result.returncode != 0:
        raise MediaError(result.stderr.strip() or "ffmpeg failed")


def _concat_entry(path: Path) -> str:
    return "file '" + str(path.resolve()).replace("'", "'\\''") + "'\n"


def _timeline_frame_counts(edl: EditDecisionList, frame_rate: int = 30) -> tuple[int, ...]:
    """Apportion the final CFR frame budget without dropping any segment."""
    exact = [segment.source_range.duration * frame_rate for segment in edl.segments]
    total_frames = max(len(exact), floor(sum(exact) + 0.5))
    counts = [max(1, floor(value)) for value in exact]
    difference = total_frames - sum(counts)
    if difference > 0:
        order = sorted(range(len(exact)), key=lambda index: (-(exact[index] % 1), index))
        for offset in range(difference):
            counts[order[offset % len(order)]] += 1
    elif difference < 0:
        order = sorted(range(len(exact)), key=lambda index: (exact[index] % 1, index))
        for index in order:
            removable = min(counts[index] - 1, -difference)
            counts[index] -= removable
            difference += removable
            if difference == 0:
                break
    return tuple(counts)


def _render_segment(
    source: Path,
    segment: EdlSegment,
    output: Path,
    has_audio: bool,
) -> None:
    interval = segment.source_range
    video_filter = (
        f"scale={_OUTPUT_WIDTH}:{_OUTPUT_HEIGHT}:force_original_aspect_ratio=decrease,"
        f"pad={_OUTPUT_WIDTH}:{_OUTPUT_HEIGHT}:(ow-iw)/2:(oh-ih)/2:black,format=yuv420p"
    )
    arguments = [
        "-ss",
        f"{interval.start:.6f}",
        "-i",
        str(source),
        "-t",
        f"{interval.duration:.6f}",
        "-map",
        "0:v:0",
        "-vf",
        video_filter,
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-r",
        "30",
    ]
    if has_audio:
        fade_s = min(_AUDIO_FADE_S, interval.duration / 2)
        fade_out_start_s = max(0.0, interval.duration - fade_s)
        arguments.extend(
            [
                "-map",
                "0:a:0",
                "-af",
                (
                    f"afade=t=in:st=0:d={fade_s:.6f},"
                    f"afade=t=out:st={fade_out_start_s:.6f}:d={fade_s:.6f}"
                ),
                "-c:a",
                "aac",
                "-ar",
                "48000",
                "-ac",
                "1",
            ]
        )
    else:
        arguments.append("-an")
    arguments.extend(["-movflags", "+faststart", str(output)])
    _run_ffmpeg(arguments)


def render_edl(edl: EditDecisionList, output: Path, clips_dir: Path) -> RenderReport:
    """Render independent clips and a source-interval-faithful final timeline."""
    source_info = probe_media(edl.source)
    output.parent.mkdir(parents=True, exist_ok=True)
    clips_dir.mkdir(parents=True, exist_ok=True)
    clips: list[Path] = []
    for index, segment in enumerate(edl.segments, start=1):
        clip = clips_dir / f"{index:03d}-{segment.segment_id}.mp4"
        _render_segment(edl.source, segment, clip, source_info.has_audio)
        clip_verification = verify_media(
            clip,
            expected_duration_s=segment.source_range.duration,
            require_audio=source_info.has_audio,
        )
        if not clip_verification.ok:
            detail = "; ".join(clip_verification.errors) or "unknown verification error"
            raise MediaError(f"clip {clip.name} verification failed: {detail}")
        clips.append(clip)
    concat_list = clips_dir / "concat.txt"
    concat_list.write_text("".join(_concat_entry(clip) for clip in clips), encoding="utf-8")
    expected_duration = edl.expected_duration_s
    filters: list[str] = []
    concat_inputs: list[str] = []
    frame_counts = _timeline_frame_counts(edl)
    video_filter = (
        f"scale={_OUTPUT_WIDTH}:{_OUTPUT_HEIGHT}:force_original_aspect_ratio=decrease,"
        f"pad={_OUTPUT_WIDTH}:{_OUTPUT_HEIGHT}:(ow-iw)/2:(oh-ih)/2:black,format=yuv420p"
    )
    for index, (segment, frame_count) in enumerate(
        zip(edl.segments, frame_counts, strict=True)
    ):
        interval = segment.source_range
        filters.append(
            f"[0:v:0]trim=start={interval.start:.6f}:end={interval.end:.6f},"
            "setpts=PTS-STARTPTS,fps=30,tpad=stop_mode=clone:stop_duration=0.034,"
            f"trim=end_frame={frame_count},setpts=N/(30*TB),{video_filter}[v{index}]"
        )
        concat_inputs.append(f"[v{index}]")
        if source_info.has_audio:
            fade_s = min(_AUDIO_FADE_S, interval.duration / 2)
            fade_out_start_s = max(0.0, interval.duration - fade_s)
            filters.append(
                f"[0:a:0]atrim=start={interval.start:.6f}:end={interval.end:.6f},"
                "asetpts=PTS-STARTPTS,"
                f"afade=t=in:st=0:d={fade_s:.6f},"
                f"afade=t=out:st={fade_out_start_s:.6f}:d={fade_s:.6f}[a{index}]"
            )
            concat_inputs.append(f"[a{index}]")
    filters.append(
        f"{''.join(concat_inputs)}concat=n={len(edl.segments)}:"
        f"v=1:a={int(source_info.has_audio)}[timeline_v]"
        + ("[timeline_a]" if source_info.has_audio else "")
    )
    filters.append("[timeline_v]format=yuv420p[outv]")
    if source_info.has_audio:
        filters.append(
            f"[timeline_a]apad=whole_dur={expected_duration:.6f},"
            f"atrim=duration={expected_duration:.6f},asetpts=PTS-STARTPTS[outa]"
        )
    arguments = [
        "-i",
        str(edl.source),
        "-filter_complex",
        ";".join(filters),
        "-map",
        "[outv]",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-r",
        "30",
    ]
    if source_info.has_audio:
        arguments.extend(
            [
                "-map",
                "[outa]",
                "-c:a",
                "aac",
                "-ar",
                "48000",
                "-ac",
                "1",
            ]
        )
    else:
        arguments.append("-an")
    arguments.extend(["-movflags", "+faststart", str(output)])
    _run_ffmpeg(arguments)
    verification = verify_media(
        output,
        expected_duration_s=edl.expected_duration_s,
        require_audio=source_info.has_audio,
    )
    return RenderReport(
        output=output,
        clips=tuple(clips),
        actual_duration_s=verification.actual_duration_s,
        verification=verification,
    )
