"""FFprobe-backed media facts and output verification."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from pathlib import Path


class MediaError(RuntimeError):
    """Raised when FFprobe cannot establish a usable media contract."""


@dataclass(frozen=True)
class MediaInfo:
    path: Path
    duration_s: float
    width: int
    height: int
    frame_rate: float
    video_codec: str
    has_audio: bool
    audio_sample_rate: int | None
    audio_channels: int | None
    pixel_format: str | None = None
    audio_codec: str | None = None
    video_stream_count: int = 1
    audio_stream_count: int | None = None
    unexpected_stream_types: tuple[str, ...] = ()


@dataclass(frozen=True)
class VerificationResult:
    ok: bool
    actual_duration_s: float
    has_audio: bool
    errors: tuple[str, ...] = ()


def _run_ffprobe(path: Path) -> dict[str, object]:
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_streams",
                "-show_format",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as error:
        raise MediaError(f"failed to run ffprobe: {error}") from error
    if result.returncode != 0:
        raise MediaError(result.stderr.strip() or "ffprobe failed")
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise MediaError(f"ffprobe returned invalid JSON: {error}") from error
    if not isinstance(payload, dict):
        raise MediaError("ffprobe returned an invalid payload")
    return payload


def _frame_rate(value: object) -> float:
    if not isinstance(value, str) or "/" not in value:
        raise MediaError("ffprobe reported an invalid frame rate")
    numerator_text, denominator_text = value.split("/", maxsplit=1)
    try:
        numerator = float(numerator_text)
        denominator = float(denominator_text)
    except ValueError as error:
        raise MediaError("ffprobe reported an invalid frame rate") from error
    if not isfinite(numerator) or not isfinite(denominator) or numerator <= 0 or denominator <= 0:
        raise MediaError("ffprobe reported an invalid frame rate")
    try:
        rate = numerator / denominator
    except OverflowError as error:
        raise MediaError("ffprobe reported an invalid frame rate") from error
    if not isfinite(rate) or rate <= 0:
        raise MediaError("ffprobe reported an invalid frame rate")
    return rate


def probe_media(path: Path) -> MediaInfo:
    """Return real stream metadata or a descriptive :class:`MediaError`."""
    payload = _run_ffprobe(path)
    streams = payload.get("streams")
    format_info = payload.get("format")
    if not isinstance(streams, list) or not isinstance(format_info, dict):
        raise MediaError("ffprobe response is missing streams or format")
    video_streams = [
        stream
        for stream in streams
        if isinstance(stream, dict) and stream.get("codec_type") == "video"
    ]
    video = video_streams[0] if video_streams else None
    if not isinstance(video, dict):
        raise MediaError("input has no video stream")
    audio_streams = [
        stream
        for stream in streams
        if isinstance(stream, dict) and stream.get("codec_type") == "audio"
    ]
    audio = audio_streams[0] if audio_streams else None
    try:
        duration_s = float(format_info["duration"])
        width = int(video["width"])
        height = int(video["height"])
        video_codec = str(video["codec_name"])
        pixel_format = str(video["pix_fmt"])
    except (KeyError, TypeError, ValueError) as error:
        raise MediaError("ffprobe response is missing required video metadata") from error
    if not isfinite(duration_s) or duration_s <= 0 or width <= 0 or height <= 0:
        raise MediaError("ffprobe reported an invalid media duration or dimensions")
    audio_sample_rate: int | None = None
    audio_channels: int | None = None
    audio_codec: str | None = None
    if isinstance(audio, dict):
        try:
            audio_sample_rate = int(audio["sample_rate"])
            audio_channels = int(audio["channels"])
            audio_codec = str(audio["codec_name"])
        except (KeyError, TypeError, ValueError) as error:
            raise MediaError("ffprobe response is missing required audio metadata") from error
    return MediaInfo(
        path=path,
        duration_s=duration_s,
        width=width,
        height=height,
        frame_rate=_frame_rate(video.get("avg_frame_rate")),
        video_codec=video_codec,
        has_audio=isinstance(audio, dict),
        audio_sample_rate=audio_sample_rate,
        audio_channels=audio_channels,
        pixel_format=pixel_format,
        audio_codec=audio_codec,
        video_stream_count=len(video_streams),
        audio_stream_count=len(audio_streams),
        unexpected_stream_types=tuple(
            str(stream.get("codec_type"))
            for stream in streams
            if isinstance(stream, dict)
            and stream.get("codec_type") not in {"video", "audio"}
        ),
    )


def verify_media(
    path: Path,
    expected_duration_s: float,
    require_audio: bool,
    *,
    duration_tolerance_s: float = 0.15,
    media_probe: Callable[[Path], MediaInfo] | None = None,
) -> VerificationResult:
    """Verify a rendered output against the complete public media contract."""
    if expected_duration_s <= 0:
        raise ValueError("expected duration must be greater than zero")
    info = (media_probe or probe_media)(path)
    errors: list[str] = []
    if abs(info.duration_s - expected_duration_s) > duration_tolerance_s:
        errors.append(
            "duration mismatch: "
            f"expected {expected_duration_s:.3f}s, got {info.duration_s:.3f}s"
        )
    if require_audio and not info.has_audio:
        errors.append("audio stream is required but missing")
    if not require_audio and info.has_audio:
        errors.append("audio stream must be absent for a silent source")
    if (info.width, info.height) != (1280, 720):
        errors.append(
            f"dimensions mismatch: expected 1280x720, got {info.width}x{info.height}"
        )
    if info.video_codec != "h264":
        errors.append(f"video codec mismatch: expected h264, got {info.video_codec}")
    if info.pixel_format != "yuv420p":
        errors.append(
            f"pixel format mismatch: expected yuv420p, got {info.pixel_format}"
        )
    if abs(info.frame_rate - 30.0) > 0.01:
        errors.append(
            f"frame rate mismatch: expected 30fps, got {info.frame_rate:.3f}fps"
        )
    if info.video_stream_count != 1:
        errors.append(
            f"video stream count mismatch: expected 1, got {info.video_stream_count}"
        )
    expected_audio_streams = int(require_audio)
    if info.audio_stream_count != expected_audio_streams:
        errors.append(
            "audio stream count mismatch: "
            f"expected {expected_audio_streams}, got {info.audio_stream_count}"
        )
    if require_audio and info.has_audio:
        if info.audio_codec != "aac":
            errors.append(
                f"audio codec mismatch: expected aac, got {info.audio_codec}"
            )
        if info.audio_sample_rate != 48_000:
            errors.append(
                "audio sample rate mismatch: "
                f"expected 48000Hz, got {info.audio_sample_rate}"
            )
        if info.audio_channels != 1:
            errors.append(
                f"audio channel count mismatch: expected 1, got {info.audio_channels}"
            )
    if info.unexpected_stream_types:
        errors.append(
            "unexpected media streams: " + ", ".join(info.unexpected_stream_types)
        )
    return VerificationResult(
        ok=not errors,
        actual_duration_s=info.duration_s,
        has_audio=info.has_audio,
        errors=tuple(errors),
    )
