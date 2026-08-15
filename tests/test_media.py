from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from badminton_highlight import media
from badminton_highlight.media import (
    MediaError,
    MediaInfo,
    _frame_rate,
    probe_media,
    verify_media,
)


def test_probe_reports_real_streams(source_video: Path) -> None:
    """A changed ffprobe parser must not lose real stream metadata."""
    info = probe_media(source_video)

    assert (info.width, info.height) == (320, 180)
    assert info.has_audio is True
    assert info.duration_s == pytest.approx(3.0, abs=0.1)
    assert info.frame_rate == pytest.approx(30.0)
    assert info.video_codec == "h264"
    assert info.pixel_format == "yuv420p"
    assert info.video_stream_count == 1
    assert info.audio_channels == 1
    assert info.audio_codec == "aac"
    assert info.audio_stream_count == 1
    assert info.unexpected_stream_types == ()


def output_media_info(path: Path, *, has_audio: bool = True) -> MediaInfo:
    """Return one literal, valid rendered-output contract fixture."""
    return MediaInfo(
        path=path,
        duration_s=1.0,
        width=1280,
        height=720,
        frame_rate=30.0,
        video_codec="h264",
        has_audio=has_audio,
        audio_sample_rate=48_000 if has_audio else None,
        audio_channels=1 if has_audio else None,
        pixel_format="yuv420p",
        audio_codec="aac" if has_audio else None,
        video_stream_count=1,
        audio_stream_count=1 if has_audio else 0,
        unexpected_stream_types=(),
    )


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"width": 640}, "dimensions"),
        ({"video_codec": "hevc"}, "video codec"),
        ({"pixel_format": "yuv444p"}, "pixel format"),
        ({"frame_rate": 29.0}, "frame rate"),
        ({"video_stream_count": 2}, "video stream"),
        ({"audio_codec": "mp3"}, "audio codec"),
        ({"audio_sample_rate": 44_100}, "sample rate"),
        ({"audio_channels": 2}, "channel"),
        ({"audio_stream_count": 2}, "audio stream"),
        ({"unexpected_stream_types": ("subtitle",)}, "unexpected"),
    ],
)
def test_verify_enforces_exact_render_stream_contract(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    changes: dict[str, object],
    message: str,
) -> None:
    """A malformed staged render must fail before it can be published."""
    path = tmp_path / "render.mp4"
    info = replace(output_media_info(path), **changes)
    monkeypatch.setattr(media, "probe_media", lambda _path: info)

    verification = verify_media(path, expected_duration_s=1.0, require_audio=True)

    assert verification.ok is False
    assert any(message in error for error in verification.errors)


def test_verify_requires_silent_render_to_have_no_audio(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A silent source may not acquire an unexpected audio stream during rendering."""
    path = tmp_path / "render.mp4"
    monkeypatch.setattr(media, "probe_media", lambda _path: output_media_info(path))

    verification = verify_media(path, expected_duration_s=1.0, require_audio=False)

    assert verification.ok is False
    assert any("audio stream must be absent" in error for error in verification.errors)


def test_probe_counts_all_streams_and_records_unexpected_types(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verification needs the complete stream inventory, not only the first streams."""
    monkeypatch.setattr(
        media,
        "_run_ffprobe",
        lambda _path: {
            "format": {"duration": "1.0"},
            "streams": [
                {
                    "codec_type": "video",
                    "width": 1280,
                    "height": 720,
                    "codec_name": "h264",
                    "pix_fmt": "yuv420p",
                    "avg_frame_rate": "30/1",
                },
                {
                    "codec_type": "video",
                    "width": 1280,
                    "height": 720,
                    "codec_name": "h264",
                    "pix_fmt": "yuv420p",
                    "avg_frame_rate": "30/1",
                },
                {
                    "codec_type": "audio",
                    "codec_name": "aac",
                    "sample_rate": "48000",
                    "channels": 1,
                },
                {
                    "codec_type": "audio",
                    "codec_name": "aac",
                    "sample_rate": "48000",
                    "channels": 1,
                },
                {"codec_type": "subtitle", "codec_name": "mov_text"},
            ],
        },
    )

    info = probe_media(tmp_path / "multi-stream.mp4")

    assert info.video_stream_count == 2
    assert info.audio_stream_count == 2
    assert info.unexpected_stream_types == ("subtitle",)


def test_verify_reports_missing_required_audio(silent_source_video: Path) -> None:
    """A silent file must not be reported valid when audio is required."""
    verification = verify_media(silent_source_video, expected_duration_s=3.0, require_audio=True)

    assert verification.ok is False
    assert verification.has_audio is False
    assert "audio" in verification.errors[0]


def test_probe_rejects_missing_video_stream(tmp_path: Path) -> None:
    """An audio-only input must produce a clear, domain-specific error."""
    audio_only = tmp_path / "audio-only.wav"
    result = __import__("subprocess").run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "sine=d=1", str(audio_only)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr

    with pytest.raises(MediaError, match="video stream"):
        probe_media(audio_only)


@pytest.mark.parametrize("value", ["nan/1", "inf/1", "30/nan", "30/inf"])
def test_frame_rate_rejects_non_finite_values(value: str) -> None:
    """Non-finite FFprobe rates must not enter timing calculations."""
    with pytest.raises(MediaError, match="invalid frame rate"):
        _frame_rate(value)


def test_frame_rate_rejects_finite_operands_with_overflowing_quotient() -> None:
    """Finite FFprobe operands must not overflow into an infinite frame rate."""
    with pytest.raises(MediaError, match="invalid frame rate"):
        _frame_rate("1e308/1e-308")


@pytest.mark.parametrize("duration", ["nan", "inf", "-inf"])
def test_probe_rejects_non_finite_format_duration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, duration: str
) -> None:
    """Non-finite FFprobe durations must not make EDL EOF validation unsound."""
    monkeypatch.setattr(
        media,
        "_run_ffprobe",
        lambda _path: {
            "format": {"duration": duration},
            "streams": [
                {
                    "codec_type": "video",
                    "width": 320,
                    "height": 180,
                    "codec_name": "h264",
                    "pix_fmt": "yuv420p",
                    "avg_frame_rate": "30/1",
                }
            ],
        },
    )

    with pytest.raises(MediaError, match="invalid media duration"):
        probe_media(tmp_path / "non-finite.mp4")
