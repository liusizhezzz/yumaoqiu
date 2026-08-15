#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import stat
import tempfile
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

ALLOWED_DIRECTORIES = ("src", "web", "scripts", "docs")
ALLOWED_FILES = ("pyproject.toml", "uv.lock", ".python-version", "README.md")
EXCLUDED_NAMES = {
    ".git",
    ".superpowers",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    ".venv",
    "__pycache__",
    "node_modules",
    "dist",
    "storage",
    "results",
    "cache",
    "caches",
    "weights",
    "private",
    "generated",
}
ALLOWED_SOURCE_SUFFIXES = {".css", ".html", ".json", ".md", ".py", ".sh", ".ts", ".tsx"}
REQUIRED_ARTIFACTS = {"analysis", "rallies", "features", "selection", "edl", "report"}
JOB_ID = re.compile(r"[0-9a-f]{32}")
DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
REVIEWED_AT = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")
GATE_SCHEMA = "mingfan-real-yolo-short-gate"
GATE_VERSION = 3
HUMAN_REVIEW_SCHEMA = "mingfan-short-quality-human-review"
HUMAN_REVIEW_VERSION = 1
WHOLE_WINDOW_TOLERANCE_S = 0.1
ROLLBACK_INCOMPLETE_EXIT = 6


class IdentityError(RuntimeError):
    pass


class RollbackIncompleteError(IdentityError):
    pass


def _lstat_components(path: Path) -> None:
    absolute = path.absolute()
    current = Path(absolute.anchor)
    for component in absolute.parts[1:]:
        current /= component
        try:
            metadata = current.lstat()
        except FileNotFoundError as error:
            raise IdentityError("contained path component is missing") from error
        if stat.S_ISLNK(metadata.st_mode):
            raise IdentityError("contained path component is a symlink")


def _strict_directory(path: Path) -> Path:
    _lstat_components(path)
    metadata = path.lstat()
    if not stat.S_ISDIR(metadata.st_mode):
        raise IdentityError("expected a contained directory")
    if metadata.st_uid != os.getuid():
        raise IdentityError("contained directory has the wrong owner")
    return path.resolve(strict=True)


def _strict_regular(path: Path, root: Path) -> Path:
    resolved_root = _strict_directory(root)
    try:
        relative = path.absolute().relative_to(root.absolute())
    except ValueError as error:
        raise IdentityError("file is outside its approved root") from error
    if any(part in {"", ".", ".."} for part in relative.parts):
        raise IdentityError("unsafe relative file path")
    _lstat_components(path)
    metadata = path.lstat()
    if not stat.S_ISREG(metadata.st_mode):
        raise IdentityError("expected a regular non-symlink file")
    if metadata.st_uid != os.getuid():
        raise IdentityError("contained file has the wrong owner")
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(resolved_root):
        raise IdentityError("resolved file escaped its approved root")
    return resolved


def _sha256(path: Path, root: Path) -> str:
    return _file_identity(path, root)[1]


def _stable_file_identity(
    path: Path, *, require_owner: bool
) -> tuple[int, str, int, int]:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags)
    digest = hashlib.sha256()
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise IdentityError("expected a regular non-symlink file")
        if require_owner and before.st_uid != os.getuid():
            raise IdentityError("contained file has the wrong owner")
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    stable_fields = (
        "st_dev",
        "st_ino",
        "st_mode",
        "st_size",
        "st_mtime_ns",
        "st_ctime_ns",
    )
    if any(getattr(before, field) != getattr(after, field) for field in stable_fields):
        raise IdentityError("file identity changed while hashing")
    current = path.lstat()
    if stat.S_ISLNK(current.st_mode) or not stat.S_ISREG(current.st_mode):
        raise IdentityError("expected a regular non-symlink file")
    if any(getattr(after, field) != getattr(current, field) for field in stable_fields):
        raise IdentityError("file identity changed after hashing")
    return (
        after.st_size,
        f"sha256:{digest.hexdigest()}",
        after.st_dev,
        after.st_ino,
    )


def _file_identity(path: Path, root: Path) -> tuple[int, str]:
    regular = _strict_regular(path, root)
    size, digest, _, _ = _stable_file_identity(regular, require_owner=True)
    return size, digest


def local_media_identities(source: Path, reference: Path) -> str:
    source_identity = _stable_file_identity(source, require_owner=False)
    reference_identity = _stable_file_identity(reference, require_owner=False)
    if source_identity[2:] == reference_identity[2:]:
        raise IdentityError("source and reference videos must be distinct regular files")
    source_size, source_digest = source_identity[:2]
    reference_size, reference_digest = reference_identity[:2]
    return f"{source_size} {source_digest} {reference_size} {reference_digest}"


def _expected_media(arguments: argparse.Namespace) -> dict[str, tuple[int, str]]:
    expected = {
        "source.mp4": (arguments.source_size, arguments.source_digest),
        "reference.mp4": (arguments.reference_size, arguments.reference_digest),
    }
    for size, digest in expected.values():
        if size < 0 or DIGEST.fullmatch(digest) is None:
            raise IdentityError("invalid expected media identity")
    return expected


def live_media_matches(arguments: argparse.Namespace) -> bool:
    data = _strict_directory(Path(arguments.data))
    input_root = _strict_directory(data / "input")
    matches = True
    for name, expected in _expected_media(arguments).items():
        path = input_root / name
        if not path.exists() and not path.is_symlink():
            matches = False
            continue
        if _file_identity(path, input_root) != expected:
            matches = False
    return matches


def _staged_media(
    staging_data: Path, expected: dict[str, tuple[int, str]]
) -> dict[str, Path]:
    entries = list(staging_data.iterdir())
    if {entry.name for entry in entries} != set(expected) or len(entries) != 2:
        raise IdentityError("staged media must contain exactly two inputs")
    staged: dict[str, Path] = {}
    for name, identity in expected.items():
        path = _strict_regular(staging_data / name, staging_data)
        if _file_identity(path, staging_data) != identity:
            raise IdentityError("staged media identity mismatch")
        staged[name] = path
    return staged


def _excluded(relative: Path) -> bool:
    return any(
        part in EXCLUDED_NAMES or part == ".env" or part.startswith(".env.")
        for part in relative.parts
    )


def _text_regular(path: Path, root: Path) -> Path:
    regular = _strict_regular(path, root)
    content = regular.read_bytes()
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError as error:
        raise IdentityError("project source is not UTF-8 text") from error
    if any(ord(character) < 32 and character not in "\t\n\r" for character in text):
        raise IdentityError("project source contains binary control bytes")
    return regular


def _project_entries(root: Path) -> list[tuple[str, Path]]:
    resolved_root = _strict_directory(root)
    entries: list[tuple[str, Path]] = []
    candidates = [*(root / name for name in ALLOWED_DIRECTORIES)]
    candidates.extend(root / name for name in ALLOWED_FILES)
    for candidate in candidates:
        if not candidate.exists() and not candidate.is_symlink():
            continue
        relative_candidate = candidate.relative_to(root)
        if candidate.is_symlink():
            raise IdentityError("project allow-list contains a symlink")
        if candidate.is_file():
            entries.append(
                (relative_candidate.as_posix(), _text_regular(candidate, resolved_root))
            )
            continue
        if not candidate.is_dir():
            raise IdentityError("project allow-list contains a special file")
        for directory, names, filenames in os.walk(candidate, followlinks=False):
            directory_path = Path(directory)
            kept_names: list[str] = []
            for name in sorted(names):
                child = directory_path / name
                relative = child.relative_to(root)
                if _excluded(relative):
                    continue
                if child.is_symlink():
                    raise IdentityError("project allow-list contains a symlink")
                if not child.is_dir():
                    raise IdentityError("project allow-list contains a special entry")
                kept_names.append(name)
            names[:] = kept_names
            for name in sorted(filenames):
                child = directory_path / name
                relative = child.relative_to(root)
                if _excluded(relative):
                    continue
                if child.suffix.lower() not in ALLOWED_SOURCE_SUFFIXES:
                    raise IdentityError(
                        "project entry is outside the text source contract"
                    )
                regular = _text_regular(child, resolved_root)
                entries.append((relative.as_posix(), regular))
    return sorted(entries)


def project_revision(root: Path) -> tuple[str, list[str]]:
    digest = hashlib.sha256()
    paths: list[str] = []
    for relative, path in _project_entries(root):
        paths.append(relative)
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\0")
    if not paths:
        raise IdentityError("project manifest is empty")
    return f"sha256:{digest.hexdigest()}", paths


def write_manifest(root: Path, output: Path) -> str:
    revision, paths = project_revision(root)
    descriptor = os.open(
        output, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600
    )
    with os.fdopen(descriptor, "wb") as stream:
        for path in paths:
            stream.write(path.encode("utf-8") + b"\0")
        stream.flush()
        os.fsync(stream.fileno())
    return revision


def _atomic_json(path: Path, payload: dict[str, object]) -> None:
    _strict_directory(path.parent)
    if path.exists() or path.is_symlink():
        metadata = path.lstat()
        if not stat.S_ISREG(metadata.st_mode):
            raise IdentityError("JSON destination is not a regular file")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, separators=(",", ":"), sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def revoke_gate(path: Path) -> None:
    _atomic_json(
        path,
        {
            "schema": GATE_SCHEMA,
            "version": GATE_VERSION,
            "status": "pending",
            "real_yolo_gate": "failed",
        },
    )


def _json_object(path: Path, root: Path) -> dict[str, Any]:
    payload = json.loads(_strict_regular(path, root).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise IdentityError("expected a JSON object")
    return payload


def _canonical(value: object) -> str:
    return json.dumps(value, separators=(",", ":"), sort_keys=True)


def _contract(config: str, weights: str) -> tuple[dict[str, Any], dict[str, Any], str]:
    config_value = json.loads(config)
    weights_value = json.loads(weights)
    if not isinstance(config_value, dict) or not isinstance(weights_value, dict):
        raise IdentityError("validation contract must contain JSON objects")
    detector = config_value.get("person_detector")
    if detector != {"provider": "ultralytics", "model": "yolo11n.pt", "device": "cpu"}:
        raise IdentityError("detector contract changed")
    identity = hashlib.sha256(
        (
            _canonical(config_value)
            + "\0"
            + _canonical(weights_value)
            + "\0short=30\0full=60"
        ).encode()
    ).hexdigest()
    return config_value, weights_value, f"sha256:{identity}"


def _artifact_path(job_root: Path, relative: object) -> Path:
    if not isinstance(relative, str):
        raise IdentityError("artifact path is missing")
    candidate = PurePosixPath(relative)
    if candidate.is_absolute() or any(
        part in {"", ".", ".."} for part in candidate.parts
    ):
        raise IdentityError("artifact path is unsafe")
    return _strict_regular(job_root / Path(*candidate.parts), job_root)


def _finite_number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise IdentityError(f"{label} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise IdentityError(f"{label} must be a finite number")
    return number


def _quality_facts(
    analysis: dict[str, Any],
    report: dict[str, Any],
    artifact_paths: dict[str, Path],
    job_root: Path,
) -> dict[str, object]:
    rallies_artifact = _json_object(artifact_paths["rallies"], job_root)
    selection_artifact = _json_object(artifact_paths["selection"], job_root)
    rallies = analysis.get("rallies")
    selection = analysis.get("selection")
    if not isinstance(rallies, list) or not rallies:
        raise IdentityError("short rally evidence is missing")
    if rallies_artifact.get("rallies") != rallies:
        raise IdentityError("short rally artifacts disagree")
    if not isinstance(selection, dict) or selection_artifact != selection:
        raise IdentityError("short selection artifacts disagree")

    window_duration = _finite_number(
        report.get("source", {}).get("media", {}).get("duration_s"),
        "short window duration",
    )
    if window_duration <= 0:
        raise IdentityError("short window duration must be positive")

    intervals: list[tuple[float, float]] = []
    rally_durations: dict[str, float] = {}
    hit_count = 0
    for rally in rallies:
        if not isinstance(rally, dict):
            raise IdentityError("short rally evidence is malformed")
        rally_id = rally.get("rally_id")
        if not isinstance(rally_id, str) or not rally_id.strip():
            raise IdentityError("short rally identity is missing")
        if rally_id in rally_durations:
            raise IdentityError("short rally identity is duplicated")
        start = _finite_number(rally.get("start"), "short rally start")
        end = _finite_number(rally.get("end"), "short rally end")
        if (
            start < 0
            or end <= start
            or end > window_duration + WHOLE_WINDOW_TOLERANCE_S
        ):
            raise IdentityError("short rally interval is outside the window")
        hits = rally.get("hit_times")
        if not isinstance(hits, list):
            raise IdentityError("short rally hit evidence is missing")
        for hit in hits:
            hit_time = _finite_number(hit, "short rally hit time")
            if hit_time < start - WHOLE_WINDOW_TOLERANCE_S or hit_time > end + WHOLE_WINDOW_TOLERANCE_S:
                raise IdentityError("short rally hit is outside its interval")
        hit_count += len(hits)
        bounded_end = min(end, window_duration)
        intervals.append((start, bounded_end))
        rally_durations[rally_id] = end - start

    coverage = 0.0
    sorted_intervals = sorted(intervals)
    merged_start, merged_end = sorted_intervals[0]
    for start, end in sorted_intervals[1:]:
        if start <= merged_end:
            merged_end = max(merged_end, end)
        else:
            coverage += merged_end - merged_start
            merged_start, merged_end = start, end
    coverage += merged_end - merged_start

    selected_ids = selection.get("rally_ids")
    if (
        not isinstance(selected_ids, list)
        or any(not isinstance(value, str) for value in selected_ids)
        or len(set(selected_ids)) != len(selected_ids)
        or any(value not in rally_durations for value in selected_ids)
    ):
        raise IdentityError("short selection identities are invalid")
    selected_duration = _finite_number(
        selection.get("total_duration_s"), "short selected duration"
    )
    expected_selected_duration = sum(rally_durations[value] for value in selected_ids)
    if selected_duration < 0 or not math.isclose(
        selected_duration, expected_selected_duration, rel_tol=0, abs_tol=0.001
    ):
        raise IdentityError("short selected duration is inconsistent")
    report_selected = report.get("selected_rally_count")
    if (
        isinstance(report_selected, bool)
        or not isinstance(report_selected, int)
        or report_selected != len(selected_ids)
    ):
        raise IdentityError("report selected rally count is inconsistent")

    only_start, only_end = intervals[0]
    whole_window = (
        len(intervals) == 1
        and only_start <= WHOLE_WINDOW_TOLERANCE_S
        and only_end >= window_duration - WHOLE_WINDOW_TOLERANCE_S
    )
    return {
        "window_duration_s": window_duration,
        "rally_count": len(rallies),
        "hit_count": hit_count,
        "rally_coverage_s": round(coverage, 9),
        "rally_coverage_ratio": round(coverage / window_duration, 9),
        "selected_rally_count": len(selected_ids),
        "selected_duration_s": selected_duration,
        "whole_window_single_rally": whole_window,
    }


def _human_review_binding(
    arguments: argparse.Namespace,
    gate_path: Path,
    *,
    quality: dict[str, object],
    job_id: str,
    original_source_digest: str,
    short_source_digest: str,
    model_digest: str,
    project_revision_digest: str,
    contract_digest: str,
    config: dict[str, Any],
    weights: dict[str, Any],
    artifact_digests: dict[str, str],
) -> dict[str, object]:
    if quality.get("whole_window_single_rally") is not True:
        return {"used": False}
    raw_path = getattr(arguments, "human_review", None)
    if not isinstance(raw_path, str) or not raw_path:
        raise IdentityError("whole-window short result requires human review")
    review_path = Path(raw_path)
    if not review_path.exists() and not review_path.is_symlink():
        raise IdentityError("whole-window short result requires human review")
    review = _json_object(review_path, gate_path.parent)
    required = {
        "schema",
        "version",
        "decision",
        "reviewer",
        "reviewed_at",
        "explanation",
        "job_id",
        "original_source_sha256",
        "short_source_sha256",
        "short_window",
        "project_revision",
        "model_sha256",
        "contract_sha256",
        "config",
        "weights",
        "artifact_sha256",
    }
    if set(review) != required:
        raise IdentityError("human review schema is invalid")
    expected = {
        "schema": HUMAN_REVIEW_SCHEMA,
        "version": HUMAN_REVIEW_VERSION,
        "decision": "continuous_play_confirmed",
        "job_id": job_id,
        "original_source_sha256": original_source_digest,
        "short_source_sha256": short_source_digest,
        "short_window": {
            "start_s": 0.0,
            "duration_s": quality["window_duration_s"],
        },
        "project_revision": project_revision_digest,
        "model_sha256": model_digest,
        "contract_sha256": contract_digest,
        "config": config,
        "weights": weights,
        "artifact_sha256": artifact_digests,
    }
    if any(review.get(key) != value for key, value in expected.items()):
        raise IdentityError("human review identity is stale")
    reviewer = review.get("reviewer")
    explanation = review.get("explanation")
    reviewed_at = review.get("reviewed_at")
    if (
        not isinstance(reviewer, str)
        or not reviewer.strip()
        or "\n" in reviewer
        or len(reviewer) > 128
    ):
        raise IdentityError("human reviewer identity is invalid")
    if (
        not isinstance(explanation, str)
        or len(explanation.strip()) < 20
        or len(explanation) > 4000
    ):
        raise IdentityError("human review explanation is not affirmative")
    if not isinstance(reviewed_at, str) or REVIEWED_AT.fullmatch(reviewed_at) is None:
        raise IdentityError("human review timestamp is invalid")
    try:
        datetime.fromisoformat(reviewed_at)
    except ValueError as error:
        raise IdentityError("human review timestamp is invalid") from error
    return {
        "used": True,
        "decision": "continuous_play_confirmed",
        "artifact_sha256": _sha256(review_path, gate_path.parent),
    }


def _failed_gate(path: Path) -> None:
    _atomic_json(
        path,
        {
            "schema": GATE_SCHEMA,
            "version": GATE_VERSION,
            "status": "failed",
            "real_yolo_gate": "failed",
        },
    )


def build_gate(arguments: argparse.Namespace) -> int:
    gate_path = Path(arguments.gate)
    try:
        storage = _strict_directory(Path(arguments.storage))
        command = _json_object(Path(arguments.raw), Path(arguments.raw).parent)
        job_id = command.get("job_id")
        artifacts = command.get("artifacts")
        if not isinstance(job_id, str) or JOB_ID.fullmatch(job_id) is None:
            raise IdentityError("invalid job identity")
        if not isinstance(artifacts, dict) or not REQUIRED_ARTIFACTS.issubset(
            artifacts
        ):
            raise IdentityError("artifact mapping is incomplete")
        job_root = storage / "jobs" / job_id
        _strict_directory(job_root)
        artifact_paths = {
            name: _artifact_path(job_root, value) for name, value in artifacts.items()
        }
        analysis = _json_object(artifact_paths["analysis"], job_root)
        report = _json_object(artifact_paths["report"], job_root)
        config, weights, contract_digest = _contract(
            arguments.config, arguments.weights
        )
        source_digest = _sha256(Path(arguments.source), Path(arguments.data_root))
        short_digest = _sha256(Path(arguments.short_video), Path(arguments.data_root))
        model_digest = _sha256(Path(arguments.model), Path(arguments.model_root))
        revision, _ = project_revision(Path(arguments.project))

        detector = analysis.get("models", {}).get("person_detector", {})
        report_detector = (
            report.get("models", {}).get("available", {}).get("person_detector", {})
        )
        report_identity = report_detector.get("identity", {})
        expected_detector = {
            "provider": "ultralytics",
            "model": "yolo11n.pt",
            "device": "cpu",
            "digest": model_digest,
        }
        if detector != {**expected_detector, "available": True}:
            raise IdentityError("analysis detector identity mismatch")
        if (
            report_detector.get("digest") != model_digest
            or report_identity != expected_detector
        ):
            raise IdentityError("report detector identity mismatch")

        warnings = [
            *command.get("warnings", []),
            *analysis.get("warnings", []),
            *report.get("warnings", []),
        ]
        if any(
            isinstance(warning, str)
            and "fallback" in warning.lower()
            and "motion-component" in warning.lower()
            for warning in warnings
        ):
            raise IdentityError("fallback warning is present")
        tracks = analysis.get("participant_tracks")
        if not isinstance(tracks, list) or not tracks:
            raise IdentityError("YOLO tracks are missing")
        observation_count = 0
        for track in tracks:
            if not isinstance(track, dict) or track.get("source") != "yolo_person":
                raise IdentityError("track provenance is not YOLO-only")
            observations = track.get("observations")
            if not isinstance(observations, list) or not observations:
                raise IdentityError("track observations are missing")
            if any(
                not isinstance(observation, dict)
                or observation.get("source") != "yolo_person"
                for observation in observations
            ):
                raise IdentityError("observation provenance is not YOLO-only")
            observation_count += len(observations)

        if analysis.get("complete") is not True or analysis.get("job_id") != job_id:
            raise IdentityError("analysis identity or completeness mismatch")
        if (
            report.get("complete") is not True
            or report.get("job_id") != job_id
            or report.get("task", {}).get("job_id") != job_id
        ):
            raise IdentityError("report identity or completeness mismatch")
        if (
            report.get("source", {}).get("identity", {}).get("digest")
            != short_digest[7:]
        ):
            raise IdentityError("report source identity mismatch")
        effective = report.get("effective_config", {}).get("analysis")
        selection = report.get("selection_parameters", {})
        if effective != config or selection.get("weights") != weights:
            raise IdentityError("report configuration mismatch")
        if selection.get("target_duration_s") != 30:
            raise IdentityError("short target mismatch")
        report_artifacts = report.get("artifacts")
        if not isinstance(report_artifacts, dict):
            raise IdentityError("report artifact identity is missing")
        for name in REQUIRED_ARTIFACTS:
            if report_artifacts.get(name) != artifacts.get(name):
                raise IdentityError("report artifact identity mismatch")

        artifact_digests = {
            name: _sha256(path, job_root)
            for name, path in sorted(artifact_paths.items())
        }
        quality = _quality_facts(analysis, report, artifact_paths, job_root)
        human_review = _human_review_binding(
            arguments,
            gate_path,
            quality=quality,
            job_id=job_id,
            original_source_digest=source_digest,
            short_source_digest=short_digest,
            model_digest=model_digest,
            project_revision_digest=revision,
            contract_digest=contract_digest,
            config=config,
            weights=weights,
            artifact_digests=artifact_digests,
        )
        payload: dict[str, object] = {
            "schema": GATE_SCHEMA,
            "version": GATE_VERSION,
            "status": "passed",
            "real_yolo_gate": "passed",
            "job_id": job_id,
            "original_source_sha256": source_digest,
            "short_source_sha256": short_digest,
            "model_sha256": model_digest,
            "project_revision": revision,
            "contract_sha256": contract_digest,
            "config": config,
            "weights": weights,
            "short_target_seconds": 30,
            "full_target_seconds": 60,
            "artifact_paths": dict(sorted(artifacts.items())),
            "artifact_sha256": artifact_digests,
            "quality": quality,
            "human_review": human_review,
            "yolo_person_observations": observation_count,
            "fallback_warning": False,
            "analysis_complete": True,
            "report_complete": True,
        }
        _atomic_json(gate_path, payload)
        return 0
    except (
        AttributeError,
        IdentityError,
        json.JSONDecodeError,
        OSError,
        TypeError,
        ValueError,
    ):
        _failed_gate(gate_path)
        return 4


def verify_gate(arguments: argparse.Namespace) -> int:
    try:
        data_root = Path(arguments.data_root)
        model_root = Path(arguments.model_root)
        project = Path(arguments.project)
        gate = _json_object(Path(arguments.gate), Path(arguments.gate).parent)
        config, weights, contract_digest = _contract(
            arguments.config, arguments.weights
        )
        source_digest = _sha256(Path(arguments.source), data_root)
        short_digest = _sha256(Path(arguments.short_video), data_root)
        model_digest = _sha256(Path(arguments.model), model_root)
        revision = project_revision(project)[0]
        expected = {
            "schema": GATE_SCHEMA,
            "version": GATE_VERSION,
            "status": "passed",
            "real_yolo_gate": "passed",
            "original_source_sha256": source_digest,
            "short_source_sha256": short_digest,
            "model_sha256": model_digest,
            "project_revision": revision,
            "contract_sha256": contract_digest,
            "config": config,
            "weights": weights,
            "short_target_seconds": 30,
            "full_target_seconds": 60,
            "fallback_warning": False,
            "analysis_complete": True,
            "report_complete": True,
        }
        if any(gate.get(key) != value for key, value in expected.items()):
            raise IdentityError("persisted gate identity is stale")
        job_id = gate.get("job_id")
        paths = gate.get("artifact_paths")
        digests = gate.get("artifact_sha256")
        if not isinstance(job_id, str) or JOB_ID.fullmatch(job_id) is None:
            raise IdentityError("persisted gate job is invalid")
        if not isinstance(paths, dict) or not isinstance(digests, dict):
            raise IdentityError("persisted artifact identities are missing")
        if not REQUIRED_ARTIFACTS.issubset(paths) or set(paths) != set(digests):
            raise IdentityError("persisted artifact identities are incomplete")
        observations = gate.get("yolo_person_observations")
        if not isinstance(observations, int) or observations <= 0:
            raise IdentityError("persisted YOLO provenance is missing")
        job_root = _strict_directory(Path(arguments.storage) / "jobs" / job_id)
        artifact_paths: dict[str, Path] = {}
        current_artifact_digests: dict[str, str] = {}
        for name, relative in paths.items():
            path = _artifact_path(job_root, relative)
            digest = _sha256(path, job_root)
            if digests.get(name) != digest:
                raise IdentityError("persisted artifact changed")
            artifact_paths[name] = path
            current_artifact_digests[name] = digest
        analysis = _json_object(artifact_paths["analysis"], job_root)
        report = _json_object(artifact_paths["report"], job_root)
        quality = _quality_facts(analysis, report, artifact_paths, job_root)
        if gate.get("quality") != quality:
            raise IdentityError("persisted quality facts changed")
        human_review = _human_review_binding(
            arguments,
            Path(arguments.gate),
            quality=quality,
            job_id=job_id,
            original_source_digest=source_digest,
            short_source_digest=short_digest,
            model_digest=model_digest,
            project_revision_digest=revision,
            contract_digest=contract_digest,
            config=config,
            weights=weights,
            artifact_digests=current_artifact_digests,
        )
        if gate.get("human_review") != human_review:
            raise IdentityError("persisted human review changed")
        return 0
    except (
        AttributeError,
        IdentityError,
        json.JSONDecodeError,
        OSError,
        TypeError,
        ValueError,
    ):
        return 3


def publish_sync(arguments: argparse.Namespace) -> None:
    staging_project = _strict_directory(Path(arguments.staging_project))
    staging_data = _strict_directory(Path(arguments.staging_data))
    project = _strict_directory(Path(arguments.project))
    data = _strict_directory(Path(arguments.data))
    expected_media = _expected_media(arguments)
    revision, _ = project_revision(staging_project)
    if revision != arguments.revision:
        raise IdentityError("staged project manifest changed")
    reuse_media = live_media_matches(arguments)
    staged_media = {} if reuse_media else _staged_media(staging_data, expected_media)
    for directory, names, filenames in os.walk(staging_project, followlinks=False):
        directory_path = Path(directory)
        if directory_path.is_symlink():
            raise IdentityError("staged project directory is a symlink")
        directory_path.chmod(0o700)
        for name in [*names, *filenames]:
            child = directory_path / name
            if child.is_symlink():
                raise IdentityError("staged project entry is a symlink")
            if child.is_file():
                child.chmod(0o600)
            elif child.is_dir():
                child.chmod(0o700)
            else:
                raise IdentityError("staged project entry is special")
    staging_data.chmod(0o700)
    for path in staged_media.values():
        path.chmod(0o600)
    token = re.sub(r"[^0-9A-Za-z]", "", staging_project.parent.name)
    backup = project / f".publish-backup-{token}"
    data_backup = data / f".publish-backup-{token}"
    backup.mkdir(mode=0o700)
    data_backup.mkdir(mode=0o700)
    moved: list[tuple[Path, Path]] = []
    published: list[Path] = []
    cleanup_transaction_roots = True
    try:
        for name in (*ALLOWED_DIRECTORIES, *ALLOWED_FILES):
            live = project / name
            staged = staging_project / name
            saved = backup / name
            if live.exists() or live.is_symlink():
                if live.is_symlink():
                    raise IdentityError("live project entry is a symlink")
                saved.parent.mkdir(parents=True, exist_ok=True)
                os.replace(live, saved)
                moved.append((saved, live))
            if staged.exists() or staged.is_symlink():
                if staged.is_symlink():
                    raise IdentityError("staged project entry is a symlink")
                os.replace(staged, live)
                published.append(live)
        input_root = _strict_directory(data / "input")
        input_root.chmod(0o700)
        if not reuse_media:
            for name in expected_media:
                live = input_root / name
                saved = data_backup / name
                if live.exists() or live.is_symlink():
                    if live.is_symlink() or not live.is_file():
                        raise IdentityError("live media entry is not a regular file")
                    os.replace(live, saved)
                    moved.append((saved, live))
            for name, staged in staged_media.items():
                live = input_root / name
                os.replace(staged, live)
                published.append(live)
                live.chmod(0o600)
        if project_revision(project)[0] != arguments.revision:
            raise IdentityError("published project revision mismatch")
        if not live_media_matches(arguments):
            raise IdentityError("published media identity mismatch")
        for directory in (project, input_root):
            descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
    except Exception as publication_error:
        removal_failures = 0
        restoration_failures = 0
        restored: set[tuple[Path, Path]] = set()
        for live in reversed(published):
            try:
                if live.is_dir():
                    shutil.rmtree(live)
                else:
                    live.unlink(missing_ok=True)
            except OSError:
                removal_failures += 1
        for saved, live in reversed(moved):
            try:
                if not saved.exists() and not saved.is_symlink():
                    raise IdentityError("saved publication entry is unavailable")
                os.replace(saved, live)
                restored.add((saved, live))
            except (IdentityError, OSError):
                restoration_failures += 1
        originals_restored = all(
            (saved, live) in restored
            and not saved.exists()
            and not saved.is_symlink()
            and (live.exists() or live.is_symlink())
            for saved, live in moved
        )
        if removal_failures or restoration_failures or not originals_restored:
            cleanup_transaction_roots = False
            raise RollbackIncompleteError(
                "publication failed; rollback incomplete; "
                f"recovery_token={token}; "
                f"removal_failures={removal_failures}; "
                f"restoration_failures={restoration_failures}; "
                "backup and staging roots retained"
            ) from publication_error
        raise
    finally:
        if cleanup_transaction_roots:
            shutil.rmtree(backup, ignore_errors=True)
            shutil.rmtree(data_backup, ignore_errors=True)
            shutil.rmtree(staging_project.parent, ignore_errors=True)
            shutil.rmtree(staging_data, ignore_errors=True)


def parser() -> argparse.ArgumentParser:
    command = argparse.ArgumentParser()
    subcommands = command.add_subparsers(dest="command", required=True)
    manifest = subcommands.add_parser("project-manifest")
    manifest.add_argument("root")
    manifest.add_argument("output")
    revision = subcommands.add_parser("project-revision")
    revision.add_argument("root")
    local_media = subcommands.add_parser("local-media-identities")
    local_media.add_argument("source")
    local_media.add_argument("reference")
    revoke = subcommands.add_parser("revoke-gate")
    revoke.add_argument("gate")
    build = subcommands.add_parser("build-gate")
    verify = subcommands.add_parser("verify-gate")
    for gate_command in (build, verify):
        gate_command.add_argument("--gate", required=True)
        gate_command.add_argument("--storage", required=True)
        gate_command.add_argument("--data-root", required=True)
        gate_command.add_argument("--model-root", required=True)
        gate_command.add_argument("--project", required=True)
        gate_command.add_argument("--source", required=True)
        gate_command.add_argument("--short-video", required=True)
        gate_command.add_argument("--model", required=True)
        gate_command.add_argument("--human-review", required=True)
        gate_command.add_argument("--config", required=True)
        gate_command.add_argument("--weights", required=True)
    build.add_argument("--raw", required=True)
    publish = subcommands.add_parser("publish-sync")
    publish.add_argument("--staging-project", required=True)
    publish.add_argument("--staging-data", required=True)
    publish.add_argument("--project", required=True)
    publish.add_argument("--data", required=True)
    publish.add_argument("--revision", required=True)
    media_match = subcommands.add_parser("media-match")
    media_match.add_argument("--data", required=True)
    for media_command in (publish, media_match):
        media_command.add_argument("--source-size", required=True, type=int)
        media_command.add_argument("--source-digest", required=True)
        media_command.add_argument("--reference-size", required=True, type=int)
        media_command.add_argument("--reference-digest", required=True)
    return command


def main() -> int:
    arguments = parser().parse_args()
    try:
        if arguments.command == "project-manifest":
            print(write_manifest(Path(arguments.root), Path(arguments.output)))
        elif arguments.command == "project-revision":
            print(project_revision(Path(arguments.root))[0])
        elif arguments.command == "local-media-identities":
            print(
                local_media_identities(
                    Path(arguments.source), Path(arguments.reference)
                )
            )
        elif arguments.command == "revoke-gate":
            revoke_gate(Path(arguments.gate))
        elif arguments.command == "build-gate":
            return build_gate(arguments)
        elif arguments.command == "verify-gate":
            return verify_gate(arguments)
        elif arguments.command == "publish-sync":
            publish_sync(arguments)
        elif arguments.command == "media-match":
            return 0 if live_media_matches(arguments) else 3
        else:
            return 2
    except RollbackIncompleteError as error:
        print(str(error), file=os.sys.stderr)
        return ROLLBACK_INCOMPLETE_EXIT
    except (IdentityError, OSError, ValueError) as error:
        print(str(error), file=os.sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
