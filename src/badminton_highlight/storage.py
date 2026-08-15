"""SQLite job metadata and safe per-job filesystem workspaces."""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path, PurePosixPath
from threading import RLock
from types import MappingProxyType
from typing import Any, Self
from uuid import uuid4

from badminton_highlight.domain import JobStatus, ScoreWeights, resolve_score_weights

_JOB_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_ARTIFACT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_WORKSPACE_DIRECTORIES = (
    "source",
    "proxy",
    "calibration",
    "cache",
    "analysis",
    "clips",
    "exports",
    "generations",
)
_INTERRUPTED_STATUSES = (
    JobStatus.PREPROCESSING,
    JobStatus.ANALYZING,
    JobStatus.RENDERING,
)
_ANALYSIS_REQUEST_STATUSES = (
    JobStatus.QUEUED,
    JobStatus.REVIEW_READY,
    JobStatus.FAILED,
)
_UNSET = object()
_GENERATION_ID = re.compile(r"[a-f0-9]{8,64}\Z")
_FINAL_CORE_ARTIFACTS = {"selection", "edl", "report", "render", "highlight"}


def _canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _validate_job_id(job_id: str) -> None:
    if job_id in {".", ".."} or _JOB_ID.fullmatch(job_id) is None:
        raise ValueError("invalid job_id")


def _validate_progress(progress: float) -> float:
    value = float(progress)
    if not isfinite(value) or not 0 <= value <= 100:
        raise ValueError("progress must be between 0 and 100")
    return value


def _validate_artifact_path(path: str) -> str:
    if not path or "\\" in path:
        raise ValueError("artifact must use a safe relative path")
    candidate = PurePosixPath(path)
    if candidate.is_absolute() or any(
        part in {"", ".", ".."} for part in candidate.parts
    ):
        raise ValueError("artifact must use a safe relative path")
    return candidate.as_posix()


def _validate_cleanup_directory(path: str) -> str:
    safe = _validate_artifact_path(path)
    parts = PurePosixPath(safe).parts
    if (
        len(parts) != 2
        or parts[0] != "generations"
        or _GENERATION_ID.fullmatch(parts[1]) is None
    ):
        raise ValueError("cleanup target is not an owned generation directory")
    return safe


def _validate_generation_directory(path: str, *, active_generation: str) -> str:
    safe = _validate_cleanup_directory(path)
    if PurePosixPath(safe).parts[1] == active_generation:
        raise ValueError("active generation cannot be queued for cleanup")
    return safe


def _validate_final_artifact_mapping(
    artifacts: Mapping[str, str], generation_id: str
) -> None:
    if _GENERATION_ID.fullmatch(generation_id) is None:
        raise ValueError("invalid generation id")
    missing = _FINAL_CORE_ARTIFACTS - set(artifacts)
    if missing:
        raise ValueError("final artifact mapping is missing core artifacts")
    clip_names = sorted(name for name in artifacts if name.startswith("clip-"))
    expected_clips = [f"clip-{index:04d}" for index in range(1, len(clip_names) + 1)]
    if not clip_names or clip_names != expected_clips:
        raise ValueError("final artifact mapping requires contiguous clip keys")
    if len(set(artifacts.values())) != len(artifacts):
        raise ValueError("final artifact paths must be unique")
    generation_prefix = ("generations", generation_id)
    expected_suffixes = {
        "selection": ("analysis", "selection.json"),
        "edl": ("analysis", "edl.json"),
        "report": ("analysis", "report.json"),
        "render": ("analysis", "render.json"),
        "highlight": ("exports", "highlight.mp4"),
    }
    for name, suffix in expected_suffixes.items():
        if PurePosixPath(artifacts[name]).parts != (*generation_prefix, *suffix):
            raise ValueError("final core artifact path does not match generation")
    for index, name in enumerate(clip_names, start=1):
        parts = PurePosixPath(artifacts[name]).parts
        if (
            parts[:3] != (*generation_prefix, "clips")
            or len(parts) != 4
            or parts[3] != f"{index:03d}-manual-{index:04d}.mp4"
        ):
            raise ValueError("final clip path does not match generation identity")
    for name, relative in artifacts.items():
        if name in _FINAL_CORE_ARTIFACTS or name.startswith("clip-"):
            continue
        if PurePosixPath(relative).parts[:1] == ("generations",):
            raise ValueError("preserved artifact cannot use generations namespace")


def authoritative_generation_id(artifacts: Mapping[str, str]) -> str | None:
    """Return the generation selected by a structurally complete final mapping."""
    selection = artifacts.get("selection")
    if selection is None:
        return None
    parts = PurePosixPath(selection).parts
    if len(parts) < 2 or parts[0] != "generations":
        return None
    generation_id = parts[1]
    try:
        _validate_final_artifact_mapping(artifacts, generation_id)
    except ValueError:
        return None
    return generation_id


@dataclass(frozen=True)
class JobRecord:
    job_id: str
    source_path: str
    target_duration_s: float
    weights: ScoreWeights
    config: Mapping[str, Any]
    analysis_revision: int
    analysis_request_revision: int
    render_request_revision: int
    status: JobStatus
    progress: float
    error: str | None
    created_at: str
    updated_at: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "config", MappingProxyType(dict(self.config)))


@dataclass(frozen=True)
class JobWorkspace:
    path: Path

    @classmethod
    def create(cls, root: Path, job_id: str) -> JobWorkspace:
        _validate_job_id(job_id)
        root_input = Path(root)
        root_input.mkdir(parents=True, exist_ok=True)
        root_path = root_input.resolve()
        job_slot = root_path / job_id
        if job_slot.is_symlink():
            raise ValueError("invalid job_id")
        if job_slot.exists() and not job_slot.is_dir():
            raise ValueError("job workspace must be a real directory")
        job_slot.mkdir(exist_ok=True)
        job_path = job_slot.resolve()
        if job_path.parent != root_path:
            raise ValueError("invalid job_id")
        for name in _WORKSPACE_DIRECTORIES:
            cls._ensure_real_directory(job_path / name)
        return cls(job_path)

    def directory(self, name: str) -> Path:
        if name not in _WORKSPACE_DIRECTORIES:
            raise ValueError("unknown workspace directory")
        directory = self.path / name
        self._ensure_real_directory(directory, create=False)
        return directory

    def resolve_artifact(self, relative_path: str) -> Path:
        safe_path = _validate_artifact_path(relative_path)
        root = self.path.resolve()
        resolved = (root / safe_path).resolve(strict=False)
        if not resolved.is_relative_to(root):
            raise ValueError("artifact path escapes job workspace")
        return resolved

    @staticmethod
    def _ensure_real_directory(path: Path, *, create: bool = True) -> None:
        if path.is_symlink() or (path.exists() and not path.is_dir()):
            raise ValueError("workspace directory must be a real directory")
        if create:
            path.mkdir(exist_ok=True)
        if not path.is_dir() or path.is_symlink():
            raise ValueError("workspace directory must be a real directory")


class JobRepository:
    """Durable metadata operations needed by the V1 pipeline and local API."""

    def __init__(self, database: Path) -> None:
        self.database = Path(database)
        self.database.parent.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        self._connection = sqlite3.connect(self.database, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        with self._connection:
            self._connection.execute("PRAGMA journal_mode=WAL")
            self._connection.execute("PRAGMA foreign_keys=ON")
            self._connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    source_path TEXT NOT NULL,
                    target_duration_s REAL NOT NULL,
                    weights_json TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    review_json TEXT,
                    analysis_revision INTEGER NOT NULL DEFAULT 0,
                    analysis_request_revision INTEGER NOT NULL DEFAULT 0,
                    render_request_revision INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    progress REAL NOT NULL,
                    error TEXT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS artifacts (
                    job_id TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,
                    name TEXT NOT NULL,
                    relative_path TEXT NOT NULL,
                    PRIMARY KEY (job_id, name)
                );
                CREATE TABLE IF NOT EXISTS generation_cleanup (
                    job_id TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,
                    relative_dir TEXT NOT NULL,
                    deletion_claimed INTEGER NOT NULL DEFAULT 0
                        CHECK (deletion_claimed IN (0, 1)),
                    PRIMARY KEY (job_id, relative_dir)
                );
                CREATE TABLE IF NOT EXISTS generation_preparation (
                    job_id TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,
                    relative_dir TEXT NOT NULL,
                    deletion_claimed INTEGER NOT NULL DEFAULT 0
                        CHECK (deletion_claimed IN (0, 1)),
                    PRIMARY KEY (job_id, relative_dir)
                );
                """
            )
            self._add_deletion_claim_column("generation_cleanup")
            self._add_deletion_claim_column("generation_preparation")
            self._add_analysis_revision_column()
            self._add_analysis_request_revision_column()
            self._add_render_request_revision_column()

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def create(
        self,
        source_path: str | Path,
        target_duration_s: float,
        weights: ScoreWeights,
        config: Mapping[str, Any] | None = None,
        *,
        job_id: str | None = None,
    ) -> JobRecord:
        duration = float(target_duration_s)
        if not isfinite(duration) or duration <= 0:
            raise ValueError("target duration must be positive and finite")
        resolved_weights = resolve_score_weights(weights)
        assigned_id = job_id or uuid4().hex
        _validate_job_id(assigned_id)
        with self._lock, self._connection:
            self._connection.execute(
                """
                INSERT INTO jobs (
                    job_id, source_path, target_duration_s, weights_json,
                    config_json, status, progress
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    assigned_id,
                    str(source_path),
                    duration,
                    _canonical_json(asdict(resolved_weights)),
                    _canonical_json(dict(config or {})),
                    JobStatus.QUEUED.value,
                    0.0,
                ),
            )
        return self.get(assigned_id)

    def get(self, job_id: str) -> JobRecord:
        _validate_job_id(job_id)
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
        if row is None:
            raise KeyError(job_id)
        return self._record(row)

    def list(self) -> tuple[JobRecord, ...]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM jobs ORDER BY created_at, rowid"
            ).fetchall()
        return tuple(self._record(row) for row in rows)

    def update_status(
        self,
        job_id: str,
        status: JobStatus,
        progress: float | None = None,
        error: str | None | object = _UNSET,
    ) -> JobRecord:
        _validate_job_id(job_id)
        updates = ["status = ?", "updated_at = CURRENT_TIMESTAMP"]
        values: list[object] = [JobStatus(status).value]
        if progress is not None:
            updates.append("progress = ?")
            values.append(_validate_progress(progress))
        if error is not _UNSET:
            updates.append("error = ?")
            values.append(error)
        values.append(job_id)
        with self._lock, self._connection:
            cursor = self._connection.execute(
                f"UPDATE jobs SET {', '.join(updates)} WHERE job_id = ?", values
            )
        if cursor.rowcount != 1:
            raise KeyError(job_id)
        return self.get(job_id)

    def accept_analysis_request(
        self, job_id: str, *, expected_previous_revision: int
    ) -> JobRecord:
        """Atomically publish one accepted request as queued work."""
        _validate_job_id(job_id)
        if expected_previous_revision < 0:
            raise ValueError("expected analysis request revision must not be negative")
        statuses = tuple(status.value for status in _ANALYSIS_REQUEST_STATUSES)
        placeholders = ", ".join("?" for _ in statuses)
        with self._lock, self._connection:
            cursor = self._connection.execute(
                f"""
                UPDATE jobs
                SET status = ?, progress = 0, error = NULL,
                    analysis_request_revision = analysis_request_revision + 1,
                    updated_at = CURRENT_TIMESTAMP
                WHERE job_id = ? AND analysis_request_revision = ?
                    AND status IN ({placeholders})
                """,
                (
                    JobStatus.QUEUED.value,
                    job_id,
                    expected_previous_revision,
                    *statuses,
                ),
            )
            if cursor.rowcount != 1:
                row = self._connection.execute(
                    """
                    SELECT status, analysis_request_revision
                    FROM jobs WHERE job_id = ?
                    """,
                    (job_id,),
                ).fetchone()
                if row is None:
                    raise KeyError(job_id)
                if int(row["analysis_request_revision"]) != expected_previous_revision:
                    raise ValueError(
                        "analysis request revision changed before acceptance"
                    )
                raise ValueError(
                    f"cannot accept analysis for a {row['status']!s} job"
                )
        return self.get(job_id)

    def accept_render_request(
        self,
        job_id: str,
        *,
        expected_analysis_revision: int,
        expected_analysis_request_revision: int,
        expected_previous_revision: int,
    ) -> JobRecord:
        """Atomically bind one render request to the reviewed analysis snapshot."""
        _validate_job_id(job_id)
        if min(
            expected_analysis_revision,
            expected_analysis_request_revision,
            expected_previous_revision,
        ) < 0:
            raise ValueError("expected render request snapshot must not be negative")
        with self._lock, self._connection:
            cursor = self._connection.execute(
                """
                UPDATE jobs
                SET status = ?, progress = 80, error = NULL,
                    render_request_revision = render_request_revision + 1,
                    updated_at = CURRENT_TIMESTAMP
                WHERE job_id = ? AND status = ? AND review_json IS NOT NULL
                  AND analysis_revision = ? AND analysis_request_revision = ?
                  AND render_request_revision = ?
                """,
                (
                    JobStatus.RENDERING.value,
                    job_id,
                    JobStatus.REVIEW_READY.value,
                    expected_analysis_revision,
                    expected_analysis_request_revision,
                    expected_previous_revision,
                ),
            )
            if cursor.rowcount != 1:
                row = self._connection.execute(
                    """
                    SELECT status, review_json, analysis_revision,
                           analysis_request_revision, render_request_revision
                    FROM jobs WHERE job_id = ?
                    """,
                    (job_id,),
                ).fetchone()
                if row is None:
                    raise KeyError(job_id)
                raise ValueError("render request snapshot changed before acceptance")
        return self.get(job_id)

    def complete_analysis(
        self,
        job_id: str,
        *,
        progress: float,
        artifacts: Mapping[str, str],
        review: Mapping[str, Any] | None,
        expected_previous_revision: int,
    ) -> JobRecord:
        """Atomically publish one immutable analysis revision and public snapshot."""
        _validate_job_id(job_id)
        if expected_previous_revision < 0:
            raise ValueError("expected analysis revision must not be negative")
        next_revision = expected_previous_revision + 1
        prefix = f"analysis/revisions/{next_revision:010d}"
        expected = {
            "analysis": f"{prefix}/result.json",
            "rallies": f"{prefix}/rallies.json",
            "features": f"{prefix}/features.jsonl",
            "selection": f"{prefix}/selection.json",
            "edl": f"{prefix}/edl.json",
            "report": f"{prefix}/report.json",
        }
        optional = {"reference_edl": f"{prefix}/reference_edl.json"}
        validated = {
            name: _validate_artifact_path(relative)
            for name, relative in artifacts.items()
        }
        if any(
            name not in expected and optional.get(name) != relative_path
            for name, relative_path in validated.items()
        ) or any(validated.get(name) != relative for name, relative in expected.items()):
            raise ValueError("analysis artifact mapping does not match its revision")
        encoded_review = None if review is None else _canonical_json(dict(review))
        with self._lock, self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            cursor = self._connection.execute(
                """
                UPDATE jobs
                SET status = ?, progress = ?, error = NULL,
                    analysis_revision = analysis_revision + 1, review_json = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE job_id = ? AND status = ? AND analysis_revision = ?
                """,
                (
                    JobStatus.REVIEW_READY.value,
                    _validate_progress(progress),
                    encoded_review,
                    job_id,
                    JobStatus.ANALYZING.value,
                    expected_previous_revision,
                ),
            )
            if cursor.rowcount != 1:
                row = self._connection.execute(
                    "SELECT status, analysis_revision FROM jobs WHERE job_id = ?",
                    (job_id,),
                ).fetchone()
                if row is None:
                    raise KeyError(job_id)
                if int(row["analysis_revision"]) != expected_previous_revision:
                    raise ValueError("analysis revision changed before completion")
                raise ValueError("analysis completion requires an analyzing job")
            self._connection.executemany(
                """
                INSERT INTO artifacts (job_id, name, relative_path) VALUES (?, ?, ?)
                ON CONFLICT(job_id, name) DO UPDATE SET relative_path = excluded.relative_path
                """,
                (
                    (job_id, name, relative_path)
                    for name, relative_path in validated.items()
                ),
            )
        return self.get(job_id)

    def update_progress(self, job_id: str, progress: float) -> JobRecord:
        return self._update_json_or_scalar(
            job_id, "progress", _validate_progress(progress)
        )

    def update_error(self, job_id: str, error: str | None) -> JobRecord:
        return self._update_json_or_scalar(job_id, "error", error)

    def update_weights(self, job_id: str, weights: ScoreWeights) -> JobRecord:
        resolved_weights = resolve_score_weights(weights)
        return self._update_json_or_scalar(
            job_id, "weights_json", _canonical_json(asdict(resolved_weights))
        )

    def update_target_duration(
        self, job_id: str, target_duration_s: float
    ) -> JobRecord:
        duration = float(target_duration_s)
        if not isfinite(duration) or duration <= 0:
            raise ValueError("target duration must be positive and finite")
        return self._update_json_or_scalar(job_id, "target_duration_s", duration)

    def update_config(self, job_id: str, config: Mapping[str, Any]) -> JobRecord:
        return self._update_json_or_scalar(
            job_id, "config_json", _canonical_json(dict(config))
        )

    def update_config_if_status(
        self,
        job_id: str,
        config: Mapping[str, Any],
        allowed_statuses: set[JobStatus],
    ) -> JobRecord:
        """Atomically update config only while the job remains in an allowed state."""
        _validate_job_id(job_id)
        statuses = tuple(sorted(JobStatus(item).value for item in allowed_statuses))
        if not statuses:
            raise ValueError("allowed statuses must not be empty")
        placeholders = ", ".join("?" for _ in statuses)
        with self._lock, self._connection:
            cursor = self._connection.execute(
                f"""
                UPDATE jobs
                SET config_json = ?, updated_at = CURRENT_TIMESTAMP
                WHERE job_id = ? AND status IN ({placeholders})
                """,
                (_canonical_json(dict(config)), job_id, *statuses),
            )
            if cursor.rowcount != 1:
                exists = self._connection.execute(
                    "SELECT 1 FROM jobs WHERE job_id = ?", (job_id,)
                ).fetchone()
                if exists is None:
                    raise KeyError(job_id)
                raise ValueError("job status changed before config update")
        return self.get(job_id)

    def update_review(self, job_id: str, review: Mapping[str, Any] | None) -> JobRecord:
        encoded = None if review is None else _canonical_json(dict(review))
        return self._update_json_or_scalar(job_id, "review_json", encoded)

    def update_review_configuration(
        self,
        job_id: str,
        review: Mapping[str, Any],
        target_duration_s: float,
        weights: ScoreWeights,
        *,
        expected_analysis_revision: int,
        expected_analysis_request_revision: int,
        expected_render_request_revision: int,
    ) -> JobRecord:
        """Atomically persist review boundaries and selection inputs."""
        _validate_job_id(job_id)
        duration = float(target_duration_s)
        if not isfinite(duration) or duration <= 0:
            raise ValueError("target duration must be positive and finite")
        resolved_weights = resolve_score_weights(weights)
        review_json = _canonical_json(dict(review))
        weights_json = _canonical_json(asdict(resolved_weights))
        with self._lock, self._connection:
            cursor = self._connection.execute(
                """
                UPDATE jobs
                SET review_json = ?, target_duration_s = ?, weights_json = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE job_id = ? AND status = ?
                  AND analysis_revision = ? AND analysis_request_revision = ?
                  AND render_request_revision = ?
                """,
                (
                    review_json,
                    duration,
                    weights_json,
                    job_id,
                    JobStatus.REVIEW_READY.value,
                    expected_analysis_revision,
                    expected_analysis_request_revision,
                    expected_render_request_revision,
                ),
            )
        if cursor.rowcount != 1:
            self.get(job_id)
            raise ValueError("review snapshot changed before configuration update")
        return self.get(job_id)

    def get_review(self, job_id: str) -> dict[str, Any] | None:
        _validate_job_id(job_id)
        with self._lock:
            row = self._connection.execute(
                "SELECT review_json FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
        if row is None:
            raise KeyError(job_id)
        return None if row["review_json"] is None else json.loads(row["review_json"])

    def register_artifact(self, job_id: str, name: str, relative_path: str) -> None:
        _validate_job_id(job_id)
        if _ARTIFACT_NAME.fullmatch(name) is None:
            raise ValueError("invalid artifact name")
        safe_path = _validate_artifact_path(relative_path)
        self.get(job_id)
        with self._lock, self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            generation = PurePosixPath(safe_path).parts[:2]
            if generation[:1] == ("generations",) and self._deletion_is_claimed(
                job_id, "/".join(generation)
            ):
                raise ValueError("artifact generation is claimed for deletion")
            self._connection.execute(
                """
                INSERT INTO artifacts (job_id, name, relative_path) VALUES (?, ?, ?)
                ON CONFLICT(job_id, name) DO UPDATE SET relative_path = excluded.relative_path
                """,
                (job_id, name, safe_path),
            )

    def publish_artifacts(
        self,
        job_id: str,
        artifacts: Mapping[str, str],
        *,
        generation_id: str,
        review: Mapping[str, Any],
        stale_generation_dirs: tuple[str, ...] = (),
    ) -> None:
        """Atomically commit one structurally complete immutable generation."""
        _validate_job_id(job_id)
        validated: dict[str, str] = {}
        for name, relative_path in artifacts.items():
            if _ARTIFACT_NAME.fullmatch(name) is None:
                raise ValueError("invalid artifact name")
            validated[name] = _validate_artifact_path(relative_path)
        if not validated:
            raise ValueError("final artifact mapping must not be empty")
        _validate_final_artifact_mapping(validated, generation_id)
        encoded_review = _canonical_json(dict(review))
        stale = tuple(
            _validate_generation_directory(relative, active_generation=generation_id)
            for relative in stale_generation_dirs
        )
        active_directory = f"generations/{generation_id}"
        with self._lock, self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            row = self._connection.execute(
                "SELECT status FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            if row is None:
                raise KeyError(job_id)
            if str(row["status"]) != JobStatus.RENDERING.value:
                raise ValueError("final publication requires a rendering job")
            preparation = self._connection.execute(
                """
                SELECT 1 FROM generation_preparation
                WHERE job_id = ? AND relative_dir = ? AND deletion_claimed = 0
                  AND NOT EXISTS (
                      SELECT 1 FROM generation_cleanup
                      WHERE job_id = ? AND relative_dir = ? AND deletion_claimed = 1
                  )
                """,
                (job_id, active_directory, job_id, active_directory),
            ).fetchone()
            if preparation is None:
                raise ValueError("final publication requires durable preparation")
            self._connection.execute(
                "DELETE FROM artifacts WHERE job_id = ?", (job_id,)
            )
            self._connection.executemany(
                "INSERT INTO artifacts (job_id, name, relative_path) VALUES (?, ?, ?)",
                (
                    (job_id, name, relative_path)
                    for name, relative_path in validated.items()
                ),
            )
            self._connection.executemany(
                """
                INSERT INTO generation_cleanup (job_id, relative_dir) VALUES (?, ?)
                ON CONFLICT(job_id, relative_dir) DO NOTHING
                """,
                ((job_id, relative) for relative in stale),
            )
            self._connection.execute(
                """
                DELETE FROM generation_preparation
                WHERE job_id = ? AND relative_dir = ?
                """,
                (job_id, active_directory),
            )
            cursor = self._connection.execute(
                """
                UPDATE jobs
                SET status = ?, progress = 100, error = NULL, review_json = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE job_id = ? AND status = ?
                """,
                (
                    JobStatus.SUCCEEDED.value,
                    encoded_review,
                    job_id,
                    JobStatus.RENDERING.value,
                ),
            )
            if cursor.rowcount != 1:
                raise ValueError("final publication lost rendering ownership")

    def queue_preparation(self, job_id: str, relative_dir: str) -> None:
        _validate_job_id(job_id)
        safe = _validate_cleanup_directory(relative_dir)
        self.get(job_id)
        with self._lock, self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            if self._deletion_is_claimed(job_id, safe):
                raise ValueError("generation is claimed for deletion")
            self._connection.execute(
                """
                INSERT INTO generation_preparation (job_id, relative_dir)
                VALUES (?, ?)
                ON CONFLICT(job_id, relative_dir) DO NOTHING
                """,
                (job_id, safe),
            )

    def list_preparations(self, job_id: str) -> tuple[str, ...]:
        self.get(job_id)
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT relative_dir FROM generation_preparation
                WHERE job_id = ? ORDER BY relative_dir
                """,
                (job_id,),
            ).fetchall()
        return tuple(str(row["relative_dir"]) for row in rows)

    def complete_preparation(self, job_id: str, relative_dir: str) -> None:
        _validate_job_id(job_id)
        safe = _validate_cleanup_directory(relative_dir)
        with self._lock, self._connection:
            self._connection.execute(
                """
                DELETE FROM generation_preparation
                WHERE job_id = ? AND relative_dir = ?
                """,
                (job_id, safe),
            )

    def claim_generation_deletion(self, job_id: str, relative_dir: str) -> bool:
        """Atomically claim a journaled generation only when authority is absent.

        A true result is durable and idempotent. False deliberately retains the
        journal and bytes because current ownership is active or ambiguous.
        """
        _validate_job_id(job_id)
        safe = _validate_cleanup_directory(relative_dir)
        prefix = f"{safe}/%"
        with self._lock, self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            job = self._connection.execute(
                "SELECT 1 FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            if job is None:
                raise KeyError(job_id)
            journaled = self._connection.execute(
                """
                SELECT 1 FROM generation_preparation
                WHERE job_id = ? AND relative_dir = ?
                UNION ALL
                SELECT 1 FROM generation_cleanup
                WHERE job_id = ? AND relative_dir = ?
                LIMIT 1
                """,
                (job_id, safe, job_id, safe),
            ).fetchone()
            if journaled is None:
                return False
            authority = self._connection.execute(
                """
                SELECT 1 FROM artifacts
                WHERE job_id = ? AND (
                    relative_path = ? OR relative_path LIKE ? ESCAPE '\\'
                )
                LIMIT 1
                """,
                (job_id, safe, prefix),
            ).fetchone()
            if authority is not None:
                return False
            claimed = self._connection.execute(
                """
                SELECT 1 FROM generation_preparation
                WHERE job_id = ? AND relative_dir = ? AND deletion_claimed = 1
                UNION ALL
                SELECT 1 FROM generation_cleanup
                WHERE job_id = ? AND relative_dir = ? AND deletion_claimed = 1
                LIMIT 1
                """,
                (job_id, safe, job_id, safe),
            ).fetchone()
            if claimed is not None:
                return True
            self._connection.execute(
                """
                UPDATE generation_preparation SET deletion_claimed = 1
                WHERE job_id = ? AND relative_dir = ?
                """,
                (job_id, safe),
            )
            self._connection.execute(
                """
                UPDATE generation_cleanup SET deletion_claimed = 1
                WHERE job_id = ? AND relative_dir = ?
                """,
                (job_id, safe),
            )
            return True

    def queue_cleanup(self, job_id: str, relative_dir: str) -> None:
        _validate_job_id(job_id)
        safe = _validate_cleanup_directory(relative_dir)
        self.get(job_id)
        with self._lock, self._connection:
            self._connection.execute(
                """
                INSERT INTO generation_cleanup (job_id, relative_dir) VALUES (?, ?)
                ON CONFLICT(job_id, relative_dir) DO NOTHING
                """,
                (job_id, safe),
            )

    def list_cleanup(self, job_id: str) -> tuple[str, ...]:
        self.get(job_id)
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT relative_dir FROM generation_cleanup
                WHERE job_id = ? ORDER BY relative_dir
                """,
                (job_id,),
            ).fetchall()
        return tuple(str(row["relative_dir"]) for row in rows)

    def complete_cleanup(self, job_id: str, relative_dir: str) -> None:
        _validate_job_id(job_id)
        safe = _validate_cleanup_directory(relative_dir)
        with self._lock, self._connection:
            self._connection.execute(
                "DELETE FROM generation_cleanup WHERE job_id = ? AND relative_dir = ?",
                (job_id, safe),
            )

    def get_artifact(self, job_id: str, name: str) -> str:
        _validate_job_id(job_id)
        with self._lock:
            row = self._connection.execute(
                "SELECT relative_path FROM artifacts WHERE job_id = ? AND name = ?",
                (job_id, name),
            ).fetchone()
        if row is None:
            raise KeyError((job_id, name))
        return str(row["relative_path"])

    def get_analysis_artifact(self, job_id: str, expected_revision: int) -> str:
        """Resolve analysis only from the same committed revision snapshot."""
        _validate_job_id(job_id)
        if expected_revision < 0:
            raise ValueError("expected analysis revision must not be negative")
        with self._lock:
            row = self._connection.execute(
                """
                SELECT artifacts.relative_path
                FROM jobs
                LEFT JOIN artifacts
                    ON artifacts.job_id = jobs.job_id AND artifacts.name = 'analysis'
                WHERE jobs.job_id = ? AND jobs.analysis_revision = ?
                """,
                (job_id, expected_revision),
            ).fetchone()
            if row is not None:
                if row["relative_path"] is None:
                    raise KeyError((job_id, "analysis"))
                return str(row["relative_path"])
            exists = self._connection.execute(
                "SELECT 1 FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
        if exists is None:
            raise KeyError(job_id)
        raise ValueError("analysis revision is stale")

    def list_artifacts(self, job_id: str) -> dict[str, str]:
        self.get(job_id)
        with self._lock:
            rows = self._connection.execute(
                "SELECT name, relative_path FROM artifacts WHERE job_id = ? ORDER BY name",
                (job_id,),
            ).fetchall()
        return {str(row["name"]): str(row["relative_path"]) for row in rows}

    def recover_interrupted(self) -> int:
        placeholders = ", ".join("?" for _ in _INTERRUPTED_STATUSES)
        statuses = tuple(status.value for status in _INTERRUPTED_STATUSES)
        with self._lock, self._connection:
            cursor = self._connection.execute(
                f"""
                UPDATE jobs
                SET error = 'interrupted by process restart while ' || status,
                    status = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE status IN ({placeholders})
                """,
                (JobStatus.FAILED.value, *statuses),
            )
        return cursor.rowcount

    def _update_json_or_scalar(
        self, job_id: str, column: str, value: object
    ) -> JobRecord:
        _validate_job_id(job_id)
        allowed = {
            "progress",
            "error",
            "target_duration_s",
            "weights_json",
            "config_json",
            "review_json",
        }
        if column not in allowed:
            raise ValueError("unsupported job field")
        with self._lock, self._connection:
            cursor = self._connection.execute(
                f"UPDATE jobs SET {column} = ?, updated_at = CURRENT_TIMESTAMP WHERE job_id = ?",
                (value, job_id),
            )
        if cursor.rowcount != 1:
            raise KeyError(job_id)
        return self.get(job_id)

    def _deletion_is_claimed(self, job_id: str, relative_dir: str) -> bool:
        return (
            self._connection.execute(
                """
                SELECT 1 FROM generation_preparation
                WHERE job_id = ? AND relative_dir = ? AND deletion_claimed = 1
                UNION ALL
                SELECT 1 FROM generation_cleanup
                WHERE job_id = ? AND relative_dir = ? AND deletion_claimed = 1
                LIMIT 1
                """,
                (job_id, relative_dir, job_id, relative_dir),
            ).fetchone()
            is not None
        )

    def _add_deletion_claim_column(self, table: str) -> None:
        columns = {
            str(row["name"])
            for row in self._connection.execute(f"PRAGMA table_info({table})")
        }
        if "deletion_claimed" not in columns:
            self._connection.execute(
                f"ALTER TABLE {table} ADD COLUMN deletion_claimed "
                "INTEGER NOT NULL DEFAULT 0 CHECK (deletion_claimed IN (0, 1))"
            )

    def _add_analysis_revision_column(self) -> None:
        columns = {
            str(row["name"])
            for row in self._connection.execute("PRAGMA table_info(jobs)")
        }
        if "analysis_revision" not in columns:
            self._connection.execute(
                "ALTER TABLE jobs ADD COLUMN analysis_revision "
                "INTEGER NOT NULL DEFAULT 0"
            )

    def _add_analysis_request_revision_column(self) -> None:
        columns = {
            str(row["name"])
            for row in self._connection.execute("PRAGMA table_info(jobs)")
        }
        if "analysis_request_revision" not in columns:
            self._connection.execute(
                "ALTER TABLE jobs ADD COLUMN analysis_request_revision "
                "INTEGER NOT NULL DEFAULT 0"
            )

    def _add_render_request_revision_column(self) -> None:
        columns = {
            str(row["name"])
            for row in self._connection.execute("PRAGMA table_info(jobs)")
        }
        if "render_request_revision" not in columns:
            self._connection.execute(
                "ALTER TABLE jobs ADD COLUMN render_request_revision "
                "INTEGER NOT NULL DEFAULT 0"
            )

    @staticmethod
    def _record(row: sqlite3.Row) -> JobRecord:
        return JobRecord(
            job_id=str(row["job_id"]),
            source_path=str(row["source_path"]),
            target_duration_s=float(row["target_duration_s"]),
            weights=ScoreWeights(**json.loads(row["weights_json"])),
            config=json.loads(row["config_json"]),
            analysis_revision=int(row["analysis_revision"]),
            analysis_request_revision=int(row["analysis_request_revision"]),
            render_request_revision=int(row["render_request_revision"]),
            status=JobStatus(row["status"]),
            progress=float(row["progress"]),
            error=None if row["error"] is None else str(row["error"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )
