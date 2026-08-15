"""FastAPI application factory for safe local uploads and job operations."""

from __future__ import annotations

import json
import math
import re
import shutil
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import asdict
from itertools import pairwise
from pathlib import Path
from typing import Annotated
from uuid import uuid4

from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
    status,
)
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse

from badminton_highlight.api.jobs import JobManager
from badminton_highlight.api.models import (
    AcceptedResponse,
    AnalysisConfigUpdatePayload,
    BoundaryEditPayload,
    JobResponse,
    RallyIntervalPayload,
    ReviewPayload,
    ScoreWeightsPayload,
    SelectionUpdatePayload,
)
from badminton_highlight.api.real_yolo import REAL_YOLO_PERSON_DETECTOR
from badminton_highlight.domain import (
    JobStatus,
    ScoreWeights,
    TimeRange,
    resolve_score_weights,
)
from badminton_highlight.media import MediaError, MediaInfo, probe_media
from badminton_highlight.pipeline import (
    AnalysisPipeline,
    PipelineConflict,
    sanitize_error,
)
from badminton_highlight.storage import JobRecord, JobRepository, JobWorkspace

_ALLOWED_EXTENSIONS = {".mp4", ".mov", ".m4v", ".mkv", ".webm"}
_SAFE_STEM = re.compile(r"[^A-Za-z0-9._-]+")
_PRIVATE_CONFIG_KEY_PARTS = ("path", "file", "source", "workspace", "database")
_OMIT_CONFIG_VALUE = object()


def create_app(
    *,
    repository: JobRepository | None = None,
    workspace_root: Path | None = None,
    media_probe: Callable[[Path], MediaInfo] = probe_media,
    max_upload_bytes: int = 8 * 1024 * 1024 * 1024,
    pipeline: AnalysisPipeline | None = None,
    manager: JobManager | None = None,
) -> FastAPI:
    root = Path(workspace_root or Path.cwd() / "data" / "jobs")
    repo = repository or JobRepository(root.parent / "jobs.sqlite3")
    workflow = pipeline or AnalysisPipeline(repo, root, media_probe=media_probe)
    scheduler = manager or JobManager(workflow, repo)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        scheduler.startup()
        try:
            yield
        finally:
            scheduler.shutdown(wait=True)

    app = FastAPI(title="Badminton Highlight Editor", version="0.1.0", lifespan=lifespan)
    app.state.repository = repo
    app.state.workspace_root = root
    app.state.pipeline = workflow
    app.state.manager = scheduler

    @app.exception_handler(PipelineConflict)
    async def conflict_handler(_: Request, error: PipelineConflict) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(error)})

    @app.exception_handler(KeyError)
    async def not_found_handler(_: Request, __: KeyError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": "job or artifact not found"})

    @app.exception_handler(RequestValidationError)
    async def validation_handler(_: Request, error: RequestValidationError) -> JSONResponse:
        # Validation inputs can include UploadFile and non-finite floats, neither
        # of which belongs in a serializable public response.
        details = [
            {
                "type": item.get("type", "validation_error"),
                "loc": list(item.get("loc", ())),
                "msg": item.get("msg", "invalid request"),
            }
            for item in error.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": details})

    @app.exception_handler(Exception)
    async def internal_handler(_: Request, __: Exception) -> JSONResponse:
        return JSONResponse(status_code=500, content={"detail": "internal processing error"})

    @app.get("/health")
    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/api/jobs", status_code=status.HTTP_201_CREATED, response_model=JobResponse)
    async def create_job(
        source: Annotated[UploadFile, File()],
        reference: Annotated[UploadFile | None, File()] = None,
        target_minutes: Annotated[float, Form(gt=0, allow_inf_nan=False)] = 1.0,
        weights: Annotated[str | None, Form()] = None,
        config: Annotated[str | None, Form()] = None,
    ) -> JobResponse:
        job_id = uuid4().hex
        job_path = root / job_id
        created = False
        try:
            source_name = _safe_upload_name(source.filename)
            reference_name = _safe_upload_name(reference.filename) if reference else None
            if reference_name == source_name:
                reference_name = f"reference-{reference_name}"
            weight_model = _parse_json_model(weights, ScoreWeightsPayload, "weights")
            analysis_config = _parse_mapping(config, "config")
            workspace = JobWorkspace.create(root, job_id)
            source_path = workspace.directory("source") / source_name
            await _stream_upload(source, source_path, max_upload_bytes)
            source_info = media_probe(source_path)
            _validate_analysis_config(analysis_config, source_info)
            reference_path: Path | None = None
            if reference is not None and reference_name is not None:
                reference_path = workspace.directory("source") / reference_name
                await _stream_upload(reference, reference_path, max_upload_bytes)
                media_probe(reference_path)
            job = repo.create(
                source_path,
                target_minutes * 60.0,
                _weights_domain(weight_model),
                analysis_config,
                job_id=job_id,
            )
            created = True
            if reference_path is not None:
                repo.register_artifact(job_id, "reference", f"source/{reference_path.name}")
            return _job_response(repo, job)
        except HTTPException:
            if not created:
                _remove_workspace(job_path, root)
            raise
        except (TypeError, ValueError, MediaError, json.JSONDecodeError) as error:
            if not created:
                _remove_workspace(job_path, root)
            raise HTTPException(status_code=400, detail=_public_validation_text(error)) from None
        except Exception:
            if not created:
                _remove_workspace(job_path, root)
            raise
        finally:
            await source.close()
            if reference is not None:
                await reference.close()

    @app.get("/api/jobs", response_model=list[JobResponse])
    def list_jobs() -> list[JobResponse]:
        return [_job_response(repo, job) for job in repo.list()]

    @app.get("/api/jobs/{job_id}", response_model=JobResponse)
    def get_job(job_id: str) -> JobResponse:
        return _job_response(repo, repo.get(job_id))

    @app.post(
        "/api/jobs/{job_id}/analyze",
        status_code=status.HTTP_202_ACCEPTED,
        response_model=JobResponse,
    )
    def analyze_job(job_id: str) -> JobResponse:
        accepted = scheduler.accept_analyze(job_id)
        return _job_response(repo, accepted)

    @app.post(
        "/api/jobs/{job_id}/cancel",
        status_code=status.HTTP_202_ACCEPTED,
        response_model=AcceptedResponse,
    )
    def cancel_job(job_id: str) -> AcceptedResponse:
        scheduler.cancel(job_id)
        return AcceptedResponse(job_id=job_id, status="cancellation_requested")

    @app.put("/api/jobs/{job_id}/selection", response_model=JobResponse)
    def update_selection(job_id: str, selection: SelectionUpdatePayload) -> JobResponse:
        job = repo.get(job_id)
        if job.status not in {
            JobStatus.QUEUED,
            JobStatus.REVIEW_READY,
            JobStatus.FAILED,
        }:
            raise PipelineConflict(
                f"selection cannot change while job is {job.status.value}"
            )
        info = media_probe(Path(job.source_path))
        config = dict(job.config)
        config.pop("target_actor_id", None)
        config["mode"] = selection.mode
        if selection.target_point is None:
            config.pop("target_point", None)
        else:
            config["target_point"] = selection.target_point.model_dump()
        try:
            _validate_analysis_config(config, info)
        except ValueError as error:
            raise HTTPException(
                status_code=400, detail=_public_validation_text(error)
            ) from None
        updated = scheduler.update_config_if_idle(
            job_id,
            config,
            {JobStatus.QUEUED, JobStatus.REVIEW_READY, JobStatus.FAILED},
        )
        return _job_response(repo, updated)

    @app.put("/api/jobs/{job_id}/analysis-config", response_model=JobResponse)
    def update_analysis_config(
        job_id: str, update: AnalysisConfigUpdatePayload
    ) -> JobResponse:
        job = repo.get(job_id)
        if job.status not in {
            JobStatus.QUEUED,
            JobStatus.REVIEW_READY,
            JobStatus.FAILED,
        }:
            raise PipelineConflict(
                f"analysis configuration cannot change while job is {job.status.value}"
            )
        config = dict(job.config)
        config["person_detector"] = dict(REAL_YOLO_PERSON_DETECTOR)
        try:
            _validate_analysis_config(config, media_probe(Path(job.source_path)))
        except ValueError as error:
            raise HTTPException(
                status_code=400, detail=_public_validation_text(error)
            ) from None
        updated = scheduler.update_config_if_idle(
            job_id,
            config,
            {JobStatus.QUEUED, JobStatus.REVIEW_READY, JobStatus.FAILED},
        )
        return _job_response(repo, updated)

    @app.put("/api/jobs/{job_id}/rallies", response_model=JobResponse)
    def save_review(job_id: str, review: ReviewPayload) -> JobResponse:
        job = repo.get(job_id)
        if job.status != JobStatus.REVIEW_READY:
            raise PipelineConflict("review requires a review_ready job")
        selected_payload = review.rallies or review.selection_override or []
        ranges = tuple(TimeRange(item.start, item.end) for item in selected_payload)
        duration_s = media_probe(Path(job.source_path)).duration_s
        if ranges:
            _validate_ranges(ranges, duration_s)
        edit_ranges = tuple(TimeRange(item.start, item.end) for item in review.boundary_edits)
        if edit_ranges:
            _validate_ranges(edit_ranges, duration_s)
        target_duration_s = (
            review.target_minutes * 60.0
            if review.target_minutes is not None
            else job.target_duration_s
        )
        weights = (
            resolve_score_weights(_weights_domain(review.weights))
            if review.weights is not None
            else job.weights
        )
        parameters_changed = target_duration_s != job.target_duration_s or weights != job.weights
        persists_selection = review.rallies is not None or review.selection_override is not None
        if not persists_selection and not parameters_changed:
            raise HTTPException(
                status_code=400,
                detail="review requires a complete selection or material re-analysis parameters",
            )
        persisted_review: dict[str, object] = {}
        if "boundary_edits" in review.model_fields_set:
            persisted_review["boundary_edits"] = [
                item.model_dump() for item in review.boundary_edits
            ]
        if review.rallies is not None:
            persisted_review["rallies"] = [
                {"start": item.start, "end": item.end} for item in ranges
            ]
        elif review.selection_override is not None:
            persisted_review["selection_override"] = [
                {"start": item.start, "end": item.end} for item in ranges
            ]
        updated = scheduler.update_review_if_idle(
            job,
            persisted_review,
            target_duration_s,
            weights,
        )
        return _job_response(repo, updated)

    @app.post(
        "/api/jobs/{job_id}/render",
        status_code=status.HTTP_202_ACCEPTED,
        response_model=JobResponse,
    )
    def render_job(job_id: str) -> JobResponse:
        accepted = scheduler.accept_render(job_id)
        return _job_response(repo, accepted)

    @app.get("/api/jobs/{job_id}/artifacts/{artifact_name}")
    def get_artifact(
        job_id: str,
        artifact_name: str,
        analysis_revision: int | None = None,
    ) -> FileResponse:
        if "/" in artifact_name or "\\" in artifact_name or artifact_name in {".", ".."}:
            raise HTTPException(status_code=400, detail="invalid artifact key")
        if artifact_name == "analysis":
            if analysis_revision is None:
                raise HTTPException(
                    status_code=400, detail="analysis_revision is required"
                )
            try:
                relative_path = repo.get_analysis_artifact(job_id, analysis_revision)
            except ValueError:
                raise HTTPException(
                    status_code=409, detail="analysis revision is stale"
                ) from None
        else:
            relative_path = repo.get_artifact(job_id, artifact_name)
        workspace = JobWorkspace.create(root, job_id)
        try:
            artifact = workspace.resolve_artifact(relative_path)
        except ValueError:
            raise HTTPException(status_code=400, detail="invalid artifact registration") from None
        if not artifact.is_file():
            raise HTTPException(status_code=404, detail="artifact not found")
        headers = {"Cache-Control": "no-store"} if artifact_name == "analysis" else None
        return FileResponse(artifact, filename=artifact.name, headers=headers)

    @app.get("/api/jobs/{job_id}/source")
    def get_source_preview(job_id: str) -> FileResponse:
        job = repo.get(job_id)
        workspace = JobWorkspace.create(root, job_id)
        source = Path(job.source_path)
        try:
            source_root = workspace.directory("source").resolve(strict=True)
            relative = source.relative_to(source_root)
            cursor = source_root
            for part in relative.parts:
                cursor = cursor / part
                if cursor.is_symlink():
                    raise ValueError("source preview path contains a symlink")
            resolved = source.resolve(strict=True)
            if not resolved.is_relative_to(source_root):
                raise ValueError("source preview escapes job source directory")
        except (OSError, ValueError):
            raise HTTPException(status_code=400, detail="invalid source registration") from None
        if not resolved.is_file():
            raise HTTPException(status_code=404, detail="source preview not found")
        return FileResponse(resolved)

    return app


async def _stream_upload(upload: UploadFile, destination: Path, limit: int) -> None:
    if limit <= 0:
        raise ValueError("upload limit must be positive")
    total = 0
    try:
        with destination.open("xb") as output:
            while chunk := await upload.read(1024 * 1024):
                total += len(chunk)
                if total > limit:
                    raise HTTPException(status_code=413, detail="upload is too large")
                output.write(chunk)
            output.flush()
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    if total == 0:
        destination.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="upload is empty")


def _safe_upload_name(filename: str | None) -> str:
    raw = Path((filename or "upload").replace("\\", "/")).name
    extension = Path(raw).suffix.lower()
    if extension not in _ALLOWED_EXTENSIONS:
        raise ValueError("unsupported video extension")
    stem = _SAFE_STEM.sub("_", Path(raw).stem).strip("._-") or "upload"
    return f"{stem[:96]}{extension}"


def _parse_json_model(
    raw: str | None, model: type[ScoreWeightsPayload], field_name: str
) -> ScoreWeightsPayload:
    if raw is None or raw.strip() == "":
        return model()
    try:
        value = json.loads(raw, parse_constant=_reject_json_constant)
        return model.model_validate(value)
    except Exception as error:
        raise ValueError(f"invalid {field_name}") from error


def _parse_mapping(raw: str | None, field_name: str) -> dict[str, object]:
    if raw is None or raw.strip() == "":
        return {}
    value = json.loads(raw, parse_constant=_reject_json_constant)
    if not isinstance(value, dict):
        raise TypeError(f"{field_name} must be an object")
    return value


def _weights_domain(payload: ScoreWeightsPayload) -> ScoreWeights:
    return ScoreWeights(**payload.model_dump())


def _validate_analysis_config(config: Mapping[str, object], info: MediaInfo) -> None:
    if "target_actor_id" in config:
        raise ValueError("fixed target actor selection is not accepted")
    mode = config.get("mode", "whole_match")
    if mode not in {"whole_match", "target_player"}:
        raise ValueError("analysis mode must be whole_match or target_player")
    roi = config.get("roi", [0, 0, info.width, info.height])
    if (
        not isinstance(roi, list)
        or len(roi) != 4
        or any(isinstance(value, bool) or not isinstance(value, int) for value in roi)
    ):
        raise ValueError("ROI must contain four integers")
    x, y, width, height = roi
    if x < 0 or y < 0 or width <= 0 or height <= 0 or x + width > info.width or y + height > info.height:
        raise ValueError("ROI must lie within the video frame")
    point = config.get("target_point")
    if mode == "target_player" and not isinstance(point, Mapping):
        raise ValueError("target_player mode requires a representative-frame point")
    if mode == "whole_match" and point is not None:
        raise ValueError("whole_match mode does not accept a target point")
    if isinstance(point, Mapping):
        if set(point) != {"x", "y", "time_s"}:
            raise ValueError("target point requires x, y and time_s")
        values = (point["x"], point["y"], point["time_s"])
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values):
            raise ValueError("target point values must be finite numbers")
        point_x, point_y, point_time = (float(value) for value in values)
        if not all(math.isfinite(value) for value in (point_x, point_y, point_time)):
            raise ValueError("target point values must be finite")
        if not 0 <= point_x <= 1 or not 0 <= point_y <= 1:
            raise ValueError("target point x and y must be normalized")
        if point_time < 0 or point_time > info.duration_s:
            raise ValueError("target point time must lie within the source duration")


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant is forbidden: {value}")


def _validate_ranges(ranges: tuple[TimeRange, ...], duration_s: float) -> None:
    for previous, current in pairwise(ranges):
        if current.start < previous.start:
            raise HTTPException(status_code=400, detail="reviewed rallies must be in source order")
        if current.start < previous.end:
            raise HTTPException(status_code=400, detail="reviewed rallies overlap")
    if any(item.end > duration_s for item in ranges):
        raise HTTPException(status_code=400, detail="reviewed rally exceeds source duration")


def _job_response(repository: JobRepository, job: JobRecord) -> JobResponse:
    artifacts = {
        name: (
            f"/api/jobs/{job.job_id}/artifacts/{name}"
            + (
                f"?analysis_revision={job.analysis_revision}"
                if name == "analysis"
                else ""
            )
        )
        for name in repository.list_artifacts(job.job_id)
    }
    return JobResponse(
        job_id=job.job_id,
        target_duration_s=job.target_duration_s,
        weights={name: float(value) for name, value in asdict(job.weights).items()},
        config=_public_config(job.config),
        analysis_revision=job.analysis_revision,
        analysis_request_revision=job.analysis_request_revision,
        render_request_revision=job.render_request_revision,
        status=job.status,
        progress=job.progress,
        error=sanitize_error(job.error),
        created_at=job.created_at,
        updated_at=job.updated_at,
        artifacts=artifacts,
        review=_public_review(repository.get_review(job.job_id)),
        boundary_edits=_public_boundary_edits(repository.get_review(job.job_id)),
        source_preview=f"/api/jobs/{job.job_id}/source",
    )


def _public_config(config: Mapping[str, object]) -> dict[str, object]:
    sanitized = _public_config_value(config)
    return sanitized if isinstance(sanitized, dict) else {}


def _public_config_value(value: object) -> object:
    if isinstance(value, Mapping):
        public: dict[str, object] = {}
        for key, item in value.items():
            if not isinstance(key, str) or any(
                private_part in key.lower() for private_part in _PRIVATE_CONFIG_KEY_PARTS
            ):
                continue
            sanitized = _public_config_value(item)
            if sanitized is not _OMIT_CONFIG_VALUE:
                public[key] = sanitized
        return public
    if isinstance(value, (list, tuple)):
        public_items = (_public_config_value(item) for item in value)
        return [item for item in public_items if item is not _OMIT_CONFIG_VALUE]
    if isinstance(value, str):
        return (
            _OMIT_CONFIG_VALUE
            if "traceback" in value.lower()
            or "/" in value
            or "\\" in value
            or "\n" in value
            or "\r" in value
            else value
        )
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    return _OMIT_CONFIG_VALUE


def _public_review(review: object) -> list[RallyIntervalPayload] | None:
    if not isinstance(review, Mapping):
        return None
    raw_intervals = review.get("selection_override", review.get("rallies"))
    if not isinstance(raw_intervals, list):
        return None
    intervals: list[RallyIntervalPayload] = []
    for item in raw_intervals:
        if not isinstance(item, Mapping):
            continue
        try:
            intervals.append(
                RallyIntervalPayload.model_validate(
                    {"start": item.get("start"), "end": item.get("end")}
                )
            )
        except ValueError:
            continue
    return intervals


def _public_boundary_edits(review: object) -> list[BoundaryEditPayload]:
    if not isinstance(review, Mapping) or not isinstance(review.get("boundary_edits"), list):
        return []
    edits: list[BoundaryEditPayload] = []
    for item in review["boundary_edits"]:
        try:
            edits.append(BoundaryEditPayload.model_validate(item))
        except ValueError:
            continue
    return edits


def _remove_workspace(job_path: Path, root: Path) -> None:
    root = root.resolve()
    candidate = job_path.resolve(strict=False)
    if candidate.parent == root and candidate.is_dir():
        shutil.rmtree(candidate)


def _public_validation_text(error: Exception) -> str:
    message = str(error).strip()
    if not message or "/" in message or "\\" in message:
        return "uploaded media is invalid"
    return message[:300]
