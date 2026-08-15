"""Thread-safe, single-worker scheduling for heavyweight local jobs."""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from threading import Event, RLock

from badminton_highlight.api.real_yolo import has_real_yolo_person_detector
from badminton_highlight.domain import JobStatus, ScoreWeights
from badminton_highlight.pipeline import (
    AnalysisPipeline,
    PipelineConflict,
    sanitize_error,
)
from badminton_highlight.storage import JobRecord, JobRepository


class JobManager:
    """Schedule at most one heavy operation in one process at a time."""

    def __init__(self, pipeline: AnalysisPipeline, repository: JobRepository) -> None:
        self.pipeline = pipeline
        self.repository = repository
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="highlight-job"
        )
        self._lock = RLock()
        self._scheduled: dict[str, Future[object]] = {}
        self._cancellation_requested: set[str] = set()
        self._completion_persistence_errors: dict[str, str] = {}
        self._closed = False

    def startup(self) -> int:
        recover = getattr(self.pipeline, "recover_generations", None)
        if recover is None:
            recovered = self.repository.recover_interrupted()
        else:
            recover()
            recovered = 0
        for job in self.repository.list():
            if (
                job.status == JobStatus.QUEUED
                and job.analysis_request_revision > 0
            ):
                if has_real_yolo_person_detector(job.config):
                    self._submit_accepted_analyze(job.job_id)
                else:
                    self.repository.update_status(
                        job.job_id,
                        JobStatus.FAILED,
                        error=(
                            "real YOLO person detector configuration is missing "
                            "or invalid"
                        ),
                    )
        return recovered

    def submit_analyze(self, job_id: str) -> Future[object]:
        _, future = self._accept_analyze(job_id)
        return future

    def accept_analyze(self, job_id: str) -> JobRecord:
        """Persist acceptance only after the executor has reserved the work."""
        accepted, _ = self._accept_analyze(job_id)
        return accepted

    def _accept_analyze(self, job_id: str) -> tuple[JobRecord, Future[object]]:
        job = self.repository.get(job_id)
        if job.status not in {
            JobStatus.QUEUED,
            JobStatus.REVIEW_READY,
            JobStatus.FAILED,
        }:
            raise PipelineConflict(f"cannot analyze a {job.status.value} job")
        if not has_real_yolo_person_detector(job.config):
            raise PipelineConflict(
                "analysis requires persisted real YOLO person detector configuration"
            )
        start = Event()
        accepted_gate = [False]
        with self._lock:
            future = self._submit_locked(
                job_id,
                self._run_after_acceptance,
                start,
                accepted_gate,
                self.pipeline.analyze,
                job_id,
            )
            try:
                accepted = self.repository.accept_analysis_request(
                    job_id,
                    expected_previous_revision=job.analysis_request_revision,
                )
            except ValueError as error:
                self._scheduled.pop(job_id, None)
                start.set()
                raise PipelineConflict(str(error)) from None
            except Exception:
                self._scheduled.pop(job_id, None)
                start.set()
                raise
            accepted_gate[0] = True
            start.set()
            return accepted, future

    def submit_render(self, job_id: str) -> Future[object]:
        _, future = self._accept_render(job_id)
        return future

    def accept_render(self, job_id: str) -> JobRecord:
        """Persist render acceptance only after reserving executor ownership."""
        accepted, _ = self._accept_render(job_id)
        return accepted

    def _accept_render(self, job_id: str) -> tuple[JobRecord, Future[object]]:
        job = self.repository.get(job_id)
        if job.status != JobStatus.REVIEW_READY:
            raise PipelineConflict("render requires a review_ready job")
        if self.repository.get_review(job_id) is None:
            raise PipelineConflict("render requires reviewed rally intervals")
        start = Event()
        accepted_revision: list[int | None] = [None]
        with self._lock:
            future = self._submit_locked(
                job_id,
                self._run_accepted_render,
                start,
                accepted_revision,
                self.pipeline.render,
                job_id,
            )
            try:
                accepted = self.repository.accept_render_request(
                    job_id,
                    expected_analysis_revision=job.analysis_revision,
                    expected_analysis_request_revision=(
                        job.analysis_request_revision
                    ),
                    expected_previous_revision=job.render_request_revision,
                )
            except ValueError as error:
                self._scheduled.pop(job_id, None)
                start.set()
                raise PipelineConflict(str(error)) from None
            except Exception:
                self._scheduled.pop(job_id, None)
                start.set()
                raise
            accepted_revision[0] = accepted.render_request_revision
            start.set()
            return accepted, future

    def update_config_if_idle(
        self,
        job_id: str,
        config: Mapping[str, object],
        allowed_statuses: set[JobStatus],
    ) -> object:
        """Coordinate selection mutation with in-process scheduling ownership."""
        with self._lock:
            scheduled = self._scheduled.get(job_id)
            if scheduled is not None:
                if not scheduled.done():
                    raise PipelineConflict("job already has a scheduled heavy operation")
                self._scheduled.pop(job_id, None)
            try:
                return self.repository.update_config_if_status(
                    job_id, config, allowed_statuses
                )
            except ValueError as error:
                raise PipelineConflict(str(error)) from None

    def update_review_if_idle(
        self,
        snapshot: JobRecord,
        review: Mapping[str, object],
        target_duration_s: float,
        weights: ScoreWeights,
    ) -> JobRecord:
        """Coordinate review mutation with scheduling and the validated snapshot."""
        with self._lock:
            scheduled = self._scheduled.get(snapshot.job_id)
            if scheduled is not None:
                if not scheduled.done():
                    raise PipelineConflict("job already has a scheduled heavy operation")
                self._scheduled.pop(snapshot.job_id, None)
            try:
                return self.repository.update_review_configuration(
                    snapshot.job_id,
                    review,
                    target_duration_s,
                    weights,
                    expected_analysis_revision=snapshot.analysis_revision,
                    expected_analysis_request_revision=(
                        snapshot.analysis_request_revision
                    ),
                    expected_render_request_revision=(
                        snapshot.render_request_revision
                    ),
                )
            except ValueError as error:
                raise PipelineConflict(str(error)) from None

    def cancel(self, job_id: str) -> JobStatus:
        job = self.repository.get(job_id)
        with self._lock:
            future = self._scheduled.get(job_id)
            if future is None or future.done():
                if future is not None:
                    self._scheduled.pop(job_id, None)
                    self._cancellation_requested.discard(job_id)
                raise PipelineConflict("job is not running")
            if job_id in self._cancellation_requested:
                raise PipelineConflict("cancellation is already requested")
            self.pipeline.request_cancel(job_id)
            self._cancellation_requested.add(job_id)
            return job.status

    def shutdown(self, *, wait: bool = True) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._executor.shutdown(wait=wait, cancel_futures=False)

    def _submit(
        self, job_id: str, function: object, *arguments: object
    ) -> Future[object]:
        with self._lock:
            return self._submit_locked(job_id, function, *arguments)

    def _submit_accepted_analyze(self, job_id: str) -> Future[object]:
        """Reschedule a durable queued request without accepting it twice."""
        return self._submit(job_id, self.pipeline.analyze, job_id)

    def _submit_locked(
        self, job_id: str, function: object, *arguments: object
    ) -> Future[object]:
        if self._closed:
            raise PipelineConflict("job manager is shut down")
        if job_id in self._scheduled:
            raise PipelineConflict("job already has a scheduled heavy operation")
        try:
            future = self._executor.submit(function, *arguments)  # type: ignore[arg-type]
        except RuntimeError as error:
            raise PipelineConflict("heavy operation could not be scheduled") from error
        self._scheduled[job_id] = future
        future.add_done_callback(lambda completed: self._forget(job_id, completed))
        return future

    @staticmethod
    def _run_after_acceptance(
        start: Event,
        accepted_gate: list[bool],
        function: object,
        *arguments: object,
    ) -> object | None:
        start.wait()
        if not accepted_gate[0]:
            return None
        return function(*arguments)  # type: ignore[operator]

    @staticmethod
    def _run_accepted_render(
        start: Event,
        accepted_revision: list[int | None],
        function: object,
        job_id: str,
    ) -> object | None:
        start.wait()
        revision = accepted_revision[0]
        if revision is None:
            return None
        return function(  # type: ignore[operator]
            job_id,
            None,
            accepted_request_revision=revision,
        )

    def _forget(self, job_id: str, completed: Future[object]) -> None:
        try:
            error = completed.exception()
        except CancelledError:
            error = None
        if error is not None:
            try:
                job = self.repository.get(job_id)
                if job.status not in {
                    JobStatus.SUCCEEDED,
                    JobStatus.FAILED,
                    JobStatus.CANCELLED,
                }:
                    self.repository.update_status(
                        job_id,
                        JobStatus.FAILED,
                        error=sanitize_error(error),
                    )
            except (KeyError, ValueError, sqlite3.Error) as persistence_error:
                with self._lock:
                    self._completion_persistence_errors[job_id] = (
                        sanitize_error(persistence_error) or "Error: operation failed"
                    )
        with self._lock:
            if self._scheduled.get(job_id) is completed:
                self._scheduled.pop(job_id, None)
                self._cancellation_requested.discard(job_id)
