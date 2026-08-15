"""Durable orchestration for local analysis, review, and verified rendering."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import sqlite3
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from itertools import pairwise
from math import isfinite
from pathlib import Path, PurePosixPath
from threading import RLock
from typing import Any, Protocol
from uuid import uuid4

from badminton_highlight.domain import (
    FeatureVector,
    JobStatus,
    ParticipantTrack,
    Rally,
    SignalEvent,
    TargetSelection,
    TimeRange,
    TrackObservation,
)
from badminton_highlight.edl import (
    EditDecisionList,
    EdlSegment,
    ReferenceEdlResult,
    RenderReport,
    recover_reference_edl,
    render_edl,
)
from badminton_highlight.media import (
    MediaInfo,
    VerificationResult,
    probe_media,
    verify_media,
)
from badminton_highlight.model_identity import (
    ResolvedPersonDetector,
    resolve_person_detector,
)
from badminton_highlight.rally import RallyConfig, segment_rallies
from badminton_highlight.scoring import (
    DurationSelection,
    ScoredRally,
    score_features,
    select_for_duration,
)
from badminton_highlight.signals import (
    MotionExtractionResult,
    PoseProvider,
    UltralyticsPersonDetector,
    extract_audio_events,
    extract_motion_events,
    fuse_hit_candidates,
)
from badminton_highlight.storage import (
    JobRecord,
    JobRepository,
    JobWorkspace,
    authoritative_generation_id,
)

_CACHE_SCHEMA = "badminton-highlight-signals"
_CACHE_VERSION = 3
_LEGACY_UNCONFIGURED_CACHE_VERSION = 2
_ANALYSIS_SCHEMA = "badminton-highlight-analysis"
_ANALYSIS_VERSION = 2
_GENERATED_NAMES = {"selection", "edl", "report", "render", "highlight"}
_GENERATION_RELATIVE = re.compile(r"generations/([a-f0-9]{8,64})/")
_LOGGER = logging.getLogger(__name__)


class PipelineConflict(RuntimeError):
    """The requested operation is incompatible with the durable job state."""


class PipelineCancelled(RuntimeError):
    """Cooperative cancellation observed at a supported stage boundary."""


class ShuttleProvider(Protocol):
    def extract(
        self,
        path: Path,
        start_s: float,
        end_s: float,
        roi: tuple[int, int, int, int],
    ) -> tuple[SignalEvent, ...]: ...


class PersonDetectorFactory(Protocol):
    def __call__(self, spec: ResolvedPersonDetector) -> object: ...


@dataclass(frozen=True)
class AnalysisResult:
    job_id: str
    signal_cache_key: str
    cache_hits: int
    warnings: tuple[str, ...]
    rallies: tuple[Rally, ...]
    features: tuple[FeatureVector, ...]
    scored: tuple[ScoredRally, ...]
    selection: DurationSelection
    participant_tracks: tuple[ParticipantTrack, ...]
    target_selection: TargetSelection
    reference_evidence: Mapping[str, object] | None = None


@dataclass(frozen=True)
class _SignalBundle:
    motion: tuple[SignalEvent, ...]
    audio: tuple[SignalEvent, ...]
    pose: tuple[SignalEvent, ...]
    shuttle: tuple[SignalEvent, ...]
    warnings: tuple[str, ...]
    participant_tracks: tuple[ParticipantTrack, ...] = ()


@dataclass(frozen=True)
class GenerationStore:
    workspace: JobWorkspace
    repository: JobRepository
    job_id: str

    def recover(self) -> None:
        cleanup = set(self.repository.list_cleanup(self.job_id))
        preparations = set(self.repository.list_preparations(self.job_id))
        for relative in sorted(cleanup | preparations):
            if not self.repository.claim_generation_deletion(self.job_id, relative):
                continue
            try:
                target = _owned_generation_directory(self.workspace, relative)
                if target.exists():
                    shutil.rmtree(target)
            except (OSError, ValueError, sqlite3.Error):
                continue
            if relative in cleanup:
                self.repository.complete_cleanup(self.job_id, relative)
            if relative in preparations:
                self.repository.complete_preparation(self.job_id, relative)
        job = self.repository.get(self.job_id)
        if job.status in {
            JobStatus.PREPROCESSING,
            JobStatus.ANALYZING,
            JobStatus.RENDERING,
        }:
            self.repository.update_status(
                self.job_id,
                JobStatus.FAILED,
                error=f"interrupted by process restart while {job.status.value}",
            )


class AnalysisPipeline:
    """Run heavyweight stages while preserving cache and job-state contracts.

    Task 4 extractors do not expose a per-frame callback. Cancellation is
    therefore checked before and after each extractor/provider batch and at
    every later stage boundary; it is not claimed to interrupt one OpenCV read.
    """

    def __init__(
        self,
        repository: JobRepository,
        workspace_root: Path,
        *,
        media_probe: Callable[[Path], MediaInfo] = probe_media,
        motion_extractor: Callable[
            ..., tuple[SignalEvent, ...] | MotionExtractionResult
        ] = extract_motion_events,
        audio_extractor: Callable[..., tuple[SignalEvent, ...]] = extract_audio_events,
        pose_provider: PoseProvider | None = None,
        shuttle_provider: ShuttleProvider | None = None,
        model_manifest: Mapping[str, object] | None = None,
        renderer: Callable[[EditDecisionList, Path, Path], RenderReport] = render_edl,
        media_verifier: Callable[
            [Path, float, bool], VerificationResult
        ] = verify_media,
        reference_recoverer: Callable[
            [Path, Path, Path], ReferenceEdlResult
        ] = recover_reference_edl,
        person_detector_factory: PersonDetectorFactory | None = None,
        model_root: Path | None = None,
    ) -> None:
        self.repository = repository
        self.workspace_root = Path(workspace_root)
        self.media_probe = media_probe
        self.motion_extractor = motion_extractor
        self.audio_extractor = audio_extractor
        self.pose_provider = pose_provider
        self.shuttle_provider = shuttle_provider
        self.model_manifest = dict(
            model_manifest
            or {
                "motion": "opencv-farneback-v1",
                "audio": "ffmpeg-transient-v1",
                "pose": "unavailable"
                if pose_provider is None
                else type(pose_provider).__name__,
                "shuttle": (
                    "unavailable"
                    if shuttle_provider is None
                    else type(shuttle_provider).__name__
                ),
            }
        )
        self.renderer = renderer
        self.media_verifier = media_verifier
        self.reference_recoverer = reference_recoverer
        self.person_detector_factory = (
            person_detector_factory or _default_person_detector_factory
        )
        self.model_root = (
            Path(
                os.environ.get(
                    "BADMINTON_MODEL_ROOT",
                    "~/.cache/badminton-highlight-editor/models",
                )
            )
            if model_root is None
            else Path(model_root)
        )
        self._cancelled: set[str] = set()
        self._commit_owned: set[str] = set()
        self._cancel_lock = RLock()

    def request_cancel(self, job_id: str) -> None:
        with self._cancel_lock:
            job = self.repository.get(job_id)
            if job_id in self._commit_owned or job.status == JobStatus.SUCCEEDED:
                raise PipelineConflict("final generation commit already owns the job")
            self._cancelled.add(job_id)

    def generation_store(self, job_id: str) -> GenerationStore:
        return GenerationStore(
            JobWorkspace.create(self.workspace_root, job_id), self.repository, job_id
        )

    def recover_generations(self) -> None:
        for job in self.repository.list():
            self.generation_store(job.job_id).recover()

    def analyze(self, job_id: str) -> AnalysisResult:
        job = self.repository.get(job_id)
        if job.status not in {
            JobStatus.QUEUED,
            JobStatus.REVIEW_READY,
            JobStatus.FAILED,
        }:
            raise PipelineConflict(f"job is already {job.status.value}")
        workspace = JobWorkspace.create(self.workspace_root, job_id)
        resolved_person_detector: ResolvedPersonDetector | None = None
        try:
            self._check_cancel(job_id)
            self.repository.update_status(
                job_id, JobStatus.PREPROCESSING, 5, error=None
            )
            source = Path(job.source_path)
            source_hash = _sha256_file(source)
            info = self.media_probe(source)
            roi = _resolve_roi(job.config, info)
            extraction_config = _signal_extraction_config(job.config)
            resolved_person_detector = resolve_person_detector(
                extraction_config, self.model_root
            )
            model_manifest = _effective_model_manifest(
                self.model_manifest, resolved_person_detector
            )
            cache_key = _signal_cache_key(
                source_hash, model_manifest, extraction_config
            )
            self._check_cancel(job_id)
            self.repository.update_status(job_id, JobStatus.ANALYZING, 20, error=None)

            cache_path = workspace.directory("cache") / f"signals-{cache_key}.json"
            bundle = self._load_signal_cache(
                cache_path,
                cache_key=cache_key,
                source_hash=source_hash,
                analysis_config=extraction_config,
                model_manifest=model_manifest,
                duration_s=info.duration_s,
            )
            cache_hits = int(bundle is not None)
            if bundle is None:
                bundle = self._extract_signal_bundle(
                    job_id, source, info, roi, resolved_person_detector
                )
                self._write_signal_cache(
                    cache_path,
                    cache_key=cache_key,
                    source_hash=source_hash,
                    analysis_config=extraction_config,
                    model_manifest=model_manifest,
                    bundle=bundle,
                )
            self._check_cancel(job_id)

            target_selection = _resolve_target_selection(
                bundle.participant_tracks, job.config
            )
            bundle = _apply_target_mode(bundle, target_selection)
            reference_result = self._recover_reference(job_id, source, workspace)
            rally_config = _rally_config(job.config)
            hits = fuse_hit_candidates(
                (*bundle.motion, *bundle.pose),
                bundle.audio,
                bundle.shuttle,
                participant_tracks=bundle.participant_tracks,
                minimum_actor_span_s=rally_config.max_hit_gap_s,
            )
            rallies = segment_rallies(hits, rally_config, info.duration_s)
            self._check_cancel(job_id)
            features = _feature_vectors(rallies, bundle)
            scored = score_features(features, job.weights)
            scored = _apply_reference_preference(scored, rallies, reference_result)
            selection = select_for_duration(scored, job.target_duration_s)
            migrated_review, migration_warnings = self._adopt_analysis_selection(
                job_id, rallies, selection, info.duration_s
            )
            result = AnalysisResult(
                job_id=job_id,
                signal_cache_key=cache_key,
                cache_hits=cache_hits,
                warnings=(*bundle.warnings, *migration_warnings),
                rallies=rallies,
                features=features,
                scored=scored,
                selection=selection,
                participant_tracks=bundle.participant_tracks,
                target_selection=target_selection,
                reference_evidence=(
                    _reference_evidence(reference_result)
                    if reference_result is not None
                    else None
                ),
            )
            next_revision = job.analysis_revision + 1
            analysis_artifacts = self._write_analysis_artifacts(
                job,
                workspace,
                result,
                info=info,
                source_hash=source_hash,
                extraction_config=extraction_config,
                model_manifest=model_manifest,
                analysis_revision=next_revision,
            )
            self._check_cancel(job_id)
            with self._cancel_lock:
                if job_id in self._cancelled:
                    self._cancelled.remove(job_id)
                    raise PipelineCancelled(
                        "job cancelled before analysis revision commit"
                    )
                self._commit_owned.add(job_id)
            try:
                self.repository.complete_analysis(
                    job_id,
                    progress=70,
                    artifacts=analysis_artifacts,
                    review=migrated_review,
                    expected_previous_revision=job.analysis_revision,
                )
            except Exception:
                with self._cancel_lock:
                    self._commit_owned.discard(job_id)
                raise
            return result
        except PipelineCancelled:
            self.repository.update_status(job_id, JobStatus.CANCELLED, error=None)
            raise
        except PipelineConflict:
            raise
        except Exception as error:
            self.repository.update_status(
                job_id, JobStatus.FAILED, error=sanitize_error(error)
            )
            raise
        finally:
            if resolved_person_detector is not None:
                resolved_person_detector.close()
            self._clear_cancel(job_id)

    def render(
        self,
        job_id: str,
        reviewed_rallies: Sequence[TimeRange | Mapping[str, object]] | None = None,
        *,
        accepted_request_revision: int | None = None,
    ) -> RenderReport:
        job = self.repository.get(job_id)
        if accepted_request_revision is None and job.status != JobStatus.REVIEW_READY:
            raise PipelineConflict("render requires a review_ready job")
        if accepted_request_revision is not None and (
            job.status != JobStatus.RENDERING
            or job.render_request_revision != accepted_request_revision
        ):
            raise PipelineConflict("render request snapshot is no longer active")
        workspace: JobWorkspace | None = None
        prepared_generation: Path | None = None
        prepared_relative: str | None = None
        committed = False
        try:
            ranges = _review_ranges(
                reviewed_rallies
                if reviewed_rallies is not None
                else self.repository.get_review(job_id)
            )
            source = Path(job.source_path)
            source_info = self.media_probe(source)
            _validate_source_ordered_ranges(ranges, source_info.duration_s)
            edl = EditDecisionList(
                source,
                tuple(
                    EdlSegment(f"manual-{index:04d}", interval)
                    for index, interval in enumerate(ranges, start=1)
                ),
            )
            workspace = JobWorkspace.create(self.workspace_root, job_id)
            source_identity = _sha256_file(source)
            generation_id = _render_generation_id(job, source_identity, edl)
            prior_artifacts = self.repository.list_artifacts(job_id)
            preserved_artifacts, stale_generations = _partition_artifacts(
                workspace, prior_artifacts
            )
            analysis_evidence = _load_analysis_evidence(workspace, prior_artifacts)
            self._check_cancel(job_id)
            if accepted_request_revision is None:
                self.repository.update_status(job_id, JobStatus.RENDERING, 80, error=None)
            prepared_relative = f"generations/{generation_id}"
            self.repository.queue_preparation(job_id, prepared_relative)
            prepared_generation = workspace.resolve_artifact(prepared_relative)
            prepared_generation.mkdir()
            staging_exports = prepared_generation / "exports"
            staging_clips = prepared_generation / "clips"
            staging_analysis = prepared_generation / "analysis"
            staging_exports.mkdir()
            staging_clips.mkdir()
            staging_analysis.mkdir()
            report = self.renderer(
                edl,
                staging_exports / "highlight.mp4",
                staging_clips,
            )
            self._check_cancel(job_id)
            rendered_clips, clip_verifications = _validate_staged_render(
                report,
                edl,
                staging_exports / "highlight.mp4",
                staging_clips,
                require_audio=source_info.has_audio,
                media_verifier=self.media_verifier,
            )
            if _sha256_file(source) != source_identity:
                raise RuntimeError("source changed while render was in progress")
            clip_relatives = tuple(
                f"generations/{generation_id}/clips/{index:03d}-{segment.segment_id}.mp4"
                for index, segment in enumerate(edl.segments, start=1)
            )
            prefix = f"generations/{generation_id}"
            final_artifacts = dict(preserved_artifacts)
            final_artifacts.update(
                {
                    "selection": f"{prefix}/analysis/selection.json",
                    "edl": f"{prefix}/analysis/edl.json",
                    "report": f"{prefix}/analysis/report.json",
                    "render": f"{prefix}/analysis/render.json",
                    "highlight": f"{prefix}/exports/highlight.mp4",
                    **{
                        f"clip-{index:04d}": relative
                        for index, relative in enumerate(clip_relatives, start=1)
                    },
                }
            )
            manifests = _final_render_payloads(
                job=job,
                generation_id=generation_id,
                source_identity=source_identity,
                edl=edl,
                report=report,
                clip_relatives=clip_relatives,
                artifacts=final_artifacts,
                analysis_evidence=analysis_evidence,
                clip_verifications=clip_verifications,
            )
            staged_files: dict[str, Path] = {
                f"{prefix}/exports/highlight.mp4": report.output,
                **{
                    relative: clip
                    for relative, clip in zip(
                        clip_relatives, rendered_clips, strict=True
                    )
                },
            }
            for filename, payload in manifests.items():
                manifest = staging_analysis / filename
                _atomic_json(manifest, payload)
                staged_files[f"{prefix}/analysis/{filename}"] = manifest
            self._check_cancel(job_id)
            final_report = RenderReport(
                workspace.resolve_artifact(f"{prefix}/exports/highlight.mp4"),
                tuple(
                    workspace.resolve_artifact(relative) for relative in clip_relatives
                ),
                report.actual_duration_s,
                report.verification,
            )
            _validate_generation_files(workspace, staged_files, final_artifacts)
            _flush_generation_durable(
                workspace, prepared_generation, tuple(staged_files.values())
            )
            review = {
                "rallies": [
                    {"start": interval.start, "end": interval.end}
                    for interval in ranges
                ]
            }
            with self._cancel_lock:
                if job_id in self._cancelled:
                    self._cancelled.remove(job_id)
                    raise PipelineCancelled(
                        "job cancelled before final generation commit"
                    )
                self._commit_owned.add(job_id)
            try:
                self.repository.publish_artifacts(
                    job_id,
                    final_artifacts,
                    generation_id=generation_id,
                    review=review,
                    stale_generation_dirs=stale_generations,
                )
                committed = True
            except Exception:
                with self._cancel_lock:
                    self._commit_owned.discard(job_id)
                raise
            try:
                self.generation_store(job_id).recover()
            except Exception as cleanup_error:  # noqa: BLE001
                # Authority is already committed. Cleanup remains durably journaled
                # and is retried by startup; it cannot invalidate the generation.
                _LOGGER.warning(
                    "post-commit generation cleanup deferred for job %s: %s",
                    job_id,
                    sanitize_error(cleanup_error),
                )
            prepared_generation = None
            return final_report
        except PipelineCancelled:
            self.repository.update_status(job_id, JobStatus.CANCELLED, error=None)
            raise
        except Exception as error:
            self.repository.update_status(
                job_id, JobStatus.FAILED, error=sanitize_error(error)
            )
            raise
        finally:
            if (
                workspace is not None
                and prepared_generation is not None
                and not committed
            ):
                try:
                    _remove_owned_generation(workspace, prepared_generation)
                except (OSError, ValueError):
                    pass
                else:
                    if prepared_relative is not None:
                        self.repository.complete_preparation(
                            job_id, prepared_relative
                        )
            self._clear_cancel(job_id)

    def _extract_signal_bundle(
        self,
        job_id: str,
        source: Path,
        info: MediaInfo,
        roi: tuple[int, int, int, int],
        resolved_person_detector: ResolvedPersonDetector | None,
    ) -> _SignalBundle:
        warnings: list[str] = []
        self._check_cancel(job_id)
        person_detector = (
            None
            if resolved_person_detector is None
            else self.person_detector_factory(resolved_person_detector)
        )
        if person_detector is None:
            motion_result = self.motion_extractor(source, 0.0, info.duration_s, roi)
        else:
            motion_result = self.motion_extractor(
                source,
                0.0,
                info.duration_s,
                roi,
                person_detector=person_detector,
                require_person_detector=True,
            )
        if isinstance(motion_result, MotionExtractionResult):
            motion = motion_result.events
            participant_tracks = motion_result.participant_tracks
            warnings.extend(motion_result.warnings)
        else:
            motion = tuple(motion_result)
            participant_tracks = ()
        self._check_cancel(job_id)
        audio = tuple(self.audio_extractor(source, 0.0, info.duration_s))
        self._check_cancel(job_id)
        if self.pose_provider is None:
            pose = ()
            warnings.append("pose model unavailable")
        else:
            try:
                pose = tuple(
                    self.pose_provider.extract(source, 0.0, info.duration_s, roi)
                )
            except RuntimeError:
                pose = ()
                warnings.append("pose model unavailable")
        self._check_cancel(job_id)
        if self.shuttle_provider is None:
            shuttle = ()
            warnings.append("shuttle model unavailable")
        else:
            try:
                shuttle = tuple(
                    self.shuttle_provider.extract(source, 0.0, info.duration_s, roi)
                )
            except RuntimeError:
                shuttle = ()
                warnings.append("shuttle model unavailable")
        self._check_cancel(job_id)
        return _SignalBundle(
            motion, audio, pose, shuttle, tuple(warnings), participant_tracks
        )

    def _recover_reference(
        self, job_id: str, source: Path, workspace: JobWorkspace
    ) -> ReferenceEdlResult | None:
        try:
            relative = self.repository.get_artifact(job_id, "reference")
        except KeyError:
            return None
        reference = workspace.resolve_artifact(relative)
        result = self.reference_recoverer(
            source, reference, workspace.directory("cache") / "reference-recovery"
        )
        return result

    def _write_analysis_artifacts(
        self,
        job: JobRecord,
        workspace: JobWorkspace,
        result: AnalysisResult,
        *,
        info: MediaInfo,
        source_hash: str,
        extraction_config: Mapping[str, object],
        model_manifest: Mapping[str, object],
        analysis_revision: int,
    ) -> dict[str, str]:
        payload = _analysis_payload(
            result,
            analysis_revision=analysis_revision,
            model_manifest=model_manifest,
        )
        rally_payloads = payload["rallies"]
        feature_payloads = payload["features"]
        selection_payload = payload["selection"]
        by_id = {rally.rally_id: rally for rally in result.rallies}
        edl_payload = {
            "schema": "badminton-highlight-edl",
            "version": 1,
            "complete": True,
            "segments": [
                {
                    "segment_id": rally_id,
                    "start": by_id[rally_id].interval.start,
                    "end": by_id[rally_id].interval.end,
                }
                for rally_id in result.selection.rally_ids
            ],
        }
        prefix = f"analysis/revisions/{analysis_revision:010d}"
        analysis_relative = f"{prefix}/result.json"
        artifacts = {
            "analysis": analysis_relative,
            "rallies": f"{prefix}/rallies.json",
            "features": f"{prefix}/features.jsonl",
            "selection": f"{prefix}/selection.json",
            "edl": f"{prefix}/edl.json",
            "report": f"{prefix}/report.json",
        }
        if result.reference_evidence is not None:
            artifacts["reference_edl"] = f"{prefix}/reference_edl.json"
        report_payload = _analysis_report_payload(
            job=job,
            result=result,
            info=info,
            source_hash=source_hash,
            extraction_config=extraction_config,
            model_manifest=model_manifest,
            analysis_revision=analysis_revision,
            artifacts=artifacts,
        )
        _validate_public_json(payload)
        _validate_public_json(report_payload)
        _atomic_json(workspace.resolve_artifact(analysis_relative), payload)
        outputs: dict[str, object] = {
            artifacts["rallies"]: {"rallies": rally_payloads},
            artifacts["selection"]: selection_payload,
            artifacts["edl"]: edl_payload,
            artifacts["report"]: report_payload,
        }
        if result.reference_evidence is not None:
            outputs[artifacts["reference_edl"]] = result.reference_evidence
        for relative, artifact_payload in outputs.items():
            _atomic_json(workspace.resolve_artifact(relative), artifact_payload)  # type: ignore[arg-type]
        _atomic_json_lines(workspace.resolve_artifact(artifacts["features"]), feature_payloads)  # type: ignore[arg-type]
        return artifacts

    def _adopt_analysis_selection(
        self,
        job_id: str,
        rallies: Sequence[Rally],
        selection: DurationSelection,
        source_duration_s: float,
    ) -> tuple[dict[str, object] | None, tuple[str, ...]]:
        """Build a migrated review snapshot without mutating public state."""
        existing_review = self.repository.get_review(job_id)
        existing = existing_review or {}
        if "boundary_edits" not in existing:
            by_id = {rally.rally_id: rally for rally in rallies}
            chosen = tuple(
                by_id[rally_id].interval for rally_id in selection.rally_ids
            )
            if not chosen and existing_review is None:
                return None, ()
            return (
                {
                    "selection_override": [
                        {"start": interval.start, "end": interval.end}
                        for interval in chosen
                    ],
                    "boundary_edits": [],
                },
                (),
            )
        raw_edits = existing.get("boundary_edits")
        edits = (
            {
                (item.get("rally_id"), item.get("revision")): item
                for item in raw_edits
                if isinstance(item, Mapping)
            }
            if isinstance(raw_edits, list)
            else {}
        )
        by_id = {rally.rally_id: rally for rally in rallies}
        candidates: list[tuple[str, str, TimeRange, TimeRange, bool]] = []
        warnings: list[str] = []
        for rally_id in selection.rally_ids:
            rally = by_id[rally_id]
            revision = _rally_revision(rally)
            default = rally.interval
            edit = edits.get((rally_id, revision))
            if edit is None:
                candidates.append((rally_id, revision, default, default, False))
                continue
            try:
                interval = TimeRange(float(edit["start"]), float(edit["end"]))
            except (KeyError, TypeError, ValueError):
                warnings.append(
                    f"dropped migrated boundary edit for {rally_id}: invalid interval; default restored"
                )
                candidates.append((rally_id, revision, default, default, False))
                continue
            candidates.append((rally_id, revision, default, interval, True))

        def selected_ranges() -> tuple[TimeRange, ...]:
            return tuple(candidate[3] for candidate in candidates)

        while True:
            try:
                _validate_source_ordered_ranges(selected_ranges(), source_duration_s)
                break
            except ValueError as selection_error:
                replacement: int | None = None
                for index, candidate in enumerate(candidates):
                    rally_id, _, default, interval, is_edit = candidate
                    if not is_edit:
                        continue
                    candidates[index] = (
                        rally_id,
                        candidate[1],
                        default,
                        default,
                        False,
                    )
                    try:
                        _validate_source_ordered_ranges(
                            selected_ranges(), source_duration_s
                        )
                    except ValueError:
                        candidates[index] = candidate
                        if replacement is None:
                            replacement = index
                        continue
                    replacement = index
                    break
                if replacement is None:
                    raise
                index = replacement
                rally_id, revision, default, _, _ = candidates[index]
                warnings.append(
                    f"dropped migrated boundary edit for {rally_id}: {selection_error}; default restored"
                )
                candidates[index] = (rally_id, revision, default, default, False)

        chosen = selected_ranges()
        migrated = [
            {
                "rally_id": rally_id,
                "revision": revision,
                "start": interval.start,
                "end": interval.end,
            }
            for rally_id, revision, _, interval, is_edit in candidates
            if is_edit
        ]
        return (
            {
                "selection_override": [
                    {"start": interval.start, "end": interval.end}
                    for interval in chosen
                ],
                "boundary_edits": migrated,
            },
            tuple(warnings),
        )

    def _check_cancel(self, job_id: str) -> None:
        with self._cancel_lock:
            if job_id not in self._cancelled:
                return
            self._cancelled.remove(job_id)
        raise PipelineCancelled("job cancelled at a processing stage boundary")

    def _clear_cancel(self, job_id: str) -> None:
        with self._cancel_lock:
            self._cancelled.discard(job_id)
            self._commit_owned.discard(job_id)

    def _load_signal_cache(
        self,
        path: Path,
        *,
        cache_key: str,
        source_hash: str,
        analysis_config: Mapping[str, Any],
        model_manifest: Mapping[str, object],
        duration_s: float,
    ) -> _SignalBundle | None:
        if not path.is_file():
            return None
        try:
            payload = json.loads(
                path.read_text(encoding="utf-8"),
                parse_constant=_reject_json_constant,
            )
            accepted_versions = {_CACHE_VERSION}
            if not _configured_ultralytics_required(model_manifest):
                accepted_versions.add(_LEGACY_UNCONFIGURED_CACHE_VERSION)
            if (
                not isinstance(payload, dict)
                or payload.get("schema") != _CACHE_SCHEMA
                or payload.get("version") not in accepted_versions
                or payload.get("complete") is not True
                or payload.get("cache_key") != cache_key
                or payload.get("source_sha256") != source_hash
                or payload.get("model_manifest") != _json_value(model_manifest)
                or payload.get("analysis_config") != _json_value(analysis_config)
            ):
                raise ValueError("incomplete or mismatched cache entry")
            signals = payload.get("signals")
            if not isinstance(signals, dict):
                raise TypeError("cache signals missing")
            groups = {
                name: _validated_event_group(
                    _event_list(signals, name), duration_s=duration_s
                )
                for name in ("motion", "audio", "pose", "shuttle")
            }
            warnings = payload.get("warnings")
            if not isinstance(warnings, list) or not all(
                isinstance(item, str) for item in warnings
            ):
                raise ValueError("cache warnings missing")
            participant_tracks = _participant_tracks_from_json(
                payload.get("participant_tracks"), duration_s=duration_s
            )
            _validate_motion_track_references(groups["motion"], participant_tracks)
            if _configured_cache_has_fallback_provenance(
                model_manifest, warnings, participant_tracks
            ):
                raise ValueError(
                    "configured detector cache contains fallback provenance"
                )
            return _SignalBundle(
                groups["motion"],
                groups["audio"],
                groups["pose"],
                groups["shuttle"],
                tuple(warnings),
                participant_tracks,
            )
        except (OSError, TypeError, ValueError, json.JSONDecodeError, KeyError):
            path.unlink(missing_ok=True)
            return None

    def _write_signal_cache(
        self,
        path: Path,
        *,
        cache_key: str,
        source_hash: str,
        analysis_config: Mapping[str, Any],
        model_manifest: Mapping[str, object],
        bundle: _SignalBundle,
    ) -> None:
        _atomic_json(
            path,
            {
                "schema": _CACHE_SCHEMA,
                "version": _CACHE_VERSION,
                "complete": True,
                "cache_key": cache_key,
                "source_sha256": source_hash,
                "model_manifest": _json_value(model_manifest),
                "analysis_config": _json_value(analysis_config),
                "warnings": list(bundle.warnings),
                "participant_tracks": [
                    _participant_track_payload(track)
                    for track in bundle.participant_tracks
                ],
                "signals": {
                    "motion": [_event_payload(event) for event in bundle.motion],
                    "audio": [_event_payload(event) for event in bundle.audio],
                    "pose": [_event_payload(event) for event in bundle.pose],
                    "shuttle": [_event_payload(event) for event in bundle.shuttle],
                },
            },
        )


def _configured_cache_has_fallback_provenance(
    model_manifest: Mapping[str, object],
    warnings: Sequence[str],
    participant_tracks: Sequence[ParticipantTrack],
) -> bool:
    if not _configured_ultralytics_required(model_manifest):
        return False
    warned_fallback = any(
        "fallback" in warning.lower() and "motion-component" in warning.lower()
        for warning in warnings
    )
    tracked_fallback = any(
        track.source != "yolo_person"
        or any(observation.source != "yolo_person" for observation in track.observations)
        for track in participant_tracks
    )
    return warned_fallback or tracked_fallback


def _configured_ultralytics_required(
    model_manifest: Mapping[str, object],
) -> bool:
    detector = model_manifest.get("person_detector")
    return isinstance(detector, Mapping) and detector.get("provider") == "ultralytics"


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_value(value: object) -> object:
    if isinstance(value, Mapping):
        value = {str(key): _json_value(item) for key, item in value.items()}
    elif isinstance(value, (list, tuple)):
        value = [_json_value(item) for item in value]
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def _signal_cache_key(
    source_hash: str,
    model_manifest: Mapping[str, object],
    analysis_config: Mapping[str, object],
) -> str:
    payload = {
        "source_sha256": source_hash,
        "model_manifest": _json_value(model_manifest),
        "analysis_config": _json_value(analysis_config),
    }
    return sha256(
        json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def _signal_extraction_config(config: Mapping[str, object]) -> dict[str, object]:
    """Keep selection-only fields out of heavyweight extraction identity."""
    return {
        key: value
        for key, value in config.items()
        if key not in {"mode", "target_point", "target_actor_id"}
    }


def _default_person_detector_factory(spec: ResolvedPersonDetector) -> object:
    return UltralyticsPersonDetector(
        spec.weight_path,
        device=spec.device,
        weight_source=spec.weight_source,
    )


def _effective_model_manifest(
    base: Mapping[str, object], resolved_person_detector: ResolvedPersonDetector | None
) -> dict[str, object]:
    detector: Mapping[str, str] = (
        {"provider": "motion_component", "model": "none"}
        if resolved_person_detector is None
        else resolved_person_detector.public_manifest()
    )
    return {**base, "person_detector": detector}


def _resolve_roi(
    config: Mapping[str, Any], info: MediaInfo
) -> tuple[int, int, int, int]:
    raw = config.get("roi", (0, 0, info.width, info.height))
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        raise ValueError("analysis config roi must contain four integers")
    roi = tuple(int(value) for value in raw)
    if any(isinstance(value, bool) for value in raw):
        raise ValueError("analysis config roi must contain four integers")
    return roi  # Task 4 extractor remains the authoritative bounds validator.


def _rally_config(config: Mapping[str, Any]) -> RallyConfig:
    raw = config.get("rally", {})
    if not isinstance(raw, Mapping):
        raise TypeError("analysis config rally must be an object")
    allowed = {
        "pre_roll_s",
        "post_roll_s",
        "max_hit_gap_s",
        "end_silence_s",
        "min_hits",
    }
    return RallyConfig(**{key: value for key, value in raw.items() if key in allowed})


def _events_in(rally: Rally, events: Sequence[SignalEvent]) -> tuple[SignalEvent, ...]:
    return tuple(
        event
        for event in events
        if rally.interval.start <= event.time_s <= rally.interval.end
    )


def _feature_vectors(
    rallies: Sequence[Rally], bundle: _SignalBundle
) -> tuple[FeatureVector, ...]:
    vectors: list[FeatureVector] = []
    for rally in rallies:
        motion = _events_in(rally, bundle.motion)
        audio = _events_in(rally, bundle.audio)
        pose = _events_in(rally, bundle.pose)
        shuttle = _events_in(rally, bundle.shuttle)
        movement_values = [
            float(event.value) for event in (*motion, *pose) if event.value is not None
        ]
        shuttle_values = [
            float(event.value) for event in shuttle if event.value is not None
        ]
        smash, smash_reliability = _gated_smash_evidence(motion, pose, audio, shuttle)
        hit_gaps = [
            right - left for left, right in zip(rally.hit_times, rally.hit_times[1:])
        ]
        shuttle_available = (
            bool(bundle.shuttle) or "shuttle model unavailable" not in bundle.warnings
        )
        values: dict[str, float | None] = {
            "multishot": float(len(rally.hit_times)),
            "smash": smash,
            "movement": sum(movement_values),
            "shuttle_speed": max(shuttle_values) if shuttle_values else None,
            "transition": (1.0 / (1.0 + sum(hit_gaps) / len(hit_gaps)))
            if hit_gaps
            else 0.0,
            "placement": None,
        }
        reliability = {
            "multishot": rally.confidence,
            "smash": smash_reliability,
            "movement": 1.0,
            "shuttle_speed": 1.0 if shuttle_values else 0.0,
            "transition": rally.confidence,
            "placement": 0.0,
        }
        if not shuttle_available:
            values["shuttle_speed"] = None
            values["placement"] = None
            reliability["shuttle_speed"] = 0.0
            reliability["placement"] = 0.0
        vectors.append(
            FeatureVector(rally.rally_id, rally.interval.duration, values, reliability)
        )
    return tuple(vectors)


def _apply_target_mode(
    bundle: _SignalBundle, selection: TargetSelection
) -> _SignalBundle:
    if selection.status == "not_requested":
        return bundle
    if selection.status != "locked" or selection.track_id is None:
        return replace(
            bundle,
            # Keep whole-match evidence visible as explicitly unpersonalized
            # fallback. Nothing is presented as a selected actor.
            pose=(),
            warnings=(
                *bundle.warnings,
                "target identity review required; highlights remain unpersonalized",
            ),
        )
    target = selection.track_id
    motion = tuple(event for event in bundle.motion if event.actor_id == target)
    # Pose is not associated to participant tracks yet; do not claim it belongs
    # to the selected identity.
    pose: tuple[SignalEvent, ...] = ()
    warnings = bundle.warnings
    if not motion and not pose:
        warnings = (
            *warnings,
            "target identity evidence is locked but has no associated motion events",
        )
    else:
        warnings = (
            *warnings,
            "target identity uses associated participant motion; pose remains unpersonalized",
        )
    return replace(bundle, motion=motion, pose=pose, warnings=warnings)


def _resolve_target_selection(
    tracks: Sequence[ParticipantTrack], config: Mapping[str, Any]
) -> TargetSelection:
    if config.get("mode", "whole_match") != "target_player":
        return TargetSelection("not_requested", None, 1.0, "whole-match analysis requested")
    raw_point = config.get("target_point")
    if not isinstance(raw_point, Mapping):
        return TargetSelection(
            "review_required", None, 0.0, "no valid representative-frame point was provided"
        )
    try:
        x = float(raw_point["x"])
        y = float(raw_point["y"])
        time_s = float(raw_point["time_s"])
    except (KeyError, TypeError, ValueError):
        return TargetSelection(
            "review_required", None, 0.0, "no valid representative-frame point was provided"
        )
    candidates: list[tuple[float, bool, ParticipantTrack, TrackObservation]] = []
    for track in tracks:
        nearest = min(track.observations, key=lambda item: abs(item.time_s - time_s))
        if abs(nearest.time_s - time_s) > 0.5:
            continue
        bx, by, width, height = nearest.bounds
        contains = bx <= x <= bx + width and by <= y <= by + height
        distance = ((nearest.center[0] - x) ** 2 + (nearest.center[1] - y) ** 2) ** 0.5
        candidates.append((distance, contains, track, nearest))
    if not candidates:
        return TargetSelection(
            "review_required", None, 0.0, "no participant evidence exists near the selected point and time"
        )
    ranked = sorted(candidates, key=lambda item: (not item[1], item[0], item[2].track_id))
    best_distance, best_contains, best_track, best_observation = ranked[0]
    containing = [item for item in ranked if item[1]]
    runner_distance = min(
        (item[0] for item in candidates if item[2].track_id != best_track.track_id),
        default=1.0,
    )
    separation = runner_distance - best_distance
    if not best_contains and best_distance > 0.12:
        return TargetSelection(
            "review_required", None, 0.0, "no participant evidence is close enough to the selected point"
        )
    if len(containing) > 1 or separation < 0.08:
        return TargetSelection(
            "review_required", None, 0.0, "selected point is ambiguous between participant tracks"
        )
    if (
        best_track.observation_count < 2
        or best_track.confidence < 0.55
        or best_track.continuity < 0.5
        or best_track.coverage < 0.02
        or best_observation.confidence < 0.5
    ):
        return TargetSelection(
            "review_required", None, 0.0, "participant evidence is too weak to lock identity"
        )
    confidence = float(
        max(
            0.0,
            min(
                0.99,
                (0.45 if best_contains else 0.25)
                + 0.15 * best_track.confidence
                + 0.10 * best_observation.confidence
                + 0.10 * best_track.continuity
                + 0.05 * min(1.0, best_track.coverage / 0.2)
                + 0.15 * min(1.0, max(0.0, separation) / 0.2),
            ),
        )
    )
    if confidence < 0.65:
        return TargetSelection(
            "review_required", None, confidence, "participant evidence is too weak to lock identity"
        )
    return TargetSelection(
        "locked", best_track.track_id, confidence, "selected point resolves to stable participant evidence"
    )


def _apply_reference_preference(
    scored: Sequence[ScoredRally],
    rallies: Sequence[Rally],
    reference: ReferenceEdlResult | None,
) -> tuple[ScoredRally, ...]:
    if reference is None or not reference.matches:
        return tuple(scored)
    ranges = tuple(match.source_range for match in reference.matches)
    by_id = {rally.rally_id: rally for rally in rallies}
    adjusted: list[ScoredRally] = []
    for rally in scored:
        interval = by_id[rally.rally_id].interval
        overlap = sum(
            max(0.0, min(interval.end, item.end) - max(interval.start, item.start))
            for item in ranges
        )
        if overlap <= 0:
            adjusted.append(rally)
            continue
        weak_boost = 0.05 * min(1.0, overlap / interval.duration)
        adjusted.append(
            replace(
                rally,
                score=min(1.0, rally.score + weak_boost),
                reasons=(*rally.reasons, "weak reference-alignment preference"),
            )
        )
    return tuple(adjusted)


def _reference_evidence(result: ReferenceEdlResult) -> dict[str, object]:
    return {
        "schema": "badminton-highlight-reference-edl",
        "version": 1,
        "complete": True,
        "coverage": result.coverage,
        "coverage_definition": "fraction of reference-highlight time confidently aligned",
        "matches": [
            {
                "segment_id": match.segment_id,
                "source": {
                    "start": match.source_range.start,
                    "end": match.source_range.end,
                },
                "highlight": {
                    "start": match.highlight_range.start,
                    "end": match.highlight_range.end,
                },
                "confidence": match.confidence,
            }
            for match in result.matches
        ],
        "unmatched": [
            {"start": interval.start, "end": interval.end}
            for interval in result.unmatched
        ],
    }


def _gated_smash_evidence(
    motion: Sequence[SignalEvent],
    pose: Sequence[SignalEvent],
    audio: Sequence[SignalEvent],
    shuttle: Sequence[SignalEvent],
    *,
    tolerance_s: float = 0.2,
) -> tuple[float | None, float]:
    """Use person action as the primary smash signal and gate audio visually."""
    person_actions = tuple(
        event
        for event in (*motion, *pose)
        if event.value is not None
        and (
            (event.kind == "person_action" and event.source == "motion")
            or (event.kind == "swing" and event.source == "pose")
        )
    )
    if not person_actions:
        return None, 0.0
    primary = max(
        float(event.value) for event in person_actions if event.value is not None
    )
    primary_reliability = sum(event.confidence for event in person_actions) / len(
        person_actions
    )
    visual_gate = (
        *person_actions,
        *(
            event
            for event in shuttle
            if event.kind == "shuttle_direction_change" and event.source == "shuttle"
        ),
    )
    gated_audio = tuple(
        event
        for event in audio
        if event.value is not None
        and event.kind == "audio_impact"
        and event.source == "audio"
        and any(
            abs(event.time_s - visual.time_s) <= tolerance_s for visual in visual_gate
        )
    )
    if not gated_audio:
        return primary, float(primary_reliability)
    strongest = max(gated_audio, key=lambda event: float(event.value or 0.0))
    boosted_reliability = 1.0 - (1.0 - primary_reliability) * (
        1.0 - 0.25 * strongest.confidence
    )
    return primary + 0.35 * float(strongest.value), float(min(1.0, boosted_reliability))


def _event_payload(event: SignalEvent) -> dict[str, object]:
    return asdict(event)


def _participant_track_payload(track: ParticipantTrack) -> dict[str, object]:
    return {
        "track_id": track.track_id,
        "observations": [asdict(item) for item in track.observations],
        "observation_count": track.observation_count,
        "continuity": track.continuity,
        "coverage": track.coverage,
        "source": track.source,
        "confidence": track.confidence,
    }


def _participant_tracks_from_json(
    value: object, *, duration_s: float
) -> tuple[ParticipantTrack, ...]:
    if not isinstance(value, list):
        raise TypeError("cache participant tracks missing")
    tracks: list[ParticipantTrack] = []
    ids: set[str] = set()
    for raw in value:
        if not isinstance(raw, dict) or set(raw) != {
            "track_id",
            "observations",
            "observation_count",
            "continuity",
            "coverage",
            "source",
            "confidence",
        }:
            raise ValueError("cached participant track fields are incomplete")
        track_id = raw["track_id"]
        source = raw["source"]
        observations_raw = raw["observations"]
        if not isinstance(track_id, str) or not track_id.strip() or track_id in ids:
            raise ValueError("cached participant track ids must be unique")
        if not isinstance(source, str) or not source.strip():
            raise ValueError("cached participant track source is invalid")
        if not isinstance(observations_raw, list):
            raise TypeError("cached track observations missing")
        observations: list[TrackObservation] = []
        for observation_raw in observations_raw:
            if not isinstance(observation_raw, dict) or set(observation_raw) != {
                "time_s",
                "bounds",
                "confidence",
                "source",
            }:
                raise ValueError("cached track observation fields are incomplete")
            bounds_raw = observation_raw["bounds"]
            if not isinstance(bounds_raw, list) or len(bounds_raw) != 4:
                raise ValueError("cached track observation bounds are invalid")
            observation_source = observation_raw["source"]
            if (
                not isinstance(observation_source, str)
                or observation_source not in {"motion_component", "yolo_person"}
            ):
                raise ValueError("cached track observation source is invalid")
            observation = TrackObservation(
                _finite_number(observation_raw["time_s"], "track time_s"),
                tuple(
                    _finite_number(item, "track bound") for item in bounds_raw
                ),  # type: ignore[arg-type]
                _finite_number(observation_raw["confidence"], "track confidence"),
                observation_source,
            )
            if observation.time_s > duration_s:
                raise ValueError("cached track observation exceeds analysis duration")
            observations.append(observation)
        observation_count = raw["observation_count"]
        if isinstance(observation_count, bool) or not isinstance(
            observation_count, int
        ):
            raise TypeError("cached track observation count must be an integer")
        if source not in {"motion_component", "yolo_person", "mixed"}:
            raise ValueError("cached participant track source is invalid")
        observation_sources = {item.source for item in observations}
        expected_source = (
            next(iter(observation_sources))
            if len(observation_sources) == 1
            else "mixed"
        )
        if source != expected_source:
            raise ValueError("cached track and observation sources are inconsistent")
        track = ParticipantTrack(
            track_id,
            tuple(observations),
            observation_count,
            _finite_number(raw["continuity"], "track continuity"),
            _finite_number(raw["coverage"], "track coverage"),
            source,
            _finite_number(raw["confidence"], "track confidence"),
        )
        tracks.append(track)
        ids.add(track_id)
    return tuple(tracks)


def _validate_motion_track_references(
    motion: Sequence[SignalEvent], tracks: Sequence[ParticipantTrack]
) -> None:
    track_ids = {track.track_id for track in tracks}
    for event in motion:
        if event.kind == "person_action" and (
            event.actor_id is None or event.actor_id not in track_ids
        ):
            raise ValueError("cached person action references an unknown participant track")


def _rally_revision(rally: Rally) -> str:
    payload = {
        "rally_id": rally.rally_id,
        "hit_times": [round(value, 6) for value in rally.hit_times],
        "confidence": round(rally.confidence, 6),
    }
    return sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:16]


def _event_list(signals: Mapping[str, object], name: str) -> list[object]:
    value = signals.get(name)
    if not isinstance(value, list):
        raise TypeError(f"cache signal group missing: {name}")
    return value


def _event_from_json(value: object) -> SignalEvent:
    if not isinstance(value, dict):
        raise TypeError("cached event must be an object")
    expected = {"kind", "time_s", "confidence", "actor_id", "value", "source"}
    if set(value) != expected:
        raise ValueError("cached event fields are incomplete")
    kind = value["kind"]
    source = value["source"]
    actor_id = value["actor_id"]
    if not isinstance(kind, str) or not kind.strip():
        raise ValueError("cached event kind must be a non-empty string")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("cached event source must be a non-empty string")
    if actor_id is not None and not isinstance(actor_id, str):
        raise TypeError("cached event actor_id must be a string or null")
    time_s = _finite_number(value["time_s"], "time_s")
    confidence = _finite_number(value["confidence"], "confidence")
    raw_value = value["value"]
    event_value = None if raw_value is None else _finite_number(raw_value, "value")
    if time_s < 0:
        raise ValueError("cached event time must be non-negative")
    if not 0 <= confidence <= 1:
        raise ValueError("cached event confidence must be between zero and one")
    return SignalEvent(kind, time_s, confidence, actor_id, event_value, source)


def _validated_event_group(
    values: Sequence[object], *, duration_s: float
) -> tuple[SignalEvent, ...]:
    events = tuple(_event_from_json(value) for value in values)
    if any(event.time_s > duration_s for event in events):
        raise ValueError("cached event exceeds analysis duration")
    if any(left.time_s > right.time_s for left, right in pairwise(events)):
        raise ValueError("cached events must be monotonic")
    return events


def _finite_number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"cached event {field} must be numeric")
    number = float(value)
    if not isfinite(number):
        raise ValueError(f"cached event {field} must be finite")
    return number


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant is forbidden: {value}")


def _analysis_payload(
    result: AnalysisResult,
    *,
    analysis_revision: int,
    model_manifest: Mapping[str, object],
) -> dict[str, object]:
    return {
        "schema": _ANALYSIS_SCHEMA,
        "version": _ANALYSIS_VERSION,
        "complete": True,
        "job_id": result.job_id,
        "analysis_revision": analysis_revision,
        "signal_cache_key": result.signal_cache_key,
        "cache_hits": result.cache_hits,
        "models": {
            "person_detector": _analysis_person_detector_state(model_manifest)
        },
        "warnings": list(result.warnings),
        "participant_tracks": [
            _participant_track_payload(track) for track in result.participant_tracks
        ],
        "target_selection": asdict(result.target_selection),
        "rallies": [
            {
                "rally_id": rally.rally_id,
                "start": rally.interval.start,
                "end": rally.interval.end,
                "confidence": rally.confidence,
                "hit_times": list(rally.hit_times),
                "reasons": list(rally.reasons),
                "revision": _rally_revision(rally),
            }
            for rally in result.rallies
        ],
        "features": [
            {
                "rally_id": vector.rally_id,
                "duration_s": vector.duration_s,
                "values": dict(vector.values),
                "reliability": dict(vector.reliability),
            }
            for vector in result.features
        ],
        "scored": [
            {
                "rally_id": rally.rally_id,
                "duration_s": rally.duration_s,
                "score": rally.score,
                "source_start_s": rally.source_start_s,
                "type_tags": list(rally.type_tags),
                "reasons": list(rally.reasons),
                "confidence": rally.confidence,
                "warnings": list(rally.warnings),
                "percentiles": dict(rally.percentiles or {}),
            }
            for rally in result.scored
        ],
        "selection": {
            "selection_id": result.selection.selection_id,
            "rally_ids": list(result.selection.rally_ids),
            "total_duration_s": result.selection.total_duration_s,
            "total_score": result.selection.total_score,
            "type_diversity": result.selection.type_diversity,
            "reasons": list(result.selection.reasons),
        },
    }


def _analysis_person_detector_state(
    model_manifest: Mapping[str, object],
) -> dict[str, object]:
    raw = model_manifest.get("person_detector")
    if isinstance(raw, Mapping) and raw.get("provider") == "ultralytics":
        return {
            "provider": raw.get("provider"),
            "model": raw.get("model"),
            "device": raw.get("device"),
            "digest": raw.get("digest"),
            "available": True,
        }
    return {
        "provider": "motion_component",
        "model": "none",
        "device": "cpu",
        "digest": None,
        "available": False,
    }


def _analysis_report_payload(
    *,
    job: JobRecord,
    result: AnalysisResult,
    info: MediaInfo,
    source_hash: str,
    extraction_config: Mapping[str, object],
    model_manifest: Mapping[str, object],
    analysis_revision: int,
    artifacts: Mapping[str, str],
) -> dict[str, object]:
    reference = result.reference_evidence
    return {
        "schema": "badminton-highlight-report",
        "version": 3,
        "complete": True,
        "final": False,
        "job_id": job.job_id,
        "status": JobStatus.REVIEW_READY.value,
        "task": {
            "job_id": job.job_id,
            "analysis_revision": analysis_revision,
            "analysis_request_revision": job.analysis_request_revision,
            "render_request_revision": job.render_request_revision,
        },
        "source": {
            "identity": {"algorithm": "sha256", "digest": source_hash},
            "media": _public_media_payload(info),
        },
        "effective_config": {
            "analysis": _json_value(job.config),
            "signal_extraction": _json_value(extraction_config),
            "rally_thresholds": asdict(_rally_config(job.config)),
        },
        "models": _public_model_manifest(model_manifest),
        "selection_parameters": {
            "target_duration_s": job.target_duration_s,
            "weights": asdict(job.weights),
        },
        "selected_rally_count": len(result.selection.rally_ids),
        "metrics": _public_metrics(reference),
        "verification": {"final_highlight": None, "clips": []},
        "warnings": list(result.warnings),
        "reference_evidence": reference,
        "evidence_boundary": (
            "Reference coverage describes aligned reference time; it is not recall."
            if reference is not None
            else "No reference highlight was supplied; accuracy is not evaluated."
        ),
        "artifacts": dict(artifacts),
    }


def _public_media_payload(info: MediaInfo) -> dict[str, object]:
    return {
        "duration_s": info.duration_s,
        "width": info.width,
        "height": info.height,
        "frame_rate": info.frame_rate,
        "video_codec": info.video_codec,
        "pixel_format": info.pixel_format,
        "has_audio": info.has_audio,
        "audio_codec": info.audio_codec,
        "audio_sample_rate": info.audio_sample_rate,
        "audio_channels": info.audio_channels,
        "video_stream_count": info.video_stream_count,
        "audio_stream_count": info.audio_stream_count,
        "unexpected_stream_types": list(info.unexpected_stream_types),
    }


def _public_model_manifest(manifest: Mapping[str, object]) -> dict[str, object]:
    available: dict[str, object] = {}
    unavailable: list[str] = []
    for name, raw_identity in manifest.items():
        if raw_identity == "unavailable":
            unavailable.append(name)
            continue
        identity = _json_value(raw_identity)
        digest = None
        if isinstance(raw_identity, Mapping):
            raw_digest = raw_identity.get("digest")
            if isinstance(raw_digest, str) and raw_digest.strip():
                digest = raw_digest
        available[name] = {"identity": identity, "digest": digest}
    return {"available": available, "unavailable": sorted(unavailable)}


def _public_metrics(reference: Mapping[str, object] | None) -> dict[str, object]:
    coverage = reference.get("coverage") if reference is not None else None
    return {
        "accuracy": {
            "status": "not_evaluated",
            "recall": None,
            "boundary_median_abs_error_s": None,
            "boundary_p90_abs_error_s": None,
            "reason": "human rally truth was not provided",
        },
        "reference_coverage": {
            "status": "evaluated" if coverage is not None else "not_evaluated",
            "value": coverage,
            "definition": "fraction of reference-highlight time confidently aligned",
            "is_recall": False,
        },
    }


def _review_ranges(
    value: Sequence[TimeRange | Mapping[str, object]] | Mapping[str, object] | None,
) -> tuple[TimeRange, ...]:
    if isinstance(value, Mapping):
        value = value.get("selection_override", value.get("rallies"))  # type: ignore[assignment]
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or not value:
        raise ValueError("at least one complete reviewed rally is required")
    ranges: list[TimeRange] = []
    for item in value:
        if isinstance(item, TimeRange):
            ranges.append(item)
        elif isinstance(item, Mapping) and set(item) >= {"start", "end"}:
            ranges.append(TimeRange(float(item["start"]), float(item["end"])))
        else:
            raise ValueError("each reviewed rally requires start and end")
    return tuple(ranges)


def _validate_source_ordered_ranges(
    ranges: Sequence[TimeRange], duration_s: float
) -> None:
    if not isfinite(duration_s) or duration_s <= 0:
        raise ValueError("source duration must be finite and positive")
    if not ranges:
        raise ValueError("at least one complete reviewed rally is required")
    if any(interval.end > duration_s for interval in ranges):
        raise ValueError("reviewed rally exceeds source duration")
    for previous, current in pairwise(ranges):
        if current.start < previous.start:
            raise ValueError("reviewed rallies are not in source order")
        if current.start < previous.end:
            raise ValueError("reviewed rallies overlap in source time")


def _render_generation_id(
    job: JobRecord, source_identity: str, edl: EditDecisionList
) -> str:
    payload = {
        "source_sha256": source_identity,
        "target_duration_s": job.target_duration_s,
        "weights": asdict(job.weights),
        "segments": [
            {
                "segment_id": segment.segment_id,
                "start": segment.source_range.start,
                "end": segment.source_range.end,
            }
            for segment in edl.segments
        ],
    }
    content_identity = sha256(
        json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()[:32]
    return content_identity + uuid4().hex[:16]


def _generation_is_complete(
    workspace: JobWorkspace, artifacts: Mapping[str, str], generation_id: str
) -> bool:
    prefix = ("generations", generation_id)
    for name, relative in artifacts.items():
        is_generated = name in _GENERATED_NAMES or name.startswith("clip-")
        if not is_generated:
            if PurePosixPath(relative).parts[:1] == ("generations",):
                return False
            continue
        relative = artifacts[name]
        if PurePosixPath(relative).parts[:2] != prefix:
            return False
        try:
            _validate_real_artifact_file(workspace, relative)
        except ValueError:
            return False
    preserved = {
        name: relative
        for name, relative in artifacts.items()
        if name not in _GENERATED_NAMES and not name.startswith("clip-")
    }
    try:
        _validate_preserved_artifacts(workspace, preserved)
    except ValueError:
        return False
    generation = workspace.directory("generations") / generation_id
    return not generation.is_symlink() and generation.is_dir()


def _owned_generation_directory(workspace: JobWorkspace, relative: str) -> Path:
    parts = PurePosixPath(relative).parts
    if (
        len(parts) != 2
        or parts[0] != "generations"
        or re.fullmatch(r"[a-f0-9]{8,64}", parts[1]) is None
    ):
        raise ValueError(
            "generated ownership requires an immutable generation directory"
        )
    path = workspace.directory("generations") / parts[1]
    if path.is_symlink() or (path.exists() and not path.is_dir()):
        raise ValueError(
            "generated ownership requires an immutable generation directory"
        )
    return path


def _remove_owned_generation(workspace: JobWorkspace, path: Path) -> None:
    relative = path.relative_to(workspace.path).as_posix()
    owned = _owned_generation_directory(workspace, relative)
    if owned.exists():
        shutil.rmtree(owned)


def _partition_artifacts(
    workspace: JobWorkspace, artifacts: Mapping[str, str]
) -> tuple[dict[str, str], tuple[str, ...]]:
    generated: dict[str, str] = {}
    preserved: dict[str, str] = {}
    for name, relative in artifacts.items():
        is_generated_name = name in _GENERATED_NAMES or name.startswith("clip-")
        match = _GENERATION_RELATIVE.match(relative)
        if is_generated_name:
            if match is None:
                if name.startswith("clip-"):
                    raise ValueError(
                        "generated ownership requires an immutable generation path"
                    )
                # Analysis-time final-name artifacts are preserved until the first
                # immutable render but are replaced, never deleted as owned output.
                continue
            generated[name] = relative
            continue
        if PurePosixPath(relative).parts[:1] == ("generations",):
            raise ValueError("preserved artifact cannot use generated ownership path")
        preserved[name] = relative
    _validate_preserved_artifacts(workspace, preserved)
    active_generation = authoritative_generation_id(artifacts)
    if generated and (
        active_generation is None
        or not _generation_is_complete(workspace, artifacts, active_generation)
    ):
        raise ValueError("prior generated artifact mapping is structurally corrupt")
    stale = (
        (f"generations/{active_generation}",)
        if active_generation is not None
        else ()
    )
    return preserved, stale


def _validate_preserved_artifacts(
    workspace: JobWorkspace, artifacts: Mapping[str, str]
) -> None:
    paths: set[Path] = set()
    for relative in artifacts.values():
        if PurePosixPath(relative).parts[:1] == ("generations",):
            raise ValueError("preserved artifact cannot use generations namespace")
        try:
            resolved = _validate_real_artifact_file(workspace, relative)
        except ValueError as error:
            raise ValueError(
                "preserved artifact must use a real contained file path"
            ) from error
        if resolved in paths:
            raise ValueError("preserved artifact paths must be unique")
        paths.add(resolved)


def _validate_real_artifact_file(workspace: JobWorkspace, relative: str) -> Path:
    workspace.resolve_artifact(relative)
    lexical = workspace.path
    for part in PurePosixPath(relative).parts:
        lexical /= part
        if lexical.is_symlink():
            raise ValueError("artifact path contains a symlink component")
    if not lexical.is_file():
        raise ValueError("artifact must be an existing regular file")
    resolved = lexical.resolve(strict=True)
    if not resolved.is_relative_to(workspace.path):
        raise ValueError("artifact path escapes job workspace")
    return resolved


def _validate_generation_files(
    workspace: JobWorkspace,
    generated_files: Mapping[str, Path],
    final_artifacts: Mapping[str, str],
) -> None:
    for relative, path in generated_files.items():
        expected = workspace.resolve_artifact(relative)
        if path != expected or path.is_symlink() or not path.is_file():
            raise RuntimeError("prepared generation file is incomplete")
    _validate_preserved_artifacts(
        workspace,
        {
            name: relative
            for name, relative in final_artifacts.items()
            if name not in _GENERATED_NAMES and not name.startswith("clip-")
        },
    )


def _flush_generation_durable(
    workspace: JobWorkspace, generation: Path, files: Sequence[Path]
) -> None:
    """Flush immutable generation bytes and namespace entries before SQLite commit."""
    for path in files:
        with path.open("rb") as handle:
            os.fsync(handle.fileno())
    directories = [
        generation / "analysis",
        generation / "clips",
        generation / "exports",
        generation,
        workspace.directory("generations"),
    ]
    ancestor = workspace.path
    while True:
        directories.append(ancestor)
        if ancestor.parent == ancestor:
            break
        ancestor = ancestor.parent
    for directory in dict.fromkeys(directories):
        descriptor = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def _load_analysis_evidence(
    workspace: JobWorkspace, artifacts: Mapping[str, str]
) -> dict[str, object]:
    relative = artifacts.get("report")
    if relative is None:
        return {
            "warnings": [],
            "reference_evidence": None,
            "evidence_boundary": None,
            "task": None,
            "source": None,
            "effective_config": None,
            "models": None,
            "metrics": None,
        }
    path = workspace.resolve_artifact(relative)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise TypeError("analysis report must be a JSON object")
    warnings = payload.get("warnings")
    evidence = {
        "warnings": list(warnings) if isinstance(warnings, list) else [],
        "reference_evidence": payload.get("reference_evidence"),
        "evidence_boundary": payload.get("evidence_boundary"),
        "task": payload.get("task"),
        "source": payload.get("source"),
        "effective_config": payload.get("effective_config"),
        "models": payload.get("models"),
        "metrics": payload.get("metrics"),
    }
    _validate_public_json(evidence)
    return evidence


def _validate_public_json(value: object) -> None:
    if value is None or isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not isfinite(value):
            raise ValueError("public evidence contains a non-finite number")
        return
    if isinstance(value, str):
        if _public_string_contains_path(value):
            raise ValueError("public evidence contains a local absolute path")
        return
    if isinstance(value, Mapping):
        for key, nested in value.items():
            if not isinstance(key, str):
                raise TypeError("public evidence object keys must be strings")
            if _public_string_contains_path(key):
                raise ValueError("public evidence contains a local absolute path")
            _validate_public_json(nested)
        return
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for nested in value:
            _validate_public_json(nested)
        return
    raise ValueError("public evidence contains an unsupported value")


def _public_string_contains_path(value: str) -> bool:
    if "\x00" in value:
        return True
    without_uris = re.sub(r"[A-Za-z][A-Za-z0-9+.-]*://[^\s]*", "", value)
    if re.search(
        r"(?:(?<![A-Za-z0-9])[A-Za-z]:[\\/](?![\\/])|"
        r"\\\\[^\\\s]+\\[^\s]+)",
        without_uris,
    ):
        return True
    return re.search(
        r"(?:^|[\s=([{,:;'\"])(?://[^/\s]+/[^/\s]+(?:/[^/\s]+)*|"
        r"/(?:[^/\s]+/)*[^/\s]+)",
        without_uris,
    ) is not None


def _validate_staged_render(
    report: RenderReport,
    edl: EditDecisionList,
    expected_output: Path,
    clips_dir: Path,
    *,
    require_audio: bool,
    media_verifier: Callable[[Path, float, bool], VerificationResult],
) -> tuple[tuple[Path, ...], tuple[VerificationResult, ...]]:
    if not report.verification.ok:
        detail = "; ".join(report.verification.errors) or "unknown verification error"
        raise RuntimeError(f"render verification failed: {detail}")
    if (
        not isfinite(report.actual_duration_s)
        or not isfinite(report.verification.actual_duration_s)
        or abs(report.actual_duration_s - report.verification.actual_duration_s) > 1e-9
    ):
        raise RuntimeError("render report duration is inconsistent with verification")
    try:
        actual_output = report.output.resolve(strict=True)
        contained_output = expected_output.resolve(strict=True)
    except OSError as error:
        raise RuntimeError(
            "render output artifact is missing or outside exports"
        ) from error
    if (
        actual_output != contained_output
        or expected_output.is_symlink()
        or not expected_output.is_file()
    ):
        raise RuntimeError("render output artifact is missing or outside exports")
    if len(report.clips) != len(edl.segments):
        raise RuntimeError(
            f"render clip count mismatch: expected {len(edl.segments)}, got {len(report.clips)}"
        )
    clips_root = clips_dir.resolve(strict=True)
    rendered: list[Path] = []
    verifications: list[VerificationResult] = []
    identities: set[Path] = set()
    for index, (segment, clip) in enumerate(
        zip(edl.segments, report.clips, strict=True), start=1
    ):
        expected_name = f"{index:03d}-{segment.segment_id}.mp4"
        if clip.name != expected_name:
            raise RuntimeError("render clip identity does not match EDL segment")
        try:
            resolved = clip.resolve(strict=True)
        except OSError as error:
            raise RuntimeError(
                "render clip artifact is missing or outside clips"
            ) from error
        if (
            not clip.is_file()
            or clip.is_symlink()
            or not resolved.is_relative_to(clips_root)
            or resolved == actual_output
            or resolved in identities
        ):
            raise RuntimeError(
                "render clip artifact is duplicated, missing, or outside clips"
            )
        identities.add(resolved)
        verification = media_verifier(
            clip, segment.source_range.duration, require_audio
        )
        if not verification.ok:
            detail = "; ".join(verification.errors) or "unknown verification error"
            raise RuntimeError(
                f"render clip {clip.name} verification failed: {detail}"
            )
        rendered.append(clip)
        verifications.append(verification)
    staged_media = {
        candidate.resolve(strict=True)
        for candidate in clips_dir.rglob("*")
        if candidate.is_file()
        and not candidate.is_symlink()
        and candidate.suffix.lower() == ".mp4"
    }
    if staged_media != identities:
        raise RuntimeError("render clips directory contains an unreported extra clip")
    return tuple(rendered), tuple(verifications)


def _final_render_payloads(
    *,
    job: JobRecord,
    generation_id: str,
    source_identity: str,
    edl: EditDecisionList,
    report: RenderReport,
    clip_relatives: Sequence[str],
    artifacts: Mapping[str, str],
    analysis_evidence: Mapping[str, object],
    clip_verifications: Sequence[VerificationResult],
) -> dict[str, dict[str, object]]:
    weights = asdict(job.weights)
    boundaries = [
        {
            "segment_id": segment.segment_id,
            "start": segment.source_range.start,
            "end": segment.source_range.end,
        }
        for segment in edl.segments
    ]
    clip_index = [
        {
            "segment_id": segment.segment_id,
            "artifact_key": f"clip-{index:04d}",
            "path": relative,
        }
        for index, (segment, relative) in enumerate(
            zip(edl.segments, clip_relatives, strict=True), start=1
        )
    ]
    prefix = f"generations/{generation_id}"
    selection = {
        "schema": "badminton-highlight-selection",
        "version": 2,
        "complete": True,
        "final": True,
        "selection_method": "manual_review",
        "generation_id": generation_id,
        "target_duration_s": job.target_duration_s,
        "weights": weights,
        "total_selected_duration_s": edl.expected_duration_s,
        "segments": [
            {**boundary, "duration_s": segment.source_range.duration}
            for boundary, segment in zip(boundaries, edl.segments, strict=True)
        ],
    }
    edl_payload = {
        "schema": "badminton-highlight-edl",
        "version": 2,
        "complete": True,
        "final": True,
        "generation_id": generation_id,
        "source_identity": {"algorithm": "sha256", "digest": source_identity},
        "interval_semantics": "half-open [start, end)",
        "expected_duration_s": edl.expected_duration_s,
        "output": {
            "artifact_key": "highlight",
            "path": f"{prefix}/exports/highlight.mp4",
        },
        "segments": [
            {
                **boundary,
                "duration_s": segment.source_range.duration,
                "clip": clip,
            }
            for boundary, segment, clip in zip(
                boundaries, edl.segments, clip_index, strict=True
            )
        ],
    }
    verification = {
        "ok": report.verification.ok,
        "has_audio": report.verification.has_audio,
        "errors": list(report.verification.errors),
    }
    render_payload = {
        "schema": "badminton-highlight-render",
        "version": 2,
        "complete": True,
        "final": True,
        "generation_id": generation_id,
        "selection": {
            "artifact_key": "selection",
            "path": f"{prefix}/analysis/selection.json",
        },
        "edl": {"artifact_key": "edl", "path": f"{prefix}/analysis/edl.json"},
        "expected_duration_s": edl.expected_duration_s,
        "actual_duration_s": report.actual_duration_s,
        "verification": verification,
        "highlight": {
            "artifact_key": "highlight",
            "path": f"{prefix}/exports/highlight.mp4",
        },
        "clips": clip_index,
    }
    report_payload = {
        "schema": "badminton-highlight-report",
        "version": 3,
        "complete": True,
        "final": True,
        "job_id": job.job_id,
        "status": JobStatus.SUCCEEDED.value,
        "generation_id": generation_id,
        "task": {
            **(
                dict(analysis_evidence["task"])
                if isinstance(analysis_evidence.get("task"), Mapping)
                else {
                    "job_id": job.job_id,
                    "analysis_revision": job.analysis_revision,
                    "analysis_request_revision": job.analysis_request_revision,
                }
            ),
            "render_request_revision": job.render_request_revision,
        },
        "source": (
            analysis_evidence["source"]
            if analysis_evidence.get("source") is not None
            else {
                "identity": {"algorithm": "sha256", "digest": source_identity},
                "media": None,
            }
        ),
        "effective_config": (
            analysis_evidence["effective_config"]
            if analysis_evidence.get("effective_config") is not None
            else {
                "analysis": _json_value(job.config),
                "signal_extraction": _json_value(_signal_extraction_config(job.config)),
                "rally_thresholds": asdict(_rally_config(job.config)),
            }
        ),
        "models": (
            analysis_evidence["models"]
            if analysis_evidence.get("models") is not None
            else {"available": {}, "unavailable": []}
        ),
        "target_duration_s": job.target_duration_s,
        "weights": weights,
        "manual_review_boundaries": boundaries,
        "expected_duration_s": edl.expected_duration_s,
        "actual_duration_s": report.actual_duration_s,
        "verification": verification,
        "clip_verification": [
            {
                "artifact_key": f"clip-{index:04d}",
                "segment_id": segment.segment_id,
                "expected_duration_s": segment.source_range.duration,
                "ok": checked.ok,
                "has_audio": checked.has_audio,
                "errors": list(checked.errors),
            }
            for index, (segment, checked) in enumerate(
                zip(edl.segments, clip_verifications, strict=True), start=1
            )
        ],
        "metrics": (
            analysis_evidence["metrics"]
            if analysis_evidence.get("metrics") is not None
            else _public_metrics(
                analysis_evidence["reference_evidence"]
                if isinstance(analysis_evidence.get("reference_evidence"), Mapping)
                else None
            )
        ),
        "warnings": analysis_evidence["warnings"],
        "reference_evidence": analysis_evidence["reference_evidence"],
        "evidence_boundary": analysis_evidence["evidence_boundary"],
        "artifacts": dict(artifacts),
    }
    _validate_public_json(report_payload)
    return {
        "selection.json": selection,
        "edl.json": edl_payload,
        "report.json": report_payload,
        "render.json": render_payload,
    }


def _atomic_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(
                payload, handle, sort_keys=True, separators=(",", ":"), allow_nan=False
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        try:
            directory_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except OSError:
            # Directory fsync is not supported by every target filesystem.
            pass
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _atomic_json_lines(path: Path, rows: Sequence[object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            for row in rows:
                handle.write(
                    json.dumps(
                        row, sort_keys=True, separators=(",", ":"), allow_nan=False
                    )
                    + "\n"
                )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def sanitize_error(error: Exception | str | None) -> str | None:
    """Return a short single-line error safe for persistence and API output."""
    if error is None:
        return None
    kind = type(error).__name__ if isinstance(error, Exception) else "Error"
    text = str(error).strip()
    lowered = text.lower()
    unsafe = (
        not text
        or "\n" in text
        or "\r" in text
        or "traceback" in lowered
        or "/" in text
        or "\\" in text
    )
    return f"{kind}: operation failed" if unsafe else text[:300]
