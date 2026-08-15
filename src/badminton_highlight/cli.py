"""Machine-readable command-line entry points for the V1 editor."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

import uvicorn

from badminton_highlight.api.app import create_app
from badminton_highlight.domain import JobStatus, ScoreWeights, TimeRange
from badminton_highlight.edl import ReferenceEdlResult, recover_reference_edl
from badminton_highlight.evaluation import (
    evaluate_rallies,
    retained_idle_ratio,
    top_k_acceptance_rate,
)
from badminton_highlight.media import MediaError, probe_media
from badminton_highlight.pipeline import AnalysisPipeline, PipelineConflict
from badminton_highlight.signals import (
    extract_audio_events,
    extract_motion_events,
    fuse_hit_candidates,
)
from badminton_highlight.storage import JobRepository, JobWorkspace

_SCORE_FIELDS = {
    "multishot",
    "smash",
    "movement",
    "shuttle_speed",
    "transition",
    "placement",
}


def _probe_command(path: Path) -> int:
    try:
        info = probe_media(path)
    except MediaError as error:
        print(str(error), file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "path": str(info.path),
                "duration_s": info.duration_s,
                "width": info.width,
                "height": info.height,
                "frame_rate": info.frame_rate,
                "video_codec": info.video_codec,
                "has_audio": info.has_audio,
                "audio_sample_rate": info.audio_sample_rate,
                "audio_channels": info.audio_channels,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


def _range_payload(interval: TimeRange) -> dict[str, float]:
    return {"start_s": interval.start, "end_s": interval.end}


def _reference_edl_payload(result: ReferenceEdlResult) -> dict[str, object]:
    return {
        "source": str(result.source),
        "highlight": str(result.highlight),
        "coverage": result.coverage,
        "matches": [
            {
                "segment_id": match.segment_id,
                "source": _range_payload(match.source_range),
                "highlight": _range_payload(match.highlight_range),
                "confidence": match.confidence,
            }
            for match in result.matches
        ],
        "unmatched": [_range_payload(interval) for interval in result.unmatched],
    }


def _recover_edl_command(source: Path, highlight: Path, output: Path) -> int:
    try:
        result = recover_reference_edl(source, highlight, output.parent / ".recovery-work")
        payload = _reference_edl_payload(result)
        serialized = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(serialized, encoding="utf-8")
    except (MediaError, OSError, ValueError) as error:
        print(f"recover-edl failed: {error}", file=sys.stderr)
        return 2
    print(serialized, end="")
    return 0


def _parse_roi(value: str) -> tuple[int, int, int, int]:
    try:
        parts = tuple(int(part.strip()) for part in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("ROI must be x,y,width,height integers") from error
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("ROI must contain x,y,width,height")
    return parts


def _signal_payload(event: object) -> dict[str, object]:
    from badminton_highlight.domain import SignalEvent

    if not isinstance(event, SignalEvent):
        raise TypeError("expected SignalEvent")
    payload: dict[str, object] = {
        "kind": event.kind,
        "time_s": event.time_s,
        "confidence": event.confidence,
        "source": event.source,
    }
    if event.actor_id is not None:
        payload["actor_id"] = event.actor_id
    if event.value is not None:
        payload["value"] = event.value
    return payload


def _extract_signals_command(
    path: Path, start_s: float, end_s: float | None, roi: tuple[int, int, int, int]
) -> int:
    try:
        info = probe_media(path)
        actual_end = info.duration_s if end_s is None else end_s
        motion = extract_motion_events(path, start_s, actual_end, roi)
        audio = extract_audio_events(path, start_s, actual_end)
        hits = fuse_hit_candidates(motion, audio, ())
    except (MediaError, OSError, ValueError) as error:
        print(f"extract-signals failed: {error}", file=sys.stderr)
        return 2
    all_events = sorted((*motion, *audio, *hits), key=lambda event: event.time_s)
    payload = {
        "path": str(path),
        "window": {"start_s": start_s, "end_s": actual_end},
        "roi": {"x": roi[0], "y": roi[1], "width": roi[2], "height": roi[3]},
        "motion_events": [_signal_payload(event) for event in motion],
        "audio_events": [_signal_payload(event) for event in audio],
        "hit_events": [_signal_payload(event) for event in hits],
        "events": [_signal_payload(event) for event in all_events],
        "counts": {"motion": len(motion), "audio": len(audio), "hits": len(hits)},
        "warnings": ["pose: disabled", "shuttle: disabled"],
    }
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    return 0


def _load_time_ranges(path: Path) -> tuple[TimeRange, ...]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = payload.get("rallies", payload.get("ranges"))
    if not isinstance(payload, list):
        raise TypeError("JSON must contain a rallies or ranges array")
    ranges: list[TimeRange] = []
    for item in payload:
        if not isinstance(item, dict):
            raise TypeError("each time range must be an object")
        start = item.get("start", item.get("start_s"))
        end = item.get("end", item.get("end_s"))
        if start is None or end is None:
            raise ValueError("each time range requires start/end or start_s/end_s")
        ranges.append(TimeRange(float(start), float(end)))
    return tuple(ranges)


def _evaluate_command(
    predictions_path: Path,
    truth_path: Path | None,
    iou_threshold: float,
    retained_path: Path | None,
    idle_truth_path: Path | None,
    acceptance_path: Path | None,
) -> int:
    try:
        predictions = _load_time_ranges(predictions_path)
        if truth_path is None:
            rally_metrics: dict[str, object] = {
                "status": "not_evaluated",
                "reason": "human rally truth was not provided",
                "recall": None,
                "boundary_median_abs_error_s": None,
                "boundary_p90_abs_error_s": None,
            }
        else:
            rally_metrics = asdict(
                evaluate_rallies(_load_time_ranges(truth_path), predictions, iou_threshold)
            )
        idle_ratio = None
        if retained_path is not None and idle_truth_path is not None:
            idle_ratio = retained_idle_ratio(
                _load_time_ranges(retained_path), _load_time_ranges(idle_truth_path)
            )
        acceptance_rate = None
        label_count = 0
        if acceptance_path is not None:
            acceptance_payload = json.loads(acceptance_path.read_text(encoding="utf-8"))
            if not isinstance(acceptance_payload, dict) or not isinstance(
                acceptance_payload.get("accepted"), list
            ):
                raise TypeError("acceptance JSON must contain an accepted array")
            labels = tuple(acceptance_payload["accepted"])
            if not all(isinstance(label, bool) for label in labels):
                raise TypeError("acceptance labels must be booleans")
            label_count = min(10, len(labels))
            acceptance_rate = top_k_acceptance_rate(labels, k=10)
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        print(f"evaluate failed: {error}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "rally_metrics": rally_metrics,
                "retained_idle_ratio": {
                    "status": "evaluated" if idle_ratio is not None else "not_evaluated",
                    "value": idle_ratio,
                },
                "top_10_acceptance_rate": {
                    "status": (
                        "evaluated" if acceptance_rate is not None else "not_evaluated"
                    ),
                    "value": acceptance_rate,
                    "labeled_count": label_count,
                },
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


def _storage_paths(storage_root: Path, database: Path | None) -> tuple[Path, Path]:
    root = storage_root.expanduser().resolve()
    return root / "jobs", (database or root / "jobs.sqlite3").expanduser().resolve()


def _json_mapping(value: str, label: str) -> dict[str, object]:
    payload = json.loads(value)
    if not isinstance(payload, dict):
        raise TypeError(f"{label} must be a JSON object")
    return payload


def _score_weights(value: str) -> ScoreWeights:
    payload = _json_mapping(value, "weights")
    unknown = set(payload) - _SCORE_FIELDS
    if unknown:
        raise ValueError(f"unknown weight fields: {', '.join(sorted(unknown))}")
    return ScoreWeights(**{key: float(item) for key, item in payload.items()})


def _rally_payload(interval: TimeRange) -> dict[str, float]:
    return {"start": interval.start, "end": interval.end}


def _analysis_command(
    source: Path | None,
    job_id: str | None,
    target_seconds: float | None,
    weights_json: str,
    config_json: str,
    storage_root: Path,
    database: Path | None,
) -> int:
    repository: JobRepository | None = None
    try:
        workspace_root, database_path = _storage_paths(storage_root, database)
        repository = JobRepository(database_path)
        if job_id is None:
            if source is None or target_seconds is None:
                raise ValueError("new analysis requires source and --target-seconds")
            source_path = source.expanduser().resolve(strict=True)
            probe_media(source_path)
            weights = _score_weights(weights_json)
            config = _json_mapping(config_json, "config")
            assigned_id = uuid4().hex
            workspace = JobWorkspace.create(workspace_root, assigned_id)
            durable_source = workspace.directory("source") / source_path.name
            shutil.copy2(source_path, durable_source)
            job = repository.create(
                durable_source,
                target_seconds,
                weights,
                config,
                job_id=assigned_id,
            )
        else:
            if source is not None or target_seconds is not None:
                raise ValueError("--job-id cannot be combined with source or --target-seconds")
            job = repository.get(job_id)
        pipeline = AnalysisPipeline(repository, workspace_root)
        result = pipeline.analyze(job.job_id)
        completed = repository.get(job.job_id)
        if completed.status != JobStatus.REVIEW_READY:
            raise RuntimeError(f"analysis ended in unexpected status {completed.status.value}")
        payload = {
            "job_id": result.job_id,
            "status": completed.status.value,
            "storage_root": str(storage_root.expanduser().resolve()),
            "database": str(database_path),
            "artifacts": repository.list_artifacts(job.job_id),
            "warnings": list(result.warnings),
            "cache_hits": result.cache_hits,
            "rallies": [
                {
                    "rally_id": rally.rally_id,
                    **_rally_payload(rally.interval),
                    "confidence": rally.confidence,
                    "reasons": list(rally.reasons),
                }
                for rally in result.rallies
            ],
            "selection": {
                "selection_id": result.selection.selection_id,
                "rally_ids": list(result.selection.rally_ids),
                "total_duration_s": result.selection.total_duration_s,
                "reasons": list(result.selection.reasons),
            },
        }
    except (
        KeyError,
        MediaError,
        OSError,
        PipelineConflict,
        RuntimeError,
        TypeError,
        ValueError,
        json.JSONDecodeError,
    ) as error:
        print(f"analyze failed: {error}", file=sys.stderr)
        return 2
    finally:
        if repository is not None:
            repository.close()
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    return 0


def _selected_analysis_ranges(
    repository: JobRepository, workspace_root: Path, job_id: str
) -> tuple[TimeRange, ...]:
    workspace = JobWorkspace.create(workspace_root, job_id)
    analysis_path = workspace.resolve_artifact(repository.get_artifact(job_id, "analysis"))
    payload = json.loads(analysis_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError("analysis artifact must be a JSON object")
    selection = payload.get("selection")
    rallies = payload.get("rallies")
    if not isinstance(selection, dict) or not isinstance(rallies, list):
        raise TypeError("analysis artifact has no selection")
    rally_ids = selection.get("rally_ids")
    if not isinstance(rally_ids, list) or not rally_ids:
        raise ValueError("analysis selection contains no rallies")
    by_id = {
        rally.get("rally_id"): rally
        for rally in rallies
        if isinstance(rally, dict) and isinstance(rally.get("rally_id"), str)
    }
    chosen = [by_id.get(rally_id) for rally_id in rally_ids]
    if any(item is None for item in chosen):
        raise ValueError("analysis selection references an unknown rally")
    return tuple(
        TimeRange(float(item["start"]), float(item["end"]))
        for item in chosen
        if item is not None
    )


def _render_command(
    job_id: str,
    review: Path | None,
    storage_root: Path,
    database: Path | None,
) -> int:
    workspace_root, database_path = _storage_paths(storage_root, database)
    repository = JobRepository(database_path)
    try:
        job = repository.get(job_id)
        if job.status != JobStatus.REVIEW_READY:
            raise PipelineConflict("render requires a review_ready job")
        ranges = (
            _load_time_ranges(review)
            if review is not None
            else _selected_analysis_ranges(repository, workspace_root, job_id)
        )
        repository.update_review(
            job_id, {"rallies": [_rally_payload(interval) for interval in ranges]}
        )
        pipeline = AnalysisPipeline(repository, workspace_root)
        report = pipeline.render(job_id, ranges)
        artifact = JobWorkspace.create(workspace_root, job_id).resolve_artifact(
            repository.get_artifact(job_id, "highlight")
        )
        payload = {
            "job_id": job_id,
            "status": repository.get(job_id).status.value,
            "artifact": str(artifact),
            "actual_duration_s": report.actual_duration_s,
            "verification": {
                "ok": report.verification.ok,
                "has_audio": report.verification.has_audio,
                "errors": list(report.verification.errors),
            },
            "artifacts": repository.list_artifacts(job_id),
        }
    except (
        KeyError,
        MediaError,
        OSError,
        PipelineConflict,
        RuntimeError,
        TypeError,
        ValueError,
        json.JSONDecodeError,
    ) as error:
        print(f"render failed: {error}", file=sys.stderr)
        return 2
    finally:
        repository.close()
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    return 0


def _serve_command(
    storage_root: Path,
    database: Path | None,
    host: str,
    port: int,
    reload: bool,
) -> int:
    workspace_root, database_path = _storage_paths(storage_root, database)
    repository = JobRepository(database_path)
    app = create_app(repository=repository, workspace_root=workspace_root)
    uvicorn.run(app, host=host, port=port, reload=reload)
    return 0


def _add_storage_arguments(parser: argparse.ArgumentParser) -> None:
    default_root = Path(os.environ.get("BADMINTON_STORAGE_ROOT", "storage"))
    default_database = os.environ.get("BADMINTON_DATABASE")
    parser.add_argument("--storage-root", type=Path, default=default_root)
    parser.add_argument(
        "--database", type=Path, default=Path(default_database) if default_database else None
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="badminton-highlight")
    subcommands = parser.add_subparsers(dest="command", required=True)
    probe_parser = subcommands.add_parser("probe", help="emit FFprobe media metadata as JSON")
    probe_parser.add_argument("path", type=Path)
    recover_parser = subcommands.add_parser(
        "recover-edl", help="recover a monotonic pure-cut reference EDL as JSON"
    )
    recover_parser.add_argument("--source", type=Path, required=True)
    recover_parser.add_argument("--highlight", type=Path, required=True)
    recover_parser.add_argument("--output", type=Path, required=True)
    signals_parser = subcommands.add_parser(
        "extract-signals",
        help="extract local person-action/audio candidates and vision-gated hits",
    )
    signals_parser.add_argument("path", type=Path)
    signals_parser.add_argument("--start", type=float, default=0.0)
    signals_parser.add_argument("--end", type=float)
    signals_parser.add_argument("--roi", type=_parse_roi, required=True)
    evaluate_parser = subcommands.add_parser(
        "evaluate", help="evaluate predicted TimeRanges against optional human truth"
    )
    evaluate_parser.add_argument("--predictions", type=Path, required=True)
    evaluate_parser.add_argument("--truth", type=Path)
    evaluate_parser.add_argument("--iou-threshold", type=float, default=0.5)
    evaluate_parser.add_argument("--retained", type=Path)
    evaluate_parser.add_argument("--idle-truth", type=Path)
    evaluate_parser.add_argument("--acceptance-labels", type=Path)
    analyze_parser = subcommands.add_parser(
        "analyze", help="create a durable local job and run the real analysis pipeline"
    )
    analyze_parser.add_argument("source", type=Path, nargs="?")
    analyze_parser.add_argument("--job-id")
    analyze_parser.add_argument("--target-seconds", type=float)
    analyze_parser.add_argument("--weights", default="{}")
    analyze_parser.add_argument("--config", default="{}")
    _add_storage_arguments(analyze_parser)
    render_parser = subcommands.add_parser(
        "render", help="render a review_ready job from review JSON or its analysis selection"
    )
    render_parser.add_argument("--job-id", required=True)
    render_parser.add_argument("--review", type=Path)
    _add_storage_arguments(render_parser)
    serve_parser = subcommands.add_parser("serve", help="start the local FastAPI service")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.add_argument("--reload", action="store_true")
    _add_storage_arguments(serve_parser)
    arguments = parser.parse_args(argv)
    if arguments.command == "probe":
        return _probe_command(arguments.path)
    if arguments.command == "recover-edl":
        return _recover_edl_command(arguments.source, arguments.highlight, arguments.output)
    if arguments.command == "extract-signals":
        return _extract_signals_command(
            arguments.path, arguments.start, arguments.end, arguments.roi
        )
    if arguments.command == "evaluate":
        return _evaluate_command(
            arguments.predictions,
            arguments.truth,
            arguments.iou_threshold,
            arguments.retained,
            arguments.idle_truth,
            arguments.acceptance_labels,
        )
    if arguments.command == "analyze":
        return _analysis_command(
            arguments.source,
            arguments.job_id,
            arguments.target_seconds,
            arguments.weights,
            arguments.config,
            arguments.storage_root,
            arguments.database,
        )
    if arguments.command == "render":
        return _render_command(
            arguments.job_id,
            arguments.review,
            arguments.storage_root,
            arguments.database,
        )
    if arguments.command == "serve":
        return _serve_command(
            arguments.storage_root,
            arguments.database,
            arguments.host,
            arguments.port,
            arguments.reload,
        )
    parser.error(f"unknown command: {arguments.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
