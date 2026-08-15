from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from badminton_highlight.api.app import create_app
from badminton_highlight.cli import main
from badminton_highlight.domain import JobStatus, ScoreWeights
from badminton_highlight.media import probe_media
from badminton_highlight.storage import JobRepository, JobWorkspace


def test_analyze_cli_copies_source_into_durable_workspace_and_stops_for_review(
    source_video: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    storage = tmp_path / "storage"

    exit_code = main(
        [
            "analyze",
            str(source_video),
            "--target-seconds",
            "1",
            "--weights",
            '{"multishot": 1}',
            "--config",
            '{"roi": [0, 0, 320, 180]}',
            "--storage-root",
            str(storage),
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    repository = JobRepository(storage / "jobs.sqlite3")
    job = repository.get(payload["job_id"])

    assert exit_code == 0
    assert payload["status"] == "review_ready"
    assert payload["warnings"] == [
        "person detection uses motion-component fallback",
        "pose model unavailable",
        "shuttle model unavailable",
    ]
    assert set(payload) >= {"artifacts", "rallies", "selection"}
    assert payload["artifacts"] == {
        "analysis": "analysis/revisions/0000000001/result.json",
        "rallies": "analysis/revisions/0000000001/rallies.json",
        "features": "analysis/revisions/0000000001/features.jsonl",
        "selection": "analysis/revisions/0000000001/selection.json",
        "edl": "analysis/revisions/0000000001/edl.json",
        "report": "analysis/revisions/0000000001/report.json",
    }
    assert job.status == JobStatus.REVIEW_READY
    assert job.target_duration_s == 1
    assert Path(job.source_path).is_relative_to(storage / "jobs" / job.job_id / "source")
    assert Path(job.source_path).read_bytes() == source_video.read_bytes()
    assert Path(job.source_path).resolve() != source_video.resolve()


def test_analyze_cli_resumes_existing_failed_job_and_reuses_signal_cache(
    source_video: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    storage = tmp_path / "storage"
    first_exit = main(
        [
            "analyze",
            str(source_video),
            "--target-seconds",
            "1",
            "--weights",
            '{"multishot": 1}',
            "--config",
            '{"roi": [0, 0, 320, 180]}',
            "--storage-root",
            str(storage),
        ]
    )
    first = json.loads(capsys.readouterr().out)
    repository = JobRepository(storage / "jobs.sqlite3")
    repository.update_status(first["job_id"], JobStatus.FAILED, error="render failed")
    repository.close()

    resumed_exit = main(
        [
            "analyze",
            "--job-id",
            first["job_id"],
            "--storage-root",
            str(storage),
        ]
    )
    resumed = json.loads(capsys.readouterr().out)

    assert first_exit == 0
    assert resumed_exit == 0
    assert resumed["job_id"] == first["job_id"]
    assert resumed["status"] == "review_ready"
    assert resumed["cache_hits"] == 1


def test_render_cli_uses_persisted_analysis_selection_and_pipeline_verification(
    source_video: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    storage = tmp_path / "storage"
    repository = JobRepository(storage / "jobs.sqlite3")
    job = repository.create(source_video, 0.6, ScoreWeights(multishot=1))
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)
    workspace = JobWorkspace.create(storage / "jobs", job.job_id)
    analysis = workspace.directory("analysis") / "result.json"
    analysis.write_text(
        json.dumps(
            {
                "rallies": [
                    {"rally_id": "rally-0001", "start": 0.2, "end": 0.8},
                    {"rally_id": "rally-0002", "start": 1.2, "end": 2.0},
                ],
                "selection": {"rally_ids": ["rally-0001"]},
            }
        ),
        encoding="utf-8",
    )
    repository.register_artifact(job.job_id, "analysis", "analysis/result.json")
    repository.close()

    exit_code = main(
        [
            "render",
            "--job-id",
            job.job_id,
            "--storage-root",
            str(storage),
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    reopened = JobRepository(storage / "jobs.sqlite3")
    output = Path(payload["artifact"])

    assert exit_code == 0
    assert payload["status"] == "succeeded"
    assert payload["verification"]["ok"] is True
    assert output.is_file()
    assert probe_media(output).duration_s == pytest.approx(0.6, abs=0.15)
    assert reopened.get(job.job_id).status == JobStatus.SUCCEEDED
    assert reopened.get_review(job.job_id) == {"rallies": [{"start": 0.2, "end": 0.8}]}


def test_render_cli_refuses_a_job_that_is_not_review_ready(
    source_video: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    storage = tmp_path / "storage"
    repository = JobRepository(storage / "jobs.sqlite3")
    job = repository.create(source_video, 1, ScoreWeights(multishot=1))
    repository.close()
    review = tmp_path / "review.json"
    review.write_text(json.dumps({"rallies": [{"start": 0.2, "end": 0.8}]}), encoding="utf-8")

    exit_code = main(
        [
            "render",
            "--job-id",
            job.job_id,
            "--review",
            str(review),
            "--storage-root",
            str(storage),
        ]
    )

    assert exit_code == 2
    assert "review_ready" in capsys.readouterr().err


def test_api_health_is_available_at_documented_api_path(tmp_path: Path) -> None:
    root = tmp_path / "jobs"
    repository = JobRepository(tmp_path / "jobs.sqlite3")

    with TestClient(create_app(repository=repository, workspace_root=root)) as client:
        response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
