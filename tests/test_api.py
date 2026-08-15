from __future__ import annotations

import json
import sqlite3
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from time import monotonic, sleep

import pytest
from fastapi.testclient import TestClient

from badminton_highlight.api.app import create_app
from badminton_highlight.api.jobs import JobManager
from badminton_highlight.domain import JobStatus, ScoreWeights
from badminton_highlight.media import MediaError, MediaInfo
from badminton_highlight.pipeline import AnalysisPipeline, PipelineConflict
from badminton_highlight.storage import JobRepository, JobWorkspace


def real_yolo_config(**config: object) -> dict[str, object]:
    return {
        **config,
        "person_detector": {
            "provider": "ultralytics",
            "model": "yolo11n.pt",
            "device": "cpu",
        },
    }


def fake_probe(path: Path) -> MediaInfo:
    if path.read_bytes().startswith(b"invalid"):
        raise MediaError("invalid uploaded bytes")
    return MediaInfo(path, 10.0, 320, 180, 30.0, "h264", True, 48_000, 1)


@pytest.fixture
def api_context(tmp_path: Path) -> tuple[TestClient, JobRepository, Path]:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    workspace_root = tmp_path / "workspaces"
    app = create_app(
        repository=repository,
        workspace_root=workspace_root,
        media_probe=fake_probe,
        max_upload_bytes=1024,
    )
    with TestClient(app) as client:
        yield client, repository, workspace_root


def create_job(client: TestClient, *, filename: str = "match.mp4", body: bytes = b"video") -> str:
    response = client.post(
        "/api/jobs",
        files={"source": (filename, body, "video/mp4")},
        data={
            "target_minutes": "1.5",
            "weights": json.dumps({"smash": 1}),
        },
    )
    assert response.status_code == 201, response.text
    return str(response.json()["job_id"])


def test_health_and_multipart_upload_create_safe_job_workspace(
    api_context: tuple[TestClient, JobRepository, Path],
) -> None:
    client, repository, workspace_root = api_context

    assert client.get("/health").json() == {"status": "ok"}
    job_id = create_job(client, filename="../../court final.mp4")

    response = client.get(f"/api/jobs/{job_id}")
    payload = response.json()
    stored = repository.get(job_id)
    assert response.status_code == 200
    assert payload["target_duration_s"] == pytest.approx(90.0)
    assert "source_path" not in payload
    assert "/Users/" not in response.text
    assert Path(stored.source_path).parent == JobWorkspace.create(
        workspace_root, job_id
    ).directory("source")
    assert Path(stored.source_path).name == "court_final.mp4"
    assert Path(stored.source_path).read_bytes() == b"video"


def test_upload_accepts_optional_reference_and_registers_it(
    api_context: tuple[TestClient, JobRepository, Path],
) -> None:
    client, repository, _ = api_context

    response = client.post(
        "/api/jobs",
        files={
            "source": ("source.mp4", b"source", "video/mp4"),
            "reference": ("reference.mov", b"reference", "video/quicktime"),
        },
        data={"target_minutes": "1"},
    )

    assert response.status_code == 201
    assert repository.get_artifact(response.json()["job_id"], "reference") == (
        "source/reference.mov"
    )


@pytest.mark.parametrize(
    "config",
    [
        {"mode": "target_player"},
        {"mode": "target_player", "target_point": {"x": 1.1, "y": 0.5, "time_s": 1}},
        {"mode": "target_player", "target_point": {"x": 0.5, "y": 0.5, "time_s": 11}},
        {"mode": "invalid"},
        {"roi": [0, 0, 321, 180]},
        {"target_actor_id": "motion-track-0"},
    ],
    ids=["missing-point", "point-x", "point-time", "mode", "roi", "actor-id"],
)
def test_create_validates_mode_roi_and_target_point_against_media(
    api_context: tuple[TestClient, JobRepository, Path], config: dict[str, object]
) -> None:
    client, repository, _ = api_context

    response = client.post(
        "/api/jobs",
        files={"source": ("match.mp4", b"video", "video/mp4")},
        data={"target_minutes": "1", "config": json.dumps(config)},
    )

    assert response.status_code == 400
    assert repository.list() == ()
    assert "target_actor_id" not in response.text
    assert "/Users/" not in response.text


def test_create_persists_valid_target_point_and_serves_safe_source_preview(
    api_context: tuple[TestClient, JobRepository, Path],
) -> None:
    client, repository, _ = api_context
    point = {"x": 0.25, "y": 0.75, "time_s": 4.5}

    response = client.post(
        "/api/jobs",
        files={"source": ("court.mp4", b"video", "video/mp4")},
        data={
            "target_minutes": "1",
            "config": json.dumps(
                {"roi": [0, 0, 320, 180], "mode": "target_player", "target_point": point}
            ),
        },
    )
    job_id = response.json()["job_id"]
    preview = client.get(f"/api/jobs/{job_id}/source")

    assert response.status_code == 201
    assert response.json()["analysis_revision"] == 0
    assert repository.get(job_id).config["target_point"] == point
    assert response.json()["source_preview"] == f"/api/jobs/{job_id}/source"
    assert preview.status_code == 200
    assert preview.content == b"video"
    assert repository.get(job_id).source_path not in preview.headers.get("content-disposition", "")


def test_source_preview_rejects_intermediate_symlink_escape(
    api_context: tuple[TestClient, JobRepository, Path], tmp_path: Path
) -> None:
    client, repository, workspace_root = api_context
    job_id = create_job(client)
    workspace = JobWorkspace.create(workspace_root, job_id)
    outside = tmp_path / "private"
    outside.mkdir()
    (outside / "private.mp4").write_bytes(b"private bytes")
    (workspace.directory("source") / "link").symlink_to(outside, target_is_directory=True)
    escaped = workspace.directory("source") / "link" / "private.mp4"
    with repository._lock, repository._connection:
        repository._connection.execute(
            "UPDATE jobs SET source_path = ? WHERE job_id = ?",
            (str(escaped), job_id),
        )

    response = client.get(f"/api/jobs/{job_id}/source")

    assert response.status_code == 400
    assert response.content != b"private bytes"


def test_selection_update_is_narrow_persisted_and_rejects_active_or_terminal_state(
    api_context: tuple[TestClient, JobRepository, Path],
) -> None:
    client, repository, _ = api_context
    job_id = create_job(client)
    point = {"x": 0.2, "y": 0.4, "time_s": 2.0}

    updated = client.put(
        f"/api/jobs/{job_id}/selection",
        json={"mode": "target_player", "target_point": point},
    )

    assert updated.status_code == 200
    assert repository.get(job_id).config == {
        "mode": "target_player",
        "target_point": point,
    }
    repository.update_status(job_id, JobStatus.ANALYZING, 20)
    active = client.put(
        f"/api/jobs/{job_id}/selection",
        json={"mode": "whole_match"},
    )
    repository.update_status(job_id, JobStatus.SUCCEEDED, 100)
    terminal = client.put(
        f"/api/jobs/{job_id}/selection",
        json={"mode": "whole_match"},
    )

    assert active.status_code == 409
    assert terminal.status_code == 409
    assert repository.get(job_id).config["target_point"] == point


def test_selection_update_rejects_missing_invalid_and_out_of_duration_point(
    api_context: tuple[TestClient, JobRepository, Path],
) -> None:
    client, repository, _ = api_context
    job_id = create_job(client)

    responses = [
        client.put(f"/api/jobs/{job_id}/selection", json={"mode": "target_player"}),
        client.put(
            f"/api/jobs/{job_id}/selection",
            json={"mode": "target_player", "target_point": {"x": -0.1, "y": 0.5, "time_s": 1}},
        ),
        client.put(
            f"/api/jobs/{job_id}/selection",
            json={"mode": "target_player", "target_point": {"x": 0.5, "y": 0.5, "time_s": 10.1}},
        ),
    ]

    assert [response.status_code for response in responses] == [422, 422, 400]
    assert repository.get(job_id).config == {}


@pytest.mark.parametrize(
    ("filename", "body", "expected"),
    [
        ("malware.exe", b"video", 400),
        ("match.mp4", b"x" * 1025, 413),
        ("match.mp4", b"invalid media", 400),
    ],
)
def test_upload_validation_rejects_extension_size_and_failed_probe_without_job(
    api_context: tuple[TestClient, JobRepository, Path],
    filename: str,
    body: bytes,
    expected: int,
) -> None:
    client, repository, workspace_root = api_context

    response = client.post(
        "/api/jobs",
        files={"source": (filename, body, "application/octet-stream")},
        data={"target_minutes": "1"},
    )

    assert response.status_code == expected
    assert repository.list() == ()
    assert not list(workspace_root.glob("*"))
    assert "/Users/" not in response.text


def test_database_create_failure_removes_uploaded_workspace(
    monkeypatch: pytest.MonkeyPatch,
    api_context: tuple[TestClient, JobRepository, Path],
) -> None:
    client, repository, workspace_root = api_context

    def fail_create(*_: object, **__: object) -> object:
        raise sqlite3.OperationalError("simulated database failure")

    monkeypatch.setattr(repository, "create", fail_create)

    with pytest.raises(sqlite3.OperationalError, match="simulated database failure"):
        client.post(
            "/api/jobs",
            files={"source": ("match.mp4", b"video", "video/mp4")},
            data={"target_minutes": "1"},
        )

    assert repository.list() == ()
    assert not list(workspace_root.glob("*"))


def test_create_rejects_nonfinite_target_minutes(
    api_context: tuple[TestClient, JobRepository, Path],
) -> None:
    client, repository, workspace_root = api_context

    response = client.post(
        "/api/jobs",
        files={"source": ("match.mp4", b"video", "video/mp4")},
        data={"target_minutes": "inf"},
    )

    assert response.status_code == 422
    assert repository.list() == ()
    assert not list(workspace_root.glob("*"))


def test_list_and_get_expose_artifact_keys_not_absolute_paths(
    api_context: tuple[TestClient, JobRepository, Path],
) -> None:
    client, repository, workspace_root = api_context
    job_id = create_job(client)
    workspace = JobWorkspace.create(workspace_root, job_id)
    result = workspace.directory("analysis") / "result.json"
    result.write_text("{}", encoding="utf-8")
    repository.register_artifact(job_id, "analysis", "analysis/result.json")

    listed = client.get("/api/jobs").json()
    fetched = client.get(f"/api/jobs/{job_id}").json()

    assert [item["job_id"] for item in listed] == [job_id]
    assert fetched["artifacts"] == {
        "analysis": f"/api/jobs/{job_id}/artifacts/analysis?analysis_revision=0"
    }
    assert str(workspace_root) not in json.dumps(fetched)


def test_list_and_get_recursively_redact_private_config_values(
    api_context: tuple[TestClient, JobRepository, Path],
) -> None:
    client, repository, _ = api_context
    job_id = create_job(client)
    repository.update_config(
        job_id,
        {
            "roi": [0, 0, 320, 180],
            "secret_path": "/Users/operator/private/model-secret.bin",
            "nested": {
                "database_path": "/tmp/private/jobs.sqlite3",
                "safe_flag": True,
                "message": "Traceback: private failure",
                "items": [
                    "private source at /Users/operator/private/source.mp4",
                    {"model_file": "model-secret.bin", "threshold": 0.8},
                    "keep",
                ],
            },
        },
    )

    responses = (client.get("/api/jobs"), client.get(f"/api/jobs/{job_id}"))

    for response in responses:
        assert response.status_code == 200
        payload = response.json()[0] if isinstance(response.json(), list) else response.json()
        assert payload["config"] == {
            "roi": [0, 0, 320, 180],
            "nested": {"safe_flag": True, "items": [{"threshold": 0.8}, "keep"]},
        }
        serialized = json.dumps(payload)
        assert "model-secret.bin" not in serialized
        assert "/Users/" not in serialized
        assert "Traceback" not in serialized


@pytest.mark.parametrize(
    "unsafe_value",
    [
        "details=[/Users/x]",
        "x,/tmp/a",
        r"\\server\private\model.bin",
        "line one\nline two",
    ],
)
def test_list_and_get_conservatively_drop_unsafe_config_strings(
    api_context: tuple[TestClient, JobRepository, Path],
    unsafe_value: str,
) -> None:
    client, repository, _ = api_context
    job_id = create_job(client)
    repository.update_config(
        job_id,
        {"model": "pose-v1", "nested": {"unsafe": unsafe_value, "enabled": True}},
    )

    responses = (client.get("/api/jobs"), client.get(f"/api/jobs/{job_id}"))

    for response in responses:
        assert response.status_code == 200
        payload = response.json()[0] if isinstance(response.json(), list) else response.json()
        assert payload["config"] == {
            "model": "pose-v1",
            "nested": {"enabled": True},
        }
        serialized = json.dumps(payload)
        for private_text in ("/Users", "/tmp", r"\\server", "Traceback"):
            assert private_text not in serialized


def test_list_and_get_restore_only_public_review_intervals(
    api_context: tuple[TestClient, JobRepository, Path],
) -> None:
    client, repository, workspace_root = api_context
    job_id = create_job(client)
    stored = repository.get(job_id)
    database_path = workspace_root.parent / "jobs.sqlite3"
    repository.update_review(
        job_id,
        {
            "rallies": [
                {
                    "start": 1.25,
                    "end": 2.75,
                    "source_path": stored.source_path,
                }
            ],
            "workspace": str(workspace_root),
            "database": str(database_path),
        },
    )

    listed_response = client.get("/api/jobs")
    fetched_response = client.get(f"/api/jobs/{job_id}")

    assert listed_response.status_code == 200
    assert fetched_response.status_code == 200
    assert listed_response.json()[0]["review"] == [{"start": 1.25, "end": 2.75}]
    assert fetched_response.json()["review"] == [{"start": 1.25, "end": 2.75}]
    for response in (listed_response, fetched_response):
        assert str(workspace_root) not in response.text
        assert stored.source_path not in response.text
        assert str(database_path) not in response.text


def test_get_job_redacts_absolute_path_and_traceback_from_persisted_error(
    api_context: tuple[TestClient, JobRepository, Path],
) -> None:
    client, repository, _ = api_context
    job_id = create_job(client)
    repository.update_status(
        job_id,
        JobStatus.FAILED,
        error="Traceback: decode failed at /Users/operator/private/match.mp4",
    )

    response = client.get(f"/api/jobs/{job_id}")

    assert response.status_code == 200
    assert response.json()["error"] == "Error: operation failed"
    assert "/Users/" not in response.text
    assert "traceback" not in response.text.lower()


def test_render_before_review_ready_returns_conflict(
    api_context: tuple[TestClient, JobRepository, Path],
) -> None:
    client, _, _ = api_context
    job_id = create_job(client)

    response = client.post(f"/api/jobs/{job_id}/render")

    assert response.status_code == 409
    assert "traceback" not in response.text.lower()


def test_review_rejects_incomplete_overlap_negative_and_past_duration(
    api_context: tuple[TestClient, JobRepository, Path],
) -> None:
    client, repository, _ = api_context
    job_id = create_job(client)
    repository.update_status(job_id, JobStatus.REVIEW_READY, 70)

    payloads = (
        {"rallies": [{"start": 1.0}]},
        {"rallies": [{"start": -1.0, "end": 1.0}]},
        {"rallies": [{"start": 1.0, "end": 2.0}, {"start": 1.5, "end": 3.0}]},
        {"rallies": [{"start": 9.0, "end": 10.1}]},
    )

    for payload in payloads:
        response = client.put(f"/api/jobs/{job_id}/rallies", json=payload)
        assert response.status_code in {400, 422}, response.text
    assert repository.get_review(job_id) is None


@pytest.mark.parametrize(
    "payload",
    [
        '{"rallies":[{"start":Infinity,"end":2.0}]}',
        '{"rallies":[{"start":1.0,"end":Infinity}]}',
        '{"rallies":[{"start":1.0,"end":2.0}],"target_minutes":Infinity}',
        '{"rallies":[{"start":1.0,"end":2.0}],"weights":{"movement":Infinity}}',
    ],
)
def test_review_rejects_nonfinite_numbers(
    api_context: tuple[TestClient, JobRepository, Path], payload: str
) -> None:
    client, repository, _ = api_context
    job_id = create_job(client)
    repository.update_status(job_id, JobStatus.REVIEW_READY, 70)

    response = client.put(
        f"/api/jobs/{job_id}/rallies",
        content=payload,
        headers={"content-type": "application/json"},
    )

    assert response.status_code == 422
    assert repository.get_review(job_id) is None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("weights", '{"movement":NaN}'),
        ("config", '{"nested":{"threshold":Infinity}}'),
        ("config", '{"nested":{"threshold":1e400}}'),
    ],
)
def test_create_rejects_nonfinite_json_configuration(
    api_context: tuple[TestClient, JobRepository, Path], field: str, value: str
) -> None:
    client, repository, workspace_root = api_context

    response = client.post(
        "/api/jobs",
        files={"source": ("match.mp4", b"video", "video/mp4")},
        data={"target_minutes": "1", field: value},
    )

    assert response.status_code == 400
    assert repository.list() == ()
    assert not list(workspace_root.glob("*"))


def test_review_saves_only_complete_intervals_and_updates_selection_parameters(
    api_context: tuple[TestClient, JobRepository, Path],
) -> None:
    client, repository, _ = api_context
    job_id = create_job(client)
    repository.update_status(job_id, JobStatus.REVIEW_READY, 70)

    response = client.put(
        f"/api/jobs/{job_id}/rallies",
        json={
            "rallies": [{"start": 1.0, "end": 2.0}, {"start": 3.0, "end": 4.5}],
            "target_minutes": 0.5,
            "weights": {"movement": 1},
        },
    )

    assert response.status_code == 200
    assert repository.get_review(job_id) == {
        "rallies": [{"end": 2.0, "start": 1.0}, {"end": 4.5, "start": 3.0}]
    }
    updated = repository.get(job_id)
    assert updated.target_duration_s == pytest.approx(30.0)
    assert updated.weights == ScoreWeights(movement=1)


def test_review_rejects_empty_payload_without_mutating_job(
    api_context: tuple[TestClient, JobRepository, Path],
) -> None:
    """Catch the empty PUT that formerly erased the saved review."""
    client, repository, _ = api_context
    job_id = create_job(client)
    repository.update_status(job_id, JobStatus.REVIEW_READY, 70)
    before = repository.get(job_id)

    response = client.put(f"/api/jobs/{job_id}/rallies", json={})

    assert response.status_code in {400, 422}
    assert repository.get_review(job_id) is None
    assert repository.get(job_id).target_duration_s == before.target_duration_s
    assert repository.get(job_id).weights == before.weights


def test_review_rejects_unchanged_parameter_only_payload_without_mutating_job(
    api_context: tuple[TestClient, JobRepository, Path],
) -> None:
    """Catch no-op retarget/reweight requests that formerly cleared review state."""
    client, repository, _ = api_context
    job_id = create_job(client)
    repository.update_status(job_id, JobStatus.REVIEW_READY, 70)
    before = repository.get(job_id)

    response = client.put(
        f"/api/jobs/{job_id}/rallies",
        json={"target_minutes": before.target_duration_s / 60.0, "weights": {"smash": 1}},
    )

    assert response.status_code in {400, 422}
    assert repository.get_review(job_id) is None
    assert repository.get(job_id).target_duration_s == before.target_duration_s
    assert repository.get(job_id).weights == before.weights


def test_review_rejects_equivalent_renormalized_weights_without_mutating_job(
    api_context: tuple[TestClient, JobRepository, Path],
) -> None:
    """Catch pre-normalization weight comparisons that accept a semantic no-op."""
    client, repository, _ = api_context
    job_id = create_job(client)
    repository.update_status(job_id, JobStatus.REVIEW_READY, 70)
    before = repository.get(job_id)

    response = client.put(f"/api/jobs/{job_id}/rallies", json={"weights": {"smash": 2}})

    assert response.status_code in {400, 422}
    assert repository.get_review(job_id) is None
    assert repository.get(job_id).weights == before.weights


def test_review_accepts_material_parameter_only_request_for_reanalysis(
    api_context: tuple[TestClient, JobRepository, Path],
) -> None:
    """Protect the valid re-analysis workflow without a persisted selection."""
    client, repository, _ = api_context
    job_id = create_job(client)
    repository.update_status(job_id, JobStatus.REVIEW_READY, 70)

    response = client.put(f"/api/jobs/{job_id}/rallies", json={"target_minutes": 0.5})

    assert response.status_code == 200
    assert repository.get_review(job_id) == {}
    assert repository.get(job_id).target_duration_s == pytest.approx(30.0)


def test_review_rejects_boundary_edits_without_selection_or_parameter_change(
    api_context: tuple[TestClient, JobRepository, Path],
) -> None:
    """Catch boundary-only review records that cannot be rendered or migrated."""
    client, repository, _ = api_context
    job_id = create_job(client)
    repository.update_status(job_id, JobStatus.REVIEW_READY, 70)

    response = client.put(
        f"/api/jobs/{job_id}/rallies",
        json={
            "boundary_edits": [
                {"rally_id": "rally-0001", "revision": "rev-a", "start": 1.0, "end": 2.0}
            ]
        },
    )

    assert response.status_code in {400, 422}
    assert repository.get_review(job_id) is None


def test_review_accepts_nonempty_legal_selection(
    api_context: tuple[TestClient, JobRepository, Path],
) -> None:
    client, repository, _ = api_context
    job_id = create_job(client)
    repository.update_status(job_id, JobStatus.REVIEW_READY, 70)

    response = client.put(
        f"/api/jobs/{job_id}/rallies",
        json={"rallies": [{"start": 1.0, "end": 2.0}]},
    )

    assert response.status_code == 200
    assert repository.get_review(job_id) == {"rallies": [{"start": 1.0, "end": 2.0}]}


def test_review_racing_analyze_acceptance_never_overwrites_queued_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A validated review snapshot may not persist after analyze owns scheduling."""
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    workspace_root = tmp_path / "workspaces"
    app = create_app(
        repository=repository,
        workspace_root=workspace_root,
        media_probe=fake_probe,
        max_upload_bytes=1024,
    )
    with TestClient(app) as client:
        job_id = create_job(client)
        repository.update_status(job_id, JobStatus.REVIEW_READY, 70)
        manager = app.state.manager
        real_update = manager.update_review_if_idle

        def accept_analysis_then_update(*args: object, **kwargs: object) -> object:
            repository.accept_analysis_request(
                job_id,
                expected_previous_revision=repository.get(
                    job_id
                ).analysis_request_revision,
            )
            return real_update(*args, **kwargs)

        monkeypatch.setattr(manager, "update_review_if_idle", accept_analysis_then_update)

        response = client.put(
            f"/api/jobs/{job_id}/rallies",
            json={"rallies": [{"start": 1.0, "end": 2.0}]},
        )

    assert response.status_code == 409
    assert repository.get(job_id).status == JobStatus.QUEUED
    assert repository.get_review(job_id) is None


def test_review_rejects_out_of_source_order_selection_without_mutating_job(
    api_context: tuple[TestClient, JobRepository, Path],
) -> None:
    """Catch persistence code that silently sorts author-authored review intervals."""
    client, repository, _ = api_context
    job_id = create_job(client)
    repository.update_status(job_id, JobStatus.REVIEW_READY, 70)

    response = client.put(
        f"/api/jobs/{job_id}/rallies",
        json={"rallies": [{"start": 3.0, "end": 4.0}, {"start": 1.0, "end": 2.0}]},
    )

    assert response.status_code in {400, 422}
    assert repository.get_review(job_id) is None


def test_reweight_can_adopt_new_analysis_selection_and_keep_identified_edits(
    api_context: tuple[TestClient, JobRepository, Path],
) -> None:
    client, repository, _ = api_context
    job_id = create_job(client)
    repository.update_status(job_id, JobStatus.REVIEW_READY, 70)

    response = client.put(
        f"/api/jobs/{job_id}/rallies",
        json={
            "selection_override": None,
            "boundary_edits": [
                {
                    "rally_id": "rally-0001",
                    "revision": "rev-a",
                    "start": 1.1,
                    "end": 2.2,
                }
            ],
            "target_minutes": 0.5,
            "weights": {"smash": 1},
        },
    )

    assert response.status_code == 200
    assert response.json()["review"] is None
    assert response.json()["boundary_edits"] == [
        {
            "rally_id": "rally-0001",
            "revision": "rev-a",
            "start": 1.1,
            "end": 2.2,
        }
    ]
    assert repository.get_review(job_id) == {
        "boundary_edits": [
            {
                "end": 2.2,
                "rally_id": "rally-0001",
                "revision": "rev-a",
                "start": 1.1,
            }
        ]
    }


def test_artifact_is_resolved_only_by_registered_key_and_traversal_is_rejected(
    api_context: tuple[TestClient, JobRepository, Path],
) -> None:
    client, repository, workspace_root = api_context
    job_id = create_job(client)
    workspace = JobWorkspace.create(workspace_root, job_id)
    result = workspace.directory("analysis") / "result.json"
    result.write_text('{"ok": true}', encoding="utf-8")
    repository.register_artifact(job_id, "analysis", "analysis/result.json")

    missing_revision = client.get(f"/api/jobs/{job_id}/artifacts/analysis")
    valid = client.get(
        f"/api/jobs/{job_id}/artifacts/analysis?analysis_revision=0"
    )
    plain = client.get(f"/api/jobs/{job_id}/artifacts/../../jobs.sqlite3")
    encoded = client.get(f"/api/jobs/{job_id}/artifacts/%2E%2E%2Fjobs.sqlite3")

    assert valid.status_code == 200
    assert valid.json() == {"ok": True}
    assert missing_revision.status_code == 400
    assert plain.status_code in {400, 404}
    assert encoded.status_code in {400, 404}


def test_analysis_artifact_url_and_route_are_bound_to_current_revision(
    api_context: tuple[TestClient, JobRepository, Path],
) -> None:
    client, repository, workspace_root = api_context
    job_id = create_job(client)
    workspace = JobWorkspace.create(workspace_root, job_id)
    urls: list[str] = []
    for revision in (1, 2):
        relative = f"analysis/revisions/{revision:010d}/result.json"
        artifact = workspace.resolve_artifact(relative)
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_text(
            json.dumps(
                {
                    "schema": "badminton-highlight-analysis",
                    "version": 2,
                    "complete": True,
                    "job_id": job_id,
                    "analysis_revision": revision,
                }
            ),
            encoding="utf-8",
        )
        repository.update_status(job_id, JobStatus.ANALYZING, 20)
        repository.complete_analysis(
            job_id,
            progress=70,
            artifacts={
                "analysis": relative,
                "rallies": f"analysis/revisions/{revision:010d}/rallies.json",
                "features": f"analysis/revisions/{revision:010d}/features.jsonl",
                "selection": f"analysis/revisions/{revision:010d}/selection.json",
                "edl": f"analysis/revisions/{revision:010d}/edl.json",
                "report": f"analysis/revisions/{revision:010d}/report.json",
            },
            review=None,
            expected_previous_revision=revision - 1,
        )
        urls.append(client.get(f"/api/jobs/{job_id}").json()["artifacts"]["analysis"])

    stale = client.get(urls[0])
    current = client.get(urls[1])

    assert urls == [
        f"/api/jobs/{job_id}/artifacts/analysis?analysis_revision=1",
        f"/api/jobs/{job_id}/artifacts/analysis?analysis_revision=2",
    ]
    assert stale.status_code == 409
    assert current.status_code == 200
    assert current.json()["analysis_revision"] == 2
    assert current.headers["cache-control"] == "no-store"


class BlockingPipeline:
    def __init__(self, repository: JobRepository) -> None:
        self.repository = repository
        self.started = threading.Event()
        self.release = threading.Event()
        self.cancelled: list[str] = []
        self.analyzed: list[str] = []

    def analyze(self, job_id: str) -> None:
        self.started.set()
        self.release.wait(timeout=5)
        self.analyzed.append(job_id)
        self.repository.update_status(job_id, JobStatus.REVIEW_READY, 70, error=None)

    def render(self, job_id: str, reviewed: object = None) -> None:
        raise AssertionError("render was not expected")

    def request_cancel(self, job_id: str) -> None:
        self.cancelled.append(job_id)


class BlockingRenderPipeline:
    def __init__(self, repository: JobRepository) -> None:
        self.repository = repository
        self.started = threading.Event()
        self.release = threading.Event()
        self.rendered: list[str] = []

    def render(
        self,
        job_id: str,
        reviewed: object = None,
        *,
        accepted_request_revision: int | None = None,
    ) -> None:
        assert accepted_request_revision == 1
        assert self.repository.get(job_id).status == JobStatus.RENDERING
        self.started.set()
        self.release.wait(timeout=5)
        self.rendered.append(job_id)

    def request_cancel(self, _: str) -> None:
        return None


def test_render_acceptance_returns_and_persists_a_public_request_revision(
    tmp_path: Path,
) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create("match.mp4", 60, ScoreWeights(multishot=1))
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)
    repository.update_review(job.job_id, {"rallies": [{"start": 1.0, "end": 2.0}]})
    pipeline = BlockingRenderPipeline(repository)
    manager = JobManager(pipeline, repository)
    app = create_app(
        repository=repository,
        workspace_root=tmp_path / "workspaces",
        media_probe=fake_probe,
        manager=manager,
    )
    try:
        with TestClient(app) as client:
            response = client.post(f"/api/jobs/{job.job_id}/render")
            current = client.get(f"/api/jobs/{job.job_id}")

            assert response.status_code == 202
            assert response.json()["job_id"] == job.job_id
            assert response.json()["status"] == "rendering"
            assert response.json()["render_request_revision"] == 1
            assert response.json() == current.json()
            assert repository.get(job.job_id).render_request_revision == 1
            pipeline.release.set()
    finally:
        pipeline.release.set()
        manager.shutdown(wait=True)


def test_review_racing_render_acceptance_never_overwrites_render_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A validated review cannot persist after render owns its exact snapshot."""
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    source = tmp_path / "match.mp4"
    source.write_bytes(b"video")
    job = repository.create(source, 60, ScoreWeights(multishot=1))
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)
    original_review = {"rallies": [{"start": 1.0, "end": 2.0}]}
    repository.update_review(job.job_id, original_review)
    pipeline = BlockingRenderPipeline(repository)
    manager = JobManager(pipeline, repository)
    app = create_app(
        repository=repository,
        workspace_root=tmp_path / "workspaces",
        media_probe=fake_probe,
        manager=manager,
    )
    real_update = manager.update_review_if_idle

    def accept_render_then_update(*args: object, **kwargs: object) -> object:
        manager.accept_render(job.job_id)
        return real_update(*args, **kwargs)

    monkeypatch.setattr(manager, "update_review_if_idle", accept_render_then_update)
    try:
        with TestClient(app) as client:
            response = client.put(
                f"/api/jobs/{job.job_id}/rallies",
                json={"rallies": [{"start": 3.0, "end": 4.0}]},
            )
            assert response.status_code == 409
            assert repository.get_review(job.job_id) == original_review
            current = repository.get(job.job_id)
            assert current.status == JobStatus.RENDERING
            assert current.render_request_revision == 1
            pipeline.release.set()
    finally:
        pipeline.release.set()
        manager.shutdown(wait=True)


def test_job_manager_rejects_duplicate_heavy_submission(tmp_path: Path) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(
        "match.mp4", 60, ScoreWeights(multishot=1), real_yolo_config()
    )
    pipeline = BlockingPipeline(repository)
    manager = JobManager(pipeline, repository)
    try:
        manager.submit_analyze(job.job_id)
        assert pipeline.started.wait(timeout=2)

        with pytest.raises(PipelineConflict):
            manager.submit_analyze(job.job_id)
    finally:
        pipeline.release.set()
        manager.shutdown(wait=True)


def test_analyze_acceptance_returns_and_persists_a_public_request_revision(
    tmp_path: Path,
) -> None:
    """Catch accepted work that is visible only in the original HTTP response."""
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(
        "match.mp4",
        60,
        ScoreWeights(multishot=1),
        {
            "person_detector": {
                "provider": "ultralytics",
                "model": "yolo11n.pt",
                "device": "cpu",
            }
        },
    )
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)
    repository.update_review(
        job.job_id, {"selection_override": [{"start": 1.0, "end": 2.0}]}
    )
    pipeline = BlockingPipeline(repository)
    manager = JobManager(pipeline, repository)
    app = create_app(
        repository=repository,
        workspace_root=tmp_path / "workspaces",
        media_probe=fake_probe,
        manager=manager,
    )
    try:
        with TestClient(app) as client:
            response = client.post(f"/api/jobs/{job.job_id}/analyze")
            current = client.get(f"/api/jobs/{job.job_id}")

            assert response.status_code == 202
            assert response.json()["job_id"] == job.job_id
            assert response.json()["status"] == "queued"
            assert response.json()["analysis_revision"] == 0
            assert response.json()["analysis_request_revision"] == 1
            assert response.json()["review"] == [{"start": 1.0, "end": 2.0}]
            assert response.json() == current.json()
            assert current.json()["analysis_request_revision"] == 1
            assert repository.get(job.job_id).analysis_request_revision == 1
    finally:
        pipeline.release.set()
        manager.shutdown(wait=True)


def test_reanalysis_requires_real_yolo_configuration_persisted_before_executor(
    tmp_path: Path,
) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    source = tmp_path / "match.mp4"
    source.write_bytes(b"video")
    job = repository.create(
        source,
        60,
        ScoreWeights(multishot=1),
        {
            "roi": [0, 0, 320, 180],
            "mode": "target_player",
            "target_point": {"x": 0.2, "y": 0.4, "time_s": 5},
        },
    )
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)

    class InspectingPipeline(BlockingPipeline):
        def __init__(self, repo: JobRepository) -> None:
            super().__init__(repo)
            self.config_at_analyze: dict[str, object] | None = None

        def analyze(self, job_id: str) -> None:
            self.config_at_analyze = dict(self.repository.get(job_id).config)
            super().analyze(job_id)

    pipeline = InspectingPipeline(repository)
    manager = JobManager(pipeline, repository)
    app = create_app(
        repository=repository,
        workspace_root=tmp_path / "workspaces",
        media_probe=fake_probe,
        manager=manager,
    )
    detector = {"provider": "ultralytics", "model": "yolo11n.pt", "device": "cpu"}
    try:
        with TestClient(app) as client:
            rejected = client.post(f"/api/jobs/{job.job_id}/analyze")
            assert rejected.status_code == 409
            assert not pipeline.started.wait(timeout=0.1)

            configured = client.put(
                f"/api/jobs/{job.job_id}/analysis-config",
                json={"person_detector": detector},
            )
            assert configured.status_code == 200
            assert configured.json()["config"] == {
                "roi": [0, 0, 320, 180],
                "mode": "target_player",
                "target_point": {"x": 0.2, "y": 0.4, "time_s": 5.0},
                "person_detector": detector,
            }

            accepted = client.post(f"/api/jobs/{job.job_id}/analyze")
            assert accepted.status_code == 202
            assert pipeline.started.wait(timeout=2)
            assert pipeline.config_at_analyze is not None
            assert pipeline.config_at_analyze["person_detector"] == detector
    finally:
        pipeline.release.set()
        manager.shutdown(wait=True)


def test_job_manager_acceptance_queues_once_and_returns_persisted_snapshot(
    tmp_path: Path,
) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(
        "match.mp4", 60, ScoreWeights(multishot=1), real_yolo_config()
    )
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)
    pipeline = BlockingPipeline(repository)
    manager = JobManager(pipeline, repository)
    try:
        accepted = manager.accept_analyze(job.job_id)

        assert accepted.status == JobStatus.QUEUED
        assert accepted.progress == 0
        assert accepted.analysis_request_revision == 1
        assert repository.get(job.job_id).analysis_request_revision == 1
        with pytest.raises(PipelineConflict, match="scheduled heavy operation"):
            manager.submit_analyze(job.job_id)
        assert repository.get(job.job_id).analysis_request_revision == 1
    finally:
        pipeline.release.set()
        manager.shutdown(wait=True)


def test_concurrent_analysis_acceptance_has_one_owner_and_one_revision_increment(
    tmp_path: Path,
) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(
        "match.mp4", 60, ScoreWeights(multishot=1), real_yolo_config()
    )
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)
    pipeline = BlockingPipeline(repository)
    manager = JobManager(pipeline, repository)
    ready = threading.Barrier(3)

    def accept_together() -> object:
        ready.wait(timeout=2)
        try:
            return manager.accept_analyze(job.job_id)
        except PipelineConflict as error:
            return error

    try:
        with ThreadPoolExecutor(max_workers=2) as callers:
            attempts = [callers.submit(accept_together) for _ in range(2)]
            ready.wait(timeout=2)
            results = [attempt.result(timeout=2) for attempt in attempts]

        conflicts = [result for result in results if isinstance(result, PipelineConflict)]
        accepted = [result for result in results if not isinstance(result, Exception)]
        assert len(accepted) == 1
        assert len(conflicts) == 1
        assert str(conflicts[0]) == "job already has a scheduled heavy operation"
        current = repository.get(job.job_id)
        assert current.status == JobStatus.QUEUED
        assert current.analysis_request_revision == 1
    finally:
        pipeline.release.set()
        manager.shutdown(wait=True)


def test_submit_analyze_returns_its_future_even_if_completion_is_already_observed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(
        "match.mp4", 60, ScoreWeights(multishot=1), real_yolo_config()
    )
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)
    pipeline = BlockingPipeline(repository)
    manager = JobManager(pipeline, repository)
    completed: Future[object] = Future()
    completed.set_result(None)
    monkeypatch.setattr(manager._executor, "submit", lambda *_: completed)
    try:
        returned = manager.submit_analyze(job.job_id)

        assert returned is completed
        assert repository.get(job.job_id).analysis_request_revision == 1
    finally:
        manager.shutdown(wait=True)


def test_executor_rejection_does_not_persist_analysis_acceptance(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(
        "match.mp4", 60, ScoreWeights(multishot=1), real_yolo_config()
    )
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)
    pipeline = BlockingPipeline(repository)
    manager = JobManager(pipeline, repository)

    def reject_submit(*_: object, **__: object) -> Future[object]:
        raise RuntimeError("executor rejected submission")

    monkeypatch.setattr(manager._executor, "submit", reject_submit)
    try:
        with pytest.raises(PipelineConflict, match="could not be scheduled"):
            manager.submit_analyze(job.job_id)

        current = repository.get(job.job_id)
        assert current.status == JobStatus.REVIEW_READY
        assert current.analysis_request_revision == 0
    finally:
        manager.shutdown(wait=True)


def test_acceptance_persistence_failure_never_runs_submitted_analysis(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(
        "match.mp4", 60, ScoreWeights(multishot=1), real_yolo_config()
    )
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)
    pipeline = BlockingPipeline(repository)
    manager = JobManager(pipeline, repository)

    def reject_acceptance(_: str, *, expected_previous_revision: int) -> object:
        assert expected_previous_revision == 0
        raise sqlite3.OperationalError("acceptance write failed")

    monkeypatch.setattr(repository, "accept_analysis_request", reject_acceptance)
    try:
        with pytest.raises(sqlite3.OperationalError, match="acceptance write failed"):
            manager.submit_analyze(job.job_id)

        assert not pipeline.started.wait(timeout=0.1)
        assert pipeline.analyzed == []
        assert manager._scheduled == {}
        current = repository.get(job.job_id)
        assert current.status == JobStatus.REVIEW_READY
        assert current.analysis_request_revision == 0
    finally:
        manager.shutdown(wait=True)


def test_executor_rejection_does_not_persist_render_acceptance(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A render watermark is durable only after worker capacity is reserved."""
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create("match.mp4", 60, ScoreWeights(multishot=1))
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)
    repository.update_review(
        job.job_id, {"rallies": [{"start": 1.0, "end": 2.0}]}
    )
    pipeline = BlockingRenderPipeline(repository)
    manager = JobManager(pipeline, repository)

    def reject_submit(*_: object, **__: object) -> Future[object]:
        raise RuntimeError("executor rejected submission")

    monkeypatch.setattr(manager._executor, "submit", reject_submit)
    try:
        with pytest.raises(PipelineConflict, match="could not be scheduled"):
            manager.submit_render(job.job_id)

        current = repository.get(job.job_id)
        assert current.status == JobStatus.REVIEW_READY
        assert current.render_request_revision == 0
        assert pipeline.rendered == []
    finally:
        manager.shutdown(wait=True)


def test_render_acceptance_persistence_failure_never_runs_submitted_worker(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A reserved worker cannot run without the exact persisted render revision."""
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create("match.mp4", 60, ScoreWeights(multishot=1))
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)
    repository.update_review(
        job.job_id, {"rallies": [{"start": 1.0, "end": 2.0}]}
    )
    pipeline = BlockingRenderPipeline(repository)
    manager = JobManager(pipeline, repository)

    def reject_acceptance(
        _: str,
        *,
        expected_analysis_revision: int,
        expected_analysis_request_revision: int,
        expected_previous_revision: int,
    ) -> object:
        assert expected_analysis_revision == 0
        assert expected_analysis_request_revision == 0
        assert expected_previous_revision == 0
        raise sqlite3.OperationalError("render acceptance write failed")

    monkeypatch.setattr(repository, "accept_render_request", reject_acceptance)
    try:
        with pytest.raises(
            sqlite3.OperationalError, match="render acceptance write failed"
        ):
            manager.submit_render(job.job_id)

        assert not pipeline.started.wait(timeout=0.1)
        assert pipeline.rendered == []
        assert manager._scheduled == {}
        current = repository.get(job.job_id)
        assert current.status == JobStatus.REVIEW_READY
        assert current.render_request_revision == 0
    finally:
        manager.shutdown(wait=True)


def test_status_race_during_acceptance_is_a_public_scheduling_conflict(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(
        "match.mp4", 60, ScoreWeights(multishot=1), real_yolo_config()
    )
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)
    pipeline = BlockingPipeline(repository)
    manager = JobManager(pipeline, repository)

    def reject_acceptance(_: str, *, expected_previous_revision: int) -> object:
        assert expected_previous_revision == 0
        raise ValueError("cannot accept analysis for an analyzing job")

    monkeypatch.setattr(repository, "accept_analysis_request", reject_acceptance)
    try:
        with pytest.raises(PipelineConflict, match="cannot accept analysis"):
            manager.accept_analyze(job.job_id)

        assert not pipeline.started.wait(timeout=0.1)
        assert manager._scheduled == {}
    finally:
        manager.shutdown(wait=True)


def test_job_manager_selection_update_cannot_cross_scheduling_ownership(
    tmp_path: Path,
) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(
        "match.mp4", 60, ScoreWeights(multishot=1), real_yolo_config()
    )
    pipeline = BlockingPipeline(repository)
    manager = JobManager(pipeline, repository)
    try:
        manager.submit_analyze(job.job_id)

        with pytest.raises(PipelineConflict, match="scheduled heavy operation"):
            manager.update_config_if_idle(
                job.job_id,
                {"mode": "whole_match"},
                {JobStatus.QUEUED, JobStatus.REVIEW_READY, JobStatus.FAILED},
            )

        assert repository.get(job.job_id).config == real_yolo_config()
    finally:
        pipeline.release.set()
        manager.shutdown(wait=True)


def test_job_manager_rejects_duplicate_cancel_request(tmp_path: Path) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(
        "match.mp4", 60, ScoreWeights(multishot=1), real_yolo_config()
    )
    pipeline = BlockingPipeline(repository)
    manager = JobManager(pipeline, repository)
    try:
        manager.submit_analyze(job.job_id)
        assert pipeline.started.wait(timeout=2)

        manager.cancel(job.job_id)
        with pytest.raises(PipelineConflict):
            manager.cancel(job.job_id)
    finally:
        pipeline.release.set()
        manager.shutdown(wait=True)


def test_completed_future_cannot_arm_cancellation_for_next_analysis(
    tmp_path: Path,
) -> None:
    source = tmp_path / "match.mp4"
    source.write_bytes(b"source")
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(source, 1, ScoreWeights(multishot=1), {"roi": [0, 0, 64, 48]})
    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: MediaInfo(
            path, 3.0, 64, 48, 10.0, "h264", False, None, None
        ),
        motion_extractor=lambda *_: (),
        audio_extractor=lambda *_: (),
    )
    manager = JobManager(pipeline, repository)
    completed: Future[object] = Future()
    completed.set_result(None)
    manager._scheduled[job.job_id] = completed
    try:
        with pytest.raises(PipelineConflict, match="not running"):
            manager.cancel(job.job_id)

        result = pipeline.analyze(job.job_id)

        assert result.job_id == job.job_id
        assert repository.get(job.job_id).status == JobStatus.REVIEW_READY
    finally:
        manager.shutdown(wait=True)


def test_cancel_race_after_active_read_cannot_poison_next_analysis(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source = tmp_path / "match.mp4"
    source.write_bytes(b"source")
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    model_root = tmp_path / "models"
    model_root.mkdir()
    (model_root / "yolo11n.pt").write_bytes(b"test weight")
    job = repository.create(
        source,
        1,
        ScoreWeights(multishot=1),
        real_yolo_config(roi=[0, 0, 64, 48]),
    )
    extraction_started = threading.Event()
    finish_extraction = threading.Event()
    cancel_read_active = threading.Event()
    allow_cancel_to_lock = threading.Event()
    extraction_calls = 0

    def controlled_motion(*_: object, **__: object) -> tuple[object, ...]:
        nonlocal extraction_calls
        extraction_calls += 1
        if extraction_calls == 1:
            extraction_started.set()
            assert finish_extraction.wait(timeout=2)
        return ()

    pipeline = AnalysisPipeline(
        repository,
        tmp_path / "workspaces",
        media_probe=lambda path: MediaInfo(
            path, 3.0, 64, 48, 10.0, "h264", False, None, None
        ),
        motion_extractor=controlled_motion,
        audio_extractor=lambda *_: (),
        person_detector_factory=lambda _: object(),
        model_root=model_root,
    )
    manager = JobManager(pipeline, repository)
    real_get = repository.get

    def get_with_cancel_barrier(job_id: str) -> object:
        record = real_get(job_id)
        if threading.current_thread().name == "cancel-race":
            cancel_read_active.set()
            assert allow_cancel_to_lock.wait(timeout=2)
        return record

    monkeypatch.setattr(repository, "get", get_with_cancel_barrier)
    cancel_errors: list[Exception] = []

    def cancel_in_race() -> None:
        try:
            manager.cancel(job.job_id)
        except PipelineConflict as error:
            cancel_errors.append(error)

    try:
        first = manager.submit_analyze(job.job_id)
        assert extraction_started.wait(timeout=2)
        cancel_thread = threading.Thread(target=cancel_in_race, name="cancel-race")
        cancel_thread.start()
        assert cancel_read_active.wait(timeout=2)

        finish_extraction.set()
        first.result(timeout=2)
        deadline = monotonic() + 2
        while job.job_id in manager._scheduled and monotonic() < deadline:
            sleep(0.01)
        assert job.job_id not in manager._scheduled
        allow_cancel_to_lock.set()
        cancel_thread.join(timeout=2)

        second = pipeline.analyze(job.job_id)

        assert len(cancel_errors) == 1
        assert isinstance(cancel_errors[0], PipelineConflict)
        assert second.job_id == job.job_id
        assert repository.get(job.job_id).status == JobStatus.REVIEW_READY
    finally:
        finish_extraction.set()
        allow_cancel_to_lock.set()
        manager.shutdown(wait=True)


class ExplodingPipeline:
    def __init__(self, repository: JobRepository) -> None:
        self.repository = repository

    def analyze(self, job_id: str) -> None:
        raise RuntimeError("worker /Users/example/secret.mp4\nTraceback: private")


def test_future_exception_marks_nonterminal_job_failed(tmp_path: Path) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create(
        "match.mp4", 60, ScoreWeights(multishot=1), real_yolo_config()
    )
    manager = JobManager(ExplodingPipeline(repository), repository)
    try:
        future = manager.submit_analyze(job.job_id)
        assert isinstance(future.exception(timeout=2), RuntimeError)
        deadline = monotonic() + 2
        while repository.get(job.job_id).status != JobStatus.FAILED and monotonic() < deadline:
            sleep(0.01)

        failed = repository.get(job.job_id)
        assert failed.status == JobStatus.FAILED
        assert failed.error == "RuntimeError: operation failed"
    finally:
        manager.shutdown(wait=True)


def test_startup_recovers_active_job_but_leaves_unaccepted_queued_upload_idle(
    tmp_path: Path,
) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    interrupted = repository.create("interrupted.mp4", 60, ScoreWeights(multishot=1))
    queued = repository.create("queued.mp4", 60, ScoreWeights(multishot=1))
    repository.update_status(interrupted.job_id, JobStatus.ANALYZING, 40)
    pipeline = BlockingPipeline(repository)
    pipeline.release.set()
    manager = JobManager(pipeline, repository)

    manager.startup()
    manager.shutdown(wait=True)

    assert repository.get(interrupted.job_id).status == JobStatus.FAILED
    assert queued.job_id not in pipeline.analyzed
    assert repository.get(queued.job_id).status == JobStatus.QUEUED
    assert repository.get(queued.job_id).analysis_request_revision == 0


def test_startup_reschedules_an_accepted_queued_request_without_incrementing_it(
    tmp_path: Path,
) -> None:
    database = tmp_path / "jobs.sqlite3"
    repository = JobRepository(database)
    job = repository.create(
        "queued.mp4",
        60,
        ScoreWeights(multishot=1),
        {
            "person_detector": {
                "provider": "ultralytics",
                "model": "yolo11n.pt",
                "device": "cpu",
            }
        },
    )
    accepted = repository.accept_analysis_request(
        job.job_id, expected_previous_revision=0
    )
    repository.close()
    reopened = JobRepository(database)
    pipeline = BlockingPipeline(reopened)
    pipeline.release.set()
    manager = JobManager(pipeline, reopened)

    manager.startup()
    manager.shutdown(wait=True)

    current = reopened.get(job.job_id)
    assert accepted.analysis_request_revision == 1
    assert current.analysis_request_revision == 1
    assert job.job_id in pipeline.analyzed


def test_startup_fails_closed_for_legacy_accepted_queue_without_real_yolo(
    tmp_path: Path,
) -> None:
    database = tmp_path / "jobs.sqlite3"
    repository = JobRepository(database)
    job = repository.create("legacy-queued.mp4", 60, ScoreWeights(multishot=1))
    repository.accept_analysis_request(job.job_id, expected_previous_revision=0)
    repository.close()
    reopened = JobRepository(database)
    pipeline = BlockingPipeline(reopened)
    pipeline.release.set()
    manager = JobManager(pipeline, reopened)

    manager.startup()
    manager.shutdown(wait=True)

    current = reopened.get(job.job_id)
    assert current.status == JobStatus.FAILED
    assert current.error == "real YOLO person detector configuration is missing or invalid"
    assert job.job_id not in pipeline.analyzed


def test_explicit_empty_boundary_edits_are_persisted_with_selection_override(
    api_context: tuple[TestClient, JobRepository, Path],
) -> None:
    client, repository, _ = api_context
    job_id = create_job(client)
    repository.update_status(job_id, JobStatus.REVIEW_READY, 70)

    response = client.put(
        f"/api/jobs/{job_id}/rallies",
        json={
            "selection_override": [{"start": 1.0, "end": 2.0}],
            "boundary_edits": [],
            "target_minutes": 0.5,
        },
    )

    assert response.status_code == 200
    assert response.json()["review"] == [{"start": 1.0, "end": 2.0}]
    assert response.json()["boundary_edits"] == []
    assert repository.get_review(job_id) == {
        "selection_override": [{"start": 1.0, "end": 2.0}],
        "boundary_edits": [],
    }


def test_cancel_without_scheduled_work_returns_conflict(
    api_context: tuple[TestClient, JobRepository, Path],
) -> None:
    client, repository, _ = api_context
    job_id = create_job(client)

    response = client.post(f"/api/jobs/{job_id}/cancel")

    assert response.status_code == 409
    assert repository.get(job_id).status == JobStatus.QUEUED
