from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from badminton_highlight.domain import DEFAULT_SCORE_WEIGHTS, JobStatus, ScoreWeights
from badminton_highlight.storage import JobRepository, JobWorkspace


def final_artifact_mapping(generation_id: str) -> dict[str, str]:
    prefix = f"generations/{generation_id}"
    return {
        "selection": f"{prefix}/analysis/selection.json",
        "edl": f"{prefix}/analysis/edl.json",
        "report": f"{prefix}/analysis/report.json",
        "render": f"{prefix}/analysis/render.json",
        "highlight": f"{prefix}/exports/highlight.mp4",
        "clip-0001": f"{prefix}/clips/001-manual-0001.mp4",
    }


def analysis_artifact_mapping(revision: int) -> dict[str, str]:
    prefix = f"analysis/revisions/{revision:010d}"
    return {
        "analysis": f"{prefix}/result.json",
        "rallies": f"{prefix}/rallies.json",
        "features": f"{prefix}/features.jsonl",
        "selection": f"{prefix}/selection.json",
        "edl": f"{prefix}/edl.json",
        "report": f"{prefix}/report.json",
    }


def test_interrupted_job_is_recovered_as_failed(tmp_path: Path) -> None:
    database = tmp_path / "jobs.sqlite3"
    repository = JobRepository(database)
    job = repository.create("match.mp4", 60, ScoreWeights(multishot=1))
    repository.update_status(job.job_id, JobStatus.ANALYZING, 40)
    repository.close()

    reopened = JobRepository(database)

    assert reopened.recover_interrupted() == 1
    recovered = reopened.get(job.job_id)
    assert recovered.status == JobStatus.FAILED
    assert recovered.progress == 40
    assert recovered.error == "interrupted by process restart while analyzing"


def test_default_weights_are_materialized_and_persisted(tmp_path: Path) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")

    job = repository.create("match.mp4", 60, ScoreWeights())

    assert repository.get(job.job_id).weights == DEFAULT_SCORE_WEIGHTS
    repository.update_weights(job.job_id, ScoreWeights())
    assert repository.get(job.job_id).weights == DEFAULT_SCORE_WEIGHTS


def test_analysis_completion_uses_a_monotonic_persisted_revision(tmp_path: Path) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create("match.mp4", 60, ScoreWeights(multishot=1))

    repository.update_status(job.job_id, JobStatus.ANALYZING, 20)
    first = repository.complete_analysis(
        job.job_id,
        progress=70,
        artifacts=analysis_artifact_mapping(1),
        review={"selection_override": [{"start": 1, "end": 2}]},
        expected_previous_revision=0,
    )
    repository.update_status(job.job_id, JobStatus.ANALYZING, 20)
    second = repository.complete_analysis(
        job.job_id,
        progress=70,
        artifacts=analysis_artifact_mapping(2),
        review={"selection_override": [{"start": 3, "end": 4}]},
        expected_previous_revision=1,
    )

    assert first.status == JobStatus.REVIEW_READY
    assert first.analysis_revision == 1
    assert second.status == JobStatus.REVIEW_READY
    assert second.analysis_revision == 2
    assert repository.get_artifact(job.job_id, "analysis") == (
        "analysis/revisions/0000000002/result.json"
    )


def test_analysis_artifacts_review_revision_and_status_publish_atomically(
    tmp_path: Path,
) -> None:
    """A companion artifact failure must expose none of the next analysis revision."""
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create("match.mp4", 60, ScoreWeights(multishot=1))
    repository.update_review(job.job_id, {"boundary_edits": []})
    repository.register_artifact(job.job_id, "notes", "analysis/notes.json")
    repository.update_status(job.job_id, JobStatus.ANALYZING, 20)
    with repository._connection:
        repository._connection.execute(
            """
            CREATE TRIGGER reject_analysis_report
            BEFORE INSERT ON artifacts
            WHEN NEW.name = 'report'
            BEGIN
                SELECT RAISE(ABORT, 'simulated analysis registry failure');
            END
            """
        )

    with pytest.raises(sqlite3.IntegrityError, match="simulated analysis registry failure"):
        repository.complete_analysis(
            job.job_id,
            progress=70,
            artifacts=analysis_artifact_mapping(1),
            review={"selection_override": [{"start": 1, "end": 2}]},
            expected_previous_revision=0,
        )

    unchanged = repository.get(job.job_id)
    assert unchanged.status == JobStatus.ANALYZING
    assert unchanged.analysis_revision == 0
    assert repository.get_review(job.job_id) == {"boundary_edits": []}
    assert repository.list_artifacts(job.job_id) == {"notes": "analysis/notes.json"}


def test_new_jobs_default_to_zero_analysis_request_revision(tmp_path: Path) -> None:
    database = tmp_path / "jobs.sqlite3"
    repository = JobRepository(database)

    created = repository.create("match.mp4", 60, ScoreWeights(multishot=1))
    repository.close()
    reopened = JobRepository(database)

    assert created.analysis_request_revision == 0
    assert reopened.get(created.job_id).analysis_request_revision == 0


def test_analysis_request_acceptance_atomically_queues_and_increments_revision(
    tmp_path: Path,
) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create("match.mp4", 60, ScoreWeights(multishot=1))
    repository.update_status(
        job.job_id, JobStatus.REVIEW_READY, 70, error="previous failure"
    )
    before_analysis_revision = repository.get(job.job_id).analysis_revision

    accepted = repository.accept_analysis_request(
        job.job_id, expected_previous_revision=0
    )

    assert accepted.status == JobStatus.QUEUED
    assert accepted.progress == 0
    assert accepted.error is None
    assert accepted.analysis_request_revision == 1
    assert accepted.analysis_revision == before_analysis_revision
    assert repository.get(job.job_id) == accepted


def test_analysis_request_acceptance_rejects_a_concurrently_active_job(
    tmp_path: Path,
) -> None:
    database = tmp_path / "jobs.sqlite3"
    repository = JobRepository(database)
    job = repository.create("match.mp4", 60, ScoreWeights(multishot=1))
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)
    concurrent = JobRepository(database)
    concurrent.update_status(job.job_id, JobStatus.ANALYZING, 20)

    with pytest.raises(ValueError, match="cannot accept analysis"):
        repository.accept_analysis_request(job.job_id, expected_previous_revision=0)

    current = repository.get(job.job_id)
    assert current.status == JobStatus.ANALYZING
    assert current.analysis_request_revision == 0


def test_analysis_request_acceptance_rejects_a_stale_request_snapshot(
    tmp_path: Path,
) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create("match.mp4", 60, ScoreWeights(multishot=1))
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)
    first = repository.accept_analysis_request(
        job.job_id, expected_previous_revision=0
    )
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)

    with pytest.raises(ValueError, match="request revision changed"):
        repository.accept_analysis_request(
            job.job_id, expected_previous_revision=0
        )

    current = repository.get(job.job_id)
    assert first.analysis_request_revision == 1
    assert current.status == JobStatus.REVIEW_READY
    assert current.analysis_request_revision == 1


def test_analysis_completion_conflict_preserves_the_committed_artifact(tmp_path: Path) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create("match.mp4", 60, ScoreWeights(multishot=1))
    first_artifact = "analysis/revisions/0000000001/result.json"
    repository.update_status(job.job_id, JobStatus.ANALYZING, 20)
    repository.complete_analysis(
        job.job_id,
        progress=70,
        artifacts=analysis_artifact_mapping(1),
        review={"selection_override": [{"start": 1, "end": 2}]},
        expected_previous_revision=0,
    )
    repository.update_status(job.job_id, JobStatus.ANALYZING, 20)

    with pytest.raises(ValueError, match="revision changed"):
        repository.complete_analysis(
            job.job_id,
            progress=70,
            artifacts=analysis_artifact_mapping(1),
            review={"selection_override": [{"start": 3, "end": 4}]},
            expected_previous_revision=0,
        )

    assert repository.get(job.job_id).analysis_revision == 1
    assert repository.get(job.job_id).status == JobStatus.ANALYZING
    assert repository.get_artifact(job.job_id, "analysis") == first_artifact


def test_existing_jobs_table_is_migrated_with_zero_analysis_revision(
    tmp_path: Path,
) -> None:
    database = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(database) as connection:
        connection.execute(
            """
            CREATE TABLE jobs (
                job_id TEXT PRIMARY KEY,
                source_path TEXT NOT NULL,
                target_duration_s REAL NOT NULL,
                weights_json TEXT NOT NULL,
                config_json TEXT NOT NULL,
                review_json TEXT,
                status TEXT NOT NULL,
                progress REAL NOT NULL,
                error TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )

    repository = JobRepository(database)
    job = repository.create("match.mp4", 60, ScoreWeights(multishot=1))

    assert job.analysis_revision == 0


def test_existing_jobs_table_is_migrated_with_zero_analysis_request_revision(
    tmp_path: Path,
) -> None:
    database = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(database) as connection:
        connection.execute(
            """
            CREATE TABLE jobs (
                job_id TEXT PRIMARY KEY,
                source_path TEXT NOT NULL,
                target_duration_s REAL NOT NULL,
                weights_json TEXT NOT NULL,
                config_json TEXT NOT NULL,
                review_json TEXT,
                analysis_revision INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL,
                progress REAL NOT NULL,
                error TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )

    repository = JobRepository(database)
    job = repository.create("match.mp4", 60, ScoreWeights(multishot=1))

    assert job.analysis_request_revision == 0


def test_render_request_acceptance_is_durable_and_compare_and_set(
    tmp_path: Path,
) -> None:
    """An accepted render must expose one durable monotonic public watermark."""
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create("match.mp4", 60, ScoreWeights(multishot=1))
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)
    repository.update_review(job.job_id, {"rallies": [{"start": 1, "end": 2}]})
    snapshot = repository.get(job.job_id)

    accepted = repository.accept_render_request(
        job.job_id,
        expected_analysis_revision=snapshot.analysis_revision,
        expected_analysis_request_revision=snapshot.analysis_request_revision,
        expected_previous_revision=snapshot.render_request_revision,
    )

    assert accepted.status == JobStatus.RENDERING
    assert accepted.progress == 80
    assert accepted.render_request_revision == 1
    assert repository.get(job.job_id).render_request_revision == 1
    with pytest.raises(ValueError, match="render request snapshot changed"):
        repository.accept_render_request(
            job.job_id,
            expected_analysis_revision=snapshot.analysis_revision,
            expected_analysis_request_revision=snapshot.analysis_request_revision,
            expected_previous_revision=snapshot.render_request_revision,
        )


def test_existing_jobs_table_is_migrated_with_zero_render_request_revision(
    tmp_path: Path,
) -> None:
    database = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(database) as connection:
        connection.execute(
            """
            CREATE TABLE jobs (
                job_id TEXT PRIMARY KEY,
                source_path TEXT NOT NULL,
                target_duration_s REAL NOT NULL,
                weights_json TEXT NOT NULL,
                config_json TEXT NOT NULL,
                review_json TEXT,
                analysis_revision INTEGER NOT NULL DEFAULT 0,
                analysis_request_revision INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL,
                progress REAL NOT NULL,
                error TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )

    repository = JobRepository(database)
    job = repository.create("match.mp4", 60, ScoreWeights(multishot=1))

    assert job.render_request_revision == 0


@pytest.mark.parametrize(
    "status",
    [
        JobStatus.PREPROCESSING,
        JobStatus.ANALYZING,
        JobStatus.RENDERING,
    ],
)
def test_recovery_fails_each_actively_interrupted_status(
    tmp_path: Path, status: JobStatus
) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create("match.mp4", 60, ScoreWeights())
    repository.update_status(job.job_id, status, 25)

    assert repository.recover_interrupted() == 1
    recovered = repository.get(job.job_id)
    assert recovered.status == JobStatus.FAILED
    assert recovered.error == f"interrupted by process restart while {status.value}"


def test_recovery_preserves_review_ready_and_terminal_jobs(tmp_path: Path) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    statuses = (
        JobStatus.QUEUED,
        JobStatus.REVIEW_READY,
        JobStatus.SUCCEEDED,
        JobStatus.FAILED,
        JobStatus.CANCELLED,
    )
    jobs = [
        repository.create(f"{status}.mp4", 60, ScoreWeights(multishot=1))
        for status in statuses
    ]
    for job, status in zip(jobs, statuses, strict=True):
        repository.update_status(
            job.job_id, status, 100 if status == JobStatus.SUCCEEDED else 60
        )

    assert repository.recover_interrupted() == 0
    assert [repository.get(job.job_id).status for job in jobs] == list(statuses)


def test_recovery_is_one_atomic_status_conditional_update(tmp_path: Path) -> None:
    database = tmp_path / "jobs.sqlite3"
    repository = JobRepository(database)
    running = repository.create("running.mp4", 60, ScoreWeights())
    preserved = repository.create("preserved.mp4", 60, ScoreWeights())
    repository.update_status(running.job_id, JobStatus.ANALYZING, 40)
    repository.update_status(preserved.job_id, JobStatus.REVIEW_READY, 60)
    statements: list[str] = []
    repository._connection.set_trace_callback(statements.append)

    assert repository.recover_interrupted() == 1

    repository._connection.set_trace_callback(None)
    recovery_statements = [
        statement
        for statement in statements
        if "jobs" in statement.lower()
        and statement.split(maxsplit=1)[0].upper() in {"SELECT", "UPDATE"}
    ]
    assert len(recovery_statements) == 1
    assert recovery_statements[0].lstrip().upper().startswith("UPDATE")
    assert "STATUS IN" in recovery_statements[0].upper()
    assert repository.get(preserved.job_id).status == JobStatus.REVIEW_READY


def test_concurrent_safe_status_is_not_overwritten_by_recovery(tmp_path: Path) -> None:
    database = tmp_path / "jobs.sqlite3"
    recovery_repository = JobRepository(database)
    job = recovery_repository.create("match.mp4", 60, ScoreWeights())
    recovery_repository.update_status(job.job_id, JobStatus.ANALYZING, 40)
    other_connection = JobRepository(database)
    other_connection.update_status(job.job_id, JobStatus.SUCCEEDED, 100)

    assert recovery_repository.recover_interrupted() == 0
    assert recovery_repository.get(job.job_id).status == JobStatus.SUCCEEDED


def test_config_compare_and_update_is_conditioned_on_current_status(tmp_path: Path) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create("match.mp4", 60, ScoreWeights(multishot=1))
    repository.update_status(job.job_id, JobStatus.ANALYZING, 20)

    with pytest.raises(ValueError, match="status changed"):
        repository.update_config_if_status(
            job.job_id,
            {"mode": "whole_match"},
            {JobStatus.QUEUED, JobStatus.REVIEW_READY, JobStatus.FAILED},
        )

    assert repository.get(job.job_id).config == {}


def test_workspace_creates_required_directories_and_rejects_traversal(
    tmp_path: Path,
) -> None:
    workspace = JobWorkspace.create(tmp_path / "jobs", "job-123")

    assert workspace.path == tmp_path / "jobs" / "job-123"
    assert {path.name for path in workspace.path.iterdir()} == {
        "source",
        "proxy",
        "calibration",
        "cache",
        "analysis",
        "clips",
        "exports",
        "generations",
    }
    assert workspace.directory("analysis") == workspace.path / "analysis"
    with pytest.raises(ValueError, match="invalid job_id"):
        JobWorkspace.create(tmp_path / "jobs", "../../escape")
    with pytest.raises(ValueError, match="unknown workspace directory"):
        workspace.directory("../escape")


def test_workspace_rejects_symlink_or_file_in_fixed_directory_slot(
    tmp_path: Path,
) -> None:
    root = tmp_path / "jobs"
    job_path = root / "job-123"
    job_path.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (job_path / "source").symlink_to(outside, target_is_directory=True)

    with pytest.raises(
        ValueError, match="workspace directory must be a real directory"
    ):
        JobWorkspace.create(root, "job-123")

    (job_path / "source").unlink()
    (job_path / "source").write_text("not a directory")
    with pytest.raises(
        ValueError, match="workspace directory must be a real directory"
    ):
        JobWorkspace.create(root, "job-123")


def test_workspace_rejects_fixed_directory_symlink_even_when_target_is_inside_root(
    tmp_path: Path,
) -> None:
    root = tmp_path / "jobs"
    job_path = root / "job-123"
    shared = root / "shared"
    job_path.mkdir(parents=True)
    shared.mkdir()
    (job_path / "analysis").symlink_to(shared, target_is_directory=True)

    with pytest.raises(
        ValueError, match="workspace directory must be a real directory"
    ):
        JobWorkspace.create(root, "job-123")


def test_workspace_artifact_resolver_enforces_real_path_containment(
    tmp_path: Path,
) -> None:
    workspace = JobWorkspace.create(tmp_path / "jobs", "job-123")
    outside = tmp_path / "outside"
    outside.mkdir()
    (workspace.directory("analysis") / "nested").symlink_to(
        outside, target_is_directory=True
    )

    assert workspace.resolve_artifact("analysis/selection.json") == (
        workspace.path / "analysis" / "selection.json"
    )
    with pytest.raises(ValueError, match="artifact path escapes job workspace"):
        workspace.resolve_artifact("analysis/nested/secret.json")
    with pytest.raises(ValueError, match="relative path"):
        workspace.resolve_artifact("../jobs.sqlite3")


def test_job_fields_review_and_artifacts_survive_reopen(tmp_path: Path) -> None:
    database = tmp_path / "jobs.sqlite3"
    repository = JobRepository(database)
    weights = ScoreWeights(multishot=0.4, smash=0.6)
    job = repository.create("match.mp4", 60.5, weights, {"threshold": 0.25})
    repository.update_progress(job.job_id, 35)
    repository.update_weights(job.job_id, ScoreWeights(movement=1))
    repository.update_config(job.job_id, {"threshold": 0.5, "model": "motion-v1"})
    repository.update_review(job.job_id, {"rally_ids": ["r2", "r1"]})
    repository.register_artifact(job.job_id, "selection", "analysis/selection.json")
    repository.close()

    reopened = JobRepository(database)
    recovered = reopened.get(job.job_id)

    assert recovered.target_duration_s == pytest.approx(60.5)
    assert recovered.progress == 35
    assert recovered.weights == ScoreWeights(movement=1)
    assert recovered.config == {"model": "motion-v1", "threshold": 0.5}
    assert reopened.get_review(job.job_id) == {"rally_ids": ["r2", "r1"]}
    assert reopened.get_artifact(job.job_id, "selection") == "analysis/selection.json"
    assert reopened.list_artifacts(job.job_id) == {
        "selection": "analysis/selection.json"
    }
    assert [listed.job_id for listed in reopened.list()] == [job.job_id]


def test_repository_uses_wal_and_canonical_json(tmp_path: Path) -> None:
    database = tmp_path / "jobs.sqlite3"
    repository = JobRepository(database)
    job = repository.create(
        "match.mp4",
        60,
        ScoreWeights(smash=1),
        {"z": 1, "a": {"two": 2, "one": 1}},
    )

    with sqlite3.connect(database) as connection:
        mode = connection.execute("PRAGMA journal_mode").fetchone()[0]
        raw_config = connection.execute(
            "SELECT config_json FROM jobs WHERE job_id = ?", (job.job_id,)
        ).fetchone()[0]

    assert mode == "wal"
    assert raw_config == '{"a":{"one":1,"two":2},"z":1}'
    assert json.loads(raw_config) == {"a": {"one": 1, "two": 2}, "z": 1}


def test_repository_validates_progress_lookup_and_artifact_paths(
    tmp_path: Path,
) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create("match.mp4", 60, ScoreWeights(multishot=1))

    with pytest.raises(ValueError, match="between 0 and 100"):
        repository.update_progress(job.job_id, 101)
    with pytest.raises(KeyError):
        repository.get("missing")
    with pytest.raises(ValueError, match="relative path"):
        repository.register_artifact(job.job_id, "database", "../jobs.sqlite3")


def test_review_configuration_update_is_one_atomic_transaction(tmp_path: Path) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create("match.mp4", 60, ScoreWeights(multishot=1))
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)
    repository.update_review(job.job_id, {"rallies": [{"start": 1, "end": 2}]})
    with repository._connection:
        repository._connection.execute(
            """
            CREATE TRIGGER reject_review_configuration
            BEFORE UPDATE OF review_json, target_duration_s, weights_json ON jobs
            WHEN NEW.target_duration_s = 99
            BEGIN
                SELECT RAISE(ABORT, 'simulated final write failure');
            END
            """
        )

    with pytest.raises(sqlite3.IntegrityError, match="simulated final write failure"):
        repository.update_review_configuration(
            job.job_id,
            {"rallies": [{"start": 3, "end": 4}]},
            99,
            ScoreWeights(movement=1),
            expected_analysis_revision=job.analysis_revision,
            expected_analysis_request_revision=job.analysis_request_revision,
            expected_render_request_revision=job.render_request_revision,
        )

    unchanged = repository.get(job.job_id)
    assert repository.get_review(job.job_id) == {"rallies": [{"end": 2, "start": 1}]}
    assert unchanged.target_duration_s == 60
    assert unchanged.weights == ScoreWeights(multishot=1)


def test_review_configuration_cas_rejects_changed_analysis_snapshot(
    tmp_path: Path,
) -> None:
    """A stale review write may not cross an accepted analysis scheduling boundary."""
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create("match.mp4", 60, ScoreWeights(multishot=1))
    repository.update_status(job.job_id, JobStatus.REVIEW_READY, 70)
    snapshot = repository.get(job.job_id)
    repository.accept_analysis_request(
        job.job_id, expected_previous_revision=snapshot.analysis_request_revision
    )

    with pytest.raises(ValueError, match="review snapshot changed"):
        repository.update_review_configuration(
            job.job_id,
            {"rallies": [{"start": 3, "end": 4}]},
            99,
            ScoreWeights(movement=1),
            expected_analysis_revision=snapshot.analysis_revision,
            expected_analysis_request_revision=snapshot.analysis_request_revision,
            expected_render_request_revision=snapshot.render_request_revision,
        )

    current = repository.get(job.job_id)
    assert repository.get_review(job.job_id) is None
    assert current.target_duration_s == 60
    assert current.weights == ScoreWeights(multishot=1)


def test_final_artifact_mapping_and_success_status_are_one_atomic_transaction(
    tmp_path: Path,
) -> None:
    """Catch a registry failure exposing a partial generation or false success."""
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create("match.mp4", 60, ScoreWeights(multishot=1))
    repository.update_status(job.job_id, JobStatus.RENDERING, 80)
    repository.register_artifact(job.job_id, "highlight", "exports/old.mp4")
    repository.register_artifact(job.job_id, "clip-0001", "clips/old.mp4")
    repository.queue_preparation(job.job_id, "generations/aabbccdd")
    with repository._connection:
        repository._connection.execute(
            """
            CREATE TRIGGER reject_final_artifact
            BEFORE INSERT ON artifacts
            WHEN NEW.name = 'report'
            BEGIN
                SELECT RAISE(ABORT, 'simulated registry failure');
            END
            """
        )

    with pytest.raises(sqlite3.IntegrityError, match="simulated registry failure"):
        repository.publish_artifacts(
            job.job_id,
            {
                "selection": "generations/aabbccdd/analysis/selection.json",
                "edl": "generations/aabbccdd/analysis/edl.json",
                "report": "generations/aabbccdd/analysis/report.json",
                "render": "generations/aabbccdd/analysis/render.json",
                "highlight": "generations/aabbccdd/exports/highlight.mp4",
                "clip-0001": "generations/aabbccdd/clips/001-manual-0001.mp4",
            },
            generation_id="aabbccdd",
            review={"rallies": [{"start": 1.0, "end": 2.0}]},
            stale_generation_dirs=("generations/deadbeef",),
        )

    assert repository.list_artifacts(job.job_id) == {
        "clip-0001": "clips/old.mp4",
        "highlight": "exports/old.mp4",
    }
    assert repository.get(job.job_id).status == JobStatus.RENDERING
    assert repository.get(job.job_id).progress == 80
    assert repository.list_preparations(job.job_id) == ("generations/aabbccdd",)
    assert repository.list_cleanup(job.job_id) == ()


@pytest.mark.parametrize(
    "artifacts",
    [
        {
            "selection": "generations/aabbccdd/analysis/selection.json",
            "edl": "generations/aabbccdd/analysis/edl.json",
            "report": "generations/aabbccdd/analysis/report.json",
            "render": "generations/aabbccdd/analysis/render.json",
            "highlight": "generations/aabbccdd/exports/highlight.mp4",
        },
        {
            "selection": "generations/aabbccdd/analysis/selection.json",
            "edl": "generations/aabbccdd/analysis/edl.json",
            "report": "generations/aabbccdd/analysis/report.json",
            "render": "generations/aabbccdd/analysis/render.json",
            "highlight": "generations/aabbccdd/exports/highlight.mp4",
            "clip-0002": "generations/aabbccdd/clips/002-manual-0002.mp4",
        },
        {
            "selection": "generations/aabbccdd/analysis/selection.json",
            "edl": "generations/aabbccdd/analysis/edl.json",
            "report": "generations/aabbccdd/analysis/report.json",
            "render": "generations/aabbccdd/analysis/render.json",
            "highlight": "generations/aabbccdd/exports/highlight.mp4",
            "clip-0001": "generations/other/clips/001-manual-0001.mp4",
        },
        {
            "selection": "generations/aabbccdd/analysis/selection.json",
            "edl": "generations/aabbccdd/analysis/edl.json",
            "report": "generations/aabbccdd/analysis/report.json",
            "render": "generations/aabbccdd/analysis/render.json",
            "highlight": "generations/aabbccdd/exports/highlight.mp4",
            "clip-0001": "generations/aabbccdd/exports/highlight.mp4",
        },
    ],
    ids=["missing-clips", "noncontiguous-clips", "mixed-generations", "duplicate-path"],
)
def test_repository_rejects_structurally_incomplete_final_publication(
    artifacts: dict[str, str], tmp_path: Path
) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create("match.mp4", 60, ScoreWeights(multishot=1))
    repository.update_status(job.job_id, JobStatus.RENDERING, 80)

    with pytest.raises(ValueError):
        repository.publish_artifacts(
            job.job_id,
            artifacts,
            generation_id="aabbccdd",
            review={"rallies": [{"start": 1.0, "end": 2.0}]},
        )

    assert repository.get(job.job_id).status == JobStatus.RENDERING
    assert repository.list_artifacts(job.job_id) == {}


def test_repository_rejects_publication_outside_rendering_state(tmp_path: Path) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create("match.mp4", 60, ScoreWeights(multishot=1))
    artifacts = {
        "selection": "generations/aabbccdd/analysis/selection.json",
        "edl": "generations/aabbccdd/analysis/edl.json",
        "report": "generations/aabbccdd/analysis/report.json",
        "render": "generations/aabbccdd/analysis/render.json",
        "highlight": "generations/aabbccdd/exports/highlight.mp4",
        "clip-0001": "generations/aabbccdd/clips/001-manual-0001.mp4",
    }

    with pytest.raises(ValueError, match="rendering"):
        repository.publish_artifacts(
            job.job_id,
            artifacts,
            generation_id="aabbccdd",
            review={"rallies": [{"start": 1.0, "end": 2.0}]},
        )


def test_repository_requires_and_consumes_durable_generation_preparation(
    tmp_path: Path,
) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create("match.mp4", 60, ScoreWeights(multishot=1))
    repository.update_status(job.job_id, JobStatus.RENDERING, 80)
    artifacts = {
        "selection": "generations/aabbccdd/analysis/selection.json",
        "edl": "generations/aabbccdd/analysis/edl.json",
        "report": "generations/aabbccdd/analysis/report.json",
        "render": "generations/aabbccdd/analysis/render.json",
        "highlight": "generations/aabbccdd/exports/highlight.mp4",
        "clip-0001": "generations/aabbccdd/clips/001-manual-0001.mp4",
    }

    with pytest.raises(ValueError, match="preparation"):
        repository.publish_artifacts(
            job.job_id,
            artifacts,
            generation_id="aabbccdd",
            review={"rallies": [{"start": 1.0, "end": 2.0}]},
        )

    repository.queue_preparation(job.job_id, "generations/aabbccdd")
    repository.publish_artifacts(
        job.job_id,
        artifacts,
        generation_id="aabbccdd",
        review={"rallies": [{"start": 1.0, "end": 2.0}]},
    )

    assert repository.list_preparations(job.job_id) == ()
    assert repository.get(job.job_id).status == JobStatus.SUCCEEDED


def test_deletion_claim_is_idempotent_and_blocks_preparation_publication(
    tmp_path: Path,
) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create("match.mp4", 60, ScoreWeights(multishot=1))
    repository.update_status(job.job_id, JobStatus.RENDERING, 80)
    repository.queue_preparation(job.job_id, "generations/aabbccdd")

    assert repository.claim_generation_deletion(
        job.job_id, "generations/aabbccdd"
    )
    assert repository.claim_generation_deletion(
        job.job_id, "generations/aabbccdd"
    )
    with pytest.raises(ValueError, match="preparation"):
        repository.publish_artifacts(
            job.job_id,
            final_artifact_mapping("aabbccdd"),
            generation_id="aabbccdd",
            review={"rallies": [{"start": 1.0, "end": 2.0}]},
        )

    assert repository.list_artifacts(job.job_id) == {}
    assert repository.list_preparations(job.job_id) == ("generations/aabbccdd",)


@pytest.mark.parametrize("journal", ["preparation", "cleanup"])
def test_generation_deletion_claim_is_idempotent_for_each_journal(
    journal: str, tmp_path: Path
) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create("match.mp4", 60, ScoreWeights(multishot=1))
    relative = "generations/aabbccdd"
    if journal == "preparation":
        repository.queue_preparation(job.job_id, relative)
    else:
        repository.queue_cleanup(job.job_id, relative)

    assert repository.claim_generation_deletion(job.job_id, relative)
    assert repository.claim_generation_deletion(job.job_id, relative)


def test_cleanup_claim_prevents_generation_from_becoming_authoritative_again(
    tmp_path: Path,
) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create("match.mp4", 60, ScoreWeights(multishot=1))
    relative = "generations/aabbccdd"
    repository.queue_cleanup(job.job_id, relative)
    assert repository.claim_generation_deletion(job.job_id, relative)
    with pytest.raises(ValueError, match="deletion"):
        repository.queue_preparation(job.job_id, relative)
    with repository._connection:
        repository._connection.execute(
            """
            INSERT INTO generation_preparation (job_id, relative_dir)
            VALUES (?, ?)
            """,
            (job.job_id, relative),
        )
    repository.update_status(job.job_id, JobStatus.RENDERING, 80)

    with pytest.raises(ValueError, match="preparation"):
        repository.publish_artifacts(
            job.job_id,
            final_artifact_mapping("aabbccdd"),
            generation_id="aabbccdd",
            review={"rallies": [{"start": 1.0, "end": 2.0}]},
        )

    assert repository.list_artifacts(job.job_id) == {}


def test_database_deletion_claim_wins_atomic_race_against_publication(
    tmp_path: Path,
) -> None:
    database = tmp_path / "jobs.sqlite3"
    claim_repository = JobRepository(database)
    job = claim_repository.create("match.mp4", 60, ScoreWeights(multishot=1))
    claim_repository.update_status(job.job_id, JobStatus.RENDERING, 80)
    claim_repository.queue_preparation(job.job_id, "generations/aabbccdd")
    claim_repository.publish_artifacts(
        job.job_id,
        final_artifact_mapping("aabbccdd"),
        generation_id="aabbccdd",
        review={"rallies": [{"start": 1.0, "end": 2.0}]},
    )
    claim_repository.update_status(job.job_id, JobStatus.RENDERING, 80)
    claim_repository.queue_preparation(job.job_id, "generations/deadbeef")
    publish_repository = JobRepository(database)
    claim_holds_writer = Event()
    allow_claim_commit = Event()
    publication_attempted_write = Event()

    def pause_claim() -> int:
        claim_holds_writer.set()
        assert allow_claim_commit.wait(5), "claim commit barrier timed out"
        return 1

    claim_repository._connection.create_function("pause_claim", 0, pause_claim)
    with claim_repository._connection:
        claim_repository._connection.execute(
            f"""
            CREATE TRIGGER pause_generation_claim
            BEFORE UPDATE OF deletion_claimed ON generation_preparation
            WHEN OLD.job_id = '{job.job_id}'
              AND OLD.relative_dir = 'generations/deadbeef'
              AND OLD.deletion_claimed = 0 AND NEW.deletion_claimed = 1
            BEGIN
                SELECT pause_claim();
            END
            """
        )

    def trace_publication(statement: str) -> None:
        normalized = statement.strip().upper()
        if normalized.startswith(("BEGIN IMMEDIATE", "DELETE FROM ARTIFACTS")):
            publication_attempted_write.set()

    publish_repository._connection.set_trace_callback(trace_publication)
    with ThreadPoolExecutor(max_workers=2) as executor:
        claim = executor.submit(
            claim_repository.claim_generation_deletion,
            job.job_id,
            "generations/deadbeef",
        )
        assert claim_holds_writer.wait(5), "claim never acquired deletion write"
        publication = executor.submit(
            publish_repository.publish_artifacts,
            job.job_id,
            final_artifact_mapping("deadbeef"),
            generation_id="deadbeef",
            review={"rallies": [{"start": 2.0, "end": 3.0}]},
            stale_generation_dirs=("generations/aabbccdd",),
        )
        assert publication_attempted_write.wait(5), "publication never attempted write"
        allow_claim_commit.set()
        assert claim.result(timeout=5)
        with pytest.raises(ValueError, match="preparation"):
            publication.result(timeout=5)


def test_database_publication_wins_atomic_race_against_deletion_claim(
    tmp_path: Path,
) -> None:
    database = tmp_path / "jobs.sqlite3"
    publish_repository = JobRepository(database)
    job = publish_repository.create("match.mp4", 60, ScoreWeights(multishot=1))
    publish_repository.update_status(job.job_id, JobStatus.RENDERING, 80)
    publish_repository.queue_preparation(job.job_id, "generations/aabbccdd")
    publish_repository.publish_artifacts(
        job.job_id,
        final_artifact_mapping("aabbccdd"),
        generation_id="aabbccdd",
        review={"rallies": [{"start": 1.0, "end": 2.0}]},
    )
    publish_repository.update_status(job.job_id, JobStatus.RENDERING, 80)
    publish_repository.queue_preparation(job.job_id, "generations/deadbeef")
    claim_repository = JobRepository(database)
    publication_holds_writer = Event()
    allow_publication_commit = Event()
    claim_attempted_write = Event()

    def pause_publication() -> int:
        publication_holds_writer.set()
        assert allow_publication_commit.wait(5), "publication commit barrier timed out"
        return 1

    publish_repository._connection.create_function(
        "pause_publication", 0, pause_publication
    )
    with publish_repository._connection:
        publish_repository._connection.execute(
            f"""
            CREATE TRIGGER pause_generation_publication
            BEFORE DELETE ON artifacts
            WHEN OLD.job_id = '{job.job_id}'
            BEGIN
                SELECT pause_publication();
            END
            """
        )

    def trace_claim(statement: str) -> None:
        normalized = statement.strip().upper()
        if normalized.startswith(
            (
                "BEGIN IMMEDIATE",
                "UPDATE GENERATION_PREPARATION SET DELETION_CLAIMED",
            )
        ):
            claim_attempted_write.set()

    claim_repository._connection.set_trace_callback(trace_claim)
    with ThreadPoolExecutor(max_workers=2) as executor:
        publication = executor.submit(
            publish_repository.publish_artifacts,
            job.job_id,
            final_artifact_mapping("deadbeef"),
            generation_id="deadbeef",
            review={"rallies": [{"start": 2.0, "end": 3.0}]},
            stale_generation_dirs=("generations/aabbccdd",),
        )
        assert publication_holds_writer.wait(5), "publication never acquired write"
        claim = executor.submit(
            claim_repository.claim_generation_deletion,
            job.job_id,
            "generations/deadbeef",
        )
        assert claim_attempted_write.wait(5), "claim never attempted deletion write"
        allow_publication_commit.set()
        publication.result(timeout=5)
        assert not claim.result(timeout=5)

    assert publish_repository.list_artifacts(job.job_id) == final_artifact_mapping(
        "deadbeef"
    )


def test_cleanup_claim_wins_atomic_race_against_new_preparation_queue(
    tmp_path: Path,
) -> None:
    database = tmp_path / "jobs.sqlite3"
    claim_repository = JobRepository(database)
    job = claim_repository.create("match.mp4", 60, ScoreWeights(multishot=1))
    relative = "generations/aabbccdd"
    claim_repository.queue_cleanup(job.job_id, relative)
    prepare_repository = JobRepository(database)
    claim_holds_writer = Event()
    allow_claim_commit = Event()
    preparation_attempted_write = Event()

    def pause_claim() -> int:
        claim_holds_writer.set()
        assert allow_claim_commit.wait(5), "claim commit barrier timed out"
        return 1

    claim_repository._connection.create_function("pause_claim", 0, pause_claim)
    with claim_repository._connection:
        claim_repository._connection.execute(
            f"""
            CREATE TRIGGER pause_preparation_claim
            BEFORE UPDATE OF deletion_claimed ON generation_cleanup
            WHEN OLD.job_id = '{job.job_id}'
              AND OLD.relative_dir = '{relative}'
              AND OLD.deletion_claimed = 0 AND NEW.deletion_claimed = 1
            BEGIN
                SELECT pause_claim();
            END
            """
        )

    def trace_preparation(statement: str) -> None:
        if statement.strip().upper().startswith(
            ("BEGIN IMMEDIATE", "INSERT INTO GENERATION_PREPARATION")
        ):
            preparation_attempted_write.set()

    prepare_repository._connection.set_trace_callback(trace_preparation)
    with ThreadPoolExecutor(max_workers=2) as executor:
        claim = executor.submit(
            claim_repository.claim_generation_deletion, job.job_id, relative
        )
        assert claim_holds_writer.wait(5), "claim never acquired deletion write"
        preparation = executor.submit(
            prepare_repository.queue_preparation, job.job_id, relative
        )
        assert preparation_attempted_write.wait(5), "preparation never attempted write"
        allow_claim_commit.set()
        assert claim.result(timeout=5)
        with pytest.raises(ValueError, match="deletion"):
            preparation.result(timeout=5)

    assert claim_repository.list_preparations(job.job_id) == ()


def test_claimed_generation_rejects_new_ambiguous_artifact_ownership(
    tmp_path: Path,
) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create("match.mp4", 60, ScoreWeights(multishot=1))
    relative = "generations/aabbccdd"
    repository.queue_cleanup(job.job_id, relative)
    assert repository.claim_generation_deletion(job.job_id, relative)

    with pytest.raises(ValueError, match="deletion"):
        repository.register_artifact(
            job.job_id, "uncertain", f"{relative}/analysis/partial.json"
        )

    assert repository.list_artifacts(job.job_id) == {}


def test_deletion_claim_wins_atomic_race_against_artifact_registration(
    tmp_path: Path,
) -> None:
    database = tmp_path / "jobs.sqlite3"
    claim_repository = JobRepository(database)
    job = claim_repository.create("match.mp4", 60, ScoreWeights(multishot=1))
    relative = "generations/aabbccdd"
    claim_repository.queue_cleanup(job.job_id, relative)
    register_repository = JobRepository(database)
    claim_holds_writer = Event()
    allow_claim_commit = Event()
    registration_attempted_write = Event()

    def pause_claim() -> int:
        claim_holds_writer.set()
        assert allow_claim_commit.wait(5), "claim commit barrier timed out"
        return 1

    claim_repository._connection.create_function("pause_claim", 0, pause_claim)
    with claim_repository._connection:
        claim_repository._connection.execute(
            f"""
            CREATE TRIGGER pause_registration_claim
            BEFORE UPDATE OF deletion_claimed ON generation_cleanup
            WHEN OLD.job_id = '{job.job_id}'
              AND OLD.relative_dir = '{relative}'
              AND OLD.deletion_claimed = 0 AND NEW.deletion_claimed = 1
            BEGIN
                SELECT pause_claim();
            END
            """
        )

    def trace_registration(statement: str) -> None:
        if statement.strip().upper().startswith(
            ("BEGIN IMMEDIATE", "INSERT INTO ARTIFACTS")
        ):
            registration_attempted_write.set()

    register_repository._connection.set_trace_callback(trace_registration)
    with ThreadPoolExecutor(max_workers=2) as executor:
        claim = executor.submit(
            claim_repository.claim_generation_deletion, job.job_id, relative
        )
        assert claim_holds_writer.wait(5), "claim never acquired deletion write"
        registration = executor.submit(
            register_repository.register_artifact,
            job.job_id,
            "uncertain",
            f"{relative}/analysis/partial.json",
        )
        assert registration_attempted_write.wait(5), "registration never attempted write"
        allow_claim_commit.set()
        assert claim.result(timeout=5)
        with pytest.raises(ValueError, match="deletion"):
            registration.result(timeout=5)

    assert claim_repository.list_artifacts(job.job_id) == {}


def test_claimed_generation_is_retained_if_artifact_authority_becomes_ambiguous(
    tmp_path: Path,
) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create("match.mp4", 60, ScoreWeights(multishot=1))
    relative = "generations/aabbccdd"
    repository.queue_cleanup(job.job_id, relative)
    assert repository.claim_generation_deletion(job.job_id, relative)
    with repository._connection:
        repository._connection.execute(
            """
            INSERT INTO artifacts (job_id, name, relative_path) VALUES (?, ?, ?)
            """,
            (job.job_id, "corrupt", f"{relative}/analysis/partial.json"),
        )

    assert not repository.claim_generation_deletion(job.job_id, relative)
    assert repository.list_cleanup(job.job_id) == (relative,)


@pytest.mark.parametrize("authority", ["complete", "ambiguous"])
def test_current_or_uncertain_generation_authority_prevents_deletion_claim(
    authority: str, tmp_path: Path
) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create("match.mp4", 60, ScoreWeights(multishot=1))
    relative = "generations/aabbccdd"
    if authority == "complete":
        repository.update_status(job.job_id, JobStatus.RENDERING, 80)
        repository.queue_preparation(job.job_id, relative)
        repository.publish_artifacts(
            job.job_id,
            final_artifact_mapping("aabbccdd"),
            generation_id="aabbccdd",
            review={"rallies": [{"start": 1.0, "end": 2.0}]},
        )
    else:
        repository.register_artifact(
            job.job_id, "uncertain", "generations/aabbccdd/analysis/partial.json"
        )
    repository.queue_cleanup(job.job_id, relative)

    assert not repository.claim_generation_deletion(job.job_id, relative)
    assert repository.list_cleanup(job.job_id) == (relative,)


@pytest.mark.parametrize(
    "journal_table", ["generation_preparation", "generation_cleanup"]
)
def test_legacy_generation_journal_schema_gains_deletion_claim_on_reopen(
    journal_table: str, tmp_path: Path
) -> None:
    database = tmp_path / "jobs.sqlite3"
    repository = JobRepository(database)
    job = repository.create("match.mp4", 60, ScoreWeights(multishot=1))
    relative = "generations/aabbccdd"
    if journal_table == "generation_preparation":
        repository.queue_preparation(job.job_id, relative)
    else:
        repository.queue_cleanup(job.job_id, relative)
    repository.close()
    connection = sqlite3.connect(database)
    connection.execute("PRAGMA foreign_keys=OFF")
    connection.execute(f"ALTER TABLE {journal_table} RENAME TO legacy_journal")
    connection.execute(
        f"""
        CREATE TABLE {journal_table} (
            job_id TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,
            relative_dir TEXT NOT NULL,
            PRIMARY KEY (job_id, relative_dir)
        )
        """
    )
    connection.execute(
        f"INSERT INTO {journal_table} (job_id, relative_dir) "
        "SELECT job_id, relative_dir FROM legacy_journal"
    )
    connection.execute("DROP TABLE legacy_journal")
    connection.commit()
    connection.close()

    reopened = JobRepository(database)

    assert reopened.claim_generation_deletion(job.job_id, relative)


@pytest.mark.parametrize(
    "preserved_path",
    [
        "generations/deadbeef/analysis/notes.json",
        "generations/archive/notes.json",
    ],
    ids=["different-valid-generation", "generations-namespace"],
)
def test_repository_rejects_preserved_artifacts_in_any_generations_namespace(
    preserved_path: str, tmp_path: Path
) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create("match.mp4", 60, ScoreWeights(multishot=1))
    repository.update_status(job.job_id, JobStatus.RENDERING, 80)
    artifacts = {
        "selection": "generations/aabbccdd/analysis/selection.json",
        "edl": "generations/aabbccdd/analysis/edl.json",
        "report": "generations/aabbccdd/analysis/report.json",
        "render": "generations/aabbccdd/analysis/render.json",
        "highlight": "generations/aabbccdd/exports/highlight.mp4",
        "clip-0001": "generations/aabbccdd/clips/001-manual-0001.mp4",
        "notes": preserved_path,
    }

    with pytest.raises(ValueError, match="generations namespace"):
        repository.publish_artifacts(
            job.job_id,
            artifacts,
            generation_id="aabbccdd",
            review={"rallies": [{"start": 1.0, "end": 2.0}]},
        )

    assert repository.list_artifacts(job.job_id) == {}
    assert repository.get(job.job_id).status == JobStatus.RENDERING


def test_publication_atomically_persists_review_and_cleanup_journal(
    tmp_path: Path,
) -> None:
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    job = repository.create("match.mp4", 60, ScoreWeights(multishot=1))
    repository.update_review(job.job_id, {"boundary_edits": [{"rally_id": "old"}]})
    repository.update_status(job.job_id, JobStatus.RENDERING, 80)
    repository.queue_preparation(job.job_id, "generations/aabbccdd")
    artifacts = {
        "selection": "generations/aabbccdd/analysis/selection.json",
        "edl": "generations/aabbccdd/analysis/edl.json",
        "report": "generations/aabbccdd/analysis/report.json",
        "render": "generations/aabbccdd/analysis/render.json",
        "highlight": "generations/aabbccdd/exports/highlight.mp4",
        "clip-0001": "generations/aabbccdd/clips/001-manual-0001.mp4",
    }
    final_review = {"rallies": [{"start": 1.25, "end": 2.5}]}

    repository.publish_artifacts(
        job.job_id,
        artifacts,
        generation_id="aabbccdd",
        review=final_review,
        stale_generation_dirs=("generations/deadbeef",),
    )

    assert repository.get(job.job_id).status == JobStatus.SUCCEEDED
    assert repository.get_review(job.job_id) == final_review
    assert repository.list_cleanup(job.job_id) == ("generations/deadbeef",)
