from __future__ import annotations

import json

import pytest

from badminton_highlight.cli import main
from badminton_highlight.domain import TimeRange
from badminton_highlight.evaluation import (
    ValidationSummary,
    evaluate_rallies,
    retained_idle_ratio,
    top_k_acceptance_rate,
)


def test_rally_metrics_report_recall_and_boundary_errors() -> None:
    result = evaluate_rallies(
        (TimeRange(1, 3), TimeRange(5, 8)),
        (TimeRange(0.8, 3.2), TimeRange(5.4, 8.2)),
        0.5,
    )

    assert result.recall == 1.0
    assert result.boundary_median_abs_error_s == pytest.approx(0.2)
    assert result.boundary_p90_abs_error_s == pytest.approx(0.4)
    assert result.truth_count == 2
    assert result.prediction_count == 2
    assert result.matched_count == 2


def test_rally_matching_maximizes_total_iou_instead_of_taking_best_edge_greedily() -> None:
    # A global highest-IoU greedy match consumes prediction 0 for truth 0,
    # leaving truth 1 unmatched. The maximum-weight one-to-one assignment
    # instead uses (truth 0, prediction 1) and (truth 1, prediction 0).
    result = evaluate_rallies(
        (TimeRange(0, 10), TimeRange(2, 12)),
        (TimeRange(1, 11), TimeRange(0, 7)),
        0.6,
    )

    assert result.recall == 1.0
    assert result.matched_count == 2


def test_only_pairs_at_or_above_iou_threshold_are_matches() -> None:
    result = evaluate_rallies((TimeRange(0, 2),), (TimeRange(1, 3),), 0.5)

    assert result.recall == 0.0
    assert result.matched_count == 0
    assert result.boundary_median_abs_error_s is None
    assert result.boundary_p90_abs_error_s is None


def test_empty_truth_is_not_evaluated_instead_of_perfect_or_zero_recall() -> None:
    result = evaluate_rallies((), (TimeRange(1, 2),), 0.5)

    assert result.status == "not_evaluated"
    assert result.recall is None
    assert result.boundary_median_abs_error_s is None
    assert result.boundary_p90_abs_error_s is None


def test_retained_idle_ratio_uses_union_intersection_without_double_counting() -> None:
    result = retained_idle_ratio(
        (TimeRange(0, 10), TimeRange(20, 30)),
        (TimeRange(2, 5), TimeRange(4, 8), TimeRange(28, 35)),
    )

    assert result == pytest.approx(0.4)


def test_retained_idle_ratio_without_idle_truth_is_not_evaluated() -> None:
    assert retained_idle_ratio((TimeRange(0, 10),), None) is None


def test_top_ten_acceptance_uses_available_ranked_labels_only() -> None:
    assert top_k_acceptance_rate((True, False, True), k=10) == pytest.approx(2 / 3)
    assert top_k_acceptance_rate(None, k=10) is None


def test_code_success_does_not_promote_sample_or_browser_gate() -> None:
    result = ValidationSummary(True, None, False, False)

    assert result.code_gate == "passed"
    assert result.sample_gate == "not_evaluated"
    assert result.browser_gate == "not_evaluated"
    assert result.cloud_gate == "out_of_scope"


def test_evaluate_cli_reads_time_ranges_and_emits_machine_json(
    tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    truth = tmp_path / "truth.json"
    predictions = tmp_path / "predictions.json"
    truth.write_text(
        json.dumps({"rallies": [{"start": 1, "end": 3}, {"start": 5, "end": 8}]}),
        encoding="utf-8",
    )
    predictions.write_text(
        json.dumps(
            {
                "rallies": [
                    {"start": 0.8, "end": 3.2},
                    {"start": 5.4, "end": 8.2},
                ]
            }
        ),
        encoding="utf-8",
    )

    exit_code = main(
        [
            "evaluate",
            "--truth",
            str(truth),
            "--predictions",
            str(predictions),
            "--iou-threshold",
            "0.5",
        ]
    )
    payload = json.loads(capsys.readouterr().out)

    assert exit_code == 0
    assert payload["rally_metrics"]["status"] == "evaluated"
    assert payload["rally_metrics"]["recall"] == 1.0
    assert payload["rally_metrics"]["boundary_p90_abs_error_s"] == pytest.approx(0.4)


def test_evaluate_cli_marks_missing_human_truth_not_evaluated(
    tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    predictions = tmp_path / "predictions.json"
    predictions.write_text(
        json.dumps({"rallies": [{"start": 1, "end": 3}]}), encoding="utf-8"
    )

    exit_code = main(["evaluate", "--predictions", str(predictions)])
    payload = json.loads(capsys.readouterr().out)

    assert exit_code == 0
    assert payload["rally_metrics"] == {
        "status": "not_evaluated",
        "reason": "human rally truth was not provided",
        "recall": None,
        "boundary_median_abs_error_s": None,
        "boundary_p90_abs_error_s": None,
    }


def test_evaluate_cli_reports_optional_idle_and_acceptance_metrics(
    tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    predictions = tmp_path / "predictions.json"
    retained = tmp_path / "retained.json"
    idle_truth = tmp_path / "idle.json"
    acceptance = tmp_path / "acceptance.json"
    predictions.write_text(json.dumps({"rallies": []}), encoding="utf-8")
    retained.write_text(
        json.dumps({"ranges": [{"start": 0, "end": 10}]}), encoding="utf-8"
    )
    idle_truth.write_text(
        json.dumps({"ranges": [{"start": 2, "end": 3}]}), encoding="utf-8"
    )
    acceptance.write_text(
        json.dumps({"accepted": [True, False, True]}), encoding="utf-8"
    )

    exit_code = main(
        [
            "evaluate",
            "--predictions",
            str(predictions),
            "--retained",
            str(retained),
            "--idle-truth",
            str(idle_truth),
            "--acceptance-labels",
            str(acceptance),
        ]
    )
    payload = json.loads(capsys.readouterr().out)

    assert exit_code == 0
    assert payload["retained_idle_ratio"] == {"status": "evaluated", "value": 0.1}
    assert payload["top_10_acceptance_rate"] == {
        "status": "evaluated",
        "value": pytest.approx(2 / 3),
        "labeled_count": 3,
    }
