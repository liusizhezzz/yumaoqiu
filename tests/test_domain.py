from __future__ import annotations

import pytest

from badminton_highlight.domain import (
    FeatureVector,
    JobStatus,
    Rally,
    ScoreWeights,
    Selection,
    SignalEvent,
    TimeRange,
)


def test_time_range_rejects_empty_duration() -> None:
    with pytest.raises(ValueError, match="end must be greater"):
        TimeRange(2.0, 2.0)


def test_time_range_uses_seconds_and_half_open_bounds() -> None:
    interval = TimeRange(1.5, 4.0)

    assert interval.start == 1.5
    assert interval.end == 4.0
    assert interval.duration == 2.5


@pytest.mark.parametrize("start, end", [(float("nan"), 1.0), (0.0, float("inf"))])
def test_time_range_rejects_non_finite_bounds(start: float, end: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        TimeRange(start, end)


def test_weights_normalize() -> None:
    result = ScoreWeights(
        multishot=2,
        smash=2,
        movement=1,
        shuttle_speed=0,
        transition=0,
        placement=0,
    ).normalized()

    assert result.multishot == pytest.approx(0.4)
    assert result.movement == pytest.approx(0.2)


def test_weights_reject_negative_and_all_zero_values() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        ScoreWeights(multishot=-1).normalized()
    with pytest.raises(ValueError, match="greater than zero"):
        ScoreWeights().normalized()


@pytest.mark.parametrize("weight", [float("nan"), float("inf"), float("-inf")])
def test_weights_reject_non_finite_values(weight: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        ScoreWeights(multishot=weight).normalized()


def test_missing_feature_is_not_fake_zero() -> None:
    vector = FeatureVector("r1", 4.0, {"shuttle_speed": None}, {"shuttle_speed": 0.0})

    assert vector.values["shuttle_speed"] is None


def test_feature_vector_mappings_cannot_be_mutated_through_input_dicts() -> None:
    values = {"shuttle_speed": None}
    reliability = {"shuttle_speed": 0.0}
    vector = FeatureVector("r1", 4.0, values, reliability)

    values["shuttle_speed"] = 50.0
    reliability["shuttle_speed"] = 1.0

    assert vector.values["shuttle_speed"] is None
    assert vector.reliability["shuttle_speed"] == 0.0
    with pytest.raises(TypeError):
        vector.values["shuttle_speed"] = 50.0  # type: ignore[index]


def test_domain_records_preserve_downstream_contract_data() -> None:
    interval = TimeRange(2.0, 8.0)
    event = SignalEvent("smash", 3.0, 0.9, actor_id="player-a", value=210.0, source="vision")
    rally = Rally("r1", interval, 0.85, (3.0, 5.0), ("sustained exchange",))
    selection = Selection("s1", "r1", interval, 0.92, ("high score",))

    assert event.time_s == 3.0
    assert rally.interval.duration == 6.0
    assert selection.rally_id == "r1"


def test_job_status_exactly_matches_v1_lifecycle() -> None:
    assert {status.value for status in JobStatus} == {
        "queued",
        "preprocessing",
        "analyzing",
        "review_ready",
        "rendering",
        "succeeded",
        "failed",
        "cancelled",
    }
