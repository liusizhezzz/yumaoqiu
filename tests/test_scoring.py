from __future__ import annotations

import pytest

from badminton_highlight.domain import (
    DEFAULT_SCORE_WEIGHTS,
    FeatureVector,
    ScoreWeights,
)
from badminton_highlight.scoring import (
    DurationSelection,
    ScoredRally,
    score_features,
    select_for_duration,
)


def feature(
    rally_id: str,
    *,
    duration_s: float = 5.0,
    multishot: float | None = None,
    shuttle_speed: float | None = None,
    multishot_reliability: float = 1.0,
    shuttle_speed_reliability: float = 1.0,
) -> FeatureVector:
    return FeatureVector(
        rally_id,
        duration_s,
        {"multishot": multishot, "shuttle_speed": shuttle_speed},
        {
            "multishot": multishot_reliability,
            "shuttle_speed": shuttle_speed_reliability,
        },
    )


def scored(
    rally_id: str,
    duration_s: float,
    score: float,
    source_start_s: float,
    type_tags: tuple[str, ...] = (),
) -> ScoredRally:
    return ScoredRally(rally_id, duration_s, score, source_start_s, type_tags)


def test_missing_shuttle_is_reweighted_not_zeroed() -> None:
    weights = ScoreWeights(multishot=0.5, shuttle_speed=0.5)

    result = score_features(
        (
            feature("a", multishot=9, shuttle_speed=None),
            feature("b", multishot=2, shuttle_speed=12),
        ),
        weights,
    )

    by_id = {rally.rally_id: rally for rally in result}
    assert by_id["a"].score == pytest.approx(1.0)
    assert by_id["b"].score == pytest.approx(0.75)
    assert "shuttle_speed unavailable" in by_id["a"].warnings


def test_score_uses_within_match_rank_percentiles_and_reliability() -> None:
    weights = ScoreWeights(multishot=0.5, shuttle_speed=0.5)

    result = score_features(
        (
            feature("low", multishot=1, shuttle_speed=30),
            feature(
                "high",
                multishot=9,
                shuttle_speed=10,
                shuttle_speed_reliability=0.25,
            ),
        ),
        weights,
    )

    by_id = {rally.rally_id: rally for rally in result}
    assert by_id["low"].score == pytest.approx(0.75)
    assert by_id["high"].score == pytest.approx(0.9)


def test_zero_reliability_value_does_not_pollute_percentile_corpus() -> None:
    result = score_features(
        (
            feature("valid", multishot=1),
            feature("unreliable-outlier", multishot=100, multishot_reliability=0),
        ),
        ScoreWeights(multishot=1),
    )

    by_id = {rally.rally_id: rally for rally in result}
    assert by_id["valid"].percentiles["multishot"] == pytest.approx(1.0)
    assert by_id["valid"].score == pytest.approx(1.0)
    assert by_id["unreliable-outlier"].percentiles["multishot"] is None


def test_zero_reliability_nonfinite_value_is_excluded_but_reliability_must_be_finite() -> None:
    result = score_features(
        (
            feature("valid", multishot=1),
            feature("unreliable", multishot=float("inf"), multishot_reliability=0),
        ),
        ScoreWeights(multishot=1),
    )
    assert result[0].score == pytest.approx(1.0)

    with pytest.raises(ValueError, match="reliability must be between 0 and 1"):
        score_features(
            (feature("invalid", multishot=1, multishot_reliability=float("nan")),),
            ScoreWeights(multishot=1),
        )


def test_default_weights_are_explicit_and_match_comprehensive_preset() -> None:
    assert DEFAULT_SCORE_WEIGHTS == ScoreWeights(
        multishot=0.25,
        smash=0.20,
        movement=0.15,
        shuttle_speed=0.20,
        transition=0.15,
        placement=0.05,
    )
    assert score_features((feature("a", multishot=1),), ScoreWeights()) == score_features(
        (feature("a", multishot=1),), DEFAULT_SCORE_WEIGHTS
    )


def test_no_usable_feature_is_explicitly_low_confidence() -> None:
    result = score_features(
        (feature("a", multishot=None, shuttle_speed=None),),
        ScoreWeights(multishot=1),
    )

    assert result[0].score == 0.0
    assert result[0].confidence == 0.0
    assert "no usable scoring features; low confidence" in result[0].warnings


def test_duration_selection_prefers_closer_complete_rallies() -> None:
    result = select_for_duration(
        (scored("a", 7, 0.9, 10), scored("b", 5, 0.8, 20), scored("c", 4, 0.7, 30)),
        10,
    )

    assert isinstance(result, DurationSelection)
    assert result.rally_ids == ("b", "c")
    assert result.total_duration_s == pytest.approx(9.0)


def test_duration_selection_prefers_not_exceeding_on_equal_difference() -> None:
    result = select_for_duration(
        (scored("under", 9, 0.1, 20), scored("over", 11, 1.0, 10)),
        10,
    )

    assert result.rally_ids == ("under",)


def test_duration_selection_breaks_later_ties_by_score_then_diversity() -> None:
    result = select_for_duration(
        (
            scored("smash-a", 5, 0.8, 30, ("smash",)),
            scored("smash-b", 5, 0.8, 20, ("smash",)),
            scored("defence", 5, 0.8, 10, ("defence",)),
            scored("low", 10, 1.0, 40, ("transition",)),
        ),
        10,
    )

    assert result.rally_ids == ("defence", "smash-b")
    assert result.total_score == pytest.approx(1.6)
    assert result.type_diversity == 2


def test_duration_selection_quantizes_half_up_to_tenths() -> None:
    result = select_for_duration(
        (scored("a", 0.15, 0.9, 4), scored("b", 0.14, 0.8, 2)),
        0.2,
    )

    assert result.rally_ids == ("a",)
    assert result.total_duration_s == pytest.approx(0.15)


def test_positive_sub_tick_duration_still_occupies_one_tick() -> None:
    result = select_for_duration((scored("tiny", 0.04, 0.9, 1),), 0.04)

    assert result.rally_ids == ("tiny",)


def test_duration_selection_handles_empty_input_and_rejects_nonpositive_target() -> None:
    result = select_for_duration((), 10)

    assert isinstance(result, DurationSelection)
    assert result.rallies == ()
    assert result.rally_ids == ()
    assert result.total_duration_s == 0.0
    assert result.total_score == 0.0
    assert result.type_diversity == 0
    assert not hasattr(result, "rally_id")
    assert not hasattr(result, "interval")
    with pytest.raises(ValueError, match="target duration must be positive"):
        select_for_duration((), 0)


def test_duration_selection_returns_source_order() -> None:
    result = select_for_duration(
        (scored("late", 5, 0.9, 20), scored("early", 5, 0.8, 10)),
        10,
    )

    assert result.rally_ids == ("early", "late")
    assert result.rallies[0].source_start_s == 10


def test_duration_selection_uses_source_time_for_complete_tie_not_input_order() -> None:
    result = select_for_duration(
        (
            scored("late", 10, 0.8, 20, ("smash",)),
            scored("early", 10, 0.8, 10, ("defence",)),
        ),
        10,
    )

    assert result.rally_ids == ("early",)


def test_reliable_within_match_percentiles_create_tags_and_readable_reasons() -> None:
    features = (
        FeatureVector(
            "steady",
            8.0,
            {"multishot": 2.0, "smash": 1.0, "movement": 1.0},
            {"multishot": 1.0, "smash": 1.0, "movement": 1.0},
        ),
        FeatureVector(
            "attack",
            8.0,
            {"multishot": 8.0, "smash": 9.0, "movement": 7.0},
            {"multishot": 1.0, "smash": 0.9, "movement": 0.8},
        ),
    )

    scored = score_features(features, ScoreWeights(multishot=1, smash=1, movement=1))
    attack = next(rally for rally in scored if rally.rally_id == "attack")

    assert {"multishot", "smash"}.issubset(set(attack.type_tags))
    assert len(attack.reasons) >= 2
    assert any("within-video" in reason for reason in attack.reasons)


def test_insufficient_evidence_reasons_are_honest_without_percentile_claims() -> None:
    scored = score_features(
        (FeatureVector("unknown", 4.0, {"smash": None}, {"smash": 0.0}),),
        ScoreWeights(smash=1),
    )[0]

    assert scored.type_tags == ()
    assert len(scored.reasons) >= 2
    assert any("insufficient evidence" in reason for reason in scored.reasons)
    assert all("percentile" not in reason for reason in scored.reasons)
