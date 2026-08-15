from __future__ import annotations

from itertools import pairwise

import pytest

from badminton_highlight.domain import SignalEvent
from badminton_highlight.rally import RallyConfig, segment_rallies


def hit(time_s: float, actor_id: str) -> SignalEvent:
    return SignalEvent("confirmed_hit", time_s, 0.8, actor_id, source="fusion")


def test_missing_shuttle_does_not_end_rally() -> None:
    events = (
        hit(2.0, "near"),
        hit(2.7, "far"),
        SignalEvent("shuttle_missing", 3.0, 1, source="shuttle"),
        hit(3.5, "near"),
        hit(4.2, "far"),
    )

    rallies = segment_rallies(events, RallyConfig(), 8.0)

    assert len(rallies) == 1
    assert len(rallies[0].hit_times) == 4


def test_pickup_after_single_swing_is_rejected() -> None:
    events = (
        hit(2.0, "near"),
        SignalEvent("pickup", 2.4, 0.9, "near", source="motion"),
    )

    assert segment_rallies(events, RallyConfig(), 4.0) == ()


def test_new_hit_reopens_end_candidate() -> None:
    events = (hit(1.0, "near"), hit(1.7, "far"), hit(2.8, "near"), hit(3.4, "far"))

    rallies = segment_rallies(events, RallyConfig(), 6.0)

    assert len(rallies) == 1
    assert rallies[0].hit_times == (1.0, 1.7, 2.8, 3.4)


def test_hit_at_silence_deadline_reopens_same_rally() -> None:
    events = (hit(1.0, "near"), hit(1.6, "far"), hit(2.8, "near"))

    rallies = segment_rallies(events, RallyConfig(), 5.0)

    assert len(rallies) == 1
    assert rallies[0].hit_times == (1.0, 1.6, 2.8)


def test_hit_between_silence_and_max_gap_reopens_same_rally() -> None:
    events = (hit(1.0, "near"), hit(1.6, "far"), hit(3.0, "near"))

    rallies = segment_rallies(events, RallyConfig(), 5.0)

    assert len(rallies) == 1
    assert rallies[0].hit_times == (1.0, 1.6, 3.0)


def test_hit_after_max_gap_starts_a_new_rally() -> None:
    events = (hit(1.0, "near"), hit(1.6, "far"), hit(4.0, "near"), hit(4.5, "far"))

    rallies = segment_rallies(events, RallyConfig(), 7.0)

    assert [rally.hit_times for rally in rallies] == [(1.0, 1.6), (4.0, 4.5)]


def test_pickup_accelerates_active_rally_confirmation() -> None:
    events = (
        hit(1.0, "near"),
        hit(1.6, "far"),
        SignalEvent("pickup", 1.9, 0.9, "near", source="motion"),
    )

    rallies = segment_rallies(events, RallyConfig(), 2.0)

    assert len(rallies) == 1


def test_pickup_after_silence_deadline_cannot_extend_rally() -> None:
    events = (
        hit(1.0, "near"),
        hit(1.6, "far"),
        SignalEvent("pickup", 4.0, 0.9, "near", source="motion"),
    )

    rally = segment_rallies(events, RallyConfig(), 6.0)[0]

    assert rally.interval.end == 3.3  # 1.6 hit + 1.2 silence + 0.5 post-roll
    assert rally.reasons[0] == "end_silence"


def test_rally_clip_is_clamped_to_video_boundaries() -> None:
    events = (hit(0.1, "near"), hit(0.4, "far"), hit(4.6, "near"), hit(4.9, "far"))

    rallies = segment_rallies(events, RallyConfig(), 5.0)

    assert rallies[0].interval.start == 0.0
    assert rallies[-1].interval.end == 5.0


def test_invalid_config_and_unsorted_events_are_rejected() -> None:
    try:
        RallyConfig(min_hits=0)
    except ValueError as error:
        assert "min_hits" in str(error)
    else:
        raise AssertionError("min_hits=0 must be rejected")

    try:
        segment_rallies((hit(2.0, "near"), hit(1.0, "far")), RallyConfig(), 3.0)
    except ValueError as error:
        assert "monotonic" in str(error)
    else:
        raise AssertionError("unsorted events must be rejected")


def test_default_rolls_never_overlap_adjacent_gap_rallies() -> None:
    events = tuple(hit(time_s, "near") for time_s in (1.0, 1.5, 3.51, 4.0))

    rallies = segment_rallies(events, RallyConfig(), duration=6.0)

    assert [rally.hit_times for rally in rallies] == [(1.0, 1.5), (3.51, 4.0)]
    assert rallies[0].interval.end <= rallies[1].interval.start
    assert rallies[0].interval.start == pytest.approx(0.65)
    assert rallies[1].interval.end == pytest.approx(5.7)


def test_pickup_split_preserves_both_hit_groups_without_overlapping_rolls() -> None:
    """Catch the former pickup path that emitted overlapping render intervals."""
    events = (
        hit(1.0, "near"),
        hit(1.5, "far"),
        SignalEvent("pickup", 1.9, 0.9, "near", source="motion"),
        hit(2.0, "near"),
        hit(2.5, "far"),
    )

    rallies = segment_rallies(events, RallyConfig(), duration=8.0)

    assert [rally.hit_times for rally in rallies] == [(1.0, 1.5), (2.0, 2.5)]
    assert rallies[0].interval.end <= rallies[1].interval.start


def test_mixed_termination_paths_return_source_ordered_nonoverlapping_rallies() -> None:
    """Catch any finalize path that bypasses the construction-time overlap invariant."""
    events = (
        hit(1.0, "near"),
        hit(1.5, "far"),
        SignalEvent("pickup", 1.9, 0.9, "near", source="motion"),
        hit(2.0, "near"),
        hit(2.5, "far"),
        SignalEvent("relaxed", 2.8, 0.9, "far", source="motion"),
        hit(3.0, "near"),
        hit(3.5, "far"),
        hit(6.0, "near"),
        hit(6.5, "far"),
    )

    rallies = segment_rallies(events, RallyConfig(), duration=9.0)

    assert [rally.reasons[0] for rally in rallies] == [
        "pickup",
        "relaxed",
        "hit_gap",
        "end_silence",
    ]
    assert all(
        previous.interval.end <= current.interval.start
        for previous, current in pairwise(rallies)
    )


def test_overlap_cut_stays_inside_default_interval_intersection() -> None:
    """Catch hit-midpoint cuts that alter padding outside the actual overlap."""
    events = (
        hit(1.0, "near"),
        hit(1.5, "far"),
        SignalEvent("pickup", 2.7, 0.9, "near", source="motion"),
        hit(3.0, "near"),
        hit(3.5, "far"),
    )

    rallies = segment_rallies(events, RallyConfig(), duration=8.0)

    # Defaults would be [0.65, 3.2) and [2.65, 5.2): their intersection is [2.65, 3.2).
    assert rallies[0].interval.end == rallies[1].interval.start
    assert 2.65 <= rallies[0].interval.end <= 3.2
