"""Deterministic rally segmentation from monotonic signal events."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from itertools import pairwise
from math import isfinite

from badminton_highlight.domain import Rally, SignalEvent, TimeRange


@dataclass(frozen=True)
class RallyConfig:
    pre_roll_s: float = 0.35
    post_roll_s: float = 0.5
    max_hit_gap_s: float = 2.0
    end_silence_s: float = 1.2
    min_hits: int = 2

    def __post_init__(self) -> None:
        durations = (self.pre_roll_s, self.post_roll_s, self.max_hit_gap_s, self.end_silence_s)
        if not all(isfinite(value) and value >= 0 for value in durations):
            raise ValueError("rally timing values must be finite and non-negative")
        if self.max_hit_gap_s <= 0 or self.end_silence_s <= 0:
            raise ValueError("max_hit_gap_s and end_silence_s must be positive")
        if self.min_hits < 1:
            raise ValueError("min_hits must be at least one")


class RallyState(StrEnum):
    IDLE = "idle"
    SERVE_CANDIDATE = "serve_candidate"
    RALLY_ACTIVE = "rally_active"
    END_CANDIDATE = "end_candidate"


def segment_rallies(
    events: tuple[SignalEvent, ...], config: RallyConfig, duration: float
) -> tuple[Rally, ...]:
    """Reduce hit/activity observations through the V1 four-state rally machine."""
    if not isfinite(duration) or duration <= 0:
        raise ValueError("duration must be finite and positive")
    if any(event.time_s < 0 or event.time_s > duration for event in events):
        raise ValueError("event times must lie within the video duration")
    if any(left.time_s > right.time_s for left, right in pairwise(events)):
        raise ValueError("events must be monotonic")

    state = RallyState.IDLE
    current_hits: list[SignalEvent] = []
    rallies: list[Rally] = []

    def reset() -> None:
        nonlocal state, current_hits
        state = RallyState.IDLE
        current_hits = []

    def append_rally(rally: Rally) -> None:
        """Append at the construction boundary while preserving half-open disjoint clips."""
        if rallies and rallies[-1].interval.end > rally.interval.start:
            previous = rallies[-1]
            overlap_start = max(previous.interval.start, rally.interval.start)
            overlap_end = min(previous.interval.end, rally.interval.end)
            cut = (previous.hit_times[-1] + rally.hit_times[0]) / 2.0
            cut = min(overlap_end, max(overlap_start, cut))
            rallies[-1] = Rally(
                previous.rally_id,
                TimeRange(previous.interval.start, cut),
                previous.confidence,
                previous.hit_times,
                previous.reasons,
            )
            rally = Rally(
                rally.rally_id,
                TimeRange(cut, rally.interval.end),
                rally.confidence,
                rally.hit_times,
                rally.reasons,
            )
        rallies.append(rally)

    def finalize(
        end_evidence_s: float, reason: str, *, next_start_cap_s: float | None = None
    ) -> None:
        if len(current_hits) < config.min_hits:
            reset()
            return
        index = len(rallies) + 1
        start = max(0.0, current_hits[0].time_s - config.pre_roll_s)
        end = min(duration, max(current_hits[-1].time_s, end_evidence_s) + config.post_roll_s)
        if next_start_cap_s is not None:
            end = min(end, next_start_cap_s)
        if end <= start:
            reset()
            return
        append_rally(
            Rally(
                rally_id=f"rally-{index:04d}",
                interval=TimeRange(start, end),
                confidence=sum(hit.confidence for hit in current_hits) / len(current_hits),
                hit_times=tuple(hit.time_s for hit in current_hits),
                reasons=(reason, f"hits:{len(current_hits)}"),
            )
        )
        reset()

    for event in events:
        if event.kind == "confirmed_hit":
            if state == RallyState.IDLE:
                current_hits = [event]
                state = RallyState.SERVE_CANDIDATE
                continue
            gap = event.time_s - current_hits[-1].time_s
            if gap > config.max_hit_gap_s:
                finalize(
                    current_hits[-1].time_s + config.end_silence_s,
                    "hit_gap",
                    next_start_cap_s=max(0.0, event.time_s - config.pre_roll_s),
                )
                current_hits = [event]
                state = RallyState.SERVE_CANDIDATE
                continue
            current_hits.append(event)
            state = (
                RallyState.RALLY_ACTIVE
                if len(current_hits) >= config.min_hits
                else RallyState.SERVE_CANDIDATE
            )
            continue

        if current_hits:
            silence_deadline = current_hits[-1].time_s + config.end_silence_s
            if event.time_s >= silence_deadline:
                state = RallyState.END_CANDIDATE
                finalize(silence_deadline, "end_silence")

        if event.kind == "shuttle_missing":
            continue

        if event.kind in {"pickup", "relaxed"}:
            if state == RallyState.SERVE_CANDIDATE:
                reset()
            elif state in {RallyState.RALLY_ACTIVE, RallyState.END_CANDIDATE}:
                finalize(event.time_s, event.kind)

    if current_hits:
        finalize(current_hits[-1].time_s + config.end_silence_s, "end_silence")
    return tuple(rallies)
