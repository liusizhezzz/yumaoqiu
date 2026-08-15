"""Stable domain contracts shared by the V1 processing pipeline."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from types import MappingProxyType


@dataclass(frozen=True)
class TimeRange:
    """A seconds-based half-open interval: ``[start, end)``."""

    start: float
    end: float

    def __post_init__(self) -> None:
        if not isfinite(self.start) or not isfinite(self.end):
            raise ValueError("start and end must be finite")
        if self.start < 0:
            raise ValueError("start must be non-negative")
        if self.end <= self.start:
            raise ValueError("end must be greater than start")

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(frozen=True)
class SignalEvent:
    kind: str
    time_s: float
    confidence: float
    actor_id: str | None = None
    value: float | None = None
    source: str = "unknown"


@dataclass(frozen=True)
class TrackObservation:
    """One normalized, source-frame participant observation."""

    time_s: float
    bounds: tuple[float, float, float, float]
    confidence: float
    source: str

    def __post_init__(self) -> None:
        if not isfinite(self.time_s) or self.time_s < 0:
            raise ValueError("track observation time must be finite and non-negative")
        if len(self.bounds) != 4 or not all(isfinite(value) for value in self.bounds):
            raise ValueError("track observation bounds must contain four finite values")
        x, y, width, height = self.bounds
        if x < 0 or y < 0 or width <= 0 or height <= 0 or x + width > 1 or y + height > 1:
            raise ValueError("track observation bounds must be normalized within the frame")
        if not isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("track observation confidence must be between zero and one")
        if not self.source.strip():
            raise ValueError("track observation source must be non-empty")

    @property
    def center(self) -> tuple[float, float]:
        x, y, width, height = self.bounds
        return (x + width / 2, y + height / 2)


@dataclass(frozen=True)
class ParticipantTrack:
    """Stable participant identity plus auditable observation evidence."""

    track_id: str
    observations: tuple[TrackObservation, ...]
    observation_count: int
    continuity: float
    coverage: float
    source: str
    confidence: float

    def __post_init__(self) -> None:
        if not self.track_id.strip():
            raise ValueError("track id must be non-empty")
        if not self.observations or self.observation_count != len(self.observations):
            raise ValueError("track observation count is incomplete")
        if any(
            left.time_s >= right.time_s
            for left, right in zip(self.observations, self.observations[1:])
        ):
            raise ValueError("track observations must have unique increasing times")
        if not isfinite(self.continuity) or not 0 <= self.continuity <= 1:
            raise ValueError("track continuity must be between zero and one")
        if not isfinite(self.coverage) or not 0 <= self.coverage <= 1:
            raise ValueError("track coverage must be between zero and one")
        if not isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("track confidence must be between zero and one")
        if not self.source.strip():
            raise ValueError("track source must be non-empty")


@dataclass(frozen=True)
class TargetSelection:
    status: str
    track_id: str | None
    confidence: float
    reason: str

    def __post_init__(self) -> None:
        if self.status not in {"not_requested", "locked", "review_required"}:
            raise ValueError("invalid target selection status")
        if self.status == "locked" and not self.track_id:
            raise ValueError("locked target selection requires a track id")
        if self.status != "locked" and self.track_id is not None:
            raise ValueError("unlocked target selection cannot expose a track id")
        if not isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("target selection confidence must be between zero and one")
        if not self.reason.strip():
            raise ValueError("target selection reason must be non-empty")


@dataclass(frozen=True)
class Rally:
    rally_id: str
    interval: TimeRange
    confidence: float
    hit_times: tuple[float, ...] = ()
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class FeatureVector:
    rally_id: str
    duration_s: float
    values: Mapping[str, float | None]
    reliability: Mapping[str, float]

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", MappingProxyType(dict(self.values)))
        object.__setattr__(self, "reliability", MappingProxyType(dict(self.reliability)))


@dataclass(frozen=True)
class ScoreWeights:
    multishot: float = 0.0
    smash: float = 0.0
    movement: float = 0.0
    shuttle_speed: float = 0.0
    transition: float = 0.0
    placement: float = 0.0

    def normalized(self) -> ScoreWeights:
        weights = (
            self.multishot,
            self.smash,
            self.movement,
            self.shuttle_speed,
            self.transition,
            self.placement,
        )
        if not all(isfinite(weight) for weight in weights):
            raise ValueError("weights must be finite")
        if any(weight < 0 for weight in weights):
            raise ValueError("weights must be non-negative")
        total = sum(weights)
        if total == 0:
            raise ValueError("weight total must be greater than zero")
        return ScoreWeights(*(weight / total for weight in weights))


DEFAULT_SCORE_WEIGHTS = ScoreWeights(
    multishot=0.25,
    smash=0.20,
    movement=0.15,
    shuttle_speed=0.20,
    transition=0.15,
    placement=0.05,
)


def resolve_score_weights(weights: ScoreWeights) -> ScoreWeights:
    """Materialize the documented comprehensive preset and normalize custom weights."""

    values = (
        weights.multishot,
        weights.smash,
        weights.movement,
        weights.shuttle_speed,
        weights.transition,
        weights.placement,
    )
    if not all(isfinite(value) for value in values):
        raise ValueError("weights must be finite")
    if any(value < 0 for value in values):
        raise ValueError("weights must be non-negative")
    return DEFAULT_SCORE_WEIGHTS if sum(values) == 0 else weights.normalized()


@dataclass(frozen=True)
class Selection:
    selection_id: str
    rally_id: str
    interval: TimeRange
    score: float
    reasons: tuple[str, ...] = ()


class JobStatus(StrEnum):
    QUEUED = "queued"
    PREPROCESSING = "preprocessing"
    ANALYZING = "analyzing"
    REVIEW_READY = "review_ready"
    RENDERING = "rendering"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
