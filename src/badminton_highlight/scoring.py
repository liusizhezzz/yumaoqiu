"""Within-match rally scoring and complete-rally duration selection."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from hashlib import sha256
from math import isfinite
from types import MappingProxyType

from scipy.stats import rankdata

from badminton_highlight.domain import (
    FeatureVector,
    ScoreWeights,
    resolve_score_weights,
)

_FEATURE_NAMES = (
    "multishot",
    "smash",
    "movement",
    "shuttle_speed",
    "transition",
    "placement",
)
_FEATURE_LABELS = {
    "multishot": "multi-shot exchange",
    "smash": "smash evidence",
    "movement": "player movement",
    "shuttle_speed": "shuttle speed",
    "transition": "attack-defence transition",
    "placement": "placement",
}
@dataclass(frozen=True)
class ScoredRally:
    """A complete rally plus its relative score and source ordering metadata."""

    rally_id: str
    duration_s: float
    score: float
    source_start_s: float
    type_tags: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()
    confidence: float = 1.0
    warnings: tuple[str, ...] = ()
    percentiles: Mapping[str, float | None] | None = None

    def __post_init__(self) -> None:
        numeric = (self.duration_s, self.score, self.source_start_s, self.confidence)
        if not all(isfinite(value) for value in numeric):
            raise ValueError("scored rally values must be finite")
        if self.duration_s <= 0:
            raise ValueError("rally duration must be positive")
        if self.source_start_s < 0:
            raise ValueError("source start must be non-negative")
        if not 0 <= self.score <= 1:
            raise ValueError("score must be between 0 and 1")
        if not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be between 0 and 1")
        object.__setattr__(self, "type_tags", tuple(dict.fromkeys(self.type_tags)))
        object.__setattr__(self, "reasons", tuple(self.reasons))
        object.__setattr__(self, "warnings", tuple(self.warnings))
        object.__setattr__(
            self,
            "percentiles",
            MappingProxyType(dict(self.percentiles or {})),
        )


@dataclass(frozen=True)
class DurationSelection:
    """A source-ordered combination of zero or more complete rallies."""

    rallies: tuple[ScoredRally, ...]
    selection_id: str = field(init=False)
    rally_ids: tuple[str, ...] = field(init=False)
    total_duration_s: float = field(init=False)
    total_score: float = field(init=False)
    type_diversity: int = field(init=False)
    reasons: tuple[str, ...] = field(init=False)

    def __post_init__(self) -> None:
        ordered = tuple(
            sorted(self.rallies, key=lambda rally: (rally.source_start_s, rally.rally_id))
        )
        rally_ids = tuple(rally.rally_id for rally in ordered)
        total_duration_s = sum(rally.duration_s for rally in ordered)
        total_score = sum(rally.score for rally in ordered)
        tags = {tag for rally in ordered for tag in rally.type_tags}
        digest = sha256("\0".join(rally_ids).encode()).hexdigest()[:16]

        object.__setattr__(self, "selection_id", f"duration-{digest}")
        object.__setattr__(self, "rallies", ordered)
        object.__setattr__(self, "rally_ids", rally_ids)
        object.__setattr__(self, "total_duration_s", total_duration_s)
        object.__setattr__(self, "total_score", total_score)
        object.__setattr__(self, "type_diversity", len(tags))
        object.__setattr__(self, "reasons", ("complete rallies selected for target duration",))


@dataclass(frozen=True)
class _Candidate:
    rally_indexes: tuple[int, ...] = ()
    total_score: float = 0.0
    type_tags: frozenset[str] = frozenset()


def _percentile_maps(features: Sequence[FeatureVector]) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {name: {} for name in _FEATURE_NAMES}
    for name in _FEATURE_NAMES:
        available: list[tuple[str, float]] = []
        for feature in features:
            value = feature.values.get(name)
            reliability = float(feature.reliability.get(name, 0.0))
            if value is not None and reliability > 0 and isfinite(float(value)):
                available.append((feature.rally_id, float(value)))
        if not available:
            continue
        values = [value for _, value in available]
        ranks = rankdata(values, method="average")
        count = len(available)
        result[name] = {
            rally_id: float(rank) / count
            for (rally_id, _), rank in zip(available, ranks, strict=True)
        }
    return result


def score_features(
    features: Sequence[FeatureVector],
    weights: ScoreWeights,
) -> tuple[ScoredRally, ...]:
    """Score complete rallies by robust within-match percentiles."""

    vectors = tuple(features)
    for vector in vectors:
        for name in _FEATURE_NAMES:
            reliability = float(vector.reliability.get(name, 0.0))
            if not isfinite(reliability) or not 0 <= reliability <= 1:
                raise ValueError(f"{name} reliability must be between 0 and 1")

    effective_weights = resolve_score_weights(weights)
    percentiles = _percentile_maps(vectors)
    evidence_counts = {
        name: sum(
            vector.values.get(name) is not None
            and float(vector.reliability.get(name, 0.0)) > 0
            and isfinite(float(vector.values[name]))
            for vector in vectors
        )
        for name in _FEATURE_NAMES
    }
    total_requested_weight = sum(getattr(effective_weights, name) for name in _FEATURE_NAMES)
    scored: list[ScoredRally] = []

    for source_order, vector in enumerate(vectors):
        numerator = 0.0
        denominator = 0.0
        warnings: list[str] = []
        reasons: list[str] = []
        type_tags: list[str] = []
        rally_percentiles: dict[str, float | None] = {}

        for name in _FEATURE_NAMES:
            value = vector.values.get(name)
            percentile = percentiles[name].get(vector.rally_id)
            rally_percentiles[name] = percentile
            if value is None:
                warnings.append(f"{name} unavailable")
                continue

            reliability = float(vector.reliability.get(name, 0.0))
            if reliability == 0:
                warnings.append(f"{name} unreliable")
                continue
            if not isfinite(float(value)):
                warnings.append(f"{name} non-finite")
                continue

            weighted_reliability = getattr(effective_weights, name) * reliability
            if weighted_reliability <= 0:
                continue
            numerator += weighted_reliability * float(percentile)
            denominator += weighted_reliability
            if evidence_counts[name] >= 2 and reliability >= 0.5 and float(percentile) >= 0.75:
                type_tags.append(name)
                reasons.append(
                    f"{_FEATURE_LABELS[name]} is high within-video "
                    f"({float(percentile):.0%} rank, reliability {reliability:.0%})"
                )

        if denominator == 0:
            score = 0.0
            confidence = 0.0
            warnings.append("no usable scoring features; low confidence")
        else:
            score = numerator / denominator
            confidence = denominator / total_requested_weight

        if denominator == 0:
            reasons.extend(
                (
                    "insufficient evidence for reliable type tags",
                    "manual review required because scoring coverage is missing",
                )
            )
        else:
            reasons.append(f"relative score {score:.2f} with {confidence:.0%} feature coverage")
            if not type_tags:
                reasons.append("no reliable category exceeded the within-video tag threshold")

        scored.append(
            ScoredRally(
                rally_id=vector.rally_id,
                duration_s=vector.duration_s,
                score=score,
                source_start_s=float(source_order),
                type_tags=tuple(type_tags),
                reasons=tuple(reasons[: max(2, len(reasons))]),
                confidence=confidence,
                warnings=tuple(warnings),
                percentiles=rally_percentiles,
            )
        )

    return tuple(scored)


def _tenths(value: float) -> int:
    if not isfinite(value):
        raise ValueError("duration must be finite")
    units = int((Decimal(str(value)) * 10).quantize(Decimal(1), rounding=ROUND_HALF_UP))
    return max(1, units) if value > 0 else units


def _state_key(
    candidate: _Candidate, rallies: Sequence[ScoredRally]
) -> tuple[float, int, tuple[tuple[float, str], ...]]:
    source_order = tuple(
        sorted(
            (rallies[index].source_start_s, rallies[index].rally_id)
            for index in candidate.rally_indexes
        )
    )
    return (-candidate.total_score, -len(candidate.type_tags), source_order)


def select_for_duration(
    scored: Sequence[ScoredRally],
    target_duration_s: float,
) -> DurationSelection:
    """Choose whole rallies using a 0.1-second discrete dynamic program."""

    target_units = _tenths(target_duration_s)
    if target_duration_s <= 0:
        raise ValueError("target duration must be positive")

    rallies = tuple(scored)
    states: dict[tuple[int, frozenset[str]], _Candidate] = {
        (0, frozenset()): _Candidate()
    }
    for index, rally in enumerate(rallies):
        duration_units = _tenths(rally.duration_s)
        additions: dict[tuple[int, frozenset[str]], _Candidate] = {}
        for (units, tags), candidate in states.items():
            next_tags = tags | frozenset(rally.type_tags)
            next_candidate = _Candidate(
                candidate.rally_indexes + (index,),
                candidate.total_score + rally.score,
                next_tags,
            )
            state = (units + duration_units, next_tags)
            incumbent = additions.get(state, states.get(state))
            if incumbent is None or _state_key(next_candidate, rallies) < _state_key(
                incumbent, rallies
            ):
                additions[state] = next_candidate
        states.update(additions)

    def selection_key(item: tuple[tuple[int, frozenset[str]], _Candidate]) -> tuple[object, ...]:
        (duration_units, _), candidate = item
        source_order = tuple(
            sorted(
                (
                    rallies[index].source_start_s,
                    rallies[index].rally_id,
                    index,
                )
                for index in candidate.rally_indexes
            )
        )
        return (
            abs(duration_units - target_units),
            duration_units > target_units,
            -candidate.total_score,
            -len(candidate.type_tags),
            source_order,
        )

    _, best = min(states.items(), key=selection_key)
    return DurationSelection(tuple(rallies[index] for index in best.rally_indexes))
