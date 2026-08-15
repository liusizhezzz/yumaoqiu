"""Truth-aware offline metrics and explicit validation evidence gates."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, isfinite
from statistics import median

import numpy as np
from scipy.optimize import linear_sum_assignment

from badminton_highlight.domain import TimeRange


@dataclass(frozen=True)
class RallyMetrics:
    """Rally detection metrics; boundary values exist only for real matches."""

    status: str
    truth_count: int
    prediction_count: int
    matched_count: int
    recall: float | None
    boundary_median_abs_error_s: float | None
    boundary_p90_abs_error_s: float | None


@dataclass(frozen=True)
class ValidationSummary:
    """Four independent delivery gates; code never promotes later evidence."""

    code_success: bool
    sample_success: bool | None
    browser_evaluated: bool
    browser_success: bool

    @property
    def code_gate(self) -> str:
        return "passed" if self.code_success else "failed"

    @property
    def sample_gate(self) -> str:
        if self.sample_success is None:
            return "not_evaluated"
        return "passed" if self.sample_success else "failed"

    @property
    def browser_gate(self) -> str:
        if not self.browser_evaluated:
            return "not_evaluated"
        return "passed" if self.browser_success else "failed"

    @property
    def cloud_gate(self) -> str:
        return "out_of_scope"


def _intersection_duration(left: TimeRange, right: TimeRange) -> float:
    return max(0.0, min(left.end, right.end) - max(left.start, right.start))


def _iou(left: TimeRange, right: TimeRange) -> float:
    intersection = _intersection_duration(left, right)
    if intersection == 0:
        return 0.0
    return intersection / (left.duration + right.duration - intersection)


def _nearest_rank_percentile(values: list[float], percentile: float) -> float:
    """Return the observed value under which the requested share lies."""

    ordered = sorted(values)
    rank = max(1, ceil(percentile * len(ordered)))
    return ordered[rank - 1]


def evaluate_rallies(
    truth: tuple[TimeRange, ...],
    predictions: tuple[TimeRange, ...],
    iou_threshold: float = 0.5,
) -> RallyMetrics:
    """Evaluate predictions with an optimal one-to-one IoU assignment.

    Eligible edges have IoU greater than or equal to ``iou_threshold``. The
    assignment maximizes match cardinality first, then total IoU, avoiding the
    ordering and edge-consumption failures of greedy matching. Recall always
    uses the human truth count as its denominator.
    """

    threshold = float(iou_threshold)
    if not isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError("iou_threshold must be finite and between 0 and 1")
    if not truth:
        return RallyMetrics(
            status="not_evaluated",
            truth_count=0,
            prediction_count=len(predictions),
            matched_count=0,
            recall=None,
            boundary_median_abs_error_s=None,
            boundary_p90_abs_error_s=None,
        )
    if not predictions:
        return RallyMetrics(
            status="evaluated",
            truth_count=len(truth),
            prediction_count=0,
            matched_count=0,
            recall=0.0,
            boundary_median_abs_error_s=None,
            boundary_p90_abs_error_s=None,
        )

    size = max(len(truth), len(predictions))
    scores = np.zeros((size, size), dtype=float)
    cardinality_bonus = float(size + 1)
    ious: dict[tuple[int, int], float] = {}
    for truth_index, truth_range in enumerate(truth):
        for prediction_index, prediction_range in enumerate(predictions):
            value = _iou(truth_range, prediction_range)
            if value >= threshold:
                ious[truth_index, prediction_index] = value
                scores[truth_index, prediction_index] = cardinality_bonus + value

    rows, columns = linear_sum_assignment(scores, maximize=True)
    matches = [
        (truth_index, prediction_index)
        for truth_index, prediction_index in zip(rows, columns, strict=True)
        if (truth_index, prediction_index) in ious
    ]
    errors = [
        error
        for truth_index, prediction_index in matches
        for error in (
            abs(truth[truth_index].start - predictions[prediction_index].start),
            abs(truth[truth_index].end - predictions[prediction_index].end),
        )
    ]
    return RallyMetrics(
        status="evaluated",
        truth_count=len(truth),
        prediction_count=len(predictions),
        matched_count=len(matches),
        recall=len(matches) / len(truth),
        boundary_median_abs_error_s=median(errors) if errors else None,
        boundary_p90_abs_error_s=_nearest_rank_percentile(errors, 0.9) if errors else None,
    )


def _union(ranges: tuple[TimeRange, ...]) -> tuple[TimeRange, ...]:
    merged: list[TimeRange] = []
    for interval in sorted(ranges, key=lambda item: (item.start, item.end)):
        if not merged or interval.start > merged[-1].end:
            merged.append(interval)
        else:
            previous = merged[-1]
            merged[-1] = TimeRange(previous.start, max(previous.end, interval.end))
    return tuple(merged)


def retained_idle_ratio(
    retained: tuple[TimeRange, ...], idle_truth: tuple[TimeRange, ...] | None
) -> float | None:
    """Measure annotated idle time within retained clips without double counting."""

    if idle_truth is None or not retained:
        return None
    selected = _union(retained)
    idle = _union(idle_truth)
    total = sum(interval.duration for interval in selected)
    idle_duration = sum(
        _intersection_duration(selected_range, idle_range)
        for selected_range in selected
        for idle_range in idle
    )
    return idle_duration / total


def top_k_acceptance_rate(labels: tuple[bool, ...] | None, *, k: int = 10) -> float | None:
    """Return acceptance among available human labels for the first ``k`` ranks."""

    if k <= 0:
        raise ValueError("k must be positive")
    if labels is None or not labels:
        return None
    considered = labels[:k]
    return sum(considered) / len(considered)
