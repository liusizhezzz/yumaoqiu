"""Validated public API payloads without local filesystem disclosure."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from badminton_highlight.domain import JobStatus


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ScoreWeightsPayload(StrictModel):
    multishot: Annotated[float, Field(ge=0, allow_inf_nan=False)] = 0.0
    smash: Annotated[float, Field(ge=0, allow_inf_nan=False)] = 0.0
    movement: Annotated[float, Field(ge=0, allow_inf_nan=False)] = 0.0
    shuttle_speed: Annotated[float, Field(ge=0, allow_inf_nan=False)] = 0.0
    transition: Annotated[float, Field(ge=0, allow_inf_nan=False)] = 0.0
    placement: Annotated[float, Field(ge=0, allow_inf_nan=False)] = 0.0


class RallyIntervalPayload(StrictModel):
    start: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    end: Annotated[float, Field(gt=0, allow_inf_nan=False)]

    @model_validator(mode="after")
    def end_follows_start(self) -> RallyIntervalPayload:
        if self.end <= self.start:
            raise ValueError("end must be greater than start")
        return self


class BoundaryEditPayload(RallyIntervalPayload):
    rally_id: Annotated[str, Field(min_length=1)]
    revision: Annotated[str, Field(min_length=1)]


class ReviewPayload(StrictModel):
    rallies: Annotated[list[RallyIntervalPayload] | None, Field(min_length=1)] = None
    selection_override: Annotated[list[RallyIntervalPayload] | None, Field(min_length=1)] = None
    boundary_edits: list[BoundaryEditPayload] = Field(default_factory=list)
    target_minutes: Annotated[float | None, Field(gt=0, allow_inf_nan=False)] = None
    weights: ScoreWeightsPayload | None = None


class TargetPointPayload(StrictModel):
    x: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
    y: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
    time_s: Annotated[float, Field(ge=0, allow_inf_nan=False)]


class SelectionUpdatePayload(StrictModel):
    mode: Literal["whole_match", "target_player"]
    target_point: TargetPointPayload | None = None

    @model_validator(mode="after")
    def target_mode_requires_point(self) -> SelectionUpdatePayload:
        if self.mode == "target_player" and self.target_point is None:
            raise ValueError("target_player mode requires a representative-frame point")
        if self.mode == "whole_match" and self.target_point is not None:
            raise ValueError("whole_match mode does not accept a target point")
        return self


class PersonDetectorConfigPayload(StrictModel):
    provider: Literal["ultralytics"]
    model: Literal["yolo11n.pt"]
    device: Literal["cpu"]


class AnalysisConfigUpdatePayload(StrictModel):
    person_detector: PersonDetectorConfigPayload


class JobResponse(StrictModel):
    job_id: str
    target_duration_s: float
    weights: dict[str, float]
    config: dict[str, object]
    analysis_revision: int
    analysis_request_revision: int
    render_request_revision: int
    status: JobStatus
    progress: float
    error: str | None
    created_at: str
    updated_at: str
    artifacts: dict[str, str]
    review: list[RallyIntervalPayload] | None
    boundary_edits: list[BoundaryEditPayload]
    source_preview: str


class AcceptedResponse(StrictModel):
    job_id: str
    status: str
