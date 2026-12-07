"""Data contracts shared by the API, the SDK, the runner and storage."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field, field_validator


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Interaction(BaseModel):
    """One question/answer exchange with a chatbot, plus what we know about it."""

    id: str | None = None
    app: str = Field("default", description="Which chatbot or product this came from")
    version: str = Field("v1", description="Release of the chatbot (prompt, model or code version)")
    model: str = Field("unknown", description="Model name, used for cost estimation")
    prompt: str
    response: str
    reference: str | None = Field(None, description="Known-good answer, when one exists")
    context: list[str] = Field(default_factory=list, description="Retrieved documents shown to the model")
    latency_ms: float | None = Field(None, ge=0)
    input_tokens: int | None = Field(None, ge=0)
    output_tokens: int | None = Field(None, ge=0)
    tags: dict[str, str] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utcnow)

    @field_validator("created_at")
    @classmethod
    def _tz_aware(cls, v: datetime) -> datetime:
        return v if v.tzinfo else v.replace(tzinfo=timezone.utc)


class ScoreOut(BaseModel):
    evaluator: str
    score: float
    passed: bool
    detail: dict[str, Any] = Field(default_factory=dict)


class InteractionOut(Interaction):
    id: str
    cost_usd: float | None = None
    scores: list[ScoreOut] = Field(default_factory=list)


class IngestResponse(BaseModel):
    id: str
    cost_usd: float | None
    scores: list[ScoreOut]


class MetricSummary(BaseModel):
    evaluator: str
    n: int
    mean: float
    ci_low: float
    ci_high: float
    pass_rate: float


class Comparison(BaseModel):
    evaluator: str
    baseline_mean: float
    candidate_mean: float
    delta: float
    ci_low: float
    ci_high: float
    p_value: float
    verdict: str  # improved | regressed | possible_improvement | possible_regression | no_change


class Alert(BaseModel):
    rule: str
    severity: str
    message: str
    value: float
    threshold: float
    window_start: datetime
    window_end: datetime
