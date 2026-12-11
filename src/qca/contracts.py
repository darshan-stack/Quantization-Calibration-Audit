"""Typed domain contracts used by runners and reports."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class MetricValue(StrictModel):
    value: float | None = None
    unit: str
    samples: int = Field(ge=0)
    note: str | None = None
    confidence_interval: list[float] | None = None
    confidence_level: float | None = None


class SliceResult(StrictModel):
    name: str
    count: int = Field(ge=0)
    metrics: dict[str, MetricValue] = Field(default_factory=dict)


class QualityGate(StrictModel):
    name: str
    metric: str
    observed: float | None
    threshold: float
    comparison: str
    passed: bool | None
    explanation: str


class ExperimentReport(StrictModel):
    schema_version: str = "1.0"
    run_id: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    status: str = "incomplete"
    model: dict[str, Any] = Field(default_factory=dict)
    environment: dict[str, Any] = Field(default_factory=dict)
    datasets: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, MetricValue] = Field(default_factory=dict)
    slices: list[SliceResult] = Field(default_factory=list)
    diagnostics: dict[str, Any] = Field(default_factory=dict)
    gates: list[QualityGate] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
