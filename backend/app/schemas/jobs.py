"""Async merge job record and WebSocket progress event schemas."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, Field

from app.schemas.recipe import RecipeDocument


class JobStatus(StrEnum):
    """Lifecycle states for a background merge job."""

    QUEUED = "queued"
    RUNNING = "running"
    VALIDATING = "validating"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobProgressEvent(BaseModel):
    """Real-time progress snapshot emitted over WebSocket `/ws/jobs/{job_id}`."""

    job_id: str
    status: JobStatus
    output_path: str | None = None
    current_key: str | None = None
    completed_keys: int = 0
    total_keys: int = 0
    percent: float = 0.0
    eta_seconds: float | None = None
    message: str | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class JobRecord(BaseModel):
    """Persisted record of a queued, active, or completed merge job."""

    id: str
    status: JobStatus = JobStatus.QUEUED
    recipe: RecipeDocument
    device: str = "auto"
    output_path: str | None = None
    current_key: str | None = None
    completed_keys: int = 0
    total_keys: int = 0
    percent: float = 0.0
    eta_seconds: float | None = None
    error: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    started_at: datetime | None = None
    finished_at: datetime | None = None
