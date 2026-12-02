from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, field_validator

from haiku.rag.ingester.app import FailedDatabase


class HealthResponse(BaseModel):
    status: str
    queue_counts: dict[str, int]
    worker_count: int
    poller_count: int
    # Live counters — non-zero shortfalls vs the configured count signal a
    # crashed task. status="degraded" when either shortfall is non-zero so
    # uptime monitors can alert without needing to do the math themselves.
    workers_alive: int
    pollers_alive: int
    # Pool-wide breaker: open when N consecutive transient job failures
    # have paused worker claims. status="degraded" while open.
    worker_breaker_open: bool = False
    worker_breaker_consecutive_failures: int = 0
    # Configured databases that are not running. status="degraded" while any.
    failed_databases: list[FailedDatabase] = []


class ProviderEndpoint(BaseModel):
    base_url: str
    reachable: bool
    # Status code from the probe (200 on success, the HTTP code on a non-2xx
    # response, or None when the probe failed before getting a response).
    status_code: int | None = None
    # Error string when reachable is False and we have one (DNS failure,
    # connection refused, timeout). None on success or unknown failure.
    error: str | None = None


class ProvidersResponse(BaseModel):
    """Reachability snapshot of configured external providers. Probed
    on demand when /providers is hit; not cached."""

    docling_serve: list[ProviderEndpoint]


class SourceSummary(BaseModel):
    source_id: str
    database: str | None
    type: Literal["fs", "http", "s3", "webdav", "plugin"]
    last_polled_at: datetime | None
    circuit_breaker_open: bool
    # Reason the most recent sweep attempt was skipped (e.g. "pending_work"),
    # or None when the most recent attempt actually polled. Lets operators
    # see at a glance why a source isn't picking up new work.
    last_skip_reason: str | None = None
    # The most recent failed discovery, cleared by the next successful sweep.
    last_error: str | None = None
    last_error_at: datetime | None = None
    # Why the watcher is not watching an fs source's root, cleared once it is.
    watch_error: str | None = None
    watch_error_at: datetime | None = None
    # Files the last successful sweep skipped for their extension, by extension.
    unsupported_files: dict[str, int] = {}
    # The source's discovered files by state (`FileCounts`): `known` is the
    # sum of the other four.
    known: int
    ingested: int
    pending: int
    failed: int
    waiting: int


class RefreshResponse(BaseModel):
    source_id: str
    refreshed: bool


class SourceRetryResponse(BaseModel):
    source_id: str
    retried: int
    # The source's worker breaker: re-queued jobs wait while it is open.
    worker_breaker_open: bool


class CancelResponse(BaseModel):
    job_id: str
    cancelled: bool


class ThroughputStats(BaseModel):
    succeeded_5m: int
    succeeded_30m: int
    succeeded_1h: int


class WorkerStats(BaseModel):
    busy: int
    total: int


class ConfigResponse(BaseModel):
    """The full effective config (defaults filled in) as YAML, with secrets
    redacted."""

    yaml: str


class MaintenanceStats(BaseModel):
    """A database's last maintenance pass. All None before the first."""

    finished_at: datetime | None
    vacuumed: bool | None
    index_built: bool | None
    error: str | None


class StatsResponse(BaseModel):
    """Aggregated counters and per-source breakdowns that drive the dashboard.
    Cheap to compute (all SQL aggregations against the queue file)."""

    throughput: ThroughputStats
    workers: WorkerStats
    oldest_queued_age_s: float | None
    dlq_by_source: dict[str, int]
    rejected_by_source: dict[str, int]
    queue_depth_by_source: dict[str, int]
    maintenance_by_database: dict[str, MaintenanceStats]


class DocumentEdit(BaseModel):
    """An edit of one document. An omitted field stays as stored. ``user``
    replaces the whole editor metadata, and ``{}`` clears it."""

    model_config = ConfigDict(extra="forbid")

    title: str | None = None
    user: dict[str, Any] | None = None

    @field_validator("title", "user", mode="before")
    @classmethod
    def _present(cls, value: object) -> object:
        if value is None:
            raise ValueError("null is not an edit: omit the field to keep it")
        return value


class EditedDocument(BaseModel):
    id: str
    uri: str | None
    title: str | None
    metadata: dict[str, Any]
    created_at: datetime
    updated_at: datetime


class DeleteResponse(BaseModel):
    document_id: str
    deleted: bool
