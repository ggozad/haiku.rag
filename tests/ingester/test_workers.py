import asyncio
import logging
import sqlite3
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import pytest
from sqlalchemy.exc import OperationalError

from haiku.rag.client import HaikuRAG
from haiku.rag.config import FSSourceConfig, get_config
from haiku.rag.ingester.exceptions import PermanentError, TransientError
from haiku.rag.ingester.pollers.periodic import PeriodicPoller
from haiku.rag.ingester.queue.models import JobOp, JobStatus
from haiku.rag.ingester.workers import pool as pool_module
from haiku.rag.ingester.workers.pool import WorkerPool
from haiku.rag.ingester.workers.retry import RetryPolicy
from haiku.rag.sources.base import SourceEventKind
from haiku.rag.sources.fs import FSSource
from haiku.rag.store.models.document import Document
from tests.conftest import capture_logs

_PIPELINE_LOGGER = logging.getLogger("haiku.rag.ingester.workers.pipeline")
_POOL_LOGGER = logging.getLogger("haiku.rag.ingester.workers.pool")


@pytest.fixture
def client():
    client = AsyncMock(spec=HaikuRAG)
    client.delete_document.return_value = True
    return client


def _pool(client, jobs, sync, **kwargs) -> WorkerPool:
    """A pool that serves `source_ids` through `client`."""
    source_ids = kwargs.pop("source_ids", ("src",))
    return WorkerPool(
        clients={source_id: client for source_id in source_ids},
        job_repo=jobs,
        sync_repo=sync,
        worker_count=kwargs.pop("worker_count", 2),
        poll_idle_interval_s=kwargs.pop("poll_idle_interval_s", 0.05),
        reaper_interval_s=kwargs.pop("reaper_interval_s", 60),
        lease_ttl_s=kwargs.pop("lease_ttl_s", 60),
        heartbeat_interval_s=kwargs.pop("heartbeat_interval_s", 30),
        retention_s=kwargs.pop("retention_s", None),
        retry_policy=kwargs.pop("retry_policy", RetryPolicy()),
        source_retry_policies=kwargs.pop("source_retry_policies", None),
        sources=kwargs.pop("sources", None),
    )


# --- routing ---


def _ingesting_client() -> AsyncMock:
    client = AsyncMock(spec=HaikuRAG)
    client._ingest_observed.side_effect = lambda uri, **_: Document(
        id=uri, content="x", uri=uri, metadata={"md5": "m", "source_revision": "r"}
    )
    return client


async def test_a_job_runs_through_its_sources_client(jobs, sync):
    papers, wiki = _ingesting_client(), _ingesting_client()
    await jobs.enqueue("papers", "p", JobOp.UPSERT)
    await jobs.enqueue("wiki", "w", JobOp.UPSERT)
    pool = WorkerPool(
        clients={"papers": papers, "wiki": wiki}, job_repo=jobs, sync_repo=sync
    )

    assert await pool.drain_once() == 2

    assert [call.args[0] for call in papers._ingest_observed.await_args_list] == ["p"]
    assert [call.args[0] for call in wiki._ingest_observed.await_args_list] == ["w"]


async def test_a_job_of_an_unserved_source_is_not_claimed(client, jobs, sync):
    client._ingest_observed.return_value = Document(
        id="d", content="x", uri="u", metadata={"md5": "m", "source_revision": "r"}
    )
    other = await jobs.enqueue("other", "o", JobOp.UPSERT)
    served = await jobs.enqueue("src", "u", JobOp.UPSERT)
    assert other is not None and served is not None
    pool = _pool(client, jobs, sync)

    await pool.start()
    try:
        while (job := await jobs.get_job(served.id)) and job.status is not (
            JobStatus.SUCCEEDED
        ):
            await asyncio.sleep(0.02)
    finally:
        await pool.stop()

    left = await jobs.get_job(other.id)
    assert left is not None and left.status is JobStatus.QUEUED
    assert await pool.drain_once() == 0


# --- worker identity ---


async def test_worker_ids_are_unique_across_pools(client, jobs, sync):
    """Two pools built with default construction must not share worker ids."""
    pool_a = _pool(client, jobs, sync)
    pool_b = _pool(client, jobs, sync)
    assert pool_a._worker_id(0) != pool_b._worker_id(0)


# --- event-driven wakeup ---


async def test_idle_worker_picks_up_job_quickly(client, jobs, sync):
    """An idle worker should wake up well under poll_idle_s when a job is
    enqueued, thanks to the job_available condition notification."""
    client._ingest_observed.return_value = Document(
        id="d", content="x", uri="u", metadata={"md5": "m", "source_revision": "r"}
    )
    pool = _pool(client, jobs, sync, worker_count=1, poll_idle_interval_s=5.0)
    await pool.start()
    try:
        await jobs.enqueue("src", "u", JobOp.UPSERT)
        for _ in range(50):
            listed = await jobs.list_jobs(status=JobStatus.SUCCEEDED)
            if listed:
                break
            await asyncio.sleep(0.05)
        assert len(listed) == 1, "job was not picked up within 2.5s"
    finally:
        await pool.stop()


async def test_stop_completes_with_idle_workers(client, jobs, sync):
    """stop() must notify workers parked on job_available.wait() so they
    exit promptly. Without the notify, workers sleep for the full
    poll_idle_interval_s before noticing _stop."""
    pool = _pool(client, jobs, sync, worker_count=2, poll_idle_interval_s=10.0)
    await pool.start()
    await asyncio.sleep(0.1)
    try:
        await asyncio.wait_for(pool.stop(), timeout=2.0)
    except TimeoutError:
        pytest.fail("stop() did not complete within 2s — idle workers were not woken")
    assert pool.live_workers == 0


# --- drain_once: covers _process logic deterministically ---


async def test_drain_marks_job_succeeded_and_writes_sync_state(client, jobs, sync):
    client._ingest_observed.return_value = Document(
        id="doc-1",
        content="x",
        uri="s3://b/k.md",
        metadata={"md5": "m1", "source_revision": "e1"},
    )
    job = await jobs.enqueue("src", "s3://b/k.md", JobOp.UPSERT, revision="e0")
    assert job is not None

    pool = _pool(client, jobs, sync)
    processed = await pool.drain_once()
    assert processed == 1

    refreshed = await jobs.get_job(job.id)
    assert refreshed is not None
    assert refreshed.status is JobStatus.SUCCEEDED

    snapshot = await sync.get_revision_snapshot("src")
    assert snapshot == {"s3://b/k.md": "e1"}


async def test_drain_delete_op_removes_sync_state(client, jobs, sync):
    await sync.upsert("src", "s3://b/k.md", revision="e1", content_hash="m1")
    client.get_document_by_uri.return_value = Document(
        id="doc-1", content="", uri="s3://b/k.md", metadata={"source_id": "src"}
    )
    job = await jobs.enqueue("src", "s3://b/k.md", JobOp.DELETE)
    assert job is not None

    pool = _pool(client, jobs, sync)
    await pool.drain_once()

    refreshed = await jobs.get_job(job.id)
    assert refreshed is not None
    assert refreshed.status is JobStatus.SUCCEEDED
    client.delete_document.assert_awaited_once_with("doc-1", source_id="src")

    snapshot = await sync.get_revision_snapshot("src")
    assert snapshot == {}


async def test_delete_retires_foreign_document_sync_state(client, jobs, sync):
    await sync.upsert("src", "s3://b/k.md", revision="e1", content_hash="m1")
    client.get_document_by_uri.return_value = Document(
        id="doc-1", content="", uri="s3://b/k.md", metadata={"source_id": "other"}
    )
    job = await jobs.enqueue("src", "s3://b/k.md", JobOp.DELETE)
    assert job is not None

    with capture_logs(_PIPELINE_LOGGER, logging.WARNING) as records:
        await _pool(client, jobs, sync).drain_once()

    refreshed = await jobs.get_job(job.id)
    assert refreshed is not None
    assert refreshed.status is JobStatus.SUCCEEDED
    client.delete_document.assert_not_awaited()
    assert await sync.list_known_uris("src") == set()
    assert len(records) == 1
    assert "it belongs to source 'other'" in records[0].getMessage()


@pytest.mark.parametrize("owner", ["other", None])
async def test_sweeps_retire_documents_not_owned_by_source(
    jobs, sync, tmp_path, temp_db_path, owner
):
    from docling_core.types.doc.document import DoclingDocument

    from haiku.rag.store.models.chunk import Chunk

    root = (tmp_path / "source").resolve()
    root.mkdir()
    kept = root / "kept.md"
    kept.write_text("kept", encoding="utf-8")
    uri = (root / "gone.md").as_uri()
    source = FSSource(root=root, source_id="src")
    await sync.upsert("src", kept.as_uri(), revision=await source.head(kept.as_uri()))
    await sync.upsert("src", uri, revision="e1", ingested=True)
    async with HaikuRAG(temp_db_path, create=True) as rag:
        document = await rag.import_document(
            DoclingDocument(name="d"),
            [
                Chunk(
                    content="body",
                    embedding=[0.1] * get_config().embeddings.model.vector_dim,
                    order=0,
                )
            ],
            uri=uri,
            title="d",
        )
        assert document.id is not None
        if owner is not None:
            await rag.set_document_source([document.id], owner)
        poller = PeriodicPoller(
            source=source,
            config=FSSourceConfig(type="fs", id="src", root=root, delete_orphans=True),
            job_repo=jobs,
            sync_repo=sync,
        )
        pool = _pool(rag, jobs, sync, sources=[source])

        assert await poller._sweep_once()
        with capture_logs(_PIPELINE_LOGGER, logging.WARNING) as records:
            assert await pool.drain_once() == 1
        assert len(records) == 1
        assert "Not deleting" in records[0].getMessage()
        assert await sync.get_row("src", uri) is None
        assert await poller._sweep_once()
        assert await pool.drain_once() == 0
        retained = await rag.get_document_by_id(document.id)
        assert retained is not None
        assert retained.metadata.get("source_id") == owner


@pytest.mark.parametrize("status", [JobStatus.DEAD, JobStatus.REJECTED])
async def test_restored_file_preserves_sync_state_and_failures(
    client, jobs, sync, tmp_path, status
):
    path = tmp_path / "restored.md"
    path.write_text("restored", encoding="utf-8")
    source = FSSource(root=tmp_path, source_id="src")
    uri = path.as_uri()
    await sync.upsert("src", uri, revision="e1", content_hash="m1", ingested=True)
    before = await sync.get_row("src", uri)
    failed = await jobs.enqueue("src", uri, JobOp.DELETE)
    assert failed is not None
    claimed = await jobs.claim_next("prev-worker")
    assert claimed is not None
    if status is JobStatus.DEAD:
        await jobs.mark_dead(claimed.id, "failure", "prev-worker")
    else:
        await jobs.mark_rejected(claimed.id, "failure", "prev-worker")
    job = await jobs.enqueue("src", uri, JobOp.DELETE)
    assert job is not None

    await _pool(client, jobs, sync, sources=[source]).drain_once()

    refreshed = await jobs.get_job(job.id)
    assert refreshed is not None
    assert refreshed.status is JobStatus.SUCCEEDED
    assert await sync.get_row("src", uri) == before
    retained = await jobs.get_job(failed.id)
    assert retained is not None
    assert retained.status is status
    assert retained.last_error == "failure"
    client.delete_document.assert_not_awaited()

    path.unlink()
    events = [
        event
        async for event in source.discover(
            await sync.get_revision_snapshot("src"),
            known_uris=await sync.list_known_uris("src"),
        )
    ]
    assert [(event.uri, event.kind) for event in events] == [
        (uri, SourceEventKind.DELETE)
    ]


async def test_delete_with_a_revision_retires_sync_state(client, jobs, sync):
    uri = "https://example.com/a.md"
    await sync.upsert("src", uri, revision="e1", content_hash="m1", ingested=True)
    await sync.upsert("src", uri, revision="http-404")
    client.get_document_by_uri.return_value = Document(
        id="doc-1", content="", uri=uri, metadata={"source_id": "src"}
    )
    job = await jobs.enqueue("src", uri, JobOp.DELETE, revision="http-404")
    assert job is not None

    await _pool(client, jobs, sync).drain_once()

    assert (await jobs.get_job(job.id)).status is JobStatus.SUCCEEDED
    row = await sync.get_row("src", uri)
    assert row is not None
    assert row.revision == "http-404"
    assert row.last_ingested_at is None


async def test_ingest_without_a_revision_clears_the_stored_revision(client, jobs, sync):
    uri = "https://example.com/a.md"
    await sync.upsert("src", uri, revision="http-404")
    client._ingest_observed.return_value = Document(
        id="doc-1", content="x", uri=uri, metadata={"md5": "m1"}
    )
    job = await jobs.enqueue("src", uri, JobOp.UPSERT)
    assert job is not None

    await _pool(client, jobs, sync).drain_once()

    row = await sync.get_row("src", uri)
    assert row is not None
    assert row.revision is None
    assert row.content_hash == "m1"
    assert row.last_ingested_at is not None


async def test_successful_delete_prunes_dead_jobs_for_same_uri(client, jobs, sync):
    """Once a DELETE resolves a URI, any earlier UPSERT failure for the same
    (source_id, uri) is stale — auto-prune keeps the DLQ free of resolved
    entries."""
    # Stage a prior dead UPSERT (file-not-found style).
    upsert = await jobs.enqueue("src", "file:///gone.md", JobOp.UPSERT)
    assert upsert is not None
    claimed = await jobs.claim_next("prev-worker")
    assert claimed is not None
    await jobs.mark_dead(claimed.id, "File does not exist", "prev-worker")
    assert (await jobs.get_job(upsert.id)).status is JobStatus.DEAD

    # Now run a DELETE for the same URI.
    client.get_document_by_uri.return_value = Document(
        id="doc-9", content="", uri="file:///gone.md", metadata={"source_id": "src"}
    )
    delete = await jobs.enqueue("src", "file:///gone.md", JobOp.DELETE)
    assert delete is not None

    pool = _pool(client, jobs, sync)
    await pool.drain_once()

    assert (await jobs.get_job(delete.id)).status is JobStatus.SUCCEEDED
    # The stale dead UPSERT for the same URI is gone.
    assert await jobs.get_job(upsert.id) is None


async def test_permanent_error_without_revision_writes_no_marker(client, jobs, sync):
    """A permanent failure on a revision-less job (e.g. HTTP without ETag) writes
    no suppression marker — get_revision_snapshot omits revision-less rows, so it
    would re-enqueue on the next sweep. Documents the revision-less caveat."""
    client._ingest_observed.side_effect = PermanentError("unsupported")
    job = await jobs.enqueue("src", "https://x/y.bin", JobOp.UPSERT)
    assert job is not None

    pool = _pool(client, jobs, sync)
    await pool.drain_once()

    refreshed = await jobs.get_job(job.id)
    assert refreshed is not None
    assert refreshed.status is JobStatus.DEAD
    assert refreshed.last_error == "unsupported"
    assert await sync.get_revision_snapshot("src") == {}


async def test_permanent_error_with_revision_records_marker(client, jobs, sync):
    """A permanent failure on a revisioned job records the failed revision in
    sync_state (ingested=False) so discovery sees it as UNCHANGED and stops
    re-enqueuing it every sweep, until the file's revision changes."""
    client._ingest_observed.side_effect = PermanentError("encrypted")
    job = await jobs.enqueue("src", "file:///x/y.pdf", JobOp.UPSERT, revision="r0")
    assert job is not None

    pool = _pool(client, jobs, sync)
    await pool.drain_once()

    refreshed = await jobs.get_job(job.id)
    assert refreshed is not None
    assert refreshed.status is JobStatus.DEAD

    # Failed revision is recorded, so discovery treats the unchanged file as known.
    assert await sync.get_revision_snapshot("src") == {"file:///x/y.pdf": "r0"}
    # Recorded as a failure, not an ingestion.
    row = await sync.get_row("src", "file:///x/y.pdf")
    assert row is not None
    assert row.revision == "r0"
    assert row.last_ingested_at is None


async def test_a_rejection_is_recorded_rejected_with_its_marker(client, jobs, sync):
    from haiku.rag.hooks import DocumentRejected

    client._ingest_observed.side_effect = DocumentRejected("draft")
    job = await jobs.enqueue("src", "file:///x/y.md", JobOp.UPSERT, revision="r0")
    assert job is not None

    pool = _pool(client, jobs, sync)
    await pool.drain_once()

    refreshed = await jobs.get_job(job.id)
    assert refreshed is not None
    assert refreshed.status is JobStatus.REJECTED
    assert refreshed.last_error == "draft"
    row = await sync.get_row("src", "file:///x/y.md")
    assert row is not None
    assert row.revision == "r0"
    assert row.last_ingested_at is None


async def test_transient_exhausted_job_is_not_queued_again_while_unchanged(
    client, jobs, sync, tmp_path
):
    """A job dead after max_attempts records its revision, so the next sweep
    over the unchanged file queues nothing."""
    from haiku.rag.config import RetryPolicyConfig

    root = (tmp_path / "source").resolve()
    root.mkdir()
    path = root / "doc.md"
    path.write_text("body", encoding="utf-8")
    uri = path.as_uri()
    source = FSSource(root=root, source_id="src")
    poller = PeriodicPoller(
        source=source,
        config=FSSourceConfig(
            type="fs", id="src", root=root, retry=RetryPolicyConfig(max_attempts=1)
        ),
        job_repo=jobs,
        sync_repo=sync,
    )
    client._ingest_observed.side_effect = TransientError("blip")
    pool = _pool(client, jobs, sync, sources=[source])

    assert await poller._sweep_once()
    assert await pool.drain_once() == 1
    [job] = await jobs.list_jobs(source_id="src")
    assert job.status is JobStatus.DEAD
    row = await sync.get_row("src", uri)
    assert row is not None
    assert row.revision == await source.head(uri)
    assert row.last_ingested_at is None

    assert await poller._sweep_once()
    assert len(await jobs.list_jobs(source_id="src")) == 1


async def test_transient_exhausted_after_the_reaper_dead_lettered_it_writes_no_marker(
    client, jobs, sync
):
    """A worker finishing a last-attempt claim, already dead-lettered by the
    reaper, leaves the job and sync_state unchanged."""
    client._ingest_observed.side_effect = TransientError("blip")
    job = await jobs.enqueue("src", "u", JobOp.UPSERT, revision="r0", max_attempts=1)
    assert job is not None
    claimed = await jobs.claim_next("worker-A")
    assert claimed is not None
    [reaped] = await jobs.reap_stale(lease_ttl_seconds=0)

    pool = _pool(client, jobs, sync, worker_count=1)
    with capture_logs(_POOL_LOGGER, logging.WARNING) as records:
        await pool._process(claimed)

    assert await jobs.get_job(job.id) == reaped
    assert await sync.get_revision_snapshot("src") == {}
    assert any("lost claim" in r.getMessage() for r in records)


async def test_transient_error_reschedules_below_max_attempts(client, jobs, sync):
    client._ingest_observed.side_effect = TransientError("blip")
    job = await jobs.enqueue("src", "u", JobOp.UPSERT, max_attempts=3)
    assert job is not None

    # base_delay large enough that claim_next won't re-pick the job within
    # drain_once — we want exactly one process iteration.
    pool = _pool(
        client, jobs, sync, retry_policy=RetryPolicy(base_delay_s=60.0, jitter=0.0)
    )
    processed = await pool.drain_once()
    assert processed == 1

    refreshed = await jobs.get_job(job.id)
    assert refreshed is not None
    assert refreshed.status is JobStatus.QUEUED
    assert refreshed.last_error == "blip"
    assert refreshed.attempts == 1
    assert refreshed.scheduled_at > job.scheduled_at


async def test_transient_error_reschedules_with_the_sources_policy(client, jobs, sync):
    client._ingest_observed.side_effect = TransientError("blip")
    default = await jobs.enqueue("src", "a", JobOp.UPSERT, max_attempts=3)
    slow = await jobs.enqueue("slow", "b", JobOp.UPSERT, max_attempts=3)
    assert default is not None and slow is not None

    pool = _pool(
        client,
        jobs,
        sync,
        retry_policy=RetryPolicy(base_delay_s=60.0, jitter=0.0),
        source_retry_policies={"slow": RetryPolicy(base_delay_s=200.0, jitter=0.0)},
        source_ids=("src", "slow"),
    )
    started = datetime.now(UTC)
    while await pool.drain_once():
        pass

    default_job = await jobs.get_job(default.id)
    slow_job = await jobs.get_job(slow.id)
    assert default_job is not None and slow_job is not None
    assert default_job.attempts == slow_job.attempts == 1
    assert 50 < (default_job.scheduled_at - started).total_seconds() < 70
    assert 190 < (slow_job.scheduled_at - started).total_seconds() < 210


async def test_transient_error_at_max_attempts_marks_dead(client, jobs, sync, conn):
    client._ingest_observed.side_effect = TransientError("blip")
    job = await jobs.enqueue("src", "u", JobOp.UPSERT, max_attempts=1)
    assert job is not None

    pool = _pool(
        client, jobs, sync, retry_policy=RetryPolicy(base_delay_s=0.0, jitter=0.0)
    )
    await pool.drain_once()

    refreshed = await jobs.get_job(job.id)
    assert refreshed is not None
    # attempts started at 0, claim_next set it to 1 = max → dead
    assert refreshed.status is JobStatus.DEAD
    assert refreshed.attempts == 1


async def test_unknown_exception_caught_and_marked_dead(client, jobs, sync):
    """The classifier's fallback wraps any unrecognised Exception into
    TransientError, so an unknown error still flows through reschedule/DLQ
    rather than crashing the worker task."""

    class _Weird(Exception):
        pass

    client._ingest_observed.side_effect = _Weird("surprise")
    job = await jobs.enqueue("src", "u", JobOp.UPSERT, max_attempts=1)
    assert job is not None

    pool = _pool(
        client, jobs, sync, retry_policy=RetryPolicy(base_delay_s=0.0, jitter=0.0)
    )
    await pool.drain_once()
    refreshed = await jobs.get_job(job.id)
    assert refreshed is not None
    assert refreshed.status is JobStatus.DEAD


async def test_keyboard_interrupt_propagates_not_classified(client, jobs, sync):
    """KeyboardInterrupt / SystemExit / CancelledError signal runtime shutdown.
    The pipeline must not wrap them — the job stays 'claimed' for the reaper."""
    client._ingest_observed.side_effect = KeyboardInterrupt("ctrl-c")
    job = await jobs.enqueue("src", "u", JobOp.UPSERT)
    assert job is not None

    pool = _pool(client, jobs, sync)
    with pytest.raises(KeyboardInterrupt):
        await pool.drain_once()

    refreshed = await jobs.get_job(job.id)
    assert refreshed is not None
    assert refreshed.status is JobStatus.CLAIMED


async def test_drain_passes_configured_sources_to_client(client, jobs, sync):
    """The pool's `sources` list flows through run_job to
    client._ingest_observed so resolve_fetcher can pick the
    configured authenticated source over an adhoc adapter."""
    from haiku.rag.sources.http import HTTPSource

    client._ingest_observed.return_value = Document(
        id="d", content="x", uri="u", metadata={"md5": "m", "source_revision": "r"}
    )
    configured = HTTPSource(source_id="urls", headers={"Authorization": "Bearer abc"})
    await jobs.enqueue("src", "https://example.com/x", JobOp.UPSERT)

    pool = _pool(client, jobs, sync, sources=[configured])
    await pool.drain_once()

    kwargs = client._ingest_observed.await_args.kwargs
    assert kwargs["sources"] == [configured]


# --- start / stop lifecycle ---


async def test_workers_drain_queue_after_start(client, jobs, sync):
    client._ingest_observed.return_value = Document(
        id="doc", content="x", uri="u", metadata={"md5": "m", "source_revision": "e"}
    )
    for i in range(5):
        await jobs.enqueue("src", f"u{i}", JobOp.UPSERT)

    pool = _pool(client, jobs, sync, worker_count=3)
    await pool.start()
    try:
        # Wait until everything is succeeded or until a deadline.
        for _ in range(50):
            counts = await jobs.counts_by_status()
            if counts.get("succeeded", 0) == 5:
                break
            await asyncio.sleep(0.05)
    finally:
        await pool.stop()

    counts = await jobs.counts_by_status()
    assert counts.get("succeeded", 0) == 5


async def test_shutdown_grace_lets_inflight_job_complete(client, jobs, sync):
    """A short-running job in flight when stop() is called must finish before
    the pool returns. Cancellation is the timeout path, not the default."""
    finished = asyncio.Event()

    async def _slow_then_finish(*args, **kwargs):
        await asyncio.sleep(0.1)
        finished.set()
        return Document(
            id="doc",
            content="x",
            uri="u",
            metadata={"md5": "m", "source_revision": "e"},
        )

    client._ingest_observed.side_effect = _slow_then_finish
    await jobs.enqueue("src", "u", JobOp.UPSERT)

    pool = _pool(client, jobs, sync, worker_count=1)
    await pool.start()
    # Yield long enough for the worker to claim and enter _process.
    await asyncio.sleep(0.02)
    await asyncio.wait_for(pool.stop(), timeout=5.0)

    assert finished.is_set()
    counts = await jobs.counts_by_status()
    assert counts.get("succeeded", 0) == 1


async def test_shutdown_grace_timeout_releases_claim(client, jobs, sync):
    """When grace elapses and the worker is cancelled mid-job, the claim is
    released back to 'queued' so the next process can pick it up immediately
    — no waiting on the reaper's lease_ttl_s."""
    cancelled = asyncio.Event()

    async def _hangs_forever(*args, **kwargs):
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return Document(id="doc", content="x", uri="u")

    client._ingest_observed.side_effect = _hangs_forever
    job = await jobs.enqueue("src", "u", JobOp.UPSERT)
    assert job is not None

    pool = _pool(client, jobs, sync, worker_count=1)
    await pool.start()
    await asyncio.sleep(0.05)

    with pytest.raises(TimeoutError):
        await asyncio.wait_for(pool.stop(), timeout=0.2)

    assert cancelled.is_set()
    refreshed = await jobs.get_job(job.id)
    assert refreshed is not None
    assert refreshed.status is JobStatus.QUEUED
    assert refreshed.claimed_by is None
    # claim_next incremented attempts to 1; release_if_claimed decremented it
    # back to 0 because a cancellation isn't a failed attempt.
    assert refreshed.attempts == 0


# --- heartbeat / lease renewal ---


async def test_heartbeat_renews_a_job_longer_than_its_lease(client, jobs, sync):
    """The heartbeat renews the lease of a job that outlasts `lease_ttl_s`, and
    the job completes once."""
    calls = 0

    async def _slow(*args, **kwargs):
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.8)
        return Document(
            id="d", content="x", uri="u", metadata={"md5": "m", "source_revision": "r"}
        )

    client._ingest_observed.side_effect = _slow
    job = await jobs.enqueue("src", "u", JobOp.UPSERT)
    assert job is not None

    pool = _pool(
        client,
        jobs,
        sync,
        worker_count=1,
        lease_ttl_s=0.3,
        heartbeat_interval_s=0.05,
        reaper_interval_s=0.05,
    )
    await pool.start()
    heartbeats = set()
    try:
        for _ in range(100):
            refreshed = await jobs.get_job(job.id)
            if refreshed is not None and refreshed.status is JobStatus.CLAIMED:
                heartbeats.add(refreshed.last_heartbeat_at)
            if refreshed is not None and refreshed.status is JobStatus.SUCCEEDED:
                break
            await asyncio.sleep(0.05)
    finally:
        await pool.stop()

    refreshed = await jobs.get_job(job.id)
    assert refreshed is not None
    assert refreshed.status is JobStatus.SUCCEEDED
    assert calls == 1
    assert len(heartbeats) > 1, "the heartbeat did not renew the running job"


async def test_heartbeat_continues_during_graceful_stop(client, jobs, sync):
    """While stop() waits for an in-flight job to drain, the heartbeat keeps
    renewing its lease so a peer process doesn't reap it mid-drain."""
    release = asyncio.Event()

    async def _block(*args, **kwargs):
        await release.wait()
        return Document(
            id="d", content="x", uri="u", metadata={"md5": "m", "source_revision": "r"}
        )

    client._ingest_observed.side_effect = _block
    job = await jobs.enqueue("src", "u", JobOp.UPSERT)
    assert job is not None

    pool = _pool(
        client,
        jobs,
        sync,
        worker_count=1,
        lease_ttl_s=5,
        heartbeat_interval_s=0.05,
        reaper_interval_s=60,
    )
    await pool.start()
    stop_task: asyncio.Task | None = None
    try:
        for _ in range(100):
            refreshed = await jobs.get_job(job.id)
            if refreshed is not None and refreshed.status is JobStatus.CLAIMED:
                break
            await asyncio.sleep(0.02)
        assert refreshed is not None and refreshed.status is JobStatus.CLAIMED

        # Begin a graceful stop; it blocks until the job drains.
        stop_task = asyncio.create_task(pool.stop())
        await asyncio.sleep(0.05)
        first = (await jobs.get_job(job.id)).last_heartbeat_at
        await asyncio.sleep(0.2)
        second = (await jobs.get_job(job.id)).last_heartbeat_at
        assert first is not None and second is not None
        assert second > first, "heartbeat did not renew during graceful drain"
        assert not stop_task.done()

        release.set()
        await asyncio.wait_for(stop_task, timeout=2.0)
    finally:
        release.set()
        if stop_task is not None and not stop_task.done():
            await stop_task

    final = await jobs.get_job(job.id)
    assert final is not None and final.status is JobStatus.SUCCEEDED


async def test_stale_worker_exit_keeps_a_siblings_renewal_entry(client, jobs, sync):
    """Same-pool reaper race: worker A is processing J, the reaper resets it,
    sibling worker B re-claims J. A's eventual exit must not evict B's renewal
    entry, or B's lease would stop being renewed and J could be reaped again."""
    pool = _pool(client, jobs, sync, worker_count=2)
    worker_a, worker_b = pool._worker_id(0), pool._worker_id(1)

    pool._track_inflight("J", worker_a)
    # Reaper reset + sibling re-claim: B now owns J's renewal entry.
    pool._track_inflight("J", worker_b)
    assert pool._inflight["J"] == worker_b

    # A finally exits — must leave B's entry intact.
    pool._untrack_inflight("J", worker_a)
    assert pool._inflight.get("J") == worker_b

    # B's own exit clears it.
    pool._untrack_inflight("J", worker_b)
    assert "J" not in pool._inflight


async def test_forced_shutdown_cancels_heartbeat(client, jobs, sync):
    """When the shutdown grace elapses and stop() is cancelled, the heartbeat
    task is cancelled along with the workers — they are no longer draining."""

    async def _hangs_forever(*args, **kwargs):
        await asyncio.sleep(60)
        return Document(id="d", content="x", uri="u")

    client._ingest_observed.side_effect = _hangs_forever
    job = await jobs.enqueue("src", "u", JobOp.UPSERT)
    assert job is not None

    pool = _pool(client, jobs, sync, worker_count=1)
    await pool.start()
    await asyncio.sleep(0.05)
    assert pool.heartbeat_alive

    with pytest.raises(TimeoutError):
        await asyncio.wait_for(pool.stop(), timeout=0.2)
    # Let the cancellation settle.
    await asyncio.sleep(0.05)
    assert not pool.heartbeat_alive


async def test_heartbeat_survives_a_renewal_failure(
    client, jobs, sync, monkeypatch, caplog
):
    """A transient DB error during lease renewal is logged and the heartbeat
    keeps running, rather than dying and leaving in-flight leases unrenewed."""
    release = asyncio.Event()

    async def _block(*args, **kwargs):
        await release.wait()
        return Document(
            id="d", content="x", uri="u", metadata={"md5": "m", "source_revision": "r"}
        )

    client._ingest_observed.side_effect = _block

    calls = 0

    async def _boom(_claims):
        nonlocal calls
        calls += 1
        raise RuntimeError("queue unavailable")

    monkeypatch.setattr(jobs, "renew_claims", _boom)
    job = await jobs.enqueue("src", "u", JobOp.UPSERT)
    assert job is not None

    pool = _pool(
        client,
        jobs,
        sync,
        worker_count=1,
        lease_ttl_s=5,
        heartbeat_interval_s=0.05,
        reaper_interval_s=60,
    )
    await pool.start()
    try:
        with caplog.at_level("ERROR", logger="haiku.rag.ingester.workers.pool"):
            for _ in range(100):
                refreshed = await jobs.get_job(job.id)
                if refreshed is not None and refreshed.status is JobStatus.CLAIMED:
                    break
                await asyncio.sleep(0.02)
            await asyncio.sleep(0.2)
        assert calls >= 1
        assert pool.heartbeat_alive
        assert "Lease renewal failed" in caplog.text
    finally:
        release.set()
        await pool.stop()


async def test_heartbeat_done_callback_logs_unexpected_outcomes(
    client, jobs, sync, caplog
):
    """The done-callback surfaces a heartbeat that died or exited while the pool
    was still running — both should never happen, so they log loudly."""
    pool = _pool(client, jobs, sync, worker_count=0)

    async def _raises():
        raise RuntimeError("boom")

    died = asyncio.create_task(_raises())
    with pytest.raises(RuntimeError):
        await died
    with caplog.at_level("ERROR", logger="haiku.rag.ingester.workers.pool"):
        pool._on_heartbeat_done(died)
    assert "Heartbeat task died" in caplog.text

    async def _exits():
        return None

    exited = asyncio.create_task(_exits())
    await exited
    caplog.clear()
    with caplog.at_level("ERROR", logger="haiku.rag.ingester.workers.pool"):
        pool._on_heartbeat_done(exited)
    assert "exited while the pool was still running" in caplog.text


async def test_reaper_logs_when_it_resets_a_stale_claim(
    client, jobs, sync, conn, caplog
):
    """A claim that goes stale after startup (so boot-reap misses it) is reset
    by the periodic reaper, which logs the reset count."""
    from datetime import UTC, datetime, timedelta

    pool = _pool(
        client, jobs, sync, worker_count=0, reaper_interval_s=0.05, lease_ttl_s=1
    )
    await pool.start()
    try:
        job = await jobs.enqueue("src", "u", JobOp.UPSERT)
        assert job is not None
        claimed = await jobs.claim_next("external-worker")
        assert claimed is not None
        long_ago = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
        await conn.execute(
            "UPDATE jobs SET claimed_at = ?, last_heartbeat_at = ? WHERE id = ?",
            (long_ago, long_ago, job.id),
        )
        await conn.commit()

        # the reaper logs after its update commits, so wait for the log
        with caplog.at_level("INFO", logger="haiku.rag.ingester.workers.pool"):
            for _ in range(40):
                if "Reaper reset" in caplog.text:
                    break
                await asyncio.sleep(0.05)
        assert "Reaper reset" in caplog.text
        refreshed = await jobs.get_job(job.id)
        assert refreshed is not None and refreshed.status is JobStatus.QUEUED
    finally:
        await pool.stop()


async def test_worker_loses_claim_to_reaper_does_not_write_sync_state(
    client, jobs, sync
):
    """If the reaper resets a slow worker's claim and another worker re-claims
    the job, the original worker's mark_succeeded must be a no-op and its
    sync_state.upsert must not run — otherwise we'd overwrite freshly-written
    state from the re-claiming worker."""
    client._ingest_observed.return_value = Document(
        id="doc-A", content="x", uri="u", metadata={"md5": "A", "source_revision": "A"}
    )
    job = await jobs.enqueue("src", "u", JobOp.UPSERT)
    assert job is not None
    claimed_by_a = await jobs.claim_next("worker-A")
    assert claimed_by_a is not None
    # Reaper resets A's claim, worker-B re-claims.
    await jobs.reap_stale(lease_ttl_seconds=0)
    await jobs.claim_next("worker-B")

    pool = _pool(client, jobs, sync, worker_count=1)
    # Drive A's _process directly with A's (now stale) Job snapshot.
    await pool._process(claimed_by_a)

    refreshed = await jobs.get_job(job.id)
    assert refreshed is not None
    # B still owns the claim — A's mark_succeeded was a no-op.
    assert refreshed.status is JobStatus.CLAIMED
    assert refreshed.claimed_by == "worker-B"
    # And sync_state must be untouched.
    assert await sync.get_revision_snapshot("src") == {}


async def test_permanent_error_loses_claim_to_reaper_writes_no_marker(
    client, jobs, sync
):
    """If the reaper resets the claim and another worker re-claims before a
    permanent failure is recorded, the original worker's mark_dead is a no-op
    and it writes no failure marker — the re-claiming worker drives the
    outcome, so the stale worker must not stamp sync_state."""
    client._ingest_observed.side_effect = PermanentError("encrypted")
    job = await jobs.enqueue("src", "u", JobOp.UPSERT, revision="r0")
    assert job is not None
    claimed_by_a = await jobs.claim_next("worker-A")
    assert claimed_by_a is not None
    # Reaper resets A's claim, worker-B re-claims.
    await jobs.reap_stale(lease_ttl_seconds=0)
    await jobs.claim_next("worker-B")

    pool = _pool(client, jobs, sync, worker_count=1)
    # Drive A's _process with A's (now stale) Job snapshot.
    await pool._process(claimed_by_a)

    refreshed = await jobs.get_job(job.id)
    assert refreshed is not None
    # B still owns the claim — A's mark_dead was a no-op.
    assert refreshed.status is JobStatus.CLAIMED
    assert refreshed.claimed_by == "worker-B"
    # No failure marker written despite a revision being present.
    assert await sync.get_revision_snapshot("src") == {}


async def test_cancel_cleanup_survives_second_cancel(client, jobs, sync, monkeypatch):
    """A second cancel arriving while the cancel-handler is awaiting
    release_if_claimed must not strand the claim. The shielded await may
    raise CancelledError, but the underlying SQL update keeps running and
    completes the release as an orphan task."""
    release_entered = asyncio.Event()
    release_done = asyncio.Event()

    real_release = jobs.release_if_claimed

    async def _slow_release(job_id, claimed_by):
        release_entered.set()
        # Long enough for the second cancel to arrive mid-update.
        await asyncio.sleep(0.2)
        result = await real_release(job_id, claimed_by)
        release_done.set()
        return result

    monkeypatch.setattr(jobs, "release_if_claimed", _slow_release)

    ingesting = asyncio.Event()

    async def _hangs_forever(*args, **kwargs):
        ingesting.set()
        await asyncio.sleep(60)
        return Document(id="doc", content="x", uri="u")

    client._ingest_observed.side_effect = _hangs_forever
    job = await jobs.enqueue("src", "u", JobOp.UPSERT)
    assert job is not None

    pool = _pool(client, jobs, sync, worker_count=1)
    await pool.start()
    try:
        await asyncio.wait_for(ingesting.wait(), timeout=1.0)
        worker_task = pool._workers[0]
        worker_task.cancel()
        # Wait until the worker is inside the shielded release call.
        await asyncio.wait_for(release_entered.wait(), timeout=1.0)
        # Second cancel mid-cleanup. Shield holds the SQL update upright.
        worker_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await worker_task
        # Background release Task still alive; let it finish.
        await asyncio.wait_for(release_done.wait(), timeout=1.0)
    finally:
        await pool.stop()

    refreshed = await jobs.get_job(job.id)
    assert refreshed is not None
    assert refreshed.status is JobStatus.QUEUED
    assert refreshed.claimed_by is None


async def test_drain_pending_releases_waits_for_orphan_releases(
    client, jobs, sync, monkeypatch
):
    """When the worker is cancelled twice (shutdown_grace_s timeout path) it
    exits before its release_if_claimed Task completes, leaving an orphan.
    drain_pending_releases waits for that orphan so the SQL update lands
    before the lifecycle owner closes the queue connection."""
    real_release = jobs.release_if_claimed
    release_entered = asyncio.Event()

    async def _slow_release(job_id, claimed_by):
        release_entered.set()
        await asyncio.sleep(0.15)
        return await real_release(job_id, claimed_by)

    monkeypatch.setattr(jobs, "release_if_claimed", _slow_release)

    ingesting = asyncio.Event()

    async def _hangs_forever(*args, **kwargs):
        ingesting.set()
        await asyncio.sleep(60)
        return Document(id="doc", content="x", uri="u")

    client._ingest_observed.side_effect = _hangs_forever
    job = await jobs.enqueue("src", "u", JobOp.UPSERT)
    assert job is not None

    pool = _pool(client, jobs, sync, worker_count=1)
    await pool.start()
    try:
        await asyncio.wait_for(ingesting.wait(), timeout=1.0)
        worker_task = pool._workers[0]
        worker_task.cancel()
        await asyncio.wait_for(release_entered.wait(), timeout=1.0)
        worker_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await worker_task

        # At this point the orphan release is still running. drain returns
        # the count that landed within the timeout.
        assert len(pool._pending_releases) == 1
        landed = await pool.drain_pending_releases(timeout=1.0)
        assert landed == 1
        assert pool._pending_releases == set()
    finally:
        await pool.stop()

    refreshed = await jobs.get_job(job.id)
    assert refreshed is not None
    assert refreshed.status is JobStatus.QUEUED


async def test_drain_pending_releases_with_no_orphans_is_noop(client, jobs, sync):
    """Common case: nothing to drain — drain returns 0 immediately, no
    asyncio.wait against an empty set."""
    pool = _pool(client, jobs, sync, worker_count=1)
    assert await pool.drain_pending_releases() == 0


async def test_live_workers_drops_when_a_worker_finishes(client, jobs, sync):
    """live_workers powers /health's degraded signal. When a worker task
    has completed (crashed or exited), it must no longer count."""
    pool = _pool(client, jobs, sync, worker_count=2)
    await pool.start()
    try:
        assert pool.live_workers == 2
        # Cancel one worker directly to simulate a crash.
        pool._workers[0].cancel()
        await asyncio.gather(pool._workers[0], return_exceptions=True)
        assert pool.live_workers == 1
    finally:
        await pool.stop()


async def test_double_start_raises(client, jobs, sync):
    pool = _pool(client, jobs, sync, worker_count=1)
    await pool.start()
    try:
        with pytest.raises(RuntimeError, match="already started"):
            await pool.start()
    finally:
        await pool.stop()


# --- per-source circuit breaker ---


async def test_breaker_opens_after_n_consecutive_transient_failures(client, jobs, sync):
    """N back-to-back TransientErrors from one source flips that source's
    breaker open. While open, _worker_loop excludes the source from
    claim_next so its other jobs don't burn attempts during the same outage."""
    from haiku.rag.ingester.workers.pool import _WORKER_BREAKER_THRESHOLD

    client._ingest_observed.side_effect = TransientError("downstream down")
    # Enough jobs to trip the breaker on attempt 1 of each, with one extra
    # that should remain unclaimed.
    for i in range(_WORKER_BREAKER_THRESHOLD + 1):
        await jobs.enqueue("src", f"u{i}", JobOp.UPSERT, max_attempts=5)

    pool = _pool(
        client, jobs, sync, retry_policy=RetryPolicy(base_delay_s=60.0, jitter=0.0)
    )
    # Drain one job at a time so the breaker can tick before the next claim.
    for _ in range(_WORKER_BREAKER_THRESHOLD):
        await pool.drain_once()
    assert pool.breaker_open is True

    # drain_once claims without the breaker exclusion (it's intended for
    # tests), so it would still process more jobs. The exclusion lives in
    # _worker_loop: a fresh worker with this source's breaker open won't
    # claim its jobs.
    remaining_before = len(await jobs.list_jobs(status=JobStatus.QUEUED, limit=500))
    assert remaining_before >= 1


async def test_breaker_open_emits_logfire_event(client, jobs, sync, monkeypatch):
    """The worker breaker opening emits exactly one structured Logfire event
    (on the closed->open transition, not on every failure), tagged with the
    source so it's queryable without scraping stderr logs."""
    from haiku.rag.ingester.workers import pool as pool_module
    from haiku.rag.ingester.workers.pool import _WORKER_BREAKER_THRESHOLD

    events: list[dict] = []

    def _capture(msg, /, **attrs):
        events.append({"msg": msg, **attrs})

    monkeypatch.setattr(pool_module.logfire, "warn", _capture)

    client._ingest_observed.side_effect = TransientError("downstream down")
    for i in range(_WORKER_BREAKER_THRESHOLD + 2):
        await jobs.enqueue("src", f"u{i}", JobOp.UPSERT, max_attempts=5)

    pool = _pool(
        client, jobs, sync, retry_policy=RetryPolicy(base_delay_s=60.0, jitter=0.0)
    )
    # Drain past the threshold: the transition fires once, later failures don't.
    for _ in range(_WORKER_BREAKER_THRESHOLD + 1):
        await pool.drain_once()
    assert pool.breaker_open is True

    assert len(events) == 1
    assert events[0]["source_id"] == "src"


async def test_breaker_pauses_worker_loop_claims(client, jobs, sync):
    """Worker loop honours the breaker: an open source is excluded from
    claim_next, so its queued jobs stay queued until the breaker closes."""
    pool = _pool(client, jobs, sync, worker_count=1, poll_idle_interval_s=0.02)
    # Force the source's breaker open without touching the queue.
    for _ in range(10):
        pool._breaker_for("src").record_failure()
    assert pool.breaker_open is True

    await jobs.enqueue("src", "u", JobOp.UPSERT)
    await pool.start()
    try:
        # Even with a queued job available and a live worker, the exclusion
        # keeps the job in 'queued' state.
        await asyncio.sleep(0.1)
        refreshed = await jobs.list_jobs(status=JobStatus.QUEUED, limit=10)
        assert len(refreshed) == 1
    finally:
        await pool.stop()


async def test_breaker_closes_on_successful_probe(client, jobs, sync):
    """After cooldown, the next probe is allowed through; if it succeeds,
    record_success clears the breaker so workers fully resume."""
    client._ingest_observed.return_value = Document(
        id="d", content="x", uri="u", metadata={"md5": "m", "source_revision": "r"}
    )
    pool = _pool(client, jobs, sync)
    # Open the source's breaker, then collapse the cooldown so is_open returns
    # False on the next check (the breaker's three-state model probes after
    # cooldown).
    breaker = pool._breaker_for("src")
    for _ in range(10):
        breaker.record_failure()
    breaker._opened_at = 0.0  # type: ignore[attr-defined]
    assert pool.breaker_open is False  # cooldown elapsed → probe allowed

    await jobs.enqueue("src", "u", JobOp.UPSERT)
    await pool.drain_once()

    # The successful job ticks record_success which clears the breaker.
    assert pool.breaker_consecutive_failures == 0


async def test_breaker_closes_when_success_lands_while_open(client, jobs, sync, caplog):
    """A job that succeeds while the source's breaker is still open (drained
    directly, bypassing the paused-source skip) closes it and logs recovery."""
    client._ingest_observed.return_value = Document(
        id="d", content="x", uri="u", metadata={"md5": "m", "source_revision": "r"}
    )
    pool = _pool(client, jobs, sync)
    breaker = pool._breaker_for("src")
    for _ in range(10):
        breaker.record_failure()
    assert breaker.is_open

    await jobs.enqueue("src", "u", JobOp.UPSERT)
    with caplog.at_level("INFO", logger="haiku.rag.ingester.workers.pool"):
        await pool.drain_once()
    assert pool.breaker_consecutive_failures == 0
    assert "Worker breaker closed" in caplog.text


async def test_breaker_isolates_sources(client, jobs, sync):
    """An open breaker pauses only the failing source. Workers keep draining
    a healthy source's jobs while the failing source's jobs stay queued."""

    def _route(
        uri,
        *,
        sources=None,
        source_id=None,
        metadata_provider=None,
        observed_revision=None,
    ):
        if source_id == "bad":
            raise TransientError("downstream down")
        return Document(
            id="d", content="x", uri=uri, metadata={"md5": "m", "source_revision": "r"}
        )

    client._ingest_observed.side_effect = _route

    for i in range(3):
        await jobs.enqueue("bad", f"b{i}", JobOp.UPSERT)
        await jobs.enqueue("good", f"g{i}", JobOp.UPSERT)

    pool = _pool(
        client,
        jobs,
        sync,
        worker_count=2,
        poll_idle_interval_s=0.02,
        source_ids=("bad", "good"),
    )
    # Open the bad source's breaker without touching the queue.
    for _ in range(10):
        pool._breaker_for("bad").record_failure()

    async def _good_jobs_drained():
        while True:
            done = await jobs.list_jobs(status=JobStatus.SUCCEEDED, limit=50)
            if len(done) == 3:
                return done
            await asyncio.sleep(0.02)

    await pool.start()
    try:
        succeeded = await asyncio.wait_for(_good_jobs_drained(), timeout=5.0)
        queued = await jobs.list_jobs(status=JobStatus.QUEUED, limit=50)
    finally:
        await pool.stop()

    assert {j.uri for j in succeeded} == {"g0", "g1", "g2"}
    assert {j.uri for j in queued} == {"b0", "b1", "b2"}
    assert [j.attempts for j in queued] == [0, 0, 0]


async def test_breaker_ignores_permanent_errors(client, jobs, sync):
    """Permanent errors are about the document, not downstream — they
    shouldn't poison the breaker against unrelated jobs."""
    from haiku.rag.ingester.workers.pool import _WORKER_BREAKER_THRESHOLD

    client._ingest_observed.side_effect = PermanentError("bad URI")
    for i in range(_WORKER_BREAKER_THRESHOLD + 2):
        await jobs.enqueue("src", f"u{i}", JobOp.UPSERT)

    pool = _pool(client, jobs, sync)
    await pool.drain_once()
    assert pool.breaker_open is False
    assert pool.breaker_consecutive_failures == 0


# --- sync_state write resilience ---


async def test_sync_state_write_failure_does_not_crash_worker(
    client, jobs, sync, monkeypatch
):
    """If the sync_state write fails after mark_succeeded, the worker should
    log the error and continue rather than crashing. The job is already
    marked succeeded — a stale sync_state just means a redundant re-ingest
    on the next sweep."""
    client._ingest_observed.return_value = Document(
        id="d", content="x", uri="u", metadata={"md5": "m", "source_revision": "r"}
    )
    await jobs.enqueue("src", "u", JobOp.UPSERT)

    original_upsert = sync.upsert

    async def _failing_upsert(*args, **kwargs):
        # Only fail for ingested=True (the post-success write)
        if kwargs.get("ingested"):
            raise OSError("disk full")
        return await original_upsert(*args, **kwargs)

    monkeypatch.setattr(sync, "upsert", _failing_upsert)

    pool = _pool(client, jobs, sync)
    # drain_once should complete without raising
    processed = await pool.drain_once()
    assert processed == 1

    # Job should still be marked succeeded
    listed = await jobs.list_jobs(status=JobStatus.SUCCEEDED)
    assert len(listed) == 1


async def test_permanent_failure_marker_write_failure_does_not_crash_worker(
    client, jobs, sync, monkeypatch
):
    """If the permanent-failure sync_state marker write fails after mark_dead,
    the worker logs and continues rather than crashing. The job is already dead;
    a missing marker just means the file may re-enqueue on the next sweep."""
    client._ingest_observed.side_effect = PermanentError("encrypted")
    await jobs.enqueue("src", "file:///x/y.pdf", JobOp.UPSERT, revision="r0")

    async def _failing_upsert(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(sync, "upsert", _failing_upsert)

    pool = _pool(client, jobs, sync)
    # drain_once should complete without raising despite the marker write failing.
    processed = await pool.drain_once()
    assert processed == 1

    # Job is still dead — the marker write failure must not undo that.
    listed = await jobs.list_jobs(status=JobStatus.DEAD)
    assert len(listed) == 1


# --- reaper ---


async def test_boot_reap_resets_stale_pre_existing_claims(client, jobs, sync, conn):
    """A SIGKILL'd previous process leaves a stale claim (its lease stopped
    being renewed). WorkerPool.start() sweeps it so fresh workers can take it
    over."""
    from datetime import UTC, datetime, timedelta

    await jobs.enqueue("src", "u", JobOp.UPSERT)
    pre_claimed = await jobs.claim_next("ghost-worker")
    assert pre_claimed is not None
    assert pre_claimed.status is JobStatus.CLAIMED

    # The ghost stopped renewing an hour ago.
    long_ago = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
    await conn.execute(
        "UPDATE jobs SET claimed_at = ?, last_heartbeat_at = ? WHERE id = ?",
        (long_ago, long_ago, pre_claimed.id),
    )
    await conn.commit()

    pool = _pool(client, jobs, sync, worker_count=0)
    await pool.start()
    try:
        refreshed = await jobs.get_job(pre_claimed.id)
        assert refreshed is not None
        assert refreshed.status is JobStatus.QUEUED
        assert refreshed.claimed_by is None
        assert refreshed.attempts == 1
    finally:
        await pool.stop()


async def test_boot_reap_dead_letters_a_claim_on_its_last_attempt(
    client, jobs, sync, conn
):
    job = await jobs.enqueue("src", "u", JobOp.UPSERT, revision="r1", max_attempts=1)
    assert job is not None
    assert await jobs.claim_next("ghost-worker") is not None
    await _backdate_lease(conn, job.id)

    pool = _pool(client, jobs, sync, worker_count=0)
    await pool.start()
    await pool.stop()

    refreshed = await jobs.get_job(job.id)
    assert refreshed is not None
    assert refreshed.status is JobStatus.DEAD and refreshed.conversion_stalled
    assert await sync.get_revision_snapshot("src") == {"u": "r1"}
    assert await sync.list_ingested_uris("src") == set()


async def test_the_reaper_dead_letters_a_claim_on_its_last_attempt(
    client, jobs, sync, conn
):
    pool = _pool(
        client, jobs, sync, worker_count=0, reaper_interval_s=0.05, lease_ttl_s=1
    )
    await pool.start()
    try:
        job = await jobs.enqueue(
            "src", "u", JobOp.UPSERT, revision="r1", max_attempts=1
        )
        assert job is not None
        assert await jobs.claim_next("external-worker") is not None
        await _backdate_lease(conn, job.id)
        await _wait_for_status(jobs, job.id, JobStatus.DEAD)
        for _ in range(100):
            if await sync.get_revision_snapshot("src"):
                break
            await asyncio.sleep(0.02)
    finally:
        await pool.stop()

    assert await sync.get_revision_snapshot("src") == {"u": "r1"}


async def test_boot_reap_leaves_a_peer_process_fresh_claim_alone(client, jobs, sync):
    """A peer process sharing the queue holds a freshly-claimed job. Our
    startup boot-reap must not wipe its live claim."""
    await jobs.enqueue("src", "u", JobOp.UPSERT)
    peer_claim = await jobs.claim_next("peer-worker")
    assert peer_claim is not None

    pool = _pool(client, jobs, sync, worker_count=0)
    await pool.start()
    try:
        refreshed = await jobs.get_job(peer_claim.id)
        assert refreshed is not None
        assert refreshed.status is JobStatus.CLAIMED
        assert refreshed.claimed_by == "peer-worker"
    finally:
        await pool.stop()


async def test_reaper_resets_stale_claims(client, jobs, sync, conn):
    from datetime import UTC, datetime, timedelta

    job = await jobs.enqueue("src", "u", JobOp.UPSERT)
    claimed = await jobs.claim_next("worker-old")
    assert claimed is not None

    # Push the lease back so reap_stale picks it up.
    long_ago = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
    await conn.execute(
        "UPDATE jobs SET claimed_at = ?, last_heartbeat_at = ? WHERE id = ?",
        (long_ago, long_ago, job.id),
    )
    await conn.commit()

    pool = _pool(
        client,
        jobs,
        sync,
        worker_count=0,
        reaper_interval_s=0.05,
        lease_ttl_s=1,
    )
    await pool.start()
    try:
        for _ in range(30):
            refreshed = await jobs.get_job(job.id)
            if refreshed is not None and refreshed.status is JobStatus.QUEUED:
                break
            await asyncio.sleep(0.05)
    finally:
        await pool.stop()

    refreshed = await jobs.get_job(job.id)
    assert refreshed is not None
    assert refreshed.status is JobStatus.QUEUED


async def _backdate_lease(conn, job_id: str) -> None:
    long_ago = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
    await conn.execute(
        "UPDATE jobs SET claimed_at = ?, last_heartbeat_at = ? WHERE id = ?",
        (long_ago, long_ago, job_id),
    )
    await conn.commit()


async def _wait_for_status(jobs, job_id: str, status: JobStatus) -> None:
    for _ in range(100):
        job = await jobs.get_job(job_id)
        if job is not None and job.status is status:
            return
        await asyncio.sleep(0.02)
    raise AssertionError(f"job {job_id} never reached {status}")


async def test_reaper_leaves_a_running_job_with_a_stale_lease(jobs, sync, conn):
    """A lease that reads stale because the wall clock jumped or the process
    was frozen does not cost a running job its claim."""
    job = await jobs.enqueue("src", "u", JobOp.UPSERT)
    assert job is not None
    gate = asyncio.Event()
    client = _gated_client(gate)
    pool = _pool(
        client,
        jobs,
        sync,
        worker_count=1,
        lease_ttl_s=1,
        heartbeat_interval_s=60,
        reaper_interval_s=0.05,
    )
    await pool.start()
    try:
        await _wait_for_status(jobs, job.id, JobStatus.CLAIMED)
        claimed_by = (await jobs.get_job(job.id)).claimed_by
        await _backdate_lease(conn, job.id)
        await asyncio.sleep(0.3)
        held = await jobs.get_job(job.id)
        assert held is not None and held.status is JobStatus.CLAIMED
        assert held.claimed_by == claimed_by
        gate.set()
        await _wait_for_status(jobs, job.id, JobStatus.SUCCEEDED)
    finally:
        gate.set()
        await pool.stop()
    assert client._ingest_observed.await_count == 1


def _database_locked() -> OperationalError:
    return OperationalError(
        "UPDATE jobs", {}, sqlite3.OperationalError("database is locked")
    )


def _loop_retry_after(
    monkeypatch, delay_s: float, *, max_delay_s: float | None = None
) -> None:
    monkeypatch.setattr(
        pool_module,
        "_LOOP_RETRY",
        RetryPolicy(
            base_delay_s=delay_s, max_delay_s=max_delay_s or delay_s, jitter=0.0
        ),
    )


async def test_a_worker_survives_a_failed_claim(client, jobs, sync, monkeypatch):
    _loop_retry_after(monkeypatch, 0.01)
    client._ingest_observed.return_value = Document(
        id="d", content="x", uri="u", metadata={"md5": "m", "source_revision": "r"}
    )
    claim_next = jobs.claim_next
    claims = 0

    async def _locked_once(worker_id, *, source_ids=None):
        nonlocal claims
        claims += 1
        if claims == 1:
            raise _database_locked()
        return await claim_next(worker_id, source_ids=source_ids)

    monkeypatch.setattr(jobs, "claim_next", _locked_once)
    job = await jobs.enqueue("src", "u", JobOp.UPSERT)
    assert job is not None
    pool = _pool(client, jobs, sync, worker_count=1)
    with capture_logs(_POOL_LOGGER, logging.ERROR) as records:
        await pool.start()
        try:
            await _wait_for_status(jobs, job.id, JobStatus.SUCCEEDED)
            assert pool.live_workers == 1
        finally:
            await pool.stop()

    assert len(records) == 1
    assert isinstance(records[0].exc_info, tuple)
    assert isinstance(records[0].exc_info[1], OperationalError)


async def test_a_workers_backoff_resets_after_a_good_iteration(
    client, jobs, sync, monkeypatch
):
    _loop_retry_after(monkeypatch, 0.1, max_delay_s=1.0)
    claims = 0

    async def _locked_except_third(worker_id, *, source_ids=None):
        nonlocal claims
        claims += 1
        if claims != 3:
            raise _database_locked()
        return None

    monkeypatch.setattr(jobs, "claim_next", _locked_except_third)
    pool = _pool(client, jobs, sync, worker_count=1)
    with capture_logs(_POOL_LOGGER, logging.ERROR) as records:
        await pool.start()
        try:
            for _ in range(100):
                if claims >= 5:
                    break
                await asyncio.sleep(0.05)
        finally:
            await pool.stop()

    assert [record.getMessage().split()[-1] for record in records[:4]] == [
        "0.1s",
        "0.2s",
        "0.1s",
        "0.2s",
    ]


async def test_a_job_whose_processing_raised_is_reaped_and_completed(
    jobs, sync, conn, monkeypatch
):
    """A job whose processing raised past the pool stays claimed and
    untracked until the reaper returns it to the queue, and the surviving
    worker completes it."""
    _loop_retry_after(monkeypatch, 0.01)
    raised = asyncio.Event()
    mark_succeeded = jobs.mark_succeeded

    async def _fails_once(*args, **kwargs):
        if not raised.is_set():
            raised.set()
            raise RuntimeError("queue write failed")
        return await mark_succeeded(*args, **kwargs)

    monkeypatch.setattr(jobs, "mark_succeeded", _fails_once)
    pool = _pool(
        _ingesting_client(),
        jobs,
        sync,
        worker_count=1,
        lease_ttl_s=1,
        heartbeat_interval_s=60,
        reaper_interval_s=0.05,
    )
    with capture_logs(_POOL_LOGGER, logging.ERROR) as records:
        await pool.start()
        try:
            job = await jobs.enqueue("src", "u", JobOp.UPSERT)
            assert job is not None
            await asyncio.wait_for(raised.wait(), timeout=5)
            assert pool.live_workers == 1
            orphan = await jobs.get_job(job.id)
            assert orphan is not None and orphan.status is JobStatus.CLAIMED
            await _backdate_lease(conn, job.id)
            await _wait_for_status(jobs, job.id, JobStatus.SUCCEEDED)
        finally:
            await pool.stop()

    assert len(records) == 1
    assert isinstance(records[0].exc_info, tuple)
    assert isinstance(records[0].exc_info[1], RuntimeError)


async def test_the_reaper_survives_a_failed_pass(client, jobs, sync, conn, monkeypatch):
    reap_stale = jobs.reap_stale
    passes = 0

    async def _locked_on_first_pass(*args, **kwargs):
        nonlocal passes
        passes += 1
        if passes == 2:
            raise _database_locked()
        return await reap_stale(*args, **kwargs)

    monkeypatch.setattr(jobs, "reap_stale", _locked_on_first_pass)
    pool = _pool(
        client, jobs, sync, worker_count=0, reaper_interval_s=0.05, lease_ttl_s=1
    )
    with capture_logs(_POOL_LOGGER, logging.ERROR) as records:
        await pool.start()
        try:
            job = await jobs.enqueue("src", "u", JobOp.UPSERT)
            assert job is not None
            assert await jobs.claim_next("external-worker") is not None
            await _backdate_lease(conn, job.id)
            await _wait_for_status(jobs, job.id, JobStatus.QUEUED)
        finally:
            await pool.stop()

    assert passes >= 3
    assert len(records) == 1
    assert isinstance(records[0].exc_info, tuple)
    assert isinstance(records[0].exc_info[1], OperationalError)


async def test_reaper_waits_for_a_claim_in_progress(jobs, sync, conn, monkeypatch):
    """A claim written to the queue but not yet tracked by the pool is not
    reaped: the reaper waits for the claim to be tracked."""
    job = await jobs.enqueue("src", "u", JobOp.UPSERT)
    assert job is not None
    claimed, release = asyncio.Event(), asyncio.Event()
    claim_next = jobs.claim_next

    async def _paused(worker_id, *, source_ids=None):
        result = await claim_next(worker_id, source_ids=source_ids)
        if result is not None:
            claimed.set()
            await release.wait()
        return result

    monkeypatch.setattr(jobs, "claim_next", _paused)
    gate = asyncio.Event()
    pool = _pool(
        _gated_client(gate),
        jobs,
        sync,
        worker_count=1,
        lease_ttl_s=1,
        heartbeat_interval_s=60,
        reaper_interval_s=0.05,
    )
    await pool.start()
    try:
        await claimed.wait()
        await _backdate_lease(conn, job.id)
        await asyncio.sleep(0.3)
        release.set()
        await asyncio.sleep(0.3)
        held = await jobs.get_job(job.id)
        assert held is not None and held.status is JobStatus.CLAIMED
        gate.set()
        await _wait_for_status(jobs, job.id, JobStatus.SUCCEEDED)
    finally:
        gate.set()
        release.set()
        await pool.stop()


async def test_reaper_prunes_old_terminal_jobs(client, jobs, sync, conn):
    from datetime import UTC, datetime, timedelta

    job = await jobs.enqueue("src", "u", JobOp.UPSERT)
    await jobs.claim_next("w")
    await jobs.mark_succeeded(job.id, "w")

    # Backdate completed_at so prune_terminal picks it up.
    long_ago = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
    await conn.execute(
        "UPDATE jobs SET completed_at = ? WHERE id = ?", (long_ago, job.id)
    )
    await conn.commit()

    pool = _pool(
        client,
        jobs,
        sync,
        worker_count=0,
        reaper_interval_s=0.05,
        retention_s=1,
    )
    await pool.start()
    try:
        for _ in range(30):
            if await jobs.get_job(job.id) is None:
                break
            await asyncio.sleep(0.05)
    finally:
        await pool.stop()

    assert await jobs.get_job(job.id) is None


async def test_reaper_keeps_terminal_jobs_within_the_retention(
    client, jobs, sync, monkeypatch
):
    job = await jobs.enqueue("src", "u", JobOp.UPSERT)
    await jobs.claim_next("w")
    await jobs.mark_succeeded(job.id, "w")
    prune_terminal = jobs.prune_terminal
    pruned: list[int] = []
    swept = asyncio.Event()

    async def recorded(max_age_seconds):
        pruned.append(await prune_terminal(max_age_seconds))
        swept.set()
        return pruned[-1]

    monkeypatch.setattr(jobs, "prune_terminal", recorded)
    pool = _pool(
        client, jobs, sync, worker_count=0, reaper_interval_s=0.01, retention_s=3600
    )
    with capture_logs(_POOL_LOGGER, logging.INFO) as records:
        await pool.start()
        try:
            await asyncio.wait_for(swept.wait(), timeout=5)
        finally:
            await pool.stop()

    assert pruned[0] == 0
    assert not [r for r in records if "pruned" in r.getMessage()]
    refreshed = await jobs.get_job(job.id)
    assert refreshed is not None
    assert refreshed.status is JobStatus.SUCCEEDED


async def test_stopping_a_pool_that_never_started_returns(client, jobs, sync):
    pool = _pool(client, jobs, sync)
    await pool.stop()
    assert pool.live_workers == 0


async def test_reaper_skips_prune_when_retention_none(client, jobs, sync, conn):
    from datetime import UTC, datetime, timedelta

    job = await jobs.enqueue("src", "u", JobOp.UPSERT)
    await jobs.claim_next("w")
    await jobs.mark_succeeded(job.id, "w")

    long_ago = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
    await conn.execute(
        "UPDATE jobs SET completed_at = ? WHERE id = ?", (long_ago, job.id)
    )
    await conn.commit()

    pool = _pool(
        client,
        jobs,
        sync,
        worker_count=0,
        reaper_interval_s=0.05,
        retention_s=None,
    )
    await pool.start()
    try:
        await asyncio.sleep(0.3)
    finally:
        await pool.stop()

    refreshed = await jobs.get_job(job.id)
    assert refreshed is not None
    assert refreshed.status is JobStatus.SUCCEEDED


async def test_fatal_permanent_error_terminates_after_the_job_is_dead(
    client, jobs, sync, monkeypatch
):
    """The job must be recorded dead before the process goes. Terminating
    first leaves the claim to the reaper, which returns it to the queue."""
    from haiku.rag.ingester.workers import pool as pool_module

    client._ingest_observed.side_effect = PermanentError(
        "conversion deadline: took too long", fatal_to_process=True
    )
    job = await jobs.enqueue("src", "file:///x/y.pdf", JobOp.UPSERT, revision="r0")
    assert job is not None

    order: list[str] = []
    real_mark_dead = jobs.mark_dead
    real_upsert = sync.upsert

    async def _recording_mark_dead(*args, **kwargs):
        order.append("mark_dead")
        return await real_mark_dead(*args, **kwargs)

    async def _recording_upsert(*args, **kwargs):
        order.append("marker")
        return await real_upsert(*args, **kwargs)

    monkeypatch.setattr(jobs, "mark_dead", _recording_mark_dead)
    monkeypatch.setattr(sync, "upsert", _recording_upsert)
    monkeypatch.setattr(
        pool_module, "_terminate_wedged_process", lambda: order.append("exit")
    )

    pool = _pool(client, jobs, sync)
    await pool.drain_once()

    assert order == ["mark_dead", "marker", "exit"]
    refreshed = await jobs.get_job(job.id)
    assert refreshed is not None and refreshed.status is JobStatus.DEAD


async def _lost_claim(*args, **kwargs):
    return False


async def _queue_is_gone(*args, **kwargs):
    raise RuntimeError("queue is gone")


@pytest.mark.parametrize("mark_dead", [_lost_claim, _queue_is_gone])
async def test_fatal_error_terminates_whatever_mark_dead_does(
    client, jobs, sync, monkeypatch, mark_dead
):
    """A fatal error terminates the process even when mark_dead fails or rejects
    the claim."""
    from haiku.rag.ingester.workers import pool as pool_module

    client._ingest_observed.side_effect = PermanentError(
        "conversion deadline", conversion_stalled=True, fatal_to_process=True
    )
    job = await jobs.enqueue("src", "file:///x/y.pdf", JobOp.UPSERT)
    assert job is not None

    terminated = False

    def _fake_exit() -> None:
        nonlocal terminated
        terminated = True

    monkeypatch.setattr(jobs, "mark_dead", mark_dead)
    monkeypatch.setattr(pool_module, "_terminate_wedged_process", _fake_exit)

    pool = _pool(client, jobs, sync)
    if mark_dead is _queue_is_gone:
        with pytest.raises(RuntimeError, match="queue is gone"):
            await pool.drain_once()
    else:
        await pool.drain_once()

    assert terminated is True


# --- serving sources at run time ---


def _gated_client(gate: asyncio.Event) -> AsyncMock:
    client = _ingesting_client()
    ingest = client._ingest_observed.side_effect

    async def _slow(uri, **kwargs):
        await gate.wait()
        return ingest(uri, **kwargs)

    client._ingest_observed.side_effect = _slow
    return client


async def test_unserve_waits_for_a_claim_in_progress(jobs, sync, monkeypatch):
    job = await jobs.enqueue("src", "u", JobOp.UPSERT)
    assert job is not None
    claimed, release = asyncio.Event(), asyncio.Event()
    claim_next = jobs.claim_next

    async def _paused(worker_id, *, source_ids=None):
        result = await claim_next(worker_id, source_ids=source_ids)
        if result is not None:
            claimed.set()
            await release.wait()
        return result

    monkeypatch.setattr(jobs, "claim_next", _paused)
    gate = asyncio.Event()
    pool = _pool(_gated_client(gate), jobs, sync, worker_count=1)
    await pool.start()
    try:
        await claimed.wait()
        unserve = asyncio.create_task(pool.unserve(["src"]))
        await asyncio.sleep(0.05)
        assert not unserve.done()

        release.set()
        await asyncio.wait_for(unserve, timeout=5.0)
        assert job.id in pool._inflight

        idle = asyncio.create_task(pool.wait_idle(["src"]))
        await asyncio.sleep(0.05)
        assert not idle.done()
        gate.set()
        await asyncio.wait_for(idle, timeout=5.0)
    finally:
        gate.set()
        release.set()
        await pool.stop()
    done = await jobs.get_job(job.id)
    assert done is not None and done.status is JobStatus.SUCCEEDED


async def test_wait_idle_waits_for_an_execution_that_lost_its_claim(jobs, sync):
    """A reclaimed job runs twice. The reclaiming execution finishing first
    leaves the first one running, and `wait_idle` waits for it."""
    job = await jobs.enqueue("src", "u", JobOp.UPSERT)
    assert job is not None
    gate = asyncio.Event()
    client = _ingesting_client()
    ingest = client._ingest_observed.side_effect
    calls = 0

    async def _first_waits(uri, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            await gate.wait()
        return ingest(uri, **kwargs)

    client._ingest_observed.side_effect = _first_waits
    pool = _pool(client, jobs, sync, worker_count=2)
    first = await pool._claim(pool._worker_id(0))
    assert first is not None
    stale = asyncio.create_task(pool._process(first))
    try:
        await asyncio.sleep(0.05)
        assert len(await jobs.reap_stale(0)) == 1
        second = await pool._claim(pool._worker_id(1))
        assert second is not None and second.id == first.id
        await pool._process(second)

        idle = asyncio.create_task(pool.wait_idle(["src"]))
        await asyncio.sleep(0.05)
        assert not idle.done()
        gate.set()
        await asyncio.wait_for(idle, timeout=5.0)
    finally:
        gate.set()
        await stale


async def test_a_claim_queued_behind_unserve_skips_the_unserved_source(jobs, sync):
    job = await jobs.enqueue("src", "u", JobOp.UPSERT)
    assert job is not None
    pool = _pool(_ingesting_client(), jobs, sync, worker_count=1)
    async with pool.claim_lock:
        unserve = asyncio.create_task(pool.unserve(["src"]))
        await asyncio.sleep(0)
        await pool.start()
        await asyncio.sleep(0.05)
    try:
        await asyncio.wait_for(unserve, timeout=5.0)
        await asyncio.sleep(0.2)
    finally:
        await pool.stop()
    left = await jobs.get_job(job.id)
    assert left is not None and left.status is JobStatus.QUEUED


async def test_an_unserved_source_is_not_claimed(jobs, sync):
    pool = _pool(_ingesting_client(), jobs, sync, source_ids=("kept", "gone"))
    await pool.unserve(["gone"])
    gone = await jobs.enqueue("gone", "g", JobOp.UPSERT)
    assert gone is not None
    assert await jobs.enqueue("kept", "k", JobOp.UPSERT) is not None

    assert await pool.drain_once() == 1

    left = await jobs.get_job(gone.id)
    assert left is not None and left.status is JobStatus.QUEUED


async def test_wait_idle_ignores_other_sources_jobs(jobs, sync):
    gate = asyncio.Event()
    assert await jobs.enqueue("kept", "k", JobOp.UPSERT) is not None
    pool = _pool(_gated_client(gate), jobs, sync, source_ids=("kept", "gone"))
    await pool.start()
    try:
        await _until(lambda: bool(pool._inflight))
        await asyncio.wait_for(pool.wait_idle(["gone"]), timeout=1.0)
    finally:
        gate.set()
        await pool.stop()


async def test_a_paused_source_is_not_claimed_until_resumed(jobs, sync):
    pool = _pool(_ingesting_client(), jobs, sync, source_ids=("kept", "paused"))
    await pool.pause(["paused"])
    paused = await jobs.enqueue("paused", "p", JobOp.UPSERT)
    assert paused is not None
    assert await jobs.enqueue("kept", "k", JobOp.UPSERT) is not None

    assert await pool.drain_once() == 1
    left = await jobs.get_job(paused.id)
    assert left is not None and left.status is JobStatus.QUEUED

    pool.resume(["paused"])
    assert await pool.drain_once() == 1
    done = await jobs.get_job(paused.id)
    assert done is not None and done.status is JobStatus.SUCCEEDED


async def test_a_claim_queued_behind_pause_skips_the_paused_source(jobs, sync):
    job = await jobs.enqueue("src", "u", JobOp.UPSERT)
    assert job is not None
    pool = _pool(_ingesting_client(), jobs, sync, worker_count=1)
    async with pool.claim_lock:
        pause = asyncio.create_task(pool.pause(["src"]))
        await asyncio.sleep(0)
        await pool.start()
        await asyncio.sleep(0.05)
    try:
        await asyncio.wait_for(pause, timeout=5.0)
        await asyncio.sleep(0.2)
    finally:
        await pool.stop()
    left = await jobs.get_job(job.id)
    assert left is not None and left.status is JobStatus.QUEUED


async def test_resuming_an_unserved_source_does_not_serve_it(jobs, sync):
    pool = _pool(_ingesting_client(), jobs, sync)
    await pool.pause(["src"])
    await pool.unserve(["src"])
    pool.resume(["src"])
    assert await jobs.enqueue("src", "u", JobOp.UPSERT) is not None

    assert await pool.drain_once() == 0


async def test_a_removed_source_added_again_is_not_paused(jobs, sync):
    client = _ingesting_client()
    pool = _pool(client, jobs, sync)
    await pool.pause(["src"])
    await pool.unserve(["src"])
    pool.remove_sources(["src"])
    pool.add_sources(clients={"src": client}, sources=[])
    assert await jobs.enqueue("src", "u", JobOp.UPSERT) is not None

    assert await pool.drain_once() == 1


async def test_a_source_added_to_a_running_pool_is_served(jobs, sync):
    first, second = _ingesting_client(), _ingesting_client()
    pool = _pool(first, jobs, sync, source_ids=("first",))
    await pool.start()
    try:
        pool.add_sources(clients={"second": second}, sources=[])
        assert await jobs.enqueue("second", "s", JobOp.UPSERT) is not None
        await _until(lambda: second._ingest_observed.await_count == 1)
    finally:
        await pool.stop()
    assert first._ingest_observed.await_count == 0


async def test_a_removed_source_leaves_no_open_breaker(jobs, sync):
    pool = _pool(_ingesting_client(), jobs, sync, source_ids=("kept", "gone"))
    breaker = pool._breaker_for("gone")
    for _ in range(5):
        breaker.record_failure()
    assert pool.breaker_open

    await pool.unserve(["gone"])
    pool.remove_sources(["gone"])

    assert not pool.breaker_open


async def _until(predicate, timeout: float = 5.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("condition not reached within timeout")
        await asyncio.sleep(0.02)


# --- claim order across sources ---


def _ingested(client) -> list[str]:
    return [call.args[0] for call in client._ingest_observed.await_args_list]


async def test_claims_alternate_between_sources_with_one_worker(jobs, sync):
    """A source enqueued later is claimed before the backlog ahead of it
    drains, and each source's jobs are claimed oldest first."""
    client = _ingesting_client()
    for uri in ("a1", "a2", "a3"):
        await jobs.enqueue("a", uri, JobOp.UPSERT)
    await jobs.enqueue("b", "b1", JobOp.UPSERT)
    pool = _pool(client, jobs, sync, source_ids=("a", "b"))

    assert await pool.drain_once() == 4

    assert _ingested(client) == ["a1", "b1", "a2", "a3"]


async def test_jobs_in_flight_outrank_claim_recency(jobs, sync):
    client = _ingesting_client()
    for source_id, uri in (("a", "a1"), ("a", "a2"), ("b", "b1"), ("b", "b2")):
        await jobs.enqueue(source_id, uri, JobOp.UPSERT)
    pool = _pool(client, jobs, sync, source_ids=("a", "b"))

    running = await pool._claim(pool._worker_id(0))
    assert running is not None and running.uri == "a1"
    finished = await pool._claim(pool._worker_id(1))
    assert finished is not None and finished.uri == "b1"
    await pool._process(finished)

    nxt = await pool._claim(pool._worker_id(1))
    assert nxt is not None and nxt.uri == "b2"


async def test_one_claimable_source_claims_without_reading_ready_sources(
    jobs, sync, monkeypatch
):
    reads = []
    real = jobs.ready_sources

    async def counted(source_ids):
        reads.append(set(source_ids))
        return await real(source_ids)

    monkeypatch.setattr(jobs, "ready_sources", counted)
    await jobs.enqueue("a", "a1", JobOp.UPSERT)
    await jobs.enqueue("b", "b1", JobOp.UPSERT)

    single = _pool(_ingesting_client(), jobs, sync, source_ids=("a",))
    assert await single._claim(single._worker_id(0)) is not None
    assert reads == []

    both = _pool(_ingesting_client(), jobs, sync, source_ids=("a", "b"))
    assert await both._claim(both._worker_id(0)) is not None
    assert reads == [{"a", "b"}]


async def test_a_claim_falls_through_when_the_chosen_source_is_drained(
    jobs, sync, monkeypatch
):
    """Another process can take a source's last ready job between the read
    and the claim."""
    real = jobs.ready_sources

    async def raced(source_ids):
        ready = await real(source_ids)
        assert await jobs.claim_next("peer", source_ids={"a"}) is not None
        return ready

    monkeypatch.setattr(jobs, "ready_sources", raced)
    await jobs.enqueue("a", "a1", JobOp.UPSERT)
    await jobs.enqueue("b", "b1", JobOp.UPSERT)
    pool = _pool(_ingesting_client(), jobs, sync, source_ids=("a", "b"))

    claimed = await pool._claim(pool._worker_id(0))

    assert claimed is not None and claimed.uri == "b1"
