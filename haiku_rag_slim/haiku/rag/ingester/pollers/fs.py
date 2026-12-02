import asyncio
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from watchfiles import Change

from haiku.rag.ingester.pollers.base import BasePoller, _enqueue_extra, max_attempts
from haiku.rag.ingester.queue.models import JobOp
from haiku.rag.sources.filter import FileFilter
from haiku.rag.telemetry import logfire

if TYPE_CHECKING:
    from haiku.rag.circuit_breaker import CircuitBreaker
    from haiku.rag.config import FSSourceConfig
    from haiku.rag.sources.fs import FSSource

logger = logging.getLogger(__name__)

# Watch events a poller holds before it drops them for a sweep.
QUEUE_LIMIT = 10_000
_RESWEEP = object()


class FSPoller(BasePoller):
    """Filesystem poller: initial discover() sweep, then the watch events the
    manager's `Watcher` delivers. Periodic sweeps still run so files modified
    while the watcher was offline get picked up too."""

    def __init__(
        self,
        *,
        source: "FSSource",
        config: "FSSourceConfig",
        job_repo,
        sync_repo,
        breaker: "CircuitBreaker | None" = None,
        default_max_attempts: int = 5,
    ):
        super().__init__(
            source=source,
            config=config,
            job_repo=job_repo,
            sync_repo=sync_repo,
            breaker=breaker,
            default_max_attempts=default_max_attempts,
        )
        self._fs_source: FSSource = source
        self._fs_config: FSSourceConfig = config
        self._filter = FileFilter(
            ignore_patterns=config.ignore_patterns or None,
            include_patterns=config.include_patterns or None,
            supported_extensions=source.supported_extensions,
        )
        self._events: asyncio.Queue = asyncio.Queue(maxsize=QUEUE_LIMIT)
        self._watch_error: str | None = None
        self._watch_error_at: datetime | None = None

    @property
    def root(self) -> Path:
        return self._fs_source.root

    @property
    def watch_error(self) -> str | None:
        """Why the watcher is not watching this source's root, None once it
        is. A sweep never clears it."""
        return self._watch_error

    @property
    def watch_error_at(self) -> datetime | None:
        return self._watch_error_at

    def _record_watch_error(self, exc: Exception) -> None:
        self._watch_error = str(exc) or type(exc).__name__
        self._watch_error_at = datetime.now(UTC)

    def _clear_watch_error(self) -> None:
        self._watch_error = None
        self._watch_error_at = None

    def deliver(self, change: Change, path: str) -> None:
        """Queue a watch event that passes this source's filter. A full queue is
        discarded for one sweep."""
        if not self._filter(change, path):
            return
        try:
            self._events.put_nowait((change, path))
        except asyncio.QueueFull:
            while not self._events.empty():
                self._events.get_nowait()
            self._events.put_nowait(_RESWEEP)

    async def run(self) -> None:
        await self._sweep_once()
        consume_task = asyncio.create_task(self._consume())
        sweep_task = asyncio.create_task(self._sweep_loop())
        try:
            await self._stop.wait()
        finally:
            consume_task.cancel()
            sweep_task.cancel()
            await asyncio.gather(consume_task, sweep_task, return_exceptions=True)

    async def _sweep_loop(self) -> None:  # pragma: no cover - event-loop glue
        """Periodic full sweep. Catches files modified while the watcher
        wasn't running (gaps between starts, races, FS events the OS dropped).
        Sweep behaviour is unit-tested via `_sweep_once()` directly."""
        if await self._stagger_start():
            return
        while not self._stop.is_set():
            try:
                await asyncio.wait_for(
                    self._stop.wait(), timeout=self.config.poll_interval_s
                )
                return
            except TimeoutError:
                pass
            await self._sweep_once()

    async def _consume(self) -> None:
        while True:
            event = await self._events.get()
            if event is _RESWEEP:
                await self._sweep_once()
                continue
            change, path = event
            try:
                await self._handle_watch_change(change, Path(path))
            except Exception as exc:
                self._record_error(exc)
                logger.exception("watch event failed for %s: %s", self.source_id, exc)

    async def _handle_watch_change(self, change: Change, path: Path) -> None:
        uri = path.as_uri()
        # Wrap in a span so the worker's `ingester.job` (and everything it
        # nests) hangs off a watch-event parent. Without this the watchfiles
        # callback runs with no active context, the `_otel` carrier is empty,
        # and the job span surfaces at the trace root — disconnected from
        # the FS event that caused it.
        with logfire.span(
            "ingester.poller.watch_event",
            source_id=self.source_id,
            change=change.name,
            uri=uri,
        ):
            async with self._sweep_lock:
                if self._stop.is_set():
                    return
                await self._enqueue_change(change, path, uri)

    async def _enqueue_change(self, change: Change, path: Path, uri: str) -> None:
        if change is Change.deleted:
            if not self._fs_config.delete_orphans:
                return
            # `git checkout`, atomic-rename saves, and similar atomic
            # restores fire (deleted, added) back-to-back. By the time we
            # handle the delete, the file is already back. Enqueuing
            # DELETE here would block the follow-up Change.added's UPSERT
            # via the live-row unique index, then run and remove the
            # document — blackholing it until the next periodic sweep.
            if path.exists():
                return
            await self._jobs.enqueue(
                self.source_id,
                uri,
                op=JobOp.DELETE,
                max_attempts=max_attempts(self.config, self._default_max_attempts),
                extra=_enqueue_extra(),
            )
            return

        if change in (
            Change.added,
            Change.modified,
        ):  # pragma: no branch - deleted returns above
            try:
                revision = str(path.stat().st_mtime_ns)
            except FileNotFoundError:
                # File was deleted between the watchfiles event and our
                # stat() call.  Skip — the deletion event will handle it.
                return
            await self._jobs.enqueue(
                self.source_id,
                uri,
                op=JobOp.UPSERT,
                revision=revision,
                max_attempts=max_attempts(self.config, self._default_max_attempts),
                extra=_enqueue_extra(),
            )
            await self._sync.upsert(
                self.source_id, uri, revision=None, content_hash=None
            )
