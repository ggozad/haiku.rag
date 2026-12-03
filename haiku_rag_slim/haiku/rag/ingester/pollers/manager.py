import asyncio
import logging
from collections.abc import Collection, Sequence
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from haiku.rag.circuit_breaker import CircuitBreaker
from haiku.rag.config import FSSourceConfig, SourceConfig
from haiku.rag.ingester.batch import BatchManifest
from haiku.rag.ingester.pollers.base import BasePoller
from haiku.rag.ingester.pollers.factory import build_source
from haiku.rag.ingester.pollers.fs import FSPoller
from haiku.rag.ingester.pollers.periodic import PeriodicPoller
from haiku.rag.ingester.pollers.watch import Watcher

if TYPE_CHECKING:
    from haiku.rag.ingester.queue.repository import JobRepo, SyncStateRepo
    from haiku.rag.sources.base import Source

logger = logging.getLogger(__name__)


class PollerManager:
    """Owns one poller per configured source. Lifecycle: build → start →
    stop. Each poller runs as an independent asyncio task; failures in one
    don't affect the others."""

    def __init__(
        self,
        *,
        configs: Sequence[SourceConfig],
        job_repo: "JobRepo",
        sync_repo: "SyncStateRepo",
        supported_extensions: list[str] | None = None,
        default_max_attempts: int = 5,
        max_concurrent_sweeps: int | None = None,
    ):
        self._jobs = job_repo
        self._sync = sync_repo
        self._supported_extensions = supported_extensions
        self._default_max_attempts = default_max_attempts
        self._sweep_slots = (
            asyncio.Semaphore(max_concurrent_sweeps)
            if max_concurrent_sweeps is not None
            else None
        )
        # Build eagerly so `sources` is available before `start()` — any
        # downstream component that holds the configured Source list (e.g.
        # WorkerPool) can do so via plain construction order.
        self._pollers: list[BasePoller] = [self.build(cfg) for cfg in configs]
        self._tasks: dict[str, asyncio.Task] = {}
        self._started = False
        self._watcher = Watcher()

    def build(self, cfg: SourceConfig) -> BasePoller:
        """A poller over a new adapter for `cfg`, neither managed nor started."""
        source = build_source(cfg, supported_extensions=self._supported_extensions)
        breaker = CircuitBreaker(cfg.circuit_breaker)
        if isinstance(cfg, FSSourceConfig):
            from haiku.rag.sources.fs import FSSource

            assert isinstance(source, FSSource)
            return FSPoller(
                source=source,
                config=cfg,
                job_repo=self._jobs,
                sync_repo=self._sync,
                breaker=breaker,
                default_max_attempts=self._default_max_attempts,
                sweep_slots=self._sweep_slots,
            )
        return PeriodicPoller(
            source=source,
            config=cfg,
            job_repo=self._jobs,
            sync_repo=self._sync,
            breaker=breaker,
            default_max_attempts=self._default_max_attempts,
            sweep_slots=self._sweep_slots,
        )

    async def start(self) -> None:
        if self._started:
            raise RuntimeError("PollerManager already started")
        self._started = True
        for poller in self._pollers:
            self._run(poller)
        self._watcher.start()

    def _run(self, poller: BasePoller) -> None:
        # Reset the stop signal synchronously *before* scheduling the
        # task. If a poller is being restarted (stop() set the event
        # on the previous cycle) clearing inside run() would race with
        # any concurrent stop() and could deadlock.
        poller._stop.clear()
        if isinstance(poller, FSPoller):
            self._watcher.register(poller)
        self._tasks[poller.source_id] = asyncio.create_task(poller.run())

    def add(self, pollers: Sequence[BasePoller]) -> None:
        """Manage `pollers`, starting them when the manager runs. A poller
        already managed is left as it is."""
        for poller in pollers:
            if poller in self._pollers:
                continue
            self._pollers.append(poller)
            if self._started:
                self._run(poller)

    async def remove(self, source_ids: Collection[str]) -> None:
        """Stop the pollers of `source_ids` and stop managing them. Their
        adapters stay open for the caller to close."""
        for poller in [p for p in self._pollers if p.source_id in source_ids]:
            await poller.stop()
            task = self._tasks.pop(poller.source_id, None)
            if task is not None:
                await asyncio.gather(task, return_exceptions=True)
            if isinstance(poller, FSPoller):
                self._watcher.unregister(poller)
            self._pollers.remove(poller)

    async def sweep_all(self) -> list[str]:
        """Run one discover() sweep on every poller, sequentially. Used by
        one-shot batch runs that drive discovery explicitly rather than
        through the periodic loop. Returns the source ids whose sweep did not
        complete (discovery failed, circuit open, or pending work already
        queued) so callers can treat a one-shot run as failed."""
        failed: list[str] = []
        for poller in self._pollers:
            if not await poller._sweep_once(skip_if_pending=True):
                failed.append(poller.source_id)
        return failed

    async def dry_run_manifest(self) -> tuple[BatchManifest, list[str]]:
        """Collect what one sweep across every source would enqueue without
        mutating queue jobs or sync_state."""
        failed: list[str] = []
        summaries = []
        changes = []
        for poller in self._pollers:
            ok, summary, source_changes = await poller._dry_run_once()
            summaries.append(summary)
            changes.extend(source_changes)
            if not ok:
                failed.append(poller.source_id)
        return (
            BatchManifest(
                generated_at=datetime.now(UTC),
                sources=summaries,
                changes=changes,
            ),
            failed,
        )

    async def stop(self) -> None:
        for poller in self._pollers:
            await poller.stop()
        if self._tasks:
            await asyncio.gather(*self._tasks.values(), return_exceptions=True)
        self._tasks.clear()
        for poller in self._pollers:
            if isinstance(poller, FSPoller):
                self._watcher.unregister(poller)
        await self._watcher.stop()
        self._started = False

    async def close_sources(self) -> None:
        """Close all source adapters (e.g. HTTP connection pools). Must be
        called after the worker pool has fully stopped so in-flight fetches
        don't hit a closed client."""
        for source in self.sources:
            await source.aclose()

    @property
    def pollers(self) -> list[BasePoller]:
        return list(self._pollers)

    @property
    def sources(self) -> list["Source"]:
        """Configured Source adapters, one per poller, in config order."""
        return [p.source for p in self._pollers]

    @property
    def watching(self) -> bool:
        """Whether the filesystem watcher's task is running."""
        return self._watcher.running

    @property
    def live_pollers(self) -> int:
        """Poller tasks that are still running. Equal to len(pollers) under
        normal operation; less when a poller has crashed."""
        return sum(1 for t in self._tasks.values() if not t.done())
