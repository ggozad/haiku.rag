import asyncio
from typing import TYPE_CHECKING

from haiku.rag.ingester.pollers.base import BasePoller

if TYPE_CHECKING:
    from haiku.rag.circuit_breaker import CircuitBreaker


class PeriodicPoller(BasePoller):
    """Runs `source.discover()` on a fixed interval. Used for HTTP, S3, WebDAV
    — sources that only know about changes when we ask them."""

    def __init__(
        self,
        *,
        source,
        config,
        job_repo,
        sync_repo,
        breaker: "CircuitBreaker | None" = None,
        default_max_attempts: int = 5,
        sweep_slots: asyncio.Semaphore | None = None,
    ):
        super().__init__(
            source=source,
            config=config,
            job_repo=job_repo,
            sync_repo=sync_repo,
            breaker=breaker,
            default_max_attempts=default_max_attempts,
            sweep_slots=sweep_slots,
        )

    async def run(self) -> None:  # pragma: no cover - event-loop glue
        await self._sweep_once()
        await self._sweep_periodically()
