import asyncio
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING

from watchfiles import Change, awatch

from haiku.rag.telemetry import logfire

if TYPE_CHECKING:
    from haiku.rag.ingester.pollers.fs import FSPoller

logger = logging.getLogger(__name__)

_RETRY_INITIAL_S = 1.0
_RETRY_MAX_S = 300.0
# How often a running watcher re-checks its roots. Also the longest a watchfiles
# wait holds its thread.
_RECHECK_S = 5.0


def _state(root: Path) -> str:
    try:
        if not root.is_dir():
            return "missing"
    except OSError:
        return "unreadable"
    if not os.access(root, os.R_OK | os.X_OK):
        return "unreadable"
    return "ok"


def _outermost(roots: list[Path]) -> list[Path]:
    kept: list[Path] = []
    for root in sorted(set(roots), key=lambda r: len(r.parts)):
        if not any(root.is_relative_to(outer) for outer in kept):
            kept.append(root)
    return kept


class Watcher:
    """One watchfiles watcher over the roots of every registered poller."""

    def __init__(self) -> None:
        self._watched: list[FSPoller] = []
        # Ends the running awatch: set on a stop, a registration change, or a
        # root whose state changed.
        self._restart = asyncio.Event()
        self._stop = asyncio.Event()
        self._task: asyncio.Task | None = None

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    def register(self, poller: "FSPoller") -> None:
        self._watched.append(poller)
        self._restart.set()

    def unregister(self, poller: "FSPoller") -> None:
        if poller in self._watched:
            self._watched.remove(poller)
            self._restart.set()

    def start(self) -> None:
        self._stop.clear()
        self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        self._stop.set()
        self._restart.set()
        if self._task is not None:
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None

    def _states(self) -> dict[Path, str]:
        return {poller.root: _state(poller.root) for poller in self._watched}

    def _report(
        self, states: dict[Path, str], reported: dict["FSPoller", str]
    ) -> dict["FSPoller", str]:
        """Records an error on each poller whose root just became unavailable."""
        for poller in self._watched:
            state = states[poller.root]
            if state != "ok" and reported.get(poller) != state:
                error = FileNotFoundError if state == "missing" else PermissionError
                poller._record_watch_error(error(f"watch root {state}: {poller.root}"))
                logfire.warn(
                    "ingester.watcher root unavailable",
                    source_id=poller.source_id,
                    state=state,
                )
                logger.warning(
                    "Not watching %s: root %s (%s)",
                    poller.source_id,
                    state,
                    poller.root,
                )
        return {poller: states[poller.root] for poller in self._watched}

    async def _wait(self, seconds: float) -> None:
        try:
            await asyncio.wait_for(self._restart.wait(), timeout=seconds)
        except TimeoutError:
            pass

    async def _run(self) -> None:
        delay = _RETRY_INITIAL_S
        failed: dict[Path, str] | None = None
        reported: dict[FSPoller, str] = {}
        while not self._stop.is_set():
            self._restart.clear()
            states: dict[Path, str] = {}
            roots: list[Path] = []
            try:
                states = self._states()
                reported = self._report(states, reported)
                roots = _outermost(
                    [root for root, state in states.items() if state == "ok"]
                )
                if not roots:
                    await self._wait(delay)
                    delay = min(delay * 2, _RETRY_MAX_S)
                    continue
                await self._watch(roots, states)
                delay = _RETRY_INITIAL_S
                failed = None
            except Exception as exc:
                logger.exception("watchfiles failed over %d roots: %s", len(roots), exc)
                logfire.warn(
                    "ingester.watcher failed", roots=len(roots), error=str(exc)
                )
                for poller in self._watched:
                    poller._record_watch_error(exc)
                # A failure over a new set of roots retries soon: the set may
                # have changed since it was read.
                delay = delay if states == failed else _RETRY_INITIAL_S
                failed = states
                await self._wait(delay)
                delay = min(delay * 2, _RETRY_MAX_S)

    async def _watch(self, roots: list[Path], states: dict[Path, str]) -> None:
        async for changes in awatch(
            *roots,
            watch_filter=None,
            stop_event=self._restart,
            rust_timeout=int(_RECHECK_S * 1000),
            yield_on_timeout=True,
            ignore_permission_denied=True,
        ):
            for poller in self._watched:
                if states.get(poller.root) == "ok":
                    poller._clear_watch_error()
            for change, path in changes:
                self._route(change, path)
            if self._states() != states:
                self._restart.set()

    def _route(self, change: Change, path: str) -> None:
        target = Path(path)
        for poller in self._watched:
            if target.is_relative_to(poller.root):
                poller.deliver(change, path)
