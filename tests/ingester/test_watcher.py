import asyncio
import logging
import os
import sys
from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import anyio.to_thread
import pytest
from watchfiles import Change

from haiku.rag.config import FSSourceConfig, HTTPSourceConfig
from haiku.rag.ingester.pollers import fs, watch
from haiku.rag.ingester.pollers.manager import PollerManager
from tests.conftest import capture_logs

_WATCH_LOGGER = logging.getLogger("haiku.rag.ingester.pollers.watch")
_POLLER_LOGGER = logging.getLogger("haiku.rag.ingester.pollers.base")


@contextmanager
def unavailable(*unwatched: str, failing: tuple[str, ...] = ()) -> Generator[None]:
    """Expects only unwatched roots of `unwatched`, and failed sweeps of those
    and of `failing`."""
    with (
        capture_logs(_POLLER_LOGGER, logging.WARNING) as failed,
        capture_logs(_WATCH_LOGGER, logging.WARNING) as reported,
    ):
        yield
    sweeps = tuple(f"discover() failed for {s} " for s in (*unwatched, *failing))
    for record in failed:
        assert record.getMessage().startswith(sweeps), record.getMessage()
    assert {
        r.getMessage().split(":")[0].removeprefix("Not watching ") for r in reported
    } == set(unwatched)


needs_permissions = pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0,
    reason="POSIX permissions that bind the current user",
)


@pytest.fixture(autouse=True)
def fast_watcher(monkeypatch):
    monkeypatch.setattr(watch, "_RECHECK_S", 0.1)
    monkeypatch.setattr(watch, "_RETRY_INITIAL_S", 0.05)
    monkeypatch.setattr(watch, "_RETRY_MAX_S", 0.05)


def _config(root: Path, source_id: str) -> FSSourceConfig:
    return FSSourceConfig(type="fs", id=source_id, root=root, poll_interval_s=3600.0)


def _manager(jobs, sync, *configs: FSSourceConfig) -> PollerManager:
    return PollerManager(
        configs=list(configs),
        job_repo=jobs,
        sync_repo=sync,
        supported_extensions=[".md"],
    )


def _watch_errors(manager: PollerManager) -> list[str | None]:
    return [p.watch_error for p in manager.pollers if isinstance(p, fs.FSPoller)]


async def _wait_until(predicate, timeout: float = 10.0) -> None:
    async def poll():
        while not await predicate():
            await asyncio.sleep(0.05)

    await asyncio.wait_for(poll(), timeout)


async def _enqueues(manager, jobs, source_id: str, note: Path) -> None:
    """Writes `note` once every poller's first sweep is over, until a job for it
    is queued under `source_id`, which only the watcher can then do."""

    async def swept():
        return all(
            p.last_polled_at is not None or p.last_error is not None
            for p in manager.pollers
        )

    await _wait_until(swept)

    async def enqueued():
        # The watcher may start after a write, so each poll writes again.
        note.write_text(f"{datetime.now(UTC)}", encoding="utf-8")
        await asyncio.sleep(0.2)
        return any(
            job.uri == note.resolve().as_uri()
            for job in await jobs.list_jobs(source_id=source_id)
        )

    await _wait_until(enqueued)


async def test_fifty_sources_hold_one_thread(tmp_path, jobs, sync):
    roots = [tmp_path / f"room_{n:02d}" for n in range(50)]
    for root in roots:
        root.mkdir()
    manager = _manager(jobs, sync, *(_config(root, root.name) for root in roots))
    limiter = anyio.to_thread.current_default_thread_limiter()
    await manager.start()
    try:
        await _enqueues(manager, jobs, "room_07", roots[7] / "note.md")
        borrowed = []
        for _ in range(20):
            borrowed.append(limiter.borrowed_tokens)
            await asyncio.sleep(0.025)
    finally:
        await manager.stop()

    assert max(borrowed) == 1


async def test_an_event_reaches_only_the_source_under_its_root(tmp_path, jobs, sync):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    manager = _manager(
        jobs, sync, _config(tmp_path / "a", "a"), _config(tmp_path / "b", "b")
    )
    await manager.start()
    try:
        await _enqueues(manager, jobs, "a", tmp_path / "a" / "note.md")
    finally:
        await manager.stop()

    assert await jobs.list_jobs(source_id="b") == []


async def test_nested_and_shared_roots_each_receive_an_event(tmp_path, jobs, sync):
    nested = tmp_path / "outer" / "inner"
    nested.mkdir(parents=True)
    manager = _manager(
        jobs,
        sync,
        _config(tmp_path / "outer", "outer"),
        _config(nested, "inner"),
        _config(nested, "inner-copy"),
    )
    note = nested / "note.md"
    await manager.start()
    try:
        for source_id in ("outer", "inner", "inner-copy"):
            await _enqueues(manager, jobs, source_id, note)
    finally:
        await manager.stop()


async def test_a_missing_root_leaves_the_others_watched(tmp_path, jobs, sync):
    (tmp_path / "present").mkdir()
    later = tmp_path / "later"
    manager = _manager(
        jobs, sync, _config(tmp_path / "present", "present"), _config(later, "later")
    )
    with unavailable("later"):
        await manager.start()
        try:
            await _enqueues(manager, jobs, "present", tmp_path / "present" / "note.md")
            assert _watch_errors(manager) == [
                None,
                f"watch root missing: {later.resolve()}",
            ]
            later.mkdir()
            await _enqueues(manager, jobs, "later", later / "note.md")
            assert _watch_errors(manager) == [None, None]
        finally:
            await manager.stop()


async def test_a_source_added_on_a_missing_root_reports_it(tmp_path, jobs, sync):
    missing = tmp_path / "missing"
    manager = _manager(jobs, sync, _config(missing, "first"))
    with unavailable("first", "second"):
        await manager.start()
        try:

            async def reported(count: int):
                return sum(e is not None for e in _watch_errors(manager)) == count

            await _wait_until(lambda: reported(1))
            manager.add([manager.build(_config(missing, "second"))])
            await _wait_until(lambda: reported(2))
            assert (
                _watch_errors(manager)
                == [f"watch root missing: {missing.resolve()}"] * 2
            )
        finally:
            await manager.stop()


@needs_permissions
async def test_an_unreadable_root_leaves_the_others_watched(tmp_path, jobs, sync):
    (tmp_path / "open").mkdir()
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0)
    manager = _manager(
        jobs, sync, _config(tmp_path / "open", "open"), _config(locked, "locked")
    )
    try:
        with unavailable("locked"):
            await manager.start()
            try:
                await _enqueues(manager, jobs, "open", tmp_path / "open" / "note.md")
            finally:
                await manager.stop()
    finally:
        locked.chmod(0o755)


@needs_permissions
async def test_an_unreadable_directory_under_a_root_leaves_the_rest_watched(
    tmp_path, jobs, sync
):
    root = tmp_path / "root"
    locked = root / "locked"
    locked.mkdir(parents=True)
    locked.chmod(0)
    manager = _manager(jobs, sync, _config(root, "root"))
    try:
        with capture_logs(_POLLER_LOGGER, logging.WARNING) as failed:
            await manager.start()
            try:
                await _enqueues(manager, jobs, "root", root / "note.md")
            finally:
                await manager.stop()
    finally:
        locked.chmod(0o755)

    assert [r.getMessage().split(":")[0] for r in failed] == [
        "discover() failed for root (consecutive=1)"
    ]


@needs_permissions
async def test_a_nested_root_is_watched_once_readable_again(tmp_path, jobs, sync):
    outer = tmp_path / "outer"
    inner = outer / "inner"
    inner.mkdir(parents=True)
    inner.chmod(0)
    manager = _manager(jobs, sync, _config(outer, "outer"), _config(inner, "inner"))
    try:
        with unavailable("inner", failing=("outer",)):
            await manager.start()
            try:
                await _enqueues(manager, jobs, "outer", outer / "note.md")
                inner.chmod(0o755)
                await _enqueues(manager, jobs, "inner", inner / "note.md")
            finally:
                await manager.stop()
    finally:
        inner.chmod(0o755)


async def test_a_root_gone_before_the_watcher_starts_is_left_out_next_time(
    tmp_path, jobs, sync, monkeypatch
):
    (tmp_path / "kept").mkdir()
    vanishing = tmp_path / "vanishing"
    vanishing.mkdir()
    awatch = watch.awatch
    calls: list[int] = []

    def remove_then_watch(*paths, **kwargs):
        calls.append(len(paths))
        if len(calls) == 1:
            vanishing.rmdir()
        return awatch(*paths, **kwargs)

    monkeypatch.setattr(watch, "awatch", remove_then_watch)
    manager = _manager(
        jobs, sync, _config(tmp_path / "kept", "kept"), _config(vanishing, "vanishing")
    )
    # watchfiles raises for the missing root on some platforms and skips it on macOS.
    with unavailable("vanishing"), capture_logs(_WATCH_LOGGER, logging.ERROR):
        await manager.start()
        try:
            await _enqueues(manager, jobs, "kept", tmp_path / "kept" / "note.md")

            async def watching_one_root():
                return calls[-1:] == [1]

            await _wait_until(watching_one_root)
            await _enqueues(manager, jobs, "kept", tmp_path / "kept" / "other.md")
        finally:
            await manager.stop()

    assert calls[0] == 2


async def test_a_queued_event_of_a_removed_source_enqueues_nothing(
    tmp_path, jobs, sync
):
    manager = _manager(jobs, sync, _config(tmp_path, "local"))
    await manager.start()
    poller = manager.pollers[0]
    assert isinstance(poller, fs.FSPoller)
    note = tmp_path / "note.md"
    note.write_text("hello", encoding="utf-8")
    await _wait_until(_swept(poller))

    async with poller._sweep_lock:
        late = tmp_path / "late.md"
        late.write_text("late", encoding="utf-8")
        poller.deliver(Change.added, str(late))
        await asyncio.sleep(0.05)
        removing = asyncio.create_task(manager.remove(["local"]))
        await asyncio.sleep(0.05)
    await asyncio.wait_for(removing, 5)
    await manager.stop()

    assert [job.uri for job in await jobs.list_jobs(source_id="local")] == [
        note.resolve().as_uri()
    ]


def _swept(poller):
    async def swept():
        return poller.last_polled_at is not None

    return swept


async def test_a_failed_event_does_not_stop_the_next(tmp_path, jobs, sync, monkeypatch):
    manager = _manager(jobs, sync, _config(tmp_path, "local"))
    poller = manager.pollers[0]
    assert isinstance(poller, fs.FSPoller)
    enqueue = jobs.enqueue
    failures: list[str] = []

    async def fail_once(*args, **kwargs):
        if not failures:
            failures.append(args[1])
            raise RuntimeError("queue unavailable")
        return await enqueue(*args, **kwargs)

    monkeypatch.setattr(jobs, "enqueue", fail_once)
    first = tmp_path / "first.md"
    second = tmp_path / "second.md"
    first.write_text("1", encoding="utf-8")
    second.write_text("2", encoding="utf-8")
    poller.deliver(Change.added, str(first))
    poller.deliver(Change.added, str(second))

    with capture_logs(logging.getLogger(fs.__name__), logging.ERROR) as records:
        consuming = asyncio.create_task(poller._consume())

        async def second_enqueued():
            return bool(await jobs.list_jobs(source_id="local"))

        try:
            await _wait_until(second_enqueued)
        finally:
            consuming.cancel()
            await asyncio.gather(consuming, return_exceptions=True)

    assert [job.uri for job in await jobs.list_jobs(source_id="local")] == [
        second.as_uri()
    ]
    assert [r.getMessage() for r in records] == [
        "watch event failed for local: queue unavailable"
    ]
    assert poller.last_error == "queue unavailable"


async def test_a_full_queue_is_discarded_for_a_sweep(tmp_path, jobs, sync, monkeypatch):
    monkeypatch.setattr(fs, "QUEUE_LIMIT", 3)
    (tmp_path / "note.md").write_text("hello", encoding="utf-8")
    manager = _manager(jobs, sync, _config(tmp_path, "local"))
    poller = manager.pollers[0]
    assert isinstance(poller, fs.FSPoller)

    for n in range(4):
        poller.deliver(Change.added, str(tmp_path / f"burst_{n}.md"))
    assert poller._events.qsize() == 1

    consuming = asyncio.create_task(poller._consume())
    try:
        await _wait_until(_swept(poller))
    finally:
        consuming.cancel()
        await asyncio.gather(consuming, return_exceptions=True)

    assert [job.uri for job in await jobs.list_jobs(source_id="local")] == [
        (tmp_path / "note.md").resolve().as_uri()
    ]


async def test_a_restarted_manager_still_watches(tmp_path, jobs, sync):
    manager = _manager(jobs, sync, _config(tmp_path, "local"))
    await manager.start()
    first_sweep = manager.pollers[0]
    await _wait_until(_swept(first_sweep))
    swept_at = first_sweep.last_polled_at
    await manager.stop()
    assert manager.watching is False

    await manager.start()
    try:

        async def swept_again():
            return first_sweep.last_polled_at != swept_at

        await _wait_until(swept_again)
        await _enqueues(manager, jobs, "local", tmp_path / "note.md")
        assert manager.watching is True
    finally:
        await manager.stop()
    assert manager.watching is False


def _failing_watch(calls: list[int]):
    def watch_(*_, **__):
        calls.append(1)
        raise RuntimeError("inotify limit reached")

    return watch_


async def test_a_failed_watcher_records_its_error_on_every_source(
    tmp_path, jobs, sync, monkeypatch
):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    calls: list[int] = []
    monkeypatch.setattr(watch, "awatch", _failing_watch(calls))
    manager = _manager(
        jobs, sync, _config(tmp_path / "a", "a"), _config(tmp_path / "b", "b")
    )
    with capture_logs(_WATCH_LOGGER, logging.ERROR) as records:
        await manager.start()

        async def failed_repeatedly():
            return len(calls) >= 3

        try:
            await _wait_until(failed_repeatedly)
            assert _watch_errors(manager) == [
                "inotify limit reached",
                "inotify limit reached",
            ]
            assert [p.last_error for p in manager.pollers] == [None, None]
            assert not any(p.is_circuit_open for p in manager.pollers)
        finally:
            await manager.stop()

    assert {r.getMessage() for r in records} == {
        "watchfiles failed over 2 roots: inotify limit reached"
    }


async def test_a_watcher_keeps_retrying_past_a_thousand_failures(
    tmp_path, jobs, sync, monkeypatch
):
    calls: list[int] = []
    monkeypatch.setattr(watch, "awatch", _failing_watch(calls))
    monkeypatch.setattr(watch, "_RETRY_INITIAL_S", 0.0)
    monkeypatch.setattr(watch, "_RETRY_MAX_S", 0.0)
    # Rendering 1100 logged tracebacks takes longer than the loop itself.
    monkeypatch.setattr(watch.logger, "disabled", True)
    manager = _manager(jobs, sync, _config(tmp_path, "local"))
    await manager.start()

    async def failed_past_the_float_range():
        assert manager.watching
        return len(calls) > 1100

    try:
        await _wait_until(failed_past_the_float_range, timeout=30)
    finally:
        await manager.stop()


async def test_a_watcher_stops_while_waiting_to_retry(
    tmp_path, jobs, sync, monkeypatch
):
    calls: list[int] = []
    monkeypatch.setattr(watch, "awatch", _failing_watch(calls))
    monkeypatch.setattr(watch, "_RETRY_INITIAL_S", 3600.0)
    monkeypatch.setattr(watch, "_RETRY_MAX_S", 3600.0)
    manager = _manager(jobs, sync, _config(tmp_path, "local"))
    with capture_logs(_WATCH_LOGGER, logging.ERROR):
        await manager.start()

        async def failed():
            return bool(calls)

        await _wait_until(failed)
        await asyncio.wait_for(manager.stop(), 5)

    assert calls == [1]


async def test_a_stopped_poller_enqueues_no_watch_event(tmp_path, jobs, sync):
    manager = _manager(jobs, sync, _config(tmp_path, "local"))
    poller = manager.pollers[0]
    assert isinstance(poller, fs.FSPoller)
    note = tmp_path / "note.md"
    note.write_text("hello", encoding="utf-8")
    await poller.stop()

    await poller._handle_watch_change(Change.added, note)

    assert await jobs.list_jobs(source_id="local") == []


async def test_a_manager_never_started_stops(tmp_path, jobs, sync):
    manager = _manager(jobs, sync, _config(tmp_path, "local"))

    await asyncio.wait_for(manager.stop(), 5)

    assert manager.watching is False


async def test_removing_a_periodic_source_leaves_the_watcher_alone(
    tmp_path, jobs, sync
):
    manager = PollerManager(
        configs=[
            _config(tmp_path, "local"),
            HTTPSourceConfig(type="http", id="web", urls=["https://example.com/a"]),
        ],
        job_repo=jobs,
        sync_repo=sync,
        supported_extensions=[".md"],
    )

    await manager.remove(["web"])

    assert [p.source_id for p in manager.pollers] == ["local"]


@needs_permissions
async def test_a_root_behind_a_locked_directory_is_watched_once_reachable(
    tmp_path, jobs, sync
):
    (tmp_path / "open").mkdir()
    gate = tmp_path / "gate"
    behind = gate / "root"
    behind.mkdir(parents=True)
    gate.chmod(0)
    manager = _manager(
        jobs, sync, _config(tmp_path / "open", "open"), _config(behind, "behind")
    )
    try:
        with unavailable("behind"):
            await manager.start()
            try:
                await _enqueues(manager, jobs, "open", tmp_path / "open" / "note.md")
                assert manager.watching
                gate.chmod(0o755)
                await _enqueues(manager, jobs, "behind", behind / "note.md")
            finally:
                await manager.stop()
    finally:
        gate.chmod(0o755)


async def test_a_failed_root_check_is_recorded_and_retried(
    tmp_path, jobs, sync, monkeypatch
):
    state = watch._state
    checks: list[Path] = []

    def fail_first(root: Path) -> str:
        checks.append(root)
        if len(checks) == 1:
            raise RuntimeError("stat failed")
        return state(root)

    monkeypatch.setattr(watch, "_state", fail_first)
    manager = _manager(jobs, sync, _config(tmp_path, "local"))
    with capture_logs(_WATCH_LOGGER, logging.ERROR) as records:
        await manager.start()
        try:
            await _enqueues(manager, jobs, "local", tmp_path / "note.md")
        finally:
            await manager.stop()

    assert [r.getMessage() for r in records] == [
        "watchfiles failed over 0 roots: stat failed"
    ]


def _failing_first(calls: list[int], failures: int):
    """awatch that fails `failures` times, then watches."""
    awatch = watch.awatch

    def watch_(*paths, **kwargs):
        calls.append(1)
        if len(calls) <= failures:
            raise RuntimeError("inotify limit reached")
        return awatch(*paths, **kwargs)

    return watch_


async def test_a_watch_error_outlives_a_sweep_and_clears_once_watching(
    tmp_path, jobs, sync, monkeypatch
):
    calls: list[int] = []
    monkeypatch.setattr(watch, "awatch", _failing_first(calls, 1))
    monkeypatch.setattr(watch, "_RETRY_INITIAL_S", 3600.0)
    monkeypatch.setattr(watch, "_RETRY_MAX_S", 3600.0)
    manager = _manager(jobs, sync, _config(tmp_path, "local"))
    poller = manager.pollers[0]
    assert isinstance(poller, fs.FSPoller)
    with capture_logs(_WATCH_LOGGER, logging.ERROR):
        await manager.start()
        try:

            async def failed():
                return poller.watch_error is not None

            await _wait_until(failed)
            assert await poller._sweep_once()
            assert poller.watch_error == "inotify limit reached"
            assert poller.watch_error_at is not None

            monkeypatch.setattr(watch, "_RETRY_INITIAL_S", 0.05)
            manager._watcher._restart.set()

            async def cleared():
                return poller.watch_error is None

            await _wait_until(cleared)
            assert poller.watch_error_at is None
        finally:
            await manager.stop()


async def test_watcher_problems_are_logfire_events(tmp_path, jobs, sync, monkeypatch):
    (tmp_path / "present").mkdir()
    events: list[dict] = []

    def capture(msg, /, **attrs):
        events.append({"msg": msg, **attrs})

    monkeypatch.setattr(watch.logfire, "warn", capture)
    calls: list[int] = []
    monkeypatch.setattr(watch, "awatch", _failing_first(calls, 1))
    manager = _manager(
        jobs,
        sync,
        _config(tmp_path / "present", "present"),
        _config(tmp_path / "missing", "missing"),
    )
    pollers_logger = logging.getLogger("haiku.rag.ingester.pollers")
    with capture_logs(pollers_logger, logging.WARNING) as records:
        await manager.start()
        try:
            await _enqueues(manager, jobs, "present", tmp_path / "present" / "note.md")
        finally:
            await manager.stop()

    assert {r.getMessage().split(":")[0] for r in records} == {
        "discover() failed for missing (consecutive=1)",
        "Not watching missing",
        "watchfiles failed over 1 roots",
    }
    assert events == [
        {
            "msg": "ingester.watcher root unavailable",
            "source_id": "missing",
            "state": "missing",
        },
        {
            "msg": "ingester.watcher failed",
            "roots": 1,
            "error": "inotify limit reached",
        },
    ]
