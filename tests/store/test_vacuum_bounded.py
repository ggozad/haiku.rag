import asyncio
import logging
import os
import subprocess
import sys
import textwrap
import threading
from pathlib import Path
from typing import cast

import lance
import pyarrow as pa
import pytest
from lance.blob import blob_field
from lance.dataset import DatasetOptimizer
from pydantic import ValidationError

from haiku.rag.config.models import AppConfig, StorageConfig
from haiku.rag.store import engine
from haiku.rag.store.engine import (
    COMPACTION_TARGET_KEY,
    OVERSIZED_SHARE,
    CompactionSizing,
    Store,
    kept_target,
    size_compaction,
)
from haiku.rag.store.schema import has_payload_columns
from tests.conftest import capture_logs

MB = 1024**2


def _write(path, rows, payload_bytes, per_fragment=10):
    schema = pa.schema(
        [pa.field("id", pa.string()), pa.field("blob", pa.large_binary())]
    )
    dataset = lance.dataset(path) if os.path.exists(path) else None
    for start in range(0, rows, per_fragment):
        batch = pa.Table.from_arrays(
            [
                pa.array(
                    [f"d{i}" for i in range(start, start + per_fragment)], pa.string()
                ),
                pa.array(
                    [os.urandom(payload_bytes) for _ in range(per_fragment)],
                    pa.large_binary(),
                ),
            ],
            schema=schema,
        )
        dataset = lance.write_dataset(
            batch, path, mode="append" if dataset else "create"
        )
    return dataset


def _target(dataset, target_bytes):
    sizing = size_compaction(dataset, target_bytes)
    assert sizing is not None
    return sizing.target_rows


def test_target_scales_inversely_with_row_size(tmp_path):
    dataset = _write(tmp_path / "wide.lance", 20, 1 * MB)

    assert _target(dataset, 64 * MB) == pytest.approx(64, abs=1)
    # halving the budget halves the rows a task may take
    assert _target(dataset, 32 * MB) == pytest.approx(32, abs=1)


def test_target_uses_widest_fragment_not_the_average(tmp_path):
    """A few outsized rows must shrink the target for the whole table."""
    path = tmp_path / "skewed.lance"
    _write(path, 10, 4 * MB)
    _write(path, 10, 64 * 1024)  # a second, much narrower fragment
    dataset = lance.dataset(path)

    target = _target(dataset, 128 * MB)

    # the average row is ~2 MB, which would allow ~64 rows; the widest is 4 MB
    assert target is not None and target <= 33


def test_a_table_of_oversized_rows_has_nothing_to_merge(tmp_path):
    """Rows wider than 1/16 of the target keep their own fragments."""
    dataset = _write(tmp_path / "huge.lance", 10, 2 * MB)

    sizing = size_compaction(dataset, 1024)

    assert sizing is not None
    assert sizing.target_rows is None
    assert sorted(sizing.oversized) == [f.fragment_id for f in dataset.get_fragments()]


def test_an_empty_table_has_nothing_to_merge(tmp_path):
    schema = pa.schema(
        [pa.field("id", pa.string()), pa.field("blob", pa.large_binary())]
    )
    dataset = lance.write_dataset(schema.empty_table(), tmp_path / "empty.lance")

    assert size_compaction(dataset, 1024) == CompactionSizing(
        target_rows=None, oversized=[]
    )


def _blob(size):
    if size is None:
        return None
    return {"data": os.urandom(size), "uri": None, "position": None, "size": None}


def _write_blobs(path, fragments):
    """One fragment per list of payload sizes, in a blob v2 column."""
    schema = pa.schema([pa.field("id", pa.string()), blob_field("blob")])
    dataset = None
    for n, sizes in enumerate(fragments):
        batch = pa.Table.from_pylist(
            [{"id": f"f{n}r{i}", "blob": _blob(size)} for i, size in enumerate(sizes)],
            schema=schema,
        )
        dataset = lance.write_dataset(
            batch, path, schema=schema, mode="append" if dataset else "create"
        )
    assert dataset is not None
    assert dataset.schema.field("blob").type == blob_field("blob").type
    return dataset


def test_blob_sidecar_bytes_count_toward_row_width(tmp_path):
    dataset = _write_blobs(tmp_path / "wide.lance", [[1 * MB]] * 4)

    assert _target(dataset, 64 * MB) == pytest.approx(64, abs=1)


def test_inline_blobs_are_counted_once(tmp_path):
    dataset = _write_blobs(tmp_path / "small.lance", [[32 * 1024] * 10] * 2)

    assert _target(dataset, 8 * MB) == pytest.approx(256, rel=0.1)


def test_a_wide_blob_row_is_oversized(tmp_path):
    dataset = _write_blobs(tmp_path / "huge.lance", [[1 * MB], [5 * MB]])
    wide = dataset.get_fragments()[1].fragment_id

    sizing = size_compaction(dataset, 64 * MB)

    assert sizing is not None
    assert sizing.oversized == [wide]
    assert sizing.target_rows == pytest.approx(64, abs=1)


def test_deleted_blob_rows_do_not_narrow_the_fragment(tmp_path):
    dataset = _write_blobs(tmp_path / "deleted.lance", [[1 * MB], [5 * MB] * 3])
    wide = dataset.get_fragments()[1].fragment_id
    dataset.delete("id = 'f1r0'")

    sizing = size_compaction(lance.dataset(tmp_path / "deleted.lance"), 64 * MB)

    assert sizing is not None
    assert sizing.oversized == [wide]


def test_null_blobs_add_nothing(tmp_path):
    dataset = _write_blobs(tmp_path / "nulls.lance", [[None, 1 * MB]])

    assert _target(dataset, 64 * MB) == pytest.approx(128, abs=4)


def test_a_blob_column_is_a_payload_column():
    assert has_payload_columns(
        pa.schema([pa.field("id", pa.string()), blob_field("o")])
    )
    assert not has_payload_columns(pa.schema([pa.field("id", pa.string())]))


async def test_sizing_runs_off_the_event_loop(temp_db_path, monkeypatch):
    config = AppConfig()
    config.storage.auto_vacuum = False
    threads: list[threading.Thread] = []

    def record(dataset, target_bytes):
        threads.append(threading.current_thread())
        return size_compaction(dataset, target_bytes)

    async with Store(temp_db_path, config=config, create=True) as store:
        monkeypatch.setattr(engine, "size_compaction", record)
        await store._compact_to_target(store.documents_table)

    assert threads and threading.main_thread() not in threads


async def test_a_second_vacuum_leaves_a_compacted_blob_table_alone(temp_db_path):
    config = AppConfig()
    config.storage.auto_vacuum = False
    config.storage.compaction_target_bytes = 32 * MB
    schema = pa.schema([pa.field("id", pa.string()), blob_field("blob")])

    async with Store(temp_db_path, config=config, create=True) as store:
        table = await store.db.create_table("blobs", schema=schema)
        for i in range(12):
            await table.add([{"id": f"d{i}", "blob": os.urandom(1 * MB)}])
        await store._compact_to_target(table)
        compacted = [f.fragment_id for f in (await table.to_lance()).get_fragments()]

        await store._compact_to_target(table)
        again = [f.fragment_id for f in (await table.to_lance()).get_fragments()]

    assert len(compacted) < 12
    assert again == compacted


class _FakeDataFile:
    def __init__(self, size):
        self.file_size_bytes = size


class _FakeFragment:
    def __init__(self, rows, sizes, fragment_id=0):
        self.fragment_id = fragment_id
        self.physical_rows = rows
        self._files = [_FakeDataFile(s) for s in sizes]

    def data_files(self):
        return self._files


class _FakeDataset:
    """Stands in for a manifest lance 10 will not produce.

    Every file lance writes today records its size, so a mixed manifest can only
    come from a database written by a much older version.
    """

    schema = pa.schema([pa.field("blob", pa.large_binary())])

    def __init__(self, fragments):
        self._fragments = fragments

    def get_fragments(self):
        return self._fragments


def test_one_unmeasurable_fragment_disables_the_whole_table():
    """Sizing from the measurable fragments would still hand the other one over
    to compaction whole."""
    dataset = _FakeDataset(
        [
            _FakeFragment(rows=10, sizes=[1 * MB]),  # measurable and narrow
            _FakeFragment(rows=10, sizes=[None]),  # size missing
        ]
    )

    assert size_compaction(cast("lance.LanceDataset", dataset), 8 * MB) is None


def test_empty_fragments_do_not_block_sizing():
    dataset = _FakeDataset(
        [
            _FakeFragment(rows=0, sizes=[]),
            _FakeFragment(rows=10, sizes=[10 * MB]),
        ]
    )

    assert _target(cast("lance.LanceDataset", dataset), 64 * MB) == 64


def test_a_row_of_the_oversized_share_still_sets_the_target():
    """At exactly 1/16 of the target, sixteen rows fit."""
    dataset = _FakeDataset([_FakeFragment(rows=1, sizes=[1 * MB], fragment_id=7)])

    sizing = size_compaction(cast("lance.LanceDataset", dataset), 16 * MB)

    assert sizing == CompactionSizing(target_rows=OVERSIZED_SHARE, oversized=[])


def test_a_row_wider_than_the_oversized_share_is_oversized():
    dataset = _FakeDataset(
        [
            _FakeFragment(rows=8, sizes=[1 * MB], fragment_id=1),
            _FakeFragment(rows=1, sizes=[1 * MB + 1], fragment_id=2),
        ]
    )

    sizing = size_compaction(cast("lance.LanceDataset", dataset), 16 * MB)

    # the wide row does not pull the target down to sixteen
    assert sizing == CompactionSizing(target_rows=128, oversized=[2])


@pytest.mark.parametrize(
    ("stored", "computed", "kept"),
    [
        (None, 40, 40),  # nothing stored: the computed target
        (40, 20, 20),  # a lower target replaces the stored one
        (20, 40, 20),  # a higher one never does
        (20, None, 20),  # every fragment oversized: the stored target stays
        (4, 40, 40),  # a stored target below the share is replaced
        (None, None, None),
    ],
)
def test_the_kept_target_only_falls(stored, computed, kept):
    assert kept_target(stored, computed) == kept


def test_budget_must_be_positive():
    with pytest.raises(ValidationError):
        StorageConfig(compaction_target_bytes=0)


async def test_vacuum_leaves_the_handle_usable(temp_db_path):
    """Reads and writes must work through the same handle after a vacuum.

    The bounded path mutates the dataset behind the open AsyncTable, so a
    missing checkout_latest leaves the handle on a stale version.
    """
    config = AppConfig()
    config.storage.auto_vacuum = False

    async with Store(temp_db_path, config=config, create=True) as store:
        await store.documents_table.add(
            [{"id": "a", "content": "x", "docling_document": b"0" * MB}]
        )
        await store.vacuum(retention_seconds=0)

        assert await store.documents_table.count_rows() == 1
        await store.documents_table.add(
            [{"id": "b", "content": "y", "docling_document": b"1" * MB}]
        )
        assert await store.documents_table.count_rows() == 2


async def test_handle_is_refreshed_when_a_later_step_fails(temp_db_path, monkeypatch):
    """A committed compaction followed by a failure must not strand the handle."""
    config = AppConfig()
    config.storage.auto_vacuum = False

    async with Store(temp_db_path, config=config, create=True) as store:
        await store.documents_table.add(
            [{"id": "a", "content": "x", "docling_document": b"0" * MB}]
        )
        await store.documents_table.add(
            [{"id": "b", "content": "y", "docling_document": b"1" * MB}]
        )

        def explode(dataset):
            raise RuntimeError("index optimize failed")

        real = Store._run_lance_maintenance
        calls = {"n": 0}

        async def fail_on_second_step(self, table, step):
            calls["n"] += 1
            # 1 store the target, 2 compact, 3 optimize_indices, 4 prune --
            # fail after the compaction commit
            return await real(self, table, explode if calls["n"] == 3 else step)

        monkeypatch.setattr(Store, "_run_lance_maintenance", fail_on_second_step)
        with pytest.raises(RuntimeError, match="index optimize failed"):
            await store.vacuum(retention_seconds=0)

        # the compaction committed before the failure
        assert len((await store.documents_table.to_lance()).get_fragments()) == 1
        # the handle must still serve reads and writes despite the failure
        assert await store.documents_table.count_rows() == 2
        await store.documents_table.add(
            [{"id": "c", "content": "z", "docling_document": b"2" * MB}]
        )
        assert await store.documents_table.count_rows() == 3


# 1 store the target, 2 compact, 3 optimize_indices, 4 prune -- all four on
# the first payload table
@pytest.mark.parametrize("cancel_at", [1, 2, 3, 4])
async def test_cancelling_vacuum_waits_for_the_running_step(
    temp_db_path, cancel_at, monkeypatch
):
    """A worker thread cannot be cancelled, so the step must be awaited.

    Releasing the write lock while lance is still mutating the dataset would let
    the next write race a commit that is still in flight, so a cancellation has
    to wait for the thread rather than abandon it.
    """
    config = AppConfig()
    config.storage.auto_vacuum = False

    async with Store(temp_db_path, config=config, create=True) as store:
        await store.documents_table.add(
            [{"id": "a", "content": "x", "docling_document": b"0" * MB}]
        )
        in_thread = threading.Event()
        release = threading.Event()
        completed: list[int] = []
        real = Store._run_lance_maintenance
        calls = {"n": 0}

        def blocking(dataset):
            in_thread.set()
            release.wait(30)
            completed.append(1)

        async def block_on_nth(self, table, step):
            calls["n"] += 1
            return await real(
                self, table, blocking if calls["n"] == cancel_at else step
            )

        monkeypatch.setattr(Store, "_run_lance_maintenance", block_on_nth)
        try:
            task = asyncio.create_task(store.vacuum(retention_seconds=0))
            while not in_thread.is_set():
                await asyncio.sleep(0.01)
            task.cancel()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            release.set()

        # the step ran to completion despite the cancellation
        assert completed == [1]
        assert not store._write_lock.locked()
        assert await store.documents_table.count_rows() == 1


async def test_only_payload_tables_take_the_sized_path(temp_db_path, monkeypatch):
    """Only payload-bearing tables take the sized path, and none uses optimize()."""
    config = AppConfig()
    config.storage.auto_vacuum = False
    optimized: list[str] = []
    compacted: list[str] = []

    async with Store(temp_db_path, config=config, create=True) as store:
        real_optimize = type(store.chunks_table).optimize

        async def record_optimize(self, **kwargs):
            optimized.append(self.name)
            return await real_optimize(self, **kwargs)

        async def record_compact(self, table):
            compacted.append(table.name)

        monkeypatch.setattr(type(store.chunks_table), "optimize", record_optimize)
        monkeypatch.setattr(Store, "_compact_to_target", record_compact)
        await store.vacuum(retention_seconds=0)

    assert sorted(compacted) == ["document_items", "documents"]
    assert optimized == []


async def test_unmeasurable_table_still_prunes(temp_db_path, monkeypatch, caplog):
    config = AppConfig()
    config.storage.auto_vacuum = False
    steps: list[str] = []

    async with Store(temp_db_path, config=config, create=True) as store:
        await store.documents_table.add(
            [{"id": "a", "content": "x", "docling_document": b"0" * MB}]
        )
        monkeypatch.setattr("haiku.rag.store.engine.size_compaction", lambda *_: None)
        real = Store._run_lance_maintenance

        async def record(self, table, step):
            steps.append(table.name)
            return await real(self, table, step)

        monkeypatch.setattr(Store, "_run_lance_maintenance", record)
        with caplog.at_level("WARNING"):
            await store.vacuum(retention_seconds=0)

    # compaction skipped, pruning still ran, and the skip is visible
    assert steps.count("documents") == 1
    assert steps.count("document_items") == 1
    assert "sizes are absent" in caplog.text


KB = 1024


def _doc(i, size):
    return {"id": f"d{i}", "content": "x", "docling_document": os.urandom(size)}


async def _add_each(store, docs):
    """One write per document, as the ingester writes."""
    for doc in docs:
        await store.documents_table.add([doc])


async def _fragments(store):
    dataset = await store.documents_table.to_lance()
    return [(f.fragment_id, f.physical_rows) for f in dataset.get_fragments()]


async def _stored_target(store):
    dataset = await store.documents_table.to_lance()
    return int(dataset.config()[COMPACTION_TARGET_KEY])


def _small_target_config():
    config = AppConfig()
    config.storage.auto_vacuum = False
    config.storage.compaction_target_bytes = 8 * MB
    return config


async def test_a_rising_target_does_not_rewrite_compacted_fragments(temp_db_path):
    """Merging a wide row with narrow ones lowers the widest fragment's bytes
    per row, so the computed target rises after it fell. Fragments written at
    the fallen target must survive that rise."""
    async with Store(temp_db_path, config=_small_target_config(), create=True) as store:
        await _add_each(store, [_doc(i, 200 * KB) for i in range(20)])
        await store.vacuum(retention_seconds=0)
        first = await _stored_target(store)
        [(settled, _)] = await _fragments(store)

        wide = 21
        await _add_each(
            store, [_doc(i, 480 * KB if i == wide else 200 * KB) for i in range(20, 28)]
        )
        await store.vacuum(retention_seconds=0)
        fallen = await _stored_target(store)
        assert fallen < first
        merged = {fid for fid, _ in await _fragments(store)} - {settled}
        sizing = size_compaction(await store.documents_table.to_lance(), 8 * MB)
        assert sizing is not None and sizing.target_rows is not None
        assert sizing.target_rows > fallen

        await _add_each(store, [_doc(28, 200 * KB)])
        await store.vacuum(retention_seconds=0)

        assert merged <= {fid for fid, _ in await _fragments(store)}
        assert await _stored_target(store) == fallen


async def test_oversized_documents_are_never_merged(temp_db_path):
    """Consecutive rows wider than half the target each keep their fragment,
    and the narrow rows on either side merge without them."""
    async with Store(temp_db_path, config=_small_target_config(), create=True) as store:
        await _add_each(store, [_doc(i, 200 * KB) for i in range(5)])
        await _add_each(store, [_doc(i, 5 * MB) for i in range(5, 8)])
        oversized = {fid for fid, _ in await _fragments(store)}
        await _add_each(store, [_doc(i, 200 * KB) for i in range(8, 13)])
        oversized -= {fid for fid, _ in (await _fragments(store))[:5]}

        await store.vacuum(retention_seconds=0)

        after = await _fragments(store)
        assert oversized <= {fid for fid, _ in after}
        # the two narrow runs merged on their own, not across the wide rows
        assert sorted(rows for _, rows in after) == [1, 1, 1, 5, 5]


@pytest.mark.parametrize("wide", [1 * MB, 5 * MB], ids=["over-the-share", "over-half"])
async def test_deletions_in_an_oversized_fragment_are_compacted_alone(
    temp_db_path, wide
):
    async with Store(temp_db_path, config=_small_target_config(), create=True) as store:
        await _add_each(store, [_doc(i, 200 * KB) for i in range(5)])
        await store.documents_table.add([_doc(i, wide) for i in range(5, 8)])
        await _add_each(store, [_doc(i, 200 * KB) for i in range(8, 13)])
        # compaction appends what it writes, so the second pass finds the two
        # narrow runs adjacent and merges them
        await store.vacuum(retention_seconds=0)
        await store.vacuum(retention_seconds=0)
        before = dict(await _fragments(store))
        assert sorted(before.values()) == [3, 10]
        [wide] = [fid for fid, rows in before.items() if rows == 3]

        await store.documents_table.delete("id = 'd6'")
        await store.vacuum(retention_seconds=0)

        after = dict(await _fragments(store))
        assert sorted(after.values()) == [2, 10]
        # the oversized fragment was rewritten, its neighbours were not
        narrow = {fid for fid in before if fid != wide}
        assert narrow <= set(after)
        assert wide not in after
        assert await store.documents_table.count_rows() == 12


def _record_threads(monkeypatch, owner, name) -> list[threading.Thread]:
    threads: list[threading.Thread] = []
    original = getattr(owner, name)

    def record(*args, **kwargs):
        threads.append(threading.current_thread())
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, name, record)
    return threads


async def test_vacuum_opens_datasets_off_the_event_loop(temp_db_path, monkeypatch):
    async with Store(temp_db_path, config=_small_target_config(), create=True) as store:
        await _add_each(store, [_doc(i, 200 * KB) for i in range(3)])
        opened = _record_threads(monkeypatch, lance, "dataset")
        await store.vacuum(retention_seconds=0)

    assert opened and threading.main_thread() not in opened


async def test_vacuum_counts_oversized_rows_off_the_event_loop(
    temp_db_path, monkeypatch
):
    async with Store(temp_db_path, config=_small_target_config(), create=True) as store:
        await store.documents_table.add([_doc(i, 5 * MB) for i in range(3)])
        await store.documents_table.delete("id = 'd1'")
        counted = _record_threads(monkeypatch, lance.LanceFragment, "count_rows")
        await store.vacuum(retention_seconds=0)

    assert counted and threading.main_thread() not in counted


async def test_one_wide_row_leaves_the_target_of_the_narrow_ones(temp_db_path):
    """A row wider than the share keeps its fragment, and the narrow rows
    merge at the target their own width sets."""
    async with Store(temp_db_path, config=_small_target_config(), create=True) as store:
        await _add_each(store, [_doc(0, 2 * MB)])
        [(wide, _)] = await _fragments(store)
        await _add_each(store, [_doc(i, 200 * KB) for i in range(1, 21)])

        await store.vacuum(retention_seconds=0)

        after = dict(await _fragments(store))
        sizing = size_compaction(await store.documents_table.to_lance(), 8 * MB)
        assert sizing is not None and sizing.target_rows is not None
        assert sizing.target_rows > OVERSIZED_SHARE
        assert await _stored_target(store) == sizing.target_rows
        assert after[wide] == 1
        assert sorted(rows for fid, rows in after.items() if fid != wide) == [20]


async def test_a_stored_target_below_the_share_is_replaced(temp_db_path):
    async with Store(temp_db_path, config=_small_target_config(), create=True) as store:
        await _add_each(store, [_doc(i, 200 * KB) for i in range(20)])
        await store.documents_table.add([_doc(99, 1)])
        dataset = await store.documents_table.to_lance()
        dataset.update_config({COMPACTION_TARGET_KEY: "2"})
        await store.documents_table.checkout_latest()

        await store.vacuum(retention_seconds=0)

        assert await _stored_target(store) > OVERSIZED_SHARE
        assert len(await _fragments(store)) < 10


async def test_payload_compaction_runs_on_one_thread(temp_db_path, monkeypatch):
    """Every compaction of a payload table runs one task at a time."""
    calls: list[tuple[str, int | None]] = []
    real = DatasetOptimizer.compact_files

    def record(self, *args, **kwargs):
        calls.append((Path(self._dataset.uri).name, kwargs.get("num_threads")))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(DatasetOptimizer, "compact_files", record)
    async with Store(temp_db_path, config=_small_target_config(), create=True) as store:
        await _add_each(store, [_doc(i, 200 * KB) for i in range(5)])
        await store.documents_table.add([_doc(i, 5 * MB) for i in range(5, 8)])
        await store.vacuum(retention_seconds=0)
        await store.documents_table.delete("id = 'd6'")
        calls.clear()
        await store.vacuum(retention_seconds=0)

    payload = [
        n for name, n in calls if name in {"documents.lance", "document_items.lance"}
    ]
    # the merge passes and the oversized fragment's own pass
    assert len([name for name, _ in calls if name == "documents.lance"]) == 2
    assert payload and set(payload) == {1}


async def test_a_vacuum_skipped_by_an_os_error_logs_a_warning(
    temp_db_path, monkeypatch
):
    async def fail(self, table, step):
        raise OSError("Too many open files (os error 24)")

    async with Store(temp_db_path, config=_small_target_config(), create=True) as store:
        await _add_each(store, [_doc(0, 200 * KB)])
        monkeypatch.setattr(Store, "_run_lance_maintenance", fail)
        with capture_logs(engine.logger, logging.WARNING) as records:
            assert await store.vacuum(retention_seconds=0) is False

    assert [r.levelno for r in records] == [logging.WARNING]
    assert "Too many open files" in records[0].getMessage()


async def test_a_table_of_oversized_rows_still_optimizes_indices(
    temp_db_path, monkeypatch
):
    optimized: list[str] = []
    real = engine._optimize_indices

    def record(dataset):
        optimized.append(Path(dataset.uri).name)
        real(dataset)

    monkeypatch.setattr(engine, "_optimize_indices", record)
    async with Store(temp_db_path, config=_small_target_config(), create=True) as store:
        await _add_each(store, [_doc(i, 5 * MB) for i in range(3)])
        with capture_logs(engine.logger, logging.WARNING) as records:
            await store.vacuum(retention_seconds=0)

        assert [rows for _, rows in await _fragments(store)] == [1, 1, 1]
    assert "documents.lance" in optimized
    assert records == []


async def test_restoring_a_tag_restores_its_target(temp_db_path):
    async with Store(temp_db_path, config=_small_target_config(), create=True) as store:
        await _add_each(store, [_doc(i, 200 * KB) for i in range(10)])
        await store.vacuum(retention_seconds=0)
        tagged = await _stored_target(store)
        await store.create_tag("before-wide")

        await _add_each(store, [_doc(10, 480 * KB)])
        await store.vacuum(retention_seconds=0)
        assert await _stored_target(store) < tagged

        await store.restore_tag("before-wide")
        await store.vacuum(retention_seconds=0)

        assert await _stored_target(store) == tagged
        assert await store.documents_table.count_rows() == 10


# The failure is peak RSS while rewriting, and a bounded and an unbounded run
# produce identical files, so only a memory measurement can tell them apart.
_RSS_PROBE = textwrap.dedent(
    """
    import asyncio, os, sys, threading, time
    from pathlib import Path
    import psutil

    db, budget, repo = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    sys.path.insert(0, repo)
    from haiku.rag.config.models import AppConfig
    from haiku.rag.store.engine import Store

    proc = psutil.Process()
    peak = {"v": 0}

    def watch():
        while True:
            peak["v"] = max(peak["v"], proc.memory_info().rss)
            time.sleep(0.01)

    threading.Thread(target=watch, daemon=True).start()

    async def main():
        config = AppConfig()
        config.storage.auto_vacuum = False
        if budget:
            config.storage.compaction_target_bytes = budget
        peaks = []
        async with Store(Path(db), config=config, create=True) as store:
            row = 0
            for round_no in range(4):
                await store.documents_table.add([
                    {"id": f"d{row + i}", "content": "x",
                     "docling_document": os.urandom(4 * 1024 * 1024)}
                    for i in range(8)])
                row += 8
                if round_no:
                    # churn: rewrite an old row so deletions accumulate
                    await store.documents_table.delete(f"id = 'd{round_no}'")
                base = peak["v"] = proc.memory_info().rss
                await store.vacuum(retention_seconds=0)
                peaks.append((peak["v"] - base) / (1024 * 1024))
        print(",".join(f"{p:.1f}" for p in peaks))

    asyncio.run(main())
    """
)


def _probe(tmp_path, name, budget):
    """Peak RSS in MB per append+churn+vacuum round, in a fresh process."""
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            _RSS_PROBE,
            str(tmp_path / name),
            str(budget),
            os.getcwd(),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return [float(p) for p in out.stdout.strip().splitlines()[-1].split(",")]


@pytest.mark.integration
def test_sized_vacuum_does_not_grow_with_the_table(tmp_path):
    """Drives Store.vacuum end to end, with deletions, not lance directly."""
    unbounded = _probe(tmp_path, "unbounded.lancedb", 8 * 1024**3)
    bounded = _probe(tmp_path, "bounded.lancedb", 24 * MB)

    # the unsized pass re-reads everything written so far, so its cost rises
    assert unbounded[-1] > unbounded[1]
    assert max(bounded) < max(unbounded)
    # and the sized one does not trend upward as the table grows
    assert max(bounded[2:]) <= max(bounded[1], 1.0) * 1.5


@pytest.mark.integration
def test_a_fragment_larger_than_the_target_is_rewritten_whole(tmp_path):
    """The target sizes what compaction writes, not what it may read.

    A fragment written larger than the target -- by a big ingest batch, or by an
    older unsized vacuum -- is rewritten in one piece the first time deletions
    make it a candidate, costing roughly its own size regardless of the target.
    Recorded because it is the ceiling the config knob cannot lower.
    """
    path = tmp_path / "batched.lance"
    _write(path, 80, 256 * KB, per_fragment=80)  # one 20 MB fragment
    dataset = lance.dataset(path)
    target = _target(dataset, 8 * MB)
    assert target is not None and target <= 32

    # deletions must pass lance's 10% threshold for the fragment to be a candidate
    dataset.delete("id in (" + ",".join(f"'d{i}'" for i in range(13)) + ")")
    dataset = lance.dataset(path)
    metrics = dataset.optimize.compact_files(target_rows_per_fragment=target)

    # the oversized fragment was read whole and split into target-sized pieces
    assert metrics.fragments_removed == 1
    assert metrics.fragments_added > 1
