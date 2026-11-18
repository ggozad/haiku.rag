import asyncio
import json
import os
import signal
import sys
from collections.abc import AsyncGenerator, Awaitable, Callable, Coroutine
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from itertools import zip_longest
from typing import TYPE_CHECKING, Any, Literal

import pydantic_monty
from pydantic_monty import (
    AsyncMonty,
    AsyncMontySession,
    CallbackFile,
    OSAccess,
    OsFunction,
    ResourceLimits,
)
from pydantic_monty.os_access import path_from_arg

from haiku.rag.client.search import expand_near
from haiku.rag.config.models import AppConfig
from haiku.rag.context import build_toc
from haiku.rag.sandbox.dependencies import AnalysisContext
from haiku.rag.store.models.chunk import Chunk, Content, SearchResult, TimeWindow
from haiku.rag.store.models.document_item import PICTURE_REF_PREFIX, DocumentItem
from haiku.rag.telemetry import logfire
from haiku.rag.utils.concurrency import gather_all

if TYPE_CHECKING:
    from pathlib import Path, PurePosixPath

    from haiku.rag.client import HaikuRAG
    from haiku.rag.client.scope import DatabaseScope


_MAX_HOST_CALLS = 10_000_000
_READ_DEADLINE = "time limit exceeded: no further document reads or calls after "
# A refused read costs the worker no compute, so a program that catches the
# refusal outlives the feed limit. The worker is killed this long after the deadline.
_DEADLINE_GRACE_SECONDS = 5.0


def _search_row(r: SearchResult) -> dict[str, Any]:
    """One `search()` result as the program sees it. A recording adds `time_range`."""
    row: dict[str, Any] = {
        "chunk_id": r.chunk_id,
        "content": r.content,
        "source": r.source,
        "document_id": r.document_id,
        "document_title": r.document_title,
        "document_uri": r.document_uri,
        "score": r.score,
        "page_numbers": r.page_numbers,
        "headings": r.headings,
        "doc_item_refs": r.doc_item_refs,
        "labels": r.labels,
        "picture_refs": [
            ref for ref in r.doc_item_refs if ref.startswith(PICTURE_REF_PREFIX)
        ],
        "chunk_meta": r.chunk_meta,
    }
    if r.time_range:
        row["time_range"] = r.time_range
    return row


def _item_row(item: DocumentItem, chunk_ids: list[str]) -> dict[str, Any]:
    """One `items.jsonl` line. A recording adds `start_time` and `end_time`."""
    row: dict[str, Any] = {
        "self_ref": item.self_ref,
        "label": item.label,
        "text": item.text,
        "page_numbers": item.page_numbers,
    }
    if item.start_time is not None and item.end_time is not None:
        row["start_time"] = item.start_time
        row["end_time"] = item.end_time
    row["heading_level"] = item.heading_level
    row["chunk_ids"] = chunk_ids
    return row


@dataclass
class SandboxResult:
    """Result of executing code in the sandbox."""

    stdout: str
    stderr: str
    success: bool
    search_calls: int = 0


class CappedOutput:
    """Collects what a program prints, holding no more than `max_chars`."""

    def __init__(self, max_chars: int) -> None:
        self.max_chars = max_chars
        self.parts: list[str] = []
        self.size = 0
        self.truncated = False

    def write(self, _stream: Literal["stdout", "stderr"], text: str) -> None:
        room = self.max_chars - self.size
        if len(text) > room:
            self.truncated = True
            text = text[:room]
        if text:
            self.parts.append(text)
            self.size += len(text)

    def text(self) -> str:
        text = "".join(self.parts)
        return text + "\n... (output truncated)" if self.truncated else text


_READS_CONTENT = frozenset(
    {
        "Path.read_text",
        "Path.read_bytes",
        "Path.stat",
        "Path.append_text",
        "Path.append_bytes",
        "Path.write_bytes_at",
    }
)


def _deny_write(path: "PurePosixPath", _content: str | bytes) -> None:
    raise PermissionError(f"Document files are read-only: {path}")


class _DocumentFile(CallbackFile):
    """A read-only document file whose reader returns what `load` fetched."""

    def __init__(
        self,
        path: str,
        read: Callable[["PurePosixPath"], str],
        load: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        super().__init__(path, read=read, write=_deny_write)
        self.load = load


class _DocumentFiles(OSAccess):
    """Answers an operation that reads a document file with a coroutine.

    Monty calls this handler on the event loop and awaits the coroutine there.
    The coroutine checks the deadline and runs the file's `load` before the
    synchronous dispatch, so a reader never waits on the loop it runs on.
    """

    def __init__(
        self, files: list[_DocumentFile], check_deadline: Callable[[], None]
    ) -> None:
        super().__init__(files)
        self._check_deadline = check_deadline

    def __call__(
        self,
        *,
        name: OsFunction,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        is_async: bool,
        **future_kwargs: Any,
    ) -> Any:
        entry = None
        if name in _READS_CONTENT and args:
            entry = self._get_entry(path_from_arg(args[0]), strict=False)
        if not isinstance(entry, _DocumentFile):
            return super().__call__(
                name=name, args=args, kwargs=kwargs, is_async=is_async, **future_kwargs
            )
        return self._answer(entry, name, args, kwargs, is_async, future_kwargs)

    async def _answer(
        self,
        entry: _DocumentFile,
        name: OsFunction,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        is_async: bool,
        future_kwargs: dict[str, Any],
    ) -> Any:
        self._check_deadline()
        if entry.load is not None:
            await entry.load()
        return super().__call__(
            name=name, args=args, kwargs=kwargs, is_async=is_async, **future_kwargs
        )


class Sandbox:
    """Execute code in a sandboxed Python interpreter.

    Uses pydantic-monty, a minimal secure Python interpreter written in Rust.
    The interpreter runs in a subprocess worker checked out of an ``AsyncMonty``
    pool. External functions (search, list_documents, search_audio, search_video,
    list_recordings) are called by Monty code
    using ``await`` and resolved asynchronously on the host. Documents are
    exposed via a virtual filesystem at ``/documents/{id}/``: ``metadata.json``,
    ``content.txt``, ``items.jsonl``, ``chunks.jsonl`` and ``toc.json``.

    The session persists across ``execute()`` calls within the same Sandbox
    instance — variables carry over. Call ``close()`` to return the worker to
    the pool, shut the pool down and release any held connection.

        sandbox = Sandbox(db_path, config, context)
        result = await sandbox.execute("x = await search('query')")
        result = await sandbox.execute("print(x[0]['content'])")  # x persists
        await sandbox.close()

    All database access runs on the event loop that drives ``execute()``, which
    is also where Monty calls every host callback. A document read answers with a
    coroutine that fetches the file before Monty's synchronous dispatch reads it
    (``_DocumentFiles``). When a ``rag`` connection is supplied it is used for every read,
    so a run drives a single connection on a single loop. Otherwise a
    scope covering several databases opens a federated client once and holds it
    until ``close()``, and a single database is opened per read.
    """

    _scope: "DatabaseScope"
    _config: AppConfig
    _context: AnalysisContext
    _rag: "HaikuRAG | None"
    _owners: dict[str, "HaikuRAG"]
    _lock: "asyncio.Lock | None"
    _search_results: "list[SearchResult]"
    _search_calls: int
    _doc_items: dict[str, list["DocumentItem"]]
    _doc_chunk_index: dict[str, dict[str, list[str]]]
    _items_jsonl_cache: dict[str, str]
    _chunks_jsonl_cache: dict[str, str]
    _toc_json_cache: dict[str, str]
    _staged_content: dict[str, str]
    _opened: "HaikuRAG | None"
    _pool: AsyncMonty | None
    _session: AsyncMontySession | None
    _vfs: OSAccess | None
    _loop: asyncio.AbstractEventLoop | None
    _deadline: float | None
    _refused: bool
    _stopped: bool

    def __init__(
        self,
        db_path: "Path | str | None",
        config: AppConfig,
        context: AnalysisContext,
        rag: "HaikuRAG | None" = None,
        lock: "asyncio.Lock | None" = None,
    ):
        from haiku.rag.client.scope import DatabaseScope

        self._configure(
            DatabaseScope.resolve(config, database_path=db_path),
            config,
            context,
            rag,
            lock,
        )

    @classmethod
    def _covering(
        cls,
        scope: "DatabaseScope",
        config: AppConfig,
        context: AnalysisContext,
        rag: "HaikuRAG | None" = None,
        lock: "asyncio.Lock | None" = None,
    ) -> "Sandbox":
        """A sandbox over databases someone already resolved.

        Internal: the public constructor takes a path and resolves it, which is
        its own job. This is for callers that did the resolving, as
        ``HaikuRAG._covering`` is. It bypasses ``__init__``: the scope it is
        handed is the only one resolved.
        """
        sandbox = cls.__new__(cls)
        sandbox._configure(scope, config, context, rag, lock)
        return sandbox

    def _configure(
        self,
        scope: "DatabaseScope",
        config: AppConfig,
        context: AnalysisContext,
        rag: "HaikuRAG | None",
        lock: "asyncio.Lock | None",
    ) -> None:
        """The state every sandbox starts with, however its scope was reached."""
        self._scope = scope
        self._config = config
        self._context = context
        self._rag = rag
        self._opened = None
        self._owners = {}
        self._lock = lock
        self._search_results = []
        self._search_calls = 0
        self._doc_items = {}
        self._doc_chunk_index = {}
        self._items_jsonl_cache = {}
        self._chunks_jsonl_cache = {}
        self._toc_json_cache = {}
        self._staged_content = {}
        self._pool = None
        self._session = None
        self._vfs = None
        self._loop = None
        self._deadline = None
        self._refused = False
        self._stopped = False

    @asynccontextmanager
    async def _connection(
        self, owner: "HaikuRAG | None" = None
    ) -> "AsyncGenerator[HaikuRAG, None]":
        """Yield the shared connection, or an ephemeral read-only one.

        The lock, where there is one, is held for the block: what a caller does
        to the shared connection is serialized against the capability's own tool
        calls, since both hold that client. It guards that connection and not
        the databases underneath, which have their own locks.

        `owner` is the client holding one document, for the reads addressed to a
        single document. The shared connection covers a set of databases and has
        no repositories of its own, so those reads have to name their owner. An
        owner is a session of its own, so it is yielded unserialized.
        """
        if owner is not None:
            yield owner
            return
        if self._rag is not None:
            if self._lock is not None:
                async with self._lock:
                    yield self._rag
            else:
                yield self._rag
            return
        if self._scope.covers_multiple:
            yield await self._open_connection()
            return
        from haiku.rag.client import HaikuRAG

        async with HaikuRAG._covering(self._scope, self._config, read_only=True) as rag:
            yield rag

    async def _open_connection(self) -> "HaikuRAG":
        """Open and retain a federated client for owner-backed reads."""
        if self._opened is None:
            from haiku.rag.client import HaikuRAG

            self._opened = HaikuRAG._covering(self._scope, self._config, read_only=True)
            await self._opened.__aenter__()
        return self._opened

    async def _documents(self) -> "tuple[list[Any], dict[str, HaikuRAG]]":
        """Every document in scope, and the client holding each of them.

        Owners are empty where one connection serves every read. The selection
        resolves as a search resolves it, so a database the question excluded
        cannot be mounted.
        """
        async with self._connection() as rag:
            if not rag.covers_multiple:
                if not await rag.clients_covering(self._context.sources):
                    return [], {}
                docs = await rag.list_documents(filter=self._context.filter)
                return docs, {}
            owners = await rag.clients_covering(self._context.sources)
        # Resolve owners under the shared-client lock; owner sessions perform
        # reads independently.
        groups = await gather_all(
            *(owner.list_documents(filter=self._context.filter) for owner in owners)
        )
        # Interleaved: a truncated listing still shows every database.
        docs = [doc for row in zip_longest(*groups) for doc in row if doc is not None]
        return docs, self._holders(owners, groups)

    @staticmethod
    def _holders(
        owners: "list[HaikuRAG]", groups: "list[list[Any]]"
    ) -> "dict[str, HaikuRAG]":
        """Map each document id to the database holding it, rejecting an id two
        databases claim. The mount has one `/documents/{id}/` path per id.
        """
        holders: dict[str, HaikuRAG] = {}
        held_by: dict[str, str | None] = {}
        for owner, group in zip(owners, groups, strict=True):
            for doc in group:
                if not doc.id:  # pragma: no cover - stored rows always carry an id
                    continue
                if doc.id in holders:
                    raise ValueError(
                        f"document {doc.id} is in databases {held_by[doc.id]!r} and "
                        f"{owner.source!r}; the sandbox mounts one document per id"
                    )
                holders[doc.id] = owner
                held_by[doc.id] = owner.source
        return holders

    async def _query[T](self, coro: Coroutine[Any, Any, T]) -> T:
        """Await one document query, refusing it once the deadline has passed.

        Monty's feed limit counts only time the worker spends computing, and the
        worker is suspended while a query runs, so each query checks the deadline
        itself. The raised error answers the worker's suspension, which keeps the
        session usable. Cancelling ``feed_run`` from outside wedges the protocol.
        """
        if self._past_deadline():
            coro.close()
            raise self._time_limit()
        return await coro

    def _past_deadline(self) -> bool:
        return (
            self._deadline is not None
            and self._loop is not None
            and self._loop.time() > self._deadline
        )

    def _time_limit(self) -> TimeoutError:
        self._refused = True
        return TimeoutError(_READ_DEADLINE + f"{self._config.sandbox.code_timeout}s")

    @staticmethod
    def _hit_time_limit(error: pydantic_monty.MontyError) -> bool:
        """Whether Monty stopped the program on its feed limit.

        Both that limit and the read deadline surface as ``TimeoutError``; only
        the message tells them apart.
        """
        inner = error.exception()
        return isinstance(inner, TimeoutError) and not str(inner).startswith(
            _READ_DEADLINE
        )

    def _check_deadline(self) -> None:
        """Refuse a host call once the call's time is up.

        Monty's feed limit counts only time the worker spends computing, so every
        host call, a file served from memory and an in-code search included,
        checks the deadline before it runs.
        """
        if self._past_deadline():
            raise self._time_limit()

    async def _stop_after_deadline(self, pid: int) -> None:
        """Kill the worker once the deadline and its grace have passed."""
        assert self._loop is not None and self._deadline is not None
        await asyncio.sleep(
            self._deadline + _DEADLINE_GRACE_SECONDS - self._loop.time()
        )
        self._stopped = True
        with suppress(ProcessLookupError):
            os.kill(pid, signal.SIGTERM if sys.platform == "win32" else signal.SIGKILL)

    async def _discard_session(self) -> None:
        """Drop a session whose worker is gone.

        The session object is unusable once its worker dies: it answers every
        later call with ``RuntimeError: this checkout has already been
        finished``. Clearing it makes ``_ensure_initialized`` check out a
        replacement, at the cost of the variables the dead worker held.
        """
        session, self._session = self._session, None
        if session is not None:  # pragma: no branch - execute() set the session
            with suppress(Exception):
                await session.__aexit__(None, None, None)

    async def close(self) -> None:
        """Return the worker to the pool, shut the pool down and release any
        held connection. Idempotent, and each release happens whatever the
        others raise."""
        if self._session is not None:
            session, self._session = self._session, None
            with suppress(Exception):
                await session.__aexit__(None, None, None)
        if self._pool is not None:
            pool, self._pool = self._pool, None
            with suppress(Exception):
                await pool.__aexit__(None, None, None)
        if self._opened is not None:
            opened, self._opened = self._opened, None
            with suppress(Exception):
                await opened.__aexit__(None, None, None)

    def _build_external_functions(self) -> dict[str, Any]:
        """Build async external functions for the Monty interpreter."""
        context = self._context

        async def search(query: str, limit: int = 10) -> list[dict[str, Any]]:
            # Counted and traced before the deadline check, so a rejected call
            # is still a call the program made.
            self._search_calls += 1
            # Picture bytes are deliberately not attached to in-code search
            # results: the Monty interpreter has no PIL/base64/hashlib, so the
            # agent's Python can't do anything with them. The driving model
            # gets figures through the top-level `search` tool when the
            # question is visual; in-code search is for structural work.
            with logfire.span("sandbox.search", query=query, limit=limit):
                self._check_deadline()
                async with self._connection() as rag:
                    results = await rag.search(
                        query,
                        limit=limit,
                        filter=context.filter,
                        sources=context.sources,
                        content="documents" if context.separate_recordings else None,
                    )
                    expanded = await rag.expand_context(results)
            self._search_results.extend(expanded)
            return [_search_row(r) for r in expanded]

        async def search_media(
            query: str,
            content: Content,
            recording: str | None,
            start: float | None,
            end: float | None,
            limit: int,
        ) -> list[dict[str, Any]]:
            self._search_calls += 1
            with logfire.span(
                "sandbox.search", query=query, limit=limit, content=content
            ):
                self._check_deadline()
                window = TimeWindow.named(recording, start, end)
                async with self._connection() as rag:
                    results = await rag.search(
                        query,
                        limit=limit,
                        filter=context.filter,
                        sources=context.sources,
                        content=content,
                        window=window,
                        include_images=False,
                    )
                    expanded = await expand_near(rag, results, window)
            self._search_results.extend(expanded)
            return [_search_row(r) for r in expanded]

        async def search_audio(
            query: str,
            recording: str | None = None,
            start: float | None = None,
            end: float | None = None,
            limit: int = 10,
        ) -> list[dict[str, Any]]:
            return await search_media(query, "speech", recording, start, end, limit)

        async def search_video(
            query: str,
            recording: str | None = None,
            start: float | None = None,
            end: float | None = None,
            limit: int = 10,
        ) -> list[dict[str, Any]]:
            return await search_media(query, "frames", recording, start, end, limit)

        async def list_recordings() -> list[dict[str, Any]]:
            self._check_deadline()
            async with self._connection() as rag:
                recordings = await rag.list_recordings(
                    filter=context.filter, sources=context.sources
                )
            return [r.model_dump() for r in recordings]

        async def list_documents() -> list[dict[str, Any]]:
            self._check_deadline()
            docs, _ = await self._documents()
            if context.separate_recordings:
                recordings = {r["document_id"] for r in await list_recordings()}
                docs = [d for d in docs if d.id not in recordings]
            return [
                {
                    "id": d.id,
                    "title": d.title,
                    "uri": d.uri,
                    "created_at": str(d.created_at),
                    "source": d.source,
                    "metadata": d.metadata,
                }
                for d in docs
            ]

        return {
            "search": search,
            "list_documents": list_documents,
            "search_audio": search_audio,
            "search_video": search_video,
            "list_recordings": list_recordings,
        }

    async def _build_vfs(self) -> OSAccess:
        """Build the virtual filesystem with document data.

        Mounts per-document directories with:
        - metadata.json: prebuilt (eager, small)
        - content.txt: lazy, fetched again on every read (can be large)
        - items.jsonl: lazy, bulk-cached
        - chunks.jsonl: lazy, bulk-cached
        - toc.json: lazy, bulk-cached
        """
        files: list[_DocumentFile] = []

        docs, self._owners = await self._documents()

        doc_titles = {doc.id: doc.title for doc in docs if doc.id}

        sandbox = self

        async def _get_items(did: str) -> list[DocumentItem]:
            """Fetch items for one doc, cached on the sandbox."""
            cached = sandbox._doc_items.get(did)
            if cached is not None:
                return cached

            async def _fetch() -> list[DocumentItem]:
                async with sandbox._connection(sandbox._owners.get(did)) as rag:
                    return await rag.document_item_repository.get_all_items(did)

            items = await sandbox._query(_fetch())
            sandbox._doc_items[did] = items
            return items

        async def _get_chunk_index(did: str) -> dict[str, list[str]]:
            """Fetch the self_ref → chunk_ids index for one doc, cached."""
            cached = sandbox._doc_chunk_index.get(did)
            if cached is not None:
                return cached

            async def _fetch() -> dict[str, list[str]]:
                async with sandbox._connection(sandbox._owners.get(did)) as rag:
                    index = (
                        await rag.chunk_repository.get_chunk_ids_by_self_ref_grouped(
                            [did]
                        )
                    )
                    return index.get(did, {})

            chunk_index = await sandbox._query(_fetch())
            sandbox._doc_chunk_index[did] = chunk_index
            return chunk_index

        def _make_content_loader(did: str) -> Callable[[], Awaitable[None]]:
            async def load_content() -> None:
                async def _fetch() -> str:
                    async with sandbox._connection(sandbox._owners.get(did)) as rag:
                        content = await rag.document_repository.get_content(did)
                        return content or ""

                sandbox._staged_content[did] = await sandbox._query(_fetch())

            return load_content

        def _make_items_loader(did: str) -> Callable[[], Awaitable[None]]:
            async def load_items() -> None:
                if did in sandbox._items_jsonl_cache:
                    return
                items = await _get_items(did)
                chunk_index = await _get_chunk_index(did)
                sandbox._items_jsonl_cache[did] = "\n".join(
                    json.dumps(
                        _item_row(item, chunk_index.get(item.self_ref, [])),
                        ensure_ascii=False,
                    )
                    for item in items
                )

            return load_items

        def _make_chunks_loader(did: str) -> Callable[[], Awaitable[None]]:
            async def load_chunks() -> None:
                if did in sandbox._chunks_jsonl_cache:
                    return

                async def _fetch() -> list[Chunk]:
                    async with sandbox._connection(sandbox._owners.get(did)) as rag:
                        return await rag.chunk_repository.get_by_document_id(did)

                chunks = await sandbox._query(_fetch())
                sandbox._chunks_jsonl_cache[did] = "\n".join(
                    json.dumps(
                        {"chunk_id": chunk.id, "metadata": chunk.metadata},
                        ensure_ascii=False,
                    )
                    for chunk in chunks
                )

            return load_chunks

        def _make_toc_loader(did: str) -> Callable[[], Awaitable[None]]:
            async def load_toc() -> None:
                if did in sandbox._toc_json_cache:
                    return
                items = await _get_items(did)
                chunk_index = await _get_chunk_index(did)
                sandbox._toc_json_cache[did] = json.dumps(
                    {
                        "doc_id": did,
                        "title": doc_titles.get(did),
                        "tree": build_toc(items, chunk_index),
                    },
                    ensure_ascii=False,
                )

            return load_toc

        for doc in docs:
            if not doc.id:  # pragma: no cover - stored rows always carry an id
                continue
            doc_id: str = doc.id
            doc_dir = f"/documents/{doc_id}"

            metadata = json.dumps(
                {
                    "id": doc_id,
                    "title": doc.title,
                    "uri": doc.uri,
                    "created_at": str(doc.created_at),
                    "metadata": doc.metadata,
                },
                ensure_ascii=False,
            )

            # MemoryFile has no write hook, so metadata.json goes through the
            # same read and deny pair as the rest. Its content is already built.
            files.append(
                _DocumentFile(
                    f"{doc_dir}/metadata.json",
                    read=lambda _path, text=metadata: text,
                )
            )
            files.append(
                _DocumentFile(
                    f"{doc_dir}/content.txt",
                    read=lambda _path, did=doc_id: sandbox._staged_content.pop(did),
                    load=_make_content_loader(doc_id),
                )
            )
            files.append(
                _DocumentFile(
                    f"{doc_dir}/items.jsonl",
                    read=lambda _path, did=doc_id: sandbox._items_jsonl_cache[did],
                    load=_make_items_loader(doc_id),
                )
            )
            files.append(
                _DocumentFile(
                    f"{doc_dir}/chunks.jsonl",
                    read=lambda _path, did=doc_id: sandbox._chunks_jsonl_cache[did],
                    load=_make_chunks_loader(doc_id),
                )
            )
            # HAIKU_RAG_DISABLE_TOC is an evaluation-time toggle for measuring
            # whether toc.json's outline view earns its place in the VFS.
            # Production callers should leave it unset.
            if not os.environ.get("HAIKU_RAG_DISABLE_TOC"):
                files.append(
                    _DocumentFile(
                        f"{doc_dir}/toc.json",
                        read=lambda _path, did=doc_id: sandbox._toc_json_cache[did],
                        load=_make_toc_loader(doc_id),
                    )
                )

        return _DocumentFiles(files, self._check_deadline)

    def _session_limits(self) -> ResourceLimits:
        """Resource limits for the worker session.

        ``max_feed_duration_secs`` bounds the compute of one ``execute()`` call;
        its reads are bounded by ``_check_deadline``.

        ``max_suspensions`` counts host callbacks per session, document reads
        included, defaults to 1000 and cannot be disabled. The time limits are
        the governors here, so it is set where no program reaches it.
        """
        return {
            "max_feed_duration_secs": self._config.sandbox.code_timeout,
            "max_suspensions": _MAX_HOST_CALLS,
        }

    async def _ensure_initialized(self) -> tuple[AsyncMontySession, OSAccess]:
        """Check out a worker session and build the VFS on first use."""
        if self._vfs is None:
            self._vfs = await self._build_vfs()
        if self._pool is None:
            pool = AsyncMonty()
            await pool.__aenter__()
            self._pool = pool
        if self._session is None:
            session = self._pool.checkout(
                limits=self._session_limits(), os_policy={"sleep": "zero"}
            )
            await session.__aenter__()
            self._session = session
        assert self._session is not None and self._vfs is not None
        return self._session, self._vfs

    @property
    def search_results(self) -> tuple[SearchResult, ...]:
        """Every result the session's in-code searches returned, in order."""
        return tuple(self._search_results)

    async def execute(self, code: str) -> SandboxResult:
        """Execute Python code in the Monty worker session.

        Variables persist across calls within the same Sandbox instance.
        """
        # The deadline and its stopper read the time from this loop.
        self._loop = asyncio.get_running_loop()
        self._deadline = self._loop.time() + self._config.sandbox.code_timeout
        self._refused = self._stopped = False
        search_calls_before = self._search_calls
        session, vfs = await self._ensure_initialized()
        external_fns = self._build_external_functions()

        out = CappedOutput(self._config.sandbox.max_output_chars)
        pid = session.worker_pid
        stopper = (
            asyncio.create_task(self._stop_after_deadline(pid))
            if pid is not None
            else None
        )

        try:
            output = await session.feed_run(
                code,
                external_lookup=external_fns,
                print_callback=out.write,
                cwd="/documents",
                os=vfs,
            )
        except (pydantic_monty.MontyError, RuntimeError) as e:
            stderr = (
                f"{self._time_limit()}. The program ran past the deadline and its "
                "grace period, so it was stopped."
                if self._stopped
                else str(e)
            )
            # A crash kills the worker, a protocol error leaves it out of step,
            # and Monty's time limit leaves its heap undefined. All three poison
            # the session. Bad user code does not.
            if isinstance(
                e, pydantic_monty.MontyCrashedError | RuntimeError
            ) or self._hit_time_limit(e):
                await self._discard_session()
                stderr = (
                    f"{stderr}\n\nThe interpreter restarted. Variables from "
                    "earlier calls are gone."
                )
            return SandboxResult(
                stdout=out.text(),
                stderr=stderr,
                success=False,
                search_calls=self._search_calls - search_calls_before,
            )

        finally:
            if stopper is not None:  # pragma: no branch - pool workers report a pid
                stopper.cancel()

        if output is not None:
            out.write("stdout", str(output))
        if self._refused:
            return SandboxResult(
                stdout=out.text(),
                stderr=f"{self._time_limit()}. The program caught the refused "
                "read, so its output is incomplete.",
                success=False,
                search_calls=self._search_calls - search_calls_before,
            )
        return SandboxResult(
            stdout=out.text(),
            stderr="",
            success=True,
            search_calls=self._search_calls - search_calls_before,
        )
