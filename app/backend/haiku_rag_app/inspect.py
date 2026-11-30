import asyncio
import json
import re
from typing import Any

from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from haiku.rag.client import HaikuRAG
from haiku.rag.context import build_toc
from haiku.rag.store.models.chunk import Chunk
from haiku.rag.store.models.document_item import time_range
from haiku.rag.store.schema import REQUIRED_TABLES
from haiku.rag.utils.sql import escape_sql_string, title_or_uri_filter
from haiku_rag_app.images import (
    MAX_IMAGE_BYTES,
    checked_image,
    grounding_response,
    media_type,
    recording_original,
)


async def _reader(request: Request) -> HaikuRAG:
    return await request.state.databases.reader(request.path_params["source"])


def query_int(request: Request, name: str, default: int, most: int) -> int:
    raw = request.query_params.get(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError as error:
        raise HTTPException(400, f"{name} must be a whole number") from error
    if not 0 <= value <= most:
        raise HTTPException(400, f"{name} must be between 0 and {most}")
    return value


def _document_filter(request: Request) -> str | None:
    """The title-or-URI text box and the raw `WHERE` clause, both applied."""
    clauses = [
        clause
        for clause in (
            title_or_uri_filter(request.query_params.get("q", "")),
            (request.query_params.get("filter") or "").strip() or None,
        )
        if clause
    ]
    return " AND ".join(f"({clause})" for clause in clauses) or None


async def _document(owner: HaikuRAG, document_id: str):
    document = await owner.document_repository.get_by_id(document_id)
    if document is None:
        raise HTTPException(404, f"no document {document_id!r}")
    return document


def _chunk_row(chunk: Chunk) -> dict[str, Any]:
    return {
        "id": chunk.id,
        "document_id": chunk.document_id,
        "order": chunk.order,
        "content": chunk.content,
        "metadata": chunk.metadata,
    }


async def list_documents(request: Request) -> JSONResponse:
    owner = await _reader(request)
    limit = query_int(request, "limit", 50, 500)
    offset = query_int(request, "offset", 0, 10**9)
    document_filter = _document_filter(request)
    try:
        documents = await owner.list_documents(limit, offset, document_filter)
        total = await owner.count_documents(document_filter)
    except Exception as error:
        if document_filter is None:
            raise HTTPException(503, str(error)) from error
        raise HTTPException(400, f"the filter failed: {error}") from error
    return JSONResponse(
        {
            "total": total,
            "documents": [
                {
                    "id": doc.id,
                    "title": doc.title,
                    "uri": doc.uri,
                    "source_id": doc.metadata.get("source_id"),
                    "content_type": doc.metadata.get("content_type"),
                    "created_at": doc.created_at.isoformat(),
                    "updated_at": doc.updated_at.isoformat(),
                }
                for doc in documents
            ],
        }
    )


IMMUTABLE = "private, max-age=31536000, immutable"


# Bytes per read of a streamed original.
_CHUNK = 1 << 20


def _requested_sha256(request: Request) -> str:
    sha256 = request.query_params.get("sha256")
    if not sha256:
        raise HTTPException(400, "sha256 is required")
    return sha256


async def _checked_original(request: Request, owner: HaikuRAG) -> bytes:
    """The stored original, checked against the request's `sha256`: 400 without it,
    404 without an original, 409 when it has changed."""
    sha256 = _requested_sha256(request)
    stored = await owner.document_repository.get_original_and_sha256(
        request.path_params["document_id"]
    )
    if stored is None:
        raise HTTPException(404, "the document has no stored original")
    if stored[1] != sha256:
        raise HTTPException(409, "the original has changed")
    return stored[0]


def _byte_range(header: str | None, size: int) -> tuple[int, int] | None:
    """The first and last byte of a single `Range: bytes=` request, or None for
    no range or one not understood, which is answered whole. 416 when the
    range starts past the end."""
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", (header or "").strip())
    if match is None or match.groups() == ("", ""):
        return None
    first, last = match.groups()
    if first:
        start = int(first)
        if last and int(last) < start:
            return None
        end = min(int(last), size - 1) if last else size - 1
    else:
        start, end = max(size - int(last), 0), size - 1
        if not int(last):
            start = size
    if start >= size:
        raise HTTPException(416, headers={"Content-Range": f"bytes */{size}"})
    return start, end


async def get_document(request: Request) -> JSONResponse:
    """The document, and its original's SHA-256 and pages when one is stored."""
    from haiku.rag.utils.images import original_layout

    owner = await _reader(request)
    document = await _document(owner, request.path_params["document_id"])
    assert document.id is not None
    stored = await owner.document_repository.get_original_and_sha256(document.id)
    original, pages = None, []
    if stored is None and (
        recording := await owner.document_repository.open_recording(document.id)
    ):
        original = recording_original(recording)
    if stored is not None:
        layout = await asyncio.to_thread(original_layout, stored[0])
        original = {"sha256": stored[1], "pdf": layout.pdf}
        pages = [
            {"page": n, "width": width, "height": height}
            for n, (width, height) in sorted(layout.sizes.items())
        ]
    return JSONResponse(
        {
            "id": document.id,
            "title": document.title,
            "uri": document.uri,
            "metadata": document.metadata,
            "created_at": document.created_at.isoformat(),
            "updated_at": document.updated_at.isoformat(),
            "original": original,
            "pages": pages,
        }
    )


async def document_original(request: Request) -> Response:
    """The stored original PDF or recording, checked against the request's
    `sha256`, whole or the byte range a `Range` header asks for."""
    sha256 = _requested_sha256(request)
    owner = await _reader(request)
    document_id = request.path_params["document_id"]
    original = await owner.document_repository.open_original(document_id)
    if original is None:
        raise HTTPException(404, "the document has no stored original")
    if original.sha256 != sha256:
        raise HTTPException(409, "the original has changed")
    content_type = "application/pdf"
    # pdfium accepts a PDF header anywhere in the first 1024 bytes.
    if b"%PDF-" not in await original.read(0, min(original.size, 1024)):
        recording = await owner.document_repository.open_recording(document_id)
        if recording is None:
            raise HTTPException(404, "the original is not a PDF or a recording")
        if recording.original.sha256 != sha256:
            raise HTTPException(409, "the original has changed")
        original, content_type = recording.original, media_type(recording)
    headers = {"Cache-Control": IMMUTABLE, "Accept-Ranges": "bytes"}
    span = _byte_range(request.headers.get("range"), original.size)
    start, end = span or (0, original.size - 1)
    if span is not None:
        headers["Content-Range"] = f"bytes {start}-{end}/{original.size}"

    async def chunks():
        for offset in range(start, end + 1, _CHUNK):
            yield await original.read(offset, min(_CHUNK, end + 1 - offset))

    return StreamingResponse(
        chunks(),
        status_code=206 if span else 200,
        media_type=content_type,
        headers={**headers, "Content-Length": str(end - start + 1)},
    )


async def _items_and_index(owner: HaikuRAG, document_id: str):
    """The document's items in reading order, and for each item the chunks
    holding it in document order."""
    await _document(owner, document_id)
    items = await owner.document_item_repository.get_all_items(document_id)
    index = await owner.chunk_repository.get_chunk_ids_by_self_ref_grouped(
        [document_id]
    )
    rows = (
        await owner.store.chunks_table.query()
        .select(["id", "order"])
        .where(f"document_id = '{escape_sql_string(document_id)}'")
        .to_list()
    )
    order = {row["id"]: row["order"] for row in rows}
    chunk_index = {
        ref: sorted(ids, key=lambda chunk_id: order.get(chunk_id, 0))
        for ref, ids in index.get(document_id, {}).items()
    }
    return sorted(items, key=lambda item: item.position), chunk_index


async def document_items(request: Request) -> JSONResponse:
    """The document's items in reading order, each with the chunks holding it.

    A picture is referenced by its `self_ref`; its bytes come from the picture
    route.
    """
    owner = await _reader(request)
    items, chunk_index = await _items_and_index(
        owner, request.path_params["document_id"]
    )
    return JSONResponse(
        {
            "items": [
                {
                    "self_ref": item.self_ref,
                    "label": item.label,
                    "text": item.text,
                    "page_numbers": item.page_numbers,
                    "heading_level": item.heading_level,
                    "chunk_ids": chunk_index.get(item.self_ref, []),
                }
                for item in items
            ]
        }
    )


async def document_outline(request: Request) -> JSONResponse:
    owner = await _reader(request)
    items, chunk_index = await _items_and_index(
        owner, request.path_params["document_id"]
    )
    return JSONResponse({"outline": build_toc(items, chunk_index)})


async def document_chunks(request: Request) -> JSONResponse:
    owner = await _reader(request)
    document_id = request.path_params["document_id"]
    await _document(owner, document_id)
    limit = query_int(request, "limit", 50, 500)
    offset = query_int(request, "offset", 0, 10**9)
    chunks = await owner.chunk_repository.get_by_document_id(
        document_id, limit=limit, offset=offset
    )
    total = await owner.chunk_repository.count_by_document_id(document_id)
    return JSONResponse(
        {"total": total, "chunks": [_chunk_row(chunk) for chunk in chunks]}
    )


async def get_chunk(request: Request) -> JSONResponse:
    owner = await _reader(request)
    chunk = await owner.chunk_repository.get_by_id(request.path_params["chunk_id"])
    if chunk is None:
        raise HTTPException(404, f"no chunk {request.path_params['chunk_id']!r}")
    return JSONResponse(_chunk_row(chunk))


PREFIX = "/api/inspect/{source}"

routes = [
    Route(f"{PREFIX}/documents", list_documents, methods=["GET"]),
    Route(f"{PREFIX}/documents/{{document_id}}", get_document, methods=["GET"]),
    Route(f"{PREFIX}/documents/{{document_id}}/items", document_items, methods=["GET"]),
    Route(
        f"{PREFIX}/documents/{{document_id}}/outline",
        document_outline,
        methods=["GET"],
    ),
    Route(
        f"{PREFIX}/documents/{{document_id}}/chunks",
        document_chunks,
        methods=["GET"],
    ),
    Route(f"{PREFIX}/chunks/{{chunk_id}}", get_chunk, methods=["GET"]),
]


async def _chunk(owner: HaikuRAG, chunk_id: str) -> Chunk:
    chunk = await owner.chunk_repository.get_by_id(chunk_id)
    if chunk is None:
        raise HTTPException(404, f"no chunk {chunk_id!r}")
    return chunk


async def chunk_context(request: Request) -> JSONResponse:
    """The chunk as the agent receives it from a search: expanded to its
    context, with the pictures a search attaches."""
    from haiku.rag.client.search import populate_image_data
    from haiku.rag.store.models.chunk import SearchResult

    source = request.path_params["source"]
    owner = await _reader(request)
    chunk = await _chunk(owner, request.path_params["chunk_id"])
    assert chunk.document_id is not None
    document = await _document(owner, chunk.document_id)
    chunk.document_uri, chunk.document_title = document.uri, document.title
    chunk.document_meta = document.metadata
    result = SearchResult.from_chunk(chunk, score=1.0)
    result.source = source
    await populate_image_data(owner, [result])
    [expanded] = await owner.expand_context([result])
    return JSONResponse(
        {
            "rendering": expanded.format_for_agent(include_document_id=True),
            "pictures": sorted((expanded.image_data or {}).keys()),
            "document_id": chunk.document_id,
        }
    )


def _result_row(result) -> dict[str, Any]:
    return {
        "source": result.source,
        "chunk_id": result.chunk_id,
        "document_id": result.document_id,
        "document_title": result.document_title,
        "document_uri": result.document_uri,
        "score": result.score,
        "page_numbers": result.page_numbers,
        "time_range": result.time_range,
        "headings": result.headings,
        "content": result.content,
    }


async def similar_chunks(request: Request) -> JSONResponse:
    """The chunks a search with this chunk's content returns, itself left out."""
    owner = await _reader(request)
    chunk = await _chunk(owner, request.path_params["chunk_id"])
    limit = query_int(request, "limit", 10, 50)
    results = await owner.search(chunk.content, limit=limit + 1)
    for result in results:
        result.source = request.path_params["source"]
    return JSONResponse(
        {"results": [_result_row(r) for r in results if r.chunk_id != chunk.id][:limit]}
    )


async def _page_chunks(owner: HaikuRAG, document_id: str):
    """For each page an item covers, the chunk-held items on it and the chunks
    holding them, both empty on a page no chunk holds anything of."""
    items, chunk_index = await _items_and_index(owner, document_id)
    pages: dict[int, dict[str, Any]] = {}
    for item in items:
        held_by = chunk_index.get(item.self_ref, [])
        for page in item.page_numbers:
            entry = pages.setdefault(page, {"refs": [], "chunk_ids": []})
            if not held_by:
                continue
            entry["refs"].append(item.self_ref)
            for chunk_id in held_by:
                if chunk_id not in entry["chunk_ids"]:
                    entry["chunk_ids"].append(chunk_id)
    return pages


async def document_pages(request: Request) -> JSONResponse:
    owner = await _reader(request)
    pages = await _page_chunks(owner, request.path_params["document_id"])
    return JSONResponse(
        {
            "pages": [
                {"page": page, "chunk_ids": pages[page]["chunk_ids"]}
                for page in sorted(pages)
            ]
        }
    )


def _page_number(request: Request) -> int:
    try:
        return int(request.path_params["page"])
    except ValueError as error:
        raise HTTPException(400, "the page must be a whole number") from error


async def page_boxes(request: Request) -> JSONResponse:
    """The boxes of every chunk-held item on a page, as `/api/visualize` gives
    them."""
    owner = await _reader(request)
    page = _page_number(request)
    entry = (await _page_chunks(owner, request.path_params["document_id"])).get(
        page, {"refs": [], "chunk_ids": []}
    )
    chunks = [await _chunk(owner, chunk_id) for chunk_id in entry["chunk_ids"]]
    return await grounding_response(owner, chunks, entry["refs"])


async def page_image(request: Request) -> Response:
    """A page of a stored image original as PNG, checked against the request's
    `sha256`. The browser renders a PDF original itself."""
    from io import BytesIO

    from haiku.rag.utils.images import original_layout, render_original_pages

    owner = await _reader(request)
    page = _page_number(request)
    original = await _checked_original(request, owner)
    if (await asyncio.to_thread(original_layout, original)).pdf:
        raise HTTPException(404, "the original is a PDF")
    rendered = await asyncio.to_thread(render_original_pages, original, [page], 1.0)
    if page not in rendered:
        raise HTTPException(404, f"the original has no page {page}")
    buffer = BytesIO()
    rendered[page].image.save(buffer, format="PNG")
    return Response(
        buffer.getvalue(), media_type="image/png", headers={"Cache-Control": IMMUTABLE}
    )


async def document_pictures(request: Request) -> JSONResponse:
    """The document's pictures with caption, description and holding chunk."""
    owner = await _reader(request)
    document_id = request.path_params["document_id"]
    _, chunk_index = await _items_and_index(owner, document_id)
    stored = await owner.document_repository.get_docling_data(document_id)
    doc = stored.get_docling_document() if stored else None
    pictures = (
        [
            {
                "self_ref": item.self_ref,
                "caption": item.caption_text(doc) or None,
                "description": item.meta.description.text
                if item.meta and item.meta.description
                else None,
                "page_numbers": sorted({p.page_no for p in item.prov}),
                "time_range": time_range([item]),
                "chunk_id": next(iter(chunk_index.get(item.self_ref, [])), None),
            }
            for item in doc.pictures
        ]
        if doc
        else []
    )
    return JSONResponse({"pictures": pictures})


# One base64 image at its limit, and room for the rest of the query.
MAX_SEARCH_BODY = (MAX_IMAGE_BYTES + 2) // 3 * 4 + 64 * 1024


async def search(request: Request) -> JSONResponse:
    """A search across the databases, by text or by image, with the agent's
    rendering of the expanded results."""
    raw = bytearray()
    async for part in request.stream():
        raw += part
        if len(raw) > MAX_SEARCH_BODY:
            raise HTTPException(413, f"a search body exceeds {MAX_SEARCH_BODY} bytes")
    try:
        body = json.loads(raw)
    except ValueError as error:
        raise HTTPException(400, "the body must be JSON") from error
    if not isinstance(body, dict):
        raise HTTPException(400, "the body must be a JSON object")
    databases = request.state.databases
    client = await databases.covering()
    limit = body.get("limit", 10)
    if not isinstance(limit, int) or not 1 <= limit <= 50:
        raise HTTPException(400, "limit must be between 1 and 50")
    search_type = body.get("search_type", "hybrid")
    if search_type not in ("hybrid", "vector", "fts"):
        raise HTTPException(400, "search_type is hybrid, vector or fts")
    sources = body.get("sources")
    if sources is not None and not (
        isinstance(sources, list) and all(isinstance(s, str) for s in sources)
    ):
        raise HTTPException(400, "sources must be a list of database names")
    query: str | bytes
    if body.get("image"):
        if not client.embedder.supports_images:
            raise HTTPException(400, "the embedder does not embed images")
        query = await asyncio.to_thread(checked_image, body["image"])
    elif isinstance(body.get("query"), str) and body["query"].strip():
        query = body["query"].strip()
    else:
        raise HTTPException(400, "give a query or an image")
    try:
        results = await client.search(
            query,
            limit=limit,
            search_type=search_type,
            filter=body.get("filter") or None,
            sources=sources,
        )
        expanded = await client.expand_context(results)
    except Exception as error:
        raise HTTPException(400, f"the search failed: {error}") from error
    multiple = databases.scope.covers_multiple
    return JSONResponse(
        {
            "results": [_result_row(r) for r in results],
            "rendering": "\n\n".join(
                r.format_for_agent(rank, len(expanded), include_collection=multiple)
                for rank, r in enumerate(expanded, start=1)
            ),
        }
    )


async def database_info(request: Request) -> JSONResponse:
    """What `haiku-rag info` reports, read without opening a store, and the
    tags and version history when the database opens."""
    from haiku.rag.store.info import gather_database_info

    name = request.path_params["source"]
    databases = request.state.databases
    ref = next((r for r in databases.scope.databases if r.name == name), None)
    if ref is None:
        raise HTTPException(404, f"unknown database {name!r}")
    info = await gather_database_info(ref.location, databases.config, tag=ref.tag)
    body: dict[str, Any] = {"info": info.model_dump(mode="json"), "tags": None}
    try:
        owner = await databases.reader(name)
        tags = await owner.store.list_tags()
        history = {}
        for table in REQUIRED_TABLES:
            versions = await owner.store.list_table_versions(table)
            history[table] = [
                {
                    "version": v["version"],
                    "timestamp": v["timestamp"].astimezone().isoformat(),
                    "tags": sorted(
                        tag
                        for tag, t in tags.items()
                        if t.tables.get(table) == v["version"]
                    ),
                }
                for v in sorted(versions, key=lambda v: v["version"], reverse=True)[:20]
            ]
        body["tags"] = {
            tag: {
                "complete": t.complete,
                "tables": t.tables,
                "missing_tables": t.missing_tables,
            }
            for tag, t in tags.items()
        }
        body["history"] = history
    except Exception as error:
        detail = error.detail if isinstance(error, HTTPException) else str(error)
        body["unavailable"] = detail
    return JSONResponse(body)


routes += [
    Route(f"{PREFIX}/chunks/{{chunk_id}}/context", chunk_context, methods=["GET"]),
    Route(f"{PREFIX}/chunks/{{chunk_id}}/similar", similar_chunks, methods=["GET"]),
    Route(f"{PREFIX}/documents/{{document_id}}/pages", document_pages, methods=["GET"]),
    Route(
        f"{PREFIX}/documents/{{document_id}}/pictures",
        document_pictures,
        methods=["GET"],
    ),
    Route(
        f"{PREFIX}/documents/{{document_id}}/pages/{{page}}",
        page_image,
        methods=["GET"],
    ),
    Route(
        f"{PREFIX}/documents/{{document_id}}/pages/{{page}}/boxes",
        page_boxes,
        methods=["GET"],
    ),
    Route(
        f"{PREFIX}/documents/{{document_id}}/original",
        document_original,
        methods=["GET"],
    ),
    Route(f"{PREFIX}/info", database_info, methods=["GET"]),
    Route("/api/search", search, methods=["POST"]),
]
