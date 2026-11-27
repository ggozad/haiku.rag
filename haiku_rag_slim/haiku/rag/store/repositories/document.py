import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import overload
from uuid import uuid4

import lancedb
import pyarrow as pa

from haiku.rag.store.compression import decompress_json
from haiku.rag.store.engine import Store
from haiku.rag.store.models.document import Document
from haiku.rag.store.schema import (
    DocumentMetaRecord,
    DocumentRecord,
    ensure_indexes,
    get_document_items_arrow_schema,
    get_documents_arrow_schema,
    query_to_pydantic,
    write_source_schema,
)
from haiku.rag.utils.sql import build_document_id_filter, escape_sql_string

# Original bytes per `documents` write when many documents carry originals.
ORIGINALS_WRITE_BYTES = 64 << 20

# Ids per `id IN (...)` content lookup. Keeps the filter string bounded on an
# unpaginated listing of a large database.
_CONTENT_BATCH = 512


def _is_recording(docling_document: bytes | None) -> bool:
    """Whether a stored structure was converted from audio or video."""
    if docling_document is None:
        return False
    origin = json.loads(decompress_json(docling_document)).get("origin") or {}
    return (origin.get("mimetype") or "").startswith(("audio/", "video/"))


@dataclass(frozen=True)
class StoredOriginal:
    """An original at one table version: its size, its SHA-256, the subtitles
    read beside it and its bytes."""

    size: int
    sha256: str
    subtitles: str | None
    _table: lancedb.AsyncTable
    _row_id: int

    async def read(self, offset: int, length: int) -> bytes:
        """`length` bytes from `offset`, which must lie within the original."""
        [data] = (
            await self._table.fetch_blob_ranges(
                "original", [(self._row_id, offset, length)]
            )
        ).to_pylist()
        return data


@dataclass(frozen=True)
class StoredRecording:
    """A recording's stored original, with the suffix naming its format."""

    original: StoredOriginal
    suffix: str
    video: bool


class DocumentRepository:
    """Repository for Document operations.

    A document is stored across two tables with a strict invariant: every
    `documents` row (id, content, docling blobs — write-once) has exactly one
    matching `document_meta` row (uri, title, metadata, timestamps — mutable),
    keyed by `document_id`. The mutable attributes never live in `documents`,
    so metadata/title/source_revision updates (`update_meta`) rewrite only the
    small meta row and never the multi-MB docling blob.

    To preserve the invariant: `create` writes meta then documents and deletes
    the meta row if the documents write fails; `update_meta` updates matched
    rows only (no insert — an insert on a missing id would create a ghost
    surfaced by `list_all`/`count`); `delete` removes both rows.
    """

    def __init__(self, store: Store) -> None:
        self.store = store
        self._chunk_repository = None
        self._document_item_repository = None

    @property
    def chunk_repository(self):
        """Lazy-load ChunkRepository when needed."""
        if self._chunk_repository is None:
            from haiku.rag.store.repositories.chunk import ChunkRepository

            self._chunk_repository = ChunkRepository(self.store)
        return self._chunk_repository

    @property
    def document_item_repository(self):
        """Lazy-load DocumentItemRepository when needed."""
        if self._document_item_repository is None:
            from haiku.rag.store.repositories.document_item import (
                DocumentItemRepository,
            )

            self._document_item_repository = DocumentItemRepository(self.store)
        return self._document_item_repository

    def _merge_to_document(
        self, doc: DocumentRecord, meta: DocumentMetaRecord | None
    ) -> Document:
        """Merge a `documents` record (content+blobs) with its `document_meta`
        record (uri/title/metadata/timestamps) into a Document."""
        created = meta.created_at if meta else ""
        updated = meta.updated_at if meta else ""
        return Document(
            id=doc.id,
            content=doc.content,
            uri=meta.uri if meta else None,
            title=meta.title if meta else None,
            metadata=json.loads(meta.metadata) if meta else {},
            docling_document=doc.docling_document,
            docling_version=doc.docling_version,
            original=doc.original,
            original_sha256=doc.original_sha256,
            original_subtitles=doc.original_subtitles,
            created_at=datetime.fromisoformat(created)
            if created
            else datetime.now(UTC),
            updated_at=datetime.fromisoformat(updated)
            if updated
            else datetime.now(UTC),
        )

    def _to_documents_record(self, entity: Document, doc_id: str) -> DocumentRecord:
        return DocumentRecord(
            id=doc_id,
            content=entity.content,
            docling_document=entity.docling_document,
            docling_version=entity.docling_version,
            original=entity.original,
            original_sha256=entity.original_sha256,
            original_subtitles=entity.original_subtitles,
        )

    def _to_meta_record(
        self,
        entity: Document,
        doc_id: str,
        created_at: str,
        updated_at: str,
    ) -> DocumentMetaRecord:
        return DocumentMetaRecord(
            id=doc_id,
            uri=entity.uri,
            title=entity.title,
            metadata=json.dumps(entity.metadata),
            created_at=created_at,
            updated_at=updated_at,
        )

    async def _meta_by_id(self, doc_id: str) -> DocumentMetaRecord | None:
        safe_id = escape_sql_string(doc_id)
        results = await query_to_pydantic(
            self.store.document_meta_table.query().where(f"id = '{safe_id}'").limit(1),
            DocumentMetaRecord,
        )
        return results[0] if results else None

    @overload
    async def create(self, entity: Document) -> Document: ...

    @overload
    async def create(self, entity: list[Document]) -> list[Document]: ...

    async def create(
        self, entity: Document | list[Document]
    ) -> Document | list[Document]:
        """Create one or more documents in the database.

        A list is written in a single table version regardless of length.
        """
        self.store._assert_writable()

        # document_meta is written before documents so the documents row write
        # is the commit point: time-travel to any documents version always sees
        # the matching (earlier-written) document_meta row. If the documents
        # write then fails, delete just the rows we added (not a table-version
        # restore, which would clobber a concurrent writer's meta write) so a
        # failed create can't leave a ghost row that list_all/count (which read
        # document_meta) would surface.
        if isinstance(entity, Document):
            doc_id = str(uuid4())
            now = datetime.now(UTC).isoformat()
            await self.store.document_meta_table.add(
                [self._to_meta_record(entity, doc_id, now, now)]
            )
            try:
                await self.store.documents_table.add(
                    [self._to_documents_record(entity, doc_id)]
                )
            except Exception:
                safe_id = escape_sql_string(doc_id)
                await self.store.document_meta_table.delete(f"id = '{safe_id}'")
                raise
            entity.id = doc_id
            entity.created_at = datetime.fromisoformat(now)
            entity.updated_at = datetime.fromisoformat(now)
            return entity

        documents = entity
        if not documents:
            return []

        now = datetime.now(UTC).isoformat()
        created_at = datetime.fromisoformat(now)
        doc_records = []
        meta_records = []
        doc_ids = []
        for document in documents:
            doc_id = str(uuid4())
            doc_ids.append(doc_id)
            doc_records.append(self._to_documents_record(document, doc_id))
            meta_records.append(self._to_meta_record(document, doc_id, now, now))
            document.id = doc_id
            document.created_at = created_at
            document.updated_at = created_at

        await self.store.document_meta_table.add(meta_records)
        try:
            await self.store.documents_table.add(doc_records)
        except Exception:
            ids = ", ".join(f"'{escape_sql_string(d)}'" for d in doc_ids)
            await self.store.document_meta_table.delete(f"id IN ({ids})")
            raise
        return documents

    _LIGHT_COLUMNS = ["id", "content"]
    _BLOB_COLUMNS = [
        "id",
        "content",
        "docling_document",
        "docling_version",
    ]
    _ORIGINAL_COLUMNS = ["original", "original_sha256", "original_subtitles"]

    async def _record_by_id(
        self, doc_id: str, include_blobs: bool
    ) -> DocumentRecord | None:
        safe_id = escape_sql_string(doc_id)
        query = (
            self.store.documents_table.query()
            .where(f"id = '{safe_id}'")
            .limit(1)
            .select(self._BLOB_COLUMNS if include_blobs else self._LIGHT_COLUMNS)
        )
        results = await query_to_pydantic(query, DocumentRecord)
        return results[0] if results else None

    async def get_by_id(
        self, entity_id: str, include_blobs: bool = False
    ) -> Document | None:
        """Get a document by its ID. `include_blobs` adds the docling blobs,
        never the original."""
        record = await self._record_by_id(entity_id, include_blobs)
        if record is None:
            return None

        meta = await self._meta_by_id(entity_id)
        return self._merge_to_document(record, meta)

    async def get_content(self, entity_id: str) -> str | None:
        """Get only the text content of a document (skips docling blobs)."""
        safe_id = escape_sql_string(entity_id)
        results = await (
            self.store.documents_table.query()
            .select(["content"])
            .where(f"id = '{safe_id}'")
            .limit(1)
            .to_list()
        )
        if not results:
            return None
        return results[0]["content"]

    _DOCLING_COLUMNS = ["id", "docling_document", "docling_version"]

    async def get_docling_data(
        self, entity_id: str, with_original: bool = False
    ) -> Document | None:
        """Get a document with only docling data loaded (skips content blob).

        `with_original` adds the original and its SHA-256 from the same row version.
        """
        if with_original:
            read = await self._with_original(
                entity_id, [*self._DOCLING_COLUMNS, "original_sha256"]
            )
            if read is None:
                return None
            row, original = read
        else:
            safe_id = escape_sql_string(entity_id)
            results = await (
                self.store.documents_table.query()
                .select(self._DOCLING_COLUMNS)
                .where(f"id = '{safe_id}'")
                .limit(1)
                .to_list()
            )
            if not results:
                return None
            row, original = results[0], None

        return Document(
            id=row["id"],
            content="",
            docling_document=row.get("docling_document"),
            docling_version=row.get("docling_version"),
            original=original,
            original_sha256=row.get("original_sha256"),
        )

    async def get_original(self, entity_id: str) -> bytes | None:
        """The file the document's structure was converted from, if stored."""
        read = await self._with_original(entity_id, ["id"])
        return read[1] if read else None

    async def get_original_and_sha256(self, entity_id: str) -> tuple[bytes, str] | None:
        """The stored original and its SHA-256, from the same row version."""
        read = await self._with_original(entity_id, ["original_sha256"])
        if read is None:
            return None
        row, original = read
        if original is None or row["original_sha256"] is None:
            return None
        return original, row["original_sha256"]

    async def original_digest(
        self, entity_id: str
    ) -> tuple[str, int, bool, str | None] | None:
        """The stored original's SHA-256, size, whether it is a recording's, and
        its subtitles, without its bytes."""
        safe_id = escape_sql_string(entity_id)
        rows = await (
            self.store.documents_table.query()
            .select(
                [
                    "original",
                    "original_sha256",
                    "original_subtitles",
                    "docling_document",
                ]
            )
            .where(f"id = '{safe_id}' AND original_sha256 IS NOT NULL")
            .limit(1)
            .to_list()
        )
        if not rows:
            return None
        row = rows[0]
        return (
            row["original_sha256"],
            row["original"]["size"],
            _is_recording(row["docling_document"]),
            row["original_subtitles"],
        )

    async def open_original(self, entity_id: str) -> StoredOriginal | None:
        """The stored original, read by byte range at the version it was opened."""
        found = await self._pinned_row(
            entity_id, ["original", "original_sha256", "original_subtitles"]
        )
        if found is None:
            return None
        table, row = found
        if row["original"] is None or row["original_sha256"] is None:
            return None
        return StoredOriginal(
            row["original"]["size"],
            row["original_sha256"],
            row["original_subtitles"],
            table,
            row["_rowid"],
        )

    async def open_recording(self, entity_id: str) -> StoredRecording | None:
        """The stored file of a recording, read by byte range at one version,
        when its structure names it."""
        from pathlib import PurePosixPath

        from haiku.rag.converters.base import is_recording
        from haiku.rag.store.models.recording import names_file

        found = await self._pinned_row(
            entity_id,
            ["original", "original_sha256", "original_subtitles", "docling_document"],
        )
        if found is None:
            return None
        table, row = found
        if row["original"] is None or row["original_sha256"] is None:
            return None
        structure = Document(
            content="", docling_document=row["docling_document"]
        ).get_docling_document()
        if not is_recording(structure):
            return None
        assert structure is not None and structure.origin is not None
        if not names_file(structure, row["original_sha256"]):
            return None
        original = StoredOriginal(
            row["original"]["size"],
            row["original_sha256"],
            row["original_subtitles"],
            table,
            row["_rowid"],
        )
        return StoredRecording(
            original,
            PurePosixPath(structure.origin.filename).suffix.lower(),
            structure.origin.mimetype.startswith("video/"),
        )

    async def _with_original(
        self, entity_id: str, columns: list[str]
    ) -> tuple[dict, bytes | None] | None:
        """`columns` of the document's row and its original, read at one version.
        A recording's original is read by range only, so it comes back None."""
        found = await self._pinned_row(
            entity_id, list(dict.fromkeys([*columns, "docling_document"]))
        )
        if found is None:
            return None
        table, row = found
        if _is_recording(row["docling_document"]):
            return row, None
        [original] = (await table.fetch_blobs("original", [row["_rowid"]])).to_pylist()
        return row, original

    async def _pinned_row(
        self, entity_id: str, columns: list[str]
    ) -> tuple[lancedb.AsyncTable, dict] | None:
        """The document's row with its row id, and a handle checked out at the
        version it was read from.

        A query returns a blob's descriptor, so its bytes are fetched by row id,
        on that handle.
        """
        table = await self.store.db.open_table("documents")
        await table.checkout(await self.store.documents_table.version())
        safe_id = escape_sql_string(entity_id)
        rows = await (
            table.query()
            .select(columns)
            .where(f"id = '{safe_id}'")
            .with_row_id()
            .limit(1)
            .to_list()
        )
        return (table, rows[0]) if rows else None

    async def ids_without_original(self, ids: list[str] | None = None) -> set[str]:
        """The documents, of `ids` when given, that have no stored original."""
        predicate = "original_sha256 IS NULL"
        if ids is not None:
            id_filter = build_document_id_filter(ids)
            if id_filter is None:
                return set()
            predicate += f" AND {id_filter}"
        rows = (
            await self.store.documents_table.query()
            .where(predicate)
            .select(["id"])
            .to_list()
        )
        return {row["id"] for row in rows}

    async def store_originals(self, originals: dict[str, bytes]) -> None:
        """Write the original file of each document id, and its SHA-256."""
        self.store._assert_writable()
        if not originals:
            return
        schema = await self.store.documents_table.schema()
        source = pa.Table.from_pylist(
            [
                {
                    "id": i,
                    "original": data,
                    "original_sha256": hashlib.sha256(data).hexdigest(),
                    "original_subtitles": None,
                }
                for i, data in originals.items()
            ],
            schema=write_source_schema(schema, ("id", *self._ORIGINAL_COLUMNS)),
        )
        await (
            self.store.documents_table.merge_insert("id")
            .when_matched_update_all()
            .execute(source)
        )

    async def update_meta(self, entity: Document) -> Document:
        """Update only the mutable attributes (uri/title/metadata/updated_at) in
        `document_meta`. Does NOT touch the `documents` row, so the multi-MB
        docling blob is never rewritten — this is the blob-bloat fix for
        metadata/title/source_revision changes."""
        self.store._assert_writable()
        assert entity.id, "Document ID is required for update"

        now = datetime.now(UTC).isoformat()
        entity.updated_at = datetime.fromisoformat(now)
        created = entity.created_at.isoformat() if entity.created_at else now
        record = self._to_meta_record(entity, entity.id, created, now)
        # Update only — no insert. Every real document has a document_meta row
        # from create()/migration; inserting on no-match would manufacture a
        # ghost row (visible to list_all/count) for an id with no documents row.
        await (
            self.store.document_meta_table.merge_insert("id")
            .when_matched_update_all()
            .execute([record])
        )
        return entity

    async def update_meta_all(self, entities: list[Document]) -> list[Document]:
        """`update_meta` for many documents, in one table version."""
        self.store._assert_writable()
        if not entities:
            return entities

        now = datetime.now(UTC).isoformat()
        records = []
        for entity in entities:
            assert entity.id, "Document ID is required for update"
            entity.updated_at = datetime.fromisoformat(now)
            created = entity.created_at.isoformat() if entity.created_at else now
            records.append(self._to_meta_record(entity, entity.id, created, now))
        await (
            self.store.document_meta_table.merge_insert("id")
            .when_matched_update_all()
            .execute(records)
        )
        return entities

    async def update(
        self, entity: Document, *, with_original: bool = False
    ) -> Document:
        """Update a document's content+blobs (genuine re-conversion) and its
        mutable attributes. Rewrites the `documents` row, so use only when the
        docling content actually changed; for metadata/title-only changes use
        `update_meta`. The stored original is written only `with_original`."""
        self.store._assert_writable()
        assert entity.id, "Document ID is required for update"

        doc_record = self._to_documents_record(entity, entity.id)
        columns = self._BLOB_COLUMNS + (self._ORIGINAL_COLUMNS if with_original else [])
        schema = await self.store.documents_table.schema()
        source = pa.Table.from_pylist(
            [{c: getattr(doc_record, c) for c in columns}],
            schema=write_source_schema(schema, columns),
        )
        # Update-only: a partial source with an insert branch is rejected.
        # The indexed plan sorts the source in lance's query memory pool and
        # fails on a source several times the pool or a row wider than it.
        await (
            self.store.documents_table.merge_insert("id")
            .when_matched_update_all()
            .use_index(False)
            .execute(source)
        )
        await self.update_meta(entity)
        return entity

    async def delete(self, entity_id: str) -> bool:
        """Delete a document by its ID."""
        self.store._assert_writable()

        doc = await self.get_by_id(entity_id)
        if doc is None:
            return False

        # Delete associated chunks and items first
        await self.chunk_repository.delete_by_document_id(entity_id)
        await self.document_item_repository.delete_by_document_id(entity_id)

        # Delete the document row, its mutable attributes
        safe_id = escape_sql_string(entity_id)
        await self.store.documents_table.delete(f"id = '{safe_id}'")
        await self.store.document_meta_table.delete(f"id = '{safe_id}'")
        return True

    async def list_all(
        self,
        limit: int | None = None,
        offset: int | None = None,
        filter: str | None = None,
        include_content: bool = False,
    ) -> list[Document]:
        """List all documents with optional pagination and filtering.

        Listing reads `document_meta` (uri/title/metadata/timestamps); the
        SQL `filter` is evaluated against those columns. When `include_content`
        is set, `content` is projected out of `documents` and merged in. The
        docling blob and the original are left out: an original runs to
        hundreds of MB, so reading whole rows stalls a listing. Load them per
        document with `get_docling_data` / `get_original`.

        Args:
            limit: Maximum number of documents to return.
            offset: Number of documents to skip.
            filter: Optional SQL WHERE clause over document_meta columns.
            include_content: Whether to also load the text content.

        Returns:
            List of Document instances matching the criteria.
        """
        query = self.store.document_meta_table.query()

        if filter is not None:
            query = query.where(filter)
        if offset is not None:
            query = query.offset(offset)
        if limit is not None:
            query = query.limit(limit)

        meta_records = await query_to_pydantic(query, DocumentMetaRecord)

        content_by_id: dict[str, str] = {}
        if include_content:
            for start in range(0, len(meta_records), _CONTENT_BATCH):
                batch = meta_records[start : start + _CONTENT_BATCH]
                ids = ", ".join(f"'{escape_sql_string(m.id)}'" for m in batch)
                rows = await (
                    self.store.documents_table.query()
                    .select(["id", "content"])
                    .where(f"id IN ({ids})")
                    .to_list()
                )
                content_by_id.update((row["id"], row["content"]) for row in rows)

        return [
            self._merge_to_document(
                DocumentRecord(id=m.id, content=content_by_id.get(m.id, "")), m
            )
            for m in meta_records
        ]

    async def count(self, filter: str | None = None) -> int:
        """Count documents with optional filtering (over document_meta columns)."""
        return await self.store.document_meta_table.count_rows(filter=filter)

    async def get_by_uri(
        self, uri: str, include_blobs: bool = False
    ) -> Document | None:
        """Get a document by its URI (resolved via document_meta)."""
        escaped_uri = escape_sql_string(uri)
        meta_results = await query_to_pydantic(
            self.store.document_meta_table.query()
            .where(f"uri = '{escaped_uri}'")
            .limit(1),
            DocumentMetaRecord,
        )

        if not meta_results:
            return None

        meta = meta_results[0]
        record = await self._record_by_id(meta.id, include_blobs)
        if record is None:
            return None

        return self._merge_to_document(record, meta)

    async def delete_all(self) -> None:
        """Delete all documents from the database."""
        self.store._assert_writable()

        # Delete all chunks and items first
        await self.chunk_repository.delete_all()
        await self.store.db.drop_table("document_items")
        self.store.document_items_table = await self.store.db.create_table(
            "document_items", schema=get_document_items_arrow_schema()
        )
        await ensure_indexes(
            self.store.document_items_table,
            "document_items",
            self.store._config.search.fts_language,
        )

        if await self.store.documents_table.count_rows() > 0:
            # Drop and recreate tables to clear all data
            await self.store.db.drop_table("documents")
            self.store.documents_table = await self.store.db.create_table(
                "documents", schema=get_documents_arrow_schema()
            )
            await ensure_indexes(
                self.store.documents_table,
                "documents",
                self.store._config.search.fts_language,
            )
            await self.store.db.drop_table("document_meta")
            self.store.document_meta_table = await self.store.db.create_table(
                "document_meta", schema=DocumentMetaRecord
            )
            await ensure_indexes(
                self.store.document_meta_table,
                "document_meta",
                self.store._config.search.fts_language,
            )
