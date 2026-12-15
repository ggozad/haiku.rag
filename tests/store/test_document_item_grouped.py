import re

import lancedb
import pytest
from lancedb.query import AsyncStandardQuery

from haiku.rag.store.engine import Store
from haiku.rag.store.models import DocumentItem
from haiku.rag.store.repositories.document_item import DocumentItemRepository


async def _seed(repo: DocumentItemRepository, document_id: str) -> None:
    """A picture at position 0 with its caption at position 1, the docling
    layout. Every document uses the same self_refs."""
    await repo.create_items(
        document_id,
        [
            DocumentItem(
                document_id=document_id,
                position=0,
                self_ref="#/pictures/0",
                label="picture",
                text=f"caption text {document_id}",
                picture_data=f"bytes-{document_id}".encode(),
            ),
            DocumentItem(
                document_id=document_id,
                position=1,
                self_ref="#/texts/1",
                label="caption",
                text=f"figure 1 {document_id}",
            ),
        ],
    )


@pytest.fixture
def item_queries(monkeypatch):
    tally = {"n": 0}
    query = lancedb.AsyncTable.query

    def counted(self):
        if self.name == "document_items":
            tally["n"] += 1
        return query(self)

    monkeypatch.setattr(lancedb.AsyncTable, "query", counted)
    return tally


async def test_pictures_grouped_keeps_documents_apart(temp_db_path, item_queries):
    async with Store(temp_db_path, create=True) as store:
        repo = DocumentItemRepository(store)
        await _seed(repo, "doc-a")
        await _seed(repo, "doc-b")

        item_queries["n"] = 0
        blobs, texts = await repo.get_pictures_grouped(
            {"doc-a": ["#/pictures/0"], "doc-b": ["#/pictures/0"]}, with_text=True
        )

        assert item_queries["n"] == 1
        assert blobs == {
            "doc-a": {"#/pictures/0": b"bytes-doc-a"},
            "doc-b": {"#/pictures/0": b"bytes-doc-b"},
        }
        assert texts == {
            "doc-a": {"#/pictures/0": "caption text doc-a"},
            "doc-b": {"#/pictures/0": "caption text doc-b"},
        }


async def test_pictures_grouped_fetches_only_requested_documents(temp_db_path):
    async with Store(temp_db_path, create=True) as store:
        repo = DocumentItemRepository(store)
        await _seed(repo, "doc-a")
        await _seed(repo, "doc-b")

        blobs, _ = await repo.get_pictures_grouped({"doc-a": ["#/pictures/0"]})

        assert blobs == {"doc-a": {"#/pictures/0": b"bytes-doc-a"}}


async def test_caption_picture_refs_grouped_uses_two_queries(
    temp_db_path, item_queries
):
    """The stages are dependent: the caption's position is what finds its
    picture, so this is two queries however many documents are asked for."""
    async with Store(temp_db_path, create=True) as store:
        repo = DocumentItemRepository(store)
        for document_id in ("doc-a", "doc-b", "doc-c"):
            await _seed(repo, document_id)

        item_queries["n"] = 0
        got = await repo.get_caption_picture_refs_grouped(
            {did: ["#/texts/1"] for did in ("doc-a", "doc-b", "doc-c")}
        )

        assert item_queries["n"] == 2
        for document_id in ("doc-a", "doc-b", "doc-c"):
            assert got[document_id] == {"#/texts/1": "#/pictures/0"}


async def test_grouped_calls_with_nothing_asked_for_do_not_query(
    temp_db_path, item_queries
):
    async with Store(temp_db_path, create=True) as store:
        repo = DocumentItemRepository(store)

        item_queries["n"] = 0
        assert await repo.get_pictures_grouped({}) == ({}, {})
        assert await repo.get_pictures_grouped({"doc-a": []}) == ({}, {})
        assert await repo.get_caption_picture_refs_grouped({}) == {}

        assert item_queries["n"] == 0


async def test_caption_picture_refs_grouped_ignores_non_picture_predecessors(
    temp_db_path,
):
    """A caption maps to a picture only. A table's caption, and an ordinary text
    reference, map to nothing."""
    async with Store(temp_db_path, create=True) as store:
        repo = DocumentItemRepository(store)
        await repo.create_items(
            "doc-1",
            [
                DocumentItem(
                    document_id="doc-1",
                    position=0,
                    self_ref="#/tables/0",
                    label="table",
                    text="a table",
                ),
                DocumentItem(
                    document_id="doc-1",
                    position=1,
                    self_ref="#/texts/table-caption",
                    label="caption",
                    text="Table 1",
                ),
                DocumentItem(
                    document_id="doc-1",
                    position=2,
                    self_ref="#/texts/plain",
                    label="text",
                    text="ordinary prose",
                ),
            ],
        )

        got = await repo.get_caption_picture_refs_grouped(
            {"doc-1": ["#/texts/table-caption", "#/texts/plain"]}
        )

        assert got == {}


async def test_caption_picture_refs_grouped_skips_a_caption_without_a_ref(
    temp_db_path,
):
    async with Store(temp_db_path, create=True) as store:
        repo = DocumentItemRepository(store)
        await repo.create_items(
            "doc-1",
            [
                DocumentItem(
                    document_id="doc-1",
                    position=0,
                    self_ref="#/pictures/0",
                    label="picture",
                ),
                DocumentItem(
                    document_id="doc-1", position=1, self_ref="", label="caption"
                ),
            ],
        )

        assert await repo.get_caption_picture_refs_grouped({"doc-1": [""]}) == {}


async def test_pictures_grouped_omits_text_unless_asked(temp_db_path, item_queries):
    """Text is dead weight for a caller that only scores pixels."""
    async with Store(temp_db_path, create=True) as store:
        repo = DocumentItemRepository(store)
        await _seed(repo, "doc-a")

        item_queries["n"] = 0
        blobs, texts = await repo.get_pictures_grouped({"doc-a": ["#/pictures/0"]})

        assert item_queries["n"] == 1
        assert blobs == {"doc-a": {"#/pictures/0": b"bytes-doc-a"}}
        assert texts == {}


async def test_grouped_reads_select_rows_through_the_document_index(
    temp_db_path, monkeypatch
):
    """Every grouped read returns only the rows asked of each document, through
    the `document_id` index and beside it only the `label` index."""
    predicates: list[str] = []
    where = AsyncStandardQuery.where

    def recorded(self, predicate):
        predicates.append(predicate)
        return where(self, predicate)

    async with Store(temp_db_path, create=True) as store:
        repo = DocumentItemRepository(store)
        for document_id in ("doc-a", "doc-b"):
            await repo.create_items(
                document_id,
                [
                    DocumentItem(
                        document_id=document_id,
                        position=2 * figure,
                        self_ref=f"#/pictures/{figure}",
                        label="picture",
                        picture_data=f"{document_id}-{figure}".encode(),
                    )
                    for figure in (0, 1)
                ]
                + [
                    DocumentItem(
                        document_id=document_id,
                        position=2 * figure + 1,
                        self_ref=f"#/texts/{figure}",
                        label="caption",
                    )
                    for figure in (0, 1)
                ],
            )
        await store.rebuild_indexes()
        monkeypatch.setattr(AsyncStandardQuery, "where", recorded)

        captions = {"doc-a": ["#/texts/0"], "doc-b": ["#/texts/1"]}
        in_ranges = await repo.get_items_in_ranges({"doc-a": (0, 1), "doc-b": (2, 3)})
        assert {
            d: [(i.position, i.self_ref) for i in items]
            for d, items in in_ranges.items()
        } == {
            "doc-a": [(0, "#/pictures/0"), (1, "#/texts/0")],
            "doc-b": [(2, "#/pictures/1"), (3, "#/texts/1")],
        }
        assert await repo.resolve_refs_grouped(captions) == {
            "doc-a": {"#/texts/0": 1},
            "doc-b": {"#/texts/1": 3},
        }
        blobs, _ = await repo.get_pictures_grouped(
            {"doc-a": ["#/pictures/0"], "doc-b": ["#/pictures/1"]}
        )
        assert blobs == {
            "doc-a": {"#/pictures/0": b"doc-a-0"},
            "doc-b": {"#/pictures/1": b"doc-b-1"},
        }
        assert await repo.get_caption_picture_refs_grouped(captions) == {
            "doc-a": {"#/texts/0": "#/pictures/0"},
            "doc-b": {"#/texts/1": "#/pictures/1"},
        }

        assert len(predicates) == 5
        for predicate in tuple(predicates):
            plan = await (
                store.document_items_table.query().where(predicate).explain_plan(True)
            )
            lookup = re.search(r"ScalarIndexQuery: query=(.*)", plan)
            assert lookup, plan
            used = set(re.findall(r"@(\w+)_idx", lookup.group(1)))
            assert "document_id" in used
            assert used <= {"document_id", "label"}
