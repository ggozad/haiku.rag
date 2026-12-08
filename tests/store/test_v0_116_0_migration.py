from lancedb.index import BTree

from haiku.rag.store.engine import Store
from haiku.rag.store.models import DocumentItem
from haiku.rag.store.repositories.document_item import DocumentItemRepository
from haiku.rag.store.upgrades.v0_116_0 import _apply_drop_item_value_indexes


async def _indexes(table) -> dict[str, str]:
    return {index.name: index.index_type for index in await table.list_indices()}


async def test_drops_the_position_and_self_ref_indexes_and_keeps_the_rest(
    temp_db_path,
):
    """The run drops the two indexes whatever their names, keeps every other
    index and the rows. A rerun writes no version."""
    async with Store(temp_db_path, create=True, skip_migration_check=True) as store:
        repo = DocumentItemRepository(store)
        await repo.create_items(
            "doc-1", [DocumentItem(document_id="doc-1", position=0, self_ref="#/a")]
        )
        table = store.document_items_table
        await table.create_index("position", config=BTree(), name="position_idx")
        await table.create_index("self_ref", config=BTree(), name="refs")
        await table.create_index("text", config=BTree(), name="operator_text")

        await _apply_drop_item_value_indexes(store)

        assert await _indexes(table) == {
            "document_id_idx": "BTree",
            "label_idx": "Bitmap",
            "operator_text": "BTree",
        }
        assert await repo.get_item_count("doc-1") == 1

        version = await table.version()
        await _apply_drop_item_value_indexes(store)
        assert await table.version() == version
