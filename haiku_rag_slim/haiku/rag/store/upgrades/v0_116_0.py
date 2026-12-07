import logging

from haiku.rag.store.engine import Store
from haiku.rag.store.upgrades import Upgrade

logger = logging.getLogger(__name__)


async def _apply_drop_item_value_indexes(store: Store) -> None:
    """Drop the `position` and `self_ref` indexes of `document_items`.

    Rewrites no rows. The next vacuum removes the index files.
    """
    table = store.document_items_table
    for index in await table.list_indices():
        if index.columns in (["position"], ["self_ref"]):
            await table.drop_index(index.name)
            logger.info(f"Dropped document_items index {index.name}")


upgrade_drop_item_value_indexes = Upgrade(
    version="0.116.0",
    apply=_apply_drop_item_value_indexes,
    description="Drop the document_items.position and document_items.self_ref indexes",
)
