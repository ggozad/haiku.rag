import asyncio

from haiku.rag.utils.dependencies import raise_missing_extra

try:
    from sentence_transformers import CrossEncoder
except ModuleNotFoundError as e:  # pragma: no cover
    if e.name not in ("torch", "sentence_transformers"):
        raise
    raise_missing_extra(e.name, "cross-encoder", e)

from haiku.rag.reranking.base import RerankerBase, scored_text
from haiku.rag.store.models.chunk import Chunk


class CrossEncoderReranker(RerankerBase):
    """Reranker for any sentence-transformers CrossEncoder model.

    Loads the model in-process. Pass any HuggingFace cross-encoder reranker
    as ``model`` (e.g. ``BAAI/bge-reranker-v2-m3``, ``Qwen/Qwen3-Reranker-0.6B``,
    ``cross-encoder/ms-marco-MiniLM-L-6-v2``).

    ``model_kwargs`` goes to the Transformers loader under ``CrossEncoder``
    verbatim.
    """

    def __init__(self, model: str, model_kwargs: dict | None = None):
        self._model = model
        self._reranker = CrossEncoder(model, model_kwargs=model_kwargs)

    async def _rerank(
        self, query: str, chunks: list[Chunk], top_n: int = 10
    ) -> list[tuple[Chunk, float]]:
        documents = [scored_text(chunk) for chunk in chunks]
        # A float32 sigmoid ties every logit above about 16.6 at 1.0.
        rankings = await asyncio.to_thread(
            lambda: self._reranker.rank(query, documents, top_k=top_n)
        )
        return [(chunks[int(r["corpus_id"])], float(r["score"])) for r in rankings]
