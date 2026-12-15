import hashlib
from pathlib import Path

import pytest
from docling_core.types.doc import ContentLayer, ImageRef, TrackSource
from docling_core.types.doc.document import DoclingDocument, DocumentOrigin
from docling_core.types.doc.labels import DocItemLabel
from PIL import Image

from haiku.rag.client import HaikuRAG
from haiku.rag.store.models import Chunk

VIDEO = (Path(__file__).parents[3] / "tests" / "data" / "speech.mp4").read_bytes()
SHA256 = hashlib.sha256(VIDEO).hexdigest()
RECORDING = {"type": "video/mp4", "video": True}


def _recording() -> DoclingDocument:
    """Speech from 0 to 4 s and 4 to 4.5 s, and a frame at 2 s."""
    doc = DoclingDocument(
        name="talk",
        origin=DocumentOrigin(
            mimetype="video/mp4",
            binary_hash=int(SHA256, 16) & (2**64 - 1),
            filename="talk.mp4",
        ),
    )
    doc.add_text(
        label=DocItemLabel.TEXT,
        text="Hello there.",
        content_layer=ContentLayer.BODY,
        source=TrackSource(start_time=0.0, end_time=4.0),
    )
    doc.add_text(
        label=DocItemLabel.TEXT,
        text="Yes.",
        content_layer=ContentLayer.BODY,
        source=TrackSource(start_time=4.0, end_time=4.5),
    )
    doc.add_picture(
        image=ImageRef.from_pil(Image.new("RGB", (16, 16), "red"), dpi=72),
        content_layer=ContentLayer.BODY,
        source=TrackSource(start_time=2.0, end_time=2.001),
    )
    return doc


CHUNKS = {
    "speech": (["#/texts/0"], [0.0, 4.0]),
    "short": (["#/texts/1"], [4.0, 4.5]),
    "frame": (["#/pictures/0"], [2.0, 2.001]),
    "untimed": (["#/texts/0"], None),
}


@pytest.fixture
async def recorded(seeded):
    config, ids = seeded
    dim = config.embeddings.model.vector_dim
    async with HaikuRAG(config=config, sources=["alpha"]) as rag:
        document = await rag.import_document(
            _recording(),
            [
                Chunk(
                    content=name,
                    embedding=[0.1] * dim,
                    order=order,
                    metadata={"doc_item_refs": refs}
                    | ({"time_range": times} if times else {}),
                )
                for order, (name, (refs, times)) in enumerate(CHUNKS.items())
            ],
            uri="test://alpha/talk",
            original=VIDEO,
        )
        assert document.id is not None
        chunks = await rag.chunk_repository.get_by_document_id(document.id)
    return document.id, {c.content: c.id for c in chunks}, ids


def _original(document_id: str) -> str:
    return f"/api/inspect/alpha/documents/{document_id}/original"


async def test_a_recording_is_served_whole_under_its_media_type(client, recorded):
    document_id, _, _ = recorded

    response = await client.get(_original(document_id), params={"sha256": SHA256})

    assert response.status_code == 200
    assert response.headers["content-type"] == "video/mp4"
    assert response.headers["accept-ranges"] == "bytes"
    assert response.content == VIDEO


async def test_a_recording_is_served_by_range(client, recorded):
    document_id, _, _ = recorded

    response = await client.get(
        _original(document_id),
        params={"sha256": SHA256},
        headers={"Range": "bytes=100-199"},
    )

    assert response.status_code == 206
    assert response.headers["content-range"] == f"bytes 100-199/{len(VIDEO)}"
    assert response.content == VIDEO[100:200]


async def test_a_changed_recording_answers_409(client, recorded):
    document_id, _, _ = recorded

    response = await client.get(_original(document_id), params={"sha256": "0" * 64})

    assert response.status_code == 409


async def test_a_recording_replaced_after_its_hash_was_checked_answers_409(
    client, recorded, monkeypatch
):
    from dataclasses import replace

    from haiku.rag.store.repositories.document import DocumentRepository

    document_id, _, _ = recorded
    open_recording = DocumentRepository.open_recording

    async def replaced(self, entity_id):
        recording = await open_recording(self, entity_id)
        assert recording is not None
        return replace(recording, original=replace(recording.original, sha256="0" * 64))

    monkeypatch.setattr(DocumentRepository, "open_recording", replaced)

    response = await client.get(_original(document_id), params={"sha256": SHA256})

    assert response.status_code == 409


async def test_a_recording_document_describes_its_recording(client, recorded):
    document_id, _, _ = recorded

    body = (await client.get(f"/api/inspect/alpha/documents/{document_id}")).json()

    assert body["original"] == {"sha256": SHA256, "pdf": False, "recording": RECORDING}
    assert body["pages"] == []


async def _grounding(client, *chunk_ids: str) -> dict:
    response = await client.get(
        f"/api/visualize/{','.join(chunk_ids)}", params={"source": "alpha"}
    )
    assert response.status_code == 200
    return response.json()


async def test_a_speech_chunk_grounds_on_its_span(client, recorded):
    document_id, chunks, _ = recorded

    body = await _grounding(client, chunks["speech"])

    assert body == {
        "source": "alpha",
        "document_id": document_id,
        "original": {"sha256": SHA256, "pdf": False, "recording": RECORDING},
        "pages": [],
        "span": {"start": 0.0, "end": 4.0},
        "message": None,
    }


async def test_a_short_speech_chunk_keeps_its_end(client, recorded):
    _, chunks, _ = recorded

    body = await _grounding(client, chunks["short"])

    assert body["span"] == {"start": 4.0, "end": 4.5}


async def test_a_frame_chunk_grounds_on_its_time_without_an_end(client, recorded):
    _, chunks, _ = recorded

    body = await _grounding(client, chunks["frame"])

    assert body["span"] == {"start": 2.0, "end": None}


async def test_a_merged_citation_spans_its_chunks(client, recorded):
    _, chunks, _ = recorded

    body = await _grounding(client, chunks["frame"], chunks["short"])

    assert body["span"] == {"start": 2.0, "end": 4.5}


async def test_an_untimed_recording_chunk_plays_the_whole_recording(client, recorded):
    _, chunks, _ = recorded

    body = await _grounding(client, chunks["untimed"])

    assert body["span"] is None


async def test_a_span_counts_only_the_first_chunks_document(seeded, client, recorded):
    config, _ = seeded
    document_id, chunks, _ = recorded
    async with HaikuRAG(config=config, sources=["alpha"]) as rag:
        other = await rag.import_document(
            _recording(),
            [
                Chunk(
                    content="later",
                    embedding=[0.1] * config.embeddings.model.vector_dim,
                    metadata={"doc_item_refs": ["#/texts/0"], "time_range": [10, 20]},
                )
            ],
            uri="test://alpha/other-talk",
            original=VIDEO,
        )
        assert other.id is not None
        [later] = await rag.chunk_repository.get_by_document_id(other.id)
    assert later.id is not None

    body = await _grounding(client, chunks["speech"], later.id)

    assert body["document_id"] == document_id
    assert body["span"] == {"start": 0.0, "end": 4.0}
