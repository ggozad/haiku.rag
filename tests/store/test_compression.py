import json
from concurrent.futures import ThreadPoolExecutor

from haiku.rag.store.compression import (
    compress_docling,
    compress_json,
    decompress_json,
)


class TestJsonCompression:
    def test_compress_json_roundtrip(self):
        json_str = '{"key": "value", "number": 42, "nested": {"a": 1}}'
        compressed = compress_json(json_str)
        decompressed = decompress_json(compressed)
        assert decompressed == json_str

    def test_compress_json_with_unicode(self):
        json_str = '{"message": "Hello, 世界! 🌍"}'
        compressed = compress_json(json_str)
        decompressed = decompress_json(compressed)
        assert decompressed == json_str

    def test_compress_json_produces_zstd(self):
        compressed = compress_json('{"test": true}')
        assert compressed[:4] == b"\x28\xb5\x2f\xfd"

    def test_concurrent_compress_decompress_is_safe(self):
        """Compression must be safe under concurrent threads.

        Ingestion offloads compression to worker threads via
        asyncio.to_thread; sharing a single zstandard compressor/decompressor
        across threads corrupts its internal C context and segfaults the
        process. Hammer both paths from many threads to guard against a
        regression to module-level singletons.
        """
        payloads = [
            json.dumps({"i": i, "text": f"document body {i} " * 200}) for i in range(64)
        ]

        def roundtrip(json_str: str) -> str:
            return decompress_json(compress_json(json_str))

        with ThreadPoolExecutor(max_workers=16) as pool:
            results = list(pool.map(roundtrip, payloads * 8))

        assert results == (payloads * 8)


class TestDoclingCompression:
    def test_keeps_pages_without_their_images(self):
        data = {
            "name": "test_doc",
            "texts": [{"text": "hello"}],
            "pages": {
                "1": {
                    "page_no": 1,
                    "size": {"width": 612.0, "height": 792.0},
                    "image": {"uri": "data:image/png;base64,AAAA"},
                },
                "2": {"page_no": 2, "size": {"width": 792.0, "height": 612.0}},
            },
        }

        structure = json.loads(decompress_json(compress_docling(data)))

        assert structure == {
            "name": "test_doc",
            "texts": [{"text": "hello"}],
            "pages": {
                "1": {
                    "page_no": 1,
                    "size": {"width": 612.0, "height": 792.0},
                    "image": None,
                },
                "2": {
                    "page_no": 2,
                    "size": {"width": 792.0, "height": 612.0},
                    "image": None,
                },
            },
        }

    def test_without_pages(self):
        data = {"name": "test_doc", "texts": []}

        assert json.loads(decompress_json(compress_docling(data))) == data

    def test_drops_picture_images_and_keeps_other_entries(self):
        data = {
            "name": "test_doc",
            "pictures": [{"image": {"uri": "data:image/png;base64,AAAA"}}, None],
        }

        structure = json.loads(decompress_json(compress_docling(data)))

        assert structure["pictures"] == [{"image": None}, None]
