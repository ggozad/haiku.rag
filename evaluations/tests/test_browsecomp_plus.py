from urllib.parse import urlparse

import pytest

from evaluations.datasets.browsecomp_plus import payload
from haiku.rag.client.processing import convert
from haiku.rag.config import AppConfig


def row(text: str, key: str = "42"):
    return {"docid": key, "url": "https://example.org", "text": text}


async def test_native_structure_and_provenance():
    source = row(
        "---\ntitle: A: B\nauthor: Lee\ndate: 2020-01-02\n---\n# Findings\n\nFirst paragraph.\n\nSecond paragraph.\n\n- One\n- Two"
    )
    doc = payload(source)
    assert doc.uri != payload({**source, "docid": "43"}).uri
    assert doc.title == "A: B"
    assert doc.metadata == {
        "docid": "42",
        "url": source["url"],
        "author": "Lee",
        "date": "2020-01-02",
    }
    assert doc.content
    native = await convert(AppConfig(), doc.content, format=doc.format)
    texts = [item.text for item in native.texts]
    assert {"Findings", "First paragraph.", "Second paragraph.", "One", "Two"} <= set(
        texts
    )
    for value in ("A: B", "Lee", "2020-01-02"):
        assert value in " ".join(texts)


@pytest.mark.parametrize(
    "header",
    [
        "",
        "---\n---\n",
        "---\ntitle: X\ntitle: Y\n---\n",
        "---\nunknown: X\n---\n",
        "---\ntitle: X\n",
    ],
)
def test_untrusted_or_missing_header(header):
    doc = payload(row(header + "https://example.org/body"))
    assert doc.title is None
    assert doc.content and not urlparse(doc.content).scheme
    assert "example.org/body" in doc.content
    if "X" in header:
        assert "X" in doc.content


def test_embedded_tab_in_scheme():
    doc = payload(row("---\n---\nht\ttps://example.org"))
    assert doc.content and not urlparse(doc.content).scheme


async def test_literal_fields_and_table():
    title = "A_B_C & *D* <test>"
    doc = payload(
        row(f"---\ntitle: {title}\n---\n| Key | Value |\n| --- | --- |\n| cost | 15 |")
    )
    assert doc.content
    native = await convert(AppConfig(), doc.content, format=doc.format)
    assert title in native.texts[0].text
    assert len(native.tables) == 1
    assert "15" in {cell.text for cell in native.tables[0].data.table_cells}


async def test_source_numbers_survive_conversion():
    doc = payload(row("9. Alpha\n\n7. Beta\n\n3.\n\nMethods"))
    assert doc.content
    native = await convert(AppConfig(), doc.content, format=doc.format)
    texts = [item.text for item in native.texts]
    assert texts == ["9. Alpha", "7. Beta", "3.", "Methods"]


def test_long_unbroken_paragraph_has_local_item_boundaries():
    body = "word " * 20000
    doc = payload(row(body))
    assert doc.content
    assert doc.content.split() == body.split()
    assert max(map(len, doc.content.split("\n\n"))) <= 8192


async def test_adjacent_ranks_are_individual_items():
    doc = payload(row("9. Alpha\n7. Beta\n3. Gamma"))
    assert doc.content
    native = await convert(AppConfig(), doc.content, format=doc.format)
    assert [item.text for item in native.texts] == ["9. Alpha", "7. Beta", "3. Gamma"]


def test_long_prose_with_pipe_and_table_row():
    line = "word " * 4000
    doc = payload(
        row(f"Site | {line}\n\n| key | value |\n| --- | --- |\n| A | {line}|")
    )
    assert doc.content
    assert doc.content.count("\n\n") > 1
    assert f"| A | {line}|" in doc.content


@pytest.mark.parametrize("header", ["", "---\ntitle: A & B\nauthor: Lee\n---\n"])
async def test_html_body(header):
    html = '<html><head><title>Page</title></head><body><h2>Results</h2><p>Read <a href="/news">news</a></p><img src="https://example.org/i" alt="Plot"></body></html>'
    doc = payload(row(header + html))
    assert doc.format == "html"
    assert doc.title == ("A & B" if header else "Page")
    assert doc.content and "<img" not in doc.content
    native = await convert(AppConfig(), doc.content, format=doc.format)
    text = native.export_to_markdown()
    for value in ("Results", "news", "Plot"):
        assert value in text
    if header:
        assert "Lee" in text
    assert doc.metadata and "/news" in doc.metadata["links"]


def test_html_paragraph_body():
    assert payload(row("<p>First</p><p>Second</p>")).format == "html"


def test_mixed_text_links():
    doc = payload(
        row(
            'Intro\n\nRead <a href="/news">updates</a> and <a href="javascript:void(0)">more</a>.'
        )
    )
    assert doc.metadata and doc.metadata["links"] == ["/news"]
    assert doc.content and "Intro" in doc.content
