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


@pytest.mark.parametrize(
    "fragment",
    ['<script src="', "<html> <head> <script>example</script>", "<!-- unfinished"],
)
async def test_literal_markup_does_not_hide_following_text(fragment):
    doc = payload(row(f"Before\n\n{fragment}\n\n## After\n\nEvidence"))
    assert doc.content
    native = await convert(AppConfig(), doc.content, format=doc.format)
    texts = [item.text for item in native.texts]
    assert "Evidence" in texts
    assert any(
        item.text == "After" and item.label == "section_header" for item in native.texts
    )


async def test_ragged_table_preserves_trailing_fields():
    doc = payload(
        row(
            "| Award | Source |\n| :--- | ---: |\n"
            r"| A \| B | Gazette |year=2020 |issue=7 |"
            "\n"
            "| C | Journal |"
        )
    )
    assert doc.content
    native = await convert(AppConfig(), doc.content, format=doc.format)
    (table,) = native.tables
    assert [[cell.text for cell in line] for line in table.data.grid] == [
        ["Award", "Source"],
        ["A | B", "Gazette |year=2020 |issue=7"],
        ["C", "Journal"],
    ]


def test_keep_other_markdown_literal():
    text = (
        "Text <em>here</em> and `<script>`\n\n<https://example.org>\n\n"
        "<name@example.org>\n\n3 < 5\n\n"
        "```html\n<script>\n| A | B |\n|---|---|\n| x | y | z |\n```\n\n"
        "~~~\n<pre>\n~~~\n\n"
        "| A | B |\n|---|\n| x | y | z |"
    )
    assert payload(row(text)).content == text


def test_table_without_closing_pipe_and_empty_overflow():
    text = "| A | B\n|---|---\n| x | y | z\n\n| A | B |\n|---|---|\n| x | y | |"
    assert payload(row(text)).content == text.replace("y | z", r"y \| z")


async def test_literal_multi_tag_example():
    doc = payload(
        row('Intro\n\n<html> <head> <script type="sample">value</script>\n\nEnd')
    )
    assert doc.content
    native = await convert(AppConfig(), doc.content, format=doc.format)
    assert '<script type="sample">' in " ".join(x.text for x in native.texts)


async def test_extracted_row_separators_are_not_markdown_table_delimiters():
    text = "Records\n\n! colspan=3 |\n|-\n! Round\n! Team\n|-\n| 1987 || Western || Victor\n|-\n| 1988 || Eastern || Marie"
    doc = payload(row(text))
    assert doc.content
    native = await convert(AppConfig(), doc.content, format=doc.format)
    assert not native.tables
    for value in ("Western", "Victor", "Eastern", "Marie"):
        assert value in native.export_to_markdown()


@pytest.mark.parametrize("heading", ["# {body}", "{body}\n=", "{body}\n---"])
async def test_extracted_prose_cannot_become_oversized_heading(heading):
    from haiku.rag.chunkers import get_chunker

    body = "Orchards and vineyards. " * 120
    doc = payload(
        row("Overview\n========\n\n" + heading.format(body=body) + "\n\nAfter")
    )
    assert doc.content
    config = AppConfig()
    native = await convert(config, doc.content, format=doc.format)
    assert native.texts[0].text == "Overview"
    assert native.texts[0].label in ("title", "section_header")
    chunks = await get_chunker(config).chunk(native)
    assert sum(c.content.count("Orchards") for c in chunks) == 120


def test_wiki_rows_dont_turn_into_a_one_column_table():
    text = '|style="small"|\n|-\n|Win\n|23\n|align=left| Player\n|-\n|Draw'
    doc = payload(row(text))
    assert doc.content and "\n|-\n" not in doc.content
    valid = "| Name\n|-\n| Player"
    assert payload(row(valid)).content == valid


def test_inline_code_does_not_open_fence():
    doc = payload(row('```example``` text\n\n<script src="\n\nAfter'))
    assert doc.content and "&lt;script" in doc.content


@pytest.mark.parametrize("start", ["# Heading", "10. Tenth", "- Item", "<script>"])
async def test_long_line_split_does_not_create_markdown(start):
    doc = payload(row("x" + "word " * 1638 + start + " followed by text"))
    assert doc.content
    native = await convert(AppConfig(), doc.content, format=doc.format)
    assert native.texts[-1].label == "text"
    assert native.texts[-1].text == start + " followed by text"
