"""Corpus-only DatasetSpec. Set BCP_CORPUS_DIR to the verified train parquet directory."""

import hashlib
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Never
from urllib.parse import urlparse

from bs4 import BeautifulSoup
from datasets import Dataset
from datasets.utils.typing import PathLike

from evaluations.config import DatasetSpec, DocumentPayload

# Tevatron/browsecomp-plus-corpus at "b27b02bc3e45511b8b82a13e6f90ce761df726f6"
SHARD_HASHES = (
    "7c07f9e23b1ca548110fd831714cadc67d44db5223bace6e45fcaa795d3153d0",
    "e92d8202e0f656a85b262153dbcd22ecf80ea2d0c96d9884f9c8e25480b869ab",
    "0e4113a4503342527258d8f2c49877747435f3e65bfe1f7306b4f488c8d225fe",
    "0ceea5e703332a2e3ce700f641273400d84583fad84b659d3248ed06d3a9fef3",
    "15b62914ddc3de6946893c770f07d5d84d29646e833ca1447955668f2b57940c",
    "a9a75708ad37c522e93a774e5a968a3129e12b0559971c8f950a5628e0201df0",
    "290062b60c1a6ebba7d5469a37a431f0a2596e68788295284b1b2d35db07b62c",
)


def documents() -> Dataset:
    root = Path(os.environ["BCP_CORPUS_DIR"])
    files: list[PathLike] = []
    for i, expected in enumerate(SHARD_HASHES):
        path = root / f"train-{i:05d}-of-00007.parquet"
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected corpus shard: {path}")
        files.append(str(path))
    data = Dataset.from_parquet(files, columns=["docid", "url", "text"])
    if len(data) != 100195 or len(set(data["docid"])) != 100195:
        raise ValueError("Unexpected corpus or duplicate docids")
    return data


def _header(text: str) -> tuple[dict[str, str], str]:
    # The export resembles YAML but contains unquoted colons in values.
    if not text.startswith("---\n"):
        return {}, text
    end = text.find("\n---\n", 3, 16384)
    if end == 3:
        return {}, text[8:]
    fields = {}
    if end > 3:
        for line in text[4:end].split("\n"):
            key, sep, value = line.partition(":")
            if not sep or key not in {"title", "author", "date"} or key in fields:
                break
            fields[key] = value.strip()
        else:
            return fields, text[end + 5 :]
    # Prevent an ambiguous opening rule from swallowing body paragraphs.
    return {}, r"\---" + text[3:]


def _paragraphs(match: re.Match[str]) -> str:
    # Some extracted lines span millions of characters. Keep sandbox item
    # references local without cutting through words or splitting table rows.
    line = match[0]
    if line.lstrip().startswith("|"):
        return line
    parts = []
    start = 0
    while len(line) - start > 8192:
        end = line.rfind(" ", start + 4096, start + 8192)
        if end == -1:
            end = line.find(" ", start + 8192)
            if end == -1:
                break
        parts.append(line[start:end])
        start = end + 1
    parts.append(line[start:])
    return "\n\n".join(parts)


def payload(row: Mapping[str, Any]) -> DocumentPayload:
    key = row["docid"]
    if not isinstance(key, str) or not key or not row["text"].strip() or not row["url"]:
        raise ValueError("Missing or invalid corpus fields")
    fields, content = _header(row["text"])
    metadata = {"docid": key, "url": row["url"]}
    header = "\n".join(f"{k}: {v}" for k, v in fields.items())
    title = fields.pop("title", None) or None
    metadata.update(fields)
    if re.match(
        r"\s*<(?:!doctype\s+html|html|body|article|section|div|p)\b", content, re.I
    ):
        soup = BeautifulSoup(content, "html.parser")
        if not title and soup.title:
            title = soup.title.get_text(strip=True)
        for tag in soup.select("script, style, iframe"):
            tag.decompose()
        for image in soup.find_all("img"):
            image.replace_with(str(image.get("alt", "")))
        if header:
            paragraph = soup.new_tag("p")
            paragraph.string = header
            (soup.body or soup).insert(0, paragraph)
        content = str(soup)
        format = "html"
    else:
        format = "md"
        soup = (
            BeautifulSoup(content, "html.parser")
            if re.search(r"<a\s[^>]*href\s*=", content, re.I)
            else None
        )
        if header:
            literal = re.sub(r"([\\`*_{}\[\]<>#&])", r"\\\1", header)
            content = literal + "\n\n" + content
        content = re.sub(r"(?m)^.{8193,}", _paragraphs, content)
        # Ordered-list conversion renumbers rankings and drops standalone numbers.
        content = re.sub(r"(?m)^( {0,3}\d{1,9})([.)])(?=\s|$)", r"\n\1\\\2", content)
        # The client dispatches URI strings to source adapters before conversion.
        if content.lstrip().startswith("//"):
            content = content.replace("/", r"\/", 1)
        elif urlparse(content).scheme:
            content = content.replace(":", r"\:", 1)
    if soup:
        links = []
        for anchor in soup.select("a[href]"):
            href = str(anchor["href"]).strip()
            try:
                scheme = urlparse(href).scheme
            except ValueError:
                continue
            if href and scheme in {"", "http", "https", "mailto"}:
                links.append(href)
        if links:
            metadata["links"] = list(dict.fromkeys(links))
    return DocumentPayload(
        uri=f"browsecomp-plus://doc/{key}",
        content=content,
        title=title,
        format=format,
        metadata=metadata,
    )


def unavailable(*args: object) -> Never:
    raise RuntimeError("Corpus-only ingestion")


spec = DatasetSpec(
    key="browsecomp_plus",
    db_filename="browsecomp_plus.lancedb",
    document_loader=documents,
    document_mapper=payload,
    qa_loader=unavailable,
    qa_case_builder=unavailable,
    ingest_batch_size=16,
)
