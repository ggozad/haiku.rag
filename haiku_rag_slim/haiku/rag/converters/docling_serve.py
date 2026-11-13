"""docling-serve remote converter implementation."""

import asyncio
import json
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from haiku.rag.config import AppConfig
from haiku.rag.converters.base import (
    MEDIA_EXTENSIONS,
    DocumentConverter,
    flatten_inline_groups,
    label_speakers,
    vlm_api_headers,
    vlm_api_params,
    vlm_api_url,
)
from haiku.rag.converters.exceptions import ConversionFailedError
from haiku.rag.converters.text_utils import (
    DOCLING_TEXT_EXTENSIONS,
    TextFileHandler,
    docling_safe_name,
    read_text,
    to_utf8,
)
from haiku.rag.providers.docling_serve import DoclingServeClient

if TYPE_CHECKING:
    from docling_core.types.doc.document import DoclingDocument


def convert_options(config: AppConfig) -> dict[str, str | list[str]]:
    """Convert options for docling-serve, which keeps one converter per distinct set."""
    opts = config.processing.conversion_options
    pic_desc = opts.picture_description
    pictures = config.processing.pictures
    runs_vlm = pictures == "description"

    data: dict[str, str | list[str]] = {
        "do_ocr": str(opts.do_ocr).lower(),
        "force_ocr": str(opts.force_ocr).lower(),
        "ocr_engine": opts.ocr_engine,
        "do_table_structure": str(opts.do_table_structure).lower(),
        "pdf_backend": (
            "docling_parse"
            if opts.pdf_backend == "threaded_docling_parse"
            else opts.pdf_backend
        ),
        "table_mode": opts.table_mode,
        "table_cell_matching": str(opts.table_cell_matching).lower(),
        "images_scale": str(opts.images_scale),
        # docling-serve turns off both include_* flags under "placeholder", its default
        "image_export_mode": "embedded",
        "include_images": str(pictures != "none").lower(),
        "include_page_images": "false",
        "do_picture_description": str(runs_vlm).lower(),
    }

    if opts.ocr_lang:
        data["ocr_lang"] = opts.ocr_lang

    if runs_vlm:
        prompt = config.prompts.picture_description
        picture_description_api = {
            "url": vlm_api_url(config, pic_desc.model),
            "headers": vlm_api_headers(pic_desc.model),
            "params": vlm_api_params(pic_desc.model, pic_desc.max_tokens),
            "prompt": prompt,
            "timeout": pic_desc.timeout,
        }
        data["picture_description_api"] = json.dumps(picture_description_api)

    return data


class DoclingServeConverter(DocumentConverter):
    """Converter that uses docling-serve for document conversion.

    This converter offloads document processing to a docling-serve instance,
    which handles heavy operations like PDF parsing, OCR, and table extraction.

    For plain text files, it reads them locally and converts to markdown format
    before sending to docling-serve for DoclingDocument conversion.
    """

    # Extensions that docling-serve can handle
    docling_serve_extensions: ClassVar[list[str]] = [
        ".adoc",
        ".asc",
        ".asciidoc",
        ".bmp",
        ".csv",
        ".docx",
        ".eml",
        ".epub",
        ".html",
        ".xhtml",
        ".jpeg",
        ".jpg",
        ".latex",
        ".md",
        ".msg",
        ".pdf",
        ".png",
        ".pptx",
        ".qmd",
        ".rmd",
        ".tex",
        ".tiff",
        ".xlsx",
        ".xml",
        ".webp",
    ]

    def __init__(self, config: AppConfig):
        """Initialize the converter with configuration.

        Args:
            config: Application configuration containing docling-serve settings.
        """
        self.config = config
        self.client = DoclingServeClient.from_config(config.providers.docling_serve)

    @property
    def supported_extensions(self) -> list[str]:
        """Return list of file extensions supported by this converter."""
        media = list(MEDIA_EXTENSIONS) if self.config.processing.media else []
        return self.docling_serve_extensions + media + TextFileHandler.text_extensions

    def _build_conversion_data(self) -> dict[str, str | list[str]]:
        """Form data for a conversion request returning JSON with embedded pictures."""
        return {"to_formats": "json", **convert_options(self.config)}

    def _parse_result(self, body: bytes, name: str) -> "DoclingDocument":
        """Build the DoclingDocument from a conversion result body."""
        from docling_core.types.doc.document import DoclingDocument

        result = json.loads(body)
        doc_json = (result.get("document") or {}).get("json_content")
        if not doc_json or result.get("status") not in ("success", "partial_success"):
            message = f"docling-serve failed to convert {name}"
            errors = [str(e.get("error_message")) for e in result.get("errors") or []]
            if errors:
                message += ": " + "; ".join(errors)
            raise ValueError(message)

        # The request asks for no page rasters. Strip any that slip through.
        for page in (doc_json.get("pages") or {}).values():
            if isinstance(page, dict):
                page["image"] = None

        doc = DoclingDocument.model_validate(doc_json)
        flatten_inline_groups(doc)
        label_speakers(doc)
        return doc

    async def _make_request(self, files: dict, name: str) -> "DoclingDocument":
        """Make an async request to docling-serve and poll for results.

        Args:
            files: Dictionary with files parameter for httpx
            name: Name of the document being converted (for error messages)

        Returns:
            DoclingDocument representation

        Raises:
            ValueError: If conversion fails or service is unavailable
        """
        data = self._build_conversion_data()

        body = await self.client.submit_and_poll(
            endpoint="/v1/convert/file/async",
            files=files,
            data=data,
            name=name,
        )
        return await asyncio.to_thread(self._parse_result, body, name)

    async def convert_file(
        self, path: Path, source_uri: str | None = None
    ) -> "DoclingDocument":
        """Convert a file to DoclingDocument using docling-serve.

        Args:
            path: Path to the file to convert.
            source_uri: Ignored. docling-serve has no API path for
                ``HTMLBackendOptions.source_uri``; the kwarg is accepted for
                interface compatibility with docling-local.

        Returns:
            DoclingDocument representation of the file.

        Raises:
            UnsupportedSourceError: If the extension is not supported.
            ConversionFailedError: If the text encoding is not detected.
            ValueError: If the file cannot be converted or service is unavailable.
        """
        self.require_supported(path)
        file_extension = path.suffix.lower()

        if file_extension in TextFileHandler.text_extensions:
            try:
                content = await asyncio.to_thread(read_text, path)
                prepared_content = TextFileHandler.prepare_text_content(
                    content, file_extension
                )
                return await self.convert_text(prepared_content, name=f"{path.stem}.md")
            except ConversionFailedError:
                raise
            except Exception as e:
                raise ValueError(f"Failed to read text file {path}: {e}") from e

        def read_file():
            raw = path.read_bytes()
            if file_extension in DOCLING_TEXT_EXTENSIONS:
                return to_utf8(raw, path)
            return raw

        file_content = await asyncio.to_thread(read_file)
        files = {
            "files": (
                docling_safe_name(path.name),
                file_content,
                "application/octet-stream",
            )
        }
        return await self._make_request(files, path.name)

    SUPPORTED_FORMATS = ("md", "html", "plain")

    async def convert_text(
        self,
        text: str,
        name: str = "content.md",
        format: str = "md",
        source_uri: str | None = None,
    ) -> "DoclingDocument":
        """Convert text content to DoclingDocument via docling-serve.

        Sends the text to docling-serve for conversion using the specified format.

        Args:
            text: The text content to convert.
            name: The name to use for the document (defaults to "content.md").
            format: The format of the text content ("md", "html", or "plain").
                Defaults to "md". Use "plain" for plain text without parsing.
            source_uri: Ignored. docling-serve has no API path for
                ``HTMLBackendOptions.source_uri``; the kwarg is accepted for
                interface compatibility with docling-local.

        Returns:
            DoclingDocument representation of the text.

        Raises:
            ValueError: If the text cannot be converted or format is unsupported.
        """
        if format not in self.SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported format: {format}. "
                f"Supported formats: {', '.join(self.SUPPORTED_FORMATS)}"
            )

        # Derive document name from format to tell docling which parser to use
        doc_name = docling_safe_name(
            f"content.{format}" if name == "content.md" else name
        )

        # Plain text doesn't need remote parsing - create document directly
        if format == "plain":
            return TextFileHandler._create_simple_docling_document(text, doc_name)

        mime_type = "text/html" if format == "html" else "text/markdown"

        text_bytes = text.encode("utf-8")
        files = {"files": (doc_name, text_bytes, mime_type)}
        return await self._make_request(files, doc_name)
