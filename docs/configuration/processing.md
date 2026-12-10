# Document processing

This guide covers how haiku.rag converts and chunks documents. Continuous
ingestion (watching directories, polling HTTP / S3 / WebDAV sources) lives
in the [ingester](../ingester/index.md) service.

## Settings

The main processing settings, with their defaults:

```yaml
processing:
  # Chunking configuration
  chunk_size: 256                            # Maximum tokens per chunk

  # Converter selection
  converter: docling-local                   # docling-local or docling-serve

  # Chunker selection and configuration
  chunker: docling-local                     # docling-local or docling-serve
  chunker_type: hybrid                       # hybrid or hierarchical
  chunking_tokenizer: "Qwen/Qwen3-Embedding-0.6B"  # HuggingFace model for tokenization
  chunking_merge_peers: true                 # Merge undersized successive chunks
  chunking_use_markdown_tables: false        # Use markdown tables vs narrative format

  # PDF /EmbeddedFiles attachments
  extract_pdf_attachments: true              # Ingest embedded files as separate Documents

  # Automatic title generation
  auto_title: false                          # Auto-generate titles on ingestion
  title_source: structure                    # structure (LLM as fallback) or llm
  title_model:                               # LLM for title generation
    provider: ollama
    name: qwen3.8
    thinking: false
    temperature: 0.3
    max_tokens: 100

  # Conversion options (works with both local and remote converters)
  conversion_options:
    # OCR settings
    do_ocr: true                             # Enable OCR for bitmap content
    force_ocr: false                         # Replace existing text with OCR
    ocr_engine: auto                         # OCR engine: auto, easyocr, rapidocr, tesseract, tesserocr, ocrmac
    ocr_lang: []                             # OCR languages (e.g., ["en", "fr", "de"])

    # Table extraction
    do_table_structure: true                 # Extract table structure
    table_mode: accurate                     # fast or accurate
    table_cell_matching: true                # Match table cells back to PDF cells

    # Image settings
    images_scale: 2.0                        # Image scale factor

    # VLM settings used when processing.pictures == "description" (see "Picture Handling" below)
    picture_description:
      model:
        provider: ollama
        name: qwen3.8
        thinking: false
        temperature: 0.0
      timeout: 90
      max_tokens: 200
  pictures: image                            # none | description | image
  min_picture_size: 64                       # Smaller side in pixels for a picture chunk, 0 keeps all
```

### Local and remote conversion

`docling-local` runs docling in-process and needs the `docling` extra. `docling-serve` sends documents to a [docling-serve](../remote-processing.md) service, including a round-robin list of instances with failover. Conversion options apply to both converters, except `fetch_remote_images`, `fetch_headers`, `fetch_headers_allowed_origins` and `infer_furniture`, which only `docling-local` reads.

### Text encodings

Plain text, code, Markdown (`.md`, `.qmd`, `.rmd`), CSV and AsciiDoc (`.adoc`, `.asc`, `.asciidoc`) files are read as UTF-8. A file that is not valid UTF-8 has its encoding detected with `charset-normalizer`, logged as a warning naming the encoding, and is converted to UTF-8 before docling reads it. A file whose encoding cannot be detected fails to convert.

HTML, XML, email and LaTeX files are left to docling. docling reads an HTML file's declared encoding, or detects one. A LaTeX file that is not UTF-8 is read as latin-1, so its non-ASCII text is garbled.

Detection has known limits:

- Bytes that are valid UTF-8 are never detected. ISO-2022-JP is 7-bit and is stored as its escape sequences. UTF-16 without a byte-order mark, holding ASCII-range text, is stored with NULs between the characters.
- Single-byte encodings that differ in a few positions can be confused. ISO-8859-7 Greek can be read as cp1253, which turns every `Ά` into `¶`. Short Polish text in cp1250 or ISO-8859-2 can be read as a Western encoding.

### Large PDFs and docling memory

Docling's parser is memory-hungry and leaks over a long-running process ([docling #2209](https://github.com/docling-project/docling/issues/2209), [#1343](https://github.com/docling-project/docling/issues/1343), [#2954](https://github.com/docling-project/docling/issues/2954)). Single-pass conversion of a 400-page PDF can exhaust a workstation's memory in local mode. `processing.split_pages` bounds it:

```yaml
processing:
  split_pages: 10                  # 0 disables (default)
```

With `split_pages > 0`, PDFs are split into N-page slices, each converted on its own, then merged with `DoclingDocument.concatenate`, which keeps page numbers and re-indexes `self_ref` values. Docling works on one slice at a time, and the converted slices are held until the merge. Under docling-serve each slice is a separate task.

A slice sees only its own pages, so the result differs from single-pass conversion near each boundary: a paragraph spanning one stays two items, and a caption near one can order differently. On a 9-page document that is about one text item and one chunk per boundary. No text is lost or duplicated. Cross-page references (named destinations, multi-page link annotations) are dropped at the split. Changing the setting re-chunks the boundary regions on the next ingest.

`10` is a starting point for a consistently large PDF workload. Smaller slices lower peak memory and add per-slice overhead.

The leak is not bounded by slicing. Under `docling-local` it grows inside the `haiku-ingester` process, so give its container a memory limit and a restart policy: in-flight jobs are reclaimed by the queue's reaper after a restart. For docling-serve, see [Remote processing](../remote-processing.md#operations).

### Conversion options

The `conversion_options` section controls document conversion.

#### PDF parsing

```yaml
processing:
  conversion_options:
    pdf_backend: threaded_docling_parse   # threaded_docling_parse, docling_parse, pypdfium2
```

- **pdf_backend**: The parser docling uses to read a PDF. Both converters receive it. The parsers segment a document differently, so a change brings different items, chunk boundaries and chunk ids on the next ingest.
  - `threaded_docling_parse` (default): concurrent page parsing with docling-parse. Both local conversion and docling-serve use this implementation. The serve API calls it `docling_parse`.
  - `docling_parse`: deprecated alias for the same threaded parser. It does not select serialized page parsing.
  - `pypdfium2`: PDFium-based parsing with different text extraction and segmentation.

#### OCR settings

```yaml
processing:
  conversion_options:
    do_ocr: true          # Enable OCR for bitmap/scanned content
    force_ocr: false      # Replace all text with OCR output
    ocr_engine: auto      # OCR engine selection
    ocr_lang: []          # List of OCR languages, e.g., ["en", "fr", "de"]
```

- **do_ocr**: When `true`, applies OCR to images and scanned pages. Disable it for documents with only embedded text, which converts faster.
- **force_ocr**: When `true`, replaces existing text layers with OCR output, for documents whose embedded text is poor.
- **ocr_engine**: Select the OCR engine to use. Options:
  - `auto` (default): Automatically select the best available engine
  - `easyocr`: EasyOCR - supports many languages, good accuracy
  - `rapidocr`: RapidOCR - fast processing
  - `tesseract`: the Tesseract command-line binary
  - `tesserocr`: Tesseract through the tesserocr Python binding
  - `ocrmac`: macOS native OCR (macOS only)
- **ocr_lang**: List of language codes for OCR. Empty list uses default language detection. Examples: `["en"]`, `["en", "fr", "de"]`.

#### Table extraction

```yaml
processing:
  conversion_options:
    do_table_structure: true    # Extract structured table data
    table_mode: accurate        # fast or accurate
    table_cell_matching: true   # Match cells back to PDF
```

- **do_table_structure**: When `true`, extracts table structure. Disabling it converts faster, without table structure.
- **table_mode**:
  - `accurate`: Better table structure recognition (slower)
  - `fast`: Faster processing with simpler table detection
- **table_cell_matching**: When `true`, matches detected table cells back to PDF cells. Disable if tables have merged cells across columns.

#### Image settings

```yaml
processing:
  conversion_options:
    images_scale: 2.0               # Image resolution scale factor
    fetch_remote_images: true       # Fetch external <img src> URLs in HTML/MD
    infer_furniture: false          # Keep HTML content before the first heading
```

- **images_scale**: Scale factor for extracted pictures and for PDF pages rendered for visual grounding. Higher values = better quality but larger size. Typical range: 1.0-3.0. Visual grounding renders pages from the stored original file, see `storage.store_originals`.
- **fetch_remote_images**: When `true` (default), HTML image tags and native Markdown images (`![alt](url)`) have their URLs fetched and stored as picture bytes. Set `false` for air-gapped ingest. Applies only to `docling-local`. docling-serve has no such option and does not fetch external images, so HTML it converts has picture items without bytes (`picture_data=NULL`).
- **fetch_headers**: HTTP headers sent with HTML image fetches. Default: a `User-Agent` naming haiku.rag. `docling-local` only. Headers go only to the source document's origin unless `fetch_headers_allowed_origins` is configured.
- **fetch_headers_allowed_origins**: Origins permitted to receive `fetch_headers` during HTML image fetching, including redirects. Default: `[]`, meaning only the source document's origin. Local files without an HTTP source URI send no configured headers. A non-empty list replaces that default: include the source origin too if it should receive headers. Each entry must be an HTTP(S) origin (scheme, host and optional port), without credentials, a path, query or fragment. This controls header forwarding, not which image hosts can be fetched. `docling-local` only. Markdown and `docling-serve` do not support these headers.
- **infer_furniture**: When `false` (default), everything in an HTML page is document content. When `true`, docling files whatever precedes the first heading as page furniture and leaves it out of the document, which removes site banners and navigation on web pages but also removes an article's lead paragraph and infobox. Applies only to `docling-local`. docling-serve keeps docling's rule, so HTML converted there loses the content before its first heading.

#### External image fetching

For HTML and Markdown inputs, docling fetches images referenced by URL when `fetch_remote_images: true`. Pictures end up in `document_items.picture_data` alongside the ones extracted from PDF/DOCX/PPTX. Inherited from docling:

- **SSRF guard**: hostnames must resolve to a global IP. Loopback, private (RFC1918), link-local, reserved, multicast, and unspecified addresses are rejected.
- **Size cap**: 20 MiB per image, checked against `Content-Length` and enforced while streaming the response body.
- **Timeouts**: 5 s connect, 30 s read.
- **SVGs are skipped** (PIL cannot rasterize them).
- **`data:` URIs** are decoded inline (no network).
- **`file://` URIs** are *not* fetched.

Per-image failures (404, timeout, oversized, unreadable) leave that picture as a placeholder with `picture_data=NULL`. The rest of the document still ingests.

Image hosts that require a User-Agent can reject requests from a page on another origin. For Wikipedia's Wikimedia images, allow the image origins explicitly:

```yaml
processing:
  conversion_options:
    fetch_headers_allowed_origins:
      - https://upload.wikimedia.org
      - https://thumb.wikimedia.org
```

Every configured header is sent to allowed origins. Only list hosts trusted to receive all of `fetch_headers`. Redirects to unlisted origins receive none of those headers. Without this setting, a Wikipedia article can ingest successfully with no image bytes.

**Scope of conversion options across formats:**

| Input | OCR / table options | `images_scale` | `pictures` | `fetch_remote_images` | `infer_furniture` |
|---|---|---|---|---|---|
| `.pdf` | ✅ | ✅ | ✅ | n/a | n/a |
| `.png` / `.jpg` / `.jpeg` / `.bmp` / `.tiff` / `.webp` | ✅ | ✅ | ✅ | n/a | n/a |
| `.html` / `.xhtml` | n/a (markup-based) | n/a | ✅ on embedded pictures | ✅ | ✅ |
| `.md` / `.qmd` / `.rmd` | n/a | n/a | ✅ on embedded pictures | ✅ (`![alt](url)` and `<img>` HTML blocks) | n/a |
| `.docx` / `.pptx` | n/a | n/a | ✅ on embedded pictures | n/a | n/a |
| `.epub` | n/a | n/a | n/a (pictures carry no image data) | n/a | n/a |
| Other (`.csv`, `.xlsx`, `.adoc`, `.tex`, `.latex`, `.xml`, `.eml`, `.msg`) | n/a | n/a | n/a | n/a | n/a |

#### Picture handling

`processing.pictures` picks one of three modes:

| Mode | Picture-image generation in docling | Bytes stored in `document_items.picture_data` | VLM runs at ingest |
|---|---|---|---|
| `none` | off | no | no |
| `description` | on | yes | yes |
| `image` (default) | on | yes | no |

Not every picture becomes a picture chunk. Identical picture bytes within a document produce a single chunk, so a watermark or logo repeated on every page embeds once. Pictures smaller than `processing.min_picture_size` pixels on their smaller side (default 64, `0` disables) are skipped entirely. Filtered pictures keep their bytes in `document_items`, so context expansion and vision QA still see them.

A picture's text is its description or caption, followed by any text docling found inside it, such as a screenshot's words, a chart's labels or the picture's footnotes. Full-text search matches that text as a whole only through a picture chunk, so only under a multimodal embedder and only for pictures that get one. Under `pictures: description` the description is also part of the ordinary text chunks, under any embedder. Every picture's `document_items` row carries it, so context expansion shows it around a retrieved passage, but a search cannot retrieve a filtered picture by its words. Existing databases pick the text up with `haiku-rag rebuild --rechunk`.

Use `none` when you don't need picture content (e.g. very large reference manuals where RAM is tight). Use `description` to include VLM-generated text in chunk content and keep bytes for later. Use `image` (default) to keep bytes without paying the VLM cost. The prompt is configurable under `prompts.picture_description`. See [Prompts](prompts.md).

```yaml
processing:
  pictures: description           # none | description | image
  conversion_options:
    picture_description:          # only consulted when pictures == "description"
      model:
        provider: ollama
        name: qwen3.8
        thinking: false
      timeout: 90
      max_tokens: 200
```

The model is called at `/v1/chat/completions` under its `base_url`, which may be written with or without `/v1`. Without a `base_url`, only `ollama` and `openai` are accepted. Writing a `model` block replaces the default `thinking: false`, so set it explicitly on a model that thinks by default. `timeout` and `max_tokens` bound each call during conversion. `rebuild --descriptions` and video frame descriptions run the same model through Pydantic AI and do not apply them.

**Switching modes on an existing database** doesn't require reingesting when the bytes are already stored:

- `image` → `description`: `haiku-rag rebuild --descriptions` runs the VLM over stored bytes and re-chunks. Skips the docling parse entirely.
- `description` → `image`: existing descriptions stay. `haiku-rag rebuild --rechunk` re-chunks the stored docling document, which keeps them. A full `haiku-rag rebuild` removes them.
- Switching to/from `none`: a full reingest is needed since the bytes either weren't stored or need to be discarded.

When using `converter: docling-serve`, the VLM is invoked from docling-serve rather than haiku.rag. See [Remote processing](../remote-processing.md#picture-descriptions).

#### Pictures × embedder × QA model: how the pieces compose

Three independent settings drive ingest, retrieval, and QA:

| Setting | Question it answers | Values |
|---|---|---|
| `processing.pictures` | Generate and/or describe pictures at ingest? | `none` / `description` / `image` (default) |
| `embeddings.model.multimodal` | Can the embedder index image content? | `false` (default, text-only) / `true` (supported on `vllm`, `openrouter`, `voyageai`, `cohere`) |
| `qa.model.vision` | Can the QA model interpret images? | `false` / `true` (default) |

The Embedder column below is driven by `embeddings.model.multimodal`, not the provider name. A vision-capable model under a text-only configuration still indexes no images, and an image-only document then produces zero chunks. See [Multimodal embedders](providers.md#multimodal-embedders).

**What gets stored** by `pictures` × embedder:

| `pictures` | Embedder | Text chunks | Synthetic picture chunks |
|---|---|---|---|
| `none` | any | text only (caption/surrounding) | none |
| `image` | text-only | text only (caption/surrounding) | none |
| `image` | multimodal | text only | one per distinct picture, vector = image embedding |
| `description` | text-only | text + descriptions | none |
| `description` | multimodal | text + descriptions | one per distinct picture, vector = image embedding |

**What QA receives** at search time:

- `qa.model.vision: false`: text only. Picture chunks still appear, as their text (descriptions, when present, answer figure questions in prose).
- `qa.model.vision: true`: text chunks and raw picture bytes via `BinaryContent`. The model reads figures directly. Requires `pictures != none` so the bytes exist.

`qa.model.vision` is independent of ingestion. Flipping it never requires reingesting. It declares what the model can read: the default `qwen3.8` is vision-capable, so the default is `true`. Set it `false` when pointing `qa.model` at a text-only model, where `true` causes silent acceptance and confabulation on Ollama and a 400 on OpenAI.

**Recommended combinations:**

| Use case | `processing.pictures` | Embedder | `qa.model.vision` |
|---|---|---|---|
| Pure text RAG, no figures, lowest RAM | `none` | text-only | `false` |
| Text RAG, store figure bytes for later | `image` | text-only | `false` |
| Text RAG, figures answered through descriptions | `description` | text-only | `false` |
| Vision QA on figure-rich docs (no cross-modal search) | `image` or `description` | text-only | `true` |
| Cross-modal search + vision QA | `image` or `description` | multimodal | `true` |
| Cross-modal search, text QA only | `description` | multimodal | `false` |

### Conversion timeout

```yaml
processing:
  conversion_timeout: 600   # seconds
```

Only `docling-local` reads this. A docling-serve conversion is bounded by
`providers.docling_serve.timeout` per HTTP call instead.

- **conversion_timeout**: How long one conversion may run before
  it is abandoned with `ConversionTimeoutError`. It bounds the wait, not the
  work: the abandoned conversion keeps running in the background, holding a
  thread and its memory, and does not block process exit. The clock starts once
  the conversion holds the converter, so time spent queued behind another
  conversion does not count. With `split_pages`, each slice is one conversion.

  PDFs and office formats share one docling converter, which an abandoned
  conversion keeps, so later conversions in that process raise
  `ConverterWedgedError`. Recovering needs a new process. The
  [ingester](../ingester/running.md#run-it-under-a-supervisor) exits for that reason,
  to be restarted. HTML and Markdown get a converter per call, so later
  conversions still run.

### Audio and video

```yaml
processing:
  media:
    asr:
      base_url: http://localhost:8000/v1     # OpenAI-compatible server
      model: openai/whisper-large-v3-turbo
      api_key: null
      language: null                          # detected when unset
      timeout: 600
      extra_body: null                        # extra form fields, e.g. {vad_filter: false}
    frames:
      mode: fixed_interval                    # fixed_interval | scene_change
      interval_seconds: 10
      max_width: 1280                         # null keeps the video's width
```

Without `media`, audio and video files are not supported, and a source skips
them. With it, `.wav`, `.mp3`, `.m4a`, `.aac`, `.ogg` and `.flac` files are
converted by haiku.rag itself, with either converter: docling and docling-serve
never see a recording. `.mp4`, `.avi`, `.mov`, `.mkv` and `.webm` videos also
need a multimodal embedder (`embeddings.model.multimodal: true`), since their
frames are searched by their image. Under a text embedder they are not
supported, and a source skips them.
Conversion needs `ffmpeg` and `ffprobe` on `PATH`, and `haiku.rag-slim` needs
the `media` extra. A transcript is a series of
text items, each with its start and end time. Search results and citations
carry the time range of their items.

`asr` is a transcription server answering `/audio/transcriptions` with
`response_format=verbose_json`, such as vLLM serving a Whisper model. The audio
is cut into pieces of at most 29.5 s, within Whisper's 30 s window, each cut at the longest
silence in the 10 s before it, and each piece goes to the server as 16 kHz mono
MP3, up to four at a time. Each piece is decoded on its own, so a repetition
loop ends with its piece. `timeout` bounds one request.

`extra_body` adds form fields to every request. speaches filters the audio
through its own voice activity detection by default (`vad_filter`), which drops
speech over music. `extra_body: {vad_filter: false}` turns it off.

haiku.rag asks for word and segment times
(`timestamp_granularities[]=word,segment`). When the server returns word times,
each sentence becomes one text item, timed from its first word to its last. A
sentence ends at `.`, `?`, `!` or `…` (or their Chinese forms), and one still
running after 10 s ends at its next pause of half a second or at the end of the
server's segment, whichever comes first. A sentence never
runs from one piece into the next. When the server returns no word times, each
segment of its answer becomes one text item. vLLM does not return word times,
and its segments can run to 30 s, so a time in a search result covers a
longer stretch. speaches, faster-whisper's server, and OpenAI's `whisper-1`
return them.

Whisper writes text over music, noise and silence: "Thank you." across a
30 s window, one line repeated through a song. This filter reads the server's
segments, before any sentence is built. A segment is dropped when Silero
VAD finds almost no speech within a second of it and its text repeats three
times in the recording, repeats itself (Whisper's compression ratio above 2.4)
or spreads a few words over 10 s or more. Silero
misses speech over a music bed, so a segment with little detected speech and
none of these shapes is kept. The VAD model (`onnx-community/silero-vad`, 2 MB) is
downloaded on first use and by `download-models`.

A WebVTT or SRT file beside a local recording, with the same stem
(`talk.mp4` and `talk.vtt`), is its transcript, and the server is not called.
Its cues are cut into sentences as word times are, the VAD filter does not
run, and markup in cue text is removed. A recording fetched from a URL or
object storage is always transcribed. `.vtt` and `.srt` files are not ingested
as documents.
A recording's revision and hash cover the recording alone, so a subtitle file
added or changed later reaches its transcript only through
`haiku-rag add-src --force`.

A video also yields frames as pictures, each with its time. `fixed_interval`
takes the frame shown every `interval_seconds` from time zero, in one ffmpeg
pass. `scene_change` finds scenes with docling's scene-change detector and takes
the frame in the middle of each. `pictures: none` turns sampling off. A video
without an audio track has frames only.

Frames are stored as JPEG, at most `max_width` pixels wide. The picture
description model, the embedder, the reranker and the chat model all receive
that image. A new width reaches a stored recording when it is ingested again
with `force` (`add-src --force`).

A search result from a recording shows one line per text item, each starting
with its time, such as `[00:00:11] Introducing …`, and each frame it attaches
as a `[00:00:12] (frame)` line among them. The times count against
`search.max_context_chars`. A search result from a transcript carries up to four of the frames shown while
it is spoken, spread over its time range, and a citation of it records them.
Each frame is also its own chunk, found by its image.

Frames are never described, whatever `pictures` says, and `rebuild
--descriptions` leaves recordings alone.

#### Stored recordings

With `storage.store_originals` (default true), an ingested audio or video file
is stored verbatim as its document's original, in the `documents` table, and the
subtitles read beside it with it. It takes the file's own size, on top of the
frames. A recording is read by byte range only: `get_original` and the visual
grounding paths return none for one. An existing database gains the subtitles
column with `haiku-rag migrate`.

`view` decodes its frames from a stored video file: eight at even times across
the part of the window inside the recording, fewer in a window only a few
milliseconds wide, at `max_width` (1280 when `processing.media` is unset). Each joins the
result of the chunk whose time holds it, or of the chunk nearest in time. When decoding fails or takes more
than 60 s, `view` shows the frames sampled at ingest and says why. A cited
decoded frame is decoded again when it is shown, so a process showing such a
citation needs `ffmpeg`: the published slim image and the web app's backend
image include it. The MCP server has no `view` and never cites a decoded frame.
A full `rebuild` converts a recording again from its stored file and subtitles,
and re-chunks a recording as stored when its file or subtitles change while it
converts. `rebuild --descriptions` re-chunks and re-embeds recordings, as
`--rechunk` does, and describes nothing in them.

`import_document(original=, original_subtitles=)` and `DocumentImport` store
the file of an imported recording and its subtitles. The import is refused
unless the document is a recording converted from those bytes (its
`origin.binary_hash`) and its `origin.filename` has an audio or video suffix. A
source ingest whose `after_convert` hook returns a structure that fails the same
check stores the document without its file and logs a warning. A write that
replaces the structure keeps the stored file while the new structure names it
(see [Storage](storage.md)). A recording without a stored file, an audio
recording included, shows the frames sampled at ingest, and a full `rebuild`
re-chunks it. `rebuild --originals` does not store recordings. A recording on
LanceDB Cloud is stored the way any original is there, a path that is
untested.

`conversion_timeout` bounds the conversion of a recording, and a recording
longer than a few minutes may need a larger one. A conversion that times out
stops its ffmpeg processes, scene detection and transcription requests, and the process converts the next document normally.

### Chunking strategies

`chunker_type` picks the docling chunker for documents. An audio or video
transcript is joined into one text and split by the hybrid chunker of the
configured `chunker` whatever `chunker_type` names, so chunks end between
sentences wherever the transcript punctuates them. A chunk spanning more
than 30 seconds is split between items into pieces of at most 30 seconds, and
an item longer than that is a chunk of its own. A chunk references the text
items covered by its text, and takes its time from them.

- `hybrid` (default): docling's `HybridChunker`. Starts from the document's structure, splits items longer than `chunk_size` tokens of `chunking_tokenizer`, and with `chunking_merge_peers` merges undersized neighbours under the same headings.
- `hierarchical`: docling's `HierarchicalChunker`. One chunk per document item (paragraph, list, table), with no token limit, so `chunk_size` does not apply.

### Chunk size

```yaml
processing:
  chunk_size: 256                # Maximum tokens per chunk
```

`chunk_size` applies to the `hybrid` chunker and to transcripts. How much surrounding content a search result carries is set in `search`, see [Search settings](qa.md#search-settings).

### Table serialization

Control how tables are represented in chunks:

```yaml
processing:
  chunking_use_markdown_tables: false  # Default: narrative format
```

- `false`: Tables as narrative text ("Value A, Column 2 = Value B")
- `true`: Tables as markdown (preserves table structure)

### Automatic title generation

Enable automatic title generation during document ingestion:

```yaml
processing:
  auto_title: true
  title_model:
    provider: ollama
    name: qwen3.8
    thinking: false
```

When `auto_title` is enabled, haiku.rag attempts to extract a title for each document during ingestion using a two-tier approach:

1. **Structural extraction** (free, no model calls): Scans the DoclingDocument for semantic labels (HTML `<title>` tags, `<h1>` headings, PDF title blocks, and section headers)
2. **LLM fallback**: When no structural title is found (e.g., plain text), generates a title using the configured `title_model`

Priority order: HTML `<title>` (furniture layer) → h1/PDF title (body layer) → first section header → LLM generation.

With `title_source: llm`, every title comes from `title_model`, which reads the first 2,000 characters of the document's Markdown. Use it when the structure gives poor titles, as in PDFs with a header or a heading that does not name the document:

```yaml
processing:
  auto_title: true
  title_source: llm
```

Explicit titles passed via `title=` parameter always take precedence and are never overridden. When updating documents, existing titles are preserved. Auto-generation only applies to untitled documents.

To generate titles for existing untitled documents, use [`rebuild --title-only`](../cli.md#rebuild). To replace every title, titles set by hand included, use `rebuild --retitle`.

### PDF embedded attachments

A PDF can carry other files inside it via the `/EmbeddedFiles` table (signed memos, appendices, supporting documents). With `extract_pdf_attachments: true` (the default), each embedded file is ingested as a separate Document linked to the wrapper through `metadata.parent_uri`:

```yaml
processing:
  extract_pdf_attachments: true
```

```python
# After ingesting a PDF with two attachments:
parent = await client.create_document_from_source("/path/to/parent.pdf")
children = await client.list_documents(
    filter=f"metadata LIKE '%\"parent_uri\": \"{parent.uri}\"%'"
)
# children: 2 Documents, each with parent.uri in metadata.parent_uri,
# URIs like file:///path/to/parent.pdf#attachment=memo.pdf
```

Behavior:

- Children carry the standard ingest metadata (`content_type`, `md5`) plus `parent_uri`, and no `source_id`. Under the [ingester](../ingester/index.md#metadata-providers), a source's metadata provider adds its keys to each child too.
- Re-ingesting the wrapper reconciles its current attachment set against existing children: new files are added, changed bytes update in place, and dropped names are deleted.
- `delete_document(parent_id)` cascades through `parent_uri` and removes all children.
- `delete_document(child_id)` raises `AttachmentDeletionError` while the parent is stored. Delete the parent, or remove the file from the PDF and re-ingest it.
- `parent_uri` is set by attachment extraction only. It is stripped from caller metadata and kept across `update_document`.
- Nested attachments (a PDF whose attachment is itself a PDF with attachments) recurse up to 3 levels. Deeper chains log a warning and skip.
- Attachments whose extension or content type the converter does not support log a warning and are skipped without aborting the rest of the set. Audio and video attachments are skipped the same way, also with `processing.media` set.
- An attachment refused by `docling-local`, such as a MathML `.xml` file, or with an undetectable text encoding, logs a warning and is skipped the same way.
- Under `docling-serve`, an attachment that fails to convert fails its PDF, a MathML `.xml` file included. docling-serve reports a refused file with the same error as a failure of the server. An undetectable text encoding is still skipped.

Set `extract_pdf_attachments: false` to ingest only the wrapper.

## Continuous ingestion

For automatic ingestion of local directories, S3 buckets, or HTTP
sources (with filtering, retries, and a dead-letter queue), see the
[Ingester](../ingester/index.md) page.
