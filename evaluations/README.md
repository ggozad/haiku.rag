# haiku.rag evaluations

The benchmark harness for haiku.rag. It builds an evaluation database per dataset, scores retrieval, and runs every question end to end through the RAG capability, scoring answer accuracy and citations. It is a workspace package of this repository and is not published to PyPI. Results and the scoring methodology are on the [Benchmarks](https://ggozad.github.io/haiku.rag/benchmarks/) page.

## Installation

Runs use the full haiku.rag install, docling included. From the repository root:

```bash
uv sync --all-packages
uv run evaluations --help
```

## Datasets

| Key | Benchmark | Database | QA scored by | Retrieval metrics | Pair key | Reference config |
|---|---|---|---|---|---|---|
| `hotpotqa` | HotpotQA | `hotpotqa.lancedb` | judge | MAP | `question_id` | `hotpotqa.yaml` |
| `frames` | FRAMES | `frames.lancedb` | judge | MAP | `question_id` | `frames.yaml` |
| `orb_text` | OpenRAG Bench | `open_rag_bench_text.lancedb` | judge | MAP | `query_id` | `orb_text.yaml` |
| `orb_multimodal` | OpenRAG Bench | `open_rag_bench_multimodal.lancedb` | judge | MAP | `query_id` | `orb_multimodal.yaml` |
| `orb_multimodal_nemotron` | OpenRAG Bench | `open_rag_bench_multimodal_nemotron.lancedb` | judge | MAP | `query_id` | `orb_multimodal_nemotron.yaml` |
| `t2_finqa` | T²-RAGBench FinQA | `t2_ragbench_finqa.lancedb` | numeric match | MAP | `id` | `t2_finqa.yaml` |
| `t2_tatdqa` | T²-RAGBench TAT-DQA | `t2_ragbench_tatdqa.lancedb` | numeric match | MAP | `id` | `t2_finqa.yaml` |
| `mtrag_clapnq` | MTRAG ClapNQ | `mtrag_clapnq.lancedb` | judge, refusal | Recall@5/10, nDCG@5/10, MAP | `task_id` | `mtrag_clapnq.yaml` |
| `mtrag_clapnq_rewrite` | MTRAG ClapNQ | `mtrag_clapnq.lancedb` | judge, refusal | Recall@5/10, nDCG@5/10, MAP | `task_id` | `mtrag_clapnq.yaml` |
| `mtrag_clapnq_live` | MTRAG ClapNQ | `mtrag_clapnq.lancedb` | judge per turn | none | `conversation_id` | `mtrag_clapnq.yaml` |
| `mtrag_clapnq_live_uncompacted` | MTRAG ClapNQ | `mtrag_clapnq.lancedb` | judge per turn | none | `conversation_id` | `mtrag_clapnq.yaml` |

Reference configs are in `evaluations/configs/`. Every QA run also scores citations (`cited_map`).

- `hotpotqa`: the distractor validation split, 7,405 questions with two gold documents each.
- `frames`: 822 of FRAMES' 824 questions over a fixed corpus of the 2,500 linked Wikipedia articles. Two questions are excluded because they link a deleted article. The articles are fetched from the Wikipedia REST API at their current revision with navigation removed, and the revision id and fetch date are kept in the article cache. The gold answers date from 2024 revisions and may no longer match the current articles.
- `orb_text` embeds with `qwen3-embedding:4b` (2560) and puts VLM picture descriptions in the chunk text. `orb_multimodal` (`qwen3-vl-embedding-8b`, 4096) and `orb_multimodal_nemotron` (`nvidia/llama-nemotron-embed-vl-1b-v2`, 2048) embed pictures and text in one vector space.
- `t2_finqa`, `t2_tatdqa`: financial-report questions with numeric answers, scored by `NumberMatchEvaluator` (relative tolerance 0.01). No judge runs.
- The four MTRAG keys share one database of 183,408 ClapNQ passages, with 208 retrieval queries and 224 generation tasks.
  - `mtrag_clapnq` retrieves with the last user turn as written. It answers each task after replaying the reference conversation before it as message history, and the judge sees the conversation as a transcript. Citation MAP is scored on the turns with gold passages, refusal precision and recall against the answerability labels.
  - `mtrag_clapnq_rewrite` retrieves with the human standalone rewrites.
  - `mtrag_clapnq_live` replays each conversation through one capability session, carrying the model's own answers, tool history and state, with `EvidenceCompactionCapability` registered. It reports per-turn outcomes with micro (per turn) and macro (per conversation) aggregates.
  - `mtrag_clapnq_live_uncompacted` is the same replay without compaction.

### Registering a dataset

Another package adds a dataset by registering a `DatasetSpec` under the `haiku.rag.evaluations.datasets` entry-point group:

```toml
[project.entry-points."haiku.rag.evaluations.datasets"]
my_dataset = "my_package.datasets:MY_DATASET_SPEC"
```

`evaluations run my_dataset` then loads that spec. Entry points are read from the metadata of installed distributions, so the package has to be installed. Being importable is not enough. The entry-point name is the dataset key, matched case-insensitively. A built-in dataset with the same key takes precedence. Only the requested entry point is imported. `download all` and `upload all` cover the built-in datasets only.

## Running a benchmark

```bash
uv run evaluations run hotpotqa                              # build the database, then retrieval and QA
uv run evaluations run hotpotqa --skip-db                    # use the database as it is
uv run evaluations run hotpotqa --skip-db --skip-retrieval   # QA only
uv run evaluations run hotpotqa --skip-db --limit 10 --name smoke
```

Without `--skip-db`, the run first populates the dataset's database. A document already stored with its chunks is skipped, so an interrupted build resumes.

| Option | Effect |
|---|---|
| `--config PATH` | The `haiku.rag.yaml` to use. Without it, `./haiku.rag.yaml`, then the user config directory, then the defaults |
| `--db PATH` | The database path. Default: `evaluations/dbs/<database>` in the haiku.rag data directory |
| `--skip-db` | Do not populate the database |
| `--skip-retrieval`, `--skip-qa` | Skip one benchmark |
| `--limit N` | Keep the first N questions of each benchmark's dataset. Live MTRAG counts conversations |
| `--name NAME` | Name the run. A file name: letters, digits, dot, dash and underscore. Default `<key>_qa_evaluation` and `<key>_retrieval_evaluation` |
| `--filter CLAUSE`, `-f CLAUSE` | Restrict every benchmark search, see [Restricting the corpus](#restricting-the-corpus) |
| `--filter-ids PATH` | Run only the QA cases with ids listed in the file, one per line. Retrieval is unaffected |
| `--multimodal-only` | Retrieval only: keep the queries whose source type includes an image (OpenRAG Bench) |
| `--vacuum-interval N` | Vacuum every N documents while populating. Default 100 |
| `--results DIR` | Directory for the per-case result file. Default `evaluations/results/` in the haiku.rag data directory |
| `--resume FILE` | Resume a run from its result file, partial or final, see [Resuming a run](#resuming-a-run) |
| `--rejudge FILE` | Judge the answers stored in a result file again, see [Judging stored answers again](#judging-stored-answers-again) |
| `--no-telemetry` | Run without Logfire |

QA cases run one at a time, so a run's length is the number of cases times the mean case time. A `--limit` prefix checks the wiring and is a poor estimate of the full run's case time.

### Models

The capability runs on `qa.model` and the judge on `evaluations.judge`, both from the config. Without `evaluations.judge`, the judge is `ollama:qwen4`. Every reference config of a judged dataset carries the same judge block, and `evaluations/tests/test_reference_configs.py` keeps it identical across them. The reference configs name vLLM endpoints at `http://vllm:<port>`. Point their `base_url`s at your own OpenAI-compatible servers.

A case sends all its judge calls at once: the verdict, the refusal check and one call per answer fact. `evaluations.judge_max_concurrency` caps how many one run has in flight, and the reference configs set it to 4. It changes no verdict, so `config_hash` leaves it out and the metadata records it as `judge_max_concurrency`.

### Faster judging with a System One model

`evaluations.system_one` puts a [System One](https://typesafe.ai/blog/introducing-system-one-models-and-jev) model in front of the judge. It is optional and off by default, and no published benchmark uses it. A System One model returns a probability instead of generated text.

Each answer goes to the decision model first, with the question, the expected answer and the generated answer as its state and the rubric as its question. At a probability of 0.8 or more the answer passes, and below 0.2 it fails, with no call to the judge. The judge in `evaluations.judge` decides everything in between, every case the endpoint fails on, and gold-prefix conversation cases. Live conversation runs do not use the model, and say so when the block is set. The run asks the model the judge's question before the first case and stops if it does not answer.

TypeSafe's hosted Jev is reached on its `/v1/systemone` API and reads the key from `TYPESAFE_API_KEY`:

```yaml
evaluations:
  system_one:
    model: jev-1.13.0
```

Set `model` explicitly: when it is unset, the TypeSafe SDK sends `jev-latest`.

[Tev1 4B](https://huggingface.co/togethercomputer/Tev1-4B-experimental) is an open decision model from Together AI that runs on Ollama or vLLM. With `provider` set, the judge asks it on the OpenAI-compatible chat API in Tev1's own format, reads the probability from the answer letter's logprobs, and averages the two orders of the yes and no options. Each answer takes two requests, and no key is needed.

On Ollama 0.35 or later, the measurements used digest `cef45ef93cf6`:

```bash
ollama pull tev1:4b
```

```yaml
evaluations:
  system_one:
    provider: ollama
    model: tev1:4b
```

On vLLM, the measurements used revision `0b7becf` with vLLM 0.29:

```bash
vllm serve togethercomputer/Tev1-4B-experimental \
  --revision 0b7becf017daa0e5eb222f8ce7483c8c8259c52f \
  --served-model-name tev1-4b --max-num-seqs 256
```

vLLM refuses to start when `--max-num-seqs` exceeds the cache blocks it can give the model's linear-attention layers. 256 fit at `--gpu-memory-utilization 0.22` on a 96 GB GPU, and the default of 1024 did not.

```yaml
evaluations:
  system_one:
    provider: vllm
    base_url: http://localhost:8000
    model: tev1-4b
```

Tev1 was trained on prompts of up to 2,048 tokens. Its Ollama model sets a context of 2,050 and rejects longer prompts, which the judge then decides: 8 of 3,043 ORB answers and 8 of 797 FRAMES answers. On vLLM the prompt limit is `--max-model-len`.

Ollama's own `/v1/systemone` API also serves `tev1:4b`, but it renders its own prompt and rejects the judge's list criteria. Use `provider: ollama`.

The table compares each gated judge with Qwen3.8 alone on `orb_multimodal_nemotron` and `frames` answers. Three independent labellers, one reviewer and two LLMs, decided the cases with differing verdicts without knowing which judge gave which verdict. Tev1 on vLLM served bf16 weights on a CUDA GPU, and on Ollama its Q8_0 build on Apple silicon. The two gave the same verdict on 3,033 of 3,035 ORB answers and 788 of 789 FRAMES answers.

| Endpoint | Dataset | Cases | Decided alone | Pass rate (Qwen3.8 → gated) | Changed verdicts | Qwen3.8 right / gated right |
|---|---|---|---|---|---|---|
| Jev 1.13.0 | ORB | 3,043 | 90.0% | 96.39% → 96.09% | 9 | 6 / 3 |
| Jev 1.13.0 | FRAMES | 797 | 94.9% | 90.97% → 90.97% | 2 | 0 / 2 |
| Tev1 4B, vLLM | ORB | 3,043 | 92.7% | 96.39% → 96.39% | 6 | 2 / 4 |
| Tev1 4B, vLLM | FRAMES | 797 | 96.7% | 90.97% → 90.59% | 5 | 2 / 3 |
| Tev1 4B, Ollama | ORB | 3,043 | 92.9% | 96.39% → 96.39% | 8 | 3 / 4 (one not adjudicated) |
| Tev1 4B, Ollama | FRAMES | 797 | 96.6% | 90.97% → 90.72% | 6 | 2 / 4 |

All 9 of Jev's ORB changes are fails below 0.2 on answers Qwen3.8 passed (McNemar exact p = 0.004), so a Jev-gated ORB run reads lower than Qwen3.8 alone. Tev1's changes go both ways. The splits of who was right rest on 2 to 9 cases per row and are too small to rank the endpoints. Neither model is deterministic between runs: replaying 390 labelled cases moved up to 11 across a band edge for Jev, and vLLM's batching moves Tev1's probabilities by up to 0.03, so a gated run does not reproduce verdict for verdict.

Result rows record `judge_decided_by` (`system_one`, `fallback`, `fallback_on_error` or `fallback_conversation`), `judge_probability` and `system_one_model`, and the run prints the count of each. A gated run and an ungated run of the same system differ by the judge as well, so they do not form a null pair, and `evaluations pair` warns when only one of its two files was gated or when they were gated by different models.

## Run identity and telemetry

A run prints the code revision and the config hash when it starts:

```
Code: 56bb99b1828efc9ba9741b819e424aff80f36c50 | config hash: cd96ca0b1836de767771f0a220023cd48533a57242865f88870c5063f40a285f
```

The same values are in the run's experiment metadata, with the corpus fingerprint and the settings that change results:

- `git_sha`, `git_dirty` (untracked files ignored) and `config_hash`, the SHA-256 of the resolved `AppConfig` without `evaluations.judge_max_concurrency`.
- `db_path`, `db_documents`, `db_chunks`, `db_embedder_provider`, `db_embedder_model`, `db_embedder_dim`, `db_version`, and `db_written_at`, the newest table version time. All are None when `lancedb.databases` places the databases.
- The embedder, reranker, chunk size, `search_limit`, `max_context_chars`, `qa_max_searches`, `qa_max_executions`, `sandbox_code_timeout`, `sandbox_max_output_chars`, `document_filter` and `pair_key`.
- `judge_*` and, on a QA run, `capability_*`: provider, model, temperature, max tokens, thinking and `extra_body`.

Runs send spans to Logfire under `service_name = 'evals'`. A run refuses to start when Logfire finds no token, from `LOGFIRE_TOKEN` or a credentials file. `--no-telemetry` runs without Logfire, and the result file is then the only record of the run.

## Per-case results

A QA run writes one JSON line per case to `<results dir>/<name>.<trace id>.jsonl`, and prints the path at the end. Each row holds the case name, the pairing key, the verdict, whether the answer cited anything, `cited_map`, the abort flag, the trace id, the answer, the judge's reason, the per-case attributes, the task duration and the run id. A run gated by `evaluations.system_one` also records which model decided each verdict, the probability and the served model.

While the run is in progress, rows are appended to `<name>.<run id>.partial.jsonl`, so a killed run keeps the cases it completed. The run id keeps concurrent runs of one name apart, and a result file is never overwritten. Each run also writes its metadata to `<run id>.run.json` in the same directory. Live MTRAG runs write no file.

### Resuming a run

`--resume FILE` reruns the cases of `FILE` that were aborted or got no verdict and keeps the rest, then writes a new result file holding every case. Each row keeps the trace id and run id of the run that produced it. Pass the same dataset, config, `--limit` and `--filter-ids` as the interrupted run. The run refuses to start when:

- any run whose rows `FILE` holds differs from this one in code revision, config hash, database fingerprint (every database `lancedb.databases` places, by name, at its tag; a remote database records its URI only, so its contents are not compared), dataset, filter, pairing key or rejudged file, or ran with uncommitted changes
- the checkout has uncommitted changes
- a row of `FILE` falls outside this run's cases, or every case already has a verdict
- `FILE` has rows without a run id, or a run's `.run.json` is missing

The run copies the `.run.json` of every kept run into its results directory and prints the pass count over the whole resumed file. Live MTRAG runs cannot resume.

### Judging stored answers again

`--rejudge FILE` scores the answers stored in `FILE` with the configured judge and evaluators, and writes a new result file. It runs no capability, population or retrieval. Each case gets its stored answer and attributes back, so `cited_map` and the other attribute-based scores come out as before, and only the verdicts can move. Rows without an answer are left out. Cases run side by side up to `evaluations.judge_max_concurrency`. Pass the dataset of the original run. `evaluations pair` then compares the two judges on identical answers, and the metadata records the file as `rejudged_from`.

The per-case attributes are counted from the message history:

- `n_searches`: distinct search queries, with every in-code `search()` filed under one `_sandbox` key.
- `n_search_calls`, `n_sandbox_search_calls`, `n_rejected_searches` (search budget spent), `n_failed_tools`, `n_executions` and `n_requests`.
- `cited_uris`, `cited_chunk_ids` and `searched_uris`.
- `citation_status`: `grounded`, `ungrounded` (the model called `cite([])`) or `missing`.

## Comparing two runs

```bash
uv run evaluations pair <treated>.jsonl <baseline>.jsonl
```

`pair` joins two result files on each case's pair key and prints, for each run, accuracy, floor, cite rate, mean `cited_map`, aborts and unjudged cases. It then prints the discordant counts with the exact McNemar p-value, the sign test on `cited_map`, and the smallest discordant split the exact test would reject. It refuses a file with a missing or duplicate key and two files with no case in common. It warns when only one file comes from a run gated by `evaluations.system_one`, or when the two runs used different System One models.

A comparison measures one change only when everything else matches:

- The same database file, unchanged between the runs. Rebuilding, re-embedding or migrating a database starts a new baseline, and so does adding a vector index, which makes vector search approximate.
- One code revision, or two whose difference is the change under test. Check `git_sha` and `git_dirty` on both runs.
- The same judge. A run gated by a System One model and an ungated run differ by the judge as well.
- The same `--filter`, or none on both.

Two runs of identical code and config answer some cases differently: the capability model samples, and vLLM batching reorders near-tied embedder and reranker scores. A null pair, the same arm run twice, measures that noise. Read a difference against it, and against the smallest significant split in the output of `pair`. Accuracy over judged cases excludes aborted cases, so report the floor, passed over all cases, beside it.

## Restricting the corpus

When a database holds several corpora and a dataset's questions come from one, `--filter` restricts every benchmark search to it. It takes the same SQL `WHERE` clause as `haiku-rag search --filter`, over the document columns `id`, `uri`, `title`, `created_at`, `updated_at` and `metadata`. Each dataset writes its own URIs: `orb_text` uses arXiv ids such as `2407.01528v3`, `hotpotqa` page titles.

```bash
uv run evaluations run orb_text --skip-db --filter "uri LIKE '2407%'"
```

`metadata` is stored as a `json.dumps` string with no subfield access, so match the serialized pair, including the space after the colon:

```bash
uv run evaluations run orb_text --skip-db --filter "metadata LIKE '%\"corpus\": \"orb_text\"%'"
```

The clause applies to the retrieval benchmark and to every search by the capability during QA, and is recorded as `document_filter`. It restricts searches only: a run without `--skip-db` still populates the full corpus.

## Databases

Evaluation databases are stored under `evaluations/dbs/` in the haiku.rag data directory:

- Linux: `~/.local/share/haiku.rag/evaluations/dbs/`
- macOS: `~/Library/Application Support/haiku.rag/evaluations/dbs/`
- Windows: `C:/Users/<USER>/AppData/Roaming/haiku.rag/evaluations/dbs/`

Pre-built databases are on HuggingFace, in `ggozad/haiku-rag-eval-dbs`:

```bash
uv run evaluations download hotpotqa
uv run evaluations download all
uv run evaluations download hotpotqa --force   # overwrite a local copy
```

A database opens only against the embedder recorded in it, so run a downloaded database with `--skip-db` and its reference config:

```bash
uv run evaluations run orb_multimodal_nemotron --skip-db --config evaluations/configs/orb_multimodal_nemotron.yaml
```

`evaluations upload <key|all>` replaces the hosted copy and needs write access to the HuggingFace repository.

### Multiple databases

With [`lancedb.databases`](https://ggozad.github.io/haiku.rag/configuration/multiple-databases/) configured, `evaluations run <key> --skip-db` benchmarks the configured set, and results and citations keep each database's name. A configured set of one takes the same path. Population writes one database, so it runs only without `lancedb.databases`, and `--db` beside a configured set is an error.

## Debugging runs in Logfire

The `debug-evals` skill in `.claude/skills/` gives Claude Code ready-made Logfire queries over the `evals` service: recent runs, per-case pass rate and `cited_map`, failing and slowest cases, and the agent activity inside one case.
