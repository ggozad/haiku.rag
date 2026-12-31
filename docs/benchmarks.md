# Benchmarks

haiku.rag is evaluated on EnterpriseRAG-Bench, OpenRAG Bench (ORB), FRAMES, MTRAG, HotpotQA and T²-RAGBench. Retrieval, QA accuracy and citation retrieval are scored as described in [Methodology](#methodology).

## Results

Every haiku.rag result on this page is from v0.117.0. `Qwen4-35B-A3B-FP8` at `reasoning_effort: low` judges the answers, so the Qwen4 rows are self-judged. T²-RAGBench is scored by numeric match, without a judge.

### Retrieval

Every run reranks with `nvidia/llama-nemotron-rerank-vl-1b-v2`.

| Dataset | Embedder | Queries | Metric | Score |
|---------|----------|--------:|--------|------:|
| [EnterpriseRAG-Bench](#enterpriserag-bench) | embeddinggemma-2 | 470 | Recall@10 | 0.7908 |
| [ORB](#openrag-bench-orb) | llama-nemotron-embed-vl-1b-v2 | 3,045 | MAP | 0.9918 |
| [FRAMES](#frames) | llama-nemotron-embed-vl-1b-v2 | 822 | MAP | 0.5908 |
| [MTRAG](#mtrag-clapnq) | qwen3-embedding-4b | 208 | Recall@10 | 0.5983 |
| [HotpotQA](#hotpotqa) | qwen3-embedding-4b | 7,405 | MAP | 0.8737 |
| [T²-RAGBench](#t2-ragbench-finqa) | qwen3-embedding-4b | 8,281 | MAP | 0.9275 |

### QA accuracy and citations

Each dataset uses the embedder of its retrieval row and the same reranker.

| Dataset | Model | Cases | QA accuracy | Mean `cited_map` | Median time per case |
|---------|-------|------:|------------:|-----------------:|---------------------:|
| [EnterpriseRAG-Bench](#enterpriserag-bench) | NemoChonk-Nano-95B | 500 | 0.942 | 0.900 | 27 s |
| | Inkling-2-Mini | 500 | 0.908 | 0.860 | 22 s |
| | Qwen4-35B | 500 | 0.892 | 0.854 | 9 s |
| [ORB](#openrag-bench-orb) | Qwen4-35B | 3,045 | 0.968 | 0.989 | 6.4 s |
| | Inkling-2-Mini | 3,045 | 0.965 | 0.989 | 9.2 s |
| [FRAMES](#frames) | Qwen4-35B | 822 | 0.906 | 0.793 | 7.5 s |
| | Inkling-2-Mini | 822 | 0.901 | 0.809 | 11.7 s |
| [MTRAG](#mtrag-clapnq), gold-prefix | Qwen4-35B | 224 | 0.879 | 0.509 | 5 s |
| | Inkling-2-Mini | 224 | 0.826 | 0.478 | 5 s |
| [HotpotQA](#hotpotqa) | Qwen4-35B | 7,405 | 0.957 | 0.932 | 3.0 s |
| [T²-RAGBench](#t2-ragbench-finqa) | Qwen4-35B | 8,281 | 0.767 | 0.940 | 3.3 s |

NemoChonk's lead on EnterpriseRAG-Bench is significant against Inkling (exact McNemar p = 0.006) and Qwen4 (p < 0.001), and so is Qwen4's lead over Inkling on MTRAG (p = 0.017). The Qwen4 and Inkling accuracies on EnterpriseRAG-Bench, ORB and FRAMES do not differ significantly.

### Models

| Model | Served by | Sampling and reasoning |
|-------|-----------|------------------------|
| `Qwen4-35B-A3B-FP8` | vLLM | temperature 1.0, `top_p` 0.95, `top_k` 20, `reasoning_effort: high` |
| `Inkling-2-Mini` | vLLM, fp8 KV cache, DSpark speculative decoding | server defaults |
| `NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp` | oMLX 0.8.7 on an Apple M5 Ultra, multi-token prediction | temperature 1.0, `top_p` 1.0, `min_p` 0.005, `reasoning_effort: high` |

Every model runs with `max_tokens` 32768. vLLM serves the embedders and the reranker. The Qwen4 rows ran the reference configs in [`evaluations/configs/`](https://github.com/ggozad/haiku.rag/tree/main/evaluations/configs), and the other rows change only the `qa.model` block.

The EnterpriseRAG-Bench database has an IVF_PQ vector index. The other datasets are searched with exact brute-force kNN. For the effect of an index, see [Vector indexing](configuration/storage.md#vector-indexing).

## Datasets

### EnterpriseRAG-Bench

[EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench) is Onyx's benchmark of one synthetic company's internal knowledge: 511,962 documents across Slack, Gmail, Jira, Confluence, Google Drive, Linear, HubSpot, Fireflies and GitHub, and 500 questions in 10 types, including near-duplicate documents whose facts conflict and questions with no answer in the corpus. Each question has a gold answer, a list of answer facts and its gold documents. The 30 questions without gold documents are not scored for retrieval.

Its headline score is the mean over questions of correctness × completeness: completeness is the fraction of answer facts supported by the answer, and counts only when the answer is judged correct. haiku.rag reports it as `erb_score`. `AnswerFactsJudge` judges completeness with Onyx's own fact prompt.

| Model | QA accuracy | Mean completeness | Mean `erb_score` |
|-------|------------:|------------------:|-----------------:|
| NemoChonk-Nano-95B | 0.942 | 0.922 | 0.905 |
| Inkling-2-Mini | 0.908 | 0.907 | 0.889 |
| Qwen4-35B | 0.892 | 0.896 | 0.867 |

#### Leaderboard

The leaderboard scores answers with Onyx's scorer (`metrics_based_eval`) judged by GPT-5.4. Its headline is the same correctness × completeness as `erb_score`, with completeness from the same fact prompt, but correctness comes from Onyx's own prompt, citation markers are stripped before judging, and questions without an answer are skipped. To score a run, convert its per-case results file into Onyx's `answers.jsonl` and score it from a checkout of [their repository](https://github.com/onyx-dot-app/EnterpriseRAG-Bench). With the reference config:

```bash
cd evaluations
uv run evaluations download enterprise_rag
uv run evaluations run enterprise_rag --skip-db --config configs/enterprise_rag.yaml
uv run python scripts/build_erb_submission.py \
    ~/.local/share/haiku.rag/evaluations/results/<name>.<trace>.jsonl \
    ../EnterpriseRAG-Bench/answers.jsonl \
    --uuid-index ../EnterpriseRAG-Bench/generated_data/uuid_index.json

cd ../EnterpriseRAG-Bench
LLM_PROVIDER=openai LLM_MODEL_NAME=gpt-5.4 LLM_API_KEY=... \
    python -m src.scripts.answer_evaluation.metrics_based_eval \
    --answers-file answers.jsonl --results-file results.json \
    --updated-questions-file questions_updated.jsonl --parallelism 16 < /dev/null
```

The scorer judges with OpenAI's Responses API. To judge with a local model, set `OPENAI_BASE_URL` to a server that serves that API (vLLM does) and name its model in `LLM_MODEL_NAME` and `CHEAP_LLM_MODEL_NAME`. It reuses an existing `--updated-questions-file`, so give each run its own. A cited document missing from its index opens an interactive prompt, which `< /dev/null` turns into an error. `build_erb_submission.py --uuid-index` checks for that first.

### OpenRAG Bench (ORB)

[OpenRAG Bench](https://huggingface.co/datasets/vectara/open_ragbench) is arXiv papers with multimodal question-answer pairs, text-based and image-based, over figures, charts and diagrams. Each query maps to one relevant document.

The embedder and the reranker are multimodal: pictures and text share one vector space, and no VLM describes the pictures at ingest. See [Picture handling](configuration/processing.md#picture-handling).

### FRAMES

[FRAMES](https://huggingface.co/datasets/google/frames-benchmark) is Google's multi-hop QA benchmark: 824 questions, each grounded in 2 to 23 Wikipedia articles, with temporal, numerical and tabular reasoning. The runs evaluate 822 of them over a fixed corpus of the 2,500 linked articles, and leave out 2 questions with a deleted article. FRAMES has no official evaluation setup. A fixed corpus with agentic retrieval and judged accuracy corresponds to the paper's multi-step retrieval setting, where [the paper](https://arxiv.org/abs/2409.12941) reports 0.66 with Gemini-Pro-1.5 (0.729 given the gold articles). The gold answers match the 2024 revisions of the articles, and the corpus holds later ones, so some gold answers may be out of date.

MAP is computed over 5 chunks, so it cannot reach 1 on a question with more than 5 gold articles. `cited_map` drops for every gold article missing from the citations.

### MTRAG (ClapNQ)

[MTRAG](https://github.com/IBM/mt-rag-benchmark) is IBM's multi-turn RAG benchmark: human-written conversations with per-turn answerability labels and binary relevance judgments. The ClapNQ (Wikipedia) domain has 183,408 passages, 29 conversations, 224 turns and 208 retrieval queries.

Four dataset keys share one database:

- `mtrag_clapnq` retrieves with the last user turn as written, and answers each turn after replaying the reference conversation before it.
- `mtrag_clapnq_rewrite` retrieves with the human standalone rewrites.
- `mtrag_clapnq_live` replays whole conversations through one capability session, carrying the model's own answers, tools and state, with `EvidenceCompactionCapability` registered. It is the only evaluation where compaction acts.
- `mtrag_clapnq_live_uncompacted` is the same replay without compaction.

#### Retrieval (Recall@k / nDCG@k)

These scores are comparable with [IBM's published results](https://github.com/IBM/mt-rag-benchmark/tree/main/mtrag-human/retrieval_tasks). Elser is IBM's strongest reported retriever.

| Retriever | Queries | R@5 | R@10 | nDCG@5 | nDCG@10 |
|-----------|---------|----:|-----:|-------:|--------:|
| Elser (IBM) | lastturn | 0.49 | 0.58 | 0.45 | 0.49 |
| `haiku.rag` | lastturn | 0.496 | 0.598 | 0.473 | 0.516 |
| Elser (IBM) | rewrite | 0.52 | 0.64 | 0.48 | 0.54 |
| `haiku.rag` | rewrite | 0.531 | 0.660 | 0.500 | 0.555 |

#### Live conversations

| Model | Compaction | Turns | Accuracy per turn | Accuracy per conversation | Mean `cited_map` |
|-------|------------|------:|------------------:|--------------------------:|-----------------:|
| Qwen4-35B | on | 224 | 0.817 | 0.820 | 0.468 |
| Qwen4-35B | off | 224 | 0.853 | 0.856 | 0.464 |
| Inkling-2-Mini | on | 224 | 0.830 | 0.836 | 0.463 |
| Inkling-2-Mini | off | 224 | 0.817 | 0.821 | 0.468 |

With compaction, Qwen4 passes 8 fewer turns and Inkling 3 more. Neither difference has been tested for significance.

Gold-prefix and live runs answer different judge questions, so their accuracies are not comparable. QA accuracy uses haiku.rag's judge and rubric and is not comparable with IBM's generation metrics. `cited_map` is over the 208 turns with gold passages, and averaged per conversation on live runs.

### HotpotQA

[HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa) is multi-hop QA over Wikipedia: each question combines facts from two paragraphs, among distractor paragraphs. The distractor validation split has 7,405 questions over about 66k paragraphs, two gold documents per question.

### T²-RAGBench (FinQA) { #t2-ragbench-finqa }

[T²-RAGBench](https://huggingface.co/datasets/G4KMU/t2-ragbench) turns financial-report QA into context-independent questions with short numeric answers and one gold document each. The FinQA subset is 2,789 single-page PDFs and 8,281 questions. QA is scored by numeric match, not by a judge: `NumberMatchEvaluator` compares the numbers on the answer's `ANSWER:` line with the gold value within relative tolerance 0.01, ignoring sign and accepting ×100 and ×1000 scale differences in either direction.

## Methodology

### Retrieval metrics

The retrieval benchmark runs one search per question through the configured search stack, with the reranker when one is configured and without context expansion. It keeps the top 5 chunks, 10 for EnterpriseRAG-Bench and MTRAG, and scores the distinct documents they come from, in rank order.

**Mean Average Precision (MAP)** scores those documents against the gold `expected_uris`:

- At each relevant document's position k, precision@k is the relevant documents in the top k divided by k.
- Average precision (AP) is the sum of those precisions divided by the number of relevant documents.
- MAP is the mean AP over queries, from 0 to 1. For a single-document query it is `1/rank`.

EnterpriseRAG-Bench reports Recall@10 instead of MAP. MTRAG also reports Recall@k and nDCG@k.

### QA accuracy

A `pydantic-evals` LLM judge decides whether each answer is correct, and accuracy is the fraction judged correct. The default judge is `ollama:qwen4`, pinned so that changing the capability model does not change the judge. `evaluations.judge` in `haiku.rag.yaml` overrides it, including any OpenAI-compatible endpoint.

A dataset with its own deterministic evaluator is scored by it, and no judge runs. T²-RAGBench is the only one, with `NumberMatchEvaluator`.

A case that ends in an error gets no verdict, and accuracy is over judged cases.

### Citation retrieval

`cited_map` scores the URIs the capability registered with `cite` against the gold `expected_uris`, with the same MAP arithmetic. It comes from the same run as QA accuracy. Where retrieval MAP measures whether the retriever returned the gold document, `cited_map` measures whether the answer was grounded on it. The console also reports the cite rate, the share of cases with at least one citation, and mean citations per case.

### Comparing runs

Two runs are compared on the same cases: exact McNemar on the verdicts, the sign test on `cited_map`. Two runs of identical code and config already answer some cases differently, because the capability model samples and vLLM batching reorders near-tied scores. A small difference needs these tests. See [Comparing two runs](https://github.com/ggozad/haiku.rag/blob/main/evaluations/README.md#comparing-two-runs) in the evaluations README.

## Running evaluations

The `evaluations` CLI in the repository's `evaluations/` package runs the benchmarks, orchestrated with [`pydantic-evals`](https://github.com/pydantic/pydantic-ai/tree/main/libs/pydantic-evals). Its [README](https://github.com/ggozad/haiku.rag/blob/main/evaluations/README.md) covers installation, every dataset and option, per-case result files, comparing two runs and restricting a run to part of a database.

### Pre-built databases

Pre-built evaluation databases are on HuggingFace:

```bash
uv run evaluations download hotpotqa
uv run evaluations download all
```

| Dataset | Size |
|---------|------|
| `orb_text`: OpenRAG Bench, `qwen3-embedding:4b` with VLM picture descriptions in the chunk text | ~15.9 GB |
| `orb_multimodal`: OpenRAG Bench, multimodal `qwen3-vl-embedding-8b` | ~16.7 GB |
| `orb_multimodal_nemotron`: OpenRAG Bench, multimodal `nvidia/llama-nemotron-embed-vl-1b-v2` | ~15.2 GB |
| `t2_finqa`: T²-RAGBench FinQA, `qwen3-embedding:4b` | ~2.0 GB |
| `t2_tatdqa`: T²-RAGBench TAT-DQA, `qwen3-embedding:4b` | ~1.8 GB |
| `hotpotqa`: HotpotQA, `qwen3-embedding:4b` | ~1.2 GB |
| `frames`: FRAMES, `nvidia/llama-nemotron-embed-vl-1b-v2` | ~7.2 GB |
| `mtrag_clapnq`: MTRAG ClapNQ, `qwen3-embedding:4b`, shared by the `_rewrite`, `_live` and `_live_uncompacted` keys | ~2.8 GB |
| `enterprise_rag`: EnterpriseRAG-Bench, `google/embeddinggemma-2`, with an IVF_PQ vector index | ~18 GB |

The ORB results use `orb_multimodal_nemotron`. `orb_text`, `orb_multimodal` and `t2_tatdqa` have no results on this page.

A database searched with an embedder other than the recorded one fails to open on a different vector dimension, and at the same dimension it opens with a warning and returns meaningless results. Run a downloaded one with `--skip-db` and its reference config from `evaluations/configs/`:

```bash
uv run evaluations run orb_multimodal_nemotron --skip-db --config evaluations/configs/orb_multimodal_nemotron.yaml
```

`t2_tatdqa` has no reference config of its own. `evaluations/configs/t2_finqa.yaml` uses the same embedder and opens it.

The configs use vLLM endpoints. Point their `base_url` at your own OpenAI-compatible servers to run them.

### Judge settings

The capability runs on `qa.model` and the judge on `evaluations.judge`, both from the configuration. The recommended judge settings, pinned in every reference config of a judged dataset:

```yaml
evaluations:
  judge_max_concurrency: 4   # judge calls in flight per run
  judge:
    provider: openai
    name: Qwen/Qwen4-35B-A3B-FP8
    base_url: http://localhost:8000/v1   # optional, for OpenAI-compatible servers
    temperature: 0.6
    max_tokens: 16384
    extra_body:
      top_p: 0.95
      top_k: 20
      min_p: 0
      chat_template_kwargs:
        reasoning_effort: low   # qwen4: none | low | high
```

A case sends all its judge calls at once, one of them per answer fact on EnterpriseRAG-Bench. `judge_max_concurrency` queues them in the run instead of at the server. It changes no verdict and is left out of `config_hash`.

A System One decision model can take most verdicts off the judge. See [Faster judging with a System One model](https://github.com/ggozad/haiku.rag/blob/main/evaluations/README.md#faster-judging-with-a-system-one-model) in the evaluations README. No result on this page uses one.
