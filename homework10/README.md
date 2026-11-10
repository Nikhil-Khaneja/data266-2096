# HW10 -- Improving RAG with Reranking, Chunking, and Conversational Memory

Full assignment text is in `task.md`. Everything lives in a single notebook:
`rag_rerank_memory.ipynb` (code, markdown, and the real outputs of the
recorded run).

## What's in the notebook

- **Step 0** -- environment verification (Python/torch/device and library
  versions) and SID4-derived personal parameters (SID4=2096, SEED=2096,
  SLICE=96, HP_ID=2, CLS_A=6, CLS_B=9), same convention as the rest of this
  repo. Only SEED applies; the assignment fixes the data slice to the first
  100 train documents.
- **Data** -- `ccdv/arxiv-summarization`, `document` config, train split,
  streamed and cut at the first 100 records (651,653 words of article text),
  cached to `local_data/first100.json`.
- **Preprocessing** -- strip the dataset's `@xmath`/`@xcite` placeholders and
  `[ fig1 ]`-style refs, collapse whitespace; after chunking, drop
  bibliography chunks (inline reference lists) using an
  initials/years/markup density score.
- **Chunking strategy 1** -- fixed 200-word sliding window, 50-word overlap
  -> 3,776 chunks.
- **Chunking strategy 2** -- sentence-aware packing up to 200 words, never
  cutting a sentence -> 3,124 chunks.
- **Embedding + vector DB** -- `BAAI/bge-small-en-v1.5` (384-d), stored in a
  persistent **ChromaDB** (cosine HNSW), one collection per strategy.
- **Retrieval without reranking** -- top-K cosine search.
- **Retrieval with reranking** -- top-25 candidates re-scored by
  `cross-encoder/ms-marco-MiniLM-L-6-v2`, keep top-K.
- **Conversational memory** -- a rolling buffer of the last 2 user turns;
  follow-up queries are contextualized by prepending the buffered questions.
  Demonstrated on a solar-dynamo conversation whose second question ("what
  value of the turbulent diffusivity does *it* require?") depends on the
  first.
- **Evaluation** -- Precision@K, Recall@K, MRR (K=5 and 10) over 6
  single-turn queries and the follow-up turns of 3 conversations. Relevance
  = from the query's target paper and contains the evidence terms, then
  manually corrected after reading every chunk that any system put in its
  top-5 (14 overrides, each with a one-line reason in the notebook).

## Results (K = 5)

| | P@5 | R@5 | MRR |
|---|---|---|---|
| fixed, no rerank | 0.700 | 0.440 | 1.000 |
| fixed, rerank | 0.733 | 0.463 | 0.875 |
| sentence, no rerank | 0.600 | 0.443 | 0.917 |
| sentence, rerank | 0.633 | 0.460 | 0.875 |
| follow-up turns, no memory (range over 4 configs) | 0.20-0.27 | 0.15-0.21 | 0.33-0.67 |
| follow-up turns, with memory (range over 4 configs) | 0.73-0.87 | 0.70-0.89 | 0.83-1.00 |

Short version:

- **Conversational memory has by far the largest effect.** Follow-up
  questions on their own drift to other papers that share vocabulary
  ("turbulent", "measurement").
- **Reranking gives a small P/R gain and a small MRR loss.** Both are within
  one query's worth of noise on 6 queries. The cross-encoder rewards
  passages that literally match the query terms, which can favour
  background text over the answer, and it can't recover documents missing
  from the candidate pool.
- **Fixed + overlap scores higher P@5 than sentence packing.** Recall is the
  same. Part of the precision gain is near-duplicate overlapping neighbours.
- **Cleaning the bibliography chunks mattered.** It also showed that one
  paper's `article` text is almost all references, so a query written from
  its abstract was unanswerable and was replaced.

Full discussion is in Section 12 of the notebook. All numbers are also in
`METRICS.md` and `results/`.

## Where this runs

Locally on an Apple M5 MacBook (16 GB), PyTorch MPS backend, in a uv-managed
Python 3.11 virtualenv at `homework10/.venv` (gitignored). No GPU-heavy
training; the full notebook runs in ~2 minutes (embedding both indexes
~40 s each). No API keys are needed: all models are public Hugging Face
checkpoints.

## Running it

```bash
cd homework10
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -c "import nbformat; from nbclient import NotebookClient; p='rag_rerank_memory.ipynb'; nb=nbformat.read(p, 4); NotebookClient(nb, timeout=3600).execute(); nbformat.write(nb, p)"
# or open the notebook in Jupyter / VS Code with .venv as the kernel and Run All
```

The first run streams the 100 documents and downloads the embedder and
cross-encoder. The ChromaDB index is rebuilt from scratch on every run under
`local_data/chroma/`.

## Layout

```
task.md                     the assignment text
rag_rerank_memory.ipynb     the whole assignment: code + markdown + real outputs
README.md                   this file
METRICS.md                  all metric tables
AI_USE.md                   AI-use disclosure
RUN_LOG.txt                 record of the recorded run
requirements.txt
figures/                    chunk_length_hist.png, metrics_comparison.png
results/                    per-query and summary CSVs, run_stats.json
local_data/                 cached docs + ChromaDB (gitignored)
```
