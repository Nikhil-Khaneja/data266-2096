# HW10 Metrics

Personal parameters: SID4=2096, SEED=2096, SLICE=96, HP_ID=2, CLS_A=6, CLS_B=9.
Only SEED is referenced (the assignment fixes the data to the first 100
train documents; there is no hyperparameter arm or class focus).

## Data and indexes

| Item | Value |
|---|---|
| Dataset | `ccdv/arxiv-summarization`, `document` config, train[:100] |
| Article text | 651,653 words raw -> 598,670 after placeholder cleanup |
| Strategy 1: fixed window | 200 words, 50 overlap -> 4,008 chunks, 232 bibliography dropped -> **3,776** |
| Strategy 2: sentence packing | <=200 words, whole sentences -> 3,321 chunks, 197 bibliography dropped -> **3,124** |
| Embedder | `BAAI/bge-small-en-v1.5`, 384-d, normalized |
| Vector DB | ChromaDB 1.5.9 PersistentClient, cosine HNSW, one collection per strategy |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2`, top-25 candidates -> top-K |
| Embed + index time | 41.6 s (fixed), 39.1 s (sentence), Apple M5 / MPS |
| Query latency | ~9 ms vector-only, ~122 ms with rerank (recorded run; an earlier run: 6 / 93 ms) |

## Single-turn queries (6), chunking x reranking

| K | chunking | rerank | Precision@K | Recall@K | MRR |
|---|---|---|---|---|---|
| 5 | fixed | no | 0.700 | 0.440 | 1.000 |
| 5 | fixed | yes | 0.733 | 0.463 | 0.875 |
| 5 | sentence | no | 0.600 | 0.443 | 0.917 |
| 5 | sentence | yes | 0.633 | 0.460 | 0.875 |
| 10 | fixed | no | 0.600 | 0.762 | 1.000 |
| 10 | fixed | yes | 0.567 | 0.726 | 0.875 |
| 10 | sentence | no | 0.500 | 0.714 | 0.917 |
| 10 | sentence | yes | 0.567 | 0.838 | 0.875 |

## Multi-turn follow-ups (3 conversations), memory comparison

| K | chunking | rerank | memory | Precision@K | Recall@K | MRR |
|---|---|---|---|---|---|---|
| 5 | fixed | no | no | 0.200 | 0.153 | 0.333 |
| 5 | fixed | no | yes | 0.867 | 0.697 | 1.000 |
| 5 | fixed | yes | no | 0.267 | 0.208 | 0.667 |
| 5 | fixed | yes | yes | 0.867 | 0.697 | 1.000 |
| 5 | sentence | no | no | 0.200 | 0.167 | 0.500 |
| 5 | sentence | no | yes | 0.867 | 0.889 | 0.833 |
| 5 | sentence | yes | no | 0.200 | 0.167 | 0.667 |
| 5 | sentence | yes | yes | 0.733 | 0.722 | 1.000 |
| 10 | fixed | no | no | 0.100 | 0.153 | 0.333 |
| 10 | fixed | no | yes | 0.567 | 0.903 | 1.000 |
| 10 | fixed | yes | no | 0.133 | 0.208 | 0.667 |
| 10 | fixed | yes | yes | 0.600 | 0.944 | 1.000 |
| 10 | sentence | no | no | 0.100 | 0.167 | 0.500 |
| 10 | sentence | no | yes | 0.467 | 0.944 | 0.833 |
| 10 | sentence | yes | no | 0.100 | 0.167 | 0.667 |
| 10 | sentence | yes | yes | 0.500 | 1.000 | 1.000 |

## Relevance

Relevant = from the query's target paper AND contains the evidence key-terms
(one term from every group). This is followed by a manual pass: every chunk
that appeared in any system's top-5 (162 query/chunk pairs before the final
query swap) was read, and 14 labels were overridden. Relevant-chunk totals
per query (fixed / sentence): Q1 8/7, Q2 9/7, Q3 6/4, Q4 10/10, Q5 5/4,
Q6 11/10, C1 8/6, C2 5/3, C3 6/6.

Small-sample caveat: with 6 queries, a single query changing its first
relevant rank moves MRR by about 0.08-0.17.
