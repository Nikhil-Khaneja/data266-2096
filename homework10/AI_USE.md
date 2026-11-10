# AI Use Disclosure -- HW10

AI assistance (Claude, via Claude Code) was used for this assignment as
follows:

- **Environment.** Setting up an isolated uv-managed Python 3.11
  virtualenv on this Mac (the system Python is 3.9) with `datasets`,
  `chromadb`, `sentence-transformers` and `torch` (MPS). Also confirming
  that the `ccdv/arxiv-summarization` `document` config streams correctly,
  so the full ~200k-paper split never had to be downloaded.
- **Design choices.** None of these is dictated by the assignment, and each
  is documented in the notebook:
  - the two chunking strategies: a fixed 200-word window with 50-word
    overlap, and sentence-aware packing (the articles have no paragraph
    breaks, so paragraph chunking was not an option);
  - the embedder (`bge-small-en-v1.5`) and the cross-encoder reranker;
  - ChromaDB as the vector store;
  - the rolling-buffer memory, which concatenates previous questions;
  - the rule-plus-manual relevance scheme that makes Recall@K computable.
- **Code.** Writing basic code ideation
- **Iterations driven by real output.** These changes were suggested after
  inspecting results, not chosen in advance:
  - The bibliography filter was added after the first run showed
    reference-list chunks being retrieved for content queries. Its
    threshold was set by looking at the score distribution of real
    reference vs prose chunks.
  - The original Q5 (doc 6) was replaced after inspection showed that
    paper's article text is almost entirely bibliography, so the question
    was unanswerable from the indexed corpus. The notebook keeps a cell
    documenting this.
  - The relevance rule's terms were extended once (`"second - harmonic"`,
    because the corpus tokenizes hyphens with spaces), before that query
    was replaced.
- **Write-up.** Writing the findings section, README, METRICS, RUN_LOG and
  this file from the actual outputs. That includes the results that do not
  favour the more complex method: reranking lowered MRR, and with memory
  on, reranking lowered sentence-chunk precision. It also includes the
  small-sample caveats.

All metric values, chunk counts and timings come from executing the notebook
on this machine, not from AI estimation.
