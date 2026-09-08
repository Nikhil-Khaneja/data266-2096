HW2 — DATA266
Full implementation, execution, and outputs are in HW2_GenAI.ipynb (executed, outputs intact).

===========================================================
1. Embedding-based Transfer Learning on IMDB Reviews (4 points)
===========================================================

Pretrained model: word2vec-google-news-300 (3,000,000 vectors). Fine-tuning corpus: the full IMDB
dataset (25k labeled train + 50k unsupervised reviews = 75,000 documents), tokenized to lowercase
alphabetic tokens with HTML line-break tags stripped. Fine-tuning method: gensim Word2Vec
(skip-gram, 300-dim, 5 epochs) with vocabulary built from the IMDB corpus, pretrained GoogleNews
vectors loaded in via `intersect_word2vec_format` with `lockf=1.0` (unfrozen), then trained further
on IMDB sentences only (continued training, not from-scratch).

Top-3 nearest neighbors, before vs after fine-tuning (from the executed notebook; gensim's
multi-threaded skip-gram training is not bit-exact run-to-run even with a fixed seed, so exact
cosine values differ slightly from a second run, though the qualitative senses and rankings hold):

  word     before (cosine)                              after (cosine)
  cast     casts (.72), casting (.72), Cast (.66)        supporting (.62), actors (.59), ensemble (.56)
  score    scoring (.72), scores (.66), scored (.64)     soundtrack (.67), morricone (.67), ennio (.65)
  plot     plots (.76), Plot (.65), plotting (.63)       storyline (.76), story (.70), plots (.59)
  screen   screens (.77), onscreen (.61), LCD_screen (.56)  onscreen (.54), screens (.50), stage (.45)
  review   reviewed (.66), reviewing (.66), reviews (.64)   comment (.71), comments (.61), reviews (.61)

Cosine similarity, original vector vs fine-tuned vector, per word:

  word     cosine(before, after)
  review   0.4749
  score    0.4950
  cast     0.5946
  plot     0.6179
  screen   0.6308

Most shifted: review (0.4749). Least shifted: screen (0.6308).

t-SNE (2D) plot of "review" and its before/after neighbors is in the notebook, showing the
before-cluster (reviewed/reviewing/reviews -- generic verb-inflection sense) separating from the
after-cluster (comment/reviews/comments -- IMDB-user-post sense).

Interpretation: `review` and `score` shift the most because IMDB reviews use them in a narrow,
domain-specific way (user review-as-post; film-score-as-music, pulling toward composer names like
Ennio Morricone) that competes with a much more generic GoogleNews sense. `screen` shifts the
least because its dominant GoogleNews sense (a physical/visual screen) already matches its dominant
sense inside movie reviews. See the notebook for full discussion.

===========================================================
2. RAG Pipeline over Wikipedia Movie Pages (LangChain) (4 points)
===========================================================

Corpus: Wikipedia pages for 10 movies (The Matrix, Inception, The Godfather, Pulp Fiction,
Titanic (1997 film), The Dark Knight, Forrest Gump, Interstellar (film), The Shawshank Redemption,
Parasite (2019 film)), loaded via LangChain's `WikipediaLoader`. Split with
`RecursiveCharacterTextSplitter` (chunk_size=500, overlap=50) -> 119 chunks. Embeddings:
`sentence-transformers/all-MiniLM-L6-v2` via `HuggingFaceEmbeddings`, stored in a FAISS vector
store. Pipeline built from explicit components (`PromptTemplate` + `retriever.invoke()` +
`ChatOpenAI` call), not a pre-built chain. LLM: Groq-hosted `openai/gpt-oss-120b` (OpenAI-compatible
endpoint).

5 questions, retrieved chunks + generated answers are in the notebook. All 5 were answered
correctly using the top-3 retrieved chunks.

Chunk-configuration comparison (2 of the 5 questions re-run with chunk_size=300, overlap=20 ->
183 chunks instead of 119): both re-run questions still answered correctly, but for the Inception
question, the smaller chunking pushed the director-name chunk from rank 1 down to rank 2 (see
failure 2 below).

Manual retrieval evaluation (default config):

  question                          top-3 contains answer   rank of first relevant chunk
  Q1 Inception director/year        Yes                      1
  Q2 Shawshank prison name          Yes                      1
  Q3 Dark Knight Joker actor        Yes                      1
  Q4 Titanic ship/year              Yes                      1
  Q5 Parasite Oscars                Yes                      1

Retrieval Success Rate = 5/5 = 100%

RAG failure analysis (2 failures found despite the 100% headline success rate):

1. Irrelevant chunk ranked highly (Q5, Parasite awards, default config): rank 1 correctly returns
   the Parasite accolades passage, but ranks 2-3 are unrelated chunks from The Matrix (BAFTA/Saturn
   Awards) and Forrest Gump (award nominations) -- generic award vocabulary overlap fooled the
   embedding similarity across unrelated films. Did not break the answer here (rank 1 sufficed),
   but would misfire on a question needing more than one supporting chunk.

2. Chunk-boundary sensitivity degraded rank on the same fact (Q1, Inception, alt config): with
   500/50 chunking the director's name and release year are in the same chunk (rank 1). With
   300/20 chunking that paragraph splits, and the release/premiere chunk (which shares more surface
   wording with the query, "in what year was it released") ranks first instead, pushing the
   director-name chunk to rank 2. Only survived because k=3; a k=1 pipeline would have missed the
   director's name entirely under the alt config.

===========================================================
3. Training-Time Optimization Techniques (2 points)
===========================================================

Same MLP architecture, same synthetic classification data, batch size 128, 50 training steps
throughout; only the technique under test varies. Run locally on Apple Silicon (`mps` device, no
CUDA available on this machine). Full code and printed metrics are in the notebook and
part3_optimizations.py.

Note: since this notebook runs Parts 1-3 in one continuous kernel, measuring memory inline in Part 3
would be contaminated by the Word2Vec/RAG objects (~300MB) already resident in the same process
from Parts 1-2. To avoid that, the notebook runs part3_optimizations.py as a fresh subprocess (a
clean Python process with none of that leftover state) and just loads and displays its JSON
results -- the table below matches exactly what the notebook itself loads and shows.

  technique                  configs compared              time                 memory (mb)   final loss
  Tensor creation            CPU vs mps (200x 1024x1024)    1.32s vs 0.10s        n/a           n/a
  Weight init                default / xavier / kaiming / zeros   ~1.2s / 0.09s / 0.09s / 0.09s   n/a   2.306 / 2.345 / 2.606 / 2.303
  Activation checkpointing   without vs with                0.30s vs 0.19s        15.07 vs 15.07   2.445 (same)
  Gradient accumulation      accum=1 vs accum=4              0.11s vs 0.39s        2.95 vs 2.68   2.606 vs 2.498
  Mixed precision            fp32 vs amp (bf16 autocast)     0.09s vs 1.25s        2.95 vs 2.74   2.606 vs 2.607

Findings (full discussion in the notebook):
- Creating tensors directly on the accelerator device is ~13x faster than allocating on CPU here.
- Kaiming init is *worse* than PyTorch's default over only 50 SGD steps on this shallow ReLU MLP
  (higher variance destabilizes early training); all-zeros init predictably never moves past
  symmetric-gradient noise.
- Activation checkpointing showed no memory reduction at this small model scale on MPS (the saved
  activations are dwarfed by fixed framework overhead) -- its benefit is expected to appear on much
  deeper/wider networks, ideally verified on a CUDA GPU with exact memory accounting.
- Gradient accumulation (4x32 micro-batches for effective batch 128) reached a lower loss than one
  macro-batch of 128 in the same 50 steps, but took ~3.5x longer due to per-microbatch overhead.
- Mixed precision (`autocast`) was slower than fp32 here -- expected on Apple's MPS backend, which
  lacks CUDA's dedicated tensor-core fp16/bf16 paths; the speedup is a CUDA-specific effect.

Note: this machine has no CUDA GPU. The above technique *directions* (what changes and why) are
device-independent, but the tensor-core-driven techniques (mixed precision, and to some extent
activation-checkpointing memory savings) are expected to look different -- generally more favorable
-- on an actual CUDA GPU (e.g. Colab T4), matching the same run pattern used for CUDA benchmarking
in HW1.
