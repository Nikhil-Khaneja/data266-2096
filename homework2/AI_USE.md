# AI_USE.md — HW2 (SID4=2096)

1. **Which parts did you use an assistant for, and which did you write yourself?**
   I used an assistant to scaffold the repo structure and write all three parts: the Word2Vec
   fine-tuning script (part1_embeddings.py), the LangChain RAG pipeline (part2_rag.py), the
   training-optimization experiments (part3_optimizations.py), and the notebook that assembles
   and executes all three (build_notebook.py / HW2_GenAI.ipynb). I ran everything myself locally
   (Apple Silicon, no CUDA GPU on this machine), reviewed the generated code, chose the actual
   Groq model and RAG questions, and made the final calls on what to report in report.md.

2. **Give one specific thing it produced that was wrong — paste the wrong output.**
   The first version of the IMDB-loading cell in part1_embeddings.py assumed `datasets.load_from_disk(...)["train"]["text"]`
   returns a plain Python list, and concatenated the train and unsupervised splits with `+`:
   `train_texts = ds["train"]["text"] + ds["unsupervised"]["text"]`. On the installed version of
   the `datasets` library this actually returns a `Column` object, not a `list`, and running it
   failed with:
   `TypeError: unsupported operand type(s) for +: 'Column' and 'Column'`

3. **How did you find out? What did the failure look like?**
   The script crashed immediately on that line with the TypeError above, right after printing the
   IMDB "Loading" message, before any tokenization or training happened -- an easy failure to spot
   since it happened at import/load time rather than silently producing wrong numbers later.

4. **What did you change, and why does your version work?**
   Changed the line to explicitly wrap each split in `list(...)` before concatenating:
   `train_texts = list(ds["train"]["text"]) + list(ds["unsupervised"]["text"])`. This works because
   it converts both `Column` objects to plain Python lists first, so `+` performs list
   concatenation as intended, giving all 75,000 IMDB documents (25k train + 50k unsupervised) for
   the fine-tuning corpus.

   A second, separate issue came from a wrong assumption on my part rather than the assistant's:
   I initially asked for "the Grok LLM" (xAI) for the RAG pipeline, and the assistant's first draft
   of part2_rag.py pointed `ChatOpenAI` at xAI's endpoint (`api.x.ai`, model `grok-4`). Before
   running it, the assistant noticed the API key I pasted into `.env` was prefixed `gsk_`, which is
   Groq's key format (groq.com), not xAI's (`xai-...`) -- two different companies with confusingly
   similar names. It flagged this instead of silently guessing, I confirmed I meant Groq, and it
   switched the endpoint to `api.groq.com/openai/v1`. The first guessed model name
   (`llama-3.3-70b-versatile`) also turned out not to exist for this key
   (`openai.NotFoundError: ... model_not_found`); the assistant queried Groq's `/models` endpoint
   with the real key to get the actual list of models this account has access to, and used
   `openai/gpt-oss-120b` from that list instead of guessing a second time.
