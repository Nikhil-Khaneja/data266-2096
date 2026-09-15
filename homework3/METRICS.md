# METRICS -- HW3 (SID4=2096, SEED=2096)

## Part 1 / Part 2: self-attention training

Dataset: 46 tokens, 39 unique words (single sequence, word-level tokenization).
Both models trained 400 epochs, Adam, lr=0.01, from the same `SEED`-based init.

| Model                     | Initial loss | Final loss | Next-token accuracy |
|---------------------------|-------------:|-----------:|---------------------:|
| Unmasked (Part 1)         | 3.689        | 0.197      | 88.9%                |
| Causal / masked (Part 2)  | 3.687        | 0.252      | 86.7%                |

Sanity check: total attention weight placed above the diagonal (future positions)
by the trained causal model = **0.0** -- the mask is enforced exactly.

Source: `data/self_attention_metrics.json`, produced by the executed
`HW3_GenAI.ipynb`.

## Part 0: prompt engineering

Not a numeric benchmark by assignment design -- see `report.pdf` /
`data/prompt_engineering_results.json` for the qualitative comparison across
6 techniques x 2 tracks (12 generations total, plus 4 extra LLM calls for the two
Tree-of-Thoughts pipelines' evaluate/select stages). One quantitative fact
worth recording: all 6 techniques reached the correct numeric answer ($105) on
Track A; on the intentionally under-constrained Track B puzzle, Chain-of-Thought
and Zero-Shot CoT were the only 2 of 6 techniques whose output explicitly stated
that more than one valid assignment exists.

Model: Groq `openai/gpt-oss-120b`, temperature 0 (temperature 0.8 for the
Tree-of-Thoughts branch-generation call only).
