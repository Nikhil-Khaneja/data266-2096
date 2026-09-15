# AI_USE.md -- HW3 (SID4=2096)

1. **Which parts did you use an assistant for, and which did you write yourself?**
   I used an assistant to scaffold the repo layout and write all of it: the six
   prompt-engineering techniques run through LangChain against Groq
   (`prompt_engineering.py`), the from-scratch single-head scaled dot-product
   self-attention model and training loop (`self_attention.py`), the notebook
   assembly script (`build_notebook.py`), and the report generator
   (`build_report.py`). I ran the standalone scripts and the full notebook
   execution myself locally, inspected the real outputs at each stage, and made
   the final calls on which findings to report.

2. **Give one specific thing it produced that was wrong -- paste the wrong output.**
   The first version of the "Comparison and findings" markdown cell in
   `build_notebook.py` was written after one standalone test run of
   `prompt_engineering.py` and asserted, quoting that run, that Tree of Thoughts
   was "the only technique whose intermediate output states the ambiguity as a
   criticism of its own candidates ('it assumes the solution is unique when the
   puzzle actually admits a second arrangement')" for the Track B logic puzzle.
   That exact claim was then baked into the notebook as static prose before the
   notebook itself had ever been executed end-to-end.

3. **How did you find out? What did the failure look like?**
   After building and executing `HW3_GenAI.ipynb` for real (via
   `jupyter nbconvert --execute`), I read the actual embedded Tree-of-Thoughts
   output for Track B in the executed notebook and in
   `data/prompt_engineering_results.json`. In that real run, all three ToT
   branches (an elimination table, a direct deduction, and a Venn-diagram
   argument) silently assumed the pet assignment was unique, and the evaluation
   stage called it "the same unique assignment" -- it did not flag the ambiguity
   at all. The hardcoded quote in the findings cell simply did not match the
   output that was actually sitting in the notebook a few cells above it, because
   the Tree-of-Thoughts branch-generation call runs at temperature 0.8
   specifically for diversity, so its wording is not repeatable run to run.

4. **What did you change, and why does your version work?**
   I rewrote the "Comparison and findings" cell to describe what the executed
   run's outputs actually show: that ToT diversified solution *method* (three
   different argument styles) without diversifying the underlying assumption of
   uniqueness, so in this run it caught the Track B ambiguity no better than
   Zero-Shot or Meta-Prompting despite costing three LLM calls instead of one --
   while Chain-of-Thought and Zero-Shot CoT were the two techniques that did
   surface it. I also added an explicit note that the ToT branch-generation call
   uses temperature 0.8 and is therefore not bit-exact between runs, so the
   write-up is now pinned to the specific outputs embedded in this notebook
   rather than to a separate, unexecuted test run. I verified this by re-reading
   the final executed notebook and `data/prompt_engineering_results.json`
   side by side with the report text and confirming every quoted phrase appears
   verbatim in the actual saved output.
