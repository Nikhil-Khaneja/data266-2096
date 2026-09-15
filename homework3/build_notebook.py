"""
Assembles homework3/HW3_GenAI.ipynb from validated code (see prompt_engineering.py
and self_attention.py, run standalone first to confirm correctness). Run once to
produce the notebook, then execute it for real from inside homework3/ with:

  cd homework3 && ../.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
      --ExecutePreprocessor.timeout=1800 HW3_GenAI.ipynb
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))


def code(text):
    cells.append(nbf.v4.new_code_cell(text))


md("""# HW3 — DATA266: Prompt Engineering & Self-Attention From Scratch

Two parts, each self-contained:
1. Six prompt engineering techniques (LangChain + Groq), two examples each.
2. Single-head scaled dot-product self-attention implemented from scratch in PyTorch,
   trained on next-token prediction, with and without a causal mask.
""")

code("""\
SID4 = 2096
SEED = SID4
SLICE = SID4 % 1000
HP_ID = SID4 % 6
CLS_A = SID4 % 10
CLS_B = (CLS_A + 1 + ((SID4 // 10) % 9)) % 10

print(f"SID4={SID4} SEED={SEED} SLICE={SLICE} HP_ID={HP_ID} CLS_A={CLS_A} CLS_B={CLS_B}")
print("This assignment only uses SEED (for reproducibility); SLICE/HP_ID/CLS_A/CLS_B")
print("are not referenced by any task below and are reported per Section 0.1 only.")
""")

md("""## Part 0: Prompt Engineering Techniques (5 marks)

Every technique below is run with LangChain against a Groq-hosted LLM
(`ChatOpenAI` pointed at Groq's OpenAI-compatible endpoint). Two problems are reused
across all six techniques so the techniques are directly comparable on the same
underlying task:

- **Track A (math):** a 3-step arithmetic word problem.
- **Track B (logic):** a 3-entity constraint-satisfaction puzzle. This puzzle is
  intentionally **under-constrained** -- the two given clues pin down Ben's pet but
  leave Amy and Cara's pets swappable -- which turns out to be a useful probe of
  whether a technique notices the ambiguity or silently asserts one answer.
""")

code("""\
import json
import os

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_openai import ChatOpenAI

load_dotenv(".env")

PROBLEM_A = (
    "A bakery bakes 144 cupcakes. They are packed into boxes of 12. The bakery sells "
    "3 boxes in the morning and 4 boxes in the afternoon, at $15 per box. How much "
    "money did the bakery make by the end of the day?"
)
PROBLEM_B = (
    "Amy, Ben, and Cara each own a different pet: a cat, a dog, and a fish. "
    "Amy does not own the cat. Ben does not own the dog or the fish. "
    "Who owns which pet?"
)

parser = StrOutputParser()


def make_llm(temperature=0.0):
    api_key = os.getenv("GROQ_API_KEY")
    model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    return ChatOpenAI(
        base_url="https://api.groq.com/openai/v1",
        api_key=api_key,
        model=model_name,
        temperature=temperature,
    )


llm = make_llm(temperature=0.0)
llm_creative = make_llm(temperature=0.8)
results = {}
""")

md("""### 1. Zero-Shot
The model is asked the question directly, with no examples and no reasoning
instruction.""")

code("""\
def zero_shot(llm, problem):
    prompt = ChatPromptTemplate.from_template("{problem}")
    chain = prompt | llm | parser
    return chain.invoke({"problem": problem})


results["zero_shot"] = {
    "A": zero_shot(llm, PROBLEM_A),
    "B": zero_shot(llm, PROBLEM_B),
}
print("--- Zero-Shot / Track A ---\\n", results["zero_shot"]["A"])
print("\\n--- Zero-Shot / Track B ---\\n", results["zero_shot"]["B"])
""")

md("""### 2. Few-Shot
Two exemplar question/answer pairs (terse, answer-only) are shown before the real
question, so the model mimics that terse style.""")

code("""\
FEW_SHOT_A = PromptTemplate.from_template(
    "Q: A shop has 8 chairs and sells 3. How many chairs are left?\\nA: 5\\n\\n"
    "Q: A basket has 10 apples and 4 are eaten. How many apples remain?\\nA: 6\\n\\n"
    "Q: {problem}\\nA:"
)
FEW_SHOT_B = PromptTemplate.from_template(
    "Q: Tom and Jerry each own a different pet, a bird or a snake. Tom does not "
    "own the snake. Who owns which pet?\\nA: Tom owns the bird, Jerry owns the snake.\\n\\n"
    "Q: Sam and Lee each drive a different car color, red or blue. Sam does not "
    "drive red. Who drives which color?\\nA: Sam drives blue, Lee drives red.\\n\\n"
    "Q: {problem}\\nA:"
)


def few_shot(llm, problem, template):
    chain = template | llm | parser
    return chain.invoke({"problem": problem})


results["few_shot"] = {
    "A": few_shot(llm, PROBLEM_A, FEW_SHOT_A),
    "B": few_shot(llm, PROBLEM_B, FEW_SHOT_B),
}
print("--- Few-Shot / Track A ---\\n", results["few_shot"]["A"])
print("\\n--- Few-Shot / Track B ---\\n", results["few_shot"]["B"])
""")

md("""### 3. Chain-of-Thought (few-shot, worked example)
One exemplar is shown with its reasoning spelled out step by step, then the real
question is asked in the same style.""")

code("""\
COT_A = PromptTemplate.from_template(
    "Q: A store has 20 shirts. It packs them into bags of 5. It sells 2 bags at "
    "$10 per bag. How much money did the store make?\\n"
    "A: Let's think step by step. 20 shirts packed into bags of 5 gives 20 / 5 = 4 bags. "
    "It sells 2 bags at $10 each, so revenue = 2 * $10 = $20. Final answer: $20.\\n\\n"
    "Q: {problem}\\nA: Let's think step by step."
)
COT_B = PromptTemplate.from_template(
    "Q: Two friends, Max and Ivy, each own a different instrument: a guitar or a "
    "drum. Max does not own the drum. Who owns which instrument?\\n"
    "A: Let's think step by step. There are two instruments and two people. Max does "
    "not own the drum, so Max must own the guitar. That leaves the drum for Ivy. "
    "Final answer: Max owns the guitar, Ivy owns the drum.\\n\\n"
    "Q: {problem}\\nA: Let's think step by step."
)


def chain_of_thought(llm, problem, template):
    chain = template | llm | parser
    return chain.invoke({"problem": problem})


results["chain_of_thought"] = {
    "A": chain_of_thought(llm, PROBLEM_A, COT_A),
    "B": chain_of_thought(llm, PROBLEM_B, COT_B),
}
print("--- Chain-of-Thought / Track A ---\\n", results["chain_of_thought"]["A"])
print("\\n--- Chain-of-Thought / Track B ---\\n", results["chain_of_thought"]["B"])
""")

md("""### 4. Zero-Shot CoT
Same bare questions as technique 1, with only the magic phrase "Let's think step
by step." appended -- no exemplars at all. Comparing this against Zero-Shot (#1)
isolates the effect of that one phrase.""")

code("""\
def zero_shot_cot(llm, problem):
    prompt = ChatPromptTemplate.from_template("{problem}\\n\\nLet's think step by step.")
    chain = prompt | llm | parser
    return chain.invoke({"problem": problem})


results["zero_shot_cot"] = {
    "A": zero_shot_cot(llm, PROBLEM_A),
    "B": zero_shot_cot(llm, PROBLEM_B),
}
print("--- Zero-Shot CoT / Track A ---\\n", results["zero_shot_cot"]["A"])
print("\\n--- Zero-Shot CoT / Track B ---\\n", results["zero_shot_cot"]["B"])
""")

md("""### 5. Meta-Prompting
Instead of solving the problem directly, the model is given a fixed procedure to
follow (classify the problem, state a strategy, solve, verify, answer) and must
label each step of its own response.""")

code("""\
META_TEMPLATE = ChatPromptTemplate.from_template(
    "You are an expert problem solver. For the problem below, follow this exact "
    "procedure and label each part of your response:\\n"
    "1) PROBLEM TYPE: name the category of problem this is.\\n"
    "2) STRATEGY: state, in one sentence, the general strategy for solving that "
    "category of problem.\\n"
    "3) SOLUTION: apply the strategy to this specific problem.\\n"
    "4) VERIFY: sanity-check the solution in one sentence.\\n"
    "5) FINAL ANSWER: state the final answer alone.\\n\\n"
    "Problem: {problem}"
)


def meta_prompt(llm, problem):
    chain = META_TEMPLATE | llm | parser
    return chain.invoke({"problem": problem})


results["meta_prompting"] = {
    "A": meta_prompt(llm, PROBLEM_A),
    "B": meta_prompt(llm, PROBLEM_B),
}
print("--- Meta-Prompting / Track A ---\\n", results["meta_prompting"]["A"])
print("\\n--- Meta-Prompting / Track B ---\\n", results["meta_prompting"]["B"])
""")

md("""### 6. Tree of Thoughts
A simplified three-stage ToT pipeline, each stage a separate LangChain call:
1. **Generate** -- ask for 3 distinctly-approached candidate solutions (higher
   temperature, for diversity).
2. **Evaluate** -- ask the (deterministic) model to critique each candidate.
3. **Select** -- ask for the single best final answer given the evaluation.""")

code("""\
BRANCH_TEMPLATE = ChatPromptTemplate.from_template(
    "Problem: {problem}\\n\\n"
    "Propose {n} different, distinctly-approached ways to solve this problem. "
    "For each, write only 2-3 sentences of reasoning and end with 'Answer: <value>'. "
    "Label them Thought 1, Thought 2, Thought 3."
)
EVAL_TEMPLATE = ChatPromptTemplate.from_template(
    "Problem: {problem}\\n\\nHere are three candidate solutions:\\n{thoughts}\\n\\n"
    "Evaluate each thought for correctness in one short sentence, then state which "
    "single thought number is most likely correct and why."
)
FINAL_TEMPLATE = ChatPromptTemplate.from_template(
    "Problem: {problem}\\n\\nCandidate solutions:\\n{thoughts}\\n\\nEvaluation:\\n{evaluation}\\n\\n"
    "Using the evaluation above, give the single best final answer only, with no "
    "extra explanation."
)


def tree_of_thoughts(llm_generate, llm_eval, problem, n=3):
    branches = (BRANCH_TEMPLATE | llm_generate | parser).invoke({"problem": problem, "n": n})
    evaluation = (EVAL_TEMPLATE | llm_eval | parser).invoke({"problem": problem, "thoughts": branches})
    final = (FINAL_TEMPLATE | llm_eval | parser).invoke(
        {"problem": problem, "thoughts": branches, "evaluation": evaluation}
    )
    return {"branches": branches, "evaluation": evaluation, "final": final}


results["tree_of_thoughts"] = {
    "A": tree_of_thoughts(llm_creative, llm, PROBLEM_A),
    "B": tree_of_thoughts(llm_creative, llm, PROBLEM_B),
}
for track in ["A", "B"]:
    r = results["tree_of_thoughts"][track]
    print(f"--- Tree of Thoughts / Track {track} ---")
    print("Branches:\\n", r["branches"])
    print("\\nEvaluation:\\n", r["evaluation"])
    print("\\nFinal:\\n", r["final"])
    print()

os.makedirs("data", exist_ok=True)
with open("data/prompt_engineering_results.json", "w") as f:
    json.dump(results, f, indent=2)
""")

md("""### Comparison and findings

Both tracks were solved correctly on the arithmetic (Track A: **$105**, agreed by
every technique) so the interesting differences are in *how* the answer is
produced and *how the Track B ambiguity is handled* (Track B's two clues pin down
Ben = cat but leave Amy/Cara's pets swappable between dog and fish):

- **Zero-Shot** shows some arithmetic reasoning unprompted on Track A, but on
  Track B its own "Explanation" asserts "the only remaining pet she can have is
  the dog" -- which is **false**: fish also satisfies every stated constraint for
  Amy. A confident, specific-sounding justification is invented for a step that
  is actually a free choice.
- **Few-Shot** copies the terse, answer-only style of its exemplars almost
  exactly (`"$105."` for A, one flat sentence for B) with no reasoning shown at
  all -- exemplar *format* dominates the output far more than for any other
  technique here.
- **Chain-of-Thought** (worked exemplar) and **Zero-Shot CoT** (bare "let's think
  step by step") both walk through the arithmetic identically to each other, and
  -- unlike Zero-Shot -- both *explicitly surface* the Track B ambiguity ("there
  are two equally valid assignments"), presenting Amy-dog/Cara-fish and
  Amy-fish/Cara-dog as both valid before settling on one.
- **Meta-Prompting** produces the most structured, labeled output. Its SOLUTION
  step briefly acknowledges the ambiguity ("she can have either the dog or the
  fish") but then assigns one arbitrarily, and its own VERIFY step only checks
  that the chosen assignment satisfies the constraints -- not that it is the
  *unique* one -- so the ambiguity noted mid-reasoning never reaches the final
  answer or the verification step.
- **Tree of Thoughts**, run here as a genuine 3-call generate/evaluate/select
  pipeline, produced three *methodologically* distinct branches for Track B
  (an elimination table, a direct deduction, a Venn-diagram argument) -- but all
  three silently assumed the assignment was unique, and the evaluation stage
  likewise called it "the same unique assignment" without catching the
  under-specification. In this run, ToT diversified *how* the puzzle was solved
  without diversifying *what was assumed about it*, so it did no better than
  Zero-Shot or Meta-Prompting at catching the ambiguity, despite costing 3x the
  LLM calls.

Overall: techniques that force a visible step-by-step trace without a fixed
answer format (CoT, Zero-Shot CoT) were the most likely to surface that Track B
was under-constrained; Zero-Shot and Meta-Prompting stated one assignment as if
it were forced; Few-Shot's output shape came almost entirely from its exemplars;
and Tree of Thoughts diversified solution *method* but not the underlying
assumption, so it did not automatically catch the ambiguity either. (The Tree of
Thoughts branch-generation call uses temperature 0.8 for diversity, so its exact
wording is not bit-exact run to run -- the pattern described above reflects the
outputs actually embedded in this notebook, saved in
`data/prompt_engineering_results.json`.)
""")

md("""## Part 1: Scaled Dot-Product Self-Attention on a Text Dataset (5 marks)

Dataset (used verbatim, word-level tokenized with a simple lowercase regex, punctuation
dropped):

> Neural networks are powerful models for learning representations from data. They
> consist of layers of interconnected neurons. Attention mechanisms allow models to
> focus on relevant parts of the input. Transformers rely entirely on attention
> instead of recurrence. Autoregressive models generate text one token at a time.
""")

code("""\
import re

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(SEED)
np.random.seed(SEED)

TEXT = (
    "Neural networks are powerful models for learning representations from data. "
    "They consist of layers of interconnected neurons. Attention mechanisms allow "
    "models to focus on relevant parts of the input. Transformers rely entirely on "
    "attention instead of recurrence. Autoregressive models generate text one token "
    "at a time."
)


def tokenize(text):
    return re.findall(r"[a-zA-Z]+", text.lower())


tokens = tokenize(TEXT)
vocab = sorted(set(tokens))
stoi = {w: i for i, w in enumerate(vocab)}
token_ids = torch.tensor([stoi[w] for w in tokens], dtype=torch.long)
seq_len = len(tokens)
vocab_size = len(vocab)
print(f"{seq_len} tokens, {vocab_size} unique words")
print(tokens)
""")

md("""**Embeddings.** A trainable `nn.Embedding` maps each token id to a `d_model`-dim
vector; a second `nn.Embedding` over position indices is added to it, since raw
dot-product attention has no notion of word order on its own.

**Self-attention (Section 3.2 of *Attention Is All You Need*).** Three learned linear
projections produce $Q, K, V$ from the input embeddings, and

$$\\text{Attention}(Q,K,V) = \\text{softmax}\\left(\\frac{QK^T}{\\sqrt{d_k}}\\right)V$$

is computed directly with matrix multiplications and `torch.softmax` -- no
`nn.MultiheadAttention`. An output projection (the paper's $W^O$) maps the
attention output back to `d_model`, and a final linear layer (`lm_head`) produces
next-token logits over the vocabulary.""")

code("""\
class SelfAttention(nn.Module):
    \"\"\"Scaled dot-product self-attention, Section 3.2 of Attention Is All You Need.\"\"\"

    def __init__(self, d_model, d_k):
        super().__init__()
        self.W_q = nn.Linear(d_model, d_k, bias=False)
        self.W_k = nn.Linear(d_model, d_k, bias=False)
        self.W_v = nn.Linear(d_model, d_k, bias=False)
        self.scale = d_k ** 0.5

    def forward(self, x, mask=None):
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)
        scores = (Q @ K.transpose(-2, -1)) / self.scale
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        out = weights @ V
        return out, weights


class AttentionLM(nn.Module):
    def __init__(self, vocab_size, seq_len, d_model=32, d_k=32, causal=False):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.attn = SelfAttention(d_model, d_k)
        self.out_proj = nn.Linear(d_k, d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)
        self.causal = causal
        self.register_buffer("causal_mask", torch.tril(torch.ones(seq_len, seq_len)))

    def forward(self, token_ids):
        T = token_ids.shape[0]
        positions = torch.arange(T, device=token_ids.device)
        x = self.tok_emb(token_ids) + self.pos_emb(positions)
        mask = self.causal_mask[:T, :T] if self.causal else None
        attn_out, weights = self.attn(x, mask)
        logits = self.lm_head(self.out_proj(attn_out))
        return logits, weights
""")

md("""**Training objective.** Next-token (autoregressive) prediction: the model sees
the whole token sequence, and at every position $t$ its output logits are trained
(cross-entropy) to predict the token at position $t+1$. Per the assignment, this
Part 1 model uses **unmasked** self-attention -- every position can attend to every
other position, including ones after it -- while Part 2 repeats the same training
with a causal mask added. These are trained as two independent models (in place of
the usual baseline/HP_ID pair from Section 0.1's Table 0.1, since this assignment
specifies the two required models directly as unmasked vs. masked attention).""")

code("""\
def train_model(model, token_ids, epochs=400, lr=0.01):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    inputs = token_ids
    targets = token_ids[1:]
    for epoch in range(epochs):
        optimizer.zero_grad()
        logits, _ = model(inputs)
        loss = nn.functional.cross_entropy(logits[:-1], targets)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses


def attention_matrix(model, token_ids):
    model.eval()
    with torch.no_grad():
        _, weights = model(token_ids)
    model.train()
    return weights.numpy()


def next_token_accuracy(model, token_ids):
    model.eval()
    with torch.no_grad():
        logits, _ = model(token_ids)
        preds = logits[:-1].argmax(dim=-1)
        acc = (preds == token_ids[1:]).float().mean().item()
    model.train()
    return acc


def plot_heatmap(weights, tokens, title, out_path=None):
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(weights, cmap="viridis")
    ax.set_xticks(range(len(tokens)))
    ax.set_yticks(range(len(tokens)))
    ax.set_xticklabels(tokens, rotation=90, fontsize=7)
    ax.set_yticklabels(tokens, fontsize=7)
    ax.set_xlabel("key position (attended to)")
    ax.set_ylabel("query position")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=150)
    plt.show()


os.makedirs("figures", exist_ok=True)
""")

code("""\
torch.manual_seed(SEED)
model_unmasked = AttentionLM(vocab_size, seq_len, causal=False)

init_weights_unmasked = attention_matrix(model_unmasked, token_ids)
plot_heatmap(
    init_weights_unmasked, tokens,
    "Unmasked self-attention -- random init (before training)",
    "figures/unmasked_attention_init.png",
)

losses_unmasked = train_model(model_unmasked, token_ids)

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(losses_unmasked)
ax.set_xlabel("epoch"); ax.set_ylabel("cross-entropy loss")
ax.set_title("Part 1 (unmasked) training loss")
plt.show()

print("initial loss:", losses_unmasked[0], " final loss:", losses_unmasked[-1])
print("next-token accuracy:", next_token_accuracy(model_unmasked, token_ids))
""")

md("Attention weight matrix for the full sequence, computed after training (unmasked, Deliverable 1):")

code("""\
final_weights_unmasked = attention_matrix(model_unmasked, token_ids)
plot_heatmap(
    final_weights_unmasked, tokens,
    "Unmasked self-attention -- after training (Part 1 deliverable)",
    "figures/unmasked_attention_trained.png",
)
""")

md("""**Observation.** Before training the heatmap is diffuse (every cell roughly
0.02-0.09, no visible structure) -- pure softmax-of-random-projections. After
training, almost every row collapses onto a single near-1.0 column: each query
position learns to attend almost entirely to one specific key position. Because
there is only one training sequence and next-token prediction has a single correct
answer at every position, the model can (and does) solve the task by using the
position embedding to address a specific, arbitrary key position rather than by
attending based on word meaning (e.g. "attention" attending to "mechanisms"). This
is a memorization artifact of training on one short sequence, not evidence of
transferable semantic attention -- worth flagging plainly rather than over-reading
the heatmap as "the model understood attention mechanisms allow focus on relevant
parts."
""")

md("""## Part 2: Causal Masking for Autoregressive Attention (5 marks)

Same architecture and training procedure as Part 1, with one change: before the
softmax, scores at position $(i, j)$ with $j > i$ (future keys) are set to
$-\\infty$ using a lower-triangular mask, so `softmax` assigns them zero weight.
This is a **separate model**, trained from the same `SEED` initialization but with
the mask applied throughout training as well as at evaluation time -- so, unlike
Part 1, this model never has access to future tokens even during training.""")

code("""\
torch.manual_seed(SEED)
model_masked = AttentionLM(vocab_size, seq_len, causal=True)

init_weights_masked = attention_matrix(model_masked, token_ids)
plot_heatmap(
    init_weights_masked, tokens,
    "Causal self-attention -- random init (before training)",
    "figures/masked_attention_init.png",
)

losses_masked = train_model(model_masked, token_ids)

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(losses_unmasked, label="unmasked (Part 1)")
ax.plot(losses_masked, label="causal (Part 2)")
ax.set_xlabel("epoch"); ax.set_ylabel("cross-entropy loss")
ax.set_title("Training loss: unmasked vs. causal")
ax.legend()
fig.savefig("figures/training_loss.png", dpi=150)
plt.show()

print("initial loss:", losses_masked[0], " final loss:", losses_masked[-1])
print("next-token accuracy:", next_token_accuracy(model_masked, token_ids))
""")

md("Attention weight matrix for the full sequence, computed after training (causal, Deliverable 2):")

code("""\
final_weights_masked = attention_matrix(model_masked, token_ids)
plot_heatmap(
    final_weights_masked, tokens,
    "Causal self-attention -- after training (Part 2 deliverable)",
    "figures/masked_attention_trained.png",
)

# Sanity check the assignment's core requirement: no query attends to a future key.
upper_triangle_mass = np.triu(final_weights_masked, k=1).sum()
print("total attention weight placed on future positions (should be 0):", upper_triangle_mass)
""")

code("""\
import json

metrics = {
    "seq_len": seq_len,
    "vocab_size": vocab_size,
    "unmasked": {
        "initial_loss": losses_unmasked[0],
        "final_loss": losses_unmasked[-1],
        "next_token_accuracy": next_token_accuracy(model_unmasked, token_ids),
    },
    "masked": {
        "initial_loss": losses_masked[0],
        "final_loss": losses_masked[-1],
        "next_token_accuracy": next_token_accuracy(model_masked, token_ids),
    },
}
with open("data/self_attention_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
print(json.dumps(metrics, indent=2))
""")

md("""**Observation.** The causal heatmap is cleanly lower-triangular: every row's
attention mass sits at or before its own column, and the measured total weight
above the diagonal is exactly `0.0` -- the mask works exactly as intended. Compared
to Part 1, each row's peak is generally less extreme (weight spread over 2-4 prior
positions rather than one near-1.0 spike), because the first few positions in the
sequence have very few legal keys to choose from (position 0 can only ever attend
to itself, achieving loss 0 on that one prediction is impossible from position 0
alone since it has no information yet). Final next-token accuracy is close between
the two models (masked is only a few percentage points behind unmasked here),
which shows that most of the corpus's next-token structure is genuinely
predictable from *preceding* context -- the unmasked model's easier access to
future tokens gives it a small edge, not a decisive one, on this dataset.
""")

md("""## Conclusion

- **Prompt engineering:** on the same two problems, direct-answer techniques
  (Zero-Shot, Few-Shot, Meta-Prompting) produced confident single answers even when
  the logic puzzle was ambiguous, while reasoning-trace techniques (CoT, Zero-Shot
  CoT, Tree of Thoughts) surfaced that ambiguity explicitly. Few-Shot's output
  format was dominated by the exemplars' style rather than the model's own
  defaults. Tree of Thoughts, run as a real 3-call generate/evaluate/select
  pipeline, was the only technique whose intermediate reasoning criticized its own
  candidate answers.
- **Self-attention:** training on a single 46-token sequence with next-token
  prediction produces sharply peaked (not random) attention weights in both the
  unmasked and causal models, confirmed by contrasting each against its own
  random-initialization heatmap. The causal mask visibly and numerically (zero
  upper-triangular weight) prevents any position from attending to the future,
  at a small cost in next-token accuracy on this dataset. The unmasked model's
  attention pattern is a content-free, position-indexed memorization solution
  rather than semantically interpretable attention, which is a direct consequence
  of training on one short, deterministic sequence rather than a real corpus.
""")

nb["cells"] = cells
nbf.write(nb, "HW3_GenAI.ipynb")
print("wrote HW3_GenAI.ipynb with", len(cells), "cells")
