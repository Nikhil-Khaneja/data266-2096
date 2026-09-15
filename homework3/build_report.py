import base64
import json

with open("data/self_attention_metrics.json") as f:
    M = json.load(f)

with open("data/prompt_engineering_results.json") as f:
    PE = json.load(f)


def img_tag(path, alt):
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    return f'<img src="data:image/png;base64,{b64}" alt="{alt}">'


def esc(s):
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


html = f"""<!doctype html>
<html><head><meta charset="utf-8">
<title>HW3 Report</title>
<style>
body {{ font-family: -apple-system, Helvetica, Arial, sans-serif; max-width: 880px;
        margin: 40px auto; color: #1a1a1a; line-height: 1.5; }}
h1 {{ font-size: 24px; border-bottom: 2px solid #333; padding-bottom: 6px; }}
h2 {{ font-size: 19px; margin-top: 36px; border-bottom: 1px solid #ccc; padding-bottom: 4px; }}
h3 {{ font-size: 15px; margin-top: 22px; }}
pre {{ background: #f4f4f4; padding: 10px; border-radius: 4px; white-space: pre-wrap;
       font-size: 12px; border: 1px solid #ddd; }}
table {{ border-collapse: collapse; margin: 10px 0; }}
td, th {{ border: 1px solid #999; padding: 4px 10px; font-size: 13px; }}
img {{ max-width: 100%; margin: 10px 0; }}
.track {{ background: #fafafa; border-left: 3px solid #888; padding: 6px 12px; margin: 8px 0; }}
code {{ background: #eee; padding: 1px 4px; border-radius: 3px; }}
</style>
</head><body>

<h1>HW3 -- DATA266: Prompt Engineering &amp; Self-Attention From Scratch</h1>

<p><b>SID4</b> = 2096 &nbsp; <b>SEED</b> = 2096 &nbsp; <b>SLICE</b> = 96 &nbsp;
<b>HP_ID</b> = 2 &nbsp; <b>CLS_A</b> = 6 &nbsp; <b>CLS_B</b> = 9<br>
Only SEED is referenced by this assignment (reproducibility of the attention
model training and of any random_state); SLICE/HP_ID/CLS_A/CLS_B are reported
per the standing Section 0.1 requirement but not otherwise used here.</p>

<h2>Part 0: Prompt Engineering Techniques</h2>

<p>All six techniques were run with LangChain against a Groq-hosted LLM
(<code>ChatOpenAI</code> pointed at Groq's OpenAI-compatible endpoint,
<code>openai/gpt-oss-120b</code>, temperature 0 except the Tree-of-Thoughts
branch-generation call at temperature 0.8). Two problems were reused across all
six techniques for direct comparison:</p>

<p><b>Track A (math):</b> "A bakery bakes 144 cupcakes. They are packed into
boxes of 12. The bakery sells 3 boxes in the morning and 4 boxes in the
afternoon, at $15 per box. How much money did the bakery make by the end of the
day?" (correct answer: $105)</p>

<p><b>Track B (logic):</b> "Amy, Ben, and Cara each own a different pet: a cat,
a dog, and a fish. Amy does not own the cat. Ben does not own the dog or the
fish. Who owns which pet?" -- intentionally under-constrained: the clues force
Ben = cat but leave Amy/Cara swappable between dog and fish.</p>
"""

technique_titles = {
    "zero_shot": "1. Zero-Shot",
    "few_shot": "2. Few-Shot",
    "chain_of_thought": "3. Chain-of-Thought",
    "zero_shot_cot": "4. Zero-Shot CoT",
    "meta_prompting": "5. Meta-Prompting",
    "tree_of_thoughts": "6. Tree of Thoughts",
}

for key, title in technique_titles.items():
    html += f"<h3>{title}</h3>\n"
    for track in ["A", "B"]:
        val = PE[key][track]
        if isinstance(val, dict):
            body = (
                "BRANCHES:\n" + val["branches"] + "\n\nEVALUATION:\n" + val["evaluation"]
                + "\n\nFINAL:\n" + val["final"]
            )
        else:
            body = val
        html += f'<div class="track"><b>Track {track}</b><pre>{esc(body)}</pre></div>\n'

html += """
<h3>Comparison and findings</h3>
<p>Both tracks were solved correctly on the arithmetic (Track A: <b>$105</b>,
agreed by every technique), so the interesting differences are in <i>how</i> the
answer is produced and <i>how the Track B ambiguity is handled</i>:</p>
<ul>
<li><b>Zero-Shot</b> shows some arithmetic reasoning unprompted on Track A, but
on Track B its own explanation asserts "the only remaining pet she can have is
the dog" -- which is false: fish also satisfies every stated constraint for Amy.
A confident, specific-sounding justification is invented for what is actually a
free choice.</li>
<li><b>Few-Shot</b> copies the terse, answer-only style of its exemplars almost
exactly ("$105." for A, one flat sentence for B) with no reasoning shown at all
-- exemplar format dominates the output far more than for any other
technique here.</li>
<li><b>Chain-of-Thought</b> (worked exemplar) and <b>Zero-Shot CoT</b> (bare
"let's think step by step") both walk through the arithmetic identically to
each other, and -- unlike Zero-Shot -- both explicitly surface the Track B
ambiguity ("there are two equally valid assignments"), presenting both
Amy-dog/Cara-fish and Amy-fish/Cara-dog as valid before settling on one.</li>
<li><b>Meta-Prompting</b> produces the most structured, labeled output. Its
SOLUTION step briefly acknowledges the ambiguity ("she can have either the dog
or the fish") but then assigns one arbitrarily, and its VERIFY step only checks
that the chosen assignment satisfies the constraints -- not that it is the
unique one -- so the ambiguity noted mid-reasoning never reaches the final
answer.</li>
<li><b>Tree of Thoughts</b>, run as a genuine 3-call generate/evaluate/select
pipeline, produced three methodologically distinct branches for Track B (an
elimination table, a direct deduction, a Venn-diagram argument) -- but all three
silently assumed the assignment was unique, and the evaluation stage likewise
called it "the same unique assignment" without catching the under-specification.
Here, ToT diversified <i>how</i> the puzzle was solved without diversifying
<i>what was assumed about it</i>, so it did no better than Zero-Shot or
Meta-Prompting at catching the ambiguity, despite costing 3x the LLM calls.</li>
</ul>
<p>Overall: techniques that force a visible step-by-step trace without a fixed
answer format (CoT, Zero-Shot CoT) were the most likely to surface that Track B
was under-constrained; Zero-Shot and Meta-Prompting stated one assignment as if
it were forced; Few-Shot's output shape came almost entirely from its
exemplars; and Tree of Thoughts diversified solution method but not the
underlying assumption. The ToT branch-generation call uses temperature 0.8, so
its exact wording is not bit-exact run to run -- the pattern above reflects the
run actually embedded in <code>HW3_GenAI.ipynb</code> and saved in
<code>data/prompt_engineering_results.json</code>.</p>
"""

html += f"""
<h2>Part 1: Scaled Dot-Product Self-Attention (unmasked)</h2>

<p>Dataset tokenized word-level (lowercase, punctuation stripped):
{M['seq_len']} tokens, {M['vocab_size']} unique words. A trainable
<code>nn.Embedding</code> (token id -&gt; vector) plus a learned positional
embedding feed a from-scratch scaled dot-product self-attention layer
(<code>Attention(Q,K,V) = softmax(QK^T / sqrt(d_k)) V</code>, Section 3.2 of
<i>Attention Is All You Need</i>, no <code>nn.MultiheadAttention</code>), followed
by an output projection and a linear head producing next-token logits. The model
is trained end-to-end with cross-entropy next-token prediction over the full
sequence.</p>

<p>Training loss fell from {M['unmasked']['initial_loss']:.3f} to
{M['unmasked']['final_loss']:.3f} over 400 epochs; final next-token accuracy
{M['unmasked']['next_token_accuracy']*100:.1f}%.</p>

{img_tag('figures/unmasked_attention_init.png', 'unmasked attention at random init')}
<p><i>Before training (random init): attention weights are diffuse, no
structure.</i></p>

{img_tag('figures/unmasked_attention_trained.png', 'unmasked attention after training')}
<p><i>After training (Part 1 deliverable): rows collapse onto sharp, near-1.0
peaks. Because there is only one training sequence and next-token prediction has
one correct answer per position, the model solves this by using the position
embedding to address a specific key position -- a memorization artifact of a
single short sequence, not evidence of transferable semantic attention.</i></p>

<h2>Part 2: Causal Masking for Autoregressive Attention</h2>

<p>Same architecture and training procedure, with a lower-triangular mask
applied to the attention scores before softmax (both during training and
evaluation), so no position can attend to a future position. This is a second,
independently trained model (same SEED-based init), standing in for the
"two trained models" comparison in place of a hyperparameter-arm pair.</p>

<p>Training loss fell from {M['masked']['initial_loss']:.3f} to
{M['masked']['final_loss']:.3f}; final next-token accuracy
{M['masked']['next_token_accuracy']*100:.1f}%. Total attention weight measured
above the diagonal after training: <b>0.0</b> (verified numerically in the
notebook), confirming the mask works exactly as intended.</p>

{img_tag('figures/masked_attention_trained.png', 'causal attention after training')}
<p><i>After training (Part 2 deliverable): a clean lower-triangular pattern --
every row's attention mass sits at or before its own column. Peaks are less
extreme than in Part 1 (mass spread over 2-4 prior positions rather than one
near-1.0 spike), since early positions have very few legal keys to choose
from.</i></p>

{img_tag('figures/training_loss.png', 'training loss comparison')}

<h2>Conclusion</h2>
<p><b>Prompt engineering:</b> on the same two problems, direct-answer techniques
(Zero-Shot, Few-Shot, Meta-Prompting) produced confident single answers even
when the logic puzzle was ambiguous, while the plain step-by-step traces
(Chain-of-Thought, Zero-Shot CoT) surfaced that ambiguity explicitly. Tree of
Thoughts diversified solution method but, in this run, not the underlying
assumption, so it did not automatically catch the ambiguity either.</p>
<p><b>Self-attention:</b> training on a single {M['seq_len']}-token sequence with
next-token prediction produces sharply peaked (not random) attention weights in
both the unmasked and causal models, confirmed against each model's own
random-init heatmap. The causal mask visibly and numerically (zero
upper-triangular weight) prevents any position from attending to the future, at
a small cost in next-token accuracy on this tiny dataset
({M['unmasked']['next_token_accuracy']*100:.1f}% unmasked vs.
{M['masked']['next_token_accuracy']*100:.1f}% masked). The unmasked model's
attention pattern is a content-free, position-indexed memorization solution
rather than semantically interpretable attention -- a direct consequence of
training on one short, deterministic sequence rather than a real corpus.</p>

</body></html>
"""

with open("report.html", "w") as f:
    f.write(html)
print("wrote report.html,", len(html), "bytes")
