import json
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

SID4 = 2096
SEED = SID4
SLICE = SID4 % 1000
HP_ID = SID4 % 6
CLS_A = SID4 % 10
CLS_B = (CLS_A + 1 + ((SID4 // 10) % 9)) % 10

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


class SelfAttention(nn.Module):
    """Scaled dot-product self-attention, Section 3.2 of Attention Is All You Need."""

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
        targets = token_ids[1:]
        acc = (preds == targets).float().mean().item()
    model.train()
    return acc


def plot_heatmap(weights, tokens, title, out_path):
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
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_all():
    tokens = tokenize(TEXT)
    vocab = sorted(set(tokens))
    stoi = {w: i for i, w in enumerate(vocab)}
    token_ids = torch.tensor([stoi[w] for w in tokens], dtype=torch.long)
    seq_len = len(tokens)
    vocab_size = len(vocab)

    os.makedirs("homework3/figures", exist_ok=True)
    os.makedirs("homework3/data", exist_ok=True)

    torch.manual_seed(SEED)
    model_unmasked = AttentionLM(vocab_size, seq_len, causal=False)
    init_weights_unmasked = attention_matrix(model_unmasked, token_ids)
    losses_unmasked = train_model(model_unmasked, token_ids)
    final_weights_unmasked = attention_matrix(model_unmasked, token_ids)
    acc_unmasked = next_token_accuracy(model_unmasked, token_ids)

    torch.manual_seed(SEED)
    model_masked = AttentionLM(vocab_size, seq_len, causal=True)
    init_weights_masked = attention_matrix(model_masked, token_ids)
    losses_masked = train_model(model_masked, token_ids)
    final_weights_masked = attention_matrix(model_masked, token_ids)
    acc_masked = next_token_accuracy(model_masked, token_ids)

    plot_heatmap(
        init_weights_unmasked, tokens,
        "Unmasked self-attention -- random init (before training)",
        "homework3/figures/unmasked_attention_init.png",
    )
    plot_heatmap(
        final_weights_unmasked, tokens,
        "Unmasked self-attention -- after training (Part 1)",
        "homework3/figures/unmasked_attention_trained.png",
    )
    plot_heatmap(
        init_weights_masked, tokens,
        "Causal self-attention -- random init (before training)",
        "homework3/figures/masked_attention_init.png",
    )
    plot_heatmap(
        final_weights_masked, tokens,
        "Causal self-attention -- after training (Part 2)",
        "homework3/figures/masked_attention_trained.png",
    )

    metrics = {
        "seq_len": seq_len,
        "vocab_size": vocab_size,
        "unmasked": {
            "final_loss": losses_unmasked[-1],
            "initial_loss": losses_unmasked[0],
            "next_token_accuracy": acc_unmasked,
        },
        "masked": {
            "final_loss": losses_masked[-1],
            "initial_loss": losses_masked[0],
            "next_token_accuracy": acc_masked,
        },
    }
    with open("homework3/data/self_attention_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(losses_unmasked, label="unmasked (Part 1)")
    ax.plot(losses_masked, label="causal (Part 2)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("cross-entropy loss")
    ax.set_title("Next-token prediction training loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig("homework3/figures/training_loss.png", dpi=150)
    plt.close(fig)

    print("tokens:", tokens)
    print("vocab size:", vocab_size)
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    run_all()
