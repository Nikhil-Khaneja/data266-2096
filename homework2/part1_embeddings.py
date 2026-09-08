"""
Part 1: Embedding-based transfer learning on IMDB reviews.

Loads pretrained word2vec-google-news-300, records nearest neighbors for
5 target words, fine-tunes the embeddings on IMDB review text via gensim's
intersect_word2vec_format continued-training workflow, then re-extracts
neighbors and measures embedding drift.
"""
import json
import re
import time

import gensim.downloader as api
import numpy as np
from datasets import load_from_disk
from gensim.models import Word2Vec
from gensim.models.callbacks import CallbackAny2Vec
from sklearn.manifold import TSNE

TARGET_WORDS = ["cast", "score", "plot", "screen", "review"]
TOP_K = 3
VECTOR_SIZE = 300

TOKEN_RE = re.compile(r"[a-z]+")


def tokenize(text: str) -> list[str]:
    text = re.sub(r"<br\s*/?>", " ", text.lower())
    return TOKEN_RE.findall(text)


def neighbors_table(kv, words=TARGET_WORDS, k=TOP_K):
    out = {}
    for w in words:
        if w not in kv.key_to_index:
            out[w] = []
            continue
        out[w] = [(nb, float(sim)) for nb, sim in kv.most_similar(w, topn=k)]
    return out


def main():
    t0 = time.time()
    print("Loading pretrained word2vec-google-news-300 ...")
    model_path = api.load("word2vec-google-news-300", return_path=True)
    from gensim.models import KeyedVectors

    pretrained_kv = KeyedVectors.load_word2vec_format(model_path, binary=True)
    print(f"Loaded {len(pretrained_kv)} pretrained vectors in {time.time()-t0:.1f}s")

    print("\n=== BEFORE fine-tuning: top-3 nearest neighbors ===")
    before = neighbors_table(pretrained_kv)
    for w, nbs in before.items():
        print(f"{w}: {nbs}")

    print("\nLoading IMDB dataset ...")
    ds = load_from_disk("homework2/data/imdb_hf")
    train_texts = list(ds["train"]["text"]) + list(ds["unsupervised"]["text"])
    print(f"Total IMDB documents for fine-tuning corpus: {len(train_texts)}")

    print("Tokenizing IMDB reviews ...")
    sentences = [tokenize(t) for t in train_texts]

    print("Building vocab on IMDB corpus ...")
    model = Word2Vec(vector_size=VECTOR_SIZE, min_count=5, workers=4, sg=1, epochs=5)
    model.build_vocab(sentences)
    print(f"IMDB vocab size: {len(model.wv)}")

    # "Fine-tuning" a pretrained Word2Vec model means: start from the pretrained vectors
    # instead of random ones, then keep training on new text. gensim doesn't have a single
    # `fine_tune()` call for this, so it takes three steps:
    #   1. intersect_word2vec_format() copies in the pretrained vector for every word that's
    #      also in our IMDB vocab (words only in GoogleNews, not IMDB, are left out).
    #   2. vectors_lockf is gensim's per-word "is this vector allowed to be updated by
    #      training" switch. It defaults to locking (freezing) intersected vectors, so we set
    #      it to all-ones (unlocked) both before and after the intersect call.
    #   3. build_vocab(..., update=True) merges the GoogleNews vocabulary into our IMDB vocab
    #      so intersect_word2vec_format has full vocab coverage to match against.
    print("Intersecting with pretrained GoogleNews vectors (fine-tune init) ...")
    model.wv.vectors_lockf = np.ones(len(model.wv), dtype=np.float32)
    model.build_vocab([list(pretrained_kv.key_to_index.keys())], update=True)
    model.wv.vectors_lockf = np.ones(len(model.wv), dtype=np.float32)
    model.wv.intersect_word2vec_format(model_path, binary=True, lockf=1.0)

    class EpochLogger(CallbackAny2Vec):
        def __init__(self):
            self.epoch = 0

        def on_epoch_end(self, model):
            print(f"  epoch {self.epoch} done, loss={model.get_latest_training_loss()}")
            self.epoch += 1

    print("Fine-tuning on IMDB review text ...")
    t1 = time.time()
    model.train(
        sentences,
        total_examples=len(sentences),
        epochs=model.epochs,
        compute_loss=True,
        callbacks=[EpochLogger()],
    )
    print(f"Fine-tuning took {time.time()-t1:.1f}s")

    finetuned_kv = model.wv

    print("\n=== AFTER fine-tuning: top-3 nearest neighbors ===")
    after = neighbors_table(finetuned_kv)
    for w, nbs in after.items():
        print(f"{w}: {nbs}")

    print("\n=== Cosine similarity: original vs fine-tuned vector per word ===")
    shift_scores = {}
    for w in TARGET_WORDS:
        v_before = pretrained_kv[w]
        v_after = finetuned_kv[w]
        cos = float(
            np.dot(v_before, v_after)
            / (np.linalg.norm(v_before) * np.linalg.norm(v_after))
        )
        shift_scores[w] = cos
        print(f"{w}: cosine(before, after) = {cos:.4f}")

    most_shifted = min(shift_scores, key=shift_scores.get)
    least_shifted = max(shift_scores, key=shift_scores.get)
    print(f"\nMost shifted (lowest cosine): {most_shifted} ({shift_scores[most_shifted]:.4f})")
    print(f"Least shifted (highest cosine): {least_shifted} ({shift_scores[least_shifted]:.4f})")

    results = {
        "before": before,
        "after": after,
        "shift_scores": shift_scores,
        "most_shifted": most_shifted,
        "least_shifted": least_shifted,
    }
    with open("homework2/data/part1_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # t-SNE compresses the 300-dim vectors down to 2D so we can plot them. We collect one
    # list of vectors and a matching list of text labels: the target word's before and after
    # vectors, plus its neighbors from each, so the plot shows the whole shift at once.
    print(f"\nBuilding t-SNE plot for '{most_shifted}' ...")
    words_for_tsne = [most_shifted]
    vecs = [pretrained_kv[most_shifted]]
    labels = [f"{most_shifted} (before)"]

    for nb, _ in before[most_shifted]:
        vecs.append(pretrained_kv[nb])
        labels.append(f"{nb} (before-nn)")

    vecs.append(finetuned_kv[most_shifted])
    labels.append(f"{most_shifted} (after)")

    for nb, _ in after[most_shifted]:
        vecs.append(finetuned_kv[nb] if nb in finetuned_kv else pretrained_kv[nb])
        labels.append(f"{nb} (after-nn)")

    vecs = np.array(vecs)
    tsne = TSNE(n_components=2, perplexity=3, random_state=2096, init="pca")
    coords = tsne.fit_transform(vecs)

    np.save("homework2/data/tsne_coords.npy", coords)
    with open("homework2/data/tsne_labels.json", "w") as f:
        json.dump({"word": most_shifted, "labels": labels}, f, indent=2)

    print("Saved part1_results.json, tsne_coords.npy, tsne_labels.json")
    print(f"\nTotal script time: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
