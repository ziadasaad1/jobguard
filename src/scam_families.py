"""
Part 2 / Stage 6a - Scam families: KMeans on the TF-IDF of FAKE posts only.

Why: grouping fake posts shows which kinds of scams exist (e.g. work-from-home
data entry, "easy money" offers, copied company templates). The NLP report
shows them, and Part 4's RAG knowledge base reuses them as scam patterns.

Method:
1. Take the F1 TF-IDF rows of the fake TRAIN posts (val/test are not used).
2. LSA: TruncatedSVD to 100 dimensions + length-normalise. Standard for text
   clustering: it merges near-synonyms and makes KMeans much more stable than
   on 20,000 sparse columns.
3. KMeans, k = 8, seed 42, 20 restarts. The silhouette score rises slowly with k
   and has no clear peak (copied templates form many tiny tight groups), so k is
   chosen for readability: 8 families, each with >= 16 posts. Scores for k = 3..10
   are saved in the report so the choice is visible.
4. Describe each family by its top TF-IDF terms and most common titles.

Input : data/features/F1_tfidf_train.npz, labels_train.parquet,
        data/interim/train_text.parquet, models/tfidf_vectorizer.joblib
Output: models/scam_families.joblib            (SVD + normaliser + KMeans)
        data/features/scam_families_train.parquet (job_id -> family)
        reports/scam_families.md
        reports/figures/04_scam_families.png

Run from the repo root:
    python src/scam_families.py
"""

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.decomposition import TruncatedSVD  # noqa: E402
from sklearn.metrics import silhouette_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import Normalizer  # noqa: E402

SEED = 42
K = 8
K_RANGE = range(3, 11)
N_TOP = 10

FEATURES_DIR = Path("data/features")
MODEL_PATH = Path("models/scam_families.joblib")
ASSIGN_PATH = FEATURES_DIR / "scam_families_train.parquet"
REPORT_PATH = Path("reports/scam_families.md")
FIG_PATH = Path("reports/figures/04_scam_families.png")


def load_fakes():
    X = sp.load_npz(FEATURES_DIR / "F1_tfidf_train.npz")
    labels = pd.read_parquet(FEATURES_DIR / "labels_train.parquet")
    text = pd.read_parquet("data/interim/train_text.parquet",
                           columns=["job_id", "title", "industry", "function"])
    fake = labels["fraudulent"].to_numpy() == 1
    return X[fake], text[fake].reset_index(drop=True)


def make_lsa():
    return make_pipeline(TruncatedSVD(n_components=100, random_state=SEED), Normalizer(copy=False))


def describe(X, labels, posts, names):
    """Top terms (highest mean TF-IDF inside the family) + most common titles."""
    rows = []
    for c in range(K):
        m = labels == c
        mean = np.asarray(X[m].mean(axis=0)).ravel()
        top = np.argsort(-mean)[:N_TOP]
        rows.append({
            "family": c,
            "posts": int(m.sum()),
            "name": " / ".join(names[top[:3]]),   # automatic short name: top 3 terms
            "top_terms": list(names[top]),
            "top_weights": list(mean[top]),
            "titles": posts.loc[m, "title"].str.strip().value_counts().index[:3].tolist(),
            "industry": posts.loc[m, "industry"].value_counts().index[0],
        })
    return sorted(rows, key=lambda r: -r["posts"])


def plot_families(families, path):
    """Small multiples: one panel per family, top 8 terms as thin horizontal bars."""
    blue, ink, muted = "#257de0", "#191919", "#666666"
    fig, axes = plt.subplots(2, 4, figsize=(15, 7), dpi=150)
    for ax, fam in zip(axes.ravel(), families):
        terms, weights = fam["top_terms"][:8][::-1], fam["top_weights"][:8][::-1]
        ax.barh(range(len(terms)), weights, height=0.55, color=blue)
        ax.set_yticks(range(len(terms)), terms, fontsize=8.5, color=ink)
        ax.set_title(f"Family {fam['family']} · {fam['posts']} posts", fontsize=10,
                     color=ink, loc="left")
        ax.tick_params(axis="x", labelsize=7, colors=muted, length=0)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#e6e6e6", linewidth=0.6)
        ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle("Scam families: KMeans (k=8) on TF-IDF of fake train posts — "
                 "bar = mean TF-IDF of the term inside the family",
                 fontsize=11, color=ink, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main():
    X, posts = load_fakes()
    names = np.array(joblib.load("models/tfidf_vectorizer.joblib").get_feature_names_out())
    print(f"Fake train posts: {X.shape[0]}")

    lsa = make_lsa()
    Z = lsa.fit_transform(X)

    sil = {}
    for k in K_RANGE:
        lab = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit_predict(Z)
        sil[k] = silhouette_score(Z, lab, metric="cosine")
    print("Silhouette (higher = tighter clusters):",
          "  ".join(f"k={k}: {s:.3f}" for k, s in sil.items()))

    km = KMeans(n_clusters=K, n_init=20, random_state=SEED).fit(Z)
    labels = km.labels_

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"lsa": lsa, "kmeans": km}, MODEL_PATH)
    pd.DataFrame({"job_id": posts["job_id"], "family": labels}).to_parquet(ASSIGN_PATH, index=False)

    families = describe(X, labels, posts, names)
    plot_families(families, FIG_PATH)

    print(f"\nk = {K} families:")
    for f in families:
        print(f"  Family {f['family']} ({f['posts']:3d} posts) {', '.join(f['top_terms'][:8])}")
        print(f"      e.g. {' | '.join(t[:45] for t in f['titles'])}")

    lines = ["# Scam families (KMeans on TF-IDF of fake train posts)", "",
             f"{X.shape[0]} fake train posts. LSA (TruncatedSVD 100 + normalise), KMeans k={K}, "
             f"seed {SEED}, 20 restarts.", "",
             "Silhouette by k (cosine): " + ", ".join(f"k={k}: {s:.3f}" for k, s in sil.items()),
             "It rises slowly with no clear peak, so k=8 was chosen for readability.", "",
             "| family | posts | top terms | example titles | main industry |", "|---|---|---|---|---|"]
    lines += [f"| {f['family']} | {f['posts']} | {', '.join(f['top_terms'])} | "
              f"{' / '.join(t.replace('|', '/') for t in f['titles'])} | {f['industry']} |" for f in families]
    lines += ["", f"Figure: {FIG_PATH}"]
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved: {MODEL_PATH}, {ASSIGN_PATH}, {REPORT_PATH}, {FIG_PATH}")


if __name__ == "__main__":
    main()
