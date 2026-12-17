"""
Part 2 / Stage 6b - Similarity search: "which known scams look like this post?"

For a new post, return the 5 most similar KNOWN scams (the fake TRAIN posts),
by cosine similarity on TF-IDF (same words) or GloVe (similar meaning).
The app's "Similar scams" page and the API's POST /similar reuse this.

Use from the API or another script in src/:
    from similarity import ScamSearch
    search = ScamSearch("tfidf")             # or "glove"
    search.find("Earn $500/day from home! No experience needed...", k=5)
    -> DataFrame: job_id, title, industry, family, similarity, snippet

Run from the repo root to build the index and test it on VALIDATION:
    python src/similarity.py
(needs: features.py f1 + f2, scam_families.py)
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp

FEATURES_DIR = Path("data/features")
INDEX_META = FEATURES_DIR / "scam_index.parquet"
INDEX_TFIDF = FEATURES_DIR / "scam_index_tfidf.npz"
INDEX_GLOVE = FEATURES_DIR / "scam_index_glove.npy"
REPORT_PATH = Path("reports/similarity.md")
NEAR_COPY = 0.8  # similarity above this = basically the same post text


def _unit_rows(M):
    """Length-normalise rows so a dot product = cosine similarity."""
    norms = np.linalg.norm(M, axis=1, keepdims=True)
    return M / np.where(norms == 0, 1, norms)


def build_index():
    """Index = the fake TRAIN posts only. Val/test fakes are never in it, so the
    evaluation below and the final test scores are not helped by looking them up."""
    labels = pd.read_parquet(FEATURES_DIR / "labels_train.parquet")
    fake = labels["fraudulent"].to_numpy() == 1
    text = pd.read_parquet("data/interim/train_text.parquet",
                           columns=["job_id", "title", "industry", "full_text"])[fake]
    meta = text.assign(snippet=text["full_text"].str.slice(0, 300)).drop(columns="full_text")
    fam_path = FEATURES_DIR / "scam_families_train.parquet"
    if fam_path.exists():
        meta = meta.merge(pd.read_parquet(fam_path), on="job_id", how="left")
    meta.reset_index(drop=True).to_parquet(INDEX_META, index=False)

    tfidf = sp.load_npz(FEATURES_DIR / "F1_tfidf_train.npz")[fake]   # already unit length
    sp.save_npz(INDEX_TFIDF, tfidf.tocsr())
    glove = np.load(FEATURES_DIR / "F2_glove_train.npy")[fake]
    np.save(INDEX_GLOVE, _unit_rows(glove).astype(np.float32))
    print(f"Scam index: {len(meta)} known scams (fake train posts) -> {INDEX_META}")


class ScamSearch:
    def __init__(self, method="tfidf"):
        if method not in ("tfidf", "glove"):
            raise ValueError('method must be "tfidf" or "glove"')
        self.method = method
        self.meta = pd.read_parquet(INDEX_META)
        if method == "tfidf":
            self.index = sp.load_npz(INDEX_TFIDF)
            self.vec = joblib.load("models/tfidf_vectorizer.joblib")
        else:
            from features import GLOVE_ALIAS, load_glove
            self.index = np.load(INDEX_GLOVE)
            self.kv, self.alias = load_glove(), GLOVE_ALIAS

    def embed_clean(self, clean_texts):
        """Vectors for texts that are ALREADY cleaned with clean_text()."""
        if self.method == "tfidf":
            return self.vec.transform(clean_texts)
        from features import mean_vectors
        vectors, _ = mean_vectors(list(clean_texts), self.kv, self.alias)
        return _unit_rows(vectors)

    def scores(self, clean_texts):
        """Cosine similarity of each text to every known scam: (n_texts, n_scams)."""
        sims = self.embed_clean(clean_texts) @ self.index.T
        return sims.toarray() if sp.issparse(sims) else np.asarray(sims)

    def find(self, raw_text, k=5, distinct=True):
        """Top-k similar known scams for one RAW post (cleaned here the same way as training).
        distinct=True skips repeats of the same template (same title), so the app
        shows k DIFFERENT scams instead of 4 copies of one."""
        from text_prep import clean_text
        sims = self.scores([clean_text(raw_text)])[0]
        order = np.argsort(-sims)
        hits = self.meta.iloc[order].assign(similarity=sims[order].round(3))
        if distinct:
            key = hits["title"].str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
            hits = hits[~key.duplicated()]
        return hits.head(k).reset_index(drop=True)


def evaluate():
    """On VALIDATION: is 'max similarity to a known scam' itself a fraud signal?
    Also: how many val fakes are near-copies of a train fake (template reuse)?"""
    from sklearn.metrics import average_precision_score, roc_auc_score
    val = pd.read_parquet("data/interim/val_text.parquet", columns=["clean_text", "fraudulent", "title"])
    y = val["fraudulent"].to_numpy()
    rows = []
    for method in ("tfidf", "glove"):
        search = ScamSearch(method)
        best = search.scores(val["clean_text"].tolist()).max(axis=1)
        rows.append({
            "method": method,
            "roc_auc": roc_auc_score(y, best),
            "pr_auc": average_precision_score(y, best),
            # Only meaningful for TF-IDF: averaged GloVe vectors of ANY two job
            # posts are already > 0.8 similar, so the cut-off tells nothing there.
            "near_copy_fake": (best[y == 1] >= NEAR_COPY).mean() if method == "tfidf" else np.nan,
            "near_copy_real": (best[y == 0] >= NEAR_COPY).mean() if method == "tfidf" else np.nan,
        })
    res = pd.DataFrame(rows)
    print("\nValidation: max similarity to a known scam, used alone as a fraud score")
    for r in rows:
        line = f"  {r['method']:6s} ROC-AUC {r['roc_auc']:.3f}  PR-AUC {r['pr_auc']:.3f}"
        if r["method"] == "tfidf":
            line += (f"  | near-copies (sim >= {NEAR_COPY}): {r['near_copy_fake']:.1%} of val fakes, "
                     f"{r['near_copy_real']:.1%} of val reals")
        print(line)

    # One worked example for the report / demo script.
    example = val[val["fraudulent"] == 1].iloc[0]
    search = ScamSearch("tfidf")
    sims = search.scores([example["clean_text"]])[0]
    order = np.argsort(-sims)
    ex = search.meta.iloc[order].assign(similarity=sims[order].round(3))
    key = ex["title"].str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
    ex = ex[~key.duplicated()].head(5)
    print(f"\nExample - val fake post: {example['title'].strip()}")
    for _, r in ex.iterrows():
        print(f"  {r['similarity']:.3f}  family {r.get('family', '-')}  {r['title'].strip()[:60]}")

    lines = ["# Similarity search", "",
             f"Index: {len(search.meta)} known scams (fake TRAIN posts). Cosine similarity on TF-IDF "
             "(same words) or GloVe mean vectors (similar meaning).", "",
             "## Validation: max similarity to a known scam as a fraud score", "",
             f"| method | ROC-AUC | PR-AUC | val fakes with a near-copy (>= {NEAR_COPY}) | val reals with one |",
             "|---|---|---|---|---|"]
    pct = lambda v: "n/a" if pd.isna(v) else f"{v:.1%}"  # noqa: E731
    lines += [f"| {r.method} | {r.roc_auc:.3f} | {r.pr_auc:.3f} | {pct(r.near_copy_fake)} | {pct(r.near_copy_real)} |"
              for r in res.itertuples()]
    lines += ["", "Near-copy share is n/a for GloVe: averaged vectors of any two job posts are already "
              f"> {NEAR_COPY} similar, so the cut-off says nothing there."]
    lines += ["", f"## Example: val fake post \"{example['title'].strip()}\"", "",
              "| similarity | family | title |", "|---|---|---|"]
    lines += [f"| {r['similarity']:.3f} | {r.get('family', '-')} | {r['title'].strip().replace('|', '/')} |"
              for _, r in ex.iterrows()]
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved: {INDEX_META}, {INDEX_TFIDF}, {INDEX_GLOVE}, {REPORT_PATH}")


if __name__ == "__main__":
    build_index()
    evaluate()
