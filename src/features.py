"""
Part 2 - Feature groups for JobGuard.

The groups are kept SEPARATE on purpose: the paper's RQ2 asks which kind of
feature survives LLM rewriting, so each group must be testable on its own.

    F1  TF-IDF                         <- Stage 2 (this file, now)
    F2  Word2Vec / GloVe embeddings    <- Stage 3 (to add)
    F3  red flags, NER, style stats    <- Stage 4 (to add)
    F4  metadata                       <- Stage 5 (to add)

Input: the cleaned files from text_prep.py (data/interim/*_text.parquet).

Use from another script in src/:
    from features import load_split, fit_tfidf, load_tfidf
    vec = load_tfidf()                              # the fitted vectorizer
    X_train = vec.transform(load_split("train")["clean_text"])

Or load the saved matrices directly (fastest):
    import scipy.sparse as sp
    X_train = sp.load_npz("data/features/F1_tfidf_train.npz")

Run once from the repo root:
    python src/features.py
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

INTERIM_DIR = Path("data/interim")
FEATURES_DIR = Path("data/features")
MODELS_DIR = Path("models")
TFIDF_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"

# Order matters only for printing; every split is transformed the same way.
SPLITS = ["train", "val", "test", "llm_original_subset", "llm_rewritten"]
LABEL = "fraudulent"


def load_split(name):
    """Read one cleaned split, e.g. load_split("train")."""
    return pd.read_parquet(INTERIM_DIR / f"{name}_text.parquet")


# ---------------------------------------------------------------------------
# F1 - TF-IDF
# ---------------------------------------------------------------------------
def make_tfidf():
    """Settings from the project plan: unigrams + bigrams, min_df=3, ~20,000 features."""
    return TfidfVectorizer(
        # clean_text is already tokenized + lemmatized, so only split on spaces.
        # sklearn's default would re-tokenize and undo our cleaning choices.
        # str.split (built in) also keeps the saved file loadable from ANY
        # script: the API and Menna's models can open it without this file.
        tokenizer=str.split,
        token_pattern=None,
        lowercase=False,      # already lowercased by clean_text
        ngram_range=(1, 2),   # single words + 2-word phrases ("no experience")
        min_df=3,             # a term must appear in >= 3 train posts (drops typos)
        max_features=20_000,  # keep the 20,000 most frequent terms
        sublinear_tf=True,    # 1 + log(count): a word said 10x is not 10x more important
        dtype=np.float32,     # half the memory, same results
    )


def fit_tfidf(train_texts):
    """Fit on TRAIN ONLY. If val/test words shaped the vocabulary, the test
    score would be slightly optimistic (information leaking from test)."""
    vec = make_tfidf()
    vec.fit(train_texts)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(vec, TFIDF_PATH)
    return vec


def load_tfidf():
    return joblib.load(TFIDF_PATH)


def coverage(vec, texts):
    """Share of words in these texts that the TF-IDF vocabulary knows.
    Lower coverage on rewritten posts = the LLM used words the model never saw."""
    vocab = vec.vocabulary_
    total = known = 0
    for t in texts:
        words = t.split()
        total += len(words)
        known += sum(w in vocab for w in words)
    return known / total if total else 0.0


def top_terms_by_class(vec, X, y, n=20):
    """Terms whose average TF-IDF differs most between fake and real (train).
    Good for the NLP report and for RQ4 (do they match known scam signs?)."""
    names = np.array(vec.get_feature_names_out())
    y = np.asarray(y)
    fake = np.asarray(X[y == 1].mean(axis=0)).ravel()
    real = np.asarray(X[y == 0].mean(axis=0)).ravel()
    diff = fake - real
    return list(names[np.argsort(-diff)[:n]]), list(names[np.argsort(diff)[:n]])


def build_f1():
    """Fit TF-IDF on train, transform every split, save matrices + labels."""
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    data = {name: load_split(name) for name in SPLITS if (INTERIM_DIR / f"{name}_text.parquet").exists()}

    vec = fit_tfidf(data["train"]["clean_text"])
    print(f"F1 TF-IDF: {len(vec.vocabulary_):,} terms "
          f"({sum(' ' in t for t in vec.vocabulary_):,} bigrams) -> {TFIDF_PATH}")

    for name, df in data.items():
        X = vec.transform(df["clean_text"])
        sp.save_npz(FEATURES_DIR / f"F1_tfidf_{name}.npz", X)
        # Labels and ids saved next to the matrix so rows always line up.
        keep = [c for c in ["job_id", LABEL, "rewrite_model", "prompt_id"] if c in df.columns]
        df[keep].to_parquet(FEATURES_DIR / f"labels_{name}.parquet", index=False)
        print(f"  {name:20s} {X.shape[0]:6,} x {X.shape[1]:,}  "
              f"word coverage {coverage(vec, df['clean_text']):.1%}")

    X_train = sp.load_npz(FEATURES_DIR / "F1_tfidf_train.npz")
    fake_terms, real_terms = top_terms_by_class(vec, X_train, data["train"][LABEL])
    print("\nTerms most typical of FAKE posts:", ", ".join(fake_terms))
    print("Terms most typical of REAL posts:", ", ".join(real_terms))


if __name__ == "__main__":
    build_f1()
