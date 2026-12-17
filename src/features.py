"""
Part 2 - Feature groups for JobGuard.

The groups are kept SEPARATE on purpose: the paper's RQ2 asks which kind of
feature survives LLM rewriting, so each group must be testable on its own.

    F1  TF-IDF                         <- Stage 2
    F2  Word2Vec / GloVe embeddings    <- Stage 3
    F3  red flags, NER, style stats    <- Stage 4
    F4  metadata                       <- Stage 5

Input: the cleaned files from text_prep.py (data/interim/*_text.parquet).

Use from another script in src/:
    from features import load_split, fit_tfidf, load_tfidf
    vec = load_tfidf()                              # the fitted vectorizer
    X_train = vec.transform(load_split("train")["clean_text"])

Or load the saved matrices directly (fastest):
    import scipy.sparse as sp, numpy as np
    X_train = sp.load_npz("data/features/F1_tfidf_train.npz")       # F1
    E_train = np.load("data/features/F2_glove_train.npy")           # F2 (also w2v_cbow, w2v_skipgram)

Build one group at a time from the repo root (name the group on purpose, so
nobody overwrites the shared F1 files by accident):
    python src/features.py f1     # TF-IDF (already built and pushed - don't re-run)
    python src/features.py f2     # Word2Vec CBOW + Skip-gram + GloVe
    python src/features.py f3     # red flags + NER + style stats
    python src/features.py f4     # metadata
"""

import sys
import time
import zlib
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
SEED = 42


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


# ---------------------------------------------------------------------------
# F2 - embeddings (Word2Vec trained on train, and pretrained GloVe)
# ---------------------------------------------------------------------------
# A post becomes the AVERAGE of its word vectors (one 100-number vector per post).
# Unlike TF-IDF, similar words get similar vectors ("salary" ~ "pay"), so the
# model can generalise to words an LLM swapped in during rewriting.

W2V_DIM = 100
W2V_PATHS = {"cbow": MODELS_DIR / "w2v_cbow.kv", "skipgram": MODELS_DIR / "w2v_skipgram.kv"}
GLOVE_NAME = "glove-wiki-gigaword-100"  # 400k words, 100-d, ~128 MB, downloaded once

# Our special tokens are unknown to GloVe; map them to plain words it knows.
GLOVE_ALIAS = {"urltok": "url", "emailtok": "email", "phonetok": "phone", "moneytok": "money"}


def _stable_hash(text):
    # gensim seeds each word's start vector with hash(); Python's hash() changes
    # every run, so results would differ run to run. crc32 never changes.
    return zlib.crc32(text.encode("utf-8"))


def train_w2v(sentences, kind):
    """kind="cbow": predict a word from its neighbours (fast, good for frequent words).
    kind="skipgram": predict neighbours from a word (slower, better for rare words)."""
    from gensim.models import Word2Vec
    model = Word2Vec(
        sentences=sentences,
        vector_size=W2V_DIM,
        window=5,          # 5 words each side count as "context"
        min_count=3,       # same rule as TF-IDF: ignore words seen < 3 times
        sg=1 if kind == "skipgram" else 0,
        epochs=10,
        seed=SEED,
        workers=1,         # 1 thread = same result every run (needed for the paper)
        hashfxn=_stable_hash,
    )
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    # Save only the word vectors (.kv): small, and loadable from any script.
    model.wv.save(str(W2V_PATHS[kind]))
    return model.wv


def load_w2v(kind):
    from gensim.models import KeyedVectors
    return KeyedVectors.load(str(W2V_PATHS[kind]))


def load_glove():
    import gensim.downloader as api
    return api.load(GLOVE_NAME)


def mean_vectors(texts, kv, alias=None):
    """Average word vector per post + the share of words the embedding doesn't know (OOV)."""
    out = np.zeros((len(texts), kv.vector_size), dtype=np.float32)
    total = missing = 0
    for i, text in enumerate(texts):
        words = text.split()
        if alias:
            words = [alias.get(w, w) for w in words]
        known = [w for w in words if w in kv.key_to_index]
        total += len(words)
        missing += len(words) - len(known)
        if known:  # a post with no known words stays all zeros
            out[i] = kv[known].mean(axis=0)
    return out, (missing / total if total else 0.0)


def quick_check(X_tr, y_tr, X_va, y_va):
    """Same simple classifier on each embedding, only to COMPARE them
    (CBOW vs Skip-gram vs GloVe). Real tuning happens in Part 3."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, f1_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    clf = make_pipeline(StandardScaler(), LogisticRegression(
        class_weight="balanced", max_iter=3000, random_state=SEED))
    clf.fit(X_tr, y_tr)
    p = clf.predict_proba(X_va)[:, 1]
    return f1_score(y_va, (p >= 0.5).astype(int)), average_precision_score(y_va, p)


def build_f2():
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    data = {name: load_split(name) for name in SPLITS if (INTERIM_DIR / f"{name}_text.parquet").exists()}
    train_sentences = [t.split() for t in data["train"]["clean_text"]]

    embeddings = {}
    for kind in ["cbow", "skipgram"]:
        t0 = time.perf_counter()
        embeddings[f"w2v_{kind}"] = (train_w2v(train_sentences, kind), None)
        kv = embeddings[f"w2v_{kind}"][0]
        print(f"Word2Vec {kind}: {len(kv.key_to_index):,} words, trained in "
              f"{time.perf_counter() - t0:.0f}s -> {W2V_PATHS[kind]}")
    print("Loading GloVe (first time downloads ~128 MB)...")
    embeddings["glove"] = (load_glove(), GLOVE_ALIAS)

    oov, check = {}, {}
    y = {name: df[LABEL].to_numpy() for name, df in data.items()}
    for emb_name, (kv, alias) in embeddings.items():
        oov[emb_name] = {}
        mats = {}
        for name, df in data.items():
            X, share = mean_vectors(df["clean_text"].tolist(), kv, alias)
            np.save(FEATURES_DIR / f"F2_{emb_name}_{name}.npy", X)
            oov[emb_name][name] = share
            mats[name] = X
        check[emb_name] = quick_check(mats["train"], y["train"], mats["val"], y["val"])

    print("\nOut-of-vocabulary share (words the embedding doesn't know):")
    print(f"  {'split':20s}" + "".join(f"{e:>14s}" for e in embeddings))
    for name in data:
        print(f"  {name:20s}" + "".join(f"{oov[e][name]:>14.1%}" for e in embeddings))

    print("\nQuick comparison on val (same scaled LR for all, NOT tuned):")
    for e, (f1, ap) in check.items():
        print(f"  {e:14s} fraud F1 {f1:.3f}   PR-AUC {ap:.3f}")

    print("\nNearest words (sanity check - similar words should be close):")
    for word in ["whatsapp", "earn", "urgent", "salary"]:
        for kind in ["cbow", "skipgram"]:
            kv = embeddings[f"w2v_{kind}"][0]
            if word in kv.key_to_index:
                near = ", ".join(w for w, _ in kv.most_similar(word, topn=6))
                print(f"  {word:9s} {kind:9s} {near}")

    # Report for the NLP course.
    Path("reports").mkdir(exist_ok=True)
    lines = ["# F2 - Word embeddings", "",
             "Each post = average of its word vectors (100 numbers).",
             "Word2Vec trained on train only (window 5, min_count 3, 10 epochs, seed 42, 1 thread).",
             f"GloVe: pretrained `{GLOVE_NAME}`; our special tokens mapped to url/email/phone/money.", "",
             "## Out-of-vocabulary share", "",
             "| split | " + " | ".join(embeddings) + " |", "|---|" + "---|" * len(embeddings)]
    lines += ["| " + name + " | " + " | ".join(f"{oov[e][name]:.1%}" for e in embeddings) + " |"
              for name in data]
    lines += ["", "## Quick comparison on validation (scaled LR, not tuned)", "",
              "| embedding | fraud F1 | PR-AUC |", "|---|---|---|"]
    lines += [f"| {e} | {f1:.3f} | {ap:.3f} |" for e, (f1, ap) in check.items()]
    lines += ["", "Baseline to beat: TF-IDF + LR, val fraud F1 0.893 (reports/lr_baseline.md)."]
    Path("reports/f2_embeddings.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\nSaved: data/features/F2_*.npy, models/w2v_*.kv, reports/f2_embeddings.md")


# ---------------------------------------------------------------------------
# F3 - red flags, named entities, style stats
# ---------------------------------------------------------------------------
# Computed on full_text (capitals, "!" and "$" still there), NOT on clean_text.
# Column prefixes = sub-groups, so RQ2 can test each one separately:
#   rf_   red flags from public scam advice (regex)
#   cnt_  contact / money counts (from text_prep: url, email, phone, money)
#   ner_  spaCy named entities
#   sty_  writing style
# The regexes follow the project plan's list on purpose. They are NOT tuned on
# EMSCAD, so they stay an independent "what experts say" check (RQ4).
import re  # noqa: E402

RED_FLAGS = {
    "rf_personal_email": r"@(gmail|yahoo|hotmail|outlook|aol|ymail|live)\.",
    "rf_chat_app": r"\b(whatsapp|telegram|wechat|skype|viber|kik|signal app|hangouts?)\b",
    "rf_no_experience": r"\b(no (prior |previous )?experience( is)? (needed|required|necessary)"
                        r"|without experience|experience (is )?not (required|necessary)|no experience)\b",
    "rf_work_from_home": r"\b(work(ing)? (from|at) home|home[- ]based|from the comfort of your home"
                         r"|remote(ly)?|telecommut\w*)\b",
    "rf_earn_money": r"(\bearn\b|\bmake\b) (up to |over |as much as )?\$"
                     r"|\$\s?\d[\d,]*\s?(\+\s?)?(per|a|/)\s?(hour|hr|day|week)"
                     r"|\b(extra|additional) income\b|\bweekly pay|\bdaily pay|financial freedom|\bearn\b",
    "rf_urgent": r"\b(urgent(ly)?|immediate(ly)? (start|hire|hiring|available)|asap|apply (now|today)"
                 r"|hiring (now|immediately)|limited (positions|spots|openings))\b",
    "rf_upfront_fee": r"\b((registration|training|starter|application|processing|placement) fees?"
                      r"|pay (for|a) (training|kit|registration)|purchase (a |your )?(starter )?kit"
                      r"|refundable deposit)\b",
    "rf_id_bank_request": r"\b(social security|ssn|bank account|routing number|account details|bank details"
                          r"|passport|driver.?s licen[cs]e|credit card|copy of (your )?id)\b",
}
_RED_FLAGS_RE = {k: re.compile(v) for k, v in RED_FLAGS.items()}
_EMSCAD_PLACEHOLDER = re.compile(r"#(URL|EMAIL|PHONE)_[0-9a-fA-F]+#")
_WORD = re.compile(r"[A-Za-z]+")
NER_LABELS = ["ORG", "GPE", "MONEY", "PERSON"]


def red_flags(text):
    low = text.lower()
    flags = {k: int(bool(r.search(low))) for k, r in _RED_FLAGS_RE.items()}
    flags["rf_total"] = sum(flags.values())
    return flags


def style_stats(text):
    words = _WORD.findall(text)
    letters = sum(len(w) for w in words)
    upper = sum(c.isupper() for w in words for c in w)
    return {
        "sty_n_chars": len(text),
        "sty_n_words": len(words),
        "sty_caps_share": upper / letters if letters else 0.0,
        "sty_allcaps_words": sum(len(w) >= 2 and w.isupper() for w in words),
        "sty_exclamations": text.count("!"),
        "sty_avg_word_len": letters / len(words) if words else 0.0,
    }


def ner_counts(texts, batch_size=64):
    """Counts of ORG / GPE / MONEY / PERSON per post. A post with no company
    (ORG) or no place (GPE) mentioned gets a "missing" flag, as the plan asks."""
    import spacy
    nlp = spacy.load("en_core_web_sm", disable=["parser", "tagger", "attribute_ruler", "lemmatizer"])
    # EMSCAD placeholders confuse NER (e.g. "#URL_86fd...#" as an ORG): blank them first.
    cleaned = (_EMSCAD_PLACEHOLDER.sub(" ", t)[:100_000] for t in texts)
    rows = []
    for doc in nlp.pipe(cleaned, batch_size=batch_size):
        c = {f"ner_{lab.lower()}": 0 for lab in NER_LABELS}
        for ent in doc.ents:
            if ent.label_ in NER_LABELS:
                c[f"ner_{ent.label_.lower()}"] += 1
        c["ner_no_org"] = int(c["ner_org"] == 0)
        c["ner_no_gpe"] = int(c["ner_gpe"] == 0)
        rows.append(c)
    return rows


def f3_frame(df):
    texts = df["full_text"].tolist()
    rf = pd.DataFrame([red_flags(t) for t in texts])
    cnt = df[["n_url", "n_email", "n_phone", "n_money"]].reset_index(drop=True)
    cnt.columns = ["cnt_url", "cnt_email", "cnt_phone", "cnt_money"]
    ner = pd.DataFrame(ner_counts(texts))
    sty = pd.DataFrame([style_stats(t) for t in texts])
    return pd.concat([rf, cnt, ner, sty], axis=1)


def build_f3():
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    frames, labels = {}, {}
    for name in SPLITS:
        path = INTERIM_DIR / f"{name}_text.parquet"
        if not path.exists():
            continue
        df = load_split(name)
        t0 = time.perf_counter()
        frames[name] = f3_frame(df)
        labels[name] = df[LABEL].to_numpy()
        frames[name].to_parquet(FEATURES_DIR / f"F3_flags_{name}.parquet", index=False)
        print(f"F3 {name:20s} {frames[name].shape[0]:6,} x {frames[name].shape[1]}  "
              f"({time.perf_counter() - t0:.0f}s)")

    tr, ytr = frames["train"], labels["train"]
    by_class = pd.DataFrame({"fake": tr[ytr == 1].mean(), "real": tr[ytr == 0].mean()})
    # Before/after rewriting on the SAME posts: describes the features only,
    # no model is trained or chosen on it.
    shift = None
    if "llm_original_subset" in frames and "llm_rewritten" in frames:
        o, r = frames["llm_original_subset"], frames["llm_rewritten"]
        yo, yr = labels["llm_original_subset"], labels["llm_rewritten"]
        shift = pd.DataFrame({
            "fake_orig": o[yo == 1].mean(), "fake_rewr": r[yr == 1].mean(),
            "real_orig": o[yo == 0].mean(), "real_rewr": r[yr == 0].mean(),
        })

    print("\nTrain mean per class (rf_/ner_no_ = share of posts; others = average):")
    print(by_class.round(3).to_string())
    if shift is not None:
        print("\nBefore -> after LLM rewriting (same posts):")
        print(shift.round(3).to_string())

    lines = ["# F3 - Red flags, named entities, style", "",
             "Computed on full_text (case, '!' and '$' kept). Prefixes: rf_ red flags (regex from",
             "public scam advice, not tuned on EMSCAD), cnt_ contact/money counts, ner_ spaCy entities,",
             "sty_ writing style. rf_ and ner_no_ columns are 0/1, so their mean = share of posts.", "",
             "## Train: fake vs real", "", "| feature | fake | real |", "|---|---|---|"]
    lines += [f"| {k} | {v['fake']:.3f} | {v['real']:.3f} |" for k, v in by_class.iterrows()]
    if shift is not None:
        lines += ["", "## Same posts before -> after LLM rewriting", "",
                  "| feature | fake original | fake rewritten | real original | real rewritten |",
                  "|---|---|---|---|---|"]
        lines += [f"| {k} | {v['fake_orig']:.3f} | {v['fake_rewr']:.3f} | {v['real_orig']:.3f} | "
                  f"{v['real_rewr']:.3f} |" for k, v in shift.iterrows()]
    Path("reports").mkdir(exist_ok=True)
    Path("reports/f3_flags.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\nSaved: data/features/F3_flags_*.parquet, reports/f3_flags.md")


# ---------------------------------------------------------------------------
# F4 - metadata (the non-text columns of a post)
# ---------------------------------------------------------------------------
# Column prefixes = sub-groups:
#   meta_  yes/no columns from EMSCAD (logo, screening questions, remote, salary)
#   miss_  text field left EMPTY (Ziad's strongest signal: no company profile)
#   cat_   one-hot categories (employment type, experience, education, industry, function)
#
# Caveat for RQ2 (say it in the paper): LLM rewriting changes only the text, so
# F4 is identical before and after rewriting. It will look "robust" by design.

F4_BINARY = ["has_company_logo", "has_questions", "telecommuting", "has_salary"]
F4_MISSING_TEXT = ["company_profile", "requirements", "benefits"]  # title/description are never empty
F4_CATEGORIES = ["employment_type", "required_experience", "required_education", "industry", "function"]
F4_ENCODER_PATH = MODELS_DIR / "f4_encoder.joblib"
F4_MIN_FREQ = 20  # a category needs >= 20 train posts to get its own column; rarer ones -> "infrequent"


def make_f4_encoder():
    """One-hot, fitted on train only. Rare categories (e.g. small industries) are
    merged into one "infrequent" column so the model can't memorise tiny groups;
    a category never seen in train goes there too (no crash in the app)."""
    from sklearn.preprocessing import OneHotEncoder
    return OneHotEncoder(min_frequency=F4_MIN_FREQ, handle_unknown="infrequent_if_exist",
                         sparse_output=False, dtype=np.float32)


def f4_frame(df, encoder):
    meta = df[F4_BINARY].astype(int).add_prefix("meta_").reset_index(drop=True)
    miss = pd.DataFrame({f"miss_{c}": (df[c].fillna("").str.strip() == "").astype(int).to_numpy()
                         for c in F4_MISSING_TEXT})
    cats = df[F4_CATEGORIES].fillna("Unknown").astype(str)
    onehot = pd.DataFrame(encoder.transform(cats),
                          columns=["cat_" + n for n in encoder.get_feature_names_out(F4_CATEGORIES)])
    return pd.concat([meta, miss, onehot], axis=1)


def build_f4():
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    data = {name: load_split(name) for name in SPLITS if (INTERIM_DIR / f"{name}_text.parquet").exists()}

    encoder = make_f4_encoder()
    encoder.fit(data["train"][F4_CATEGORIES].fillna("Unknown").astype(str))
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(encoder, F4_ENCODER_PATH)

    frames = {}
    for name, df in data.items():
        frames[name] = f4_frame(df, encoder)
        frames[name].to_parquet(FEATURES_DIR / f"F4_meta_{name}.parquet", index=False)
    n_cat = sum(c.startswith("cat_") for c in frames["train"].columns)
    print(f"F4 metadata: {frames['train'].shape[1]} columns "
          f"({len(F4_BINARY)} meta_, {len(F4_MISSING_TEXT)} miss_, {n_cat} cat_) -> data/features/F4_meta_*.parquet")

    # Fake vs real on train for the yes/no columns.
    tr, y = data["train"], data["train"][LABEL].to_numpy()
    flags = frames["train"][[c for c in frames["train"].columns if not c.startswith("cat_")]]
    by_class = pd.DataFrame({"fake": flags[y == 1].mean(), "real": flags[y == 0].mean()})
    print("\nTrain: share of posts (fake vs real)")
    print(by_class.round(3).to_string())

    # Categories with the highest fraud rate (only categories with >= 20 train posts).
    rows = []
    for col in F4_CATEGORIES:
        g = tr.groupby(tr[col].fillna("Unknown"))[LABEL].agg(["mean", "size"])
        g = g[g["size"] >= F4_MIN_FREQ]
        rows += [(col, idx, r["mean"], int(r["size"])) for idx, r in g.iterrows()]
    risky = sorted(rows, key=lambda r: -r[2])[:12]
    print("\nHighest fraud rate by category (train, >= 20 posts; overall rate "
          f"{y.mean():.1%}):")
    for col, val, rate, n in risky:
        print(f"  {col:20s} {val[:35]:35s} {rate:6.1%}  ({n} posts)")

    # Proof for the RQ2 caveat: metadata is unchanged by rewriting.
    same = None
    if "llm_original_subset" in data and "llm_rewritten" in data:
        o = frames["llm_original_subset"].assign(job_id=data["llm_original_subset"]["job_id"].to_numpy())
        r = frames["llm_rewritten"].assign(job_id=data["llm_rewritten"]["job_id"].to_numpy())
        merged = r.merge(o, on="job_id", suffixes=("_r", "_o"))
        cols = [c for c in frames["train"].columns]
        same = bool(all((merged[c + "_r"] == merged[c + "_o"]).all() for c in cols))
        print(f"\nF4 identical before/after rewriting on all {len(merged)} rewritten posts: {same}")

    lines = ["# F4 - Metadata", "",
             f"{frames['train'].shape[1]} columns: meta_ (logo, questions, remote, salary), miss_ (empty text field),",
             f"cat_ one-hot of {', '.join(F4_CATEGORIES)}; fitted on train,",
             f"categories with < {F4_MIN_FREQ} train posts merged into one 'infrequent' column.", "",
             "## Train: share of posts", "", "| feature | fake | real |", "|---|---|---|"]
    lines += [f"| {k} | {v['fake']:.3f} | {v['real']:.3f} |" for k, v in by_class.iterrows()]
    lines += ["", f"## Highest fraud rate by category (train, >= {F4_MIN_FREQ} posts; overall {y.mean():.1%})", "",
              "| column | value | fraud rate | posts |", "|---|---|---|---|"]
    lines += [f"| {c} | {v} | {rate:.1%} | {n} |" for c, v, rate, n in risky]
    if same is not None:
        lines += ["", f"F4 identical before/after LLM rewriting: **{same}**. Rewriting changes only text, "
                      "so F4 is robust by design (caveat for RQ2)."]
    Path("reports").mkdir(exist_ok=True)
    Path("reports/f4_metadata.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved: data/features/F4_meta_*.parquet, {F4_ENCODER_PATH}, reports/f4_metadata.md")


BUILDERS = {"f1": build_f1, "f2": build_f2, "f3": build_f3, "f4": build_f4}

if __name__ == "__main__":
    groups = [a.lower() for a in sys.argv[1:]]
    if not groups or any(g not in BUILDERS for g in groups):
        print("Name the feature group(s) to build, e.g.:  python src/features.py f2")
        print("Available:", ", ".join(BUILDERS))
        sys.exit(1)
    for g in groups:
        BUILDERS[g]()
