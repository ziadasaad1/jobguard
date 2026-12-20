"""
error_analysis.py - Part 3: error analysis of the final model (Voting-soft) on TEST.

Picks 20 mistakes at the val-tuned threshold:
  - all false positives (real posts flagged as fake), up to 10, most confident first
  - the most confident false negatives (fakes scored as real), filling up to 20
For each post it writes a readable card:
  facts (title, location, industry, logo / salary / profile), red flags that fired,
  near-copy check (cosine to the closest TRAIN scam and closest TRAIN real post, TF-IDF),
  words that pushed the LinearSVC member toward FAKE / REAL, short text snippets,
  and SUGGESTED reason tags (rules of thumb - to be checked by a human).

Optional --with-rewritten: 10 rewritten fakes the model missed whose score dropped the most
(original p -> rewritten p), for the RQ1 discussion.

Outputs:
  reports/error_analysis/test_mistakes.md     (read this)
  reports/error_analysis/test_mistakes.csv
  reports/error_analysis/rewritten_misses.md  (only with --with-rewritten)

Run:  python src/error_analysis.py
      python src/error_analysis.py --with-rewritten
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ml_utils import FEAT, ROOT, load_labels, load_X, load_y
from train_svm import MODEL_DIR
from train_trees import feature_names

OUT = ROOT / "reports" / "error_analysis"
TEXT_FIELDS = ["title", "company_profile", "description", "requirements", "benefits"]


# ---------------------------------------------------------------- data helpers
def load_posts(split):
    """Raw posts in the same row order as the labels/features."""
    lab = load_labels(split)
    if split == "llm_rewritten":
        df = pd.read_parquet(ROOT / "data" / "emscad_llm" / "test_rewritten.parquet")
        keys = ["job_id", "prompt_id"]
    elif split == "llm_original_subset":
        df = pd.read_parquet(ROOT / "data" / "emscad_llm" / "test_original_subset.parquet")
        keys = ["job_id"]
    else:
        df = pd.read_parquet(ROOT / "data" / "processed" / f"{split}.parquet")
        keys = ["job_id"]
    if all(k in df.columns for k in keys) and all(k in lab.columns for k in keys):
        df = lab[keys].merge(df, on=keys, how="left", suffixes=("", "_dup"))
    else:
        df = df.reset_index(drop=True)                 # fall back to row order
    assert len(df) == len(lab), f"{split}: posts ({len(df)}) and labels ({len(lab)}) differ"
    return df.reset_index(drop=True)


def col(df, *names, default=None):
    for n in names:
        if n in df.columns:
            return df[n]
    return pd.Series([default] * len(df))


def snippet(text, n):
    t = " ".join(str(text or "").split())
    return (t[:n] + "…") if len(t) > n else (t or "(empty)")


def linsvc_contributions(soft, X_all, rows, names, k=6):
    """Per-word push of the calibrated LinearSVC member (coef x scaled value)."""
    member = soft.named_estimators_["linsvc_all"]
    Xs = member.named_steps["scale"].transform(X_all[rows])
    cal = member.named_steps["clf"]
    coef = np.mean([c.estimator.coef_[0] for c in cal.calibrated_classifiers_], axis=0)
    out = []
    for i in range(Xs.shape[0]):
        row = Xs[i]
        idx, val = row.indices, row.data * coef[row.indices]
        order = np.argsort(val)
        fake = [(names[idx[j]], val[j]) for j in order[::-1][:k] if val[j] > 0]
        real = [(names[idx[j]], val[j]) for j in order[:k] if val[j] < 0]
        out.append((fake, real))
    return out


def fmt_words(pairs):
    return ", ".join(f"{n.replace('word: ', '')} ({v:+.2f})" for n, v in pairs) or "-"


# ---------------------------------------------------------------- main: test mistakes
def test_mistakes(soft, thr):
    split = "test"
    X = load_X("ALL", split, final=True)
    y = load_y(split)
    p = soft.predict_proba(X)[:, 1]
    pred = (p >= thr).astype(int)

    fp = np.where((pred == 1) & (y == 0))[0]
    fn = np.where((pred == 0) & (y == 1))[0]
    fp = fp[np.argsort(-p[fp])][:10]                       # most confident false alarms
    fn = fn[np.argsort(p[fn])][: 20 - len(fp)]             # most confident misses
    rows = np.concatenate([fp, fn])

    posts = load_posts(split)
    f3 = pd.read_parquet(FEAT / f"F3_flags_{split}.parquet")
    f4 = pd.read_parquet(FEAT / f"F4_meta_{split}.parquet")

    # near-copy check against TRAIN (TF-IDF rows are L2-normalised -> dot = cosine)
    Xtr1, ytr = load_X("F1", "train"), load_y("train")
    Xte1 = load_X("F1", split, final=True)[rows]
    sims = (Xte1 @ Xtr1.T).toarray()
    sim_fake = sims[:, ytr == 1].max(axis=1)
    sim_real = sims[:, ytr == 0].max(axis=1)

    # industry fraud rate in TRAIN (context for false alarms)
    tr_posts = load_posts("train")
    ind_rate = (pd.DataFrame({"ind": col(tr_posts, "industry").fillna("Unknown"), "y": ytr})
                .groupby("ind")["y"].agg(["mean", "size"]))

    names = feature_names("ALL", X.shape[1])
    contrib = linsvc_contributions(soft, X, rows, names)

    logo = col(f4, "meta_has_company_logo", "meta_logo", default=np.nan)
    sal = col(f4, "meta_has_salary", default=np.nan)
    noprof = col(f4, "miss_company_profile", default=np.nan)
    nwords = col(f3, "sty_n_words", default=np.nan)
    rf_cols = [c for c in f3.columns if c.startswith("rf_") and c != "rf_total"]
    q25, q75 = np.nanpercentile(nwords, 25), np.nanpercentile(nwords, 75)

    records, cards = [], []
    for k, i in enumerate(rows):
        kind = "FALSE ALARM (real → flagged fake)" if y[i] == 0 else "MISS (fake → passed as real)"
        industry = col(posts, "industry").fillna("Unknown").iloc[i]
        rate = ind_rate["mean"].get(industry, np.nan)
        flags = [c.replace("rf_", "") for c in rf_cols if f3[c].iloc[i] > 0]

        tags = []
        if y[i] == 0:                                       # false alarms
            if noprof.iloc[i] == 1: tags.append("no company profile")
            if logo.iloc[i] == 0: tags.append("no logo")
            if sal.iloc[i] == 1: tags.append("salary listed")
            if nwords.iloc[i] <= q25: tags.append("short post")
            if not np.isnan(rate) and rate >= 0.15: tags.append(f"high-fraud industry ({rate:.0%} in train)")
            if sim_fake[k] >= 0.8: tags.append("near-copy of a train scam")
            if flags: tags.append("red flags fired")
        else:                                               # misses
            if noprof.iloc[i] == 0 and logo.iloc[i] == 1: tags.append("looks legit: profile + logo")
            if sim_real[k] >= 0.8 and sim_real[k] > sim_fake[k]: tags.append("near-copy of a train REAL post")
            if sim_fake[k] < 0.3: tags.append("new scam (no similar train scam)")
            if not flags: tags.append("no red flags fired")
            if nwords.iloc[i] >= q75: tags.append("long, detailed post")
        if not tags:
            tags.append("unclear - read the text")

        loc = ", ".join(str(x) for x in [col(posts, "city").iloc[i], col(posts, "state").iloc[i],
                                          col(posts, "country").iloc[i]] if x not in (None, "", "Unknown") and pd.notna(x))
        rec = {
            "n": k + 1, "type": "FP" if y[i] == 0 else "FN", "job_id": col(posts, "job_id").iloc[i],
            "p_fraud": round(float(p[i]), 4), "title": col(posts, "title").iloc[i],
            "industry": industry, "function": col(posts, "function").iloc[i],
            "employment_type": col(posts, "employment_type").iloc[i], "location": loc,
            "has_logo": logo.iloc[i], "has_salary": sal.iloc[i], "no_company_profile": noprof.iloc[i],
            "n_words": nwords.iloc[i], "red_flags": "; ".join(flags),
            "sim_closest_train_scam": round(float(sim_fake[k]), 3),
            "sim_closest_train_real": round(float(sim_real[k]), 3),
            "words_toward_fake": fmt_words(contrib[k][0]), "words_toward_real": fmt_words(contrib[k][1]),
            "suggested_tags": "; ".join(tags), "final_reason": "",
        }
        records.append(rec)
        cards.append(
            f"### {k + 1}. {kind} · job {rec['job_id']} · p(fraud) = {rec['p_fraud']:.3f} "
            f"(threshold {thr:.3f})\n\n"
            f"- **Title:** {rec['title']}  \n"
            f"- **Where / what:** {loc or '?'} · {industry} · {rec['function']} · {rec['employment_type']}\n"
            f"- **Logo:** {rec['has_logo']} · **Salary listed:** {rec['has_salary']} · "
            f"**Company profile empty:** {rec['no_company_profile']} · **Words:** {rec['n_words']}\n"
            f"- **Red flags fired:** {rec['red_flags'] or 'none'}\n"
            f"- **Closest TRAIN scam:** {rec['sim_closest_train_scam']} · "
            f"**closest TRAIN real post:** {rec['sim_closest_train_real']} (cosine, TF-IDF)\n"
            f"- **Features pushing toward FAKE (LinearSVC):** {rec['words_toward_fake']}\n"
            f"- **Features pushing toward REAL (LinearSVC):** {rec['words_toward_real']}\n"
            f"- **Suggested tags:** {rec['suggested_tags']}\n\n"
            f"> **Company profile:** {snippet(col(posts, 'company_profile').iloc[i], 200)}\n>\n"
            f"> **Description:** {snippet(col(posts, 'description').iloc[i], 450)}\n\n"
            f"**Final reason (fill in):** \n\n---\n"
        )

    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records)
    df.to_csv(OUT / "test_mistakes.csv", index=False)
    head = (f"# Error analysis: Voting-soft on TEST (threshold {thr:.4f}, chosen on val)\n\n"
            f"{len(fp)} false alarms + {len(fn)} misses (most confident first). "
            f"Total test errors: {int(((pred == 1) & (y == 0)).sum())} FP, "
            f"{int(((pred == 0) & (y == 1)).sum())} FN.\n\n"
            f"Feature pushes (words, metadata, flags, embedding dims) come from the LinearSVC member only; "
            f"the ensemble also uses trees, GBRT and embeddings.\n\n---\n\n")
    (OUT / "test_mistakes.md").write_text(head + "\n".join(cards), encoding="utf-8")

    tag_counts = (df["suggested_tags"].str.split("; ").explode().value_counts())
    print(f"Test errors at threshold {thr:.4f}: {len(fp)} false alarms shown, {len(fn)} misses shown\n")
    print("Suggested tags (a post can have several):")
    print(tag_counts.to_string())
    print(f"\nSaved: {OUT / 'test_mistakes.md'}  and  test_mistakes.csv")


# ---------------------------------------------------------------- optional: rewritten misses
def rewritten_misses(soft, thr, k=10):
    lab_rw, lab_or = load_labels("llm_rewritten"), load_labels("llm_original_subset")
    p_rw = soft.predict_proba(load_X("ALL", "llm_rewritten", final=True))[:, 1]
    p_or = soft.predict_proba(load_X("ALL", "llm_original_subset", final=True))[:, 1]
    orig_p = dict(zip(lab_or["job_id"], p_or))
    y = lab_rw["fraudulent"].values
    df = lab_rw.copy()
    df["p_rewritten"] = p_rw
    df["p_original"] = df["job_id"].map(orig_p)
    df["drop"] = df["p_original"] - df["p_rewritten"]
    miss = df[(y == 1) & (df["p_rewritten"] < thr) & (df["p_original"] >= thr)]
    miss = miss.sort_values("drop", ascending=False).head(k)

    posts_rw = load_posts("llm_rewritten")
    posts_or = load_posts("llm_original_subset")
    cards = []
    for n, (i, r) in enumerate(miss.iterrows(), 1):
        match = posts_or[posts_or["job_id"] == r.job_id]
        o = match.iloc[0] if len(match) else None
        cards.append(
            f"### {n}. job {r.job_id} · {r.get('rewrite_model', '?')} · prompt {r.get('prompt_id', '?')} · "
            f"p(fraud) {r.p_original:.3f} → {r.p_rewritten:.3f}\n\n"
            f"> **Original description:** {snippet(o['description'] if o is not None else '', 350)}\n>\n"
            f"> **Rewritten description:** {snippet(posts_rw.loc[i, 'description'], 350)}\n\n---\n")
    (OUT / "rewritten_misses.md").write_text(
        f"# Rewritten fakes caught before rewriting, missed after (threshold {thr:.4f})\n\n"
        + "\n".join(cards), encoding="utf-8")
    print(f"Saved: {OUT / 'rewritten_misses.md'} ({len(miss)} posts)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-rewritten", action="store_true")
    args = ap.parse_args()
    soft = joblib.load(MODEL_DIR / "Voting_soft.joblib")
    thr = json.load(open(MODEL_DIR / "thresholds.json"))["Voting-soft|ALL"]
    test_mistakes(soft, thr)
    if args.with_rewritten:
        rewritten_misses(soft, thr)
