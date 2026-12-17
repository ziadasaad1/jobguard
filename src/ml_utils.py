"""
ml_utils.py - shared helpers for Part 3 (models + evaluation).

Every model script uses these functions so that all results are loaded,
scored and logged the same way, into ONE table: reports/results.csv

Run it alone as a self-check:   python src/ml_utils.py
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import (
    f1_score, recall_score, precision_score,
    average_precision_score, accuracy_score, confusion_matrix,
)
from sklearn.model_selection import StratifiedKFold, cross_validate

ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / "data" / "features"
RESULTS_CSV = ROOT / "reports" / "results.csv"
SEED = 42

# Splits that stay closed until the final run (plan: nobody touches test early)
CLOSED_SPLITS = {"test", "llm_original_subset", "llm_rewritten"}

# The 5 feature sets of the experiment grid
FEATURE_SETS = {
    "F1": ["F1"],
    "F2": ["F2"],
    "F3": ["F3"],
    "F4": ["F4"],
    "ALL": ["F1", "F2", "F3", "F4"],
}

RESULT_COLUMNS = [
    "timestamp", "model", "features", "split",
    "f1", "recall", "precision", "pr_auc", "accuracy",
    "tp", "fp", "fn", "tn",
    "train_sec", "pred_ms_per_post", "params",
]


# ---------------------------------------------------------------- loading
def _load_group(group, split):
    """Load one feature group for one split."""
    if group == "F1":
        return sp.load_npz(FEAT / f"F1_tfidf_{split}.npz").tocsr()
    if group == "F2":                      # default embedding = skip-gram (best on val)
        return np.load(FEAT / f"F2_w2v_skipgram_{split}.npy")
    if group == "F2_cbow":
        return np.load(FEAT / f"F2_w2v_cbow_{split}.npy")
    if group == "F2_glove":
        return np.load(FEAT / f"F2_glove_{split}.npy")
    if group.startswith("F3"):
        df = pd.read_parquet(FEAT / f"F3_flags_{split}.parquet")
        if "_" in group:                   # F3 sub-group, e.g. F3_rf, F3_cnt, F3_ner, F3_sty
            prefix = group.split("_", 1)[1] + "_"
            df = df[[c for c in df.columns if c.startswith(prefix)]]
        return df.values.astype(float)
    if group == "F4":
        return pd.read_parquet(FEAT / f"F4_meta_{split}.parquet").values.astype(float)
    raise ValueError(f"Unknown feature group: {group}")


def load_X(feature_set, split, final=False):
    """
    feature_set: "F1".."F4", "ALL", or a single group like "F3_sty" / "F2_glove".
    Returns a sparse CSR matrix if F1 is included, otherwise a dense array.
    """
    if split in CLOSED_SPLITS and not final:
        raise PermissionError(
            f"'{split}' is closed until the final run. Pass final=True only then."
        )
    groups = FEATURE_SETS.get(feature_set, [feature_set])
    parts = [_load_group(g, split) for g in groups]
    if len(parts) == 1:
        return parts[0]
    if any(sp.issparse(p) for p in parts):
        return sp.hstack([p if sp.issparse(p) else sp.csr_matrix(p) for p in parts]).tocsr()
    return np.hstack(parts)


def load_labels(split):
    """Full labels table (fraudulent, job_id; llm_rewritten also has rewrite_model, prompt_id)."""
    return pd.read_parquet(FEAT / f"labels_{split}.parquet")


def load_y(split):
    return load_labels(split)["fraudulent"].values.astype(int)


# ---------------------------------------------------------------- training / scoring
def fit_timed(model, X, y):
    """Fit and return training time in seconds."""
    t0 = time.perf_counter()
    model.fit(X, y)
    return time.perf_counter() - t0


def get_scores(model, X):
    """Continuous fraud score for PR-AUC: probability if available, else decision value."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return None                            # e.g. hard voting -> no PR-AUC


def evaluate(model, X, y):
    """Fraud-class metrics. Accuracy is reported but never used to choose a model."""
    t0 = time.perf_counter()
    y_pred = model.predict(X)
    pred_sec = time.perf_counter() - t0
    y_score = get_scores(model, X)
    tn, fp, fn, tp = confusion_matrix(y, y_pred, labels=[0, 1]).ravel()
    return {
        "f1": f1_score(y, y_pred, zero_division=0),
        "recall": recall_score(y, y_pred, zero_division=0),
        "precision": precision_score(y, y_pred, zero_division=0),
        "pr_auc": average_precision_score(y, y_score) if y_score is not None else np.nan,
        "accuracy": accuracy_score(y, y_pred),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "pred_ms_per_post": 1000 * pred_sec / len(y),
    }


def cv_scores(model, X, y, n_splits=5):
    """Stratified 5-fold CV on train: mean and std of fraud F1 and PR-AUC."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    res = cross_validate(model, X, y, cv=cv, n_jobs=-1,
                         scoring={"f1": "f1", "pr_auc": "average_precision"})
    return {
        "cv_f1_mean": res["test_f1"].mean(), "cv_f1_std": res["test_f1"].std(),
        "cv_pr_auc_mean": res["test_pr_auc"].mean(),
    }


# ---------------------------------------------------------------- logging
def log_result(model_name, feature_set, split, metrics, params="", train_sec=np.nan):
    """Append one row to reports/results.csv (same columns every time)."""
    row = {
        "timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
        "model": model_name, "features": feature_set, "split": split,
        "train_sec": train_sec, "params": str(params), **metrics,
    }
    df = pd.DataFrame([row]).reindex(columns=RESULT_COLUMNS)
    for c in ["f1", "recall", "precision", "pr_auc", "accuracy"]:
        df[c] = df[c].astype(float).round(4)
    df["train_sec"] = df["train_sec"].astype(float).round(2)
    df["pred_ms_per_post"] = df["pred_ms_per_post"].astype(float).round(4)
    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_CSV, mode="a", header=not RESULTS_CSV.exists(), index=False)
    return row


def print_metrics(name, m):
    print(f"{name:<40} F1={m['f1']:.3f}  recall={m['recall']:.3f}  "
          f"precision={m['precision']:.3f}  PR-AUC={m['pr_auc']:.3f}  "
          f"(TP={m['tp']} FP={m['fp']} FN={m['fn']})")


# ---------------------------------------------------------------- self-check
if __name__ == "__main__":
    from sklearn.linear_model import LogisticRegression

    print("1) Shapes (rows must match labels):")
    for split in ["train", "val"]:
        y = load_y(split)
        print(f"   {split}: {len(y)} posts, {y.sum()} fake")
        for fs in ["F1", "F2", "F3", "F4", "ALL"]:
            X = load_X(fs, split)
            assert X.shape[0] == len(y), f"row mismatch in {fs}/{split}"
            print(f"      {fs:<4} {X.shape}")

    print("\n2) Test guard (should be blocked):")
    try:
        load_X("F1", "test")
    except PermissionError as e:
        print("   OK ->", e)

    print("\n3) Re-run Yasmeen's baseline (TF-IDF + LR, C=30, balanced) on VAL:")
    Xtr, ytr = load_X("F1", "train"), load_y("train")
    Xva, yva = load_X("F1", "val"), load_y("val")
    lr = LogisticRegression(C=30, class_weight="balanced", max_iter=5000,
                            random_state=SEED)
    t = fit_timed(lr, Xtr, ytr)
    m = evaluate(lr, Xva, yva)
    print_metrics("LogReg baseline (expected F1 ~0.893)", m)
    log_result("LogReg (baseline)", "F1", "val", m,
               params={"C": 30, "class_weight": "balanced"}, train_sec=t)
    print(f"\nLogged to {RESULTS_CSV}")
