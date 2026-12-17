"""
Part 2 - Baseline: TF-IDF (F1) + Logistic Regression.

Why a baseline: it is the simplest reasonable detector. Every model in Part 3
must beat it, and the NLP report needs it (Section 10: F1 score + confusion matrix).

Rules followed (from the project plan):
- Tune on VALIDATION only. The test set and EMSCAD-LLM (built from test) are
  NOT touched here; they are used once, in the final evaluation.
- Pick the model by fraud-class F1. Accuracy is printed but never used to choose:
  saying "real" for every post already gives ~95% accuracy.

Input : data/features/F1_tfidf_{train,val}.npz + labels_{train,val}.parquet
Output: models/lr_baseline.joblib
        reports/lr_baseline.md                    (numbers for the NLP report)
        reports/figures/03_lr_confusion_val.png   (confusion matrix)

Run from the repo root:
    python src/baseline_lr.py
"""

import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score, average_precision_score, confusion_matrix,
    f1_score, precision_score, recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score  # noqa: E402

SEED = 42
FEATURES_DIR = Path("data/features")
MODEL_PATH = Path("models/lr_baseline.joblib")
REPORT_PATH = Path("reports/lr_baseline.md")
FIG_PATH = Path("reports/figures/03_lr_confusion_val.png")
C_GRID = [0.1, 0.3, 1, 3, 10, 30, 100, 300]  # small grid; wide enough that the best C is not on the edge


def load(name):
    X = sp.load_npz(FEATURES_DIR / f"F1_tfidf_{name}.npz")
    y = pd.read_parquet(FEATURES_DIR / f"labels_{name}.parquet")["fraudulent"].to_numpy()
    return X, y


def make_lr(C):
    # class_weight="balanced": fakes are only ~5%, so each fake counts ~20x more
    # in the loss. Without it the model learns to say "real" almost always.
    # liblinear: a solid, fast solver for sparse TF-IDF with two classes.
    return LogisticRegression(C=C, class_weight="balanced", solver="liblinear",
                              max_iter=2000, random_state=SEED)


def scores(y, p, threshold=0.5):
    pred = (p >= threshold).astype(int)
    return {
        "fraud_f1": f1_score(y, pred),
        "fraud_precision": precision_score(y, pred, zero_division=0),
        "fraud_recall": recall_score(y, pred),
        "pr_auc": average_precision_score(y, p),
        "accuracy": accuracy_score(y, pred),
    }


def plot_confusion(cm, path, title):
    """Counts + row share. Colour = share of the TRUE class (one blue ramp)."""
    ramp = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0f4a96"]
    share = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.6, 4.0), dpi=150)
    labels = ["Real", "Fake"]
    for i in range(2):
        for j in range(2):
            step = min(int(share[i, j] * (len(ramp) - 1) + 0.5), len(ramp) - 1)
            ax.add_patch(plt.Rectangle((j + 0.02, i + 0.02), 0.96, 0.96,
                                       color=ramp[step], linewidth=0))
            ink = "#ffffff" if step >= 4 else "#191919"
            ax.text(j + 0.5, i + 0.45, f"{cm[i, j]:,}", ha="center", va="center",
                    fontsize=15, color=ink, fontweight="bold")
            ax.text(j + 0.5, i + 0.68, f"{share[i, j]:.1%} of true {labels[i].lower()}",
                    ha="center", va="center", fontsize=8, color=ink)
    ax.set_xlim(0, 2); ax.set_ylim(2, 0)
    ax.set_xticks([0.5, 1.5], [f"Predicted {l.lower()}" for l in labels], color="#666666")
    ax.set_yticks([0.5, 1.5], [f"True {l.lower()}" for l in labels], color="#666666")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=10, color="#191919", loc="left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def _md_table(df):
    """Markdown table without extra libraries."""
    head = "| " + " | ".join(df.columns) + " |"
    sep = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(f"{v:g}" for v in row) + " |" for row in df.to_numpy()]
    return "\n".join([head, sep, *body])


def top_coefficients(model, vectorizer_path="models/tfidf_vectorizer.joblib", n=15):
    names = np.array(joblib.load(vectorizer_path).get_feature_names_out())
    coef = model.coef_.ravel()
    return list(names[np.argsort(-coef)[:n]]), list(names[np.argsort(coef)[:n]])


def main():
    X_tr, y_tr = load("train")
    X_va, y_va = load("val")
    print(f"train {X_tr.shape}, {y_tr.sum()} fake | val {X_va.shape}, {y_va.sum()} fake")

    # 1) Tune C on validation (C = how much the model may trust the data;
    #    small C = simpler model, large C = fits train more closely).
    rows = []
    for C in C_GRID:
        m = make_lr(C).fit(X_tr, y_tr)
        s = scores(y_va, m.predict_proba(X_va)[:, 1])
        rows.append({"C": C, **s})
        print(f"  C={C:<5} val fraud F1 {s['fraud_f1']:.3f}  recall {s['fraud_recall']:.3f}  "
              f"precision {s['fraud_precision']:.3f}  PR-AUC {s['pr_auc']:.3f}")
    grid = pd.DataFrame(rows)
    best_C = float(grid.loc[grid["fraud_f1"].idxmax(), "C"])

    # 2) Refit the chosen C, time it, and score validation.
    t0 = time.perf_counter()
    model = make_lr(best_C).fit(X_tr, y_tr)
    train_secs = time.perf_counter() - t0
    t0 = time.perf_counter()
    p_va = model.predict_proba(X_va)[:, 1]
    ms_per_post = (time.perf_counter() - t0) / X_va.shape[0] * 1000
    val = scores(y_va, p_va)
    cm = confusion_matrix(y_va, (p_va >= 0.5).astype(int))

    # 3) Stability check: 5-fold stratified CV on train with the same C.
    cv = cross_val_score(make_lr(best_C), X_tr, y_tr, scoring="f1",
                         cv=StratifiedKFold(5, shuffle=True, random_state=SEED))

    # 4) Save model, figure, report.
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    plot_confusion(cm, FIG_PATH, f"TF-IDF + Logistic Regression (C={best_C:g}), validation set")
    fake_terms, real_terms = top_coefficients(model)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tn, fp, fn, tp = cm.ravel()
    REPORT_PATH.write_text(f"""# Baseline: TF-IDF + Logistic Regression

Features: F1 TF-IDF (unigrams + bigrams, min_df=3, 20,000 terms, fitted on train).
Model: LogisticRegression, class_weight="balanced", liblinear, seed {SEED}.
C chosen on validation by fraud F1 from {C_GRID}: **C = {best_C:g}**.

## Validation results (threshold 0.5)
| Metric | Value |
|---|---|
| Fraud F1 | {val['fraud_f1']:.3f} |
| Fraud recall | {val['fraud_recall']:.3f} |
| Fraud precision | {val['fraud_precision']:.3f} |
| PR-AUC | {val['pr_auc']:.3f} |
| Accuracy (reported, not used to choose) | {val['accuracy']:.3f} |
| 5-fold CV fraud F1 on train | {cv.mean():.3f} ± {cv.std():.3f} |
| Training time | {train_secs:.2f} s |
| Prediction time | {ms_per_post:.4f} ms per post |

## Confusion matrix (validation, {len(y_va):,} posts)
| | Predicted real | Predicted fake |
|---|---|---|
| True real | {tn:,} | {fp:,} |
| True fake | {fn:,} | {tp:,} |

Caught {tp} of {tp + fn} fakes; {fp} real posts wrongly flagged.

## C grid (validation)
{_md_table(grid.round(3))}

## Strongest terms
- Push towards FAKE: {', '.join(fake_terms)}
- Push towards REAL: {', '.join(real_terms)}

Test set and EMSCAD-LLM were not used here (final evaluation only).
""", encoding="utf-8")

    (REPORT_PATH.with_suffix(".json")).write_text(json.dumps(
        {"model": "tfidf_lr", "C": best_C, "val": val, "cv_f1_mean": cv.mean(),
         "cv_f1_std": cv.std(), "train_secs": train_secs, "ms_per_post": ms_per_post},
        indent=2), encoding="utf-8")

    print(f"\nBest C = {best_C:g}")
    print(f"Validation: fraud F1 {val['fraud_f1']:.3f} | recall {val['fraud_recall']:.3f} | "
          f"precision {val['fraud_precision']:.3f} | PR-AUC {val['pr_auc']:.3f} | "
          f"accuracy {val['accuracy']:.3f}")
    print(f"Confusion matrix: caught {tp}/{tp + fn} fakes, {fp} real posts wrongly flagged")
    print(f"5-fold CV fraud F1 on train: {cv.mean():.3f} ± {cv.std():.3f}")
    print(f"Saved: {MODEL_PATH}, {REPORT_PATH}, {FIG_PATH}")


if __name__ == "__main__":
    main()
