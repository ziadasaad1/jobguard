"""
final_eval.py - Part 3, Step 7: the ONE final run on the closed splits.

Run it once, after every setting was chosen on validation. It:
 1. loads every saved best model in models/part3/ (+ retrains the LR baseline, same settings)
 2. tunes the decision threshold on VAL only (best val fraud F1) -> models/part3/thresholds.json
 3. scores every model ONCE on test, llm_original_subset, llm_rewritten
    (default threshold AND val-tuned threshold)                 -> reports/final_results.csv
 4. RQ1/RQ2 summary: original subset vs rewritten, same posts    -> reports/final_summary.csv
 5. per rewrite_model / per prompt_id, each compared with the originals of
    exactly the posts it rewrote                                 -> reports/final_llm_breakdown.csv
 6. group-shuffle importance on VAL for Voting-soft             -> reports/group_permutation_importance.csv
 7. figures in reports/figures/ (08-11)

IMPORTANT for reading the numbers:
 - test has ~4.9% fakes; llm_original_subset / llm_rewritten have ~50% fakes.
   Precision and F1 depend on that share, so compare rewritten ONLY with llm_original_subset.
 - the val-tuned threshold makes val F1 optimistic; test / EMSCAD-LLM numbers are clean.

Run:  python src/final_eval.py
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ml_utils import FEAT, ROOT, SEED, get_scores, load_labels, load_X, load_y
from train_svm import MODEL_DIR

REPORTS = ROOT / "reports"
FIG_DIR = REPORTS / "figures"
SPLITS = ["val", "test", "llm_original_subset", "llm_rewritten"]
FS_NAMES = ["F1", "F2", "F3", "F4", "ALL"]

BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

_X_CACHE = {}


def X_of(fs, split):
    if (fs, split) not in _X_CACHE:
        _X_CACHE[(fs, split)] = load_X(fs, split, final=True)
    return _X_CACHE[(fs, split)]


# ---------------------------------------------------------------- metrics
def metrics_at(y, pred, s):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    pr_auc = average_precision_score(y, s) if s is not None and len(set(y)) > 1 else np.nan
    return {"f1": round(f1, 4), "recall": round(rec, 4), "precision": round(prec, 4),
            "pr_auc": round(pr_auc, 4) if not np.isnan(pr_auc) else np.nan,
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
            "n": int(len(y)), "n_fake": int(np.sum(y))}


def tune_threshold(y, s):
    """Cut-off with the best fraud F1 on VAL (works for probabilities and SVM decision values)."""
    p, r, t = precision_recall_curve(y, s)
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    return float(t[int(np.nanargmax(f1[:-1]))])


# ---------------------------------------------------------------- models
def iter_models():
    """Yield (name, features, model) one at a time (keeps memory low)."""
    lr = LogisticRegression(C=30, class_weight="balanced", max_iter=5000, random_state=SEED)
    lr.fit(load_X("F1", "train"), load_y("train"))
    yield "LogReg-baseline", "F1", lr

    for path in sorted(MODEL_DIR.glob("*.joblib")):
        stem = path.stem
        if stem.startswith("Voting_"):
            name, fs = "Voting-" + stem.split("_", 1)[1], "ALL"
        else:
            name, fs = stem.rsplit("_", 1)
        if fs not in FS_NAMES:
            print(f"  (skipping {path.name})")
            continue
        yield name, fs, joblib.load(path)


# ---------------------------------------------------------------- main evaluation
def run_all():
    lab_rw = load_labels("llm_rewritten")
    lab_or = load_labels("llm_original_subset")
    rows, breakdown, thresholds = [], [], {}

    for name, fs, model in iter_models():
        out = {}
        for split in SPLITS:
            X, y = X_of(fs, split), load_y(split)
            out[split] = (y, get_scores(model, X), np.asarray(model.predict(X)).astype(int))

        y_val, s_val, _ = out["val"]
        thr = tune_threshold(y_val, s_val) if s_val is not None else None
        thresholds[f"{name}|{fs}"] = thr

        for split, (y, s, pred) in out.items():
            rows.append({"model": name, "features": fs, "split": split,
                         "threshold": "default", "thr_value": np.nan, **metrics_at(y, pred, s)})
            if thr is not None:
                rows.append({"model": name, "features": fs, "split": split,
                             "threshold": "tuned", "thr_value": round(thr, 4),
                             **metrics_at(y, (s >= thr).astype(int), s)})

        if thr is not None:                       # per rewrite model / per prompt
            y_rw, s_rw, _ = out["llm_rewritten"]
            y_or, s_or, _ = out["llm_original_subset"]
            for col in ["rewrite_model", "prompt_id"]:
                for g in sorted(lab_rw[col].dropna().unique()):
                    rmask = (lab_rw[col] == g).values
                    omask = lab_or["job_id"].isin(set(lab_rw.loc[rmask, "job_id"])).values
                    mo = metrics_at(y_or[omask], (s_or[omask] >= thr).astype(int), s_or[omask])
                    mr = metrics_at(y_rw[rmask], (s_rw[rmask] >= thr).astype(int), s_rw[rmask])
                    breakdown.append({
                        "model": name, "features": fs, "by": col, "group": g,
                        "n_rewritten": mr["n"], "n_fake_rewritten": mr["n_fake"],
                        "orig_f1": mo["f1"], "rw_f1": mr["f1"], "delta_f1": round(mr["f1"] - mo["f1"], 4),
                        "orig_recall": mo["recall"], "rw_recall": mr["recall"],
                        "delta_recall": round(mr["recall"] - mo["recall"], 4),
                        "orig_pr_auc": mo["pr_auc"], "rw_pr_auc": mr["pr_auc"],
                        "delta_pr_auc": round(mr["pr_auc"] - mo["pr_auc"], 4),
                    })
        print(f"  scored {name:<22} {fs:<4} threshold={'-' if thr is None else f'{thr:.4f}'}")
        del model

    REPORTS.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame(rows)
    res.to_csv(REPORTS / "final_results.csv", index=False)
    pd.DataFrame(breakdown).to_csv(REPORTS / "final_llm_breakdown.csv", index=False)
    with open(MODEL_DIR / "thresholds.json", "w") as f:
        json.dump(thresholds, f, indent=2)
    return res


def summarise(res):
    """One row per model x feature set: val / test / original vs rewritten (RQ1, RQ2)."""
    # models without scores (hard voting) only have 'default' rows -> use those as 'tuned' too
    have_tuned = set(map(tuple, res[res.threshold == "tuned"][["model", "features"]].values))
    keys = res[["model", "features"]].apply(tuple, axis=1)
    extra = res[(res.threshold == "default") & ~keys.isin(have_tuned)].copy()
    extra["threshold"] = "tuned"
    r = pd.concat([res, extra])

    def pick(split, thr_type, col):
        d = r[(r.split == split) & (r.threshold == thr_type)]
        return d.set_index(["model", "features"])[col]

    def tp(split, col):
        return pick(split, "tuned", col)

    s = pd.DataFrame({"val_f1_default": pick("val", "default", "f1")})
    s["val_f1_tuned"] = tp("val", "f1")
    s["val_pr_auc"] = tp("val", "pr_auc")
    s["test_f1_default"] = pick("test", "default", "f1")
    s["test_f1_tuned"] = tp("test", "f1")
    s["test_recall_tuned"] = tp("test", "recall")
    s["test_precision_tuned"] = tp("test", "precision")
    s["test_pr_auc"] = tp("test", "pr_auc")
    s["orig_f1"] = tp("llm_original_subset", "f1")
    s["rw_f1"] = tp("llm_rewritten", "f1")
    s["delta_f1"] = (s["rw_f1"] - s["orig_f1"]).round(4)
    s["orig_recall"] = tp("llm_original_subset", "recall")
    s["rw_recall"] = tp("llm_rewritten", "recall")
    s["delta_recall"] = (s["rw_recall"] - s["orig_recall"]).round(4)
    s["orig_pr_auc"] = tp("llm_original_subset", "pr_auc")
    s["rw_pr_auc"] = tp("llm_rewritten", "pr_auc")
    s["delta_pr_auc"] = (s["rw_pr_auc"] - s["orig_pr_auc"]).round(4)
    s = s.reset_index().sort_values("val_f1_tuned", ascending=False)   # ranked by VAL, not test
    s.to_csv(REPORTS / "final_summary.csv", index=False)

    show = ["model", "features", "val_f1_tuned", "test_f1_tuned", "test_pr_auc",
            "orig_f1", "rw_f1", "delta_f1", "orig_pr_auc", "rw_pr_auc", "delta_pr_auc"]
    print("\n=== RQ1/RQ2 summary (tuned threshold; ranked by VAL F1) ===")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(s[show].head(15).to_string(index=False))
    return s


# ---------------------------------------------------------------- group-shuffle importance
def group_permutation(thr, n_repeats=3):
    model = joblib.load(MODEL_DIR / "Voting_soft.joblib")
    split = "val"
    y = load_y(split)
    F1b = load_X("F1", split, final=True)
    F2b = load_X("F2", split, final=True)
    f3 = pd.read_parquet(FEAT / f"F3_flags_{split}.parquet")
    F3b, f3_cols = f3.values.astype(float), list(f3.columns)
    F4b = load_X("F4", split, final=True)

    def assemble(a, b, c, d):
        return sp.hstack([a, sp.csr_matrix(b), sp.csr_matrix(c), sp.csr_matrix(d)]).tocsr()

    def score(X):
        s = model.predict_proba(X)[:, 1]
        return average_precision_score(y, s), metrics_at(y, (s >= thr).astype(int), s)["f1"]

    base_auc, base_f1 = score(assemble(F1b, F2b, F3b, F4b))
    sub = {"rf": "F3 red flags", "cnt": "F3 contact/money counts",
           "ner": "F3 named entities", "sty": "F3 style"}
    groups = {"F1 TF-IDF words": None, "F2 embeddings": None, "F4 metadata": None}
    for key, label in sub.items():
        groups[label] = [i for i, c in enumerate(f3_cols) if c.startswith(key + "_")]

    rng = np.random.default_rng(SEED)
    rows = []
    for label, idx in groups.items():
        aucs, f1s = [], []
        for _ in range(n_repeats):
            perm = rng.permutation(len(y))
            a, b, c, d = F1b, F2b, F3b, F4b
            if label.startswith("F1"):
                a = F1b[perm]
            elif label.startswith("F2"):
                b = F2b[perm]
            elif label.startswith("F4"):
                d = F4b[perm]
            else:
                c = F3b.copy()
                c[:, idx] = F3b[perm][:, idx]
            auc, f1 = score(assemble(a, b, c, d))
            aucs.append(auc)
            f1s.append(f1)
        rows.append({"group": label, "pr_auc_drop": round(base_auc - np.mean(aucs), 4),
                     "f1_drop": round(base_f1 - np.mean(f1s), 4)})
    df = pd.DataFrame(rows).sort_values("pr_auc_drop", ascending=False)
    df.to_csv(REPORTS / "group_permutation_importance.csv", index=False)
    print(f"\n=== Group-shuffle importance, Voting-soft on VAL "
          f"(base PR-AUC={base_auc:.3f}, F1={base_f1:.3f}) ===")
    print(df.to_string(index=False))
    return df


# ---------------------------------------------------------------- figures
def style_axes(ax, grid_axis="x"):
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    getattr(ax, f"{grid_axis}axis").grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_confusion(res, split, fname, title):
    d = res[(res.model == "Voting-soft") & (res.split == split) & (res.threshold == "tuned")]
    if d.empty:
        return
    r = d.iloc[0]
    cm = np.array([[r.tn, r.fp], [r.fn, r.tp]])
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=13,
                    color="white" if cm[i, j] > cm.max() / 2 else TEXT)
    ax.set_xticks([0, 1], ["real", "fake"])
    ax.set_yticks([0, 1], ["real", "fake"])
    ax.set_xlabel("Predicted", color=TEXT2)
    ax.set_ylabel("Actual", color=TEXT2)
    ax.set_title(f"{title}\nF1={r.f1:.3f}  recall={r.recall:.3f}  precision={r.precision:.3f}",
                 color=TEXT, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / fname, dpi=150)
    plt.close(fig)


def plot_rq2(summary):
    """Best model per feature set (chosen by VAL PR-AUC): PR-AUC original vs rewritten."""
    best = (summary.dropna(subset=["val_pr_auc"])
            .sort_values("val_pr_auc", ascending=False)
            .groupby("features").head(1).set_index("features").reindex(FS_NAMES).dropna(how="all"))
    x = np.arange(len(best))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - w / 2 - 0.01, best["orig_pr_auc"], w, color=BLUE, label="Original posts")
    ax.bar(x + w / 2 + 0.01, best["rw_pr_auc"], w, color=ORANGE, label="LLM-rewritten (same posts)")
    for i, (o, r) in enumerate(zip(best["orig_pr_auc"], best["rw_pr_auc"])):
        ax.text(i - w / 2, o + 0.01, f"{o:.2f}", ha="center", fontsize=8, color=TEXT2)
        ax.text(i + w / 2, r + 0.01, f"{r:.2f}", ha="center", fontsize=8, color=TEXT2)
    ax.set_xticks(x, [f"{fs}\n{m}" for fs, m in zip(best.index, best["model"])], fontsize=8)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("PR-AUC (fraud class)", color=TEXT2)
    ax.set_title("RQ2: best model per feature set, original vs rewritten", color=TEXT,
                 fontsize=12, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT, ncol=2,
              loc="upper center", bbox_to_anchor=(0.5, -0.16))
    style_axes(ax, "y")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "10_rq2_original_vs_rewritten.png", dpi=150)
    plt.close(fig)


def plot_group_importance(df):
    d = df.sort_values("pr_auc_drop")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh(range(len(d)), d["pr_auc_drop"], color=BLUE, height=0.6)
    for i, v in enumerate(d["pr_auc_drop"]):
        ax.text(max(v, 0) + 0.002, i, f"{v:.3f}", va="center", fontsize=8, color=TEXT2)
    ax.set_yticks(range(len(d)), d["group"], color=TEXT, fontsize=9)
    ax.set_xlabel("Drop in val PR-AUC when the group is shuffled", color=TEXT2)
    ax.set_title("Which feature groups Voting-soft needs", color=TEXT, fontsize=12, loc="left")
    style_axes(ax, "x")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "11_group_permutation_importance.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    print("Final run: scoring every model on val / test / EMSCAD-LLM ...")
    res = run_all()
    summary = summarise(res)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_confusion(res, "test", "08_cm_test_voting_soft.png", "Voting-soft on TEST (tuned threshold)")
    plot_confusion(res, "llm_rewritten", "09_cm_rewritten_voting_soft.png",
                   "Voting-soft on EMSCAD-LLM rewrites (tuned threshold)")
    plot_rq2(summary)

    thr = json.load(open(MODEL_DIR / "thresholds.json"))["Voting-soft|ALL"]
    gp = group_permutation(thr)
    plot_group_importance(gp)

    vs = res[(res.model == "Voting-soft") & (res.threshold == "tuned")].set_index("split")
    print(f"\nVoting-soft (threshold {thr:.4f} from val):")
    for split in SPLITS:
        r = vs.loc[split]
        print(f"   {split:<20} F1={r.f1:.3f}  recall={r.recall:.3f}  precision={r.precision:.3f}  "
              f"PR-AUC={r.pr_auc:.3f}  (TP={r.tp} FP={r.fp} FN={r.fn})")
    print("\nSaved: reports/final_results.csv, final_summary.csv, final_llm_breakdown.csv,\n"
          "       group_permutation_importance.csv, models/part3/thresholds.json, figures 08-11")
