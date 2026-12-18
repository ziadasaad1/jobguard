"""
train_forests.py - Part 3, Step 4: Bagging, Random Forest, Extra-Trees (Lectures 7-8).

4a  bagging    Bagging vs Pasting vs Random Patches (ensembles of decision trees)
               OOB score vs validation score (OOB F1, not OOB accuracy: 95% accuracy is free here)
4b  forests    Random Forest vs Extra-Trees: speed + F1 on every feature set
               Feature importance on ALL -> evidence for RQ2 (which groups matter) and RQ4

Tuned on VAL only. Outputs:
  reports/results.csv          best setting per model x feature set
  reports/grid_search.csv      every setting tried
  reports/oob_vs_val.csv       OOB F1 vs validation F1
  reports/importance_by_group.csv
  reports/figures/06_rf_importance_top20.png
  reports/figures/07_importance_by_group.png
  models/part3/<model>_<features>.joblib

Run all:    python src/train_forests.py
Run part:   python src/train_forests.py bagging      (or: forests)
"""
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import BaggingClassifier, ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ml_utils import (FEAT, ROOT, SEED, evaluate, fit_timed, load_X, load_y,
                      log_result, print_metrics)
from train_svm import MODEL_DIR, log_grid
from train_trees import feature_names

FIG_DIR = ROOT / "reports" / "figures"
OOB_CSV = ROOT / "reports" / "oob_vs_val.csv"
GROUP_CSV = ROOT / "reports" / "importance_by_group.csv"
FEATURE_ORDER = ["F1", "F2", "F3", "F4", "ALL"]

# chart colours (validated categorical slots 1-2, light surface) + text inks
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


# ---------------------------------------------------------------- helpers
def oob_f1(model, y):
    """F1 of the out-of-bag predictions (each train post scored only by trees that never saw it)."""
    proba = getattr(model, "oob_decision_function_", None)
    if proba is None:
        return np.nan
    p = np.nan_to_num(proba[:, 1], nan=0.0)       # posts never left out (rare) count as 'real'
    return f1_score(y, (p > 0.5).astype(int))


def log_oob(model_name, fs, oob, val_f1):
    row = pd.DataFrame([{"model": model_name, "features": fs,
                         "oob_f1": round(oob, 4), "val_f1": round(val_f1, 4),
                         "gap": round(oob - val_f1, 4)}])
    OOB_CSV.parent.mkdir(parents=True, exist_ok=True)
    row.to_csv(OOB_CSV, mode="a", header=not OOB_CSV.exists(), index=False)


def save_best(name, fs, model, m, params, t):
    log_result(name, fs, "val", m, params=params, train_sec=t)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_DIR / f"{name}_{fs}.joblib", compress=3)
    print_metrics(f"BEST {name} {fs} {params}", m)


# ---------------------------------------------------------------- 4a: bagging / pasting / patches
BAG_CONFIGS = {
    # bootstrap = sampling posts WITH replacement -> each tree leaves ~37% out -> OOB score
    "Bagging":       {"bootstrap": True,  "max_samples": 1.0, "oob_score": True},
    # pasting = WITHOUT replacement; needs max_samples < 1 so the trees differ; no OOB
    "Pasting":       {"bootstrap": False, "max_samples": 0.7},
    # random patches = sample posts AND features (useful on the wide TF-IDF matrix)
    "RandomPatches": {"bootstrap": True,  "max_samples": 1.0, "oob_score": True,
                      "bootstrap_features": True, "max_features": 0.5},
}


def run_bagging():
    ytr, yva = load_y("train"), load_y("val")
    for fs in FEATURE_ORDER:
        print(f"\n=== Bagging family on {fs} ===")
        Xtr, Xva = load_X(fs, "train"), load_X(fs, "val")
        for name, cfg in BAG_CONFIGS.items():
            model = BaggingClassifier(
                estimator=DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
                n_estimators=100, n_jobs=-1, random_state=SEED, **cfg)
            t = fit_timed(model, Xtr, ytr)
            m = evaluate(model, Xva, yva)
            log_grid(name, fs, cfg, m, t)
            oob = oob_f1(model, ytr)
            oob_txt = f"OOB F1={oob:.3f}" if not np.isnan(oob) else "OOB F1=  -  "
            print(f"  {name:<14} val F1={m['f1']:.3f}  PR-AUC={m['pr_auc']:.3f}  "
                  f"{oob_txt}  ({t:.1f}s)")
            if not np.isnan(oob):
                log_oob(name, fs, oob, m["f1"])
            save_best(name, fs, model, m, cfg, t)


# ---------------------------------------------------------------- 4b: Random Forest vs Extra-Trees
FOREST_GRID = [{"max_features": mf, "min_samples_leaf": leaf}
               for mf in ["sqrt", "log2"] for leaf in [1, 3]]


def build_forest(kind, params):
    common = dict(n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=SEED, **params)
    if kind == "RandomForest":
        return RandomForestClassifier(oob_score=True, **common)
    return ExtraTreesClassifier(**common)          # no bootstrap by default -> no OOB


def run_forests():
    ytr, yva = load_y("train"), load_y("val")
    best_all = {}
    for fs in FEATURE_ORDER:
        Xtr, Xva = load_X(fs, "train"), load_X(fs, "val")
        for kind in ["RandomForest", "ExtraTrees"]:
            print(f"\n=== {kind} on {fs} ===")
            best = None
            for params in FOREST_GRID:
                model = build_forest(kind, params)
                t = fit_timed(model, Xtr, ytr)
                m = evaluate(model, Xva, yva)
                log_grid(kind, fs, params, m, t)
                print(f"  {str(params):<44} F1={m['f1']:.3f}  PR-AUC={m['pr_auc']:.3f}  "
                      f"recall={m['recall']:.3f}  ({t:.1f}s)")
                score = (m["f1"], m["pr_auc"])
                if best is None or score > best[0]:
                    best = (score, params, model, m, t)
            _, params, model, m, t = best
            save_best(kind, fs, model, m, params, t)
            if kind == "RandomForest":
                oob = oob_f1(model, ytr)
                log_oob(kind, fs, oob, m["f1"])
                print(f"     OOB F1={oob:.3f} vs val F1={m['f1']:.3f}")
            if fs == "ALL":
                best_all[kind] = model
    importance_report(best_all)


# ---------------------------------------------------------------- feature importance (RQ2 / RQ4)
def column_groups(n_cols):
    """Group label for every column of ALL (order: F1, F2, F3, F4)."""
    n1 = load_X("F1", "val").shape[1]
    n2 = load_X("F2", "val").shape[1]
    f3_cols = list(pd.read_parquet(FEAT / "F3_flags_train.parquet").columns)
    sub = {"rf": "F3 red flags", "cnt": "F3 contact/money counts",
           "ner": "F3 named entities", "sty": "F3 style"}
    f3_groups = [sub.get(c.split("_")[0], "F3 other") for c in f3_cols]
    n4 = n_cols - n1 - n2 - len(f3_cols)
    return np.array(["F1 TF-IDF words"] * n1 + ["F2 embeddings"] * n2 + f3_groups
                    + ["F4 metadata"] * n4)


def style_axes(ax):
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def importance_report(models):
    if "RandomForest" not in models:
        return
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    rf = models["RandomForest"]
    n = rf.n_features_in_
    names = np.array(feature_names("ALL", n))
    groups = column_groups(n)

    # --- top 20 single features (Random Forest)
    imp = rf.feature_importances_
    top = np.argsort(imp)[::-1][:20][::-1]
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(range(len(top)), imp[top], color=BLUE, height=0.6)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(names[top], color=TEXT, fontsize=9)
    ax.set_xlabel("Mean decrease in impurity", color=TEXT2)
    ax.set_title("Random Forest on ALL: top 20 features", color=TEXT, fontsize=12, loc="left")
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "06_rf_importance_top20.png", dpi=150)
    plt.close(fig)

    # --- importance summed per feature group (RF vs ET)
    rows = []
    for kind, model in models.items():
        s = pd.Series(model.feature_importances_, index=groups).groupby(level=0).sum()
        for g, v in s.items():
            rows.append({"model": kind, "group": g, "importance": round(float(v), 4)})
    df = pd.DataFrame(rows)
    df.to_csv(GROUP_CSV, index=False)
    piv = df.pivot(index="group", columns="model", values="importance").fillna(0)
    piv = piv.sort_values("RandomForest")

    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(piv))
    h = 0.36
    ax.barh(y + h / 2 + 0.01, piv["RandomForest"], height=h, color=BLUE, label="Random Forest")
    if "ExtraTrees" in piv:
        ax.barh(y - h / 2 - 0.01, piv["ExtraTrees"], height=h, color=ORANGE, label="Extra-Trees")
    for i, v in enumerate(piv["RandomForest"]):
        ax.text(v + 0.005, i + h / 2, f"{v:.2f}", va="center", fontsize=8, color=TEXT2)
    ax.set_yticks(y)
    ax.set_yticklabels(piv.index, color=TEXT, fontsize=9)
    ax.set_xlabel("Share of total importance (sums to 1 per model)", color=TEXT2)
    ax.set_title("Which feature groups the forests rely on (ALL)", color=TEXT,
                 fontsize=12, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "07_importance_by_group.png", dpi=150)
    plt.close(fig)

    print("\nImportance by group (share of total):")
    print(piv.sort_values("RandomForest", ascending=False).to_string())
    print("\nTop 10 single features (Random Forest):")
    for i in np.argsort(imp)[::-1][:10]:
        print(f"   {imp[i]:.4f}  {names[i]}")
    print(f"\nFigures -> {FIG_DIR / '06_rf_importance_top20.png'}\n"
          f"           {FIG_DIR / '07_importance_by_group.png'}")


if __name__ == "__main__":
    parts = sys.argv[1:] or ["bagging", "forests"]
    for p in parts:
        if p == "bagging":
            run_bagging()
        elif p == "forests":
            run_forests()
        else:
            sys.exit(f"Unknown part '{p}'. Use: bagging, forests")
    print("\nDone.")
