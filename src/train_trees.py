"""
train_trees.py - Part 3, Step 3: Decision Trees (Lectures 4-5).

- Gini vs entropy
- Regularisation: max_depth x min_samples_leaf (an unlimited tree memorises train)
- class_weight="balanced"; no scaling needed (trees split on thresholds)
- Every feature set: F1, F2, F3, F4, ALL

Tuned on VAL only. For each feature set:
  - every setting tried  -> reports/grid_search.csv
  - the best setting     -> reports/results.csv  and  models/part3/DecisionTree_<features>.joblib
Then draws the top 3 levels of the best tree on ALL (white-box figure):
  - reports/figures/05_tree_top.png   (matplotlib, no Graphviz install needed)
  - reports/figures/05_tree_top.dot   (export_graphviz)

Run:  python src/train_trees.py
"""
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_graphviz, plot_tree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ml_utils import (FEAT, FEATURE_SETS, ROOT, SEED, evaluate, fit_timed,
                      load_X, load_y, log_result, print_metrics)
from train_svm import MODEL_DIR, log_grid

FIG_DIR = ROOT / "reports" / "figures"
NAME = "DecisionTree"

GRID = [
    {"criterion": c, "max_depth": d, "min_samples_leaf": leaf}
    for c in ["gini", "entropy"]
    for d in [5, 10, 20, None]
    for leaf in [1, 10]
]


# ---------------------------------------------------------------- readable feature names
def feature_names(fs, n_cols):
    """Column names in the same order load_X() stacks them (F1, F2, F3, F4)."""
    names = []
    for g in FEATURE_SETS.get(fs, [fs]):
        if g == "F1":
            vec = joblib.load(ROOT / "models" / "tfidf_vectorizer.joblib")
            names += [f"word: {w}" for w in vec.get_feature_names_out()]
        elif g.startswith("F2"):
            names += [f"emb_{i}" for i in range(100)]
        elif g.startswith("F3"):
            cols = list(pd.read_parquet(FEAT / "F3_flags_train.parquet").columns)
            if "_" in g:
                prefix = g.split("_", 1)[1] + "_"
                cols = [c for c in cols if c.startswith(prefix)]
            names += cols
        elif g == "F4":
            names += list(pd.read_parquet(FEAT / "F4_meta_train.parquet").columns)
    if len(names) != n_cols:                      # safety net: never draw wrong labels
        print(f"  (feature names mismatch: {len(names)} vs {n_cols} cols -> using x0, x1, ...)")
        names = [f"x{i}" for i in range(n_cols)]
    return names


# ---------------------------------------------------------------- grid search on VAL
def search():
    ytr, yva = load_y("train"), load_y("val")
    best_models = {}
    for fs in ["F1", "F2", "F3", "F4", "ALL"]:
        print(f"\n=== {NAME} on {fs} ===")
        Xtr, Xva = load_X(fs, "train"), load_X(fs, "val")
        best = None
        for params in GRID:
            model = DecisionTreeClassifier(class_weight="balanced", random_state=SEED, **params)
            t = fit_timed(model, Xtr, ytr)
            m = evaluate(model, Xva, yva)
            log_grid(NAME, fs, params, m, t)
            print(f"  {str(params):<62} F1={m['f1']:.3f}  PR-AUC={m['pr_auc']:.3f}  ({t:.1f}s)")
            score = (m["f1"], m["pr_auc"])
            if best is None or score > best[0]:
                best = (score, params, model, m, t)

        _, params, model, m, t = best
        log_result(NAME, fs, "val", m, params=params, train_sec=t)
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, MODEL_DIR / f"{NAME}_{fs}.joblib")
        train_f1 = evaluate(model, Xtr, ytr)["f1"]
        print_metrics(f"BEST {NAME} {fs} {params}", m)
        print(f"     train F1={train_f1:.3f} vs val F1={m['f1']:.3f}  |  "
              f"depth={model.get_depth()}  leaves={model.get_n_leaves()}")
        best_models[fs] = model
    return best_models


# ---------------------------------------------------------------- white-box figure
def draw_tree(model, fs="ALL", depth=3):
    names = feature_names(fs, model.n_features_in_)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(24, 11))
    plot_tree(model, max_depth=depth, feature_names=names, class_names=["real", "fake"],
              filled=True, rounded=True, impurity=True, proportion=False, fontsize=9, ax=ax)
    ax.set_title(f"Decision tree on {fs}: top {depth} levels", fontsize=14)
    fig.tight_layout()
    png = FIG_DIR / "05_tree_top.png"
    fig.savefig(png, dpi=150)
    plt.close(fig)

    dot = FIG_DIR / "05_tree_top.dot"
    export_graphviz(model, out_file=str(dot), max_depth=depth, feature_names=names,
                    class_names=["real", "fake"], filled=True, rounded=True)
    print(f"\nTree figure -> {png}\nGraphviz    -> {dot}")


if __name__ == "__main__":
    models = search()
    draw_tree(models["ALL"], "ALL")
    print("\nDone. Best settings -> reports/results.csv | all settings -> reports/grid_search.csv")
