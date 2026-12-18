"""
train_boosting.py - Part 3, Step 5: Boosting (Lecture 8).

- AdaBoost with decision stumps (max_depth=1), default SAMME (SAMME.R was removed)
- GradientBoosting (GBRT) with a learning-rate / shrinkage sweep + early stopping
  (subsample=0.8 and max_features="sqrt" keep it fast on 20,000 TF-IDF columns)
- Imbalance: balanced sample weights (neither model has class_weight)
- Every feature set: F1, F2, F3, F4, ALL

Tuned on VAL only. Outputs:
  reports/results.csv        best setting per model x feature set
  reports/grid_search.csv    every setting tried
  models/part3/<model>_<features>.joblib

Run all:    python src/train_boosting.py
Run part:   python src/train_boosting.py ada        (or: gbrt)
"""
import sys
import time
from pathlib import Path

import joblib
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ml_utils import SEED, evaluate, load_X, load_y, log_result, print_metrics
from train_svm import MODEL_DIR, log_grid

FEATURE_ORDER = ["F1", "F2", "F3", "F4", "ALL"]


def fit_weighted(model, X, y):
    """Fit with balanced sample weights; return training time in seconds."""
    w = compute_sample_weight("balanced", y)
    t0 = time.perf_counter()
    model.fit(X, y, sample_weight=w)
    return time.perf_counter() - t0


def build_ada(learning_rate):
    return AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=1, random_state=SEED),   # stumps
        n_estimators=300, learning_rate=learning_rate, random_state=SEED)


def build_gbrt(learning_rate):
    return GradientBoostingClassifier(
        n_estimators=500, learning_rate=learning_rate, max_depth=3,
        subsample=0.8, max_features="sqrt",
        n_iter_no_change=20, validation_fraction=0.1,      # early stopping on 10% of train
        random_state=SEED)


FAMILIES = {
    "ada":  {"name": "AdaBoost", "builder": build_ada,  "grid": [0.5, 1.0]},
    "gbrt": {"name": "GBRT",     "builder": build_gbrt, "grid": [0.05, 0.1, 0.3]},
}


def search(key):
    fam = FAMILIES[key]
    name = fam["name"]
    ytr, yva = load_y("train"), load_y("val")
    for fs in FEATURE_ORDER:
        print(f"\n=== {name} on {fs} ===")
        Xtr, Xva = load_X(fs, "train"), load_X(fs, "val")
        best = None
        for lr in fam["grid"]:
            params = {"learning_rate": lr}
            model = fam["builder"](lr)
            t = fit_weighted(model, Xtr, ytr)
            m = evaluate(model, Xva, yva)
            n_trees = getattr(model, "n_estimators_", len(getattr(model, "estimators_", [])))
            params["n_trees_used"] = int(n_trees)
            log_grid(name, fs, params, m, t)
            print(f"  lr={lr:<5} trees used={n_trees:<4} F1={m['f1']:.3f}  "
                  f"PR-AUC={m['pr_auc']:.3f}  recall={m['recall']:.3f}  ({t:.1f}s)")
            score = (m["f1"], m["pr_auc"])
            if best is None or score > best[0]:
                best = (score, params, model, m, t)

        _, params, model, m, t = best
        log_result(name, fs, "val", m, params=params, train_sec=t)
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, MODEL_DIR / f"{name}_{fs}.joblib", compress=3)
        print_metrics(f"BEST {name} {fs} {params}", m)


if __name__ == "__main__":
    parts = sys.argv[1:] or ["ada", "gbrt"]
    for p in parts:
        if p not in FAMILIES:
            sys.exit(f"Unknown part '{p}'. Use: ada, gbrt")
        search(p)
    print("\nDone. Best settings -> reports/results.csv | all settings -> reports/grid_search.csv")
