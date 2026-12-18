"""
train_svm.py - Part 3, Step 2: Support Vector Machines (Lectures 2-3).

- LinearSVC on F1 (TF-IDF) and ALL   -> many sparse features, linear kernel
- SVC RBF and polynomial on F2, F3, F4 -> small dense sets, StandardScaler first

Tuned on VAL only. For each (model, feature set):
  - every setting tried  -> reports/grid_search.csv
  - the best setting     -> reports/results.csv  and  models/part3/<model>_<features>.joblib

Run all:          python src/train_svm.py
Run one family:   python src/train_svm.py linear      (or: rbf, poly)
"""
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MaxAbsScaler, StandardScaler
from sklearn.svm import SVC, LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ml_utils import (ROOT, SEED, evaluate, fit_timed, load_X, load_y,
                      log_result, print_metrics)

MODEL_DIR = ROOT / "models" / "part3"
GRID_CSV = ROOT / "reports" / "grid_search.csv"


# ---------------------------------------------------------------- model builders
def build_linear(fs, C):
    svc = LinearSVC(C=C, class_weight="balanced", max_iter=20000, random_state=SEED)
    # F1 is already TF-IDF-normalised; ALL mixes in F2-F4, so scale without breaking sparsity
    return svc if fs == "F1" else make_pipeline(MaxAbsScaler(), svc)


def build_rbf(fs, C, gamma):
    return make_pipeline(StandardScaler(),
                         SVC(kernel="rbf", C=C, gamma=gamma, class_weight="balanced"))


def build_poly(fs, C, degree):
    return make_pipeline(StandardScaler(),
                         SVC(kernel="poly", C=C, degree=degree, coef0=1,
                             gamma="scale", class_weight="balanced"))


FAMILIES = {
    "linear": {
        "name": "LinearSVC", "builder": build_linear, "feature_sets": ["F1", "ALL"],
        "grid": [{"C": c} for c in [0.01, 0.1, 1, 10]],
    },
    "rbf": {
        "name": "SVC-RBF", "builder": build_rbf, "feature_sets": ["F2", "F3", "F4"],
        "grid": [{"C": c, "gamma": g} for c in [0.1, 1, 10] for g in ["scale", 0.01, 0.1]],
    },
    "poly": {
        "name": "SVC-poly", "builder": build_poly, "feature_sets": ["F2", "F3", "F4"],
        "grid": [{"C": c, "degree": d} for d in [2, 3] for c in [0.1, 1, 10]],
    },
}


# ---------------------------------------------------------------- grid search on VAL
def log_grid(model_name, fs, params, m, train_sec):
    row = pd.DataFrame([{
        "model": model_name, "features": fs, "params": str(params),
        "val_f1": round(m["f1"], 4), "val_pr_auc": round(m["pr_auc"], 4),
        "val_recall": round(m["recall"], 4), "val_precision": round(m["precision"], 4),
        "train_sec": round(train_sec, 2),
    }])
    GRID_CSV.parent.mkdir(parents=True, exist_ok=True)
    row.to_csv(GRID_CSV, mode="a", header=not GRID_CSV.exists(), index=False)


def search(family_key):
    fam = FAMILIES[family_key]
    name = fam["name"]
    ytr, yva = load_y("train"), load_y("val")
    for fs in fam["feature_sets"]:
        print(f"\n=== {name} on {fs} ===")
        Xtr, Xva = load_X(fs, "train"), load_X(fs, "val")
        best = None
        for params in fam["grid"]:
            model = fam["builder"](fs, **params)
            t = fit_timed(model, Xtr, ytr)
            m = evaluate(model, Xva, yva)
            log_grid(name, fs, params, m, t)
            print(f"  {str(params):<32} F1={m['f1']:.3f}  PR-AUC={m['pr_auc']:.3f}  "
                  f"recall={m['recall']:.3f}  ({t:.1f}s)")
            score = (m["f1"], m["pr_auc"])          # pick by fraud F1, PR-AUC breaks ties
            if best is None or score > best[0]:
                best = (score, params, model, m, t)

        _, params, model, m, t = best
        log_result(name, fs, "val", m, params=params, train_sec=t)
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, MODEL_DIR / f"{name}_{fs}.joblib")
        print_metrics(f"BEST {name} {fs} {params}", m)


if __name__ == "__main__":
    families = sys.argv[1:] or ["linear", "rbf", "poly"]
    for fam in families:
        if fam not in FAMILIES:
            sys.exit(f"Unknown family '{fam}'. Use: linear, rbf, poly")
        search(fam)
    print("\nDone. Best settings -> reports/results.csv | all settings -> reports/grid_search.csv")
