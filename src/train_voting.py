"""
train_voting.py - Part 3, Step 6: Hard and soft voting (Lecture 7).

Members (best + most different models from Steps 2-5, params from the val grid):
  linsvc_all : LinearSVC C=0.1 on ALL (MaxAbsScaler)          val PR-AUC 0.945
  et_all     : Extra-Trees sqrt / leaf 3 on ALL                val PR-AUC 0.919
  gbrt_f1    : GradientBoosting lr=0.1 on F1 (TF-IDF)          val PR-AUC 0.890
  rbf_f2     : SVC RBF C=10 gamma=0.01 on F2 (embeddings)      val PR-AUC 0.852

- Every member takes the ALL matrix and picks its own columns -> one VotingClassifier, one file
- Every member is wrapped in CalibratedClassifierCV (sigmoid, 5-fold on train) so that
  probabilities are on the same scale before soft voting (and usable by the cascade)

Outputs:
  reports/results.csv                       calibrated members + hard + soft voting (val)
  models/part3/Voting_soft.joblib           <- input to the cascade (Part 4) and the API
  models/part3/Voting_hard.joblib

Run:  python src/train_voting.py
"""
import copy
import sys
from pathlib import Path

import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MaxAbsScaler, StandardScaler
from sklearn.svm import SVC, LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ml_utils import SEED, evaluate, fit_timed, load_X, load_y, log_result, print_metrics
from model_parts import select_cols
from train_svm import MODEL_DIR


def column_ranges():
    """Start/stop of each group inside ALL (same order as load_X: F1, F2, F3, F4)."""
    n1 = load_X("F1", "val").shape[1]
    n2 = load_X("F2", "val").shape[1]
    return {"F1": (0, n1), "F2": (n1, n1 + n2)}


def picker(rng, dense=False):
    return FunctionTransformer(select_cols, accept_sparse=True,
                               kw_args={"start": rng[0], "stop": rng[1], "dense": dense})


def calibrated(est):
    return CalibratedClassifierCV(est, method="sigmoid", cv=5)


def build_members(cols):
    return [
        ("linsvc_all", Pipeline([
            ("scale", MaxAbsScaler()),
            ("clf", calibrated(LinearSVC(C=0.1, class_weight="balanced",
                                         max_iter=20000, random_state=SEED))),
        ])),
        ("et_all", Pipeline([
            ("clf", calibrated(ExtraTreesClassifier(
                n_estimators=200, max_features="sqrt", min_samples_leaf=3,
                class_weight="balanced", n_jobs=-1, random_state=SEED))),
        ])),
        ("gbrt_f1", Pipeline([
            ("pick", picker(cols["F1"])),
            ("clf", calibrated(GradientBoostingClassifier(
                n_estimators=500, learning_rate=0.1, max_depth=3, subsample=0.8,
                max_features="sqrt", n_iter_no_change=20, validation_fraction=0.1,
                random_state=SEED))),
        ])),
        ("rbf_f2", Pipeline([
            ("pick", picker(cols["F2"], dense=True)),
            ("scale", StandardScaler()),
            ("clf", calibrated(SVC(kernel="rbf", C=10, gamma=0.01, class_weight="balanced"))),
        ])),
    ]


if __name__ == "__main__":
    Xtr, ytr = load_X("ALL", "train"), load_y("train")
    Xva, yva = load_X("ALL", "val"), load_y("val")
    cols = column_ranges()

    print("Training soft voting (4 calibrated members, 5-fold calibration each)...")
    soft = VotingClassifier(build_members(cols), voting="soft")
    t = fit_timed(soft, Xtr, ytr)
    print(f"  done in {t:.1f}s\n")

    # each calibrated member on its own (does calibration keep the scores?)
    for name, member in soft.named_estimators_.items():
        m = evaluate(member, Xva, yva)
        print_metrics(f"Calibrated {name}", m)
        log_result(f"Calibrated-{name}", "ALL", "val", m, params="member of voting")

    # hard voting = same fitted members, majority of their 0/1 votes (2-2 ties -> real)
    hard = copy.deepcopy(soft)
    hard.voting = "hard"

    print()
    for name, model in [("Voting-hard", hard), ("Voting-soft", soft)]:
        m = evaluate(model, Xva, yva)
        print_metrics(name, m)
        log_result(name, "ALL", "val", m,
                   params="linsvc_all + et_all + gbrt_f1 + rbf_f2 (calibrated)", train_sec=t)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(soft, MODEL_DIR / "Voting_soft.joblib", compress=3)
    joblib.dump(hard, MODEL_DIR / "Voting_hard.joblib", compress=3)
    print(f"\nSaved -> {MODEL_DIR / 'Voting_soft.joblib'}  and  Voting_hard.joblib")
