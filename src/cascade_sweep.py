"""
cascade_sweep.py - Part 3 -> Part 4 hand-off: confidence cascade thresholds (RQ3).

The soft-voting ensemble gives a fraud probability p:
    p <  low   -> REAL   (no LLM call)
    p >= high  -> FRAUD  (no LLM call)
    otherwise  -> UNCERTAIN -> sent to the RAG-grounded LLM judge (Part 4)

1. Sweep (low, high) on VAL: share of posts sent to the LLM and the best F1 the cascade
   could reach if the judge were perfect (an UPPER BOUND - the real judge comes from Part 4).
2. Choose the operating point on VAL with a simple, explainable rule:
     low  = highest cut-off that still lets through at most --max-missed (default 3%) of val fakes
     high = lowest cut-off whose auto-FRAUD posts are at least --min-precision (default 98%) fraud
3. Apply it once to test / llm_original_subset / llm_rewritten: how many posts become
   uncertain, and how many fakes the ensemble missed fall inside the uncertain band.
4. Write the uncertain posts for the judge + the thresholds for the API / n8n.
5. Optional: --judge <csv> with the judge's verdicts -> REAL cascade F1.
   CSV columns: split, job_id, prompt_id (empty unless llm_rewritten), judge_label (0/1)

Outputs:
  models/part3/cascade_thresholds.json
  reports/cascade/sweep_val.csv
  reports/cascade/operating_point.csv
  reports/cascade/uncertain_<split>.csv      (labels included for EVALUATION ONLY - never send to the LLM)
  reports/figures/12_cascade_f1_vs_llm_share.png

Run:   python src/cascade_sweep.py
       python src/cascade_sweep.py --max-missed 0.03 --min-precision 0.98 --price-per-call 0.0003
       python src/cascade_sweep.py --judge reports/cascade/judge_results.csv
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ml_utils import ROOT, load_labels, load_X
from train_svm import MODEL_DIR

OUT = ROOT / "reports" / "cascade"
FIG_DIR = ROOT / "reports" / "figures"
SPLITS = ["val", "test", "llm_original_subset", "llm_rewritten"]
BLUE, GRAY = "#257de0", "#8c8c8c"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def f1_of(y, pred):
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0, tp, fp, fn


def cascade_pred(p, low, high, fill):
    """Confident zones from p; uncertain posts get `fill` (judge verdicts or a stand-in)."""
    pred = np.where(p >= high, 1, 0)
    unc = (p >= low) & (p < high)
    pred[unc] = fill[unc]
    return pred, unc


def sweep(p, y, thr):
    grid_low = np.round(np.arange(0.0, thr + 1e-9, 0.005), 3)
    grid_high = np.round(np.arange(thr, 1.0 + 1e-9, 0.005), 3)
    rows = []
    for lo in grid_low:
        for hi in grid_high:
            if hi <= lo:
                continue
            pred, unc = cascade_pred(p, lo, hi, fill=y)          # perfect judge -> upper bound
            f1, *_ = f1_of(y, pred)
            rows.append({"low": lo, "high": hi, "share_llm": unc.mean(), "f1_upper_bound": f1})
    return pd.DataFrame(rows)


def choose(p, y, thr, max_missed, min_precision):
    fakes = np.sort(p[y == 1])
    k = int(np.floor(max_missed * len(fakes)))                   # fakes allowed below `low`
    low = float(min(fakes[k], thr)) if len(fakes) else 0.0
    high = 1.0
    for h in np.round(np.arange(thr, 1.0 + 1e-9, 0.005), 3):
        sel = p >= h
        if sel.sum() and y[sel].mean() >= min_precision:
            high = float(h)
            break
    return low, max(high, low + 1e-6)


def load_judge(path):
    j = pd.read_csv(path)
    j["prompt_id"] = j.get("prompt_id", pd.Series([""] * len(j))).fillna("").astype(str)
    return j


def judge_fill(split, labels, p, thr, judge):
    """Judge verdicts where available; elsewhere fall back to the ensemble at its tuned threshold."""
    fill = (p >= thr).astype(int)
    if judge is None:
        return fill, 0
    j = judge[judge["split"] == split]
    key = labels["job_id"].astype(str) + "|" + (labels["prompt_id"].fillna("").astype(str)
                                                if "prompt_id" in labels else "")
    jmap = dict(zip(j["job_id"].astype(str) + "|" + j["prompt_id"], j["judge_label"].astype(int)))
    hits = key.map(jmap)
    mask = hits.notna().values
    fill[mask] = hits[mask].astype(int).values
    return fill, int(mask.sum())


def plot(sw, low, high, op_val, base_f1):
    sw = sw.copy()
    sw["bucket"] = (sw["share_llm"] * 100).round(0)
    front = sw.groupby("bucket")["f1_upper_bound"].max().reset_index()
    front = front[front["bucket"] <= 40]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(front["bucket"], front["f1_upper_bound"], color=BLUE, linewidth=2)
    lo_y = min(base_f1, front["f1_upper_bound"].min()) - 0.02
    hi_y = min(1.0, front["f1_upper_bound"].max()) + 0.015
    ax.set_ylim(lo_y, hi_y)
    xr = front["bucket"].max()
    i = int(np.argmin(np.abs(front["bucket"].values - 0.85 * xr)))
    ax.annotate("cascade, perfect judge (upper bound)",
                (front["bucket"].iloc[i], front["f1_upper_bound"].iloc[i]),
                xytext=(0, 8), textcoords="offset points", ha="center", va="bottom",
                fontsize=8, color=TEXT2)
    ax.axhline(base_f1, color=GRAY, linewidth=1.2, linestyle="--")
    ax.annotate(f"ensemble alone, F1={base_f1:.3f}", (xr, base_f1), xytext=(0, 4),
                textcoords="offset points", ha="right", va="bottom", fontsize=8, color=TEXT2)
    x, yv = op_val["share_llm"] * 100, op_val["f1_upper_bound"]
    ax.plot([x], [yv], marker="o", markersize=8, color=BLUE, markeredgecolor="white",
            markeredgewidth=2)
    ax.annotate(f"chosen: low={low:.3f}, high={high:.3f}\n{x:.1f}% of posts to the LLM",
                (x, yv), xytext=(12, -28), textcoords="offset points", fontsize=8, color=TEXT)
    ax.set_xlabel("Share of validation posts sent to the LLM judge (%)", color=TEXT2)
    ax.set_ylabel("Fraud-class F1 (validation)", color=TEXT2)
    ax.set_title("RQ3: cascade F1 vs LLM usage (upper bound until the judge runs)",
                 color=TEXT, fontsize=11, loc="left")
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "12_cascade_f1_vs_llm_share.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-missed", type=float, default=0.03,
                    help="max share of val fakes allowed to be auto-cleared as REAL")
    ap.add_argument("--min-precision", type=float, default=0.98,
                    help="min precision of the auto-FRAUD zone on val")
    ap.add_argument("--price-per-call", type=float, default=0.0003,
                    help="ASSUMED USD per judge call (prompt + 3 RAG chunks + answer); set your own")
    ap.add_argument("--judge", type=str, default=None, help="CSV with judge verdicts (optional)")
    ap.add_argument("--low", type=float, default=None, help="force the low cut-off (skip the rule)")
    ap.add_argument("--high", type=float, default=None, help="force the high cut-off (skip the rule)")
    args = ap.parse_args()

    model = joblib.load(MODEL_DIR / "Voting_soft.joblib")
    thr = json.load(open(MODEL_DIR / "thresholds.json"))["Voting-soft|ALL"]
    judge = load_judge(args.judge) if args.judge else None

    P, Y, LAB = {}, {}, {}
    for split in SPLITS:
        P[split] = model.predict_proba(load_X("ALL", split, final=True))[:, 1]
        LAB[split] = load_labels(split)
        Y[split] = LAB[split]["fraudulent"].values.astype(int)

    OUT.mkdir(parents=True, exist_ok=True)
    sw = sweep(P["val"], Y["val"], thr)
    sw.to_csv(OUT / "sweep_val.csv", index=False)

    low, high = choose(P["val"], Y["val"], thr, args.max_missed, args.min_precision)
    if args.low is not None:
        low = args.low
    if args.high is not None:
        high = args.high

    # alternative operating points: best upper-bound F1 within an LLM budget (val)
    print("Best possible cascade F1 on VAL within an LLM budget (perfect-judge upper bound):")
    for budget in [0.02, 0.05, 0.10, 0.20]:
        b = sw[sw["share_llm"] <= budget]
        if len(b):
            r = b.sort_values(["f1_upper_bound", "share_llm"], ascending=[False, True]).iloc[0]
            print(f"   <= {budget:>4.0%} to LLM: F1 <= {r.f1_upper_bound:.3f}  "
                  f"(low={r.low:.3f}, high={r.high:.3f}, share={r.share_llm:.1%})")
    print()
    base_f1, *_ = f1_of(Y["val"], (P["val"] >= thr).astype(int))
    _, unc_val = cascade_pred(P["val"], low, high, fill=Y["val"])
    op_val = {"share_llm": unc_val.mean(),
              "f1_upper_bound": f1_of(Y["val"], cascade_pred(P["val"], low, high, Y["val"])[0])[0]}

    rows = []
    for split in SPLITS:
        p, y, lab = P[split], Y[split], LAB[split]
        _, unc = cascade_pred(p, low, high, fill=y)
        ens_pred = (p >= thr).astype(int)
        ens_f1, *_ = f1_of(y, ens_pred)
        ub_f1, *_ = f1_of(y, cascade_pred(p, low, high, fill=y)[0])
        missed = (ens_pred == 0) & (y == 1)
        fill, n_judged = judge_fill(split, lab, p, thr, judge)
        real_f1 = f1_of(y, cascade_pred(p, low, high, fill=fill)[0])[0] if judge is not None else np.nan
        conf = ~unc
        conf_pred = np.where(p >= high, 1, 0)
        rows.append({
            "split": split, "n": len(y), "n_fake": int(y.sum()),
            "share_llm": round(unc.mean(), 4), "n_uncertain": int(unc.sum()),
            "llm_calls_per_1000": round(1000 * unc.mean(), 1),
            "usd_per_1000_ASSUMED_PRICE": round(1000 * unc.mean() * args.price_per_call, 4),
            "confident_accuracy": round((conf_pred[conf] == y[conf]).mean(), 4) if conf.any() else np.nan,
            "fakes_auto_cleared": int(((p < low) & (y == 1)).sum()),
            "reals_auto_flagged": int(((p >= high) & (y == 0)).sum()),
            "ensemble_missed_fakes": int(missed.sum()),
            "missed_fakes_in_uncertain_band": int((missed & unc).sum()),
            "f1_ensemble_alone": round(ens_f1, 4),
            "f1_cascade_upper_bound": round(ub_f1, 4),
            "f1_cascade_with_judge": round(real_f1, 4) if not np.isnan(real_f1) else np.nan,
            "n_judge_verdicts_used": n_judged,
        })
        cols = [c for c in ["job_id", "prompt_id", "rewrite_model"] if c in lab.columns]
        u = lab.loc[unc, cols].copy()
        u["p_fraud"] = p[unc].round(4)
        u["fraudulent_EVAL_ONLY"] = y[unc]
        u.to_csv(OUT / f"uncertain_{split}.csv", index=False)

    op = pd.DataFrame(rows)
    op.to_csv(OUT / "operating_point.csv", index=False)
    with open(MODEL_DIR / "cascade_thresholds.json", "w") as f:
        json.dump({"low": round(low, 4), "high": round(high, 4), "ensemble_threshold": round(thr, 4),
                   "rule": f"max {args.max_missed:.0%} of val fakes auto-cleared; "
                           f"auto-FRAUD precision >= {args.min_precision:.0%} on val"}, f, indent=2)
    plot(sw, low, high, op_val, base_f1)

    print(f"Chosen on VAL: low={low:.4f}  high={high:.4f}  (ensemble threshold {thr:.4f})\n")
    show = ["split", "n", "n_fake", "share_llm", "n_uncertain", "llm_calls_per_1000",
            "confident_accuracy", "fakes_auto_cleared", "reals_auto_flagged",
            "ensemble_missed_fakes", "missed_fakes_in_uncertain_band",
            "f1_ensemble_alone", "f1_cascade_upper_bound"]
    if judge is not None:
        show += ["f1_cascade_with_judge", "n_judge_verdicts_used"]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(op[show].to_string(index=False))
    print(f"\nCost at an ASSUMED ${args.price_per_call}/call: "
          + ", ".join(f"{r.split}: ${r.usd_per_1000_ASSUMED_PRICE}/1000 posts" for r in op.itertuples()))
    print(f"\nSaved: models/part3/cascade_thresholds.json, reports/cascade/*.csv, "
          f"reports/figures/12_cascade_f1_vs_llm_share.png")


if __name__ == "__main__":
    main()
