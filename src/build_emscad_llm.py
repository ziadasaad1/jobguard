"""Merge all rewrites into the EMSCAD-LLM test set.

Reads every data/emscad_llm/rewrites*.jsonl file and the original test split, and writes:
    data/emscad_llm/test_rewritten.parquet   one row per accepted rewrite: the original post's
                                             metadata and label + the rewritten text fields
    data/emscad_llm/test_original_subset.parquet   the same 256 posts, original text (for a
                                             fair before/after comparison on identical posts)
    data/emscad_llm/build_report.json        counts, rejection rate, retries, flags (for the data card)

Safe to rerun any time (for example after the last gpt-oss posts are done).

    python src/build_emscad_llm.py
"""
import glob
import json

import pandas as pd

from rewrite import make_tasks  # same seed and sampling as the rewriting step

TEST_PATH = "data/processed/test.parquet"
OUT_DIR = "data/emscad_llm"
TEXT_FIELDS = ["title", "company_profile", "description", "requirements", "benefits"]
N_MODELS, N_PROMPTS = 4, 2

test = pd.read_parquet(TEST_PATH)
by_id = test.set_index("job_id")

# ---------- load every rewrite ----------
records = []
for path in sorted(glob.glob(f"{OUT_DIR}/rewrites*.jsonl")):
    with open(path, encoding="utf-8") as f:
        records += [json.loads(line) for line in f if line.strip()]
rw = pd.DataFrame(records)

# safety checks: no duplicates, labels match the original posts
dups = rw.duplicated(["job_id", "prompt_id"]).sum()
if dups:
    raise SystemExit(f"{dups} duplicate (job_id, prompt_id) rows - fix before building")
wrong = (rw["label"].values != by_id.loc[rw["job_id"], "fraudulent"].values).sum()
if wrong:
    raise SystemExit(f"{wrong} rewrites have a label that does not match the original post")

# ---------- build the rewritten test set ----------
meta = by_id.loc[rw["job_id"]].drop(columns=TEXT_FIELDS).reset_index()
rewritten = meta.copy()
for f in TEXT_FIELDS:
    rewritten[f] = rw[f].fillna("").values
rewritten["rewrite_model"] = rw["model"].values
rewritten["prompt_id"] = rw["prompt_id"].values
rewritten["attempts"] = rw["attempts"].fillna(1).astype(int).values
rewritten["flags"] = rw["flags"].apply(lambda x: "; ".join(x) if isinstance(x, list) else "").values
rewritten = rewritten[list(test.columns) + ["rewrite_model", "prompt_id", "attempts", "flags"]]
rewritten.to_parquet(f"{OUT_DIR}/test_rewritten.parquet", index=False)

# the same posts with their original text (all 128 fakes + the 128 sampled reals)
sampled_posts, _ = make_tasks(test)
original_subset = test[test["job_id"].isin(sampled_posts.index)]
original_subset.to_parquet(f"{OUT_DIR}/test_original_subset.parquet", index=False)

# ---------- report for the data card ----------
n_fake_test = int((test["fraudulent"] == 1).sum())
expected = 2 * n_fake_test * N_PROMPTS  # (fakes + same number of reals) x prompts
per_cell = (rw.groupby(["model", "prompt_id", "label"]).size()
              .unstack(fill_value=0).rename(columns={0: "real", 1: "fake"}))
flagged = rw["flags"].apply(lambda x: isinstance(x, list) and len(x) > 0)
report = {
    "expected_rewrites": expected,
    "accepted_rewrites": int(len(rw)),
    "missing_or_rejected": int(expected - len(rw)),
    "rejection_rate": round(1 - len(rw) / expected, 4),
    "per_model": rw["model"].value_counts().sort_index().to_dict(),
    "per_model_prompt_label": {f"{m} | {p}": row.to_dict() for (m, p), row in per_cell.iterrows()},
    "accepted_on_first_try": int((rw["attempts"].fillna(1) == 1).sum()),
    "needed_retries": int((rw["attempts"].fillna(1) > 1).sum()),
    "with_soft_flags": int(flagged.sum()),
    "posts_in_subset": int(original_subset["job_id"].nunique()),
}
with open(f"{OUT_DIR}/build_report.json", "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)

print(f"Accepted {report['accepted_rewrites']} / {expected} rewrites "
      f"(missing or rejected: {report['missing_or_rejected']}, "
      f"rate {report['rejection_rate']:.1%})")
print(per_cell, "\n")
print(f"First try: {report['accepted_on_first_try']}, needed retries: {report['needed_retries']}, "
      f"soft flags: {report['with_soft_flags']}")
print(f"Saved -> {OUT_DIR}/test_rewritten.parquet ({len(rewritten)} rows), "
      f"test_original_subset.parquet ({len(original_subset)} posts), build_report.json")
