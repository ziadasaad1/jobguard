"""Write original vs rewritten posts side by side to reports/rewrite_review.md.

Examples:
    python src/review_rewrites.py                 # all rewrites
    python src/review_rewrites.py --sample 50     # 50 random rewrites (quality check)
    python src/review_rewrites.py --flagged       # only rewrites with soft-check flags
"""
import argparse
import glob
import json

import pandas as pd

TEXT_FIELDS = ["title", "company_profile", "description", "requirements", "benefits"]

ap = argparse.ArgumentParser()
ap.add_argument("--sample", type=int, default=None, help="random N rewrites (default: all)")
ap.add_argument("--flagged", action="store_true", help="only rewrites with flags")
args = ap.parse_args()

test = pd.read_parquet("data/processed/test.parquet").set_index("job_id")
records = []
for path in glob.glob("data/emscad_llm/rewrites*.jsonl"):
    with open(path, encoding="utf-8") as f:
        records += [json.loads(line) for line in f if line.strip()]
rows = pd.DataFrame(records)
if args.flagged:
    rows = rows[rows["flags"].apply(lambda x: isinstance(x, list) and len(x) > 0)]
if args.sample:
    rows = rows.sample(n=min(args.sample, len(rows)), random_state=42)

with open("reports/rewrite_review.md", "w", encoding="utf-8") as out:
    for _, r in rows.iterrows():
        orig = test.loc[r["job_id"]]
        label = "FAKE" if r["label"] == 1 else "REAL"
        out.write(f"## job {r['job_id']} | {label} | {r['model']} | {r['prompt_id']}\n\n")
        if isinstance(r.get("flags"), list) and r["flags"]:
            out.write(f"FLAGS: {r['flags']}\n\n")
        for fld in TEXT_FIELDS:
            if not str(orig[fld]).strip():
                continue
            out.write(f"**{fld}: ORIGINAL**\n\n{str(orig[fld])[:1500]}\n\n")
            out.write(f"**{fld}: REWRITTEN**\n\n{str(r[fld])[:1500]}\n\n")
        out.write("---\n\n")
print(f"Wrote {len(rows)} rewrites -> reports/rewrite_review.md")
