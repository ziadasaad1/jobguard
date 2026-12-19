"""
JobGuard API: a thin FastAPI wrapper for n8n (Workflow 2) and scripts.

No new ML. It reuses:
  - app/jobguard_core.py  -> same features, Voting_soft model, cascade thresholds
  - src/similarity.py     -> search over the 599 known scams (fake TRAIN posts)

Run from the repo root (python -m avoids Windows blocking uvicorn.exe):
    python -m uvicorn api.main:app --port 8000
Test page: http://localhost:8000/docs
"""
import os
import sys
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT / "app", ROOT / "src"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
os.chdir(ROOT)  # similarity.py loads models/... with a relative path

from jobguard_core import FLAG_INFO, JobGuard  # noqa: E402
from similarity import ScamSearch  # noqa: E402

# KMeans family ids -> names (reports/scam_families.md); same names as the knowledge base
FAMILY_NAMES = {
    7: "Customer service / sales",
    1: "Admin assistant / data entry",
    4: "Easy money (no experience, cash, fee)",
    5: "Work-from-home typing / data entry",
    6: "Signing-bonus / referral template",
    0: "Copied oil-and-gas company text",
    3: "One recruiting profile copied many times",
    2: "Small-business financing, 'no credit'",
}


class Post(BaseModel):
    title: str = ""
    company_profile: str = ""
    description: str = ""
    requirements: str = ""
    benefits: str = ""
    has_company_logo: int = 0
    has_questions: int = 0
    telecommuting: int = 0
    has_salary: int = 0
    employment_type: str = "Unknown"
    required_experience: str = "Unknown"
    required_education: str = "Unknown"
    industry: str = "Unknown"
    function: str = "Unknown"


class SimilarRequest(BaseModel):
    text: str
    k: int = 5


app = FastAPI(title="JobGuard API", version="1.0")
jg = JobGuard()                 # loads the models once
search = ScamSearch("tfidf")    # tfidf: fast, no 128 MB GloVe load


@app.get("/health")
def health():
    return {"status": "ok", "model": jg.model_name, "fallback": jg.is_fallback}


@app.post("/analyse")
def analyse(post: Post):
    d = jg.analyse(post.model_dump())
    return {
        "p": round(float(d["p"]), 4),
        "zone": d["zone"],                                  # REAL / UNCERTAIN / FRAUD
        "verdict_single_cutoff": d["verdict"],              # FRAUD if p >= single threshold
        "thresholds": {"low": jg.low, "high": jg.high, "single": jg.threshold},
        "flags_found": [{"flag": f, "label": FLAG_INFO[f][0], "meaning": FLAG_INFO[f][1]}
                        for f in d["flags_found"]],
        "meta_signals": [{"signal": s, "detail": t, "kind": k} for s, t, k in d["meta_signals"]],
        "entities": [[str(e), str(lab)] for e, lab in d["entities"]][:20],
        "post_text": d["full_text"],                        # the 5 text fields joined, for the agent
    }


@app.post("/similar")
def similar(req: SimilarRequest):
    k = max(1, min(int(req.k), 10))
    hits = search.find(req.text, k=k)
    return [{
        "title": str(r.title).strip(),
        "industry": str(r.industry),
        "family": FAMILY_NAMES.get(int(r.family), str(r.family)),
        "similarity": round(float(r.similarity), 3),
        "snippet": str(r.snippet)[:300],
    } for r in hits.itertuples()]
