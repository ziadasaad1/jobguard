"""
JobGuard core: turn ONE raw job post into the model's input and a verdict.

No Streamlit in here, so the API (or a test script) can reuse it as is.

    from jobguard_core import JobGuard
    jg = JobGuard()                      # loads models once
    result = jg.analyse({"title": "...", "description": "...", ...})

The features are built with the SAME code as Part 2 (src/text_prep.py,
src/features.py), so a new post gets exactly the columns the models were
trained on:
    F1 TF-IDF (20,000) + F2 skip-gram (100) + F3 flags (25) + F4 metadata (134)
    = 20,259 columns, in that order.
"""

import json
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))  # src/ scripts import each other as "from text_prep import ..."

from text_prep import TEXT_FIELDS, clean_text, count_patterns, join_fields  # noqa: E402
from features import (  # noqa: E402
    F4_BINARY, F4_CATEGORIES, RED_FLAGS, f4_frame, mean_vectors, red_flags, style_stats,
)

MODELS = ROOT / "models"
PART3 = MODELS / "part3"

# Same column order as data/features/F3_flags_*.parquet (checked against the file).
F3_COLUMNS = [
    "rf_personal_email", "rf_chat_app", "rf_no_experience", "rf_work_from_home", "rf_earn_money",
    "rf_urgent", "rf_upfront_fee", "rf_id_bank_request", "rf_total",
    "cnt_url", "cnt_email", "cnt_phone", "cnt_money",
    "ner_org", "ner_gpe", "ner_money", "ner_person", "ner_no_org", "ner_no_gpe",
    "sty_n_chars", "sty_n_words", "sty_caps_share", "sty_allcaps_words", "sty_exclamations",
    "sty_avg_word_len",
]
NER_LABELS = ["ORG", "GPE", "MONEY", "PERSON"]
_EMSCAD_PLACEHOLDER = re.compile(r"#(URL|EMAIL|PHONE)_[0-9a-fA-F]+#")

# Defaults = the values in Menna's Part 3 message; the json files win if present.
DEFAULT_THRESHOLD = 0.2856
DEFAULT_LOW, DEFAULT_HIGH = 0.0324, 0.4810

# Plain-language meaning of each red flag + share of TRAIN posts that have it
# (fake vs real, from reports/f3_flags.md).
FLAG_INFO = {
    "rf_personal_email": ("Personal email address", "Real companies rarely recruit from Gmail or Yahoo accounts.", 0.000, 0.000),
    "rf_chat_app": ("Chat-app contact", "Asks you to talk on WhatsApp, Telegram or similar instead of a company channel.", 0.000, 0.020),
    "rf_no_experience": ("No experience needed", "Promises a job anyone can do, a classic lure.", 0.052, 0.009),
    "rf_work_from_home": ("Work from home", "Remote work is normal, but scams use it as bait very often.", 0.130, 0.063),
    "rf_earn_money": ("Money bait", "Pushes how much you can earn (\"earn $500/day\") instead of the job itself.", 0.242, 0.035),
    "rf_urgent": ("Urgency", "Pressure to apply now. In EMSCAD this is actually more common in real posts.", 0.073, 0.131),
    "rf_upfront_fee": ("Upfront fee", "Asks you to pay for training, a kit or registration. Never pay to get a job.", 0.002, 0.000),
    "rf_id_bank_request": ("ID or bank details", "Asks for bank, passport or ID details. In EMSCAD this is more common in real posts (payroll forms).", 0.040, 0.085),
}


class JobGuard:
    def __init__(self):
        import spacy
        from gensim.models import KeyedVectors

        self.tfidf = joblib.load(MODELS / "tfidf_vectorizer.joblib")
        self.w2v = KeyedVectors.load(str(MODELS / "w2v_skipgram.kv"))
        self.f4_encoder = joblib.load(MODELS / "f4_encoder.joblib")
        # Same spaCy set-up as features.ner_counts(), loaded once instead of per call.
        self.nlp = spacy.load("en_core_web_sm",
                              disable=["parser", "tagger", "attribute_ruler", "lemmatizer"])
        self._load_model()

    # ------------------------------------------------------------------ model
    def _load_model(self):
        voting = PART3 / "Voting_soft.joblib"
        self.threshold, self.low, self.high = DEFAULT_THRESHOLD, DEFAULT_LOW, DEFAULT_HIGH
        if voting.exists():
            self.model = joblib.load(voting)
            self.model_name = "Soft-voting ensemble (LinearSVC + Extra-Trees + GBRT + SVC-RBF)"
            self.uses_all_features = True
            self.threshold = _read_number(PART3 / "thresholds.json", ["Voting-soft|ALL"], DEFAULT_THRESHOLD)
            self.low = _read_number(PART3 / "cascade_thresholds.json", ["low", "t_low", "low_threshold"], DEFAULT_LOW)
            self.high = _read_number(PART3 / "cascade_thresholds.json", ["high", "t_high", "high_threshold"], DEFAULT_HIGH)
        else:
            # Fallback so the app still runs before `git pull`: Part 2 baseline.
            self.model = joblib.load(MODELS / "lr_baseline.joblib")
            self.model_name = "TF-IDF + Logistic Regression baseline (Part 3 model not found)"
            self.uses_all_features = False
            self.threshold, self.low, self.high = 0.5, 0.5, 0.5
        self.is_fallback = not self.uses_all_features

    # --------------------------------------------------------------- features
    def build(self, post):
        """post: dict with any of the 5 text fields + metadata. Returns (X, details)."""
        row = {f: (post.get(f) or "") for f in TEXT_FIELDS}
        full_text = join_fields(row)
        cleaned = clean_text(full_text)

        x1 = self.tfidf.transform([cleaned])                                   # F1
        x2, _ = mean_vectors([cleaned], self.w2v)                              # F2 (skip-gram, no alias)

        counts = count_patterns(full_text)                                     # F3
        flags = red_flags(full_text)
        style = style_stats(full_text)
        ner, entities = self._ner(full_text)
        f3 = {**flags,
              "cnt_url": counts["n_url"], "cnt_email": counts["n_email"],
              "cnt_phone": counts["n_phone"], "cnt_money": counts["n_money"],
              **ner, **style}
        x3 = np.array([[f3[c] for c in F3_COLUMNS]], dtype=np.float64)

        meta = {
            "has_company_logo": int(bool(post.get("has_company_logo", 0))),
            "has_questions": int(bool(post.get("has_questions", 0))),
            "telecommuting": int(bool(post.get("telecommuting", 0))),
            "has_salary": int(bool(post.get("has_salary", 0))),
            "company_profile": row["company_profile"],
            "requirements": row["requirements"],
            "benefits": row["benefits"],
        }
        for c in F4_CATEGORIES:
            meta[c] = post.get(c) or "Unknown"
        x4 = f4_frame(pd.DataFrame([meta]), self.f4_encoder).to_numpy(dtype=np.float64)  # F4

        if self.uses_all_features:
            X = sp.hstack([x1, sp.csr_matrix(x2), sp.csr_matrix(x3), sp.csr_matrix(x4)]).tocsr()
        else:
            X = x1
        details = {"full_text": full_text, "clean_text": cleaned, "f3": f3,
                   "entities": entities, "meta": meta}
        return X, details

    def _ner(self, text):
        doc = self.nlp(_EMSCAD_PLACEHOLDER.sub(" ", text)[:100_000])
        c = {f"ner_{lab.lower()}": 0 for lab in NER_LABELS}
        ents = []
        for ent in doc.ents:
            if ent.label_ in NER_LABELS:
                c[f"ner_{ent.label_.lower()}"] += 1
                ents.append((ent.text.strip(), ent.label_))
        c["ner_no_org"] = int(c["ner_org"] == 0)
        c["ner_no_gpe"] = int(c["ner_gpe"] == 0)
        return c, ents

    # ---------------------------------------------------------------- verdict
    def analyse(self, post):
        X, d = self.build(post)
        p = float(self.model.predict_proba(X)[:, 1][0])
        if p < self.low:
            zone = "REAL"
        elif p >= self.high:
            zone = "FRAUD"
        else:
            zone = "UNCERTAIN"
        d.update({
            "p": p,
            "zone": zone,                                    # cascade decision
            "verdict": "FRAUD" if p >= self.threshold else "REAL",  # single cut-off, no LLM
            "flags_found": [k for k in FLAG_INFO if d["f3"][k]],
            "highlight_spans": flag_spans(d["full_text"]),
            "meta_signals": meta_signals(d["meta"]),
        })
        return d


# ---------------------------------------------------------------------- helpers
def _read_number(path, keys, default):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default
    for k in keys:
        if isinstance(data.get(k), (int, float)):
            return float(data[k])
        if isinstance(data.get(k), dict):  # e.g. {"Voting-soft|ALL": {"threshold": 0.28}}
            for v in data[k].values():
                if isinstance(v, (int, float)):
                    return float(v)
    return default


def flag_spans(text):
    """(start, end, flag) for every red-flag match, overlaps merged.
    The regexes in features.py run on lowercased text; lower() keeps positions."""
    low = text.lower()
    spans = []
    for name, pattern in RED_FLAGS.items():
        for m in re.finditer(pattern, low):
            if m.end() > m.start():
                spans.append([m.start(), m.end(), name])
    spans.sort()
    merged = []
    for s in spans:
        if merged and s[0] <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], s[1])
        else:
            merged.append(s)
    return merged


def meta_signals(meta):
    """Metadata clues with how often they appear in fake vs real TRAIN posts
    (Part 1 / reports/f4_metadata.md)."""
    out = []
    if not meta["company_profile"].strip():
        out.append(("No company profile", "Strongest single signal in EMSCAD: 67.8% of fakes vs 16.0% of reals leave it empty.", "bad"))
    else:
        out.append(("Company profile given", "Most real posts describe the company.", "good"))
    if not meta["has_company_logo"]:
        out.append(("No company logo", "Fake posts are much more likely to have no logo.", "bad"))
    if meta["has_salary"]:
        out.append(("Salary listed", "Fakes list a salary MORE often (pay used as bait): 26% of fakes vs 15% of reals.", "warn"))
    return out
