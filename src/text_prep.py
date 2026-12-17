"""
Part 2 / Stage 1 - Text preparation for JobGuard.

Every part of the project must clean text the same way, so this file is the
single source of truth. Use:

    from text_prep import clean_text, prepare_text_columns   # from a script in src/
    from src.text_prep import clean_text                      # from a notebook at repo root

    clean_text("Earn $500/day!! WhatsApp us")            # one string
    df = prepare_text_columns(df)                         # a whole split

prepare_text_columns() adds these columns to a dataframe:
    full_text      all 5 text fields joined, after pre-cleaning (keeps case,
                   "!" and "$" -> needed later for NER and style stats in F3)
    n_url, n_email, n_phone, n_money   counts taken BEFORE replacing them
    clean_text     lowercased, tokenized, stopwords removed, lemmatized
    clean_<field>  the same cleaning for each of the 5 fields separately

Run once from the repo root to clean every split and save it to data/interim/
(so nobody has to wait for spaCy again, takes about 10 minutes):
    python src/text_prep.py
"""

import html
import re
from pathlib import Path

import nltk
import pandas as pd
import spacy

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
TEXT_FIELDS = ["title", "company_profile", "description", "requirements", "benefits"]

# Special tokens. Lowercase letters only, so they survive lowercasing, NLTK
# tokenizing and spaCy lemmatizing unchanged. They don't clash with the real
# word "email" ("send your CV by email" stays "email", not "emailtok").
URL_TOK, EMAIL_TOK, PHONE_TOK, MONEY_TOK = "urltok", "emailtok", "phonetok", "moneytok"
SPECIAL_TOKENS = {URL_TOK, EMAIL_TOK, PHONE_TOK, MONEY_TOK}

# Negations are kept: "no experience needed" must not become "experience needed".
NEGATIONS = {"no", "not", "nor", "never", "n't"}


def _load_nltk():
    for pkg, path in [("punkt", "tokenizers/punkt"),
                      ("punkt_tab", "tokenizers/punkt_tab"),
                      ("stopwords", "corpora/stopwords")]:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)


_load_nltk()
from nltk.corpus import stopwords  # noqa: E402
from nltk.tokenize import word_tokenize  # noqa: E402

STOPWORDS = set(stopwords.words("english")) - NEGATIONS
# NLTK's list contains negative contractions ("don't", "isn't", ...); after
# tokenizing they become "do" + "n't", and "n't" is kept above.

# spaCy is only used for lemmas: parser and NER are switched off for speed.
_NLP = spacy.load("en_core_web_sm", disable=["parser", "ner"])

# ---------------------------------------------------------------------------
# Regex patterns
# ---------------------------------------------------------------------------
# EMSCAD's anonymised contacts, e.g. #EMAIL_0b13a2cf...#, #URL_86fd8...#
EMSCAD_URL = re.compile(r"#URL_[0-9a-fA-F]+#")
EMSCAD_EMAIL = re.compile(r"#EMAIL_[0-9a-fA-F]+#")
EMSCAD_PHONE = re.compile(r"#PHONE_[0-9a-fA-F]+#")

HTML_TAG = re.compile(r"<[^>]+>")
URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
PHONE = re.compile(
    r"(?<!\w)(?:\+\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\w)"
)
MONEY = re.compile(
    r"(?:[$£€]\s?\d[\d,]*(?:\.\d+)?\s?[kK]?"                       # $500, $1,200.50, £30k
    r"|\b(?:USD|EUR|GBP)\s?\d[\d,]*(?:\.\d+)?"                      # USD 500
    r"|\b\d[\d,]*(?:\.\d+)?\s?(?:usd|dollars?|euros?|gbp|pounds)\b)",  # 500 dollars
    re.IGNORECASE,
)
# Joined sentences from the scrape: "team.We are" / "skillsExperience".
JOINED_SENTENCE = re.compile(r"([a-z])([.!?:;])([A-Z])")
CAMEL_WORD = re.compile(r"\b[A-Za-z]*[a-z][A-Z][A-Za-z]*\b")
CAMEL_SPLIT = re.compile(r"([a-z]{2,})(?=[A-Z][a-z])")
# Real words written in CamelCase that must NOT be split (add more if you see them).
PROTECTED_CAMEL = {
    "whatsapp", "javascript", "typescript", "powerpoint", "linkedin", "youtube",
    "iphone", "ipad", "paypal", "github", "gitlab", "sharepoint", "quickbooks",
    "wordpress", "mongodb", "postgresql", "mysql", "nodejs", "jquery", "fedex",
    "ebay", "hubspot", "salesforce", "devops", "mailchimp", "facebook", "photoshop",
    "autocad", "solidworks", "matlab", "netsuite", "smartphone", "mcdonald", "mcdonalds",
    "dropbox", "skype", "wechat", "bitcoin", "mastercard", "openai", "chatgpt",
    "adwords", "peoplesoft", "eventbrite", "zendesk", "freshdesk", "hootsuite",
}
# Words spaCy lemmatizes badly ("data" -> "datum").
KEEP_AS_IS = {"data", "media", "news", "sales", "logistics", "analytics"}
SPACES = re.compile(r"\s+")


def _split_camel(match):
    word = match.group(0)
    if word.lower() in PROTECTED_CAMEL:
        return word
    return CAMEL_SPLIT.sub(r"\1 ", word)


# ---------------------------------------------------------------------------
# Step 1 - pre-cleaning (Ziad's notes)
# ---------------------------------------------------------------------------
def pre_clean(text, split_joined_words=True):
    """Fix encoding problems that would create fake original-vs-rewrite differences.

    - html.unescape: originals contain "&amp;", rewrites don't.
    - \\u2028 / \\u2029 / \\xa0: invisible line breaks and spaces in EMSCAD.
    - split_joined_words: EMSCAD lost the spaces where HTML tags were removed
      ("skillsExperience"). Rewrites don't have this, so it is another fake
      difference. Set False if it splits words you need (e.g. "JavaScript").
    """
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    text = html.unescape(str(text))
    text = text.replace("\u2028", " ").replace("\u2029", " ").replace("\xa0", " ")
    text = HTML_TAG.sub(" ", text)
    if split_joined_words:
        # Skip chunks that are links, emails or EMSCAD placeholders,
        # so "John.Smith@x.com" is not cut in two.
        text = " ".join(
            chunk if _is_contact(chunk)
            else CAMEL_WORD.sub(_split_camel, JOINED_SENTENCE.sub(r"\1\2 \3", chunk))
            for chunk in text.split()
        )
    return SPACES.sub(" ", text).strip()


def _is_contact(chunk):
    low = chunk.lower()
    return "@" in chunk or "http" in low or "www." in low or "#" in chunk


# ---------------------------------------------------------------------------
# Step 2 - join fields
# ---------------------------------------------------------------------------
def join_fields(row):
    """Join the 5 text fields into one text. " . " stops two fields merging into one sentence."""
    parts = [pre_clean(row.get(f, "")) for f in TEXT_FIELDS]
    return " . ".join(p for p in parts if p)


# ---------------------------------------------------------------------------
# Step 3 - count, then replace URLs / emails / phones / money
# ---------------------------------------------------------------------------
def count_patterns(text):
    """Counts become features (part of F3), so take them BEFORE replacing."""
    return {
        "n_url": len(EMSCAD_URL.findall(text)) + len(URL.findall(text)),
        "n_email": len(EMSCAD_EMAIL.findall(text)) + len(EMAIL.findall(text)),
        "n_phone": len(EMSCAD_PHONE.findall(text)) + len(PHONE.findall(text)),
        "n_money": len(MONEY.findall(text)),
    }


def replace_patterns(text):
    """Swap contacts and money for special tokens. Order matters: EMSCAD
    placeholders first, then emails before URLs (an email contains a dot-domain)."""
    text = EMSCAD_URL.sub(f" {URL_TOK} ", text)
    text = EMSCAD_EMAIL.sub(f" {EMAIL_TOK} ", text)
    text = EMSCAD_PHONE.sub(f" {PHONE_TOK} ", text)
    text = EMAIL.sub(f" {EMAIL_TOK} ", text)
    text = URL.sub(f" {URL_TOK} ", text)
    text = MONEY.sub(f" {MONEY_TOK} ", text)
    text = PHONE.sub(f" {PHONE_TOK} ", text)
    return text


# ---------------------------------------------------------------------------
# Step 4 - lowercase, tokenize, lemmatize, remove stopwords
# ---------------------------------------------------------------------------
_EDGE_PUNCT = "\"'`/\\-_.,:;!?()[]{}<>*•·|~^+=&%#@"


def _tokenize(text):
    """Lowercase + NLTK tokens, with stray punctuation trimmed ("/day" -> "day")."""
    text = replace_patterns(text).lower().replace("/", " ")  # "entry/receptionist" -> 2 words
    tokens = []
    for t in word_tokenize(text):
        t = t if t == "n't" else t.strip(_EDGE_PUNCT)
        if t:
            tokens.append(t)
    return tokens


def _finish(doc):
    """Keep lemmas of real words; drop stopwords, punctuation and numbers."""
    out = []
    for tok in doc:
        word = tok.text
        if word in SPECIAL_TOKENS:
            out.append(word)
            continue
        if word in NEGATIONS:
            out.append("not" if word == "n't" else word)
            continue
        if word in KEEP_AS_IS:
            out.append(word)
            continue
        if word in STOPWORDS or not any(c.isalpha() for c in word):
            continue
        lemma = tok.lemma_.lower()
        if lemma in STOPWORDS or len(lemma) < 2:
            continue
        out.append(lemma)
    return " ".join(out)


def clean_text(text):
    """The one cleaning function every part uses. Raw post text in, clean string out.

    Lemmatizing happens BEFORE stopword removal on purpose: spaCy needs the
    full sentence to guess each word's part of speech ("meeting" noun vs verb).
    """
    tokens = _tokenize(pre_clean(text))
    if not tokens:
        return ""
    return _finish(_NLP(spacy.tokens.Doc(_NLP.vocab, words=tokens)))


def clean_many(texts, batch_size=256, n_process=1):
    """Same as clean_text() for a list, but much faster (spaCy batches)."""
    docs = (spacy.tokens.Doc(_NLP.vocab, words=_tokenize(pre_clean(t)) or ["."]) for t in texts)
    return [_finish(d) for d in _NLP.pipe(docs, batch_size=batch_size, n_process=n_process)]


# ---------------------------------------------------------------------------
# Whole dataframe
# ---------------------------------------------------------------------------
def prepare_text_columns(df, per_field=True):
    """Add full_text, the 4 counts, clean_text and (optionally) clean_<field>."""
    df = df.copy()
    for f in TEXT_FIELDS:
        if f not in df.columns:
            df[f] = ""
    df["full_text"] = df.apply(join_fields, axis=1)
    counts = pd.DataFrame([count_patterns(t) for t in df["full_text"]], index=df.index)
    df = pd.concat([df, counts], axis=1)
    df["clean_text"] = clean_many(df["full_text"].tolist())
    if per_field:
        for f in TEXT_FIELDS:
            df[f"clean_{f}"] = clean_many(df[f].tolist())
    return df


# ---------------------------------------------------------------------------
# Script: clean every split once and save to data/interim/
# ---------------------------------------------------------------------------
INPUTS = {
    "train": "data/processed/train.parquet",
    "val": "data/processed/val.parquet",
    "test": "data/processed/test.parquet",
    "llm_original_subset": "data/emscad_llm/test_original_subset.parquet",
    "llm_rewritten": "data/emscad_llm/test_rewritten.parquet",
}


def main(out_dir="data/interim"):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for name, path in INPUTS.items():
        if not Path(path).exists():
            print(f"skip {name}: {path} not found")
            continue
        df = pd.read_parquet(path)
        df = prepare_text_columns(df)
        out = Path(out_dir) / f"{name}_text.parquet"
        df.to_parquet(out, index=False)
        empty = (df["clean_text"] == "").sum()
        print(f"{name}: {len(df)} rows -> {out}  (empty clean_text: {empty})")


if __name__ == "__main__":
    main()
