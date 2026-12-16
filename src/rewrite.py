"""Build EMSCAD-LLM: rewrite test posts with 4 LLMs x 2 prompts.

Each (post, prompt) pair is rewritten once, by a model assigned at random,
stratified by label so every model rewrites the same number of fake and real posts.
Progress is saved after every call (one file per model); rerun the script to continue.

Models (2 closed + 2 open-weights, 3 companies):
    OpenAI closed:   gpt-4o-mini          (n8n Gateway credits)
    Google closed:   gemini-3.1-flash-lite (n8n Gateway credits)
    Alibaba open:    qwen3.5-27b          (n8n Gateway credits)
    OpenAI open:     openai/gpt-oss-120b  (Groq, free tier)

Examples:
    python src/rewrite.py --limit 16                       # pilot
    python src/rewrite.py --models qwen3.5-27b --limit 4   # test one model
    python src/rewrite.py --models gemini-3.1-flash-lite   # run one model only
"""
import argparse
import glob
import json
import os
import re
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

SEED = 42
TEST_PATH = "data/processed/test.parquet"
OUT_DIR = "data/emscad_llm"
TEXT_FIELDS = ["title", "company_profile", "description", "requirements", "benefits"]

MODELS = ["gpt-4o-mini", "gemini-3.1-flash-lite", "qwen3.5-27b", "openai/gpt-oss-120b"]

PROMPTS = {
    "a_professional": "Rewrite the job post below so it reads as clear, professional English.",
    "b_big_company": "Rewrite the job post below so it sounds like a posting from a large, established company.",
}

RULES = """Rules:
- Keep every fact exactly: the company name, everything the post says about the company, job duties, pay and money amounts, contact methods (emails, phone numbers, WhatsApp, Telegram, links), requirements, benefits, locations and any requests made to the applicant.
- Do not drop any sentence's information. You may reorder, merge or reformat sentences, but nothing may be left out.
- Do not add new facts: no new company names, links, contact details, numbers, benefits or claims about the company.
- Keep each field's content in that same field: do not move text from one field to another.
- Use your own wording: do not copy sentences unchanged from the original (a short title may stay the same).
- Do not add warnings or comments, and do not remove anything because it looks suspicious.
- Keep placeholders such as #EMAIL_...# and #URL_...# exactly as they are.
- Rewrite each field separately. If a field is empty, return it as an empty string.
- Answer only with a json object with exactly these keys: "title", "company_profile", "description", "requirements", "benefits".
"""

# placeholders used by EMSCAD to anonymize contacts, and numbers (for the soft check)
PLACEHOLDER = re.compile(r"#(?:EMAIL|URL|PHONE)_[0-9a-f]+#")
NUMBER = re.compile(r"\d+(?:\.\d+)?")


def out_path(model):
    """One output file per model, so several terminals can run at the same time safely."""
    return f"{OUT_DIR}/rewrites_{model.replace('/', '_')}.jsonl"


def build_prompt(prompt_id, post):
    fields = {f: post[f] for f in TEXT_FIELDS}
    extra = ""
    # tell the model exactly which fields are empty, so it does not move text into them
    empty = [f for f in TEXT_FIELDS if not str(post[f]).strip()]
    if empty:
        extra += (f"- These fields are empty in this post and must stay empty strings: {', '.join(empty)}. "
                  "Keep all text in the field where it already is.\n")
    # tell the model exactly which placeholders must be copied, and into which field
    ph = {f: PLACEHOLDER.findall(str(post[f])) for f in TEXT_FIELDS}
    ph = {f: v for f, v in ph.items() if v}
    if ph:
        extra += ("- Copy these placeholders exactly, each in the same field where it appears: "
                  + "; ".join(f"{f}: {' '.join(v)}" for f, v in ph.items()) + "\n")
    return (f"{PROMPTS[prompt_id]}\n\n{RULES}{extra}\nJob post (json):\n"
            f"{json.dumps(fields, ensure_ascii=False)}")


# ---------- one function per provider ----------
def check(r):
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")


N8N_URL_ENV = {"gpt-4o-mini": "N8N_REWRITE_URL", "qwen3.5-27b": "N8N_QWEN_URL",
               "gemini-3.1-flash-lite": "N8N_GEMINI_URL"}


def call_n8n(model, prompt):
    r = requests.post(os.environ[N8N_URL_ENV[model]], json={"prompt": prompt}, timeout=180)
    check(r)
    data = r.json()
    # gpt-4o-mini workflow returns {"text": "<json string>"}; the qwen workflow returns the json itself
    return (data["text"] if "text" in data else data), None  # tokens: see n8n Gateway credits page


def call_gemini(model, prompt):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    config = {"temperature": 0.7}
    if not model.startswith("gemma"):  # gemma models may not support json mode; the prompt asks for json
        config["responseMimeType"] = "application/json"
    body = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": config}
    # 90 s instead of 180 s: when the free tier hangs, give up sooner and retry
    r = requests.post(url, params={"key": os.environ["GEMINI_API_KEY"]}, json=body, timeout=90)
    check(r)
    data = r.json()
    parts = data["candidates"][0]["content"]["parts"]
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    return text, data.get("usageMetadata", {}).get("totalTokenCount")


GROQ_EXTRA = {  # reasoning model: keep "thinking" low to save the daily token cap
    "openai/gpt-oss-120b": {"reasoning_effort": "low"},
}


def call_groq(model, prompt):
    body = {"model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.7,
            "response_format": {"type": "json_object"},
            **GROQ_EXTRA.get(model, {})}
    r = requests.post("https://api.groq.com/openai/v1/chat/completions",
                      headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"},
                      json=body, timeout=180)
    check(r)
    data = r.json()
    return data["choices"][0]["message"]["content"], data.get("usage", {}).get("total_tokens")


CALLERS = {"gpt-4o-mini": call_n8n, "gemini-3.1-flash-lite": call_n8n,
           "qwen3.5-27b": call_n8n, "openai/gpt-oss-120b": call_groq}


# ---------- checking the answer ----------
def parse(text, post):
    if isinstance(text, dict):
        out = text
    else:
        text = text.strip()
        if text.startswith("```"):  # some models wrap json in ``` fences
            text = text.split("\n", 1)[1].rsplit("```", 1)[0]
        out = json.loads(text)
    missing = set(TEXT_FIELDS) - set(out)
    if missing:
        raise ValueError(f"missing keys: {sorted(missing)}")

    clean, flags = {}, []
    for f in TEXT_FIELDS:
        v = out[f]
        if isinstance(v, list):
            v = "\n".join(map(str, v))
        v = "" if v is None else str(v)
        orig = str(post[f])

        # hard checks -> reject and retry
        if orig.strip() == "":
            if v.strip():
                raise ValueError(f"filled the empty field '{f}' (text moved between fields)")
            v = ""
        if len(orig) >= 200 and len(v) / len(orig) < 0.4:
            raise ValueError(f"field '{f}' cut to {len(v) / len(orig):.0%} of its length (facts dropped)")
        o, n = PLACEHOLDER.findall(orig), PLACEHOLDER.findall(v)
        if set(o) != set(n):
            raise ValueError(f"placeholders changed in '{f}' (lost {len(set(o) - set(n))}, "
                             f"added {len(set(n) - set(o))})")

        # soft checks -> keep, but flag for review
        if len(o) != len(n):  # same placeholders, just repeated or merged: harmless, but note it
            flags.append(f"{f}: placeholder count {len(o)}->{len(n)}")
        lost = set(NUMBER.findall(orig.replace(",", ""))) - set(NUMBER.findall(v.replace(",", "")))
        if lost:
            flags.append(f"{f}: numbers missing {sorted(lost)[:5]}")
        if len(orig) >= 300 and not 0.6 <= len(v) / len(orig) <= 2.0:
            flags.append(f"{f}: length ratio {len(v) / len(orig):.2f}")

        clean[f] = v
    return clean, flags


def run_with_retries(task, prompt, post, attempts=4):
    for a in range(1, attempts + 1):
        try:
            text, tokens = CALLERS[task["model"]](task["model"], prompt)
            clean, flags = parse(text, post)
            return clean, tokens, flags, a
        except Exception as e:
            msg = str(e)
            print(f"   attempt {a} failed ({task['model']}): {msg[:200]}")
            if any(code in msg for code in ("HTTP 400", "HTTP 401", "HTTP 403", "HTTP 404")):
                return None  # config problem: retrying won't help
            if "HTTP 429" in msg:
                time.sleep(60)   # rate limit: wait a full minute
            elif "HTTP 503" in msg:
                time.sleep(30)   # server busy: give it time
            else:
                time.sleep(5 * a)
    return None


# ---------- which model rewrites which post ----------
def make_tasks(test):
    rng = np.random.default_rng(SEED)
    fake = test[test["fraudulent"] == 1]
    real = test[test["fraudulent"] == 0].sample(n=len(fake), random_state=SEED)
    posts = pd.concat([fake, real])
    tasks = []
    for prompt_id in PROMPTS:
        for label, group in posts.groupby("fraudulent"):
            ids = rng.permutation(group["job_id"].to_numpy())
            for rank, job_id in enumerate(ids):
                tasks.append({"job_id": int(job_id), "label": int(label), "prompt_id": prompt_id,
                              "model": MODELS[rank % len(MODELS)], "rank": rank})
    # interleave so the first 16 tasks cover every model x prompt x label
    tasks.sort(key=lambda t: (t["rank"] // len(MODELS), t["prompt_id"], -t["label"],
                              MODELS.index(t["model"])))
    return posts.set_index("job_id"), tasks


def load_done():
    """(job_id, prompt_id) pairs already rewritten, from every rewrites*.jsonl file."""
    done = set()
    for path in glob.glob(f"{OUT_DIR}/rewrites*.jsonl"):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    done.add((r["job_id"], r["prompt_id"]))
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="run only the next N tasks")
    ap.add_argument("--models", nargs="*", default=None, help="run only these models")
    args = ap.parse_args()

    needed = {"gpt-4o-mini": "N8N_REWRITE_URL", "qwen3.5-27b": "N8N_QWEN_URL",
              "gemini-3.1-flash-lite": "N8N_GEMINI_URL", "openai/gpt-oss-120b": "GROQ_API_KEY"}
    run_models = args.models or MODELS
    unknown = [m for m in run_models if m not in MODELS]
    if unknown:
        raise SystemExit(f"Unknown model(s): {unknown}. Choose from: {MODELS}")
    missing = sorted({needed[m] for m in run_models if not os.getenv(needed[m])})
    if missing:
        raise SystemExit(f"Missing in .env: {missing}")

    posts, tasks = make_tasks(pd.read_parquet(TEST_PATH))
    plan = pd.DataFrame(tasks).groupby(["model", "prompt_id", "label"]).size().unstack()
    print("Posts per model x prompt (columns: label 0=real, 1=fake):\n", plan, "\n")

    done = load_done()
    todo = [t for t in tasks
            if (t["job_id"], t["prompt_id"]) not in done and t["model"] in run_models]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(done)} already done in total, running {len(todo)} now for {run_models}\n")

    failed = 0
    for i, t in enumerate(todo, 1):
        post = posts.loc[t["job_id"]]
        result = run_with_retries(t, build_prompt(t["prompt_id"], post), post)
        if result is None:
            failed += 1
            continue
        rewritten, tokens, flags, attempt = result
        rec = {"job_id": t["job_id"], "label": t["label"], "prompt_id": t["prompt_id"],
               "model": t["model"], **rewritten, "tokens": tokens, "attempts": attempt,
               "flags": flags, "created_at": datetime.now(timezone.utc).isoformat()}
        with open(out_path(t["model"]), "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[{i}/{len(todo)}] ok  {t['model']:22s} {t['prompt_id']:15s} job {t['job_id']}  "
              f"tokens={tokens}  attempt={attempt}  flags={len(flags)}")
        time.sleep(2.5)  # stay under 30 requests/minute

    print(f"\nFinished. Failed this run: {failed} (rerun the script to retry them)")


if __name__ == "__main__":
    main()
