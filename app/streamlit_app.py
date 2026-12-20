"""
JobGuard - Streamlit app.

Run from the repo root:
    streamlit run app/streamlit_app.py

Pages
    1. Check a post     paste a job post -> risk score, cascade decision, warning signs
    2. Similar scams    the 5 closest known scams (Part 2 similarity search)
    3. Model lab        every Part 3 model x feature set (AI App course)
    4. Robustness       original vs LLM-rewritten posts (the paper's main result)
"""

import html
import json
import os
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)  # src/ scripts use paths relative to the repo root
for p in (ROOT / "app", ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

st.set_page_config(page_title="JobGuard · AI-era job-scam detector", page_icon="🛡️",
                   layout="wide", initial_sidebar_state="expanded")

# ---------------------------------------------------------------------------
# Design tokens (chart colours = validated categorical slots 1-2 + status palette)
# ---------------------------------------------------------------------------
INK, INK2, GRID, SURFACE, PAGE = "#191919", "#666666", "#e7e7e7", "#ffffff", "#f6f7f9"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#c9ccd1"
GOOD, WARN, CRIT = "#0aac23", "#fbb315", "#dc3c3d"
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"

FAMILY_NAMES = {  # KMeans scam families from Part 2 (reports/scam_families.md)
    0: "Copied oil & gas company text", 1: "Admin assistant / data entry",
    2: "Small-business financing", 3: "One recruiting profile copied 43×",
    4: "\"Easy money\" / cash", 5: "Work-from-home typing",
    6: "Signing bonus / referral template", 7: "Customer service / sales",
}

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, .stTextInput, .stTextArea, button {{ font-family: 'Inter', system-ui, sans-serif; }}
.stApp {{ background: {PAGE}; }}
.block-container {{ padding-top: 3.6rem; max-width: 1280px; }}
[data-testid="stSidebarHeader"] img {{ height: 2.4rem; max-width: 100%; }}
.jg-sidefoot {{ font-size: .8rem; opacity: .75; line-height: 1.6; }}
section[data-testid="stSidebar"] {{ background: #0f1e33; }}
section[data-testid="stSidebar"] * {{ color: #dfe6ef !important; }}
section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"][aria-current="page"] {{ background: rgba(255,255,255,.10); }}
.jg-hero {{ background: linear-gradient(120deg, #0f1e33 0%, #17375e 60%, #1f4f86 100%); color: #fff;
  border-radius: 18px; padding: 26px 30px; margin-bottom: 18px; }}
.jg-hero h1 {{ font-size: 1.85rem; font-weight: 800; margin: 0 0 6px 0; color: #fff; letter-spacing: -.01em; }}
.jg-hero p {{ margin: 0; color: #c9d6e6; font-size: .98rem; max-width: 820px; }}
.jg-kicker {{ font-size: .72rem; font-weight: 700; letter-spacing: .14em; text-transform: uppercase; color: #8fb6e8; margin-bottom: 6px; }}
.jg-card {{ background: {SURFACE}; border: 1px solid #e6e8ec; border-radius: 16px; padding: 18px 20px; min-height: 300px; }}
.st-key-judge_card {{ background: {SURFACE}; border-radius: 16px !important; border: 1px solid #e6e8ec !important; padding: 18px 20px; }}
.st-key-gauge_card, .st-key-details_card {{ background: {SURFACE}; border-radius: 16px !important; border: 1px solid #e6e8ec !important; padding: 18px 20px; min-height: 300px; }}
.jg-card h4 {{ margin: 0 0 8px 0; font-size: .82rem; font-weight: 700; letter-spacing: .06em; text-transform: uppercase; color: {INK2}; }}
.jg-verdict {{ display: inline-flex; align-items: center; gap: 8px; font-weight: 800; font-size: 1.35rem; padding: 8px 16px; border-radius: 999px; }}
.jg-big {{ font-size: 2.6rem; font-weight: 800; color: {INK}; line-height: 1.1; }}
.jg-muted {{ color: {INK2}; font-size: .9rem; }}
.jg-flag {{ background: #fff; border-radius: 10px; padding: 10px 14px; margin-bottom: 8px; border: 1px solid #eceef1; border-left: 4px solid {CRIT}; }}
.jg-flag.warn {{ border-left-color: {WARN}; }}
.jg-flag.good {{ border-left-color: {GOOD}; }}
.jg-flag b {{ color: {INK}; }}
.jg-flag .stat {{ color: {INK2}; font-size: .82rem; margin-top: 2px; }}
.jg-text {{ background: #fff; border: 1px solid #e6e8ec; border-radius: 12px; padding: 16px 18px; line-height: 1.65; font-size: .95rem; max-height: 460px; overflow-y: auto; white-space: pre-wrap; }}
.jg-text mark {{ background: #ffe1d6; color: #7a1e00; padding: 1px 3px; border-radius: 4px; font-weight: 600; }}
.jg-chip {{ display: inline-block; padding: 4px 10px; border-radius: 999px; background: #eef4fd; color: #1757ac; font-size: .82rem; margin: 0 6px 6px 0; border: 1px solid #d6e5fa; }}
.jg-scam {{ background: #fff; border: 1px solid #e6e8ec; border-radius: 14px; padding: 14px 16px; margin-bottom: 10px; }}
.jg-scam .t {{ font-weight: 700; color: {INK}; }}
.jg-bar {{ height: 6px; border-radius: 4px; background: #eceef1; margin: 8px 0; overflow: hidden; }}
.jg-bar > div {{ height: 100%; border-radius: 4px; background: {BLUE}; }}
.jg-zone {{ display: flex; gap: 4px; margin-top: 10px; }}
.jg-zone div {{ flex: 1; text-align: center; font-size: .75rem; font-weight: 700; padding: 6px 4px; border-radius: 8px; background: #f0f1f3; color: #8a8f97; }}
.jg-zone div.on {{ color: #fff; }}
.jg-tip {{ background: #fff8e6; border: 1px solid #f6dc9b; border-radius: 12px; padding: 12px 16px; color: #5c4300; font-size: .92rem; }}
div[data-testid="stMetric"] {{ background: #fff; border: 1px solid #e6e8ec; border-radius: 14px; padding: 12px 16px; }}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def hero(kicker, title, text):
    st.markdown(f'<div class="jg-hero"><div class="jg-kicker">{kicker}</div><h1>{title}</h1><p>{text}</p></div>',
                unsafe_allow_html=True)


def style_fig(fig, height=360):
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=10, t=30, b=10),
                      font=dict(family="Inter, system-ui, sans-serif", color=INK, size=13),
                      paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color=INK2)),
                      hoverlabel=dict(bgcolor="#fff", font_color=INK, bordercolor=GRID))
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, tickfont=dict(color=INK2), title_font=dict(color=INK2))
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, tickfont=dict(color=INK2), title_font=dict(color=INK2))
    return fig


# ---------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading models (first run takes ~20 s)…")
def get_jobguard():
    from jobguard_core import JobGuard
    return JobGuard()


@st.cache_resource(show_spinner="Loading the known-scam index…")
def get_search():
    from similarity import ScamSearch
    return ScamSearch("tfidf")


@st.cache_data
def read_csv(rel):
    path = REPORTS / rel
    return pd.read_csv(path) if path.exists() else None


@st.cache_data
def load_examples():
    path = ROOT / "app" / "examples.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


TEXT_KEYS = ["title", "company_profile", "description", "requirements", "benefits"]
CAT_KEYS = ["employment_type", "required_experience", "required_education", "industry", "function"]
BIN_KEYS = ["has_company_logo", "has_questions", "telecommuting", "has_salary"]


def fill_form(post):
    for k in TEXT_KEYS:
        st.session_state[f"in_{k}"] = post.get(k, "")
    for k in CAT_KEYS:
        st.session_state[f"in_{k}"] = post.get(k) or "Unknown"
    for k in BIN_KEYS:
        st.session_state[f"in_{k}"] = bool(post.get(k, 0))


def on_example_change():
    choice = st.session_state.get("example_pick")
    examples = {e["name"]: e for e in load_examples()}
    if choice in examples:
        fill_form(examples[choice]["post"])
    elif choice == "Blank":
        fill_form({})
    st.session_state.pop("result", None)


def highlight(text, spans):
    out, last = [], 0
    for start, end, _ in spans:
        out.append(html.escape(text[last:start]))
        out.append(f"<mark>{html.escape(text[start:end])}</mark>")
        last = end
    out.append(html.escape(text[last:]))
    return "".join(out)


def gauge(p, low, high, threshold):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=round(p * 100, 1),
        number=dict(suffix="%", font=dict(size=44, color=INK)),
        gauge=dict(
            axis=dict(range=[0, 100], tickwidth=1, tickcolor=INK2, tickfont=dict(color=INK2)),
            bar=dict(color=INK, thickness=0.28),
            bgcolor="#fff", borderwidth=0,
            steps=[dict(range=[0, low * 100], color="#c9f0cf"),
                   dict(range=[low * 100, high * 100], color="#ffeab8"),
                   dict(range=[high * 100, 100], color="#f8c9c9")],
            threshold=dict(line=dict(color=CRIT, width=3), thickness=0.85, value=threshold * 100),
        )))
    fig.update_layout(height=238, margin=dict(l=34, r=34, t=16, b=4), paper_bgcolor=SURFACE,
                      font=dict(family="Inter, system-ui, sans-serif"))
    return fig


# ---------------------------------------------------------------------------
# Page 1 - Check a post
# ---------------------------------------------------------------------------
def page_check():
    jg = get_jobguard()
    hero("JobGuard · Check a post", "Is this job post a scam?",
         "Paste a job post. JobGuard builds the same four feature groups used in training (TF-IDF words, "
         "Word2Vec embeddings, red flags/entities/style, metadata), scores it with the soft-voting ensemble, "
         "and explains the warning signs.")
    if jg.is_fallback:
        st.warning("Part 3 model not found (`models/part3/Voting_soft.joblib`). Showing the TF-IDF + Logistic "
                   "Regression baseline instead. Run `git pull` to get the ensemble.")

    examples = load_examples()
    if "in_title" not in st.session_state:
        fill_form(examples[0]["post"] if examples else {})
        st.session_state["example_pick"] = examples[0]["name"] if examples else "Blank"
    st.pills("Try an example", [e["name"] for e in examples] + ["Blank"], key="example_pick",
             on_change=on_example_change)
    note = {e["name"]: e["note"] for e in examples}.get(st.session_state.get("example_pick"))
    if note:
        st.caption(note)

    cats = {name: sorted(set(map(str, c)) - {"Unknown"}) for name, c in
            zip(jg.f4_encoder.feature_names_in_, jg.f4_encoder.categories_)}

    left, right = st.columns([1.65, 1], gap="large")
    with left:
        st.text_input("Job title", key="in_title", placeholder="e.g. Data Entry Clerk – Work From Home")
        st.text_area("Company profile", key="in_company_profile", height=90,
                     placeholder="Who is the company? (Leave empty if the post doesn't say: that is itself a signal.)")
        st.text_area("Job description", key="in_description", height=180)
        c1, c2 = st.columns(2)
        c1.text_area("Requirements", key="in_requirements", height=110)
        c2.text_area("Benefits", key="in_benefits", height=110)
    with right:
        with st.container(key="details_card"):
            st.markdown("**Post details** <span class='jg-muted'>(metadata, feature group F4)</span>",
                        unsafe_allow_html=True)
            labels = {"employment_type": "Employment type", "required_experience": "Experience",
                      "required_education": "Education", "industry": "Industry", "function": "Function"}
            for k in CAT_KEYS:
                opts = ["Unknown"] + cats.get(k, [])
                if st.session_state.get(f"in_{k}") not in opts:
                    st.session_state[f"in_{k}"] = "Unknown"
                st.selectbox(labels[k], opts, key=f"in_{k}")
            t1, t2 = st.columns(2)
            t1.toggle("Company logo", key="in_has_company_logo")
            t2.toggle("Salary listed", key="in_has_salary")
            t1.toggle("Screening questions", key="in_has_questions")
            t2.toggle("Remote job", key="in_telecommuting")

    go_btn = st.button("Analyse post", type="primary", use_container_width=True, icon=":material/shield:")
    if go_btn:
        post = {k: st.session_state[f"in_{k}"] for k in TEXT_KEYS + CAT_KEYS}
        post.update({k: int(st.session_state[f"in_{k}"]) for k in BIN_KEYS})
        if not any(post[k].strip() for k in TEXT_KEYS):
            st.error("Paste at least a title or a description first.")
            return
        with st.spinner("Cleaning text, building features, scoring…"):
            st.session_state["result"] = jg.analyse(post)
            st.session_state["last_text"] = st.session_state["result"]["full_text"]
            st.session_state["last_post"] = post          # sent to the n8n AI judge if uncertain
            st.session_state.pop("judge", None)

    if "result" in st.session_state:
        show_result(st.session_state["result"], jg)


def show_result(r, jg):
    p, zone = r["p"], r["zone"]
    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
    look = {
        "FRAUD": (CRIT, "#fde8e8", "⚠ Likely fraud", "The ensemble is confident: auto-flagged, no LLM call needed."),
        "UNCERTAIN": (WARN, "#fff4d6", "? Uncertain", "Between the two cascade thresholds: in the full system this post goes to the LLM judge."),
        "REAL": (GOOD, "#e3f6e6", "✓ Looks legitimate", "The ensemble is confident: auto-cleared, no LLM call needed."),
    }
    color, tint, label, explain = look[zone]
    single = "fraud" if r["verdict"] == "FRAUD" else "real"

    c1, c2, c3 = st.columns([1.1, 1.2, 1.1], gap="medium")
    with c1:
        st.markdown(f"""<div class="jg-card"><h4>Verdict</h4>
            <span class="jg-verdict" style="background:{tint};color:{'#5c4300' if zone == 'UNCERTAIN' else color}">{label}</span>
            <p class="jg-muted" style="margin-top:12px">{explain}</p>
            <p class="jg-muted">Without the LLM (single cut-off {jg.threshold:.3f}): <b>{single}</b>.</p></div>""",
                    unsafe_allow_html=True)
    with c2:
        with st.container(key="gauge_card"):
            st.markdown("<h4 style='margin:0;font-size:.82rem;letter-spacing:.06em;text-transform:uppercase;"
                        f"color:{INK2}'>Fraud probability</h4>", unsafe_allow_html=True)
            st.plotly_chart(gauge(p, jg.low, jg.high, jg.threshold), use_container_width=True,
                            config={"displayModeBar": False})
    with c3:
        zones = [("REAL", GOOD, f"p < {jg.low:.3f}"), ("UNCERTAIN", WARN, "→ LLM judge"),
                 ("FRAUD", CRIT, f"p ≥ {jg.high:.3f}")]
        cells = "".join(f'<div class="{"on" if z == zone else ""}" style="{f"background:{c}" if z == zone else ""};'
                        f'{"color:#3b2b00" if z == zone == "UNCERTAIN" else ""}">{z}<br>'
                        f'<span style="font-weight:500">{t}</span></div>' for z, c, t in zones)
        n_flags = len(r["flags_found"])
        action = {"FRAUD": "Auto-flag", "UNCERTAIN": "Ask the LLM judge", "REAL": "Auto-clear"}[zone]
        st.markdown(f"""<div class="jg-card"><h4>Cascade decision</h4>
            <div class="jg-big" style="font-size:1.9rem">{action}</div><div class="jg-muted">{jg.model_name.split(' (')[0]}, p = {p:.3f}</div>
            <div class="jg-zone">{cells}</div>
            <p class="jg-muted" style="margin-top:12px">{n_flags} expert red flag{'s' if n_flags != 1 else ''} found in the text.</p></div>""",
                    unsafe_allow_html=True)

    if zone == "UNCERTAIN":
        ai_judge_card()

    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    tabs = st.tabs([":material/flag: Warning signs", ":material/ink_highlighter: Highlighted post",
                    ":material/badge: Entities & style", ":material/hub: Similar known scams"])
    with tabs[0]:
        warning_signs(r)
    with tabs[1]:
        if r["highlight_spans"]:
            st.caption("Phrases that match the expert red-flag rules (feature group F3) are highlighted.")
        else:
            st.caption("No red-flag phrase matched. The score comes from word use, embeddings and metadata.")
        st.markdown(f'<div class="jg-text">{highlight(r["full_text"], r["highlight_spans"])}</div>',
                    unsafe_allow_html=True)
    with tabs[2]:
        entities_and_style(r)
    with tabs[3]:
        similar_block(r["full_text"])


N8N_ENV = "JOBGUARD_N8N_WEBHOOK"  # production webhook of the n8n workflow "JobGuard - Check a post"


def ai_judge_card():
    """UNCERTAIN posts only: send the post to the n8n agentic judge and show its verdict."""
    import requests

    post = st.session_state.get("last_post")
    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    with st.container(key="judge_card"):
        st.markdown(f"<h4 style='margin:0;font-size:.82rem;letter-spacing:.06em;text-transform:uppercase;"
                    f"color:{INK2}'>AI judge (n8n)</h4>", unsafe_allow_html=True)
        st.caption("The ensemble is unsure, so this post can go to the RAG-grounded AI agent in n8n. "
                   "It checks the most similar known scams and the scam knowledge base, then decides.")
        url = st.text_input("n8n webhook URL (production)", value=os.environ.get(N8N_ENV, ""),
                            key="n8n_url", placeholder="https://<your-n8n>/webhook/jobguard-check")
        if st.button("Ask the AI judge", icon=":material/smart_toy:", key="ask_judge",
                     disabled=not (url.strip() and post)):
            with st.spinner("The agent is checking similar scams and the knowledge base…"):
                try:
                    resp = requests.post(url.strip(), json=post, timeout=120)
                    resp.raise_for_status()
                    data = resp.json()
                    st.session_state["judge"] = (data[0] if data else {}) if isinstance(data, list) else data
                except Exception as e:  # network, timeout, non-JSON answer
                    st.session_state["judge"] = {"error": str(e)}

        j = st.session_state.get("judge")
        if not j:
            if not url.strip():
                st.info(f"Paste the workflow's production webhook URL above, or set the `{N8N_ENV}` "
                        "environment variable before starting the app.")
            return
        if "error" in j:
            st.error(f"Could not reach the AI judge: {j['error']}. Check that the n8n workflow is published "
                     "and that the JobGuard API and its tunnel are running.")
            return

        if isinstance(j.get("output"), dict):  # agent fields may arrive nested under "output"
            j = {**j["output"], **{k: v for k, v in j.items() if k != "output"}}
        verdict = str(j.get("verdict", "?")).upper()
        color, tint = (CRIT, "#fde8e8") if verdict == "FRAUD" else (GOOD, "#e3f6e6")
        conf = j.get("confidence")
        conf_txt = f" · confidence {float(conf):.0%}" if isinstance(conf, (int, float)) else ""
        family = j.get("matched_family") or "none"
        by = "the ensemble" if j.get("decided_by") == "ensemble" else "the AI agent"
        st.markdown(f"""<span class="jg-verdict" style="background:{tint};color:{color}">
            {"⚠ Fraud" if verdict == "FRAUD" else "✓ Real"}</span>
            <span class="jg-muted">&nbsp;decided by {by}{conf_txt} · scam family: <b>{html.escape(str(family))}</b></span>""",
                    unsafe_allow_html=True)
        reasons = "".join(f"<li>{html.escape(str(x))}</li>" for x in j.get("reasons") or [])
        evidence = "".join(
            f"<li><b>{html.escape(str(e.get('source', '')))}</b>: {html.escape(str(e.get('detail', '')))}</li>"
            for e in (j.get("evidence") or []) if isinstance(e, dict))
        c1, c2 = st.columns(2, gap="large")
        c1.markdown(f"**Reasons**<ul>{reasons or '<li>none given</li>'}</ul>", unsafe_allow_html=True)
        c2.markdown(f"**Evidence** <span class='jg-muted'>(post · similar_scams · scam_knowledge)</span>"
                    f"<ul>{evidence or '<li>none given</li>'}</ul>", unsafe_allow_html=True)


def warning_signs(r):
    from jobguard_core import FLAG_INFO
    f3 = r["f3"]
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown("##### Text red flags")
        if not r["flags_found"]:
            st.markdown('<div class="jg-flag good"><b>No expert red flag matched</b>'
                        '<div class="stat">None of the 8 regex rules from public scam advice fired.</div></div>',
                        unsafe_allow_html=True)
        for k in r["flags_found"]:
            name, why, fake, real = FLAG_INFO[k]
            kind = "warn" if real >= fake else ""
            stat = f"In training data: {fake:.1%} of fake vs {real:.1%} of real posts."
            st.markdown(f'<div class="jg-flag {kind}"><b>{name}</b><div>{why}</div><div class="stat">{stat}</div></div>',
                        unsafe_allow_html=True)
        if f3["ner_no_gpe"]:
            st.markdown('<div class="jg-flag"><b>No place mentioned</b><div>No city, state or country found by NER.</div>'
                        '<div class="stat">54% of fake vs 18% of real training posts.</div></div>', unsafe_allow_html=True)
        if f3["cnt_email"]:
            st.markdown(f'<div class="jg-flag warn"><b>Contact email in the text ({f3["cnt_email"]})</b>'
                        '<div>Scams more often ask you to email someone directly.</div>'
                        '<div class="stat">Average 0.25 per fake vs 0.07 per real post.</div></div>', unsafe_allow_html=True)
    with b:
        st.markdown("##### Metadata signals")
        for name, why, kind in r["meta_signals"]:
            st.markdown(f'<div class="jg-flag {"" if kind == "bad" else kind}"><b>{name}</b><div class="stat">{why}</div></div>',
                        unsafe_allow_html=True)
        st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
        st.markdown('<div class="jg-tip"><b>Safety advice.</b> Never pay to get a job, never send ID or bank details '
                    'before a verified interview, and check the company on its own website, not via a link in the post.</div>',
                    unsafe_allow_html=True)


def entities_and_style(r):
    a, b = st.columns([1, 1.1], gap="large")
    with a:
        st.markdown("##### Named entities (spaCy)")
        names = {"ORG": "Organisations", "GPE": "Places", "MONEY": "Money", "PERSON": "People"}
        for lab, title in names.items():
            found = list(dict.fromkeys(t for t, l in r["entities"] if l == lab))[:12]
            chips = "".join(f'<span class="jg-chip">{html.escape(t)}</span>' for t in found) or \
                '<span class="jg-muted">none found</span>'
            st.markdown(f"**{title}**<br>{chips}", unsafe_allow_html=True)
    with b:
        st.markdown("##### Writing style vs training averages")
        f3 = r["f3"]
        rows = [("Exclamation marks", f3["sty_exclamations"], 0.52, 0.66, "{:.0f}", "{:.2f}"),
                ("Capital letters (share)", f3["sty_caps_share"], 0.062, 0.047, "{:.1%}", "{:.1%}"),
                ("ALL-CAPS words", f3["sty_allcaps_words"], 8.4, 7.3, "{:.0f}", "{:.1f}"),
                ("Average word length", f3["sty_avg_word_len"], 5.38, 5.32, "{:.2f}", "{:.2f}"),
                ("Words", f3["sty_n_words"], 313, 410, "{:.0f}", "{:.0f}")]
        df = pd.DataFrame([{"Feature": n, "This post": f1.format(v), "Avg fake": f2.format(fk),
                            "Avg real": f2.format(rl)} for n, v, fk, rl, f1, f2 in rows])
        st.dataframe(df, hide_index=True, use_container_width=True)
        st.caption("Style is the weakest signal against AI-written scams: LLM rewriting cut \"!\" in fake posts "
                   "from 0.55 to 0.22 and capitals from 6.3% to 4.0%, so rewritten scams look calmer than real posts.")


def similar_block(text, k=5):
    if not text or not text.strip():
        st.info("Analyse a post first, or paste text on the Similar scams page.")
        return
    try:
        hits = get_search().find(text, k=k)
    except Exception as e:  # index files missing etc.
        st.error(f"Similarity search unavailable: {e}")
        return
    st.caption("Cosine similarity on TF-IDF against the 599 known scams in the training set "
               "(one result per template). Above 0.8 means a near-copy of a known scam.")
    for _, h in hits.iterrows():
        fam = h.get("family")
        fam_name = FAMILY_NAMES.get(int(fam), f"family {fam}") if pd.notna(fam) else "-"
        sim = float(h["similarity"])
        tag = " · <b style='color:#dc3c3d'>near-copy</b>" if sim >= 0.8 else ""
        st.markdown(f"""<div class="jg-scam"><div class="t">{html.escape(str(h['title']).strip())}</div>
            <div class="jg-muted">Similarity <b>{sim:.2f}</b>{tag} · Scam family: {fam_name} · Industry: {html.escape(str(h.get('industry') or 'Unknown'))}</div>
            <div class="jg-bar"><div style="width:{max(sim, 0) * 100:.0f}%"></div></div>
            <div class="jg-muted" style="font-size:.85rem">{html.escape(str(h['snippet']))}…</div></div>""",
                    unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Page 2 - Similar scams
# ---------------------------------------------------------------------------
def page_similar():
    hero("JobGuard · Similar scams", "Which known scams does this look like?",
         "Part 2 similarity search: the post is cleaned with the shared clean_text(), turned into TF-IDF, and "
         "compared with every fake post in the training set. Scam templates are reused a lot, so a near-copy "
         "is strong evidence.")
    text = st.text_area("Job post text", value=st.session_state.get("last_text", ""), height=200,
                        placeholder="Paste any job post, or analyse one on the Check a post page first.")
    k = st.slider("How many results", 3, 10, 5)
    if st.button("Find similar scams", type="primary", icon=":material/search:") or text:
        similar_block(text, k)


# ---------------------------------------------------------------------------
# Page 3 - Model lab
# ---------------------------------------------------------------------------
FEATURE_NAMES = {"ALL": "All groups", "F1": "F1 TF-IDF", "F2": "F2 embeddings", "F3": "F3 flags/NER/style",
                 "F4": "F4 metadata"}


def page_lab():
    hero("JobGuard · Model lab", "Every model × every feature set",
         "Part 3 follows the course order: SVMs, decision trees, bagging/pasting, Random Forest and Extra-Trees, "
         "AdaBoost and gradient boosting, then voting. Thresholds were tuned on validation only; the test set "
         "was opened once at the end.")
    summ = read_csv("final_summary.csv")
    if summ is None:
        st.error("reports/final_summary.csv not found. Run `git pull`.")
        return
    best = summ[(summ.model == "Voting-soft") & (summ.features == "ALL")].iloc[0]
    base = summ[(summ.model == "LogReg-baseline")].iloc[0]
    m = st.columns(4)
    m[0].metric("Test fraud F1", f"{best.test_f1_tuned:.3f}", f"{best.test_f1_tuned - base.test_f1_tuned:+.3f} vs LR baseline")
    m[1].metric("Test recall", f"{best.test_recall_tuned:.3f}")
    m[2].metric("Test precision", f"{best.test_precision_tuned:.3f}")
    m[3].metric("Test PR-AUC", f"{best.test_pr_auc:.3f}")
    st.caption("Final model: soft voting over calibrated LinearSVC (ALL), Extra-Trees (ALL), GBRT (TF-IDF) and "
               "SVC-RBF (skip-gram). Accuracy is not shown: predicting \"real\" for everything already gives ~95%.")

    st.markdown("#### Compare models")
    f1, f2 = st.columns([1.7, 1])
    feat = f1.segmented_control("Feature set", list(FEATURE_NAMES), default="ALL",
                                format_func=lambda x: FEATURE_NAMES[x], key="lab_feat") or "ALL"
    metric = f2.segmented_control("Metric", ["test_f1_tuned", "test_pr_auc", "val_f1_tuned"], default="test_f1_tuned",
                                  format_func={"test_f1_tuned": "Test F1", "test_pr_auc": "Test PR-AUC",
                                               "val_f1_tuned": "Validation F1"}.get, key="lab_metric") or "test_f1_tuned"
    sub = summ[summ.features == feat].sort_values(metric)
    if not sub.empty:
        colors = [BLUE if mdl == "Voting-soft" else GREY for mdl in sub.model]
        fig = go.Figure(go.Bar(x=sub[metric], y=sub.model, orientation="h", marker=dict(color=colors, cornerradius=4),
                               text=[f"{v:.3f}" for v in sub[metric]], textposition="outside",
                               textfont=dict(color=INK2),
                               hovertemplate="<b>%{y}</b><br>%{x:.3f}<extra></extra>"))
        fig.update_xaxes(range=[0, 1.08], title=None)
        st.plotly_chart(style_fig(fig, max(260, 34 * len(sub) + 60)), use_container_width=True,
                        config={"displayModeBar": False})

    st.markdown("#### Full results table")
    cols = {"model": "Model", "features": "Features", "val_f1_tuned": "Val F1", "val_pr_auc": "Val PR-AUC",
            "test_f1_tuned": "Test F1", "test_recall_tuned": "Test recall", "test_precision_tuned": "Test precision",
            "test_pr_auc": "Test PR-AUC"}
    show = summ[list(cols)].rename(columns=cols).sort_values("Test F1", ascending=False)
    st.dataframe(show, hide_index=True, use_container_width=True, height=360,
                 column_config={c: st.column_config.NumberColumn(format="%.3f") for c in list(cols.values())[2:]})

    st.markdown("#### Inside the models")
    tabs = st.tabs(["Confusion matrix", "Decision tree", "Feature importance", "Bagging: OOB vs validation",
                    "Grid search"])
    with tabs[0]:
        c1, c2 = st.columns(2)
        with c1:
            show_img("08_cm_test_voting_soft.png", "Test set (threshold chosen on validation).")
        with c2:
            show_img("09_cm_rewritten_voting_soft.png", "EMSCAD-LLM rewritten posts: more scams slip through.")
    with tabs[1]:
        show_img("05_tree_top.png", "Top of the regularised decision tree: the readable white-box model.")
    with tabs[2]:
        c1, c2 = st.columns(2)
        with c1:
            show_img("06_rf_importance_top20.png", "Random Forest: top 20 features.")
        with c2:
            show_img("11_group_permutation_importance.png",
                     "Shuffling one feature group at a time: the ensemble relies mostly on TF-IDF words.")
    with tabs[3]:
        oob = read_csv("oob_vs_val.csv")
        if oob is not None:
            st.dataframe(oob, hide_index=True, use_container_width=True)
            st.caption("Out-of-bag F1 is close to validation F1, so OOB is a free, honest estimate.")
    with tabs[4]:
        grid = read_csv("grid_search.csv")
        if grid is not None:
            pick = st.selectbox("Model", sorted(grid.model.unique()))
            st.dataframe(grid[grid.model == pick].sort_values("val_f1", ascending=False), hide_index=True,
                         use_container_width=True)


def show_img(name, caption, width=None):
    path = FIG / name
    if path.exists():
        if width:
            st.image(str(path), caption=caption, width=width)
        else:
            st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.info(f"{name} not found in reports/figures.")


# ---------------------------------------------------------------------------
# Page 4 - Robustness
# ---------------------------------------------------------------------------
def page_robust():
    hero("JobGuard · Robustness", "What happens when an LLM rewrites the scam?",
         "EMSCAD-LLM: the same 256 test posts (128 fake, 128 real), rewritten by 4 LLMs with 2 prompts. Real posts "
         "were rewritten too, so \"polished AI style\" cannot give the answer away. Only the text changes; labels "
         "and metadata stay the same.")
    summ = read_csv("final_summary.csv")
    if summ is None:
        st.error("reports/final_summary.csv not found. Run `git pull`.")
        return
    v = summ[(summ.model == "Voting-soft") & (summ.features == "ALL")].iloc[0]
    m = st.columns(4)
    m[0].metric("Fraud F1", f"{v.rw_f1:.3f}", f"{v.delta_f1:+.3f} after rewriting")
    m[1].metric("Recall (fakes caught)", f"{v.rw_recall:.3f}", f"{v.delta_recall:+.3f}")
    m[2].metric("PR-AUC", f"{v.rw_pr_auc:.3f}", f"{v.delta_pr_auc:+.3f}")
    m[3].metric("Original-post F1", f"{v.orig_f1:.3f}")
    st.markdown('<div class="jg-tip"><b>Key finding (RQ1).</b> Rewritten scams are still <i>ranked</i> high '
                '(PR-AUC barely moves), but their scores slip under the cut-off, so recall drops. Precision stays '
                'around 0.99: rewriting makes the detector miss scams, not raise false alarms.</div>',
                unsafe_allow_html=True)

    st.markdown("#### RQ1: F1 before and after rewriting (all feature groups)")
    allf = summ[summ.features == "ALL"].sort_values("rw_f1")
    fig = go.Figure()
    for _, row in allf.iterrows():
        fig.add_trace(go.Scatter(x=[row.rw_f1, row.orig_f1], y=[row.model, row.model], mode="lines",
                                 line=dict(color=GRID, width=2), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=allf.orig_f1, y=allf.model, mode="markers", name="Original posts",
                             marker=dict(color=BLUE, size=12, line=dict(color="#fff", width=2)),
                             hovertemplate="<b>%{y}</b><br>Original F1 %{x:.3f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=allf.rw_f1, y=allf.model, mode="markers", name="LLM-rewritten posts",
                             marker=dict(color=ORANGE, size=12, line=dict(color="#fff", width=2)),
                             customdata=allf.delta_f1,
                             hovertemplate="<b>%{y}</b><br>Rewritten F1 %{x:.3f}<br>Drop %{customdata:+.3f}<extra></extra>"))
    fig.update_xaxes(title="Fraud F1")
    st.plotly_chart(style_fig(fig, max(300, 36 * len(allf) + 80)), use_container_width=True,
                    config={"displayModeBar": False})

    st.markdown("#### RQ2: which feature groups survive rewriting?")
    models = sorted(summ.model.unique())
    AVG = "Average over all models"
    pick = st.selectbox("Model", [AVG] + models)
    if pick == AVG:
        g = summ.groupby("features").delta_f1.agg(["mean", "min", "max", "count"]).reset_index()
        g = g.rename(columns={"mean": "delta_f1"})
    else:
        g = summ[summ.model == pick][["features", "delta_f1"]].copy()
    g["name"] = g.features.map(FEATURE_NAMES).fillna(g.features)
    g = g.sort_values("delta_f1")
    bar = dict(x=g.delta_f1, y=g.name, orientation="h", marker=dict(color=ORANGE, cornerradius=4),
               text=[f"{d:+.3f}" for d in g.delta_f1], textposition="outside", textfont=dict(color=INK2))
    if pick == AVG:
        bar["error_x"] = dict(type="data", symmetric=False, array=g["max"] - g.delta_f1,
                              arrayminus=g.delta_f1 - g["min"], color=INK2, thickness=1.5, width=5)
        bar["customdata"] = g[["min", "max", "count"]].to_numpy()
        bar["hovertemplate"] = ("<b>%{y}</b><br>Mean F1 change %{x:+.3f}<br>Range %{customdata[0]:+.3f} to "
                                "%{customdata[1]:+.3f}<br>%{customdata[2]} models<extra></extra>")
        bar["textposition"] = "none"
    else:
        bar["hovertemplate"] = "<b>%{y}</b><br>F1 change %{x:+.3f}<extra></extra>"
    fig2 = go.Figure(go.Bar(**bar))
    lo = min((g["min"].min() if pick == AVG else g.delta_f1.min()) * 1.2, -0.05)
    fig2.update_xaxes(title="Change in fraud F1 (rewritten − original)", range=[lo, 0.05])
    st.plotly_chart(style_fig(fig2, 70 + 52 * len(g)), use_container_width=True, config={"displayModeBar": False})
    if pick == AVG:
        st.caption("Bar = mean change across models; whisker = best and worst model. Hover for numbers.")
    st.caption("F4 metadata does not drop because rewriting never touches metadata: it is robust by design, not "
               "by merit. Style columns inside F3 break the most, since LLMs remove \"!\" and capitals.")

    st.markdown("#### Per rewriting LLM and prompt")
    br = read_csv("final_llm_breakdown.csv")
    if br is not None:
        c1, c2 = st.columns(2)
        bm = c1.selectbox("Model ", sorted(br.model.unique()),
                          index=sorted(br.model.unique()).index("Voting-soft") if "Voting-soft" in set(br.model) else 0)
        bf = c2.selectbox("Feature set", sorted(br[br.model == bm].features.unique()))
        t = br[(br.model == bm) & (br.features == bf)][["by", "group", "n_rewritten", "orig_f1", "rw_f1", "delta_f1",
                                                          "orig_recall", "rw_recall"]]
        t = t.rename(columns={"by": "Split by", "group": "Group", "n_rewritten": "Posts", "orig_f1": "Original F1",
                              "rw_f1": "Rewritten F1", "delta_f1": "F1 change", "orig_recall": "Original recall",
                              "rw_recall": "Rewritten recall"})
        st.dataframe(t, hide_index=True, use_container_width=True,
                     column_config={c: st.column_config.NumberColumn(format="%.3f") for c in
                                    ["Original F1", "Rewritten F1", "F1 change", "Original recall", "Rewritten recall"]})

    st.markdown("#### RQ3: the confidence cascade")
    op = read_csv("cascade/operating_point.csv")
    c1, c2 = st.columns([1.25, 1], gap="large")
    with c1:
        if op is not None:
            names = {"val": "Validation", "test": "Test", "llm_original_subset": "EMSCAD-LLM original",
                     "llm_rewritten": "EMSCAD-LLM rewritten"}
            t = op[["split", "share_llm", "f1_ensemble_alone", "f1_cascade_upper_bound"]].copy()
            t["split"] = t.split.map(names).fillna(t.split)
            t = t.rename(columns={"split": "Split", "share_llm": "To LLM", "f1_ensemble_alone": "Ensemble F1",
                                  "f1_cascade_upper_bound": "Upper-bound F1"})
            st.dataframe(t, hide_index=True, use_container_width=True,
                         column_config={"Split": st.column_config.TextColumn(width="medium"),
                                        "To LLM": st.column_config.NumberColumn(format="percent", width="small"),
                                        "Ensemble F1": st.column_config.NumberColumn(format="%.3f", width="small"),
                                        "Upper-bound F1": st.column_config.NumberColumn(format="%.3f", width="small")})
        st.markdown('<div class="jg-tip">Posts with p below the low threshold are auto-cleared and posts above the high '
                    'one are auto-flagged. Only the band in between goes to the LLM, and the cascade sends <b>more</b> posts '
                    'there exactly where rewriting hurts. <b>Upper bound</b> = if the LLM judge were always right; the '
                    'real judge is future work.</div>', unsafe_allow_html=True)
    with c2:
        show_img("12_cascade_f1_vs_llm_share.png", "Validation: fraud F1 against the share of posts sent to the LLM.")


# ---------------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------------
st.logo(str(ROOT / "app" / "logo.svg"), icon_image=str(ROOT / "app" / "logo_icon.svg"), size="large")

nav = st.navigation([
    st.Page(page_check, title="Check a post", icon=":material/fact_check:", default=True, url_path="check"),
    st.Page(page_similar, title="Similar scams", icon=":material/hub:", url_path="similar"),
    st.Page(page_lab, title="Model lab", icon=":material/science:", url_path="lab"),
    st.Page(page_robust, title="Robustness", icon=":material/shield:", url_path="robustness"),
])

with st.sidebar:
    st.markdown("---")
    st.markdown("<div class='jg-sidefoot'><b>AI-era job-scam detector</b><br>"
                "Data: EMSCAD (17,880 posts) + EMSCAD-LLM (506 rewrites)<br>"
                "Model: soft-voting ensemble, 20,259 features<br>"
                "NLP · AI Applications · Mansoura University<br>"
                "Team: Ziad · Yasmeen · Menna</div>", unsafe_allow_html=True)

nav.run()
