<div align="center">

# 🛡️ JobGuard

### Detecting AI-era job scams with NLP

**Do fake-job detectors still work when a scam is rewritten by ChatGPT-style models?**<br>
JobGuard builds a classical NLP detector, stress-tests it on LLM-rewritten scams, and explains every verdict in a Streamlit app.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7.2-F7931E?logo=scikitlearn&logoColor=white)
![spaCy](https://img.shields.io/badge/spaCy-3.8-09A3D5?logo=spacy&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK-tokenisation-154F5B)
![gensim](https://img.shields.io/badge/gensim-Word2Vec-5C9C45)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)

[Key results](#-key-results) · [Demo](#-demo) · [How it works](#-how-it-works) · [Agentic judge](#-agentic-judge-n8n) · [Quick start](#-quick-start) · [Reproduce](#-reproduce-from-scratch) · [Report](#-report)

</div>

<p align="center">
  <img src="docs/images/hero.png" alt="The same scam scores 98% in its original form and 26.5% after an LLM rewrites it" width="900">
</p>

<p align="center"><sub>The same scam, before and after an LLM polishes it. The facts are identical; the fraud probability falls from 98% to 26.5%.</sub></p>

---

## ✨ Highlights

- **A new robustness benchmark, EMSCAD-LLM.** 256 test posts (128 scams, 128 real) rewritten by **4 LLMs** (gpt-4o-mini, gemini-3.1-flash-lite, qwen3.5-27b, gpt-oss-120b) with **2 prompts**: 506 quality-checked rewrites. Real posts are rewritten too, so "AI style" cannot give the answer away.
- **A full classical NLP pipeline:** one shared cleaning function, then **four separate feature groups**: TF-IDF, Word2Vec/GloVe embeddings, expert red flags + spaCy NER + style, and metadata. 20,259 features per post.
- **14 classical models compared**: SVMs, decision trees, bagging, Random Forest, Extra-Trees, AdaBoost, gradient boosting and voting. Tuned on validation only; test opened once.
- **A confidence cascade** that sends only uncertain posts to an LLM judge, built for the cases where rewriting hurts most.
- **An explainable app**: risk gauge, cascade decision, highlighted red-flag phrases, named entities, writing style and the most similar known scams.

## 📊 Key results

| Soft-voting ensemble | Original posts | Same posts, LLM-rewritten | Change |
|---|:---:|:---:|:---:|
| Fraud F1 | **0.916** | **0.819** | −0.097 |
| Recall (scams caught) | 0.852 | 0.698 | −0.153 |
| Precision | ~0.99 | ~0.99 | ≈ 0 |
| PR-AUC | 0.986 | 0.976 | −0.010 |

On the full EMSCAD test set the ensemble reaches **fraud F1 0.883**, beating the TF-IDF + Logistic Regression baseline (0.856).

| Research question | Finding |
|---|---|
| **RQ1** How much do detectors drop on rewritten scams? | Every model drops. Rewritten scams are still *ranked* high, but their scores slip under the cut-off, so they are **missed**; false alarms do not rise. The ensemble drops least (−0.10 F1 vs −0.25 for Extra-Trees). |
| **RQ2** Which features survive? | **Style breaks** ("!" per scam 0.55 → 0.22, capitals 6.3% → 4.0%). **Content survives**: money bait, red flags, missing company or place. Words and embeddings lose part of their signal. Metadata is unchanged by design. |
| **RQ3** Can a cascade help? | It calls the LLM on only **9.5%** of test posts but **30.4%** of rewritten ones, exactly where rewriting hurts. 62 of the 76 missed rewritten scams fall in the uncertain band. Upper bound with a perfect judge: F1 0.819 → **0.971**. |
| **RQ4** Do expert scam signs hold? | "Earn money" is the strongest sign (24% of scams vs 3.5% of real posts). But "urgent" and ID/bank requests are **more common in real posts** in this data. |

## 🎬 Demo

<p align="center">
  <img src="docs/images/app_overview.png" alt="JobGuard app: check a post" width="900">
</p>

<details>
<summary><b>More screenshots</b> (red-flag highlighting, similar scams, robustness page)</summary>
<br>

**Red-flag phrases highlighted in an LLM-rewritten scam**
<img src="docs/images/highlighted.png" alt="Highlighted red flags" width="900">

**The most similar known scams from the training set**
<img src="docs/images/similar.png" alt="Similar known scams" width="900">

**Robustness page: F1 before and after rewriting, for every model**
<img src="docs/images/robustness.png" alt="Robustness page" width="900">

</details>

## 🧠 How it works

<p align="center">
  <img src="docs/images/pipeline.png" alt="JobGuard pipeline" width="760">
</p>

| Stage | What happens |
|---|---|
| **Cleaning** (`src/text_prep.py`) | HTML unescape · split words glued by the scrape (`teamWe` → `team We`) · count, then replace URLs, emails, phones and money with tokens · NLTK tokenisation · spaCy lemmatisation · stopwords removed, but **negations kept** ("no experience needed") |
| **F1 TF-IDF** | Unigrams + bigrams, `min_df=3`, sublinear TF, 20,000 terms, fitted on train only |
| **F2 Embeddings** | Word2Vec (CBOW and skip-gram, trained on train, reproducible) and pretrained GloVe; one averaged vector per post |
| **F3 Red flags, NER, style** | 8 regex rules from public scam advice · spaCy ORG / GPE / MONEY / PERSON counts · capitals, "!", length |
| **F4 Metadata** | Logo, screening questions, salary, empty fields, one-hot job categories |
| **Model** | Soft voting over calibrated LinearSVC, Extra-Trees, gradient boosting and RBF SVM |
| **Cascade** | p < 0.032 → auto-clear · p ≥ 0.481 → auto-flag · in between → LLM judge |

## 🤖 Agentic judge (n8n)

The cascade's middle band is judged by an AI agent in n8n. The ensemble answers confident posts at once; only uncertain posts (9.5% of test posts, 30.4% of rewritten ones) reach the LLM.

<p align="center">
  <img src="docs/images/n8n_workflow.png" alt="n8n workflow: webhook, JobGuard API, cascade switch, AI agent with two retrieval tools" width="900">
</p>

| Step | Node | What happens |
|---|---|---|
| 1 | Webhook | Receives one job post as JSON |
| 2 | HTTP Request → `POST /analyse` | The JobGuard API (`api/main.py`) builds the 20,259 features and returns `p`, the cascade zone, red flags and metadata signals |
| 3 | Switch | `REAL` (p < 0.032) and `FRAUD` (p ≥ 0.481) are answered at once, with no LLM call |
| 4 | AI Agent (`openai/gpt-oss-120b` on Groq, temperature 0) | Uncertain posts only: the agent decides which tools to call, then returns a JSON verdict |
| 5 | Tool `similar_scams` → `POST /similar` | Retrieves the 5 most similar known scams (TF-IDF over the 599 training scams) with their scam family |
| 6 | Tool `scam_knowledge` → Supabase vector store | Searches our knowledge base (`n8n/knowledge_base.json`: 8 scam families, 8 red flags with their EMSCAD caveats, FTC and FBI IC3 guidance, and 2 "looks odd but usually real" patterns) and returns the 4 closest entries, using Gemini `gemini-embedding-001` embeddings |
| 7 | Respond to Webhook | `decided_by`, `verdict`, `confidence`, `matched_family`, `reasons`, `evidence`, `p`, `zone` |

**Example.** The LLM-polished scam from the top of this page (p = 0.253, uncertain) comes back as **FRAUD**, family *Work-from-home typing / data entry*, with evidence citing the known scam *"Home Based Payroll Typist/Data Entry Clerks"*, the template it was rewritten from.

<details>
<summary><b>Agent verdict and retrieved scams</b></summary>
<br>
<img src="docs/images/n8n_agent_verdict.png" alt="Agent verdict" width="900">
<img src="docs/images/n8n_similar_scams.png" alt="Similar known scams returned to the agent" width="900">
</details>

**Run it**

```bash
pip install -r requirements.txt -r api/requirements_api.txt
python -m uvicorn api.main:app --port 8000        # API, test page at http://localhost:8000/docs
cloudflared tunnel --url http://localhost:8000     # only when n8n runs in the cloud
```

The knowledge base is loaded once: run `n8n/supabase_setup.sql` in the Supabase SQL editor (table `scam_knowledge`, search function `match_scam_knowledge`, `vector(3072)`), then import `n8n/wf1_load_knowledge_base.json`, add the same Supabase and Gemini credentials, and run it (22 rows). Running it again adds duplicates; empty the table first with `truncate scam_knowledge;`.

In n8n: **Import from file** → `n8n/wf2_check_a_post.json` → put your API address (`http://localhost:8000` or the tunnel URL) in the **HTTP Request** and **similar_scams** nodes → add a Groq credential to **Groq Chat Model** → add a Supabase credential to **scam_knowledge** and a Google Gemini credential to its **Embeddings Google Gemini** node → send a post to the webhook (`POST …/webhook/jobguard-check`).

> **Note.** The judge model shares its family with one of the four rewriting models (gpt-oss-120b wrote 100 of the 506 rewrites), so a judge evaluation on EMSCAD-LLM should report the other three models' rewrites separately.

## 🚀 Quick start

```bash
git clone https://github.com/ziadasaad1/jobguard.git
cd jobguard
pip install -r requirements.txt -r app/requirements_app.txt
streamlit run app/streamlit_app.py
```

Open the app, click an example, and press **Analyse post**. The first start loads the models (about 20 seconds).

| Page | What it shows |
|---|---|
| **Check a post** | Fraud probability, cascade decision, warning signs with their EMSCAD frequencies, highlighted phrases, entities, style, similar scams |
| **Similar scams** | The 5 closest known scams (TF-IDF cosine similarity) |
| **Model lab** | Every model × feature set, confusion matrices, decision tree, feature importance, grid search |
| **Robustness** | Original vs rewritten F1, F1 change per feature group, per rewriting LLM and prompt, cascade table |

> **Note:** use the saved models and features as they are, and keep `scikit-learn==1.7.2` so they load. Re-running `text_prep.py` or `features.py` on another computer can produce slightly different TF-IDF columns.

## 📁 Repository structure

```
jobguard/
├── app/                  Streamlit app
│   ├── streamlit_app.py    the 4 pages
│   ├── jobguard_core.py    one raw post → 20,259 features → verdict (reusable, no UI code)
│   └── examples.json       demo posts
├── src/                  every pipeline step (data → NLP → models → cascade)
├── data/
│   ├── processed/          train / val / test splits (seed 42, stratified 70/15/15)
│   ├── emscad_llm/         LLM rewrites + original/rewritten test subsets
│   ├── interim/            cleaned text
│   └── features/           F1–F4 for every split
├── models/               vectorizer, Word2Vec, encoder, baseline, part3/ ensemble + thresholds
├── api/                  FastAPI wrapper for n8n: /analyse, /similar
├── n8n/                  exported n8n workflows (agentic judge)
├── reports/              results (.md, .csv), figures/, cascade/, course report (PDF)
├── notebooks/            exploratory analysis
└── docs/images/          README screenshots
```

## 🔁 Reproduce from scratch

Every split, vectorizer and model uses seed 42 and is tuned on validation only. The test set and EMSCAD-LLM are used once, in `final_eval.py`.

<details>
<summary><b>Step-by-step commands</b></summary>
<br>

**Part 1: Data**
1. Download `fake_job_postings.csv` from [Kaggle](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction) into `data/raw/`.
2. `python src/prepare_data.py`: clean splits, 281 duplicates removed.
3. `python src/rewrite.py`: LLM rewrites (API keys in a local `.env`, never committed; rerun to continue).
4. `python src/build_emscad_llm.py`: EMSCAD-LLM test files.
5. `python src/review_rewrites.py --sample 50`: side-by-side quality check.

**Part 2: NLP**

6. `python src/text_prep.py`, then `python src/features.py`: cleaned text and F1–F4.
7. `python src/baseline_lr.py`: TF-IDF + Logistic Regression baseline.
8. `python src/scam_families.py`: KMeans scam families.
9. `python src/similarity.py`: known-scam index.

**Part 3: Models**

10. `python src/train_svm.py`, `train_trees.py`, `train_forests.py`, `train_boosting.py`, `train_voting.py`
11. `python src/final_eval.py`: the one final evaluation.
12. `python src/cascade_sweep.py`: cascade thresholds.

</details>

## 📄 Report

The full NLP course report (method, code, results and discussion) is in [`reports/JobGuard NLP course report done.pdf`](reports/JobGuard%20NLP%20course%20report%20done.pdf).

## ⚠️ Limitations

- EMSCAD dates from 2012–2014 and is English only; modern scams (reshipping, crypto, chat-app recruiting) are rare in it.
- EMSCAD-LLM polishes existing scams; it does not contain scams written from scratch by an LLM.
- Metadata is robust by design, because rewriting never changes it.
- 48.1% of validation scams are near-copies of a training scam (reused templates), which makes in-distribution scores optimistic.
- The cascade F1 is an upper bound until the LLM judge is evaluated.

**Ethics:** the rewrite prompts only polish existing posts and never invent new scams. Data and prompts are for research and education only.

## 👥 Team

| Member | Part |
|---|---|
| **Ziad Asaad Abd El-Fatah Hassan** | Part 1: data, EMSCAD-LLM rewriting pipeline |
| **Yasmeen Mohamed Ahdy Elakkad** | Part 2: NLP pipeline and features |
| **Menna Ahmed Mohamed Ahmed** | Part 3: machine learning and robustness evaluation |
| All | Part 4: cascade and Streamlit app |

Supervised by **Dr. Eman El-Gendy** and **Eng. Dalia Tarek**.<br>
Artificial Intelligence Engineering Program · Faculty of Engineering · Mansoura University · NLP and AI Applications courses, 2026.

## 🙏 Acknowledgements

The original data is the **Employment Scam Aegean Dataset (EMSCAD)** by the Laboratory of Information & Communication Systems Security, University of the Aegean, distributed on [Kaggle](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction).
