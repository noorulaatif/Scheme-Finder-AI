# 🏛️ Scheme Finder AI — India + Tamil Nadu Government Schemes Expert

A **Retrieval-Augmented Generation (RAG)** chat app built with **Streamlit**, **Google Gemini**, **ChromaDB** and **PyMuPDF** (the "AI Government Scheme Finder — Chat With Your Documents" project, upgraded to the Scheme Finder AI rules).

**live demo**: https://scheme-finder-ai-0.streamlit.app/

Scheme Finder AI answers **only from ONE PDF file: `ALL_SCHEMES_FINAL.pdf`** (21 pages, 91 chunks, 80 schemes: 60 Central Government + 20 Tamil Nadu Government, Tamil + English). It replies in **full Tanglish** or **full English** without mixing, suggests the **best 3 schemes** after a short 3-question profile check, and shows the exact source pages. If the answer is not in the PDF, it replies exactly:

> **Indha thagaval document la illa**

---

## 📚 Table of Contents

1. [Scheme Finder AI Rules](#-scheme-finder-ai-rules)
2. [Features](#-features)
3. [Project Architecture](#-project-architecture)
4. [Objective Mapping Table](#-objective-mapping-table)
5. [Anti-Hallucination Guardrails](#-anti-hallucination-guardrails)
6. [Project Structure](#-project-structure)
7. [Quick Start (Local)](#-quick-start-local)
8. [Deploy on Streamlit Community Cloud](#-deploy-on-streamlit-community-cloud)
9. [Configuration & Pricing](#-configuration--pricing)
10. [How to Use the App](#-how-to-use-the-app)
11. [Real PDF vs Demo Fixture](#-real-pdf-vs-demo-fixture)
12. [Testing](#-testing)
13. [Troubleshooting](#-troubleshooting)
14. [Limitations & Honest Notes](#-limitations--honest-notes)
15. [5 Viva Questions](#-5-viva-questions)
16. [More Docs](#-more-docs)

---

## 🤖 Scheme Finder AI Rules

| # | Rule | How the app implements it |
|---|---|---|
| 1 | **Only ONE PDF: `ALL_SCHEMES_FINAL.pdf`** with 80 schemes (60 Central + 20 Tamil Nadu, Tamil + English). No outside knowledge. | Single-PDF lock: the app uses `data/ALL_SCHEMES_FINAL.pdf` automatically; an upload is accepted only if its filename is `ALL_SCHEMES_FINAL.pdf` (case-insensitive). Any other PDF is rejected. The prompt states the single source and forbids outside facts. |
| 2 | Not in the file → say **`Indha thagaval document la illa`**. Never invent amount, date or website. | Prompt + JSON schema + server-side enforcement: `found=false` or the fallback phrase always yields the exact sentence and hides the scheme output. Scheme-name grounding drops names not present in retrieved text. |
| 3 | **Language:** Tanglish/Tamil input → full **Tanglish**; English input → full **English**; `"Tamil la sollu"` → Tanglish; `"English la sollu"` → English; mirror the user's language; never mix. | `src/language.py` classifies every message and recognises explicit switch commands. A standalone `"English la sollu"` / `"Tamil la sollu"` re-answers the previous question in the requested language. The prompt contains a strict `ANSWER LANGUAGE` block, and missing-field labels are localised server-side. **Output-language check + max 1 corrective rewrite**; Tamil-script words from PDF typos are quoted for transliteration. |
| 4 | **Answer format:** Scheme Name, Benefit, Eligibility, Documents Needed, How to Apply. | JSON schema + prompt use this exact order. Chat renders each scheme as five labelled lines in that format (plus a collapsible table and raw JSON). **Scheme names cleaned** (asterisks/numbering stripped, trailing `(TN)` kept). |
| 5 | Friendly, like a friend; Tanglish when the user speaks Tanglish. | Tone rules in the system prompt. Tanglish answers use friendly Romanised Tamil; English answers stay fully English. |
| 6 | User asks **"Enakku enna scheme kedaikum?"** → ask **Aan / Pen?**, **Vayasu enna?**, **Student / Vivasayi / Business / Velai?** → suggest the **best 3 schemes** from the single PDF. | Deterministic profile intake in `src/profile.py` asks the 3 questions (or only the missing ones), supports one-at-a-time or all-in-one replies, then retrieves candidate chunks and asks Gemini to pick at most 3 grounded schemes. Server caps the list at 3. English users see English questions. |

**The strict no-hallucination line is still present in the system prompt:** `You are a helpful Government Scheme Assistant. Answer ONLY from given context. Do not add extra info.`

---

## ✨ Features

| Area | What the app does |
|---|---|
| 🔒 **Single-PDF lock** | Only `ALL_SCHEMES_FINAL.pdf` is indexed. Place it at `data/ALL_SCHEMES_FINAL.pdf` (auto-loaded) or upload it in the sidebar with the exact file name. Other PDFs are rejected with a clear message. |
| 📄 **PDF ingestion** | PyMuPDF extracts text page by page and keeps the page number on every chunk. |
| ✂️ **Chunking** | Page-aware **500-character chunks with 50-character overlap** (best-effort word-boundary snapping). |
| 🧠 **Embeddings** | Google **`gemini-embedding-001`** (768 dimensions, normalized, `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY` task types). Optional local `sentence-transformers` backend via `requirements-optional.txt`. |
| 🗄️ **Vector DB** | **ChromaDB** in-memory (`EphemeralClient`, cosine space). Automatic **NumPy cosine fallback** if ChromaDB cannot start — the active backend is shown in the UI. |
| 🔎 **Retrieval** | Semantic Top-K search with a **Top-K slider (1–5, default 3)** and a similarity-threshold gate (default 0.25). **Normal questions use strict Top-K**. **Profile matching** uses `PROFILE_MIN_TOP_K=5`, searches a wider pool (`max(search_k*4, search_k+10)`), prefers chunks in the answer language, then expands to same-page neighbours so split scheme entries stay complete. |
| 🤖 **Grounded generation** | `gemini-3.5-flash-lite` by default (`gemini-3.1-flash-lite` selectable for lower cost) with the Scheme Finder AI persona, JSON schema output, and server-side grounding checks. |
| 🗣️ **Full Tanglish / Full English** | Automatic language detection, explicit `"Tamil la sollu"` / `"English la sollu"` commands (including re-answering the previous question), and no language mixing inside one answer. **Output-language check + max 1 corrective rewrite** with Tamil-script-word quoting for PDF typos. |
| 🤝 **Profile matching** | `"Enakku enna scheme kedaikum?"` (or English equivalents) starts a 3-question profile flow: Aan/Pen, Vayasu, Student/Vivasayi/Business/Velai. Then suggests up to 3 best matching schemes from the PDF. |
| 📋 **Required answer format** | Every scheme is shown as **Scheme Name**, **Benefit**, **Eligibility**, **Documents Needed**, **How to Apply** — plus a collapsible table and raw JSON expander. |
| 🧾 **Citations** | Retrieved chunks are listed under **📚 Source chunks used** with **`Source: Page X`**, chunk number and cosine similarity. Profile-mode caption explains wider pool + neighbour expansion. |
| 💬 **Chat UI** | User/AI bubbles, the **3 original example buttons** plus a 4th **"Enakku enna scheme kedaikum?"** profile button, free-text input, Clear Chat, and Markdown chat export. |
| 🎛️ **Sidebar controls** | Upload `ALL_SCHEMES_FINAL.pdf`, Top-K slider (1–5), Temperature slider (0.0–1.0), Max Tokens slider (100–1000), Clear Chat, and a live **Cost Tracker** (Total Tokens, Total Cost in ₹). |
| 💰 **Cost tracker** | Tracks real chat prompt/output/thought tokens from Gemini `usage_metadata` plus reported/estimated embedding tokens, converted from USD to ₹ (default 1 USD = ₹88.0). |
| 🛡️ **Error handling** | No PDF → `"First PDF upload pannunga"`. Wrong filename, invalid/scanned/password PDFs, bad API key, quota (429), wrong model name, timeouts and safety blocks all show friendly messages — the app never crashes. |
| ☁️ **Cloud-ready** | Reads `GEMINI_API_KEY` from **`st.secrets["GEMINI_API_KEY"]`** (Streamlit Cloud) or environment / `.env` (local). |

---

## 🏗️ Project Architecture

```mermaid
flowchart LR
    subgraph IDX["Indexing (once per PDF)"]
        A["ALL_SCHEMES_FINAL.pdf<br/>(data/ or upload with exact name)"] --> B[PyMuPDF page extraction]
        B --> C["Chunking 500 chars, 50 overlap<br/>page number kept"]
        C --> D["Gemini Embeddings<br/>gemini-embedding-001, 768-d"]
        D --> E[("ChromaDB EphemeralClient<br/>cosine; NumPy fallback")]
    end
    subgraph QRY["Question answering (per message)"]
        F[User message] --> LANG["Language decision<br/>Tanglish / English + switch commands"]
        LANG --> PROF{"Profile request?"}
        PROF -->|yes, details missing| ASK["Ask Aan/Pen, Vayasu,<br/>Student/Vivasayi/Business/Velai"]
        PROF -->|no / complete| G[Query embedding<br/>RETRIEVAL_QUERY]
        ASK -. answers collected .-> G
        G --> H{"Normal or Profile?"}
        H -->|Normal| I["Strict Top-K cosine search<br/>similarity threshold gate"]
        H -->|Profile| J["Wider pool (min 5 anchors)<br/>Same-language preference<br/>Same-page neighbour expansion"]
        I -. stored vectors .-> E
        J -. stored vectors .-> E
        I -->|nothing above threshold| K["FALLBACK<br/>'Indha thagaval document la illa'"]
        J -->|nothing above threshold| K
        I -->|Top-K chunks| L["Prompt: Scheme Finder AI<br/>+ ANSWER LANGUAGE + CONTEXT"]
        J -->|Expanded chunks| L
        L --> M["Gemini LLM<br/>JSON schema: found/answer/schemes"]
        M --> N["Scheme-name cleanup<br/>Output-language check + 1 rewrite<br/>Fallback enforcement<br/>Grounding + label localisation<br/>Cap 3 for profile"]
        N --> O["Answer + 5-field scheme format<br/>+ Source: Page X + Cost Tracker"]
    end
```

**ASCII version**

```text
  INDEXING
  ┌──────────────────────────┐   ┌─────────────────────┐   ┌────────────────────────┐   ┌─────────────────────┐
  │ ALL_SCHEMES_FINAL.pdf    │──▶│ PyMuPDF extraction  │──▶│ Page-aware chunking    │──▶│ Gemini Embeddings   │
  │ (single-PDF lock)        │   │ (page text, cleaned)│   │ 500 chars / 50 overlap │   │ 768-d, normalized   │
  └──────────────────────────┘   └─────────────────────┘   └────────────────────────┘   └──────────┬──────────┘
                                                                                                   ▼
  ┌──────────────────────────┐   ┌─────────────────────┐   ┌────────────────────────┐   ┌─────────────────────┐
  │ Answer + exact 5-field   │◀──│ Gemini LLM          │◀──│ NORMAL: Top-K 1–5      │◀──│ ChromaDB ephemeral  │
  │ format + Source: Page X  │   │ Scheme Finder AI    │   │ (default 3)            │   │ cosine (NumPy       │
  │ + Cost Tracker           │   │ JSON response schema│   │ similarity gate ≥ 0.25 │   │ fallback), metadata │
  └──────────────────────────┘   └─────────────────────┘   └────────────────────────┘   └─────────────────────┘
        ▲                                                      │
        │                                                      │
        │         PROFILE: Wider pool (min 5 anchors)          │
        │         Same-language preference                     │
        │         Same-page neighbour expansion                │
        │                                                      ▼
        └──────────── nothing relevant ──▶ "Indha thagaval document la illa" (no LLM call)

  PER MESSAGE (before retrieval)
  user text ──▶ language decision (Tanglish / English, explicit switch commands)
            ──▶ profile intent? ──▶ ask missing details (Aan/Pen, Vayasu, Student/Vivasayi/Business/Velai)
                                └─▶ complete profile? ──▶ wider retrieval + LLM picks best 3 grounded schemes
                                └─▶ scheme-name cleanup + output-language check (1 rewrite max) + cap 3
```

**Full RAG flow (Objective 4):**

`Document → Chunking → Embeddings → Vector DB → Retrieval → LLM → Answer (+ Sources)`

**Profile recommendation flow (Rule 6):**

`Profile query → Wider candidate pool (min 5 anchors) → Same-language preference → Same-page neighbour expansion → LLM with USER PROFILE block → Output-language check + 1 corrective rewrite → Scheme-name cleanup → Cap at 3 grounded schemes`

For a deeper explanation of each module and design decision, see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## 🎯 Objective Mapping Table

| Objective | Requirement | How it is implemented | Main files |
|---|---|---|---|
| **Objective 1** — No hallucination | Strict system prompt *"You are a helpful Government Scheme Assistant. Answer ONLY from given context. Do not add extra info."*; answer only from the PDF; if not found reply **exactly** `"Indha thagaval document la illa"`. | `SYSTEM_PROMPT` starts with the Scheme Finder AI persona and includes the exact strict sentence. Only retrieved chunks are passed as `CONTEXT`; JSON schema forces `found` / `answer` / `schemes`; server forces the exact fallback when `found=false` or the fallback phrase appears; scheme names are checked against retrieved text; similarity gate skips the LLM when nothing is relevant. | `src/prompts.py`, `src/rag_engine.py`, `src/config.py`, `app.py`, `tests/test_rag_engine.py` |
| **Objective 2** — Document → Embeddings → Vector DB | PyMuPDF extraction; 500-char chunks with 50 overlap; Gemini Embeddings / Sentence-Transformers; ChromaDB / FAISS in-memory; UI shows **"Total Chunks Created: X"** and **"Embeddings Done"**. | `process_pdf()` extracts + chunks page-wise; `GeminiEmbedder` (768-d, normalized) with optional `SentenceTransformerEmbedder`; `ChromaVectorStore` on `EphemeralClient` with cosine space + automatic `NumpyVectorStore` fallback; sidebar document card and main stat strip show **Total Chunks Created** and **Embeddings Done**. | `src/document_processor.py`, `src/embeddings.py`, `src/vector_store.py`, `src/pipeline.py`, `app.py` |
| **Objective 3** — Semantic retrieval + grounded answer with sources | Semantic search; Top-K slider 1–5 default 3; send **only** Top-K chunks as context; show answer + source chunks with **"Source: Page X"**. | Query embedded with `RETRIEVAL_QUERY`; cosine Top-K search (`k` clamped 1–5); chunks below the similarity threshold (default 0.25) are dropped; prompt contains `[Source n \| Page p]` + chunk text only; UI renders each retrieved chunk with **Source: Page X**, chunk index and similarity score. **Normal questions use strict Top-K**; **Profile matching** uses `PROFILE_MIN_TOP_K=5`, wider pool (`max(search_k*4, search_k+10)`), same-language preference, same-page neighbour expansion. | `app.py`, `src/rag_engine.py`, `src/vector_store.py`, `src/prompts.py` |
| **Objective 4** — Complete "Chat With Your Documents" flow | Full flow Document → Chunking → Embeddings → Vector DB → Retrieval → LLM → Answer; sidebar upload, sliders, Clear Chat, cost tracker; chat bubbles, 3 exact example buttons + 1 profile button, input box; structured scheme output; error messages `"First PDF upload pannunga"` and friendly API failures. | `build_pipeline()` orchestrates indexing; `RAGEngine.answer()` orchestrates retrieval → LLM → grounding → scheme-name cleanup → output-language check + 1 corrective rewrite; `app.py` renders onboarding, indexing progress, doc strip, chat bubbles, required 5-field scheme format, table/JSON expanders, **📚 Source chunks used** expander, cost tracker, chat export; `CostTracker` prices tokens in ₹; `friendly_error()` + `redact()` keep failures friendly and secret-free. | `src/pipeline.py`, `src/rag_engine.py`, `src/cost_tracker.py`, `app.py` |
| **Scheme Finder AI rule 1** — Single PDF | Only `ALL_SCHEMES_FINAL.pdf` (21 pages, 91 chunks, 80 schemes: 60 Central + 20 Tamil Nadu, Tamil + English). | `config.ALLOWED_PDF_FILENAME` + `is_allowed_pdf_filename()`; app auto-loads `data/ALL_SCHEMES_FINAL.pdf` or accepts an upload only with that exact name; sidebar copy, hero and prompt state the single source. | `src/config.py`, `app.py`, `src/prompts.py` |
| **Scheme Finder AI rule 3** — Language | Full Tanglish or full English; never mix; `"Tamil la sollu"` / `"English la sollu"` switch immediately; **output-language check + max 1 corrective rewrite**; Tamil-script words from PDF typos are quoted for transliteration. | `src/language.py` detects Tanglish (Romanised-Tamil markers / Tamil script) vs English, recognises explicit switch commands including command-only turns (re-answers the previous question), and sends an explicit `ANSWER LANGUAGE` block. Server localises missing-field labels. `src/rag_engine.py` runs `find_wrong_language_fields()` and does one corrective rewrite with `build_language_correction(tamil_words=...)`; prompt rules require transliteration of any Tamil-script PDF typo. | `src/language.py`, `src/prompts.py`, `src/rag_engine.py`, `app.py`, `tests/test_language.py` |
| **Scheme Finder AI rules 4 & 5** — Format & tone | Scheme Name, Benefit, Eligibility, Documents Needed, How to Apply; friendly like a friend. | Schema property order `scheme_name, benefits, eligibility, documents_needed, how_to_apply`; UI renders the exact labelled lines + table/JSON; prompt sets friendly tone per language. **Scheme names cleaned** (asterisks/numbering stripped, trailing `(TN)` kept). | `src/prompts.py`, `src/rag_engine.py`, `app.py` |
| **Scheme Finder AI rule 6** — Profile matching | `"Enakku enna scheme kedaikum?"` → ask Aan/Pen, Vayasu, Student/Vivasayi/Business/Velai → suggest best 3 schemes. | `src/profile.py` handles intent detection, deterministic detail extraction (supports partial and all-at-once replies), bilingual questions, `build_profile_query()` with Tamil Nadu + occupation terms; engine uses `PROFILE_MIN_TOP_K=5`, wider pool, same-language preference, neighbour expansion, adds `USER PROFILE` block, caps grounded schemes at 3. | `src/profile.py`, `app.py`, `src/rag_engine.py`, `tests/test_profile.py` |

---

## 🛡️ Anti-Hallucination Guardrails

The app uses **defence in depth** — several independent layers, not just a prompt:

1. **Single-PDF lock** — only `ALL_SCHEMES_FINAL.pdf` can be indexed. Uploaded files with any other name are rejected before any processing or API call.
2. **Similarity-threshold gate** — if no retrieved chunk reaches the threshold (default `0.25`, adjustable 0.0–0.8 in Advanced settings), the app returns `"Indha thagaval document la illa"` **without calling the LLM at all**.
3. **Closed context** — only the Top-K relevant chunks (max 12,000 characters) are placed in `CONTEXT`. The full PDF is never sent, and previous chat turns are not forwarded as facts. (Profile details collected from the user and the previous question for a language switch are the only conversational inputs sent.)
4. **Strict system prompt** — persona + exact line `You are a helpful Government Scheme Assistant. Answer ONLY from given context. Do not add extra info.` plus rules forbidding outside facts, invented amounts/dates/websites, and mixing languages.
5. **Explicit answer-language block** — every prompt states `ANSWER LANGUAGE: Tanglish` or `ANSWER LANGUAGE: English` with no-mixing rules.
6. **Low temperature + structured output** — default temperature `0.2`, and `response_mime_type="application/json"` with a `response_schema` so the model must return `found`, `answer` and `schemes`. No `thinking_config` is sent: the Flash-Lite models do not emit thought tokens, and current models reject `thinking_budget=0` with a 400 error (verified live). Any thought tokens a model reports are still billed as output.
7. **Server-side fallback enforcement** — even if the model says `found=true`, the server returns the exact fallback (and hides the scheme output) whenever `found=false`, the answer contains the fallback phrase, or both `answer` and `schemes` are empty.
8. **Scheme-name grounding check** — every scheme in `schemes` must be grounded in the retrieved context: its normalized name must appear in the context, or at least 60% of its significant words must appear. Ungrounded schemes are dropped and a warning is shown. In profile mode the grounded list is capped at 3.
9. **Label localisation** — if the model copies `"Not mentioned in document"` into a Tanglish answer (or `"Document la illa"` into English), the server normalises it to the answer language.
10. **Output-language check + one corrective rewrite** — after parsing, `find_wrong_language_fields()` checks every prose field against the answer language (stripping URLs/emails to avoid false positives). If any field is in the wrong language or copied from the other-language CONTEXT, a single corrective rewrite is attempted with `build_language_correction(..., tamil_words=...)` quoting any Tamil-script words found in the draft. If the rewrite still fails the check, a warning is shown.
11. **Scheme-name cleanup** — before grounding and display, `clean_scheme_name()` strips asterisks/backticks, leading numbering/bullets, quotes/punctuation, collapses whitespace, and preserves trailing `(TN)`.
12. **UI-level safety** — when `found=false`, the UI shows the fallback card only; unexpected errors become friendly messages; API keys are redacted from all error details.

> **Honest caveat:** No RAG system is mathematically guaranteed to be 100 % hallucination-free. The layers above strongly reduce risk, and the free-text `answer` and scheme field values are still generated by an LLM, so users should check the shown **Source: Page X** chunks and official government portals. If the model ever ignores JSON mode and returns plain text, the app shows that text with an explicit warning rather than silently trusting it. Language detection is heuristic, so unusual mixed-language phrasing may be classified differently than expected — an explicit `"Tamil la sollu"` / `"English la sollu"` always overrides it.

---

## 📁 Project Structure

```text
AI Government Scheme Finder - Chat With Your Documents/
├── app.py                          # Streamlit UI: single-PDF lock, chat, language switch, profile flow, format, cost card
├── src/
│   ├── __init__.py
│   ├── config.py                   # Constants, fallback phrase, single-PDF lock, model catalog & prices
│   ├── utils.py                    # Text cleaning, matching, token estimate, INR format, retry, redact
│   ├── language.py                 # Tanglish/English detection + explicit language switch commands
│   ├── profile.py                  # Rule 6: profile intent, detail extraction, questions, profile query
│   ├── document_processor.py       # PyMuPDF extraction + page-aware 500/50 chunking
│   ├── embeddings.py               # GeminiEmbedder (primary) + SentenceTransformerEmbedder (optional)
│   ├── vector_store.py             # ChromaVectorStore (in-memory cosine) + NumpyVectorStore fallback
│   ├── prompts.py                  # Scheme Finder AI SYSTEM_PROMPT, RESPONSE_SCHEMA, prompt builders
│   ├── rag_engine.py               # Retrieval, threshold gate, Gemini call, JSON parsing, grounding, cap-3
│   ├── cost_tracker.py             # TokenUsage + CostTracker (chat + embeddings, USD → INR)
│   └── pipeline.py                 # build_pipeline(): PDF → chunks → embeddings → vector DB → engine
├── data/
│   ├── ALL_SCHEMES_FINAL.pdf       # ← THE REAL PDF (21 pages, 91 chunks, 80 schemes, English+Tanglish copies)
│   └── sample_tn_schemes.pdf       # Synthetic RAG DEMO fixture for tests / practice only
├── scripts/
│   └── create_sample_pdf.py        # Regenerates data/sample_tn_schemes.pdf with PyMuPDF
├── tests/
│   ├── test_document_processor.py  # Extraction, chunking, PDF filename lock
│   ├── test_vector_store.py        # Numpy and Chroma stores, cosine ranking
│   ├── test_rag_engine.py          # Prompt, language blocks, profile block, format, fallback, grounding, cleanup, language check/retry, profile retrieval
│   ├── test_language.py            # Tanglish/English detection + switch commands + chunk classification
│   ├── test_profile.py             # Profile intent, extraction, questions, helpers
│   ├── test_cost_tracker.py        # Token/cost maths and INR formatting
│   └── test_app_smoke.py           # Streamlit AppTest: first load, no-PDF error, controls, branding
├── docs/
│   ├── ARCHITECTURE.md             # Detailed data flow, module responsibilities, design decisions
│   └── VIVA_QUESTIONS.md           # 5 detailed viva answers + bonus quick-fire questions
├── .streamlit/
│   ├── config.toml                 # Theme + 50 MB upload limit, telemetry off
│   └── secrets.toml.example        # Copy to secrets.toml for local runs (never commit the real one)
├── requirements.txt                # Core runtime dependencies
├── requirements-optional.txt       # Optional local embeddings (sentence-transformers, heavy)
├── requirements-dev.txt            # pytest
├── .env.example                    # Copy to .env for local development
├── .gitignore                      # Ignores .env, secrets.toml, caches, venvs
├── pytest.ini
└── README.md
```

---

## 🚀 Quick Start (Local)

**Prerequisites:** Python **3.10–3.13** recommended (3.12 is a safe choice; Streamlit Cloud uses 3.12). You need a free Gemini API key from <https://aistudio.google.com/apikey> and your **`ALL_SCHEMES_FINAL.pdf`** (21 pages, 91 chunks, 80 schemes: 60 Central + 20 Tamil Nadu, Tamil + English).

### 1. Install dependencies

```bash
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Windows (CMD):  .venv\Scripts\activate
# macOS / Linux:  source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Add your PDF and Gemini API key

1. Place **`ALL_SCHEMES_FINAL.pdf`** at **`data/ALL_SCHEMES_FINAL.pdf`**. The app detects and indexes it automatically. (Alternatively, upload it in the sidebar; the filename must be exactly `ALL_SCHEMES_FINAL.pdf`.)
2. Add your Gemini key using **one** option:

- **Option A — `.env` file (simplest locally):**
  ```bash
  copy .env.example .env      # Windows
  cp .env.example .env        # macOS / Linux
  ```
  Then edit `.env`:
  ```env
  GEMINI_API_KEY=your_actual_key_here
  USD_TO_INR=88.0
  ```

- **Option B — Streamlit secrets (same mechanism as Streamlit Cloud):**
  ```bash
  copy .streamlit\secrets.toml.example .streamlit\secrets.toml   # Windows
  cp .streamlit/secrets.toml.example .streamlit/secrets.toml      # macOS / Linux
  ```
  Then edit `.streamlit/secrets.toml`:
  ```toml
  GEMINI_API_KEY = "your_actual_key_here"
  USD_TO_INR = "88.0"
  ```

`app.py` reads `st.secrets["GEMINI_API_KEY"]` first and falls back to the environment variable (loaded from `.env` by `python-dotenv`). Both files are already listed in `.gitignore`.

### 3. Run the app

```bash
streamlit run app.py
```

Open <http://localhost:8501>. When `data/ALL_SCHEMES_FINAL.pdf` exists, Scheme Finder AI indexes it automatically (live progress ending with **Total Chunks Created** and **✅ Embeddings Done**) and is ready for questions.

---

## ☁️ Deploy on Streamlit Community Cloud

1. **Push the project to GitHub.** Make sure `.env` and `.streamlit/secrets.toml` are **not** committed (`.gitignore` already excludes them). Commit **`data/ALL_SCHEMES_FINAL.pdf`** if you want the app to auto-load it in the cloud (check the PDF's size and sharing permissions first).
2. Go to <https://share.streamlit.io> → **Create app** → **Deploy a public app from GitHub**.
3. Select your repository, branch and set **Main file path** to `app.py`. In **Advanced settings**, pick **Python 3.12**.
4. Open **App settings → Secrets** and paste:
   ```toml
   GEMINI_API_KEY = "your_actual_key_here"
   USD_TO_INR = "88.0"
   ```
5. Click **Save** — the app reboots and reads the key through `st.secrets["GEMINI_API_KEY"]`.

**Cloud notes**

- Use the default **Gemini embeddings** backend in the cloud. The optional `sentence-transformers` backend pulls in PyTorch (~1.5–2 GB) and is not installed by `requirements.txt`.
- If `chromadb` has trouble installing on the cloud runner, the app automatically falls back to the built-in NumPy vector store — chat still works, and the active backend is shown in the sidebar.
- The vector index lives in server memory for the active session only; each new session re-indexes on first load. Embedding a large 80-scheme PDF costs a fraction of a rupee (see the cost reference below).

---

## ⚙️ Configuration & Pricing

All tunables live in [`src/config.py`](src/config.py):

| Setting | Default | Notes |
|---|---|---|
| `ALLOWED_PDF_FILENAME` | `ALL_SCHEMES_FINAL.pdf` | Single-PDF lock. |
| `ALLOWED_PDF_SCHEME_COUNT` / `CENTRAL_SCHEME_COUNT` / `TAMIL_NADU_SCHEME_COUNT` | `80` / `60` / `20` | Described to the model and UI. |
| `PROFILE_SUGGESTION_COUNT` | `3` | Best schemes suggested after profile intake; server cap. |
| `PROFILE_MIN_TOP_K` | `5` | Minimum anchor chunks for profile retrieval. |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `500` / `50` characters | Page-aware; overlap keeps ideas that cross boundaries. |
| `DEFAULT_TOP_K` (range) | `3` (1–5) | Sidebar slider. Profile matching uses `max(Top-K, 5)` chunks. |
| `DEFAULT_SIMILARITY_THRESHOLD` | `0.25` | Advanced settings (0.0–0.8); lower it if valid answers get blocked. |
| `DEFAULT_TEMPERATURE` (range) | `0.2` (0.0–1.0) | Sidebar slider. |
| `DEFAULT_MAX_OUTPUT_TOKENS` (range) | `800` (100–1000) | Sidebar slider; raise it if 3 profile-matched schemes get cut off. |
| `DEFAULT_CHAT_MODEL` | `gemini-3.5-flash-lite` | Advanced settings; `gemini-3.1-flash-lite` is the lower-cost option. |
| Embedding model | `gemini-embedding-001`, 768 dims | Optional local: `sentence-transformers/all-MiniLM-L6-v2`. |
| `DEFAULT_USD_TO_INR` | `88.0` | Override with `USD_TO_INR` secret/env var. |

**Price table used by the Cost Tracker** (USD per 1,000,000 tokens — published list-price *estimates*; verify current pricing with Google and update `config.py` if it changes):

| Model | Input (USD / 1M) | Output (USD / 1M) |
|---|---|---|
| `gemini-3.5-flash-lite` *(default)* | 0.30 | 2.50 |
| `gemini-3.1-flash-lite` | 0.25 | 1.50 |
| `gemini-embedding-001` (embeddings) | 0.15 | — |

> Gemini 2.5 / 2.0 chat models now return **404 NOT_FOUND for new API keys**, so the catalog only lists current, live-tested models. Prices above are Google's published list prices (checked December 2026); update `src/config.py` if they change.

**How the Cost Tracker works**

- **Chat tokens** come from Gemini's `usage_metadata`: prompt tokens + candidate tokens + thought tokens (thought tokens are billed as output).
- **Embedding tokens** come from Google's per-embedding `statistics.token_count` when available; otherwise estimated as `characters / 4`.
- Cost is computed in USD, converted with `USD_TO_INR`, and displayed in ₹ (small amounts keep 3–4 decimals so they remain visible).
- The tracker is **per session** and covers chat calls and document embeddings. Profile questions and language-switch instructions that don't call Gemini are free; re-answering a question in another language is a normal chat call. Use *Reset cost tracker* to zero it. Re-indexing adds embedding cost; switching the chat model does not re-index.
- For reference, the latest live check (real `ALL_SCHEMES_FINAL.pdf`: 21 pages, 91 chunks, 10,020 embedding tokens) totalled **11 chat calls, 48,572 tokens, ₹1.7407** using cached real embeddings + real Gemini chat (free-tier embedding quota exhausted); an earlier run with real embeddings used **10 chat calls, 39,236 tokens, ₹1.3767**.

---

## 💬 How to Use the App

1. **Load the single PDF** — put `ALL_SCHEMES_FINAL.pdf` in `data/` (auto-loaded) or upload it in the sidebar with the exact filename. During indexing you see live steps, ending with **"Total Chunks Created: X"** and **"✅ Embeddings Done"**.
2. **Check the document strip** — document name (`ALL_SCHEMES_FINAL.pdf`), page count, **Total Chunks Created**, **Embeddings ✅ Done**, active **Vector DB** backend.
3. **Ask a question** — click an example button or type in the bottom chat box:
   - `Enakku veedu kattanum, enna scheme iruku?`
   - `12th mudichiten, enna scholarship kedaikum?`
   - `Magalir ku enna scheme iruku?`
   - `Enakku enna scheme kedaikum?` → starts the 3-question profile flow
   - English examples: `What scholarship can I get after 12th?`, `What schemes can I get?`
4. **Language behaviour** — Tanglish/Tamil input gives a full Tanglish answer; English input gives a full English answer. Type `English la sollu` after a Tanglish answer to get the same question answered again in English; type `Tamil la sollu` to switch back to Tanglish.
5. **Profile matching** — after `"Enakku enna scheme kedaikum?"`, answer `Aan / Pen?`, `Vayasu enna?`, and `Student / Vivasayi / Business / Velai?` (one at a time or all together, e.g. `Pen, 20, Student`). Scheme Finder AI then suggests up to the **best 3 matching schemes** from the PDF. Use `Tamil la sollu` / `English la sollu` at any point to get the remaining questions in the other language.
6. **Read the answer** — a short friendly summary with `(Page X)` references; each scheme is shown in the required format:
   ```text
   Scheme Name: ...
   Benefit: ...
   Eligibility: ...
   Documents Needed: ...
   How to Apply: ...
   ```
   (plus a **📋 View as table** expander, **🧾 Structured response returned by Gemini** JSON expander, and **📚 Source chunks used** with **`Source: Page X`** and cosine similarity).
7. **Tune retrieval** — change **Top-K Retrieval**, **Temperature**, **Max Tokens**, or the advanced **Similarity threshold**; they apply to the next question.
8. **Export or clear** — **⬇️ Export chat (.md)** saves the conversation with the required 5-field format and sources as Markdown; **🗑️ Clear Chat** resets chat, profile and language context (the index and cost totals stay).

**Behaviour to know**

- With **no PDF loaded**, asking a question shows **`First PDF upload pannunga`**.
- Uploading any file other than `ALL_SCHEMES_FINAL.pdf` is rejected with **`Only ALL_SCHEMES_FINAL.pdf allowed...`** and nothing is indexed.
- A question unrelated to the document returns **`Indha thagaval document la illa`** (no scheme output).
- Removing the uploaded file reverts to `data/ALL_SCHEMES_FINAL.pdf` if present; otherwise the index is cleared so the app never answers from a document you can no longer see.
- Uploading a different `ALL_SCHEMES_FINAL.pdf` (or switching the embedding backend) re-indexes, clears the chat/profile state, and records the new embedding cost.
- Changing the chat model only switches the model for the next question — no re-indexing.
- If a profile reply is unclear, Scheme Finder AI simply asks for the missing details again. Asking a new scheme question during profile intake cancels the intake and answers the new question.

---

## 📄 Real PDF vs Demo Fixture

- **`data/ALL_SCHEMES_FINAL.pdf` is the one real document the app uses.** It is **present at `data/ALL_SCHEMES_FINAL.pdf`** (21 pages, 91 chunks, 80 schemes, English+Tanglish copies, `Documents:` label, `*N. NAME*` headings, SHA256 `1103E403E6F5B110B86B6F46F4418D477F30C938BC44341BC5C9315BE921BCB6`, 271,629 bytes). Place your 80-scheme PDF there, or upload it with the exact filename.
- **`data/sample_tn_schemes.pdf`** is a **synthetic demo handbook** created by `scripts/create_sample_pdf.py` with PyMuPDF. It is kept only as a test fixture and for trying the app before your real PDF is ready:
  - 3 pages, 9 illustrative schemes (housing, women's welfare, scholarships, health insurance, skilling, free bus travel, etc.) plus a helpline/portal page.
  - Every page carries a **"RAG DEMO"** header and a disclaimer; the opening page states it is a **DEMO DOCUMENT** with simplified details that may be outdated.
  - It is **not** an official Government of Tamil Nadu publication and is **not** the 80-scheme `ALL_SCHEMES_FINAL.pdf`.
  - To try the full UI before your real PDF arrives, copy it as `data/ALL_SCHEMES_FINAL.pdf` for a local demo (the app will treat it as the single PDF); then replace it with your real file. Results will only cover those 9 demo schemes.
  - Regenerate the demo fixture any time with `python scripts/create_sample_pdf.py` (requires only PyMuPDF).

---

## 🧪 Testing

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The suite has **78 tests** (3 skipped when the real PDF is present) covering:

- **Document processing** — PyMuPDF text extraction (incl. multi-page and invalid/empty/scanned-like PDFs), 500/50 chunk sizes, overlap preservation, page numbers, chunk IDs, and the `ALL_SCHEMES_FINAL.pdf` filename lock.
- **Vector store** — NumPy store cosine ranking, Chroma store add/search/order, empty-store and edge cases.
- **RAG engine** — only Top-K retrieved chunks are sent, Scheme Finder AI system prompt, Tanglish/English answer-language blocks, profile block + best-3 cap, required field order and localised missing labels, `found=false` → exact fallback, fallback phrase forces `found=false`, hallucinated scheme names removed by grounding, threshold gate skips the LLM, non-JSON warning, MAX_TOKENS warning, JSON fence parsing, **scheme-name cleanup**, **output-language check + corrective rewrite (max 1, with Tamil-script-word quoting)**, **profile retrieval pool/preference/neighbour expansion**, **URL stripping in language detector**, **mixed-script PDF typo handling**.
- **Language rules** — detection of Tanglish vs English questions, not misreading `Tamil Nadu`/`English medium` questions as switch commands, explicit `"English la sollu"` / `"Tamil la sollu"` (standalone and with a question), profile replies inheriting the previous language vs clearly English/Tanglish words; `normalize_language()`; **chunk language classification** (44 Tanglish / 47 English chunks in the real PDF).
- **Profile flow** — intent triggers vs normal questions (including the 3 original examples), detail extraction from one-at-a-time and all-at-once replies, age vs class-number handling, completeness/merge, bilingual question text, prompt helpers, `build_profile_query()` with Tamil Nadu + occupation terms.
- **Cost tracker** — prompt/output/thought token accounting, USD → INR conversion, embeddings, reset, INR formatting, model catalog consistency.
- **App smoke tests (Streamlit `AppTest`)** — first load shows onboarding and no-PDF message, asking without a PDF shows `"First PDF upload pannunga"` without exceptions, sidebar sliders have the required ranges, Clear Chat and all four example buttons exist, single-PDF branding, no demo sample buttons. *(The two onboarding tests are skipped automatically if `data/ALL_SCHEMES_FINAL.pdf` is present.)*

The tests use fakes for the Gemini client and embedder, so **no API key is needed** to run them.

**Live validation:** the full flow was additionally smoke-tested through Streamlit `AppTest` with a real Gemini key, using the **real `ALL_SCHEMES_FINAL.pdf`** (21 pages, 91 chunks, 10,020 embedding tokens, ChromaDB, `gemini-3.5-flash-lite`). Results:
- Q1 Tanglish house → 3 schemes (KALAIGNAR KANAVU ILLAM (TN), PM AWAS YOJANA URBAN, PM AWAS YOJANA GRAMIN), 2,581 tokens ₹0.1607
- English switch → 3 schemes, no Tanglish hits, 2,512 tokens ₹0.1536
- Tanglish switch back → 3 schemes, 2,583 tokens ₹0.1611
- Q2 Tanglish scholarship → 2 schemes (PM VIDYALAXMI, PM YASASVI), 2,491 tokens ₹0.1391
- Q3 Tanglish women → 3 schemes (MAHILA SAMMAN SAVINGS CERTIFICATE, LAKHPATI DIDI YOJANA, WORKING WOMEN HOSTEL), 2,481 tokens ₹0.1371
- Q3b Mixed-script Tanglish (`Thatpan, kolusu, thaiyal velai pannuvanga...`) → PM VISHWAKARMA, `Thaiyal` transliterated, no Tamil script, 2,354 tokens ₹0.0985
- Q4 English helpline → MISSION SHAKTI with 181, no Tanglish hits, 2,194 tokens ₹0.0850
- Q5 FIFA off-topic → exact fallback, `called_llm=True` (cached vector above threshold), 2,053 tokens ₹0.0604
- Q6 Tanglish profile flow with mid-flow English switch → deterministic questions correct; Q6d female 20 student EN → PUDHUMAI PENN THITTAM, NAAN MUDHALVAN, TN FREE LAPTOP SCHEME, 7 sources, profile_mode True top_k 5, 3,171 tokens ₹0.1660; Q6e `Tamil la sollu` → same 3 schemes fully Tanglish, 9 sources, 3,392 tokens ₹0.1701
- Q7a farmer male 35 EN → PM-KISAN, PM FASAL BIMA YOJANA, PM KRISHI SINCHAYEE YOJANA, 5 sources, 2,720 tokens ₹0.1444
- UI checks (`Scheme Name`, `Benefit`, `Eligibility`, `Documents Needed`, `How to Apply`, `Source: Page`, `Total Cost`, `Cost Tracker`) all present
- Costs: Session 1 tokens 35,832 / 10 chat requests / 10,020 embedding tokens / ₹1.4640; Session 2 12,740 tokens / 1 request / 10,020 embedding tokens / ₹0.2767; TOTAL 48,572 tokens, 11 chat requests, ₹1.7407

An earlier live run with **real embeddings** (before quota exhaustion) indexed 21 pages / 91 chunks / 10,020 embedding tokens, 10 chat calls / 39,236 tokens / ₹1.3767.

`gemini-3.1-flash-lite` was also confirmed working. Zero Streamlit exceptions, zero language retries/warnings in the cached run.

---

## 🔧 Troubleshooting

| Symptom | Cause / Fix |
|---|---|
| `First PDF upload pannunga` even though a PDF is in `data/` | The file must be named exactly **`ALL_SCHEMES_FINAL.pdf`** at **`data/ALL_SCHEMES_FINAL.pdf`**. Rename it and refresh. |
| `Only ALL_SCHEMES_FINAL.pdf allowed...` | You uploaded a PDF with a different filename. Rename it to `ALL_SCHEMES_FINAL.pdf` and upload it again (or place it in `data/` and remove the upload). |
| `GEMINI_API_KEY kedaikkala` or sidebar warning about the key | No key found. Add `GEMINI_API_KEY` to `.streamlit/secrets.toml`, `.env`, or Streamlit Cloud secrets, then rerun. The value must not be empty. |
| `Gemini API key problem` | The key is wrong, revoked or lacks access. Create a fresh key at <https://aistudio.google.com/apikey>. |
| `Gemini quota mudinjiduchu (429)` | Free-tier rate limit or quota exhausted. Wait a minute, check billing/quota in Google AI Studio, or switch to `gemini-3.1-flash-lite` in Advanced settings. |
| `Selected Gemini model kedaikkala (404)` | The chosen model is retired or not available for your key/region (Gemini 2.5 / 2.0 chat models are already retired for new keys). Pick a current model in **Advanced settings → Chat model**. |
| `Gemini embedding model kedaikkala (404)` | Your key cannot access `gemini-embedding-001`. Check `GEMINI_EMBEDDING_MODEL` in `src/config.py`, or install `requirements-optional.txt` and choose Sentence-Transformers locally. |
| `PDF la text kedaikkala. Scanned PDF ah irundha OCR...` | Image-only/scanned PDFs are **not supported** (no OCR built in). Use an `ALL_SCHEMES_FINAL.pdf` with selectable text, or OCR it first. |
| `Password protected PDF` | Remove the password and upload again. |
| `Document index panna mudiyala` | Click **🔄 Retry indexing** after fixing the cause; open **Technical details** for the redacted error. |
| Valid answers often return `"Indha thagaval document la illa"` | The similarity threshold may be too strict for your PDF. Lower **Advanced settings → Similarity threshold** (e.g. 0.15) and/or raise Top-K. Also check the question's wording. |
| Answer looks cut off or JSON error warning | Response hit Max Tokens. Increase **Max Tokens** (up to 1000) or ask a narrower question. For profile suggestions, 800–1000 tokens is recommended. |
| `Gemini empty response kuduthuchu` | Safety filter or empty candidate. Rephrase the question. |
| Answer is in the wrong language | The classifier is heuristic. Type **`English la sollu`** or **`Tamil la sollu`** to switch immediately (this also re-answers the previous question in that language). |
| Profile reply not understood | Reply with a clear value, e.g. `Aan`, `Pen`, `35`, `Student` / `Vivasayi` / `Business` / `Velai` — or all at once: `Pen, 20, Student`. Asking a new scheme question cancels profile intake. |
| `sentence-transformers install aagala` / local model load fail | That backend is optional and heavy. Use **Gemini embeddings**, or install `requirements-optional.txt` locally with a working PyTorch available. |
| Sidebar shows `NumPy (in-memory fallback)` | ChromaDB could not initialise on this machine, so the built-in cosine store is used automatically. Everything still works; install/reinstall `chromadb` to use Chroma. |
| Answers sound generic or miss a scheme | Check the **Source chunks used** expander: if the right page is not among the retrieved chunks, increase Top-K or rephrase the question. For profile suggestions, fewer than 3 schemes may match the profile in the PDF — Scheme Finder AI never pads the list with invented schemes. |
| **Language check warning** (`Language check: these fields still look like the other language after one rewrite: ...`) | One corrective rewrite was attempted but the field(s) still appear in the wrong language. Check the cited fields; the first draft is shown with a warning. |
| **Embedding 429 / quota exhausted** | Free-tier daily embedding limit (1,000 requests/day) reached. Use cached embeddings for development or wait for quota reset (~24h). |

---

## ⚠️ Limitations & Honest Notes

- **Real PDF is present at `data/ALL_SCHEMES_FINAL.pdf`** (21 pages, 91 chunks, 80 schemes). Earlier versions claimed it was not bundled — this is now resolved.
- **No 100 % hallucination guarantee.** Guardrails make the app strongly grounded and transparent, but an LLM still writes the final prose and scheme fields; always verify with the cited source pages and official portals.
- **Language detection and purity are partly heuristic.** `src/language.py` uses marker words and regexes; unusual mixed-language phrasing can be misclassified (an explicit `"Tamil la sollu"` / `"English la sollu"` always overrides), and the LLM itself may occasionally slip a word from the other language. Missing-field labels are normalised server-side. **One corrective rewrite is attempted; if it still fails, a warning is shown.**
- **Profile extraction is rule-based.** It recognises common Tanglish/English words for gender, age and the four occupation groups. Unusual synonyms may need a clearer reply; unclear replies simply re-ask missing fields. Occupation is mapped to Student / Vivasayi (Farmer) / Business / Velai (Employed).
- **"Best 3" depends on retrieval and the PDF.** Profile mode retrieves a wider pool (min 5 anchors, same-language preference, neighbour expansion) and asks Gemini for at most 3 grounded schemes; if fewer relevant schemes appear in those chunks, the app returns fewer (or the exact fallback) rather than guessing. Increase Top-K if you want broader candidate coverage.
- **Chunk splits.** The real PDF's 500-char chunks frequently split a scheme across adjacent chunks; neighbour expansion in profile mode helps, but normal questions use strict Top-K.
- **Demo PDF is not official data.** `data/sample_tn_schemes.pdf` is a synthetic, clearly labelled demo fixture for tests/practice; it is not the 80-scheme document and its details may be outdated or simplified.
- **Text-based PDFs only.** PyMuPDF does not OCR images; scanned PDFs are rejected with a friendly message.
- **In-memory vector DB.** ChromaDB runs as an `EphemeralClient`, so the index lives only for the session and is rebuilt when the page reloads or the PDF/backend changes. There is no persistence layer.
- **FAISS is not implemented.** The brief allowed ChromaDB *or* FAISS; this project uses ChromaDB as the primary store with a NumPy cosine fallback.
- **Sentence-Transformers is optional.** It is not installed by `requirements.txt` (PyTorch is large and slow on Streamlit Cloud). Use Gemini embeddings unless you specifically want key-free local embeddings.
- **Conversational scope is deliberately narrow.** Chat history is shown to the user but not sent as factual context. Only the collected profile and the previous question (for a language-switch re-answer) feed the next prompt. General follow-ups like "and its documents?" should be asked as standalone questions.
- **Cost figures are estimates.** Token prices and the USD → INR rate are configurable constants, not live billing data; embedding tokens are estimates when Google does not return them. Query-embedding tokens are not added per question. Check your Google AI Studio / Cloud billing for exact charges.
- **Free-tier quota.** Gemini API limits (requests/tokens per minute) apply; the app retries transient failures up to 3 times with exponential backoff, then shows a friendly message. Embedding quota (1,000 requests/day) was exhausted during live validation; the final run used cached real-PDF embeddings.

---

## 🎓 5 Viva Questions

Detailed answers, follow-ups and bonus questions are in [`docs/VIVA_QUESTIONS.md`](docs/VIVA_QUESTIONS.md). Short versions:

### 1. What is RAG, and why did you use it instead of fine-tuning?
**RAG (Retrieval-Augmented Generation)** combines an information-retrieval step with an LLM generation step: relevant passages are fetched from a document store and supplied to the LLM as context so it answers from that evidence instead of relying on its training memory. Fine-tuning would bake scheme rules into model weights — expensive, slow to update, prone to stale data and still capable of hallucinating. With RAG, updating the knowledge base is just replacing `ALL_SCHEMES_FINAL.pdf`, and every answer can cite the exact page it came from. That fits government scheme handbooks, which change every year.

### 2. How does your app prevent hallucination, and what happens when the answer is not in the PDF?
There are multiple layers: (1) a single-PDF lock accepts only `ALL_SCHEMES_FINAL.pdf`; (2) a similarity-threshold gate returns the fallback without calling the LLM if no chunk is relevant; (3) only the Top-K retrieved chunks are placed in the prompt — never the whole PDF or outside browsing; (4) the strict system prompt (Scheme Finder AI persona + *"You are a helpful Government Scheme Assistant. Answer ONLY from given context. Do not add extra info."*) forbids outside facts and invented amounts, dates or websites; (5) low temperature (0.2) and a JSON `response_schema` force `found`, `answer`, `schemes`; (6) server-side enforcement returns exactly **`Indha thagaval document la illa`** and hides scheme output when `found` is false or the fallback phrase appears; (7) a post-generation grounding check drops any scheme whose name does not occur in the retrieved context and caps profile results at 3; (8) **output-language check + max 1 corrective rewrite** with Tamil-script-word quoting for PDF typos; (9) **scheme-name cleanup** before grounding. With no PDF loaded, the app instead shows **`First PDF upload pannunga`**.

### 3. How do the language rules and the "Enakku enna scheme kedaikum?" profile flow work?
`src/language.py` decides the answer language per message: explicit commands like `"English la sollu"` or `"Tamil la sollu"` win; otherwise Tamil script or Romanised-Tamil markers mean Tanglish, clear English text means English, and short neutral profile replies inherit the previous turn's language. A standalone switch command re-asks the previous question in the requested language. Every prompt contains an explicit `ANSWER LANGUAGE` block and the system prompt forbids mixing languages; missing-field labels are localised server-side. **One corrective rewrite is attempted if a draft is in the wrong language, quoting any Tamil-script words found.** For rule 6, `src/profile.py` detects requests like `"Enakku enna scheme kedaikum?"` and extracts gender, age and occupation from one-at-a-time or all-at-once replies. Once complete, it builds an English retrieval query (`build_profile_query` with Tamil Nadu + occupation terms), retrieves a wider pool (`PROFILE_MIN_TOP_K=5`, same-language preference, neighbour expansion), and sends a `USER PROFILE` block to Gemini asking for the best 3 grounded schemes; the server caps the result at 3. Profile questions are deterministic and cost zero tokens; only the final recommendation calls the LLM.

### 4. Explain your chunking, embedding and Top-K retrieval design. How are "Source: Page X" citations produced?
PyMuPDF extracts each page separately so page numbers stay attached. Each page is split into **500-character chunks with 50-character overlap**, snapping to the nearest word boundary when it is close, so sentences that straddle a boundary remain intact in both neighbouring chunks. Each chunk is embedded with **`gemini-embedding-001`** (768 dimensions, L2-normalised) using `RETRIEVAL_DOCUMENT`; questions are embedded with `RETRIEVAL_QUERY`. Vectors and `{page, chunk_index}` metadata go into an in-memory **ChromaDB** collection configured for **cosine** similarity (a NumPy cosine store is the automatic fallback). At query time, the question vector is compared to every chunk; the **Top-K** (slider 1–5, default 3) highest-scoring chunks above the similarity threshold become the LLM context. **Normal questions use strict Top-K**; **profile matching uses `PROFILE_MIN_TOP_K=5`, wider pool, same-language preference, neighbour expansion**. Every retrieved chunk carries its page number, which the prompt labels `[Source k | Page n]` and the UI shows as **`Source: Page X`** with the cosine score — citations come from retrieval metadata, not from the LLM, so users can verify answers directly against the PDF.

### 5. How does the cost tracker work, and what are the project's main limitations?
For each chat call, Gemini returns `usage_metadata` (prompt tokens, candidate tokens, thought tokens). `CostTracker.add_chat()` applies the selected model's input/output USD-per-million-token prices, with thought tokens billed as output. Embedding usage is recorded when the document is indexed using Google's reported token counts (or a characters/4 estimate). Totals are converted from USD to INR using `USD_TO_INR` (default 88.0) and shown live in the sidebar; the tracker can be reset. Limitations: the real PDF is present (21p/91c/80s); no absolute hallucination guarantee; language detection and profile extraction are heuristic; prices and exchange rates are estimates; the demo PDF is not official data; scanned PDFs need OCR first; the in-memory index is not persistent; FAISS is not implemented (ChromaDB + NumPy fallback are used instead); **output-language purity after one rewrite is best-effort**; chunk splits may require neighbour expansion for complete scheme entries.

---

## 📖 More Docs

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — detailed data flows, module responsibilities, design decisions, guardrails, session-state rules and extension points.
- [`docs/VIVA_QUESTIONS.md`](docs/VIVA_QUESTIONS.md) — full viva answers with follow-ups, plus quick-fire questions on Top-K, temperature, max tokens, chunk overlap, ChromaDB vs FAISS, RAG vs fine-tuning, language switching and profile matching.

---

Built with **Streamlit**, **Google Gemini (`google-genai`)**, **ChromaDB**, **PyMuPDF** and **NumPy**. Scheme Finder AI answers only from `ALL_SCHEMES_FINAL.pdf`; always verify scheme details on official government portals before applying.
