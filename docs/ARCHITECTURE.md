# Architecture — Scheme Finder AI (AI Government Scheme Finder)

This document explains how the app is put together, how `ALL_SCHEMES_FINAL.pdf` turns into grounded, language-controlled answers, and why each design decision was made. For setup and usage instructions see [`../README.md`](../README.md).

---

## 1. Goals

| Goal | Meaning in this codebase |
|---|---|
| **One PDF only** | Scheme Finder AI uses only `ALL_SCHEMES_FINAL.pdf` (21 pages, 91 chunks, 80 schemes: 60 Central + 20 Tamil Nadu, Tamil + English). Other filenames are rejected before any processing or API call. |
| **Grounded answers only** | Answers come from retrieved PDF chunks only. If the answer is not in the document, the user sees exactly `"Indha thagaval document la illa"`. Amounts, dates and websites are never invented. |
| **Language mirroring** | Tanglish/Tamil input → **full Tanglish**; English input → **full English**; `"Tamil la sollu"` → Tanglish; `"English la sollu"` → English. One answer never mixes languages. **Output-language check + max 1 corrective rewrite**; Tamil-script words from PDF typos are quoted for transliteration. |
| **Required answer format** | Every scheme is returned and shown as **Scheme Name → Benefit → Eligibility → Documents Needed → How to Apply**. **Scheme names cleaned** (asterisks/numbering stripped, trailing `(TN)` kept). |
| **Profile matching** | `"Enakku enna scheme kedaikum?"` collects **Aan / Pen?**, **Vayasu enna?** and **Student / Vivasayi / Business / Velai?**, then suggests the **best 3** grounded schemes. **Profile retrieval uses `PROFILE_MIN_TOP_K=5`, wider pool, same-language preference, neighbour expansion.** |
| **Transparent retrieval** | Every answer shows the chunks used, with **`Source: Page X`** and cosine similarity. Profile-mode caption explains wider pool + neighbour expansion. |
| **Complete RAG flow** | `Document → Chunking → Embeddings → Vector DB → Retrieval → LLM → Answer`. |
| **Never crash** | Bad PDFs, wrong filenames, missing keys, quota errors, wrong model names and network issues become friendly messages. |
| **Cloud-friendly** | Streamlit Community Cloud secrets (`st.secrets["GEMINI_API_KEY"]`), no local database server, no persisted user data. |

---

## 2. High-Level Architecture

```mermaid
flowchart TB
    subgraph UI["app.py (Streamlit UI)"]
        SB[Sidebar: ALL_SCHEMES_FINAL.pdf upload, sliders, Clear Chat, cost card]
        MAIN[Main: hero, doc strip, chat bubbles, 5-field scheme cards/table, sources]
    end

    subgraph CORE["RAG core"]
        LANG[language.py<br/>Tanglish/English + switch commands + chunk classification]
        PROF[profile.py<br/>rule 6 intake + extraction + build_profile_query]
        PIPE[pipeline.py<br/>build_pipeline]
        DOC[document_processor.py<br/>PyMuPDF + chunking]
        EMB[embeddings.py<br/>Gemini / Sentence-Transformers]
        VS[vector_store.py<br/>ChromaDB / NumPy fallback]
        ENG[rag_engine.py<br/>search + guardrails + LLM call + grounding + cleanup + language check/retry]
        PR[prompts.py<br/>Scheme Finder AI prompt + schema + language correction builder]
        CT[cost_tracker.py<br/>tokens → USD → INR]
        CFG[config.py<br/>constants + PDF lock + prices + PROFILE_MIN_TOP_K]
    end

    GEMINI[(Google Gemini API<br/>embeddings + generation)]
    PDF[(data/ALL_SCHEMES_FINAL.pdf<br/>or upload with the exact name)]

    SB --> PIPE
    MAIN --> LANG
    MAIN --> PROF
    MAIN --> PIPE
    PDF --> DOC --> PIPE
    PIPE --> EMB --> GEMINI
    PIPE --> VS
    PIPE --> ENG
    MAIN --> ENG
    LANG --> ENG
    PROF --> ENG
    ENG --> EMB
    ENG --> VS
    ENG --> PR
    ENG --> GEMINI
    MAIN --> CT
    CFG -.-> CORE
    CFG -.-> UI
```

**Component summary**

| Layer | File | Responsibility |
|---|---|---|
| UI | `app.py` | Session state, single-PDF lock, sidebar, onboarding/policy error, indexing status, chat rendering, language switching, profile intake orchestration, 5-field scheme cards, table, source chunks, cost card, chat export, friendly error mapping. |
| Language rules | `src/language.py` | Tanglish/English detection, explicit switch-command regexes (`"English la sollu"`, `"Tamil la sollu"`, `"Answer in English"`, …), `LanguageDecision`, `decide_language()`, `is_language_switch_only()`. **Chunk classification** (`has_tamil_script`, `tanglish_marker_hits`, `is_tanglish_chunk`, `chunk_language`) for profile retrieval language preference. |
| Profile rules | `src/profile.py` | Rule 6: `is_profile_intent()`, `Profile`, deterministic `extract_profile()` (gender/age/occupation), bilingual question text, profile prompt block, `build_profile_query()` with Tamil Nadu + occupation terms, recommendation caption. |
| Orchestration | `src/pipeline.py` | `build_pipeline()` wires extraction → chunking → embedder → vector store → engine → embeddings → storage. Passes `document_chunks` to `RAGEngine` for neighbour expansion. |
| Ingestion | `src/document_processor.py` | PyMuPDF page extraction, text cleaning, page-aware 500/50 chunking, friendly document errors. |
| Embeddings | `src/embeddings.py` | `BaseEmbedder` interface; `GeminiEmbedder` (primary) and `SentenceTransformerEmbedder` (optional). |
| Storage / search | `src/vector_store.py` | `VectorStore` protocol; `ChromaVectorStore` (ephemeral, cosine) and `NumpyVectorStore` fallback. |
| Retrieval + generation | `src/rag_engine.py` | Query embedding, Top-K search, threshold gate, prompt assembly, Gemini call with JSON schema, JSON parsing, fallback enforcement, missing-label localisation, **scheme-name cleanup** (`clean_scheme_name`), **output-language check + 1 corrective rewrite** (`find_wrong_language_fields`, `build_language_correction` with `tamil_words`), scheme-name grounding check, profile cap-3, token usage extraction, **profile retrieval** (`_profile_retrieval`, `_expand_profile_neighbors`). |
| Prompts | `src/prompts.py` | Scheme Finder AI `SYSTEM_PROMPT`, ordered `RESPONSE_SCHEMA`, `format_context()`, `build_user_prompt(context, question, language, profile, correction)`, `build_language_correction(language, issues, *, tamil_words=())`. |
| Cost | `src/cost_tracker.py` | `TokenUsage` and `CostTracker` dataclasses; chat + embedding cost maths; INR conversion. |
| Config | `src/config.py` | Central constants, exact fallback phrase, single-PDF lock (`ALLOWED_PDF_FILENAME`, `is_allowed_pdf_filename()`), language constants, profile cap, `PROFILE_MIN_TOP_K=5`, model catalog and price table, env helpers. |
| Utilities | `src/utils.py` | `clean_text`, `normalize_for_match`, `estimate_tokens`, `format_inr`, `truncate`, `redact`, retry helper. |
| Demo fixture | `scripts/create_sample_pdf.py`, `data/sample_tn_schemes.pdf` | Regenerates the synthetic demo handbook used only by tests / optional local practice. It is **not** auto-loaded by the app and is **not** the 80-scheme `ALL_SCHEMES_FINAL.pdf`. |

---

## 3. Data Flow

### 3.1 Single-PDF lock (`resolve_source` in `app.py`)

At the top of every run:

1. If a file is uploaded in the sidebar, its filename must match `ALL_SCHEMES_FINAL.pdf` (case-insensitive, path stripped) via `config.is_allowed_pdf_filename()`. Any other PDF returns `PDF_POLICY_MESSAGE` (`Only ALL_SCHEMES_FINAL.pdf allowed...`) and is **not** indexed.
2. If nothing is uploaded, the bundled `data/ALL_SCHEMES_FINAL.pdf` is used automatically when it exists.
3. Otherwise there is no source: the onboarding card shows **`First PDF upload pannunga`** and any question gets the same message.

### 3.2 Indexing (once per PDF / embedding backend)

Triggered when `ALL_SCHEMES_FINAL.pdf` first appears/changes (new upload or new `data/` file) or the embedding backend changes.

| Step | Where | What happens |
|---|---|---|
| 1. Read PDF | `_extract_pages()` in `document_processor.py` | `pymupdf.open(stream=bytes, filetype="pdf")`. Rejects empty, corrupt, password-protected, page-less PDFs and PDFs with fewer than 30 extracted characters (scanned/image-only). Each page is read with `page.get_text("text", sort=True)` and cleaned. |
| 2. Chunk | `chunk_page_text()` / `process_pdf()` | Each page is split independently into windows of `CHUNK_SIZE = 500` characters, advancing by `end - 50` (`CHUNK_OVERLAP = 50`). Before cutting, the window is snapped back to the last space/newline if that boundary lies within the final 100 characters (avoids cutting words mid-way). Every `Chunk` keeps `page`, global `chunk_index`, `char_start`, `char_end` and a deterministic `chunk_id` (`<sha12>-p<page>-c<index>`). |
| 3. Prepare embedder | `create_embedder()` | `gemini` → `GeminiEmbedder(api_key, model="gemini-embedding-001", dimension=768)`; `sentence-transformers` → local model. |
| 4. Create vector store | `build_vector_store([], [], collection_name)` | ChromaDB `EphemeralClient` collection named `schemes_<sha16>_<gem\|st>` with cosine space and `embedding_function=None`; falls back to `NumpyVectorStore` on any failure. |
| 5. Create engine | `RAGEngine(...)` | Constructed **before** embeddings are requested so a missing API key fails fast before spending embedding quota. **Passes `document_chunks` for profile neighbour expansion.** |
| 6. Embed chunks | `embedder.embed_documents(texts)` | Batches of 50, `task_type="RETRIEVAL_DOCUMENT"`, `output_dimensionality=768`, vectors L2-normalised. Reports progress to the Streamlit status widget. Token counts are collected from Google's per-embedding `statistics.token_count`, falling back to `estimate_tokens()`. (`auto_truncate` is deliberately not sent: the Gemini Developer API rejects it with a 400 error.) |
| 7. Store vectors | `store.add(chunks, embeddings)` | Each record stores id, text, `{"page", "chunk_index"}` metadata and the embedding vector. |
| 8. Update session | `ensure_pipeline()` in `app.py` | Saves pipeline + signature (`sha256(pdf_bytes + "\|" + backend + "\|500\|50")`), calls `reset_conversation()` (clears chat, profile and language state), records embedding cost in `CostTracker`, and the UI shows **"Total Chunks Created: X"** and **"✅ Embeddings Done"**. |

Failure at any step is caught in `ensure_pipeline()`, stored as a friendly message in `session_state.pipeline_error` (raw detail redacted), and the UI offers **🔄 Retry indexing**.

### 3.3 Question answering (per message)

| Step | Where | What happens |
|---|---|---|
| 1. Language decision | `decide_language()` in `src/language.py`, called by `handle_question()` | Priority: (a) explicit switch command (`"English la sollu"`, `"Tamil la sollu"`, `"Answer in English"`, bare `"English"`/`"Tamil"`, …); (b) Tamil Unicode script or Romanised-Tamil markers → `tanglish`; (c) short language-neutral profile replies (`35`, `35, student`) inherit the previous turn's language, except clearly English profile words (`Male, 35, Farmer`) → `english`; (d) other English text → `english`. The result is stored in `preferred_language`. |
| 2. Gate | `handle_question()` in `app.py` | No pipeline → chat bubble shows `"First PDF upload pannunga"` (or an indexing error hint) and stops. |
| 3. Profile intake (rule 6) | `is_profile_intent()`, `extract_profile()`, `Profile.merge()`, `profile_questions_text()` | Trigger phrases like `"Enakku enna scheme kedaikum?"` (or English equivalents) start profile mode: any details already in the message are extracted, missing fields are asked locally (zero LLM tokens, in the answer language). While profile mode is active, replies are merged into the profile; once complete, the flow continues to retrieval with `recommendation_profile`. A standalone language command during intake re-asks the remaining questions in the new language. An unrelated scheme question cancels intake. |
| 4. Standalone language switch | `handle_question()` | A command-only turn (`"English la sollu"` / `"Tamil la sollu"`) re-answers `state.last_question` in the requested language — including re-running a profile recommendation when `state.last_profile` exists. With no previous question, a local acknowledgement is shown (no LLM call). |
| 5. Embed query | `GeminiEmbedder.embed_query()` | `task_type="RETRIEVAL_QUERY"`, same 768-dim model and normalisation. The embedded text is `retrieval_query`: the user question normally; an English profile query (`build_profile_query(profile)`) for profile matching; the previous question for a language-switch re-answer. |
| 6. Retrieve | `store.search(query_vector, top_k)` | **Normal questions:** Top-K nearest chunks by cosine similarity (`k` clamped to 1–5). **Profile mode:** `_profile_retrieval()` searches a wider pool (`pool_size = min(total, max(search_k * 4, search_k + 10))`, `search_k = max(top_k, PROFILE_MIN_TOP_K=5)`), filters by threshold, prefers chunks in the answer language (`same + other` up to `search_k`), then expands with previous/next same-page chunks from `document_chunks` (deduped, anchor score reused). Chroma returns `1 - distance`; NumPy computes `matrix @ query`. |
| 7. Threshold gate | `RAGEngine.answer()` | Keep chunks with `score >= similarity_threshold` (default 0.25). If **none** survive: return fallback immediately with `called_llm=False`, `sources=[]`, and a note showing the best similarity score. No LLM tokens are spent. |
| 8. Build context + prompt | `format_context()` + `build_user_prompt(context, question, language, profile, correction)` | Only the surviving chunks are formatted as `[Source k \| Page n]` blocks, truncated to `MAX_CONTEXT_CHARACTERS = 12,000`. The prompt contains an explicit `ANSWER LANGUAGE: Tanglish` or `ANSWER LANGUAGE: English` block, an optional `USER PROFILE` block (profile recommendations only), `CONTEXT:` and `USER QUESTION:`. **If a corrective rewrite is needed, `correction` from `build_language_correction(..., tamil_words=...)` is appended.** Chat history is **not** included. |
| 9. Generate | `RAGEngine._generate()` | `models.generate_content` with `system_instruction=SYSTEM_PROMPT`, `temperature` (slider), `max_output_tokens` (slider), `response_mime_type="application/json"`, `response_schema=RESPONSE_SCHEMA`. No `thinking_config` is sent: the default Flash-Lite models do not emit thought tokens, and current models reject `thinking_budget=0` with 400 INVALID_ARGUMENT (live-tested). Thought tokens reported by any model are still read from `usage_metadata` and billed as output. Transient errors (429/5xx/timeouts) are retried up to 3 times with 2 s and 4 s backoff. |
| 10. Parse + guard | `parse_json_response()`, fallback enforcement, `localize_missing_label()`, `clean_scheme_name()`, `is_grounded()`, `_language_issues()` | Non-JSON responses are handled explicitly (see §5). `found=false` or a fallback phrase inside the answer forces the exact fallback string and empty scheme list. Missing / `"Not mentioned…"` / `"Document la illa"` labels are normalised to the answer language. **Scheme names are cleaned** (`clean_scheme_name` strips asterisks/backticks, leading numbering/bullets, quotes/punctuation, collapses whitespace, preserves trailing `(TN)`). **Output-language check:** `_language_issues()` runs `find_wrong_language_fields()` on prose fields (stripping URLs/emails to avoid false positives). If any field is in the wrong language or copied from the other-language CONTEXT, **one corrective rewrite** is attempted with `build_language_correction(lang, issues, tamil_words=_tamil_script_words(parsed))` quoting any Tamil-script words found. If the rewrite still fails the check, a warning is shown. Each scheme's name must be grounded in the context, otherwise it is dropped with a warning. Profile results are capped at 3 grounded schemes. Empty answers with no schemes also become the fallback. |
| 11. Account | `CostTracker.add_chat()` | Prompt + candidate + thought tokens are priced using the active model's rates; the delta cost is stored in the message metadata. |
| 12. Render | `render_answer_body()` | `info` / `profile_question` / `error` records render as text/warning. For answers: optional profile caption (`recommend_intro`), friendly summary, exact 5-line scheme cards (`scheme_as_text`), collapsible table + raw JSON; fallback card with localised subtext; warning caption; **📚 Source chunks used** expander with **`Source: Page X`** per chunk; meta caption (`🌐 language`, Top-K, model, tokens, ₹, latency). |

---

## 4. Data Model

```text
PageText          (page_number, text)
Chunk             (chunk_id, text, page, chunk_index, char_start, char_end)   # frozen
ProcessedDocument (filename, sha256, pages, chunks, total_characters)

RetrievedChunk    (chunk_id, text, page, chunk_index, score)                  # frozen
TokenUsage        (prompt_tokens, output_tokens, thoughts_tokens)             # frozen
SchemeInfo        (scheme_name, benefits, eligibility, documents_needed, how_to_apply)
RAGAnswer         (found, answer, schemes, sources, usage, model, best_score,
                   warning, raw, called_llm, grounded, language)

LanguageDecision  (language, explicit_command, command_only)                  # frozen
Profile           (gender, age, occupation)                                   # mutable dataclass

Pipeline          (document, embedder, store, engine, embedding_tokens)
```

`SchemeInfo` fields are in the **required answer order**: Scheme Name, Benefit, Eligibility, Documents Needed, How to Apply. Missing values become `"Document la illa"` in Tanglish or `"Not mentioned in document"` in English; `localize_missing_label()` also fixes a model that copies the wrong-language label.

`RAGAnswer.to_record()` is the only form of an answer kept in `st.session_state.messages`: a plain dict (no SDK objects), so Streamlit can safely keep it across reruns. The UI record adds `role`, `kind` (`answer` / `error` / `info` / `profile_question`), `question`, `effective_question`, `language`, `profile` (for profile recommendations) and `meta` (`top_k`, `temperature`, `max_output_tokens`, `threshold`, `model`, `language`, `profile_mode`, `tokens`, `cost_inr`, `elapsed_s`).

---

## 5. Guardrails (Defence in Depth)

| # | Layer | Implementation | Stops |
|---|---|---|---|
| 1 | Single-PDF lock | `resolve_source()` + `config.is_allowed_pdf_filename()`: only `ALL_SCHEMES_FINAL.pdf` is ever indexed; other filenames show `PDF_POLICY_MESSAGE` and make no API call. | Answers leaking in from some other document the user expected to upload. |
| 2 | Similarity threshold | `RAGEngine.answer()` drops chunks with `score < threshold`; if none remain, no LLM call. | Off-topic questions, wasted tokens, "creative" answers from weak matches. |
| 3 | Closed context | Prompt contains only formatted Top-K chunks (≤ 12,000 chars). No full PDF, no web, no chat history. Only collected profile details and the previous question (for a language-switch re-answer) are reused. | Outside knowledge leaking into the answer. |
| 4 | Strict system prompt | `SYSTEM_PROMPT` opens with the Scheme Finder AI persona (`"Scheme Finder AI" - India + Tamil Nadu Government Schemes Expert.`) and the exact original line `You are a helpful Government Scheme Assistant. Answer ONLY from given context. Do not add extra info.` It then states the single-PDF source (21 pages, 91 chunks, 80 schemes: 60 Central + 20 Tamil Nadu, Tamil + English), forbids outside facts and invented amounts/dates/websites, demands the exact fallback, the 5-field order, friendly tone, language rules and profile best-3 behaviour. | Model improvising amounts, dates, websites, eligibility or documents. |
| 5 | Explicit answer-language block | Every user prompt begins with `ANSWER LANGUAGE: Tanglish` or `ANSWER LANGUAGE: English` plus no-mixing rules; server-side `localize_missing_label()` normalises missing-field labels. | Mixed Tanglish/English answers. |
| 6 | Low temperature + no thinking config | Default `0.2`; no `thinking_config` (Flash-Lite emits no thought tokens). | Randomness and unnecessary reasoning tokens. |
| 7 | Structured JSON schema | `response_mime_type="application/json"` + ordered `RESPONSE_SCHEMA` (`found`, `answer`, `schemes[scheme_name, benefits, eligibility, documents_needed, how_to_apply]`). | Unstructured rambling; guarantees the required five fields and their order. |
| 8 | Server-side fallback enforcement | If `found` is not truthy, or the answer contains the fallback phrase, or answer+schemes are empty → `found=False`, exact `FALLBACK_ANSWER`, no schemes. | Model saying `found=true` with no real content, or paraphrasing the fallback. |
| 9 | Scheme-name cleanup | `clean_scheme_name()` before grounding and display: strips asterisks/backticks, leading numbering/bullets, quotes/punctuation, collapses whitespace, preserves trailing `(TN)`. | Model returning `*3. SCHEME NAME*` or numbered scheme names in the output. |
| 10 | Scheme-name grounding check | `is_grounded(name, context)`: normalized name substring in normalized context, or ≥ 60 % of significant words (length ≥ 3, stopwords removed) present. | Invented or renamed schemes appearing in the table. |
| 11 | Output-language check + 1 corrective rewrite | `_language_issues()` runs `find_wrong_language_fields()` (stripping URLs/emails first). If issues found, one rewrite with `build_language_correction(..., tamil_words=_tamil_script_words(parsed))` quoting offending Tamil-script words. If still wrong after rewrite, warning shown. | Model answering in the wrong language or copying from the other-language CONTEXT copy. |
| 12 | Profile cap | If a profile was supplied, grounded schemes beyond the first 3 are removed (maximum **best 3**). | Model listing more than 3 schemes for `"Enakku enna scheme kedaikum?"`. |
| 13 | UI safety | Fallback card hides scheme output; `kind="info"`/`"profile_question"` records render as plain Markdown; warnings are shown as captions; API keys redacted with `redact()`. | Confusing output, secret leakage. |

**Edge case — non-JSON model output.** If Gemini ignores JSON mode and returns plain text, the app does not trust it silently. If the text contains the fallback phrase, it returns the exact fallback. Otherwise it displays the text with an explicit warning and records `grounded=False` (covered by `test_non_json_response_is_returned_as_raw_text_with_warning`). Under `response_mime_type="application/json"` + schema this path should be effectively unreachable, but handling it keeps the app from crashing. If a stricter fail-closed policy is desired, return `fallback_answer(...)` in that branch instead.

**Edge case — `MAX_TOKENS` finish reason.** If the response was truncated, the answer is still parsed and shown, with a warning suggesting raising the Max Tokens slider (especially relevant when 3 profile-matched schemes are requested).

---

## 6. Streamlit Session State & Re-indexing Rules

`st.session_state` keys:

| Key | Purpose |
|---|---|
| `messages` | List of user/assistant record dicts shown in the chat and exported to Markdown (`role`, `kind`, `content`, plus answer fields). |
| `pending_question` | Question submitted by an example button or `st.chat_input`, consumed once at the top of the next run. |
| `pipeline` | Active `Pipeline` (document, embedder, vector store, engine). `None` until a PDF is indexed. |
| `doc_signature` | `sha256(pdf_bytes + "\|" + embedding_backend + "\|500\|50")` — identifies the active index. |
| `pipeline_error` | `{"message", "detail"}` when the last indexing attempt failed. |
| `cost` | Session `CostTracker`, initialised with `usd_to_inr`. |
| `preferred_language` | Answer language of the most recent turn (`"tanglish"` / `"english"`); used as the fallback for ambiguous profile replies. |
| `last_question` | Effective question of the last LLM answer; reused when the user sends a standalone language-switch command. |
| `last_profile` | Profile dict of the last profile-based answer (or `None`); reused for a language-switch re-answer of a recommendation. |
| `profile_active` | `True` while the 3-question profile intake is waiting for details. |
| `profile` | Dict `{gender, age, occupation}` being collected. |
| `profile_trigger_question` | Original trigger message, used as the effective question when intake completes. |
| Widget keys | `pdf_uploader`, `embedding_backend`, `chat_model`, `similarity_threshold`, `clear_chat`, `export_chat`, `reset_cost`, `retry_index`, `example_0..3`. |

Rules:

- **Re-index** when the signature differs (new `ALL_SCHEMES_FINAL.pdf` content, new embedding backend). Re-indexing calls `reset_conversation()` (clears messages, profile state, `last_question`, `last_profile`, `preferred_language`), resets `pending_question`, and adds embedding cost.
- **No re-index** when only the chat model changes: `pipeline.engine.model` is updated in place.
- **Removing the PDF** (no upload and no `data/ALL_SCHEMES_FINAL.pdf`) clears the pipeline, signature and error so the app never answers from an invisible document.
- **Policy error**: an upload with a different filename is rejected; the onboarding card shows the policy error and nothing is indexed (a valid `data/` PDF, if present, is not used while the bad upload is selected).
- **Clear Chat** calls `reset_conversation()`: clears messages, profile state and language context but keeps the index and cost totals.
- **Pending question flow**: clicks/inputs set `pending_question` and trigger a rerun; the next run pops it and calls `handle_question()`, so example buttons and chat input share one code path.
- **Sidebar slots**: `cost_slot` and `doc_slot` are placeholders created during sidebar rendering and filled later in the run, so the cost card and document card always reflect the latest values without being defined before the main content.
- **No API caching**: `Pipeline` deliberately isn't wrapped in `st.cache_resource`; the index is per session and holds large lists of vectors, which keeps memory scoped to active sessions and avoids cross-user state.

---

## 7. Language Rules & Profile Flow (Rule 6)

### 7.1 Language decision (`src/language.py`)

- **Explicit command wins.** `detect_language_command()` recognises `"English la sollu"`, `"Tamil la sollu"`, `"Tanglish la sollu"`, `"Answer in English"`, `"In Tamil please"`, `"Can you tell me in English?"`, bare `"English"`/`"Tamil"`/`"Tanglish"`, and Tamil-script `"தமிழ் சொல்லு"`. If several appear, the last one wins.
- **No false positives.** Patterns are anchored on command verbs/prepositions (`sollu`, `kudu`, `pannunga`, `answer`, `in`, `to`, …) so `"Tamil Nadu scheme for women?"` and `"English medium students ku scheme iruka?"` are treated as normal questions.
- **Standalone commands.** `is_language_switch_only()` strips the command and filler words; if nothing remains, the turn is command-only. `handle_question()` then re-answers `last_question` in the new language. A message like `"English la sollu, enakku veedu scheme iruka?"` is a normal question answered in English.
- **Auto detection.** Tamil Unicode script or any high-signal Romanised-Tamil marker (`enakku`, `enna`, `iruku`, `kedaikum`, `venum`, `pannunga`, …) → Tanglish. English loanwords common to both (`scheme`, `scholarship`, `student`, `business`, `farmer`, `loan`) are deliberately **not** markers.
- **Profile replies.** Short neutral replies (`35`, `student`, `35, student`) inherit `preferred_language`; clearly English profile words (`Male`, `Female`, `Farmer`, `Employed`, `age`, `years`, `job`, …) switch to English; clearly Tanglish words (`Aan`, `Pen`, `Vivasayi`, `Velai`, …) switch to Tanglish.
- **Server-side enforcement.** The chosen language is sent as an explicit `ANSWER LANGUAGE` block in every user prompt, and `localize_missing_label()` rewrites wrong-language missing-field labels after parsing.

### 7.2 Chunk language classification (used by profile retrieval)

- `has_tamil_script(text)` — any Tamil Unicode character (`\u0B80-\u0BFF`).
- `tanglish_marker_hits(text)` — whole-token Romanised-Tamil markers after stripping scheme headings (`\*[^*\n]*\*`).
- `is_tanglish_chunk(text)` — True if Tamil script present **or** ≥ 2 Tanglish markers in stripped text.
- `chunk_language(text)` — returns `TANGLISH` or `ENGLISH`.
- **Real PDF:** 44 Tanglish chunks, 47 English chunks. Only one chunk (i52, page 13) contains a Tamil-script word (`Thையல்` in PM VISHWAKARMA eligibility).

### 7.3 Profile intake (`src/profile.py` + `handle_question` in `app.py`)

1. `is_profile_intent(question)` matches `"Enakku enna scheme kedaikum?"` and variants (`enaku`, `entha`, `kidaikum`, `iruku`, …) plus English equivalents (`What schemes can I get?`, `Which schemes am I eligible for?`, `Suggest schemes for me`, …). Ordinary questions like the 3 original examples do **not** trigger it.
2. On trigger, `extract_profile()` pulls any gender / age / occupation already in the message; remaining fields are asked via `profile_questions_text(profile, language)`:
   - Tanglish: `Aan / Pen?`, `Vayasu enna?`, `Student / Vivasayi / Business / Velai?`
   - English: `Male / Female?`, `What is your age?`, `Student / Farmer / Business / Employed?`
3. Each reply is a normal chat turn. Extraction is deterministic regex logic: gender words (`aan`, `pen`, `male`, `female`, …), age (`age 35`, `35 years`, `vayasu 35`, or a standalone number 1–120 — class numbers like `12th` are ignored), occupation patterns (`student/college/padik…`, `vivasayi/farmer/agriculture`, `business/shop/vyabaram`, `velai/job/employed/worker`; `self employed` maps to business).
4. Details are merged into `state.profile`. If fields are still missing, only the missing questions are asked again. A standalone language command during intake re-asks the remaining questions in the new language. If the reply contains no profile detail and looks like a new scheme question (≥ 4 words and a scheme keyword), intake is cancelled and the question is answered normally.
5. When the profile is complete: `profile_active=False`, `retrieval_query = build_profile_query(profile)` (an English query combining gender, age, occupation terms, **always "Tamil Nadu"**, and for working women: "working women hostel mahila savings"), `effective_top_k = max(top_k, config.PROFILE_MIN_TOP_K)` (5), and the engine receives `profile=...`. The prompt includes a `USER PROFILE` block asking for the best 3 schemes from CONTEXT; the server caps `schemes` at 3. If the context has no suitable scheme, the normal fallback applies.
6. Profile questions cost zero tokens; only the final recommendation calls Gemini. `last_profile` remembers the profile so `"English la sollu"` / `"Tamil la sollu"` after a recommendation re-runs it in the other language.

### 7.4 Profile retrieval details (`src/rag_engine.py::_profile_retrieval`)

```python
search_k = max(top_k, PROFILE_MIN_TOP_K)           # at least 5
pool_size = min(total, max(search_k * 4, search_k + 10))
pool = store.search(query_vector, pool_size)
candidates = [c for c in pool if c.score >= threshold]

same = [c for c in candidates if chunk_language(c.text) == language]
other = [c for c in candidates if chunk_language(c.text) != language]
chosen = (same + other)[:search_k]

return _expand_profile_neighbors(chosen), best_score
```

`_expand_profile_neighbors` adds the previous/next same-page chunk of every anchor (from `document_chunks`, deduped, anchor score reused). This ensures split scheme entries (heading + fields across chunks) arrive complete.

### 7.5 Profile query builder (`src/profile.py::build_profile_query`)

```
"Government scheme for"
+ gender terms (male: "male boy men"; female: "female girl women women welfare")
+ "age {age} years"
+ "Tamil Nadu"
+ occupation terms:
  - student: "student scholarship college education monthly money free laptop skill training loan"
  - farmer: "farmer agriculture farming land crops subsidy loan insurance pension"
  - business: "business shop small business loan mudra startup vendor"
  - employed: "employed job salary labour pension insurance loan worker"
+ working-woman extras: "working women" + "working women hostel mahila savings"
```

---

## 8. Cost Tracking

```text
chat_cost_usd      = prompt_tokens / 1e6 * input_rate
                    + (candidate_tokens + thought_tokens) / 1e6 * output_rate
embedding_cost_usd = embedding_tokens / 1e6 * embedding_rate
total_cost_inr     = (Σ chat_cost_usd + Σ embedding_cost_usd) * usd_to_inr
total_tokens       = chat prompt + chat output (incl. thoughts) + embedding tokens
```

- Rates live in `config.CHAT_MODELS` and `config.EMBEDDING_PRICE_USD_PER_MTOK`.
- `USD_TO_INR` comes from secrets/env, default `88.0`.
- `format_inr()` shows 4 decimals below ₹0.01 and 3 decimals below ₹1 so small per-question costs stay visible.
- Embedding token counts use Google's `statistics.token_count` when present, else `ceil(len(text) / 4)`.
- Local turns (profile questions, language switch acknowledgement, wrong-filename/no-PDF rejection, threshold-gate fallback) add no chat cost; a language-switch re-answer is a normal chat call.
- The tracker is informational, not a billing system. It resets on page reload and via *Reset cost tracker*.
- **Reference from the latest live check (real `ALL_SCHEMES_FINAL.pdf`, cached real embeddings + real Gemini chat):** 11 chat calls, 48,572 total tokens, ₹1.7407. Earlier real-embedding run: 21 pages / 91 chunks / 10,020 embedding tokens, 10 chat calls / 39,236 tokens / ₹1.3767.

---

## 9. Error Handling & Retries

| Situation | Detection | User sees |
|---|---|---|
| No PDF loaded | `pipeline is None` in `handle_question()` | `First PDF upload pannunga` |
| Wrong PDF filename uploaded | `resolve_source()` + `is_allowed_pdf_filename()` | `Only ALL_SCHEMES_FINAL.pdf allowed...` (policy error card, nothing indexed) |
| Invalid/corrupt PDF | PyMuPDF open fails → `DocumentProcessingError` | "PDF open panna mudiyala…" |
| Password-protected PDF | `document.needs_pass` | "Password protected PDF…" |
| Scanned/image PDF | extracted chars < 30 | "PDF la text kedaikkala. Scanned PDF ah irundha OCR…" |
| Missing API key | `GeminiEmbedder` / `RAGEngine` init | "GEMINI_API_KEY kedaikkala…" + sidebar warning before any upload |
| Auth error (401/403) | `friendly_error()` | "Gemini API key problem…" |
| Quota / rate limit (429) | `friendly_error()` | "Gemini quota mudinjiduchu (429)…" |
| Wrong model (404) | `friendly_error()` | chat model vs embedding model message |
| Timeout / 5xx | retried 3× with backoff, then `friendly_error()` | "Gemini API konjam busy ah irukku…" |
| Empty/blocked response | no text → `RAGError` | "Gemini empty response kuduthuchu (safety filter ah irukalam)…" |
| Embedding backend missing | `EmbeddingError` | optional install hint or switch to Gemini |
| ChromaDB unavailable | exception in `ChromaVectorStore.__init__` | silent automatic fallback to NumPy; sidebar shows the active backend |
| Unexpected exception | broad `try/except` in `ensure_pipeline()` and `handle_question()` | generic friendly message + redacted technical details expander |

All error paths append a normal chat message (kind `error`) or set `pipeline_error`; none of them re-raise into Streamlit, so the UI keeps running.

---

## 10. Configuration & Secrets

- **Secrets resolution order** (`get_secret()` in `app.py`): `st.secrets["NAME"]` → `os.environ["NAME"]` (populated from `.env` by `python-dotenv` in `config.py`) → default.
- **Local options**: `.env` or `.streamlit/secrets.toml` (copy from the provided `.example` files). Both are git-ignored.
- **Streamlit Cloud**: paste `GEMINI_API_KEY` and optionally `USD_TO_INR` into App settings → Secrets.
- **Redaction**: `redact(text, API_KEY)` replaces the key with `***` before any error is logged to the UI or shown in technical details.
- **Rule constants** in `src/config.py`: `ALLOWED_PDF_FILENAME`, `ALLOWED_PDF_SCHEME_COUNT`, `CENTRAL_SCHEME_COUNT`, `TAMIL_NADU_SCHEME_COUNT`, `PROFILE_SUGGESTION_COUNT`, `PROFILE_MIN_TOP_K`, `TANGLISH_LANGUAGE`, `ENGLISH_LANGUAGE`, `DEFAULT_RESPONSE_LANGUAGE` — changing them updates prompt, UI copy and tests together.

---

## 11. Testing Strategy

| File | Focus | Uses real API? |
|---|---|---|
| `tests/test_document_processor.py` | Chunk size ≤ 500, exact 50-char overlap progression, short/empty pages, invalid overlap, multi-page page-number preservation, blank/corrupt PDF errors, **single-PDF filename lock** (`ALL_SCHEMES_FINAL.pdf` case-insensitive, path stripped; other names rejected), sample fixture indexability. | No |
| `tests/test_vector_store.py` | NumPy ranking & edge cases (k > count, zero query, mismatched lengths), Chroma cosine round-trip, factory fallback. | No |
| `tests/test_rag_engine.py` | Only Top-K chunks sent, Scheme Finder AI system prompt + exact strict sentence + single-PDF statement, Tanglish/English `ANSWER LANGUAGE` blocks, `USER PROFILE` block + best-3 cap, 5-field order, localised missing labels (including wrong-language label from the model), `found=false` → exact fallback, fallback phrase forces `found=false`, grounding removes invented schemes, threshold gate skips LLM, non-JSON / MAX_TOKENS warnings, JSON fence parsing, helper heuristics, **clean_scheme_name**, **find_wrong_language_fields** (both directions, scheme-name exclusion, verbatim, mixed-script, URL), **build_language_correction with tamil_words**, **retry loop**, **profile retrieval pool/preference/neighbours**, **strict normal top-K**. | No (fake client + fake embedder) |
| `tests/test_language.py` | Tanglish/English detection, `Tamil Nadu`/`English medium` not commands, explicit switch commands, profile replies inheriting previous language, `normalize_language`, **chunk classification** (has_tamil_script, tanglish_marker_hits, is_tanglish_chunk, chunk_language). | No |
| `tests/test_profile.py` | Profile intent triggers vs normal questions (including the 3 original examples), all-at-once and partial extraction, age vs class-number handling, merge/completeness, validation, bilingual question text, summary/prompt helpers, rule constants (`3`, `80`, `60`, `20`). | No |
| `tests/test_cost_tracker.py` | Thought tokens billed as output, chat cost maths, embedding cost totals, reset, formatting helpers, model catalog consistency. | No |
| `tests/test_app_smoke.py` | Streamlit `AppTest`: first load renders onboarding + `ALL_SCHEMES_FINAL.pdf` copy + no-PDF message + chat input; example question without PDF shows `"First PDF upload pannunga"` without exceptions; sidebar slider ranges, Clear Chat and 4 example buttons (`example_0..3`); Scheme Finder AI branding and removal of old demo-sample buttons. The two onboarding tests are skipped automatically if `data/ALL_SCHEMES_FINAL.pdf` is present. | No |

Run with `pip install -r requirements-dev.txt` then `python -m pytest`. **78 tests pass, 3 skipped** (onboarding tests skipped when real PDF is present) without any Gemini key.

**Live validation:** the full flow was additionally smoke-tested through Streamlit `AppTest` with a real Gemini key, using the **real `ALL_SCHEMES_FINAL.pdf`** (21 pages, 91 chunks, 10,020 embedding tokens, ChromaDB, `gemini-3.5-flash-lite`). Results:
- Q1 Tanglish house → 3 schemes, 2,581 tokens ₹0.1607
- English switch → 3 schemes, no Tanglish hits, 2,512 tokens ₹0.1536
- Tanglish switch back → 3 schemes, 2,583 tokens ₹0.1611
- Q2 Tanglish scholarship → 2 schemes, 2,491 tokens ₹0.1391
- Q3 Tanglish women → 3 schemes, 2,481 tokens ₹0.1371
- Q3b Mixed-script Tanglish → PM VISHWAKARMA, `Thaiyal` transliterated, no Tamil script, 2,354 tokens ₹0.0985
- Q4 English helpline → MISSION SHAKTI with 181, no Tanglish hits, 2,194 tokens ₹0.0850
- Q5 FIFA off-topic → exact fallback, 2,053 tokens ₹0.0604
- Q6 Tanglish profile flow with mid-flow English switch → deterministic questions; Q6d female 20 student EN → 3 schemes (PUDHUMAI PENN THITTAM, NAAN MUDHALVAN, TN FREE LAPTOP SCHEME), 7 sources, profile_mode True top_k 5, 3,171 tokens ₹0.1660; Q6e `Tamil la sollu` → same 3 fully Tanglish, 9 sources, 3,392 tokens ₹0.1701
- Q7a farmer male 35 EN → 3 schemes (PM-KISAN, PM FASAL BIMA YOJANA, PM KRISHI SINCHAYEE YOJANA), 5 sources, 2,720 tokens ₹0.1444
- UI checks all present; Costs: Session 1 35,832 tokens / 10 chat / 10,020 embedding / ₹1.4640; Session 2 12,740 tokens / 1 chat / 10,020 embedding / ₹0.2767; TOTAL 48,572 tokens, 11 chat, ₹1.7407
- Zero language retries/warnings in cached run.

An earlier live run with **real embeddings** indexed 21 pages / 91 chunks / 10,020 embedding tokens, 10 chat calls / 39,236 tokens / ₹1.3767.

---

## 12. Design Decisions & Trade-offs

| Decision | Why | Trade-off |
|---|---|---|
| Single-PDF lock by filename | Enforces rule 1 at the UI boundary: only `ALL_SCHEMES_FINAL.pdf` is indexed, so answers can never silently come from another document. Auto-loading from `data/` avoids re-uploading. | A user with a valid PDF under another name must rename it; the lock checks the name, not the 80-scheme content. |
| Persona + original strict line in `SYSTEM_PROMPT` | Satisfies both the Scheme Finder AI persona rule and the original brief's exact anti-hallucination sentence. | Slightly longer system prompt (small fixed token cost). |
| Rule-based language detection with explicit override | Deterministic, free, testable and private (no extra LLM call). Explicit `"English la sollu"` / `"Tamil la sollu"` always overrides. | Heavily mixed or unusual Tanglish phrasing can be misclassified; the answer-language block + localised labels still keep a single answer consistent. |
| Standalone switch re-answers `last_question` | Makes `"English la sollu"` / `"Tamil la sollu"` behave the way users expect after an answer, without chat history drifting into factual context. | Only the immediately previous question/profile is remembered. |
| Deterministic profile intake | The 3 rule-6 questions are fixed, so asking them locally saves tokens, is instant and is fully unit-testable. Only the final recommendation calls the LLM. | Extraction uses keyword regexes; unusual synonyms may be re-asked. |
| Profile retrieval `PROFILE_MIN_TOP_K=5` + wider pool + same-language preference + neighbour expansion | Ensures enough candidate chunks are retrieved and that the model sees complete scheme entries (split across chunks). Normal questions keep strict Top-K. | If the PDF has fewer than 3 genuinely matching schemes in those chunks, fewer (or the fallback) are returned rather than padding. |
| Gemini embeddings (`gemini-embedding-001`, 768-d) as default | One API key for both embeddings and chat; strong multilingual retrieval for Tanglish/Tamil queries against English text; no heavy local models on Streamlit Cloud. | Requires network + API quota; local embedding tests use fakes. |
| Sentence-Transformers optional | Lets users experiment fully offline / without a key. | ~1.5–2 GB install (PyTorch), slow cold start on cloud; not in `requirements.txt`. |
| Page-wise 500/50 character chunks | Matches the brief exactly; keeps page metadata exact for citations; word-boundary snap keeps readability. | Character counts are a rough proxy for tokens; very long words or tables may still split awkwardly. |
| ChromaDB primary + NumPy fallback | Chroma gives a real vector DB with metadata and cosine space; NumPy fallback guarantees the app still works if Chroma fails to install/start. | In-memory only; no persistence. NumPy fallback is O(N) linear scan (fine for handbooks of tens to hundreds of chunks). |
| FAISS not used | The brief allows ChromaDB **or** FAISS; Chroma integrates metadata (page numbers) directly. | If a reviewer expects FAISS specifically, note ChromaDB was chosen from the allowed alternatives. |
| Structured JSON output with ordered schema | Deterministic parsing into the five required fields in order; separates "not found" from "found". | Slightly more prompt tokens; needs tolerant parsing for code fences; 3 schemes can approach the default 800-token cap. |
| Server-side fallback enforcement + name cleanup + grounding + label localisation + output-language check/retry | Prompts alone cannot guarantee behaviour; post-processing is testable and deterministic. | Grounding is a heuristic on scheme names only; field text is still trusted from the LLM, and a valid scheme with a heavily paraphrased name could be dropped. |
| No chat history sent to the LLM | Prevents the model from answering from earlier turns (which could drift or mix documents) and keeps token cost low. Only profile state and the previous question (language switch) are reused. | No follow-up questions like "and its documents?" — each question must be self-contained. |
| Chat model switchable in Advanced settings | Cost/quality control (Flash-Lite is cheaper) and resilience if a model is unavailable. | Labels/prices are hardcoded and may drift from Google's current catalog. |
| No `st.cache_resource` on pipeline | Each session owns its in-memory index; avoids leaking one user's document vectors to another session in a shared deployment. | Re-embedding happens per session, which costs a small amount each time. |
| Friendly Tanglish error messages | Matches the target audience (Tamil Nadu students / citizens) and the brief's exact messages. | Error strings mix English and Tanglish by design (outside answer-language purity). |

---

## 13. Extension Points

- **Add OCR**: run `pytesseract`/`ocrmypdf` on pages whose `get_text()` is empty inside `_extract_pages()`, then keep the same chunking flow.
- **Persist the index**: replace `EphemeralClient` with `PersistentClient(path=...)` or a hosted Chroma server in `ChromaVectorStore.__init__`; the `VectorStore` protocol stays unchanged.
- **Add a provider**: implement `BaseEmbedder` (for a new embedding API) or subclass/replace the `_generate()` call in `RAGEngine`; `Pipeline` and UI need no changes.
- **Hybrid / metadata-filtered retrieval**: `RetrievedChunk` already carries `page` and `chunk_index`; Chroma `where` filters can be added to `search()`. Metadata such as `scheme_type` (Central / Tamil Nadu) could power filters.
- **Field-level grounding**: check numbers/amounts/dates/URLs in scheme cells and the `answer` against the retrieved context text (regex for ₹/Rs., years, URLs) to extend the name-only grounding check.
- **Reranking**: add a cross-encoder or LLM rerank step between Top-K retrieval and generation, especially useful for the profile best-3 flow.
- **More languages or stronger language purity**: extend `src/language.py` with additional marker sets, or add an optional post-generation language check that retries once when the wrong language is detected (now implemented as the output-language check + 1 rewrite).
- **Streaming answers**: switch to `generate_content_stream` if token-level streaming is desired; note that JSON schema mode currently favours a single parsed response.

---

## 14. Known Limitations

See the [Limitations & Honest Notes](../README.md#-limitations--honest-notes) section of the README. Key points: the real PDF is present (21p/91c/80s); no absolute hallucination guarantee; language detection and profile extraction are heuristic; language purity after one rewrite is best-effort; the synthetic demo PDF is not official data; text-based PDFs only; ephemeral in-memory vectors; hardcoded price estimates; FAISS not implemented; chunk splits may require neighbour expansion for complete scheme entries; real PDF has one mixed-script typo (`Thையல்`) handled by transliteration rules.