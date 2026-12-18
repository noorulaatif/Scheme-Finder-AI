"""AI Government Scheme Finder — Chat With Your Documents.

Streamlit front-end for the RAG pipeline:
    PDF -> PyMuPDF -> 500/50 chunks -> NVIDIA embeddings -> in-memory vector DB
    -> top-K semantic search -> NVIDIA LLM (strictly grounded) -> answer + sources

Run locally:  streamlit run app.py
"""

from __future__ import annotations

import hashlib
import html
import logging
import os
import time
from pathlib import Path
from typing import Any

import streamlit as st

from src import config
from src.cost_tracker import CostTracker
from src.language import (
    TANGLISH,
    LanguageDecision,
    decide_language,
    language_label,
    normalize_language,
)
from src.pipeline import Pipeline, build_pipeline
from src.profile import (
    Profile,
    build_profile_query,
    extract_profile,
    is_profile_intent,
    profile_questions_text,
    profile_summary,
    recommend_intro,
)
from src.utils import format_inr, format_number, redact

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("scheme_finder")

# ---------------------------------------------------------------------------
# Page config (must be the first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title=f"{config.APP_NAME} · {config.APP_TAGLINE}",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_DIR = Path(__file__).resolve().parent
DATA_PDF = APP_DIR / "data" / config.ALLOWED_PDF_FILENAME
ASSISTANT_AVATAR = "🏛️"
USER_AVATAR = "🧑"

EXAMPLE_QUESTIONS: list[str] = [
    "Enakku veedu kattanum, enna scheme iruku?",
    "12th mudichiten, enna scholarship kedaikum?",
    "Magalir ku enna scheme iruku?",
    "Enakku enna scheme kedaikum?",
]

# Required answer format order: Scheme Name, Benefit, Eligibility, Documents Needed, How to Apply.
SCHEME_COLUMNS: list[tuple[str, str]] = [
    ("scheme_name", "Scheme Name"),
    ("benefits", "Benefit"),
    ("eligibility", "Eligibility"),
    ("documents_needed", "Documents Needed"),
    ("how_to_apply", "How to Apply"),
]

PDF_POLICY_MESSAGE = (
    f"Only {config.ALLOWED_PDF_FILENAME} allowed. Vera PDF upload panna mudiyadhu — "
    f"{config.ALLOWED_PDF_FILENAME} ah upload pannunga (illa data/{config.ALLOWED_PDF_FILENAME} la vaikkalaam)."
)


# ---------------------------------------------------------------------------
# Secrets & session helpers
# ---------------------------------------------------------------------------
def get_secret(name: str, default: str | None = None) -> str | None:
    """Read st.secrets first (Streamlit Cloud), then environment variables.

    Equivalent to ``st.secrets["NVIDIA_API_KEY"]`` but tolerant of a missing
    secrets.toml (for example during local development with a .env file).
    """
    try:
        value = st.secrets[name]
        if value not in (None, ""):
            return str(value)
    except Exception:  # noqa: BLE001 - KeyError / StreamlitSecretNotFoundError
        pass
    value = os.getenv(name)
    return value if value not in (None, "") else default


API_KEY = get_secret("NVIDIA_API_KEY")
try:
    USD_TO_INR = float(get_secret("USD_TO_INR", str(config.DEFAULT_USD_TO_INR)) or config.DEFAULT_USD_TO_INR)
    if USD_TO_INR <= 0:
        USD_TO_INR = config.DEFAULT_USD_TO_INR
except (TypeError, ValueError):
    USD_TO_INR = config.DEFAULT_USD_TO_INR


def init_state() -> None:
    defaults: dict[str, Any] = {
        "messages": [],
        "pending_question": None,
        "pipeline": None,
        "doc_signature": None,
        "pipeline_error": None,
        "cost": CostTracker(usd_to_inr=USD_TO_INR),
        # Conversation helpers for language switching + profile intake.
        "preferred_language": config.DEFAULT_RESPONSE_LANGUAGE,
        "last_question": None,
        "last_profile": None,
        "profile_active": False,
        "profile": {"gender": None, "age": None, "occupation": None},
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_conversation() -> None:
    """Forget chat turns, profile state and language context (keeps the index)."""
    st.session_state.messages = []
    st.session_state.pending_question = None
    st.session_state.profile_active = False
    st.session_state.profile = {"gender": None, "age": None, "occupation": None}
    st.session_state.last_question = None
    st.session_state.last_profile = None
    st.session_state.preferred_language = config.DEFAULT_RESPONSE_LANGUAGE


def set_pending(question: str) -> None:
    st.session_state.pending_question = question


def resolve_source(uploaded: Any) -> tuple[bytes | None, str | None, str | None]:
    """Single-PDF lock: only ALL_SCHEMES_FINAL.pdf is used.

    Returns (pdf_bytes, filename, policy_error). If the user uploads a file
    with any other name, it is rejected instead of being indexed. When nothing
    is uploaded, the bundled ``data/ALL_SCHEMES_FINAL.pdf`` is used if present.
    """
    if uploaded is not None:
        if not config.is_allowed_pdf_filename(uploaded.name):
            return None, None, PDF_POLICY_MESSAGE
        return uploaded.getvalue(), Path(uploaded.name).name, None
    if DATA_PDF.exists():
        return DATA_PDF.read_bytes(), DATA_PDF.name, None
    return None, None, None


def friendly_error(exc: BaseException) -> str:
    text = redact(str(exc), API_KEY).lower()
    if any(m in text for m in ("api key", "api_key", "unauthenticated", "permission_denied", "permission denied", " 403", "401")):
        return "NVIDIA API key problem. NVIDIA_API_KEY correct ah irukka nu check pannunga."
    if any(m in text for m in ("429", "quota", "resource exhausted", "rate limit")):
        return "NVIDIA quota mudinjiduchu (429). Konjam neram wait pannunga illa billing enable pannunga."
    if "embedding" in text and ("404" in text or "not found" in text):
        return "NVIDIA embedding model kedaikkala (404). src/config.py la NVIDIA_EMBEDDING_MODEL check pannunga."
    if "404" in text or "not found" in text:
        return "Selected NVIDIA model kedaikkala (404). Advanced settings la vera model select pannunga."
    if "scanned" in text or "ocr" in text or "text kedaikkala" in text:
        return "PDF la text kedaikkala. Scanned PDF ah irundha OCR pannitu upload pannunga."
    if "password" in text:
        return "Password protected PDF. Password remove pannitu marubadiyum upload pannunga."
    if "sentence-transformers" in text or "local embedding" in text:
        return "Local embedding model load aagala. NVIDIA backend select pannunga illa requirements-optional.txt install pannunga."
    if any(m in text for m in ("timeout", "deadline", "connection", "unavailable", "503", "502", "504", "500")):
        return "NVIDIA API konjam busy ah irukku. Konjam neram kazhichu try pannunga."
    if "gemini" in text or "nvidia" in text:
        return "NVIDIA API la problem. Konjam neram kazhichu try pannunga."
    return "Edho oru unexpected problem. Konjam neram kazhichu try pannunga."


# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
CSS = """
<style>
:root {
  --brand: #0f5c4d;
  --brand-dark: #0b3d33;
  --teal: #0e7490;
  --ink: #0f172a;
  --muted: #5b6b7f;
  --line: #e3e9f2;
  --card: #ffffff;
}
.stApp {
  background:
    radial-gradient(1100px 520px at 8% -8%, #e2f5ee 0%, rgba(226,245,238,0) 60%),
    radial-gradient(900px 460px at 100% 0%, #e0f2fe 0%, rgba(224,242,254,0) 55%),
    #f6f8fb;
}
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1140px; padding-top: 1.6rem; padding-bottom: 7rem; }

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid var(--line); }
[data-testid="stSidebar"] .block-container { padding-top: 1.4rem; }
.side-brand { display: flex; align-items: center; gap: .65rem; margin-bottom: .25rem; }
.side-logo { font-size: 1.9rem; line-height: 1; }
.side-title { font-size: 1.12rem; font-weight: 800; color: var(--brand-dark); letter-spacing: -0.01em; }
.side-sub { font-size: .72rem; color: var(--muted); letter-spacing: .04em; text-transform: uppercase; }
.side-card {
  background: #f8fbfa; border: 1px solid #d9ebe4; border-radius: 14px;
  padding: .8rem .9rem; margin-top: .2rem;
}
.side-card .ok-line { font-weight: 700; color: #047857; font-size: .9rem; margin-bottom: .45rem; }
.side-card .row {
  display: flex; justify-content: space-between; gap: .6rem;
  font-size: .8rem; padding: .22rem 0; color: var(--muted);
}
.side-card .row b { color: var(--ink); text-align: right; }
.side-card .row b.wrap { word-break: break-word; max-width: 62%; }
.side-foot { color: #8a99ab; font-size: .72rem; line-height: 1.5; margin-top: .8rem; }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: .62rem; }
[data-testid="stSidebar"] hr { margin: .35rem 0; }
[data-testid="stSidebar"] .stSlider { padding-bottom: .1rem; }

/* ---------- Sidebar cost card ---------- */
.cost-head { display: flex; justify-content: space-between; align-items: baseline; margin: .1rem 0 .35rem 0; }
.cost-head b { font-size: .95rem; color: var(--brand-dark); }
.cost-head span { font-size: .7rem; color: var(--muted); text-transform: uppercase; letter-spacing: .05em; }
.cost-card {
  display: flex; gap: .5rem;
}
.cost-cell {
  flex: 1; background: #f0fdf9; border: 1px solid #c6ebdd; border-radius: 12px;
  padding: .5rem .65rem; min-width: 0;
}
.cost-cell span {
  display: block; font-size: .64rem; text-transform: uppercase; letter-spacing: .06em;
  color: #3f6f62; font-weight: 700; margin-bottom: .1rem;
}
.cost-cell b { font-size: 1.02rem; color: #065f46; word-break: break-word; }

/* ---------- Hero ---------- */
.hero {
  position: relative; overflow: hidden;
  background:
    radial-gradient(520px 240px at 92% -20%, rgba(45,212,191,.38) 0%, rgba(45,212,191,0) 70%),
    radial-gradient(420px 220px at 4% 120%, rgba(56,189,248,.30) 0%, rgba(56,189,248,0) 70%),
    linear-gradient(135deg, #0b3d33 0%, #0f5c4d 48%, #0e7490 100%);
  color: #ffffff; border-radius: 22px; padding: 1.7rem 1.9rem 1.6rem;
  box-shadow: 0 18px 42px rgba(11, 61, 51, .22);
  margin-bottom: 1.1rem;
}
.hero-pills { display: flex; flex-wrap: wrap; gap: .45rem; margin-bottom: .85rem; }
.pill {
  display: inline-block; padding: .22rem .65rem; border-radius: 999px;
  background: rgba(255,255,255,.13); border: 1px solid rgba(255,255,255,.26);
  font-size: .74rem; font-weight: 600; letter-spacing: .01em; color: #ecfdf5;
}
.hero h1 {
  font-size: clamp(1.65rem, 3.2vw, 2.3rem); font-weight: 800; letter-spacing: -0.025em;
  margin: 0 0 .45rem 0; color: #ffffff; line-height: 1.12;
}
.hero p { margin: 0; max-width: 760px; color: rgba(255,255,255,.88); font-size: .98rem; line-height: 1.55; }
.hero p b { color: #ffffff; }

/* ---------- Document stat strip ---------- */
.doc-strip { display: flex; flex-wrap: wrap; gap: .65rem; margin: .2rem 0 1rem 0; }
.stat {
  flex: 1 1 140px; background: var(--card); border: 1px solid var(--line);
  border-radius: 14px; padding: .68rem .85rem; box-shadow: 0 6px 18px rgba(15,23,42,.035);
  min-width: 0;
}
.stat.doc-stat { flex: 1.9 1 205px; }
.stat.doc-stat b { overflow-wrap: anywhere; }
.stat span {
  display: block; font-size: .67rem; text-transform: uppercase; letter-spacing: .075em;
  color: var(--muted); font-weight: 700; margin-bottom: .18rem;
}
.stat b { font-size: 1rem; color: var(--ink); word-break: break-word; }
.stat b.ok { color: #047857; }
.stat b.small { font-size: .82rem; }

/* ---------- Callouts ---------- */
.callout {
  display: flex; gap: .85rem; align-items: flex-start; border-radius: 16px;
  padding: .95rem 1.1rem; margin: .4rem 0 1rem 0; border: 1px solid transparent;
}
.callout-icon { font-size: 1.45rem; line-height: 1.1; }
.callout b { display: block; font-size: 1rem; margin-bottom: .15rem; }
.callout-sub { font-size: .88rem; opacity: .92; line-height: 1.5; }
.callout.warn { background: #fff8eb; border-color: #fde3b0; color: #92400e; }
.callout.error { background: #fef2f2; border-color: #fecaca; color: #991b1b; }
.callout.info { background: #eff8ff; border-color: #bfdbfe; color: #1e40af; }

/* ---------- Onboarding ---------- */
.steps { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: .7rem; margin: .2rem 0 1rem 0; }
.step {
  display: flex; gap: .65rem; background: var(--card); border: 1px solid var(--line);
  border-radius: 14px; padding: .8rem .9rem; align-items: flex-start;
}
.step-num {
  flex: 0 0 26px; height: 26px; width: 26px; border-radius: 50%;
  background: #e6f4ef; color: var(--brand); font-weight: 800; font-size: .8rem;
  display: flex; align-items: center; justify-content: center;
}
.step b { display: block; font-size: .88rem; color: var(--ink); margin-bottom: .12rem; }
.step div { font-size: .8rem; color: var(--muted); line-height: 1.45; }

.ready-card {
  background: #f0fdf9; border: 1px solid #b8e8d8; color: #065f46;
  border-radius: 16px; padding: .9rem 1.05rem; margin: .5rem 0 1rem 0;
  font-size: .92rem; line-height: 1.5;
}

/* ---------- Chat ---------- */
[data-testid="stChatMessage"] {
  background: var(--card); border: 1px solid var(--line); border-radius: 16px;
  padding: .85rem 1rem; box-shadow: 0 8px 22px rgba(15,23,42,.045);
}
[data-testid="stChatMessage"] p { line-height: 1.6; }
.no-answer {
  display: flex; gap: .7rem; align-items: flex-start; background: #fff7ed;
  border: 1px solid #fed7aa; color: #9a3412; border-radius: 12px; padding: .8rem .95rem;
}
.no-answer b { font-size: .98rem; }
.no-answer-sub { font-size: .8rem; opacity: .85; margin-top: .15rem; }
.section-label { font-weight: 700; color: #334155; font-size: .88rem; margin: 1rem 0 .45rem 0; }

/* ---------- Scheme table ---------- */
.table-title { font-weight: 800; color: var(--brand-dark); font-size: .95rem; margin: .85rem 0 .4rem 0; }
.scheme-table-wrap {
  overflow-x: auto; border: 1px solid var(--line); border-radius: 14px;
  background: #ffffff; box-shadow: 0 8px 22px rgba(15,23,42,.045); margin-bottom: .5rem;
}
.scheme-table { width: 100%; min-width: 720px; table-layout: fixed; border-collapse: collapse; font-size: .84rem; }
.scheme-table th {
  background: linear-gradient(135deg, #0f5c4d, #0e7490); color: #ffffff; text-align: left;
  padding: .65rem .7rem; font-size: .74rem; letter-spacing: .03em; text-transform: uppercase;
  white-space: normal; line-height: 1.3; vertical-align: bottom;
}
.scheme-table td {
  padding: .62rem .7rem; vertical-align: top; border-bottom: 1px solid var(--line);
  color: #1e293b; line-height: 1.5; overflow-wrap: anywhere;
}
.scheme-table tr:nth-child(even) td { background: #f8fbfa; }
.scheme-table tbody tr:last-child td { border-bottom: none; }
.scheme-table td:first-child { font-weight: 700; color: var(--brand-dark); }

/* ---------- Sources ---------- */
.source-text {
  background: #f8fafc; border-left: 3px solid var(--teal); border-radius: 8px;
  padding: .6rem .8rem; font-size: .82rem; color: #334155; white-space: pre-wrap;
  line-height: 1.55; margin-top: .3rem;
}
.sim-badge { text-align: right; color: var(--muted); font-size: .76rem; font-weight: 600; padding-top: .15rem; }

/* ---------- Buttons ---------- */
.stButton > button, .stDownloadButton > button {
  border-radius: 11px; border: 1px solid #d7e1ec; font-weight: 600; font-size: .85rem;
  background: #ffffff; color: #1e293b; transition: all .15s ease;
  height: auto; min-height: 2.45rem; padding: .42rem .8rem;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  border-color: var(--brand); color: var(--brand); background: #f4fbf8;
}
/* Let long example-question buttons wrap instead of truncating with "..." */
.stButton > button p, .stDownloadButton > button p {
  white-space: normal !important; overflow: visible !important; text-overflow: clip !important;
  line-height: 1.35 !important; margin: 0 !important;
}

@media (max-width: 760px) {
  .hero { padding: 1.25rem 1.15rem; }
  .steps { grid-template-columns: 1fr; }
  .stat { flex-basis: 44%; }
}
</style>
"""

HERO_HTML = (
    '<div class="hero">'
    '<div class="hero-pills">'
    f'<span class="pill">🔒 Only {config.ALLOWED_PDF_FILENAME}</span>'
    '<span class="pill">🇮🇳 60 Central + 20 Tamil Nadu schemes</span>'
    '<span class="pill">🗣️ Full Tanglish / Full English</span>'
    '<span class="pill">🧾 Page-level citations</span>'
    '</div>'
    '<h1>Scheme Finder AI</h1>'
    '<p>India + Tamil Nadu Government Schemes Expert. Answers come '
    f'<b>only</b> from <b>{config.ALLOWED_PDF_FILENAME}</b> (80 schemes: 60 Central + 20 Tamil Nadu) — '
    'in full Tanglish or full English, with the exact source pages shown.</p>'
    '</div>'
)

FOOTER_HTML = (
    '<div class="side-foot">Scheme Finder AI · Built with Streamlit, NVIDIA NIM, ChromaDB and PyMuPDF.<br>'
    f'Answers are generated only from {config.ALLOWED_PDF_FILENAME}. Always verify scheme details on official government portals.</div>'
)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def render_sidebar() -> dict[str, Any]:
    with st.sidebar:
        st.markdown(
            '<div class="side-brand"><span class="side-logo">🏛️</span>'
            '<div><div class="side-title">Scheme Finder AI</div>'
            '<div class="side-sub">Single PDF · NVIDIA · ChromaDB</div></div></div>',
            unsafe_allow_html=True,
        )
        if not API_KEY:
            st.warning(
                "🔑 NVIDIA_API_KEY illa. Streamlit Cloud → App settings → Secrets la "
                "add pannunga (local: `.env` file)."
            )

        # Filled at the end of the run so it reflects the latest question.
        cost_slot = st.container()

        st.markdown("##### 📄 Document (single-PDF lock)")
        uploaded = st.file_uploader(
            f"Upload {config.ALLOWED_PDF_FILENAME}",
            type=["pdf"],
            label_visibility="collapsed",
            help=f"Only {config.ALLOWED_PDF_FILENAME} is accepted (80 schemes: 60 Central + 20 Tamil Nadu, text-based, not scanned).",
            key="pdf_uploader",
        )
        upload_allowed = uploaded is not None and config.is_allowed_pdf_filename(uploaded.name)

        if uploaded is not None and upload_allowed:
            st.caption(f"📎 {Path(uploaded.name).name} · {uploaded.size / 1024:.0f} KB")
        elif uploaded is not None:
            st.error(f"❌ {PDF_POLICY_MESSAGE}")
        elif DATA_PDF.exists():
            st.success(f"✅ {config.ALLOWED_PDF_FILENAME} loaded")
            st.caption(f"📎 data/{config.ALLOWED_PDF_FILENAME} · {DATA_PDF.stat().st_size / 1024:.0f} KB")
        else:
            st.caption(
                f"Place {config.ALLOWED_PDF_FILENAME} in the data/ folder, or upload it here "
                "with the exact same file name."
            )

        # Filled once indexing finishes, so chunks + "Embeddings Done" stay visible.
        doc_slot = st.container()

        st.divider()
        st.markdown("##### 💬 Chat")
        messages = st.session_state.get("messages", [])
        if st.button(
            "🗑️ Clear Chat",
            use_container_width=True,
            key="clear_chat",
            disabled=not messages and not st.session_state.get("profile_active"),
        ):
            reset_conversation()
            st.rerun()

        if messages:
            st.download_button(
                "⬇️ Export chat (.md)",
                data=chat_to_markdown(messages),
                file_name="scheme_finder_chat.md",
                mime="text/markdown",
                use_container_width=True,
                key="export_chat",
            )

        st.divider()
        st.markdown("##### 🎛️ Retrieval & Generation")
        top_k = st.slider(
            "Top-K Retrieval",
            min_value=config.MIN_TOP_K,
            max_value=config.MAX_TOP_K,
            value=config.DEFAULT_TOP_K,
            step=1,
            help="How many of the most similar chunks are sent to NVIDIA as context. Applies to the next question.",
        )
        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.0,
            value=config.DEFAULT_TEMPERATURE,
            step=0.05,
            help="Lower = more deterministic and faithful to the document. 0.0–0.3 recommended.",
        )
        max_tokens = st.slider(
            "Max Tokens",
            min_value=config.MIN_OUTPUT_TOKENS,
            max_value=config.MAX_OUTPUT_TOKENS,
            value=config.DEFAULT_MAX_OUTPUT_TOKENS,
            step=50,
            help="Maximum length of NVIDIA's answer. Raise it if 3 profile-matched schemes get cut off.",
        )

        with st.expander("⚙️ Advanced settings"):
            embedding_backend = st.selectbox(
                "Embedding backend",
                options=list(config.EMBEDDING_BACKENDS.keys()),
                format_func=lambda key: config.EMBEDDING_BACKENDS[key],
                key="embedding_backend",
                help="Changing this re-indexes the uploaded PDF. NVIDIA is recommended on Streamlit Cloud.",
            )
            model_keys = list(config.CHAT_MODELS.keys())
            default_index = (
                model_keys.index(config.DEFAULT_CHAT_MODEL)
                if config.DEFAULT_CHAT_MODEL in model_keys
                else 0
            )
            chat_model = st.selectbox(
                "Chat model",
                options=model_keys,
                index=default_index,
                format_func=lambda key: str(config.CHAT_MODELS[key]["label"]),
                key="chat_model",
            )
            similarity_threshold = st.slider(
                "Similarity threshold",
                min_value=0.0,
                max_value=0.8,
                value=config.DEFAULT_SIMILARITY_THRESHOLD,
                step=0.05,
                key="similarity_threshold",
                help="Chunks below this cosine similarity are ignored. If valid answers are being blocked, lower it.",
            )
            st.caption(
                f"Chunking: {config.CHUNK_SIZE} characters · overlap {config.CHUNK_OVERLAP} · page-wise"
            )

        st.markdown(FOOTER_HTML, unsafe_allow_html=True)

    return {
        "uploaded": uploaded,
        "top_k": int(top_k),
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "embedding_backend": str(embedding_backend),
        "chat_model": str(chat_model),
        "similarity_threshold": float(similarity_threshold),
        "doc_slot": doc_slot,
        "cost_slot": cost_slot,
    }


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------
def render_doc_card(pipeline: Pipeline) -> None:
    document = pipeline.document
    st.markdown("##### 📊 Document Status")
    st.markdown(
        '<div class="side-card">'
        '<div class="ok-line">✅ Embeddings Done</div>'
        f'<div class="row"><span>Total Chunks Created</span><b>{document.chunk_count}</b></div>'
        f'<div class="row"><span>Pages</span><b>{document.page_count}</b></div>'
        f'<div class="row"><span>PDF lock</span><b class="wrap">{html.escape(document.filename)}</b></div>'
        f'<div class="row"><span>Vector DB</span><b>{html.escape(pipeline.store.backend_name)}</b></div>'
        f'<div class="row"><span>Embedding model</span><b class="wrap">{html.escape(pipeline.embedder.model_name)}</b></div>'
        '</div>',
        unsafe_allow_html=True,
    )


def render_doc_strip(pipeline: Pipeline) -> None:
    document = pipeline.document
    st.markdown(
        '<div class="doc-strip">'
        f'<div class="stat doc-stat"><span>Document</span><b class="small" title="{html.escape(document.filename)}">'
        f'{html.escape(document.filename if len(document.filename) <= 30 else document.filename[:29] + "…")}</b></div>'
        f'<div class="stat"><span>Pages</span><b>{document.page_count}</b></div>'
        f'<div class="stat"><span>Total Chunks Created</span><b>{document.chunk_count}</b></div>'
        '<div class="stat"><span>Embeddings</span><b class="ok">✅ Done</b></div>'
        f'<div class="stat"><span>Vector DB</span><b class="small">{html.escape(pipeline.store.backend_name)}</b></div>'
        '</div>',
        unsafe_allow_html=True,
    )


def render_cost_card() -> None:
    cost: CostTracker = st.session_state.cost
    st.markdown(
        '<div class="cost-head"><b>💰 Cost Tracker</b><span>this session</span></div>'
        '<div class="cost-card">'
        f'<div class="cost-cell"><span>Total Tokens</span><b>{format_number(cost.total_tokens)}</b></div>'
        f'<div class="cost-cell"><span>Total Cost (₹)</span><b>{format_inr(cost.total_cost_inr)}</b></div>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        f"Chat: {cost.chat_prompt_tokens:,} in · {cost.chat_output_tokens:,} out "
        f"({cost.chat_requests} call{'s' if cost.chat_requests != 1 else ''})"
    )
    st.caption(
        f"Embeddings: {cost.embedding_tokens:,} tokens (est.) · 1 USD = ₹{cost.usd_to_inr:.2f}"
    )
    if cost.chat_requests or cost.embedding_tokens:
        if st.button("↺ Reset cost tracker", use_container_width=True, key="reset_cost"):
            st.session_state.cost = CostTracker(usd_to_inr=USD_TO_INR)
            st.rerun()


def render_onboarding(policy_error: str | None = None) -> None:
    icon = "🚫" if policy_error else "📄"
    tone = "error" if policy_error else "warn"
    sub = (
        html.escape(policy_error)
        if policy_error
        else (
            f"Scheme Finder AI has only ONE PDF: <b>{config.ALLOWED_PDF_FILENAME}</b> "
            f"({config.ALLOWED_PDF_SCHEME_COUNT} schemes: {config.CENTRAL_SCHEME_COUNT} Central + "
            f"{config.TAMIL_NADU_SCHEME_COUNT} Tamil Nadu, Tamil + English). Place it at "
            f"<b>data/{config.ALLOWED_PDF_FILENAME}</b> or upload it in the sidebar with the exact file name."
        )
    )
    st.markdown(
        f'<div class="callout {tone}">'
        f'<div class="callout-icon">{icon}</div>'
        '<div><b>First PDF upload pannunga</b>'
        f'<div class="callout-sub">{sub}</div>'
        '</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="steps">'
        '<div class="step"><div class="step-num">1</div><div><b>Single PDF</b>'
        f'<div>Only {config.ALLOWED_PDF_FILENAME} is read. PyMuPDF keeps every page number.</div></div></div>'
        '<div class="step"><div class="step-num">2</div><div><b>Chunk + Embed</b>'
        '<div>500-character chunks with 50 overlap become NVIDIA embeddings in ChromaDB.</div></div></div>'
        '<div class="step"><div class="step-num">3</div><div><b>Ask in Tanglish or English</b>'
        '<div>Top-K chunks are retrieved and sent to NVIDIA. Answers stay in one language, with source pages.</div></div></div>'
        '</div>',
        unsafe_allow_html=True,
    )
    with st.expander("🧠 How does this RAG app work?"):
        st.markdown(
            "`ALL_SCHEMES_FINAL.pdf` → `PyMuPDF pages` → `Chunks 500/50` → `NVIDIA embeddings` → "
            "`ChromaDB (in-memory)` → `Top-K cosine search` → `NVIDIA LLM` → `Answer + Sources`"
        )
        st.caption(
            "The LLM receives only the retrieved chunks and answers only from this one PDF. "
            "Say \"Tamil la sollu\" for Tanglish or \"English la sollu\" for English. "
            f'If the answer is not in the PDF, the app replies exactly: "{config.FALLBACK_ANSWER}".'
        )


def render_pipeline_error() -> None:
    error = st.session_state.get("pipeline_error") or {}
    st.markdown(
        '<div class="callout error">'
        '<div class="callout-icon">⚠️</div>'
        '<div><b>Document index panna mudiyala</b>'
        f'<div class="callout-sub">{html.escape(str(error.get("message", "")))}</div>'
        '</div></div>',
        unsafe_allow_html=True,
    )
    if error.get("detail"):
        with st.expander("🔧 Technical details"):
            st.code(str(error["detail"]))
    if st.button("🔄 Retry indexing", key="retry_index"):
        st.session_state.doc_signature = None
        st.session_state.pipeline = None
        st.session_state.pipeline_error = None
        st.rerun()


def render_scheme_table(schemes: list[dict[str, Any]]) -> None:
    header_cells = "".join(f"<th>{html.escape(title)}</th>" for _, title in SCHEME_COLUMNS)
    col_widths = (17, 19, 18, 22, 24)
    colgroup = "".join(f'<col style="width:{width}%">' for width in col_widths)
    body_rows: list[str] = []
    for scheme in schemes:
        cells: list[str] = []
        for key, _ in SCHEME_COLUMNS:
            value = html.escape(str(scheme.get(key, "") or "")).replace("\n", "<br>")
            cells.append(f"<td>{value}</td>")
        body_rows.append("<tr>" + "".join(cells) + "</tr>")
    st.markdown(
        '<div class="scheme-table-wrap"><table class="scheme-table">'
        f"<colgroup>{colgroup}</colgroup>"
        f"<thead><tr>{header_cells}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table></div>",
        unsafe_allow_html=True,
    )


def render_sources(sources: list[dict[str, Any]], meta: dict[str, Any]) -> None:
    if not sources:
        return
    profile_note = (
        " Profile mode uses a wider pool, same-language preference and neighbouring "
        "chunks so split scheme entries stay complete."
        if meta.get("profile_mode")
        else ""
    )
    with st.expander(f"📚 Source chunks used — {len(sources)} chunks (semantic search)"):
        st.caption(
            f"Retrieved with Top-K = {meta.get('top_k', len(sources))}, "
            f"similarity threshold = {meta.get('threshold', 0):.2f}."
            + profile_note
        )
        for index, source in enumerate(sources, start=1):
            page = source.get("page", "?")
            score = float(source.get("score", 0.0))
            chunk_index = source.get("chunk_index", "?")
            col_left, col_right = st.columns([3, 2])
            with col_left:
                st.markdown(f"**Source: Page {page}**")
            with col_right:
                st.markdown(
                    f'<div class="sim-badge">chunk #{chunk_index} · similarity {score:.3f}</div>',
                    unsafe_allow_html=True,
                )
            st.markdown(
                f'<div class="source-text">{html.escape(str(source.get("text", "")))}</div>',
                unsafe_allow_html=True,
            )
            if index < len(sources):
                st.write("")


SCHEME_FIELD_FORMAT: tuple[tuple[str, str], ...] = [
    ("scheme_name", "Scheme Name"),
    ("benefits", "Benefit"),
    ("eligibility", "Eligibility"),
    ("documents_needed", "Documents Needed"),
    ("how_to_apply", "How to Apply"),
]


def scheme_as_text(scheme: dict[str, Any]) -> str:
    """The exact 5-line answer format required by Scheme Finder AI."""
    lines: list[str] = []
    for key, label in SCHEME_FIELD_FORMAT:
        value = " ".join(str(scheme.get(key, "") or "").split())
        lines.append(f"**{label}:** {value}")
    return "  \n".join(lines)


def render_scheme_cards(schemes: list[dict[str, Any]]) -> None:
    for scheme in schemes:
        st.markdown(scheme_as_text(scheme))


def render_answer_body(record: dict[str, Any]) -> None:
    if record.get("kind") in {"info", "profile_question"}:
        st.markdown(str(record.get("content", "")))
        return
    if record.get("kind") == "error":
        st.warning(record.get("content", "Unexpected error."))
        if record.get("detail"):
            with st.expander("🔧 Technical details"):
                st.code(str(record["detail"]))
        return

    language = normalize_language(record.get("language") or (record.get("meta") or {}).get("language"))
    if not record.get("found", False):
        subtext = (
            "This information is not available in the document. Try another question."
            if language == config.ENGLISH_LANGUAGE
            else "Indha kelvi ku answer document la kedaikkala. Vera kelvi try pannunga."
        )
        st.markdown(
            '<div class="no-answer"><div>🔎</div><div>'
            f'<b>{html.escape(config.FALLBACK_ANSWER)}</b>'
            f'<div class="no-answer-sub">{html.escape(subtext)}</div></div></div>',
            unsafe_allow_html=True,
        )
    else:
        profile_data = record.get("profile")
        if profile_data:
            st.caption(recommend_intro(Profile.from_dict(profile_data), language))
        if record.get("answer"):
            st.markdown(str(record["answer"]))
        schemes = record.get("schemes") or []
        if schemes:
            st.markdown("")
            render_scheme_cards(schemes)
            with st.expander("📋 View as table"):
                render_scheme_table(schemes)

    if record.get("warning"):
        st.caption(f"⚠️ {record['warning']}")

    meta = record.get("meta") or {}
    render_sources(record.get("sources") or [], meta)

    caption_parts: list[str] = [f"🌐 {language_label(language)}"]
    if meta.get("top_k") is not None:
        caption_parts.append(f"Top-K {meta['top_k']}")
    if meta.get("model"):
        caption_parts.append(str(meta["model"]))
    if meta.get("tokens") is not None:
        caption_parts.append(f"{int(meta['tokens']):,} tokens")
    if meta.get("cost_inr") is not None:
        caption_parts.append(format_inr(float(meta["cost_inr"])))
    if meta.get("elapsed_s") is not None:
        caption_parts.append(f"{float(meta['elapsed_s']):.1f}s")
    st.caption(" · ".join(caption_parts))

    raw = record.get("raw")
    if raw:
        with st.expander("🧾 Structured response returned by NVIDIA"):
            st.json(raw)


# ---------------------------------------------------------------------------
# Indexing + question handling
# ---------------------------------------------------------------------------
def ensure_pipeline(
    source_bytes: bytes | None,
    source_name: str | None,
    embedding_backend: str,
    chat_model: str,
) -> tuple[Pipeline | None, bool]:
    """Build the index once per (PDF, embedding backend). Returns (pipeline, rebuilt)."""
    state = st.session_state
    if source_bytes is None or not source_name:
        return None, False

    signature = hashlib.sha256(
        source_bytes + f"|{embedding_backend}|{config.CHUNK_SIZE}|{config.CHUNK_OVERLAP}".encode()
    ).hexdigest()
    if state.doc_signature == signature:
        return state.pipeline, False

    state.pending_question = None
    try:
        with st.status("📚 Indexing your document...", expanded=True) as status:
            st.write("📖 Step 1/4 · Reading PDF pages with PyMuPDF...")
            progress = st.progress(0.0, text="Step 2/4 · Chunking text (500 chars / 50 overlap)...")

            def on_progress(done: int, total: int) -> None:
                if total > 0:
                    progress.progress(
                        min(done / total, 1.0),
                        text=f"Step 3/4 · Creating embeddings... {done}/{total} chunks",
                    )

            pipeline = build_pipeline(
                source_bytes,
                source_name,
                api_key=API_KEY,
                embedding_backend=embedding_backend,
                chat_model=chat_model,
                embedding_progress=on_progress,
            )
            progress.progress(1.0, text="Step 4/4 · Storing vectors + page metadata...")
            st.write(f"Total Chunks Created: {pipeline.chunk_count}")
            st.write(f"✅ Embeddings Done · stored in {pipeline.store.backend_name}")
            status.update(
                label=f"✅ Document ready — {pipeline.chunk_count} chunks indexed",
                state="complete",
                expanded=False,
            )
    except Exception as exc:  # noqa: BLE001 - never crash the app
        logger.exception("Document indexing failed")
        state.pipeline = None
        state.doc_signature = signature
        state.pipeline_error = {
            "message": friendly_error(exc),
            "detail": redact(str(exc), API_KEY),
        }
        return None, False

    state.pipeline = pipeline
    state.doc_signature = signature
    state.pipeline_error = None
    reset_conversation()
    state.cost.add_embedding(pipeline.embedding_tokens, config.EMBEDDING_PRICE_USD_PER_MTOK)
    return pipeline, True


def _looks_like_scheme_question(text: str) -> bool:
    """Used to cancel an unfinished profile flow when the user changes topic."""
    lowered = (text or "").lower()
    keywords = (
        "scheme", "scholarship", "thittam", "yojana", "loan", "subsidy", "benefit",
        "eligibility", "documents", "apply", "helpline", "iruku", "irukka", "kedaikuma",
    )
    return len(lowered.split()) >= 4 and any(keyword in lowered for keyword in keywords)


def _emit_local_reply(
    kind: str,
    content: str,
    *,
    language: str,
    profile: Profile | None = None,
) -> None:
    """Show a non-LLM assistant turn (profile questions, language acknowledgements)."""
    record: dict[str, Any] = {
        "role": "assistant",
        "kind": kind,
        "content": content,
        "language": normalize_language(language),
    }
    if profile is not None:
        record["profile"] = profile.to_dict()
    st.session_state.messages.append(record)
    render_answer_body(record)


def _ask_profile(profile: Profile, language: str) -> None:
    _emit_local_reply(
        "profile_question",
        profile_questions_text(profile, language),
        language=language,
        profile=profile,
    )


def handle_question(
    question: str,
    pipeline: Pipeline | None,
    *,
    top_k: int,
    temperature: float,
    max_tokens: int,
    similarity_threshold: float,
) -> None:
    state = st.session_state
    previous_language = normalize_language(state.get("preferred_language"))
    decision: LanguageDecision = decide_language(question, fallback=previous_language)
    language = decision.language
    state.preferred_language = language

    state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(question)

    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        if pipeline is None:
            if state.get("pipeline_error"):
                message = "Document index aagala. Sidebar la 'Retry indexing' click pannunga."
            else:
                message = "First PDF upload pannunga"
            st.warning(message)
            state.messages.append({"role": "assistant", "kind": "error", "content": message})
            return

        profile_active = bool(state.get("profile_active"))
        profile = Profile.from_dict(state.get("profile"))
        trigger = is_profile_intent(question)

        effective_question = question
        retrieval_query = question
        recommendation_profile: Profile | None = None

        # ------------------------------------------------------------------
        # 1) Profile intake (rule 6): collect Aan/Pen, Vayasu, Occupation.
        # ------------------------------------------------------------------
        if profile_active and decision.command_only and not trigger:
            # "English la sollu" / "Tamil la sollu" while collecting the profile.
            _ask_profile(profile, language)
            return

        if profile_active and not trigger:
            details = extract_profile(question)
            merged = profile.merge(details)
            state.profile = merged.to_dict()
            if merged.is_complete():
                state.profile_active = False
                recommendation_profile = merged
                effective_question = (
                    str(state.get("profile_trigger_question") or "Enakku enna scheme kedaikum?")
                )
                retrieval_query = build_profile_query(merged)
            elif details == Profile() and _looks_like_scheme_question(question):
                # The user asked a different scheme question; leave profile mode.
                state.profile_active = False
                state.profile = Profile().to_dict()
            else:
                _ask_profile(merged, language)
                return

        elif trigger:
            # Start (or restart) profile collection, keeping any details that
            # were included in the trigger message itself.
            details = extract_profile(question)
            fresh = Profile().merge(details)
            state.profile = fresh.to_dict()
            state.profile_trigger_question = question
            if fresh.is_complete():
                state.profile_active = False
                recommendation_profile = fresh
                effective_question = question
                retrieval_query = build_profile_query(fresh)
            else:
                state.profile_active = True
                _ask_profile(fresh, language)
                return

        # ------------------------------------------------------------------
        # 2) Standalone language switch: re-answer the previous question in
        #    the requested language ("English la sollu" / "Tamil la sollu").
        # ------------------------------------------------------------------
        elif decision.command_only:
            last_question = state.get("last_question")
            if last_question:
                effective_question = str(last_question)
                last_profile = state.get("last_profile")
                if last_profile:
                    recommendation_profile = Profile.from_dict(last_profile)
                    retrieval_query = build_profile_query(recommendation_profile)
                else:
                    retrieval_query = effective_question
            else:
                if language == config.ENGLISH_LANGUAGE:
                    text = "Sure! I will answer in English. Ask your scheme question."
                else:
                    text = "Sari! Ini naan Tanglish la answer panren. Unga scheme question kelunga."
                _emit_local_reply("info", text, language=language)
                return

        # For profile matching, retrieve a wider pool of at least
        # PROFILE_MIN_TOP_K anchor chunks (the engine also expands neighbours
        # and prefers the answer language) so the best 3 schemes can be
        # suggested even if the Top-K slider is set lower.
        effective_top_k = top_k
        if recommendation_profile is not None:
            effective_top_k = max(top_k, config.PROFILE_MIN_TOP_K)

        started = time.perf_counter()
        with st.spinner("🔎 Document la theduren... (semantic search + NVIDIA)"):
            try:
                answer = pipeline.engine.answer(
                    effective_question,
                    top_k=effective_top_k,
                    temperature=temperature,
                    max_output_tokens=max_tokens,
                    similarity_threshold=similarity_threshold,
                    language=language,
                    profile=recommendation_profile,
                    retrieval_query=retrieval_query,
                )
            except Exception as exc:  # noqa: BLE001 - friendly error, no crash
                logger.exception("Question answering failed")
                message = friendly_error(exc)
                detail = redact(str(exc), API_KEY)
                st.error(message)
                with st.expander("🔧 Technical details"):
                    st.code(detail)
                state.messages.append(
                    {"role": "assistant", "kind": "error", "content": message, "detail": detail}
                )
                return
        elapsed = time.perf_counter() - started

        cost: CostTracker = state.cost
        cost_before = cost.total_cost_inr
        model_used = pipeline.engine.model
        input_rate, output_rate = config.get_chat_pricing(model_used)
        cost.add_chat(answer.usage, input_rate, output_rate, model=model_used)
        delta_cost = cost.total_cost_inr - cost_before

        profile_record = recommendation_profile.to_dict() if recommendation_profile else None
        record = answer.to_record()
        record.update(
            {
                "role": "assistant",
                "kind": "answer",
                "question": question,
                "effective_question": effective_question,
                "language": language,
                "profile": profile_record,
                "meta": {
                    "top_k": effective_top_k,
                    "temperature": temperature,
                    "max_output_tokens": max_tokens,
                    "threshold": similarity_threshold,
                    "model": model_used,
                    "language": language,
                    "profile_mode": recommendation_profile is not None,
                    "tokens": answer.usage.total_tokens,
                    "cost_inr": delta_cost,
                    "elapsed_s": elapsed,
                },
            }
        )
        state.messages.append(record)
        state.last_question = effective_question
        state.last_profile = profile_record
        render_answer_body(record)


def chat_to_markdown(messages: list[dict[str, Any]]) -> str:
    lines: list[str] = ["# Scheme Finder AI — Chat Export", ""]
    for message in messages:
        if message.get("role") == "user":
            lines.extend(["## 🧑 You", "", str(message.get("content", "")), ""])
            continue
        lines.extend(["## 🏛️ Scheme Finder AI", ""])
        if message.get("kind") in {"error", "info", "profile_question"}:
            lines.extend([str(message.get("content", "")), ""])
            continue
        language = normalize_language(message.get("language"))
        lines.extend([f"*Answer language: {language_label(language)}*", ""])
        if message.get("found"):
            if message.get("profile"):
                lines.extend(
                    [
                        recommend_intro(Profile.from_dict(message.get("profile")), language),
                        "",
                    ]
                )
            lines.extend([str(message.get("answer", "")), ""])
            for scheme in message.get("schemes") or []:
                for key, label in SCHEME_FIELD_FORMAT:
                    value = " ".join(str(scheme.get(key, "") or "").split())
                    lines.append(f"**{label}:** {value}")
                lines.append("")
        else:
            lines.extend([f"**{config.FALLBACK_ANSWER}**", ""])
        for source in message.get("sources") or []:
            lines.append(
                f"- Source: Page {source.get('page')} (similarity {float(source.get('score', 0.0)):.3f}) — "
                f"{str(source.get('text', '')).strip()}"
            )
        if message.get("sources"):
            lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    init_state()
    st.markdown(CSS, unsafe_allow_html=True)

    ui = render_sidebar()
    uploaded = ui["uploaded"]
    doc_slot = ui["doc_slot"]
    cost_slot = ui["cost_slot"]

    source_bytes, source_name, policy_error = resolve_source(uploaded)
    pending_question = st.session_state.pop("pending_question", None)

    st.markdown(HERO_HTML, unsafe_allow_html=True)

    if source_bytes is None:
        # The uploader is the single source of truth: removing the file clears
        # the active index so the app never answers from a document the user
        # can no longer see.
        if (
            st.session_state.get("pipeline") is not None
            or st.session_state.get("doc_signature") is not None
            or st.session_state.get("pipeline_error")
        ):
            st.session_state.pipeline = None
            st.session_state.doc_signature = None
            st.session_state.pipeline_error = None

    pipeline, rebuilt = ensure_pipeline(
        source_bytes,
        source_name,
        ui["embedding_backend"],
        ui["chat_model"],
    )
    if rebuilt:
        pending_question = None

    if pipeline is not None:
        # The chat model can change without re-indexing.
        pipeline.engine.model = ui["chat_model"]
        with doc_slot:
            render_doc_card(pipeline)
        render_doc_strip(pipeline)
    elif source_bytes is not None and st.session_state.get("pipeline_error"):
        render_pipeline_error()
    else:
        render_onboarding(policy_error)

    # Conversation history ------------------------------------------------
    for message in st.session_state.messages:
        if message.get("role") == "user":
            with st.chat_message("user", avatar=USER_AVATAR):
                st.markdown(str(message.get("content", "")))
        else:
            with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
                render_answer_body(message)

    # New question from the previous interaction ---------------------------
    if pending_question:
        handle_question(
            pending_question,
            pipeline,
            top_k=ui["top_k"],
            temperature=ui["temperature"],
            max_tokens=ui["max_tokens"],
            similarity_threshold=ui["similarity_threshold"],
        )
    elif pipeline is not None and not st.session_state.messages:
        st.markdown(
            '<div class="ready-card">✅ <b>Document ready!</b> Kelvi kekkalam — Tanglish illa '
            'English la type pannunga. Example questions keezha irukku; "Enakku enna scheme kedaikum?" '
            'click panna, 3 details kettu best 3 schemes suggest panren. Every answer shows the exact source pages.</div>',
            unsafe_allow_html=True,
        )

    # Sidebar cost card is filled last so it reflects this run's usage.
    with cost_slot:
        render_cost_card()

    # Example questions ----------------------------------------------------
    st.markdown('<div class="section-label">💡 Example questions</div>', unsafe_allow_html=True)
    columns = st.columns(2)
    for index, question in enumerate(EXAMPLE_QUESTIONS):
        with columns[index % 2]:
            st.button(
                question,
                key=f"example_{index}",
                use_container_width=True,
                on_click=set_pending,
                args=(question,),
            )

    # Input box (pinned to the bottom by Streamlit) ------------------------
    placeholder = (
        "Ask about a scheme... (Tanglish / English) · 'Tamil la sollu' / 'English la sollu'"
        if pipeline is not None
        else "First PDF upload pannunga..."
    )
    prompt = st.chat_input(placeholder)
    if prompt and prompt.strip():
        st.session_state.pending_question = prompt.strip()
        st.rerun()


if __name__ == "__main__":
    main()
