import json
from pathlib import Path
import streamlit as st
from src.agent.graph import crag_app
from src.config import OLLAMA_MODEL, EMBEDDING_MODEL, RERANKER_MODEL

st.set_page_config(
    page_title="LedgerLens — Financial RAG Workspace",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Figma-inspired clean SaaS AI Chatbot styling (Light/Dark theme adaptive)
st.markdown(
    """
    <style>
        /* Layout & Typography */
        .block-container {
            padding-top: 2.2rem;
            padding-bottom: 6rem;
            max-width: 900px;
        }
        header[data-testid="stHeader"] {
            background: transparent;
        }

        /* Sidebar Styling */
        section[data-testid="stSidebar"] {
            border-right: 1px solid rgba(128, 128, 128, 0.16);
        }
        .brand-header {
            display: flex;
            align-items: center;
            gap: 0.6rem;
            font-size: 1.25rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            margin-bottom: 0.2rem;
        }
        .brand-sub {
            font-size: 0.8rem;
            opacity: 0.65;
            margin-bottom: 1rem;
        }
        .status-dot {
            display: inline-block;
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background-color: #10b981;
            margin-right: 6px;
        }

        /* Welcome Hero (Empty State) */
        .hero-wrapper {
            text-align: center;
            padding: 2.5rem 1rem 1.75rem 1rem;
        }
        .hero-badge {
            display: inline-block;
            padding: 0.25rem 0.75rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.03em;
            background: rgba(99, 102, 241, 0.12);
            color: #6366f1;
            margin-bottom: 0.9rem;
        }
        .hero-title {
            font-size: 2.1rem;
            font-weight: 700;
            letter-spacing: -0.03em;
            margin-bottom: 0.45rem;
        }
        .hero-subtitle {
            font-size: 0.98rem;
            opacity: 0.68;
            max-width: 560px;
            margin: 0 auto 1.5rem auto;
            line-height: 1.5;
        }

        /* Prompt Suggestion Cards (Styled Streamlit Buttons) */
        div[data-testid="column"] .stButton > button {
            width: 100%;
            height: 100%;
            min-height: 92px;
            text-align: left;
            justify-content: flex-start;
            align-items: flex-start;
            padding: 0.95rem 1.1rem;
            border-radius: 14px;
            border: 1px solid rgba(128, 128, 128, 0.2);
            background-color: var(--secondary-background-color);
            transition: all 0.18s ease;
            white-space: normal;
            line-height: 1.4;
        }
        div[data-testid="column"] .stButton > button:hover {
            border-color: #6366f1;
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(99, 102, 241, 0.1);
        }

        /* Chat Message Containers */
        .stChatMessage {
            border-radius: 16px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.85rem;
            border: 1px solid rgba(128, 128, 128, 0.12);
        }

        /* Telemetry Pill Badges */
        .pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-top: 0.6rem;
            margin-bottom: 0.6rem;
        }
        .telemetry-pill {
            display: inline-flex;
            align-items: center;
            padding: 0.2rem 0.65rem;
            font-size: 0.76rem;
            font-weight: 500;
            border-radius: 999px;
            background: rgba(99, 102, 241, 0.1);
            color: #6366f1;
            border: 1px solid rgba(99, 102, 241, 0.2);
        }

        /* Pill Chat Input */
        div[data-testid="stChatInput"] {
            border-radius: 999px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_sample_questions() -> list[dict]:
    eval_path = Path("data/eval_set.json")
    if eval_path.exists():
        with open(eval_path, encoding="utf-8") as f:
            data = json.load(f)
            if data:
                return data
    return [
        {
            "doc_name": "3M FY2018 10-K",
            "question": "What is the FY2018 capital expenditure amount (in USD millions) for 3M based on the cash flow statement?",
        },
        {
            "doc_name": "CapEx & PP&E",
            "question": "Compare capital spending guidance and actual property, plant, and equipment purchases.",
        },
        {
            "doc_name": "Operating Cash Flow",
            "question": "Summarize net cash provided by operating activities and major working capital drivers.",
        },
        {
            "doc_name": "Segment Revenue",
            "question": "Break down net sales performance and organic growth across business segments.",
        },
    ]


def render_trace_and_sources(msg: dict):
    docs = msg.get("documents", [])
    sub_queries = msg.get("sub_queries", [])
    rewrites = msg.get("rewrite_count", 0)

    st.markdown(
        f"""
        <div class="pill-row">
            <span class="telemetry-pill">◈ {len(docs)} Verified Sources</span>
            <span class="telemetry-pill">↳ {len(sub_queries)} Sub-Queries</span>
            <span class="telemetry-pill">↻ {rewrites} Query Rewrites</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("View Reasoning Trace & SEC Filing Excerpts"):
        st.caption("**Executed Sub-Queries**")
        for q in sub_queries:
            st.code(q, language=None)

        if docs:
            st.caption("**Retrieved SEC 10-K Contexts**")
            for i, doc in enumerate(docs, 1):
                st.markdown(f"**[Source {i}]**")
                st.markdown(doc)
                if i < len(docs):
                    st.divider()
        else:
            st.info("No filing passages passed the cross-encoder relevance threshold.")


# Session State Initialization
if "messages" not in st.session_state:
    st.session_state.messages = []

if "queued_prompt" not in st.session_state:
    st.session_state.queued_prompt = None

samples = load_sample_questions()

# Left Navigation Rail (Figma AI Sidebar Pattern)
with st.sidebar:
    st.markdown('<div class="brand-header">◈ LedgerLens</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="brand-sub">Self-Correcting SEC 10-K Analyst</div>',
        unsafe_allow_html=True,
    )

    if st.button("＋  New Analysis", use_container_width=True, type="primary"):
        st.session_state.messages = []
        st.session_state.queued_prompt = None
        st.rerun()

    st.divider()
    st.caption("BENCHMARK QUERIES")
    for idx, item in enumerate(samples[:5]):
        label = f"📄 {item.get('doc_name', '10-K')} · {item['question'][:38]}..."
        if st.button(label, key=f"side_q_{idx}", use_container_width=True):
            st.session_state.queued_prompt = item["question"]

    st.divider()
    st.caption("ENGINE TELEMETRY")
    st.markdown(
        f'<div style="font-size:0.82rem; line-height:1.7;">'
        f'<span class="status-dot"></span><b>Qdrant Hybrid</b> Online<br/>'
        f'<b>LLM:</b> <code>{OLLAMA_MODEL}</code><br/>'
        f'<b>Embed:</b> <code>{EMBEDDING_MODEL.split("/")[-1]}</code><br/>'
        f'<b>Rerank:</b> <code>{RERANKER_MODEL.split("/")[-1]}</code>'
        f"</div>",
        unsafe_allow_html=True,
    )
    st.write("")
    st.link_button("↗ Open Arize Phoenix Traces", "http://localhost:6006", use_container_width=True)

# Main Workspace: Welcome Hero Grid OR Active Chat Thread
if not st.session_state.messages:
    st.markdown(
        """
        <div class="hero-wrapper">
            <div class="hero-badge">MODULAR CRAG · HYBRID RRF + RERANKER</div>
            <div class="hero-title">What would you like to analyze?</div>
            <div class="hero-subtitle">
                Query SEC 10-K balance sheets, cash flow statements, and footnotes with automated sub-query decomposition and citation verification.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 2x2 Prompt Suggestion Cards
    grid_items = samples[:4]
    for row_start in range(0, len(grid_items), 2):
        cols = st.columns(2, gap="medium")
        for col_idx in range(2):
            item_idx = row_start + col_idx
            if item_idx < len(grid_items):
                item = grid_items[item_idx]
                doc_tag = item.get("doc_name", "SEC 10-K")
                q_text = item["question"]
                card_label = f"**{doc_tag}**\n\n{q_text[:105]}{'...' if len(q_text) > 105 else ''}"
                with cols[col_idx]:
                    if st.button(card_label, key=f"hero_card_{item_idx}"):
                        st.session_state.queued_prompt = q_text
                        st.rerun()
else:
    for msg in st.session_state.messages:
        avatar = "◈" if msg["role"] == "assistant" else "●"
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and "sub_queries" in msg:
                render_trace_and_sources(msg)

# Bottom Floating Input Bar
user_prompt = st.chat_input("Ask LedgerLens about SEC 10-K filings...")
if st.session_state.queued_prompt:
    user_prompt = st.session_state.queued_prompt
    st.session_state.queued_prompt = None

if user_prompt:
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user", avatar="●"):
        st.markdown(user_prompt)

    with st.chat_message("assistant", avatar="◈"):
        with st.status("Running Corrective RAG pipeline...", expanded=False) as status:
            st.write("Decomposing query & executing Qdrant dense+sparse RRF search...")
            result = crag_app.invoke({"question": user_prompt, "rewrite_count": 0})
            status.update(
                label=f"Completed · {len(result['documents'])} verified sources ({result['rewrite_count']} rewrites)",
                state="complete",
                expanded=False,
            )

        st.markdown(result["generation"])
        assistant_msg = {
            "role": "assistant",
            "content": result["generation"],
            "sub_queries": result["sub_queries"],
            "rewrite_count": result["rewrite_count"],
            "documents": result["documents"],
        }
        render_trace_and_sources(assistant_msg)
        st.session_state.messages.append(assistant_msg)