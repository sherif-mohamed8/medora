"""Streamlit frontend for Medora — ChatGPT-style Medical AI Assistant."""

import os

import requests
import streamlit as st

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Medora",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Session State ────────────────────────────────────────────────────────────
if "user_id" not in st.session_state:
    st.session_state.user_id = 1
if "api_base" not in st.session_state:
    st.session_state.api_base = os.environ.get("API_BASE_URL", "http://localhost:8000")
if "messages" not in st.session_state:
    st.session_state.messages = []

# ── CSS ──────────────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
:root {
  --bg-main: #212121;
  --bg-sidebar: #171717;
  --bg-chat: #212121;
  --bg-input: #2f2f2f;
  --bg-user-msg: #2f2f2f;
  --bg-assistant-msg: #212121;
  --bg-hover: #2f2f2f;
  --text-primary: #ececec;
  --text-secondary: #b4b4b4;
  --text-muted: #8e8e8e;
  --border: #2f2f2f;
  --accent: #10a37f;
  --accent-hover: #0d8c6d;
  --accent-light: rgba(16,163,127,0.12);
  --danger: #ef4444;
  --warning: #f59e0b;
  --radius: 16px;
  --radius-sm: 10px;
}

/* Hide Streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.stDeployButton { display: none; }

/* Dark app background */
.stApp { background: var(--bg-main); }

/* ── Sidebar ─────────────────────────────────────────────────────────────── */
section[data-testid="stSidebar"] {
  background: var(--bg-sidebar) !important;
  border-right: 1px solid var(--border) !important;
}
section[data-testid="stSidebar"] * {
  color: var(--text-primary) !important;
}
section[data-testid="stSidebar"] label {
  color: var(--text-secondary) !important;
  font-size: 0.75rem !important;
  text-transform: uppercase;
  letter-spacing: 0.05em;
}
section[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] > div {
  background: var(--bg-input) !important;
  border: 1px solid var(--border) !important;
  border-radius: var(--radius-sm) !important;
}
section[data-testid="stSidebar"] input[type="number"] {
  background: var(--bg-input) !important;
  border: 1px solid var(--border) !important;
  border-radius: var(--radius-sm) !important;
  color: var(--text-primary) !important;
}
section[data-testid="stSidebar"] input[type="text"] {
  background: var(--bg-input) !important;
  border: 1px solid var(--border) !important;
  border-radius: var(--radius-sm) !important;
  color: var(--text-primary) !important;
}

/* Sidebar brand */
.sidebar-brand {
  padding: 1.2rem 1rem 0.8rem;
  border-bottom: 1px solid var(--border);
  margin-bottom: 1rem;
}
.sidebar-brand-name {
  font-size: 1.15rem;
  font-weight: 700;
  color: #fff;
  letter-spacing: 0.01em;
}
.sidebar-brand-sub {
  font-size: 0.72rem;
  color: var(--text-muted);
  margin-top: 0.15rem;
}
.sidebar-label {
  font-size: 0.68rem;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--text-muted);
  margin: 1.2rem 0 0.4rem;
  padding-left: 0.2rem;
}

/* ── Chat Messages ───────────────────────────────────────────────────────── */
.stChatMessage {
  padding: 0.6rem 0 !important;
}
.stChatMessage p, .stChatMessage div {
  font-size: 0.92rem;
  line-height: 1.65;
  color: var(--text-primary);
}

/* User message bubble */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatar-User"]) {
  background: var(--bg-user-msg) !important;
  border-radius: var(--radius) !important;
  padding: 0.75rem 1rem !important;
  margin: 0.3rem 0 !important;
  border: 1px solid var(--border);
}

/* Assistant message */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatar-Assistant"]) {
  background: transparent !important;
  padding: 0.75rem 1rem !important;
  margin: 0.3rem 0 !important;
}

/* RTL support for Arabic */
[dir="rtl"] .stChatMessage,
.stChatMessage[dir="rtl"] {
  direction: rtl;
  text-align: right;
}

/* ── Agent Pill ───────────────────────────────────────────────────────────── */
.agent-pill {
  display: inline-flex;
  align-items: center;
  gap: 0.3rem;
  padding: 0.15rem 0.6rem;
  border-radius: 999px;
  font-size: 0.68rem;
  font-weight: 600;
  letter-spacing: 0.02em;
  margin-bottom: 0.4rem;
  direction: ltr;
  text-align: left;
}
.agent-pill.image   { background: #3b1f6e; color: #c4b5fd; }
.agent-pill.report  { background: #4a3000; color: #fcd34d; }
.agent-pill.chat    { background: var(--accent-light); color: var(--accent); }
.agent-pill.general { background: #1e3a5f; color: #93c5fd; }
.agent-pill.blocked { background: #4a1010; color: #fca5a5; }
.agent-pill.error   { background: #4a1010; color: #fca5a5; }

/* ── Chat Input ───────────────────────────────────────────────────────────── */
.stChatInput {
  border-radius: var(--radius) !important;
}
.stChatInput > div {
  background: var(--bg-input) !important;
  border: 1px solid var(--border) !important;
  border-radius: var(--radius) !important;
}
.stChatInput textarea {
  color: var(--text-primary) !important;
}

/* Chat input container — bottom-fixed layout */
.chat-bottom-bar {
  position: sticky;
  bottom: 0;
  background: var(--bg-main);
  padding: 0.8rem 0 0.3rem;
  border-top: 1px solid var(--border);
  margin-top: auto;
  z-index: 10;
}
.attachment-bar {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  padding: 0.4rem 0.8rem;
  min-height: 2.2rem;
}
.attachment-bar .att-label {
  font-size: 0.72rem;
  color: var(--text-muted);
  margin-right: 0.3rem;
}
/* Custom file upload button */
.upload-btn {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  padding: 0.35rem 0.75rem;
  border-radius: var(--radius-sm);
  font-size: 0.78rem;
  font-weight: 600;
  cursor: pointer;
  color: var(--text-secondary);
  background: var(--bg-input);
  border: 1px solid var(--border);
  transition: all .2s;
}
.upload-btn:hover {
  color: var(--accent);
  border-color: var(--accent);
  background: var(--accent-light);
}
.remove-btn {
  display: inline-flex;
  align-items: center;
  gap: 0.2rem;
  padding: 0.2rem 0.5rem;
  border-radius: 999px;
  font-size: 0.72rem;
  cursor: pointer;
  color: var(--danger);
  background: rgba(239,68,68,0.08);
  border: 1px solid rgba(239,68,68,0.2);
  transition: all .2s;
}
.remove-btn:hover {
  background: rgba(239,68,68,0.15);
}

/* ── File Upload ──────────────────────────────────────────────────────────── */
.upload-zone {
  background: var(--bg-input);
  border: 1.5px dashed var(--border);
  border-radius: var(--radius);
  padding: 1.5rem 1rem;
  text-align: center;
  transition: all .2s ease;
  margin-bottom: 0.5rem;
}
.upload-zone:hover {
  border-color: var(--accent);
  background: var(--accent-light);
}
.upload-icon {
  font-size: 1.8rem;
  display: block;
  margin-bottom: 0.3rem;
}
.upload-title {
  font-weight: 600;
  font-size: 0.85rem;
  color: var(--text-primary);
}
.upload-hint {
  font-size: 0.7rem;
  color: var(--text-muted);
  margin-top: 0.2rem;
}
.file-attached {
  background: var(--accent-light);
  border: 1px solid rgba(16,163,127,0.3);
  border-radius: var(--radius-sm);
  padding: 0.5rem 0.8rem;
  font-size: 0.8rem;
  color: var(--accent);
  display: flex;
  align-items: center;
  gap: 0.4rem;
  margin: 0.3rem 0;
  direction: ltr;
  text-align: left;
}

/* ── Thinking Dots ────────────────────────────────────────────────────────── */
.thinking-dots {
  display: flex;
  align-items: center;
  gap: 5px;
  padding: 0.4rem 0;
  direction: ltr;
}
.thinking-dots .dot {
  width: 7px; height: 7px;
  border-radius: 50%;
  background: var(--text-muted);
  animation: dotpulse 1.4s infinite ease-in-out both;
}
.thinking-dots .dot:nth-child(1) { animation-delay: -0.32s; }
.thinking-dots .dot:nth-child(2) { animation-delay: -0.16s; }
.thinking-dots .dot:nth-child(3) { animation-delay: 0s; }
@keyframes dotpulse {
  0%, 80%, 100% { transform: scale(0.6); opacity: 0.3; }
  40% { transform: scale(1); opacity: 1; }
}
.thinking-label {
  font-size: 0.78rem;
  color: var(--text-muted);
  margin-left: 0.5rem;
}

/* ── Insight Toast ────────────────────────────────────────────────────────── */
.insight-toast {
  background: var(--accent-light);
  border: 1px solid rgba(16,163,127,0.2);
  border-radius: var(--radius-sm);
  padding: 0.4rem 0.8rem;
  font-size: 0.76rem;
  color: var(--accent);
  display: flex;
  align-items: center;
  gap: 0.35rem;
  margin: 0.4rem 0;
  direction: ltr;
  text-align: left;
}
.warning-toast {
  background: rgba(245,158,11,0.1);
  border: 1px solid rgba(245,158,11,0.2);
  border-radius: var(--radius-sm);
  padding: 0.4rem 0.8rem;
  font-size: 0.76rem;
  color: var(--warning);
  display: flex;
  align-items: center;
  gap: 0.35rem;
  margin: 0.4rem 0;
  direction: ltr;
  text-align: left;
}

/* ── Profile Page ────────────────────────────────────────────────────────── */
.profile-header {
  background: linear-gradient(135deg, #10a37f, #0d8c6d);
  border-radius: var(--radius);
  padding: 1.8rem 2rem;
  margin-bottom: 1.5rem;
  color: #fff;
  position: relative;
  overflow: hidden;
}
.profile-header::after {
  content: "";
  position: absolute;
  top: -40%;
  right: -8%;
  width: 180px;
  height: 180px;
  background: rgba(255,255,255,0.06);
  border-radius: 50%;
}
.profile-header h1 {
  margin: 0 0 0.2rem;
  font-size: 1.5rem;
  font-weight: 700;
}
.profile-header p {
  margin: 0;
  font-size: 0.85rem;
  opacity: 0.85;
}
.profile-avatar {
  width: 64px; height: 64px;
  border-radius: 50%;
  background: rgba(255,255,255,0.2);
  border: 3px solid rgba(255,255,255,0.4);
  display: flex;
  align-items: center;
  justify-content: center;
  margin: 0 auto 0.5rem;
  font-size: 1.8rem;
}
.stat-grid {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 0.6rem;
  margin: 1rem 0;
}
.stat-box {
  background: var(--bg-input);
  border-radius: var(--radius-sm);
  padding: 0.8rem 0.5rem;
  text-align: center;
  border: 1px solid var(--border);
}
.stat-box .stat-val {
  font-size: 1.1rem;
  font-weight: 700;
  color: var(--text-primary);
}
.stat-box .stat-lbl {
  font-size: 0.68rem;
  color: var(--text-muted);
  text-transform: uppercase;
  letter-spacing: 0.04em;
  margin-top: 0.15rem;
}

/* Memory card */
.memory-block {
  background: var(--bg-input);
  border-radius: var(--radius-sm);
  padding: 1rem 1.2rem;
  border-left: 4px solid var(--accent);
  margin: 1rem 0;
  font-size: 0.88rem;
  color: var(--text-primary);
  line-height: 1.6;
  direction: rtl;
  text-align: right;
}
.memory-block-title {
  font-weight: 700;
  font-size: 0.7rem;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--accent);
  margin-bottom: 0.4rem;
  direction: ltr;
  text-align: left;
}

/* Insight card */
.insight-card {
  background: var(--bg-input);
  border-radius: var(--radius-sm);
  padding: 0.8rem 1rem;
  margin: 0.35rem 0;
  border: 1px solid var(--border);
  border-right: 4px solid var(--border);
  direction: rtl;
  text-align: right;
}
.insight-card.conf-high { border-right-color: var(--accent); }
.insight-card.conf-medium { border-right-color: var(--warning); }
.insight-card.conf-low { border-right-color: var(--danger); }
.insight-val { font-weight: 700; font-size: 0.92rem; color: var(--text-primary); margin-bottom: 0.2rem; }
.insight-det { font-size: 0.8rem; color: var(--text-secondary); line-height: 1.5; }
.insight-meta {
  display: flex;
  gap: 0.4rem;
  flex-wrap: wrap;
  align-items: center;
  margin-top: 0.4rem;
  direction: ltr;
  text-align: left;
}
.conf-pill {
  display: inline-flex;
  padding: 0.1rem 0.5rem;
  border-radius: 999px;
  font-size: 0.65rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.03em;
}
.conf-pill.high   { background: var(--accent-light); color: var(--accent); }
.conf-pill.medium { background: rgba(245,158,11,0.12); color: var(--warning); }
.conf-pill.low    { background: rgba(239,68,68,0.12); color: var(--danger); }
.src-pill {
  display: inline-flex;
  padding: 0.1rem 0.5rem;
  border-radius: 999px;
  font-size: 0.65rem;
  font-weight: 600;
  background: rgba(255,255,255,0.06);
  color: var(--text-muted);
}
.date-pill { font-size: 0.65rem; color: var(--text-muted); }

/* Tab buttons */
.tab-row {
  display: flex;
  gap: 0.4rem;
  border-bottom: 1px solid var(--border);
  margin-bottom: 0.8rem;
  padding-bottom: 0;
}
.tab-btn {
  padding: 0.5rem 1rem;
  border-radius: var(--radius-sm) var(--radius-sm) 0 0;
  font-weight: 600;
  font-size: 0.82rem;
  cursor: pointer;
  color: var(--text-muted);
  background: transparent;
  border: 1px solid transparent;
  border-bottom: none;
  transition: all .2s;
}
.tab-btn:hover { color: var(--text-primary); background: var(--bg-hover); }
.tab-btn.active {
  color: var(--text-primary);
  background: var(--bg-input);
  border-color: var(--border);
}

/* Empty state */
.empty-msg {
  text-align: center;
  padding: 2rem 1rem;
  color: var(--text-muted);
}
.empty-msg .empty-icon { font-size: 2.5rem; display: block; margin-bottom: 0.4rem; }
.empty-msg .empty-title { font-size: 0.95rem; font-weight: 600; color: var(--text-secondary); margin-bottom: 0.2rem; }
.empty-msg .empty-hint { font-size: 0.8rem; color: var(--text-muted); }

/* Timeline */
.tl-container { position: relative; padding-left: 1.5rem; direction: ltr; text-align: left; }
.tl-container::before {
  content: "";
  position: absolute;
  left: 0;
  top: 0; bottom: 0;
  width: 2px;
  background: var(--border);
}
.tl-item {
  position: relative;
  padding: 0.4rem 0 0.8rem 0.8rem;
}
.tl-item::before {
  content: "";
  position: absolute;
  left: -1.5rem;
  top: 0.55rem;
  width: 8px; height: 8px;
  border-radius: 50%;
  background: var(--accent);
  border: 2px solid var(--bg-main);
}
.tl-date { font-size: 0.68rem; color: var(--text-muted); margin-bottom: 0.15rem; }
.tl-content {
  font-size: 0.82rem;
  color: var(--text-primary);
  background: var(--bg-input);
  padding: 0.5rem 0.8rem;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border);
}

/* Error card */
.error-card {
  background: rgba(239,68,68,0.1);
  border: 1px solid rgba(239,68,68,0.2);
  border-radius: var(--radius-sm);
  padding: 0.8rem 1rem;
  display: flex;
  align-items: flex-start;
  gap: 0.5rem;
  direction: ltr;
  text-align: left;
}
.error-card .err-icon { font-size: 1.1rem; flex-shrink: 0; }
.error-card .err-text { font-size: 0.85rem; color: #fca5a5; line-height: 1.5; }

/* ── Responsive ──────────────────────────────────────────────────────────── */
@media (max-width: 768px) {
  .stat-grid { grid-template-columns: repeat(2, 1fr); }
}

/* ── Streamlit Overrides ─────────────────────────────────────────────────── */
.stTextInput > div > div > input { border-radius: var(--radius-sm) !important; }
.stNumberInput input { border-radius: var(--radius-sm) !important; }
.stSelectbox div[data-baseweb="select"] > div { border-radius: var(--radius-sm) !important; }
</style>
""",
    unsafe_allow_html=True,
)

# ── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        """
    <div class="sidebar-brand">
      <div class="sidebar-brand-name">Medora</div>
      <div class="sidebar-brand-sub">Medical AI Assistant</div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    page = st.selectbox("Navigation", ["Chat", "Profile"], label_visibility="collapsed")

    st.markdown('<div class="sidebar-label">Configuration</div>', unsafe_allow_html=True)

    st.number_input(
        "User ID",
        min_value=1,
        value=st.session_state.user_id,
        key="user_id_input",
        on_change=lambda: setattr(st.session_state, "user_id", st.session_state.user_id_input),
    )

    st.text_input(
        "API Base URL",
        value=st.session_state.api_base,
        key="api_base_input",
        on_change=lambda: setattr(st.session_state, "api_base", st.session_state.api_base_input),
    )

    st.markdown("---")
    st.markdown(
        '<div style="font-size:0.68rem;color:var(--text-muted);text-align:center;">Medora v1.0</div>',
        unsafe_allow_html=True,
    )

API_BASE = st.session_state.api_base


# ── Helpers ──────────────────────────────────────────────────────────────────
def agent_pill(agent: str) -> str:
    icons = {
        "image": "&#128247; Image",
        "report": "&#128196; Report",
        "chat": "&#128172; Chat",
        "general": "&#9881; General",
        "blocked": "&#128683; Blocked",
        "error": "&#9888; Error",
    }
    cls = agent if agent in icons else "general"
    label = icons.get(agent, f"&#9881; {agent.title()}")
    return f'<div class="agent-pill {cls}">{label}</div>'


def conf_pill(c: str) -> str:
    return f'<span class="conf-pill {c}">{c.title()}</span>'


def src_pill(s: str) -> str:
    return f'<span class="src-pill">{s.title()}</span>'


def insight_html(item: dict) -> str:
    c = item.get("confidence", "low")
    return f"""
    <div class="insight-card conf-{c}">
      <div class="insight-val">{item["value"]}</div>
      <div class="insight-det">{item.get("detail", "")}</div>
      <div class="insight-meta">
        {conf_pill(c)} {src_pill(item.get("source", "—"))}
        <span class="date-pill">{item.get("created_at", "")[:10]}</span>
      </div>
    </div>
    """


# ── Chat Page ────────────────────────────────────────────────────────────────
if page == "Chat":
    # Message history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant" and "agent" in msg:
                st.markdown(agent_pill(msg["agent"]), unsafe_allow_html=True)
            st.markdown(msg["content"])

    # File upload area (above chat input, looks like a bottom toolbar)
    st.markdown('<div class="chat-bottom-bar">', unsafe_allow_html=True)
    st.markdown('<div class="attachment-bar">', unsafe_allow_html=True)

    # Show attached file info or upload prompt
    if st.session_state.get("uploaded_file_ref") is not None:
        uf = st.session_state.uploaded_file_ref
        st.markdown(
            f'<div class="file-attached">&#128206; {uf.name} ({round(uf.size / 1024, 1)} KB)</div>',
            unsafe_allow_html=True,
        )
        if st.button("Remove", key="remove_file", type="secondary"):
            st.session_state.uploaded_file_ref = None
            st.session_state.current_file_id = None
            st.session_state.file_uploader_counter = st.session_state.get("file_uploader_counter", 0) + 1
            st.rerun()
    else:
        st.markdown(
            '<span class="att-label">Attach:</span>',
            unsafe_allow_html=True,
        )

    # File uploader with dynamic key (allows resetting after send/remove)
    uploader_key = f"file_upload_{st.session_state.get('file_uploader_counter', 0)}"
    uploaded_file = st.file_uploader(
        "Attach image or PDF",
        type=["jpg", "jpeg", "png", "pdf"],
        label_visibility="collapsed",
        key=uploader_key,
    )

    # Only store + rerun for NEW file uploads (prevents infinite loop on chat_input reruns)
    if uploaded_file is not None:
        file_id = f"{uploaded_file.name}_{uploaded_file.size}"
        if st.session_state.get("current_file_id") != file_id:
            st.session_state.uploaded_file_ref = uploaded_file
            st.session_state.current_file_id = file_id
            st.rerun()
    elif st.session_state.get("current_file_id") is not None:
        # File was cleared from the uploader
        st.session_state.uploaded_file_ref = None
        st.session_state.current_file_id = None

    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # Chat input
    if prompt := st.chat_input("Ask a medical question in Arabic or English..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            placeholder = st.empty()
            placeholder.markdown(
                '<div class="thinking-dots"><span class="dot"></span><span class="dot"></span><span class="dot"></span>'
                '<span class="thinking-label">Analyzing...</span></div>',
                unsafe_allow_html=True,
            )

            try:
                uploaded = st.session_state.get("uploaded_file_ref")
                files = None
                if uploaded is not None:
                    files = {"file": (uploaded.name, uploaded.getvalue(), uploaded.type)}
                    st.session_state.uploaded_file_ref = None
                    st.session_state.current_file_id = None
                    st.session_state.file_uploader_counter = st.session_state.get("file_uploader_counter", 0) + 1
                data = {"user_id": st.session_state.user_id, "message": prompt}
                resp = requests.post(f"{API_BASE}/chat", data=data, files=files, timeout=120)
                resp.raise_for_status()
                result = resp.json()
            except Exception as e:
                result = {
                    "response": f"Error: {e}",
                    "agent_used": "error",
                    "insights_saved": 0,
                    "warning": "",
                }

            agent = result.get("agent_used", "general")
            placeholder.empty()
            st.markdown(agent_pill(agent), unsafe_allow_html=True)
            st.markdown(result["response"])

            if result.get("insights_saved", 0) > 0:
                st.markdown(
                    f'<div class="insight-toast">&#128190; {result["insights_saved"]} insights saved</div>',
                    unsafe_allow_html=True,
                )
            if result.get("warning"):
                st.markdown(
                    f'<div class="warning-toast">&#9888; {result["warning"]}</div>',
                    unsafe_allow_html=True,
                )

        st.session_state.messages.append(
            {"role": "assistant", "content": result["response"], "agent": agent}
        )


# ── Profile Page ────────────────────────────────────────────────────────────
elif page == "Profile":
    try:
        resp = requests.get(f"{API_BASE}/users/{st.session_state.user_id}/profile", timeout=10)
        resp.raise_for_status()
        profile = resp.json()
    except Exception as e:
        st.markdown(
            f'<div class="error-card"><span class="err-icon">&#9888;</span><span class="err-text">Could not load profile: {e}</span></div>',
            unsafe_allow_html=True,
        )
        st.stop()

    name = profile.get("name", "Unknown")
    age = profile.get("age", "—")
    gender = profile.get("gender", "—")
    blood_type = profile.get("blood_type", "—")
    count = profile.get("interaction_count", 0)
    last_seen = profile.get("last_seen", "—")
    g_icon = "&#9792;" if (gender or "").lower() in ["female", "f"] else "&#9794;"

    st.markdown(
        f"""
    <div class="profile-header">
      <div class="profile-avatar">{g_icon}</div>
      <h1>{name}</h1>
      <p>ID: {st.session_state.user_id}</p>
    </div>
    <div class="stat-grid">
      <div class="stat-box"><div class="stat-val">{age}</div><div class="stat-lbl">Age</div></div>
      <div class="stat-box"><div class="stat-val">{gender}</div><div class="stat-lbl">Gender</div></div>
      <div class="stat-box"><div class="stat-val">{blood_type}</div><div class="stat-lbl">Blood</div></div>
      <div class="stat-box"><div class="stat-val">{count}</div><div class="stat-lbl">Chats</div></div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    # Memory
    if profile.get("memory_summary"):
        st.markdown(
            f'<div class="memory-block"><div class="memory-block-title">Memory Summary</div>{profile["memory_summary"]}</div>',
            unsafe_allow_html=True,
        )

    # Insight tabs
    insights = profile.get("insights", {})
    tab_names = {
        "diseases": ("&#9764;", "Diseases"),
        "findings": ("&#128270;", "Findings"),
        "medications": ("&#128138;", "Medications"),
    }
    tab_cols = st.columns(len(tab_names))
    for idx, (key, (icon, label)) in enumerate(tab_names.items()):
        items = insights.get(key, [])
        badge = f" ({len(items)})" if items else ""
        with tab_cols[idx]:
            if st.button(f"{icon} {label}{badge}", key=f"tab_{key}", use_container_width=True):
                st.session_state.profile_tab = label
                st.rerun()

    active_key = None
    for key, (_icon, label) in tab_names.items():
        if label == st.session_state.get("profile_tab", "Diseases"):
            active_key = key
            break

    if active_key:
        items = insights.get(active_key, [])
        if items:
            st.markdown("".join(insight_html(i) for i in items), unsafe_allow_html=True)
        else:
            st.markdown(
                f'<div class="empty-msg"><span class="empty-icon">&#128203;</span>'
                f'<div class="empty-title">No {active_key.title()} Yet</div>'
                f'<div class="empty-hint">Items will appear as you chat with the assistant.</div></div>',
                unsafe_allow_html=True,
            )

    # Other categories
    for cat in [k for k in insights if k not in tab_names]:
        items = insights[cat]
        if not items:
            continue
        st.markdown(f'<div style="font-weight:700;font-size:0.95rem;color:var(--text-primary);margin:1.2rem 0 0.4rem;">{cat.replace("_"," ").title()}</div>', unsafe_allow_html=True)
        st.markdown("".join(insight_html(i) for i in items), unsafe_allow_html=True)

    # Timeline
    if count > 0:
        st.markdown(
            '<div style="font-weight:700;font-size:0.95rem;color:var(--text-primary);margin:1.5rem 0 0.5rem;">&#128338; Timeline</div>',
            unsafe_allow_html=True,
        )
        entries = []
        for cat_key, cat_items in insights.items():
            for item in cat_items:
                ts = item.get("created_at", "")[:16].replace("T", " ")
                if ts:
                    entries.append((ts, f"{item['value']} ({cat_key.replace('_',' ').title()})"))
        seen, unique = set(), []
        for ts, text in sorted(entries, reverse=True):
            if ts not in seen:
                seen.add(ts)
                unique.append((ts, text))
        if unique:
            html = '<div class="tl-container">'
            for ts, text in unique[:20]:
                html += f'<div class="tl-item"><div class="tl-date">{ts}</div><div class="tl-content">{text}</div></div>'
            html += "</div>"
            st.markdown(html, unsafe_allow_html=True)