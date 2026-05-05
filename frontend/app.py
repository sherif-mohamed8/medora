"""Streamlit frontend for the Medical AI Assistant (chat and profile views)."""

import requests
import streamlit as st

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Medical AI Assistant",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Session State Defaults ───────────────────────────────────────────────────
if "user_id" not in st.session_state:
    st.session_state.user_id = 1
if "api_base" not in st.session_state:
    st.session_state.api_base = "http://localhost:8000"
if "profile_tab" not in st.session_state:
    st.session_state.profile_tab = "Diseases"

# ── Comprehensive CSS ────────────────────────────────────────────────────────
st.markdown(
    """
<style>
/* ── Root Variables & Global ─────────────────────────────────────────────── */
:root {
  --primary:        #0d6efd;
  --primary-dark:    #0a58ca;
  --primary-light:   #e7f1ff;
  --accent-green:    #10b981;
  --accent-green-bg: #ecfdf5;
  --accent-orange:   #f59e0b;
  --accent-orange-bg:#fffbeb;
  --accent-red:      #ef4444;
  --accent-red-bg:   #fef2f2;
  --surface:         #ffffff;
  --surface-alt:     #f8fafc;
  --border:          #e2e8f0;
  --text-primary:    #1e293b;
  --text-secondary:  #64748b;
  --gradient-start:  #0d6efd;
  --gradient-end:    #10b981;
  --shadow-sm:       0 1px 3px rgba(0,0,0,.08);
  --shadow-md:       0 4px 12px rgba(0,0,0,.1);
  --shadow-lg:       0 8px 24px rgba(0,0,0,.12);
  --radius-sm:       8px;
  --radius-md:       12px;
  --radius-lg:       16px;
  --transition:      all .25s ease;
}

/* ── Hide Streamlit Chrome ───────────────────────────────────────────────── */
#MainMenu, footer, header { visibility: hidden; }
.stDeployButton { display: none; }

/* ── Body & Typography ───────────────────────────────────────────────────── */
.stApp {
  background: linear-gradient(135deg, #f0f4ff 0%, #f8fafc 50%, #ecfdf5 100%);
  background-attachment: fixed;
}

/* ── Sidebar ─────────────────────────────────────────────────────────────── */
section[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%) !important;
  border-right: none !important;
}
section[data-testid="stSidebar"] .stMarkdown,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span {
  color: #e2e8f0 !important;
}
section[data-testid="stSidebar"] .stSelectbox label,
section[data-testid="stSidebar"] .stNumberInput label {
  color: #94a3b8 !important;
  font-size: 0.8rem;
  text-transform: uppercase;
  letter-spacing: 0.05em;
}

.sidebar-logo {
  text-align: center;
  padding: 1.5rem 1rem 1rem;
  border-bottom: 1px solid rgba(255,255,255,.08);
  margin-bottom: 1rem;
}
.sidebar-logo .logo-icon {
  font-size: 2.4rem;
  display: block;
  margin-bottom: 0.4rem;
}
.sidebar-logo .logo-title {
  font-size: 1.1rem;
  font-weight: 700;
  color: #ffffff;
  letter-spacing: 0.02em;
}
.sidebar-logo .logo-subtitle {
  font-size: 0.75rem;
  color: #94a3b8;
  margin-top: 0.15rem;
}

.sidebar-section-label {
  font-size: 0.7rem;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: #64748b;
  margin: 1.2rem 0 0.4rem;
  padding-left: 0.2rem;
}

/* ── Gradient Header ─────────────────────────────────────────────────────── */
.page-header {
  background: linear-gradient(135deg, var(--gradient-start), var(--gradient-end));
  border-radius: var(--radius-lg);
  padding: 1.6rem 2rem;
  margin-bottom: 1.5rem;
  color: #fff;
  box-shadow: var(--shadow-md);
  position: relative;
  overflow: hidden;
}
.page-header::after {
  content: "";
  position: absolute;
  top: -50%;
  right: -10%;
  width: 200px;
  height: 200px;
  background: rgba(255,255,255,0.06);
  border-radius: 50%;
}
.page-header h1 {
  margin: 0 0 0.25rem;
  font-size: 1.6rem;
  font-weight: 700;
  color: #fff;
}
.page-header p {
  margin: 0;
  font-size: 0.88rem;
  opacity: 0.85;
}

/* ── Chat Layout ─────────────────────────────────────────────────────────── */
.chat-container {
  display: flex;
  gap: 1.5rem;
}
.chat-main {
  flex: 3;
  min-width: 0;
}
.chat-sidebar {
  flex: 1;
  min-width: 280px;
}

/* ── Chat Bubbles ────────────────────────────────────────────────────────── */
.stChatMessage {
  direction: rtl;
  text-align: right;
  padding: 0.8rem 0 !important;
}
.stChatMessage p {
  font-family: 'IBM Plex Sans Arabic', 'Noto Sans Arabic', 'Arial', sans-serif;
  line-height: 1.7;
}
/* User bubble */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatar-User"]) {
  background: var(--primary-light) !important;
  border-radius: var(--radius-md) var(--radius-md) 4px var(--radius-md) !important;
  padding: 0.9rem 1.1rem !important;
  margin: 0.4rem 0 !important;
  border: 1px solid #c5dcfa;
  box-shadow: var(--shadow-sm);
}
/* Assistant bubble */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatar-Assistant"]) {
  background: var(--surface) !important;
  border-radius: var(--radius-md) var(--radius-md) var(--radius-md) 4px !important;
  padding: 0.9rem 1.1rem !important;
  margin: 0.4rem 0 !important;
  border: 1px solid var(--border);
  box-shadow: var(--shadow-sm);
}

/* ── Agent Badge ──────────────────────────────────────────────────────────── */
.agent-badge {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  padding: 0.2rem 0.65rem;
  border-radius: 999px;
  font-size: 0.7rem;
  font-weight: 600;
  letter-spacing: 0.03em;
  margin-bottom: 0.5rem;
  direction: ltr;
  text-align: left;
}
.agent-badge.image   { background: #ede9fe; color: #7c3aed; }
.agent-badge.report  { background: #fef3c7; color: #b45309; }
.agent-badge.chat    { background: var(--accent-green-bg); color: #047857; }
.agent-badge.general { background: var(--primary-light); color: var(--primary-dark); }
.agent-badge.error   { background: var(--accent-red-bg); color: #b91c1c; }

/* ── Thinking Indicator ──────────────────────────────────────────────────── */
.thinking-indicator {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  padding: 0.6rem 1rem;
  direction: ltr;
}
.thinking-indicator .dot {
  width: 8px; height: 8px;
  border-radius: 50%;
  background: var(--primary);
  animation: bounce 1.4s infinite ease-in-out both;
}
.thinking-indicator .dot:nth-child(1) { animation-delay: -0.32s; }
.thinking-indicator .dot:nth-child(2) { animation-delay: -0.16s; }
.thinking-indicator .dot:nth-child(3) { animation-delay: 0s; }
@keyframes bounce {
  0%, 80%, 100% { transform: scale(0); opacity: 0.4; }
  40%           { transform: scale(1);  opacity: 1; }
}
.thinking-text {
  font-size: 0.82rem;
  color: var(--text-secondary);
  font-weight: 500;
}

/* ── File Upload Area ────────────────────────────────────────────────────── */
.upload-area {
  background: var(--surface);
  border: 2px dashed var(--border);
  border-radius: var(--radius-md);
  padding: 1.5rem 1rem;
  text-align: center;
  transition: var(--transition);
  cursor: pointer;
}
.upload-area:hover {
  border-color: var(--primary);
  background: var(--primary-light);
}
.upload-area .upload-icon {
  font-size: 2rem;
  display: block;
  margin-bottom: 0.4rem;
}
.upload-area .upload-title {
  font-weight: 600;
  font-size: 0.9rem;
  color: var(--text-primary);
}
.upload-area .upload-hint {
  font-size: 0.75rem;
  color: var(--text-secondary);
  margin-top: 0.25rem;
}

/* ── Profile Card ────────────────────────────────────────────────────────── */
.profile-card {
  background: var(--surface);
  border-radius: var(--radius-lg);
  box-shadow: var(--shadow-md);
  overflow: hidden;
  margin-bottom: 1.5rem;
}
.profile-card-header {
  background: linear-gradient(135deg, var(--gradient-start), var(--gradient-end));
  padding: 2rem 2rem 1.5rem;
  text-align: center;
  color: #fff;
  position: relative;
}
.profile-card-header::after {
  content: "";
  position: absolute;
  bottom: -1px; left: 0; right: 0;
  height: 24px;
  background: var(--surface);
  border-radius: var(--radius-lg) var(--radius-lg) 0 0;
}
.profile-avatar {
  width: 72px; height: 72px;
  border-radius: 50%;
  background: rgba(255,255,255,0.2);
  border: 3px solid rgba(255,255,255,0.5);
  display: flex;
  align-items: center;
  justify-content: center;
  margin: 0 auto 0.6rem;
  font-size: 2rem;
}
.profile-card-header h2 {
  margin: 0;
  font-size: 1.35rem;
  font-weight: 700;
  color: #fff;
}
.profile-card-header p {
  margin: 0.15rem 0 0;
  font-size: 0.82rem;
  opacity: 0.8;
}
.profile-card-body {
  padding: 0.8rem 1.5rem 1.5rem;
}

/* ── Stats Row ────────────────────────────────────────────────────────────── */
.stats-row {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 0.75rem;
  margin-bottom: 1.2rem;
}
.stat-card {
  background: var(--surface-alt);
  border-radius: var(--radius-md);
  padding: 0.9rem 0.6rem;
  text-align: center;
  border: 1px solid var(--border);
  transition: var(--transition);
}
.stat-card:hover {
  box-shadow: var(--shadow-sm);
  transform: translateY(-2px);
  border-color: var(--primary);
}
.stat-icon {
  font-size: 1.4rem;
  margin-bottom: 0.25rem;
}
.stat-value {
  font-size: 1.15rem;
  font-weight: 700;
  color: var(--text-primary);
}
.stat-label {
  font-size: 0.7rem;
  color: var(--text-secondary);
  text-transform: uppercase;
  letter-spacing: 0.04em;
}

/* ── Memory Summary ──────────────────────────────────────────────────────── */
.memory-card {
  background: linear-gradient(135deg, #eff6ff, #f0fdf4);
  border-radius: var(--radius-md);
  padding: 1rem 1.2rem;
  border-left: 4px solid var(--primary);
  margin-bottom: 1.2rem;
  font-size: 0.88rem;
  color: var(--text-primary);
  line-height: 1.6;
  direction: rtl;
  text-align: right;
  font-family: 'IBM Plex Sans Arabic', 'Noto Sans Arabic', 'Arial', sans-serif;
}
.memory-card-title {
  font-weight: 700;
  font-size: 0.72rem;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--primary-dark);
  margin-bottom: 0.4rem;
  direction: ltr;
  text-align: left;
}

/* ── Profile Tabs ────────────────────────────────────────────────────────── */
.profile-tabs {
  display: flex;
  gap: 0.5rem;
  margin-bottom: 1rem;
  border-bottom: 2px solid var(--border);
  padding-bottom: 0;
}
.profile-tab {
  padding: 0.55rem 1.1rem;
  border-radius: var(--radius-sm) var(--radius-sm) 0 0;
  font-weight: 600;
  font-size: 0.82rem;
  cursor: pointer;
  transition: var(--transition);
  border: 2px solid transparent;
  border-bottom: none;
  color: var(--text-secondary);
  background: transparent;
}
.profile-tab:hover {
  color: var(--primary);
  background: var(--primary-light);
}
.profile-tab.active {
  color: var(--primary);
  background: var(--surface);
  border-color: var(--border);
  position: relative;
}
.profile-tab.active::after {
  content: "";
  position: absolute;
  bottom: -2px;
  left: 0; right: 0;
  height: 2px;
  background: var(--surface);
}

/* ── Insight Cards ────────────────────────────────────────────────────────── */
.insight-card {
  background: var(--surface);
  border-radius: var(--radius-md);
  padding: 0.9rem 1.1rem;
  margin: 0.4rem 0;
  border: 1px solid var(--border);
  border-right: 4px solid var(--border);
  transition: var(--transition);
  direction: rtl;
  text-align: right;
  font-family: 'IBM Plex Sans Arabic', 'Noto Sans Arabic', 'Arial', sans-serif;
  box-shadow: var(--shadow-sm);
}
.insight-card:hover {
  box-shadow: var(--shadow-md);
  transform: translateX(-3px);
}
.insight-card.confidence-high {
  border-right-color: var(--accent-green);
  background: linear-gradient(to left, var(--accent-green-bg), var(--surface));
}
.insight-card.confidence-medium {
  border-right-color: var(--accent-orange);
  background: linear-gradient(to left, var(--accent-orange-bg), var(--surface));
}
.insight-card.confidence-low {
  border-right-color: var(--accent-red);
  background: linear-gradient(to left, var(--accent-red-bg), var(--surface));
}
.insight-value {
  font-weight: 700;
  font-size: 0.95rem;
  color: var(--text-primary);
  margin-bottom: 0.25rem;
}
.insight-detail {
  font-size: 0.82rem;
  color: var(--text-secondary);
  line-height: 1.5;
}
.insight-meta {
  display: flex;
  gap: 0.5rem;
  flex-wrap: wrap;
  align-items: center;
  margin-top: 0.5rem;
  direction: ltr;
  text-align: left;
}

/* ── Confidence Badge ────────────────────────────────────────────────────── */
.conf-badge {
  display: inline-flex;
  align-items: center;
  padding: 0.15rem 0.55rem;
  border-radius: 999px;
  font-size: 0.68rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.04em;
}
.conf-badge.high   { background: var(--accent-green-bg); color: #047857; }
.conf-badge.medium { background: var(--accent-orange-bg); color: #b45309; }
.conf-badge.low    { background: var(--accent-red-bg);    color: #b91c1c; }

/* ── Source Badge ─────────────────────────────────────────────────────────── */
.source-badge {
  display: inline-flex;
  align-items: center;
  gap: 0.25rem;
  padding: 0.15rem 0.55rem;
  border-radius: 999px;
  font-size: 0.68rem;
  font-weight: 600;
  background: #f1f5f9;
  color: var(--text-secondary);
}
.source-badge.image  { background: #ede9fe; color: #7c3aed; }
.source-badge.report { background: #fef3c7; color: #b45309; }
.source-badge.chat   { background: var(--accent-green-bg); color: #047857; }

/* ── Date Tag ─────────────────────────────────────────────────────────────── */
.date-tag {
  font-size: 0.68rem;
  color: var(--text-secondary);
}

/* ── Interaction Stats Bar ───────────────────────────────────────────────── */
.interaction-bar {
  display: flex;
  align-items: center;
  gap: 1.2rem;
  padding: 0.7rem 1.2rem;
  background: var(--surface-alt);
  border-radius: var(--radius-md);
  border: 1px solid var(--border);
  margin-bottom: 1rem;
  direction: ltr;
  text-align: left;
}
.interaction-bar .ib-item {
  display: flex;
  align-items: center;
  gap: 0.35rem;
  font-size: 0.82rem;
  color: var(--text-secondary);
}
.interaction-bar .ib-item strong {
  color: var(--text-primary);
}

/* ── Timeline ────────────────────────────────────────────────────────────── */
.timeline {
  position: relative;
  padding-right: 1.5rem;
  direction: ltr;
  text-align: left;
}
.timeline::before {
  content: "";
  position: absolute;
  right: 0;
  top: 0; bottom: 0;
  width: 2px;
  background: var(--border);
}
.timeline-item {
  position: relative;
  padding: 0.5rem 0 1rem 0;
  padding-right: 1.2rem;
}
.timeline-item::before {
  content: "";
  position: absolute;
  right: -1.5rem;
  top: 0.65rem;
  width: 10px; height: 10px;
  border-radius: 50%;
  background: var(--primary);
  border: 2px solid #fff;
  box-shadow: 0 0 0 2px var(--border);
}
.timeline-item .tl-date {
  font-size: 0.7rem;
  color: var(--text-secondary);
  margin-bottom: 0.2rem;
}
.timeline-item .tl-content {
  font-size: 0.85rem;
  color: var(--text-primary);
  background: var(--surface);
  padding: 0.6rem 0.9rem;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border);
  box-shadow: var(--shadow-sm);
}

/* ── Empty State ──────────────────────────────────────────────────────────── */
.empty-state {
  text-align: center;
  padding: 2.5rem 1rem;
  color: var(--text-secondary);
}
.empty-state .empty-icon {
  font-size: 3rem;
  display: block;
  margin-bottom: 0.5rem;
}
.empty-state .empty-title {
  font-size: 1.05rem;
  font-weight: 600;
  color: var(--text-primary);
  margin-bottom: 0.3rem;
}
.empty-state .empty-hint {
  font-size: 0.82rem;
  color: var(--text-secondary);
}

/* ── Error Card ──────────────────────────────────────────────────────────── */
.error-card {
  background: var(--accent-red-bg);
  border: 1px solid #fecaca;
  border-radius: var(--radius-md);
  padding: 1rem 1.2rem;
  display: flex;
  align-items: flex-start;
  gap: 0.6rem;
  direction: ltr;
  text-align: left;
}
.error-card .error-icon { font-size: 1.3rem; flex-shrink: 0; }
.error-card .error-text { font-size: 0.88rem; color: #991b1b; line-height: 1.5; }

/* ── Info Toast ──────────────────────────────────────────────────────────── */
.info-toast {
  background: var(--primary-light);
  border: 1px solid #bfdbfe;
  border-radius: var(--radius-sm);
  padding: 0.55rem 0.9rem;
  font-size: 0.82rem;
  color: var(--primary-dark);
  display: flex;
  align-items: center;
  gap: 0.4rem;
  margin: 0.5rem 0;
  direction: ltr;
  text-align: left;
}
.warning-toast {
  background: var(--accent-orange-bg);
  border: 1px solid #fde68a;
  border-radius: var(--radius-sm);
  padding: 0.55rem 0.9rem;
  font-size: 0.82rem;
  color: #92400e;
  display: flex;
  align-items: center;
  gap: 0.4rem;
  margin: 0.5rem 0;
  direction: ltr;
  text-align: left;
}

/* ── Responsive ──────────────────────────────────────────────────────────── */
@media (max-width: 768px) {
  .stats-row { grid-template-columns: repeat(2, 1fr); }
  .chat-container { flex-direction: column; }
  .chat-sidebar { min-width: unset; }
}

/* ── Streamlit Overrides ──────────────────────────────────────────────────── */
.stChatInput {
  border-radius: var(--radius-md) !important;
}
.stTextInput > div > div > input {
  border-radius: var(--radius-sm) !important;
}
.stNumberInput input {
  border-radius: var(--radius-sm) !important;
}
.stSelectbox div[data-baseweb="select"] > div {
  border-radius: var(--radius-sm) !important;
}
</style>

<!-- Google Fonts for Arabic -->
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;500;600;700&display=swap" rel="stylesheet">
""",
    unsafe_allow_html=True,
)

# ── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        """
    <div class="sidebar-logo">
      <span class="logo-icon">&#9764;</span>
      <div class="logo-title">Medical AI</div>
      <div class="logo-subtitle">Intelligent Health Assistant</div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    page = st.selectbox("Navigation", ["Chat", "Profile"], label_visibility="collapsed")

    st.markdown('<div class="sidebar-section-label">Configuration</div>', unsafe_allow_html=True)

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
        '<div style="font-size:0.7rem;color:#64748b;text-align:center;">v1.0 &middot; Powered by Multi-Agent AI</div>',
        unsafe_allow_html=True,
    )

API_BASE = st.session_state.api_base

# ── Helper Functions ─────────────────────────────────────────────────────────


def agent_badge_html(agent_used: str) -> str:
    """Return an HTML badge for the agent type."""
    icons = {
        "image": "&#128247; Image Agent",
        "report": "&#128196; Report Agent",
        "chat": "&#128172; Chat Agent",
        "general": "&#9881; General Agent",
        "error": "&#9888; Error",
    }
    cls = agent_used if agent_used in icons else "general"
    label = icons.get(agent_used, f"&#9881; {agent_used.title()}")
    return f'<div class="agent-badge {cls}">{label}</div>'


def confidence_badge(conf: str) -> str:
    return f'<span class="conf-badge {conf}">{conf.title()}</span>'


def source_badge(source: str) -> str:
    icons = {"image": "&#128247;", "report": "&#128196;", "chat": "&#128172;"}
    icon = icons.get(source, "&#128196;")
    return f'<span class="source-badge {source}">{icon} {source.title()}</span>'


def insight_card_html(item: dict) -> str:
    conf = item.get("confidence", "low")
    return f"""
    <div class="insight-card confidence-{conf}">
      <div class="insight-value">{item["value"]}</div>
      <div class="insight-detail">{item.get("detail", "")}</div>
      <div class="insight-meta">
        {confidence_badge(conf)}
        {source_badge(item.get("source", "—"))}
        <span class="date-tag">&#128197; {item.get("created_at", "")[:10]}</span>
      </div>
    </div>
    """


def error_card_html(msg: str) -> str:
    return f"""
    <div class="error-card">
      <span class="error-icon">&#9888;</span>
      <span class="error-text">{msg}</span>
    </div>
    """


def empty_state_html(icon: str, title: str, hint: str) -> str:
    return f"""
    <div class="empty-state">
      <span class="empty-icon">{icon}</span>
      <div class="empty-title">{title}</div>
      <div class="empty-hint">{hint}</div>
    </div>
    """


# ── Chat Page ────────────────────────────────────────────────────────────────
if page == "Chat":
    st.markdown(
        """
    <div class="page-header">
      <h1>Medical AI Assistant</h1>
      <p>Ask medical questions, upload X-rays or PDF lab reports. Supports Arabic and English.</p>
    </div>
    """,
        unsafe_allow_html=True,
    )

    # Two-column layout
    chat_col, upload_col = st.columns([3, 1], gap="large")

    with chat_col:
        if "messages" not in st.session_state:
            st.session_state.messages = []

        # Display existing messages
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                # Show agent badge on assistant messages
                if msg["role"] == "assistant" and "agent_used" in msg:
                    st.markdown(agent_badge_html(msg["agent_used"]), unsafe_allow_html=True)
                st.markdown(msg["content"])

        # Chat input
        if prompt := st.chat_input("Type your message (Arabic or English)..."):
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                # Thinking indicator
                st.markdown(
                    """
                <div class="thinking-indicator">
                  <span class="dot"></span>
                  <span class="dot"></span>
                  <span class="dot"></span>
                  <span class="thinking-text">Analyzing your request...</span>
                </div>
                """,
                    unsafe_allow_html=True,
                )

                try:
                    uploaded = st.session_state.get("uploaded_file_ref")
                    files = None
                    if uploaded is not None:
                        files = {"file": (uploaded.name, uploaded.getvalue(), uploaded.type)}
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

                # Clear thinking indicator area by replacing with result
                agent_used = result.get("agent_used", "general")
                st.markdown(agent_badge_html(agent_used), unsafe_allow_html=True)
                st.markdown(result["response"])

                if result.get("insights_saved", 0) > 0:
                    st.markdown(
                        f'<div class="info-toast">&#128190; Saved {result["insights_saved"]} insights to your profile</div>',
                        unsafe_allow_html=True,
                    )
                if result.get("warning"):
                    st.markdown(
                        f'<div class="warning-toast">&#9888; {result["warning"]}</div>',
                        unsafe_allow_html=True,
                    )

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": result["response"],
                    "agent_used": agent_used,
                }
            )

    with upload_col:
        st.markdown(
            """
        <div class="upload-area">
          <span class="upload-icon">&#128206;</span>
          <div class="upload-title">Upload Files</div>
          <div class="upload-hint">Drag & drop or browse &middot; JPG, PNG, PDF</div>
        </div>
        """,
            unsafe_allow_html=True,
        )

        uploaded_file = st.file_uploader(
            "Upload image or PDF",
            type=["jpg", "jpeg", "png", "pdf"],
            label_visibility="collapsed",
            key="file_uploader_widget",
        )

        if uploaded_file is not None:
            st.session_state.uploaded_file_ref = uploaded_file
            st.markdown(
                f"""
            <div class="info-toast">&#128196; {uploaded_file.name} ({round(uploaded_file.size / 1024, 1)} KB)</div>
            """,
                unsafe_allow_html=True,
            )
        else:
            st.session_state.uploaded_file_ref = None

        # Quick tips
        st.markdown(
            """
        <div style="margin-top:1.2rem; padding:0.8rem; background:var(--surface-alt); border-radius:var(--radius-sm); border:1px solid var(--border);">
          <div style="font-weight:600; font-size:0.8rem; color:var(--text-primary); margin-bottom:0.4rem;">&#128161; Quick Tips</div>
          <div style="font-size:0.75rem; color:var(--text-secondary); line-height:1.6;">
            Upload X-rays for image analysis<br>
            Upload PDFs for report parsing<br>
            Type questions in Arabic or English
          </div>
        </div>
        """,
            unsafe_allow_html=True,
        )


# ── Profile Page ─────────────────────────────────────────────────────────────
elif page == "Profile":
    st.markdown(
        """
    <div class="page-header">
      <h1>Patient Profile</h1>
      <p>Comprehensive view of patient data, insights, and interaction history.</p>
    </div>
    """,
        unsafe_allow_html=True,
    )

    try:
        resp = requests.get(f"{API_BASE}/users/{st.session_state.user_id}/profile", timeout=10)
        resp.raise_for_status()
        profile = resp.json()
    except Exception as e:
        st.markdown(error_card_html(f"Could not load profile: {e}"), unsafe_allow_html=True)
        st.stop()

    # ── Profile Card ────────────────────────────────────────────────────────
    name = profile.get("name", "Unknown")
    age = profile.get("age", "—")
    gender = profile.get("gender", "—")
    blood_type = profile.get("blood_type", "—")
    interaction_count = profile.get("interaction_count", 0)
    last_seen = profile.get("last_seen", "—")

    gender_icon = "&#9792;" if gender.lower() in ["female", "f"] else "&#9794;"

    st.markdown(
        f"""
    <div class="profile-card">
      <div class="profile-card-header">
        <div class="profile-avatar">{gender_icon}</div>
        <h2>{name}</h2>
        <p>ID: {st.session_state.user_id}</p>
      </div>
      <div class="profile-card-body">
        <div class="stats-row">
          <div class="stat-card">
            <div class="stat-icon">&#128100;</div>
            <div class="stat-value">{age}</div>
            <div class="stat-label">Age</div>
          </div>
          <div class="stat-card">
            <div class="stat-icon">{gender_icon}</div>
            <div class="stat-value">{gender}</div>
            <div class="stat-label">Gender</div>
          </div>
          <div class="stat-card">
            <div class="stat-icon">&#129656;</div>
            <div class="stat-value">{blood_type}</div>
            <div class="stat-label">Blood Type</div>
          </div>
          <div class="stat-card">
            <div class="stat-icon">&#128172;</div>
            <div class="stat-value">{interaction_count}</div>
            <div class="stat-label">Interactions</div>
          </div>
        </div>
        <div class="interaction-bar">
          <div class="ib-item">&#128197; <strong>Last Seen:</strong> {last_seen}</div>
          <div class="ib-item">&#128202; <strong>Interactions:</strong> {interaction_count}</div>
        </div>
      </div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    # ── Memory Summary ──────────────────────────────────────────────────────
    if profile.get("memory_summary"):
        st.markdown(
            f"""
        <div class="memory-card">
          <div class="memory-card-title">Memory Summary</div>
          {profile["memory_summary"]}
        </div>
        """,
            unsafe_allow_html=True,
        )

    # ── Insight Tabs ────────────────────────────────────────────────────────
    insights = profile.get("insights", {})
    tab_names = {
        "diseases": ("&#9764;", "Diseases"),
        "findings": ("&#128270;", "Findings"),
        "medications": ("&#128138;", "Medications"),
    }

    # Tab bar
    tab_cols = st.columns(len(tab_names))

    for idx, (key, (icon, label)) in enumerate(tab_names.items()):
        items = insights.get(key, [])
        count_badge = f" ({len(items)})" if items else ""
        with tab_cols[idx]:
            if st.button(
                f"{icon} {label}{count_badge}",
                key=f"tab_{key}",
                use_container_width=True,
            ):
                st.session_state.profile_tab = label
                st.rerun()

    # Display selected tab content
    active_key = None
    for key, (_icon, label) in tab_names.items():
        if label == st.session_state.profile_tab:
            active_key = key
            break

    if active_key:
        items = insights.get(active_key, [])
        if items:
            st.markdown("".join(insight_card_html(item) for item in items), unsafe_allow_html=True)
        else:
            empty_icons = {
                "diseases": "&#9764;",
                "findings": "&#128270;",
                "medications": "&#128138;",
            }
            empty_hints = {
                "diseases": "Diseases will appear here when detected through your conversations.",
                "findings": "Clinical findings will be listed here as they are identified.",
                "medications": "Medications will be tracked here from your reports and chats.",
            }
            st.markdown(
                empty_state_html(
                    empty_icons.get(active_key, "&#128196;"),
                    f"No {active_key.replace('_', ' ').title()} Yet",
                    empty_hints.get(active_key, "Items will appear here as they are identified."),
                ),
                unsafe_allow_html=True,
            )

    # ── Other insight categories (outside tabs) ────────────────────────────
    other_categories = [k for k in insights if k not in tab_names]
    for category in other_categories:
        items = insights[category]
        if not items:
            continue
        st.markdown(
            f"""
        <div style="font-weight:700; font-size:1rem; color:var(--text-primary); margin:1.5rem 0 0.5rem;">
          {category.replace("_", " ").title()}
        </div>
        """,
            unsafe_allow_html=True,
        )
        st.markdown("".join(insight_card_html(item) for item in items), unsafe_allow_html=True)

    # ── Interaction Timeline (built from insight timestamps) ─────────────────
    if interaction_count > 0:
        st.markdown(
            """
        <div style="font-weight:700; font-size:1rem; color:var(--text-primary); margin:1.5rem 0 0.5rem;">
          &#128338; Interaction Timeline
        </div>
        """,
            unsafe_allow_html=True,
        )
        # Build a simple timeline from insight timestamps
        timeline_entries = []
        for cat_key, cat_items in insights.items():
            for item in cat_items:
                ts = item.get("created_at", "")[:16].replace("T", " ")
                if ts:
                    cat_label = cat_key.replace("_", " ").title()
                    timeline_entries.append(
                        (ts, f"{item['value']} ({cat_label})", item.get("source", ""))
                    )

        # Deduplicate and sort
        seen = set()
        unique = []
        for ts, text, src in sorted(timeline_entries, reverse=True):
            if ts not in seen:
                seen.add(ts)
                unique.append((ts, text, src))

        if unique:
            timeline_html = '<div class="timeline">'
            for ts, text, src in unique[:20]:
                src_badge = source_badge(src) if src else ""
                timeline_html += f"""
                <div class="timeline-item">
                  <div class="tl-date">{ts}</div>
                  <div class="tl-content">{text} {src_badge}</div>
                </div>
                """
            timeline_html += "</div>"
            st.markdown(timeline_html, unsafe_allow_html=True)
        else:
            st.markdown(
                empty_state_html(
                    "&#128338;",
                    "No Timeline Entries",
                    "Interactions will appear on the timeline as you chat with the assistant.",
                ),
                unsafe_allow_html=True,
            )
    else:
        st.markdown(
            empty_state_html(
                "&#128172;",
                "No Interactions Yet",
                "Start a conversation to build your interaction history.",
            ),
            unsafe_allow_html=True,
        )
