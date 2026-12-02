import streamlit as st
import os
import pandas as pd
# ── INITIALIZE ALL SESSION STATE FIRST ──────────────
def init_session_state():
    defaults = {
        "user":      None,
        "nav_page":  "landing",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

init_session_state()
from resume_parser import parse_resume
from nlp_extractor import extract_info
from multilingual import process_multilingual_resume
from embedding_engine import get_embedding, get_semantic_score
from faiss_engine import add_resume_to_faiss, get_faiss_count, init_faiss
from rag_engine import build_rag_context
from llm_engine import (generate_match_explanation, generate_interview_questions,
                         generate_candidate_summary, identify_skill_gaps,
                         generate_xai_explanation, rank_candidates_with_llm)
from ats_integration import export_to_ats_json, export_to_ats_csv, generate_ats_summary
from matcher import match_resume_to_job, combined_score
from database import (init_db, save_candidate, get_all_candidates,
                      search_candidates, delete_all_candidates,
                      get_candidates_by_domain)
from auth import login, register_candidate
from email_sender import send_interview_email, send_rejection_email
from ai_detector import detect_ai_resume

st.set_page_config(page_title="HireAI", page_icon="🎯",
                   layout="wide", initial_sidebar_state="expanded")
init_db()
init_faiss()

# ══════════════════════════════════════════════
# CSS
# ══════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');
html, body, .stApp,
.stApp *:not([data-testid="stIconMaterial"]):not([class*="material"]):not([class*="Material"]):not(code):not(pre) {
    font-family: 'Inter', sans-serif !important;
}

/* Icon fonts: Streamlit draws its icons from these */
[data-testid="stIconMaterial"],
[class*="material-symbols"],
[class*="material-icons"],
[data-testid="stExpanderToggleIcon"] span,
[data-testid="stFileUploaderDropzone"] button span[data-testid="stIconMaterial"] {
    font-family: 'Material Symbols Rounded', 'Material Symbols Outlined', 'Material Icons' !important;
    font-feature-settings: 'liga' !important;
}
#MainMenu, footer, header { visibility: hidden; }
.stApp { background: #F5F5F7; }
.main .block-container { padding: 28px 32px !important; max-width: 1280px !important; }

[data-testid="stSidebar"] {
    background: white !important;
    border-right: 1px solid #E5E5EA !important;
}
[data-testid="stSidebarContent"] { padding: 20px 14px !important; }

.stButton > button {
    border-radius: 10px !important; font-weight: 600 !important;
    transition: all 0.2s !important; border: none !important;
}
.stButton > button[kind="primary"] {
    background: #1D1D1F !important; color: white !important;
}
.stButton > button[kind="primary"]:hover {
    background: #3A3A3C !important; transform: translateY(-1px) !important;
}
.stButton > button[kind="secondary"] {
    background: white !important; color: #1D1D1F !important;
    border: 1.5px solid #E5E5EA !important;
}
.stButton > button[kind="secondary"]:hover {
    border-color: #1D1D1F !important;
}
.stTextInput input {
    border-radius: 10px !important; border: 1.5px solid #E5E5EA !important;
    background: white !important; padding: 10px 14px !important;
}
.stTextInput input:focus { border-color: #0071E3 !important; }
.stSelectbox > div > div {
    border-radius: 10px !important; border: 1.5px solid #E5E5EA !important;
    background: white !important;
}
.stMultiSelect > div > div {
    border-radius: 10px !important; border: 1.5px solid #E5E5EA !important;
}
.stTabs [data-baseweb="tab-list"] {
    background: #F2F2F7 !important; border-radius: 10px !important; padding: 4px !important;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px !important; font-weight: 500 !important; color: #6E6E73 !important;
}
.stTabs [aria-selected="true"] {
    background: white !important; color: #1D1D1F !important;
    box-shadow: 0 1px 4px rgba(0,0,0,0.1) !important;
}
.stSuccess { background: #F0FDF4 !important; border: 1px solid #BBF7D0 !important; border-radius: 10px !important; }
.stInfo    { background: #EFF6FF !important; border: 1px solid #BFDBFE !important; border-radius: 10px !important; }
.stWarning { background: #FFFBEB !important; border: 1px solid #FDE68A !important; border-radius: 10px !important; }
.stError   { background: #FFF1F2 !important; border: 1px solid #FECDD3 !important; border-radius: 10px !important; }
.streamlit-expanderHeader {
    background: white !important; border: 1px solid #E5E5EA !important;
    border-radius: 10px !important; font-weight: 600 !important;
}
[data-testid="stMetric"] {
    background: white !important; border-radius: 12px !important;
    border: 1px solid #E5E5EA !important; padding: 16px !important;
}
[data-testid="stMetricLabel"] { color: #6E6E73 !important; font-size: 12px !important; }
[data-testid="stMetricValue"] { color: #1D1D1F !important; font-weight: 800 !important; }

/* ── Custom Components ── */
.page-title {
    font-size: 24px; font-weight: 800; color: #1D1D1F;
    margin-bottom: 4px; letter-spacing: -0.5px;
}
.page-sub { font-size: 13px; color: #6E6E73; margin-bottom: 20px; }

.card {
    background: white; border-radius: 14px; padding: 22px 24px;
    border: 1px solid #E5E5EA; margin-bottom: 14px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.04);
}

.mstrip { display: flex; gap: 12px; margin-bottom: 20px; flex-wrap: wrap; }
.mc {
    flex: 1; min-width: 130px; background: white; border-radius: 12px;
    padding: 18px 20px; border: 1px solid #E5E5EA; border-top: 3px solid;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
}
.mc-val { font-size: 28px; font-weight: 800; color: #1D1D1F; line-height: 1; }
.mc-lbl { font-size: 11px; color: #6E6E73; margin-top: 6px; font-weight: 600;
    text-transform: uppercase; letter-spacing: 0.3px; }
.mc-blue   { border-top-color: #0071E3; }
.mc-green  { border-top-color: #30D158; }
.mc-amber  { border-top-color: #FF9F0A; }
.mc-red    { border-top-color: #FF3B30; }
.mc-purple { border-top-color: #BF5AF2; }

.cand-row {
    background: white; border-radius: 12px; padding: 16px 20px;
    border: 1px solid #E5E5EA; margin-bottom: 10px;
    border-left: 4px solid; box-shadow: 0 1px 3px rgba(0,0,0,0.04);
}
.cand-row.strong  { border-left-color: #30D158; }
.cand-row.average { border-left-color: #FF9F0A; }
.cand-row.low     { border-left-color: #FF3B30; }
.cand-name { font-size: 15px; font-weight: 700; color: #1D1D1F; }
.cand-info { font-size: 12px; color: #6E6E73; margin-top: 3px; }

.sb {
    display: inline-flex; flex-direction: column;
    align-items: center; justify-content: center;
    width: 64px; height: 64px; border-radius: 50%;
    font-weight: 800; border: 3px solid; flex-shrink: 0;
}
.sb-green { background: #F0FDF4; border-color: #30D158; color: #166534; }
.sb-amber { background: #FFFBEB; border-color: #FF9F0A; color: #92400E; }
.sb-red   { background: #FFF1F2; border-color: #FF3B30; color: #9F1239; }
.sb-val   { font-size: 14px; line-height: 1.2; }
.sb-lbl   { font-size: 9px; text-transform: uppercase; }

.chip {
    display: inline-block; padding: 3px 10px;
    border-radius: 50px; font-size: 11px; font-weight: 600; margin: 2px;
}
.chip-blue   { background: #EFF6FF; color: #1E40AF; border: 1px solid #BFDBFE; }
.chip-green  { background: #F0FDF4; color: #166534; border: 1px solid #BBF7D0; }
.chip-red    { background: #FFF1F2; color: #9F1239; border: 1px solid #FECDD3; }
.chip-gray   { background: #F2F2F7; color: #6E6E73; border: 1px solid #E5E5EA; }
.chip-purple { background: #FAF5FF; color: #6B21A8; border: 1px solid #E9D5FF; }

.podium {
    border-radius: 16px; padding: 22px 14px;
    text-align: center; color: white; margin-bottom: 14px;
}
.p-gold   { background: linear-gradient(145deg,#B8860B,#DAA520,#FFD700); }
.p-silver { background: linear-gradient(145deg,#5A5A5A,#9E9E9E,#C0C0C0); }
.p-bronze { background: linear-gradient(145deg,#7C4A1E,#B8622A,#CD853F); }
.p-medal  { font-size: 36px; }
.p-name   { font-size: 14px; font-weight: 800; margin: 6px 0 3px; }
.p-score  { font-size: 38px; font-weight: 900; line-height: 1; }
.p-sub    { font-size: 11px; opacity: 0.85; margin-top: 3px; }

.prog-track { background: #E5E5EA; border-radius: 50px; height: 8px; overflow: hidden; margin-top: 6px; }
.prog-fill  { height: 100%; border-radius: 50px; background: linear-gradient(90deg,#0071E3,#5E8FFF); }

.sec-hdr {
    font-size: 16px; font-weight: 700; color: #1D1D1F;
    margin: 22px 0 12px; padding-bottom: 8px; border-bottom: 1px solid #E5E5EA;
}
.divider { height: 1px; background: #E5E5EA; margin: 14px 0; }
.empty-box {
    background: white; border-radius: 14px; padding: 48px 32px;
    text-align: center; border: 1px solid #E5E5EA;
}

.upload-zone {
    background: #F9F9F9; border: 2px dashed #C7C7CC;
    border-radius: 14px; padding: 32px; text-align: center;
    margin: 12px 0; transition: all 0.2s;
}

.step-badge {
    display: inline-flex; align-items: center; justify-content: center;
    width: 28px; height: 28px; border-radius: 50%;
    background: #1D1D1F; color: white; font-size: 12px;
    font-weight: 800; margin-right: 8px; flex-shrink: 0;
}
.step-row {
    display: flex; align-items: center;
    background: white; border: 1px solid #E5E5EA;
    border-radius: 10px; padding: 12px 16px; margin-bottom: 8px;
    font-size: 13px; font-weight: 600; color: #1D1D1F;
}
.step-active {
    background: #EFF6FF; border-color: #BFDBFE; color: #1E40AF;
}
.step-done {
    background: #F0FDF4; border-color: #BBF7D0; color: #166534;
}

.action-card {
    background: white; border: 1.5px solid #E5E5EA;
    border-radius: 14px; padding: 22px 18px;
    text-align: center; transition: all 0.2s; height: 100%;
}
.action-card:hover {
    border-color: #1D1D1F; box-shadow: 0 4px 16px rgba(0,0,0,0.08);
}
.action-icon { font-size: 30px; margin-bottom: 10px; }
.action-title { font-size: 14px; font-weight: 700; color: #1D1D1F; margin-bottom: 4px; }
.action-sub { font-size: 11px; color: #8E8E93; }

.sidebar-logo { font-size: 20px; font-weight: 900; color: #1D1D1F; }
.sidebar-user {
    background: #F2F2F7; border-radius: 10px;
    padding: 12px 14px; margin: 10px 0 16px;
}

/* ── Modern HireAI template overrides ── */
.hero {
    position: relative;
    overflow: hidden;
    padding: 54px 48px 44px;
    margin: 4px 0 26px;
    border-radius: 26px;
    background:
        radial-gradient(circle at 85% 15%, rgba(99,102,241,.28), transparent 32%),
        radial-gradient(circle at 10% 90%, rgba(14,165,233,.22), transparent 34%),
        linear-gradient(135deg, #0F172A 0%, #111827 52%, #1E1B4B 100%);
    color: white;
    box-shadow: 0 18px 50px rgba(15,23,42,.18);
}
.hero-badge {
    display:inline-block;
    padding:7px 12px;
    border:1px solid rgba(255,255,255,.18);
    border-radius:999px;
    background:rgba(255,255,255,.08);
    color:#C7D2FE;
    font-size:10px;
    font-weight:800;
    letter-spacing:1.2px;
}
.hero h1 {
    margin:16px 0 4px;
    font-size:52px;
    line-height:1;
    font-weight:900;
    letter-spacing:-2px;
}
.hero p {
    max-width:720px;
    margin:12px 0 20px;
    color:#CBD5E1;
    font-size:16px;
    line-height:1.65;
}
.hero-mini {
    display:flex;
    gap:8px;
    flex-wrap:wrap;
}
.hero-mini span {
    padding:7px 11px;
    border-radius:999px;
    background:rgba(255,255,255,.08);
    border:1px solid rgba(255,255,255,.10);
    color:#E2E8F0;
    font-size:11px;
    font-weight:600;
}
.top-nav-shell {
    display:flex;
    align-items:baseline;
    gap:10px;
    margin-bottom:10px;
}
.top-nav-brand {
    font-size:20px;
    font-weight:900;
    letter-spacing:-.5px;
    color:#111827;
}
.top-nav-caption {
    font-size:11px;
    color:#94A3B8;
    font-weight:600;
}
.top-nav-divider {
    height:1px;
    background:linear-gradient(90deg,#E2E8F0,transparent);
    margin:6px 0 22px;
}
[data-testid="stSidebar"] {
    box-shadow: 8px 0 30px rgba(15,23,42,.04);
}
[data-testid="stSidebar"] .stRadio label {
    font-weight:600 !important;
}
.stButton > button {
    min-height:42px !important;
    border-radius:12px !important;
    font-size:13px !important;
}

</style>
""", unsafe_allow_html=True)

# ── Session State ──────────────────────────────
for k, v in [
    ("user",             None),
    ("nav_page",         "landing"),
    ("hr_page",          "📊 Dashboard"),
    ("cand_page",        "🏠 Dashboard"),
    ("hr_navigation",    "📊 Dashboard"),
    ("cand_navigation",  "🏠 Dashboard"),
    ("hr_history",       []),
    ("cand_history",     []),
    ("hr_last_page",     "📊 Dashboard"),
    ("cand_last_page",   "🏠 Dashboard"),
    ("hr_nav_target",    None),
    ("cand_nav_target",  None),
]:

    if k not in st.session_state:
        st.session_state[k] = v

# ── Constants ──────────────────────────────────
DOMAIN_JD = {
    "Data Science":             "Strong skills in Python, machine learning, deep learning, pandas, numpy, scikit-learn, TensorFlow, SQL. Experience in data analysis, model building, deployment.",
    "Web Development":          "Proficient in HTML, CSS, JavaScript, React, NodeJS, REST APIs. MySQL or MongoDB experience. Git, Docker, AWS preferred.",
    "Data Analyst":             "Expertise in SQL, Excel, Python, data visualization. Data cleaning, reporting, business intelligence. Tableau or Power BI is a plus.",
    "Machine Learning Engineer":"Experience in Python, TensorFlow, PyTorch, scikit-learn, deep learning. MLOps, Docker, Kubernetes, cloud platforms.",
    "Backend Developer":        "Skilled in Python, Django, FastAPI, Flask, PostgreSQL, MongoDB, REST APIs. Docker, Git, Linux, AWS required.",
    "DevOps Engineer":          "Expertise in Docker, Kubernetes, AWS, Azure, Linux, Git, CI/CD pipelines. Infrastructure as code required.",
}

ALL_SKILLS = [
    "Python","Java","Javascript","C++","C#","SQL","HTML","CSS","React","Nodejs",
    "Django","Flask","Fastapi","Machine Learning","Deep Learning","Data Science",
    "Tensorflow","Pytorch","Keras","Pandas","Numpy","Scikit-Learn","Mongodb",
    "Postgresql","Mysql","Docker","Kubernetes","Aws","Azure","Git","Linux","Excel",
    "Communication","Teamwork","Leadership","Problem Solving"
]

# ── Helpers ────────────────────────────────────
def score_meta(s):
    if s >= 75: return "strong",  "🔥 Strong Match",  "#166534", "sb-green"
    if s >= 50: return "average", "👍 Average Match", "#92400E", "sb-amber"
    return           "low",    "⚠️ Low Match",    "#9F1239", "sb-red"

def chips(items, cls="chip-blue"):
    if not items:
        return "<span class='chip chip-gray'>None</span>"
    if isinstance(items, str):
        items = [i.strip() for i in items.split(",") if i.strip()]
    return " ".join(f"<span class='chip {cls}'>{i}</span>" for i in list(items)[:8])

def pbar(val):
    return f"<div class='prog-track'><div class='prog-fill' style='width:{min(int(val),100)}%;'></div></div>"

def fix_name(name, email):
    """Fix 'Not Found', 'RAG', or empty names using email"""
    bad = ["not found","rag","","n/a","none","unknown"]
    if not name or str(name).strip().lower() in bad:
        return email.split("@")[0].replace("."," ").replace("_"," ").title()
    return str(name).strip()

def get_mine(email):
    all_c = get_all_candidates()
    return [r for r in all_c if r[2] == email] if all_c else []

def _push_history(portal, current_page):
    """Add the current page to the portal's in-app navigation history."""
    key = f"{portal}_history"
    history = st.session_state.setdefault(key, [])
    if not history or history[-1] != current_page:
        history.append(current_page)


def _record_radio_navigation(portal):
    """Record a sidebar-radio navigation change."""
    nav_key = f"{portal}_navigation"
    last_key = f"{portal}_last_page"
    current = st.session_state.get(nav_key)
    previous = st.session_state.get(last_key)
    if current and previous and current != previous:
        _push_history(portal, previous)
        st.session_state[last_key] = current
        st.session_state[f"{portal}_page"] = current


def navigate_portal(portal, page):
    """Navigate to a portal page and preserve Back history."""
    page_key = f"{portal}_page"
    nav_key = f"{portal}_navigation"
    last_key = f"{portal}_last_page"

    current = st.session_state.get(page_key)
    if current and current != page:
        _push_history(portal, current)

    st.session_state[nav_key] = page
    st.session_state[page_key] = page
    st.session_state[last_key] = page
    st.rerun()



def go_back(portal, home_page):
    """Return to the previous in-app page safely."""
    history_key = f"{portal}_history"
    nav_key = f"{portal}_navigation"
    page_key = f"{portal}_page"
    last_key = f"{portal}_last_page"

    history = st.session_state.get(history_key, [])

    if history:
        previous = history.pop()
    else:
        previous = home_page

    st.session_state[history_key] = history
    st.session_state[nav_key] = previous
    st.session_state[page_key] = previous
    st.session_state[last_key] = previous



def exit_portal():
    """Leave the portal safely and return to the HireAI landing page."""
    st.session_state.user = None
    st.session_state.nav_page = "landing"
    st.session_state.hr_history = []
    st.session_state.cand_history = []
    st.session_state.hr_nav_target = None
    st.session_state.cand_nav_target = None
    st.rerun()


def render_portal_nav(portal, current_page, home_page):
    """Modern page-level navigation shown on every portal screen."""
    history = st.session_state.get(f"{portal}_history", [])

    st.markdown("""
    <div class="top-nav-shell">
        <div class="top-nav-brand">🎯 HireAI</div>
        <div class="top-nav-caption">AI Recruitment Intelligence</div>
    </div>
    """, unsafe_allow_html=True)

    b1, b2, b3, spacer = st.columns([1.1, 1.1, 1.2, 4.6])

   
    with b1:
        st.button(
        "← Back",
        key=f"{portal}_top_back",
        use_container_width=True,
        disabled=(current_page == home_page and not history),
        on_click=go_back,
        args=(portal, home_page)
    )

    with b2:
        if st.button(
            "⌂ Dashboard",
            key=f"{portal}_top_home",
            use_container_width=True,
            disabled=(current_page == home_page)
        ):
            navigate_portal(portal, home_page)

    with b3:
        if st.button(
            "🚪 Exit Portal",
            key=f"{portal}_top_exit",
            use_container_width=True
        ):
            exit_portal()

    st.markdown("<div class='top-nav-divider'></div>", unsafe_allow_html=True)


def go(page_key, value):
    """Compatibility wrapper for existing quick-action buttons."""
    if page_key == "hr_page":
        navigate_portal("hr", value)
    elif page_key == "cand_page":
        navigate_portal("cand", value)
    else:
        st.session_state[page_key] = value
        st.rerun()

# ══════════════════════════════════════════════
# LANDING PAGE
# ══════════════════════════════════════════════
def show_landing():
    st.markdown("""
    <section class="hero">
        <div class="hero-badge">✦ AI-POWERED RECRUITMENT</div>
        <h1>HireAI</h1>
        <p>Screen resumes faster. Understand candidates better. Make smarter hiring decisions.</p>
        <div class="hero-mini">
            <span>🧠 Semantic AI</span>
            <span>📚 RAG</span>
            <span>🤖 Gemini</span>
            <span>🔎 FAISS</span>
            <span>📊 Smart Ranking</span>
        </div>
    </section>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("🏢  HR Manager Portal  →", use_container_width=True, type="primary", key="landing_hr"):
            st.session_state.nav_page = "login"; st.rerun()
    with c2:
        if st.button("👤  Candidate Portal  →", use_container_width=True, type="primary", key="landing_candidate"):
            st.session_state.nav_page = "login"; st.rerun()
    with c3:
        if st.button("🔐  Sign In  →", use_container_width=True, key="landing_signin"):
            st.session_state.nav_page = "login"; st.rerun()
    cols = st.columns(5)
    # ══════════════════════════════════════════════
# LOGIN PAGE
# ══════════════════════════════════════════════
def show_login():
    if st.button("← Back to Home", key="login_back_home"):
        st.session_state.nav_page = "landing"; st.rerun()

    st.markdown("""
    <div style='text-align:center; padding:24px 0 16px;'>
        <div style='font-size:40px;'>🎯</div>
        <div style='font-size:26px; font-weight:900; color:#1D1D1F; margin-top:8px;'>Welcome to HireAI</div>
        <div style='font-size:13px; color:#8E8E93; margin-top:4px;'>Sign in to access your portal</div>
    </div>
    """, unsafe_allow_html=True)

    _, c, _ = st.columns([1, 1.2, 1])
    with c:
        tab1, tab2 = st.tabs(["  🔐  Sign In  ", "  📝  Register  "])

        with tab1:
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            email = st.text_input("Email Address", placeholder="you@company.com", key="li_em")
            pwd   = st.text_input("Password", type="password", placeholder="••••••••", key="li_pw")
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("Sign In →", use_container_width=True, type="primary"):
                if email and pwd:
                    user = login(email, pwd)
                    if user:
                        st.session_state.user     = user
                        st.session_state.nav_page = "app"
                        st.session_state.hr_page  = "📊 Dashboard"
                        st.session_state.cand_page= "🏠 Dashboard"
                        st.session_state.hr_navigation = "📊 Dashboard"
                        st.session_state.cand_navigation = "🏠 Dashboard"
                        st.session_state.hr_history = []
                        st.session_state.cand_history = []
                        st.session_state.hr_last_page = "📊 Dashboard"
                        st.session_state.cand_last_page = "🏠 Dashboard"
                        st.rerun()
                    else:
                        st.error("Invalid email or password.")
                else:
                    st.warning("Please enter email and password.")
            st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
            st.markdown("""
            <div style='background:#F9F9F9; border-radius:10px; padding:14px;
            font-size:12px; color:#6E6E73; border:1px solid #E5E5EA;'>
                <b style='color:#1D1D1F;'>Demo Accounts</b><br><br>
                🏢 <b>HR:</b> hr@company.com / hr123<br>
                👤 <b>Candidate:</b> candidate1@gmail.com / cand123
            </div>
            """, unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with tab2:
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            name  = st.text_input("Full Name", placeholder="John Smith", key="rg_nm")
            email = st.text_input("Email", placeholder="john@gmail.com", key="rg_em")
            pwd   = st.text_input("Password", type="password", placeholder="Min. 6 chars", key="rg_pw")
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("Create Account →", use_container_width=True, type="primary"):
                if name and email and pwd:
                    ok, msg = register_candidate(email, pwd)
                    st.success("Account created! Please sign in.") if ok else st.error(msg)
                else:
                    st.warning("Please fill all fields.")
            st.markdown("</div>", unsafe_allow_html=True)

# ══════════════════════════════════════════════
# CANDIDATE PORTAL
# ══════════════════════════════════════════════


def render_candidate_ai_analysis(email, mine):
    st.markdown("<div class='page-title'>🤖 AI Resume Analysis</div>", unsafe_allow_html=True)
    st.markdown("<div class='page-sub'>Upload your resume — AI screens it through 10 stages automatically.</div>", unsafe_allow_html=True)

    # Show Pipeline Steps
    st.markdown("""
    <div style='background:white; border:1px solid #E5E5EA; border-radius:14px;
    padding:18px 22px; margin-bottom:20px;'>
        <div style='font-size:13px; font-weight:700; color:#1D1D1F; margin-bottom:12px;'>
            🔄 What happens when you submit:
        </div>
        <div style='display:grid; grid-template-columns:1fr 1fr; gap:8px;'>
            <div class='step-row'><span class='step-badge'>1</span> Save Resume File</div>
            <div class='step-row'><span class='step-badge'>2</span> Extract Resume Text</div>
            <div class='step-row'><span class='step-badge'>3</span> Detect Language (Tamil/Hindi/English)</div>
            <div class='step-row'><span class='step-badge'>4</span> NLP Processing with spaCy</div>
            <div class='step-row'><span class='step-badge'>5</span> Extract Skills / Education / Projects</div>
            <div class='step-row'><span class='step-badge'>6</span> BERT Semantic Embeddings</div>
            <div class='step-row'><span class='step-badge'>7</span> Compare with Job Description</div>
            <div class='step-row'><span class='step-badge'>8</span> Calculate AI Match Score</div>
            <div class='step-row'><span class='step-badge'>9</span> LLM Analysis + XAI Explanation</div>
            <div class='step-row'><span class='step-badge'>10</span> Store Result → Display in HR Dashboard</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Upload Form
    _, col, _ = st.columns([1, 2, 1])
    with col:
        st.markdown("<div class='card'>", unsafe_allow_html=True)

        st.markdown("""
        <div style='display:flex; align-items:center; gap:8px; margin-bottom:16px;'>
            <span style='background:#1D1D1F; color:white; width:24px; height:24px;
            border-radius:50%; display:inline-flex; align-items:center;
            justify-content:center; font-size:12px; font-weight:800;'>1</span>
            <span style='font-size:14px; font-weight:700; color:#1D1D1F;'>Select Job Domain</span>
        </div>
        """, unsafe_allow_html=True)
        domain = st.selectbox("Domain", list(DOMAIN_JD.keys()), label_visibility="collapsed")

        st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

        st.markdown("""
        <div style='display:flex; align-items:center; gap:8px; margin-bottom:16px;'>
            <span style='background:#1D1D1F; color:white; width:24px; height:24px;
            border-radius:50%; display:inline-flex; align-items:center;
            justify-content:center; font-size:12px; font-weight:800;'>2</span>
            <span style='font-size:14px; font-weight:700; color:#1D1D1F;'>Upload Resume</span>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div style='background:#F9F9F9; border:2px dashed #C7C7CC;
        border-radius:14px; padding:20px; text-align:center; margin-bottom:12px;'>
            <div style='font-size:32px; margin-bottom:6px;'>📄</div>
            <div style='font-size:14px; font-weight:600; color:#1D1D1F;'>
                Click below to upload your resume
            </div>
            <div style='font-size:12px; color:#8E8E93; margin-top:4px;'>
                PDF or DOCX &nbsp;·&nbsp;
                <span style='color:#6B21A8;'>🌍 Tamil</span> &nbsp;·&nbsp;
                <span style='color:#6B21A8;'>🌍 Hindi</span> &nbsp;·&nbsp;
                English supported
            </div>
        </div>
        """, unsafe_allow_html=True)

        uploaded = st.file_uploader(
            "📎 Choose your Resume File (PDF or DOCX)",
            type=["pdf", "docx"]
        )

        if uploaded:
            st.success(f"✅ **{uploaded.name}** ready to submit")

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("""
        <div style='display:flex; align-items:center; gap:8px; margin-bottom:12px;'>
            <span style='background:#1D1D1F; color:white; width:24px; height:24px;
            border-radius:50%; display:inline-flex; align-items:center;
            justify-content:center; font-size:12px; font-weight:800;'>3</span>
            <span style='font-size:14px; font-weight:700; color:#1D1D1F;'>Submit Application</span>
        </div>
        """, unsafe_allow_html=True)

        submit = st.button("🚀  Analyse & Submit Application",
                           use_container_width=True, type="primary")
        st.markdown("</div>", unsafe_allow_html=True)

    # ── PIPELINE EXECUTION ──────────────────
    if submit and uploaded:
        os.makedirs("uploads", exist_ok=True)
        path = os.path.join("uploads", uploaded.name)
        with open(path, "wb") as f:
            f.write(uploaded.getbuffer())

        # Progress bar
        prog = st.progress(0)

        # Step 1 — Parse
        prog.progress(10, "📄 Step 1: Extracting resume text...")
        raw = parse_resume(path)

        # Step 2 — Language
        prog.progress(20, "🌍 Step 2: Detecting language...")
        lr          = process_multilingual_resume(raw)
        english     = lr["english_text"]
        lang_nm     = lr["detected_lang"]
        translated  = lr["was_translated"]

        # Step 3 — NLP
        prog.progress(35, "🧠 Step 3: NLP extraction with spaCy...")
        info = extract_info(english)

        # Step 4 — Embeddings
        prog.progress(50, "🔢 Step 4: Generating BERT embeddings...")
        emb       = get_embedding(english)
        bert      = get_semantic_score(english, DOMAIN_JD[domain])

        # Step 5 — Scores
        prog.progress(62, "📊 Step 5: Computing AI match score...")
        tfidf     = match_resume_to_job(english, DOMAIN_JD[domain])
        skills    = info.get("skills", [])
        req       = ALL_SKILLS[:15]
        matched   = [s for s in req if s.lower() in [sk.lower() for sk in skills]]
        skill_pct = round((len(matched) / max(len(req), 1)) * 100, 1)
        final     = combined_score(tfidf, bert, skill_pct)

        # Step 6 — RAG
        prog.progress(72, "📚 Step 6: Building RAG context...")
        rag_ctx = build_rag_context(DOMAIN_JD[domain], info, english)

        # Step 7 — LLM
        prog.progress(82, "🤖 Step 7: Asking Gemini LLM...")
        summary        = generate_candidate_summary(rag_ctx)
        gap_text, gaps = identify_skill_gaps(rag_ctx, req, skills)

        # Step 8 — AI Detection
        prog.progress(91, "🕵️ Step 8: Checking resume authenticity...")
        detection = detect_ai_resume(english)

        # Step 9 — Save
        prog.progress(96, "💾 Step 9: Storing result in database...")
        cand_name = fix_name(info.get("name",""), email)
        add_resume_to_faiss(
            hash(uploaded.name + email), cand_name, email, emb, domain)
        save_candidate(
            name=cand_name, email=email,
            phone=info.get("phone", "N/A"),
            skills=skills,
            education=info.get("education", []),
            score=final, job_domain=domain,
            filename=uploaded.name)

        prog.progress(100, "✅ Step 10: Done! Displaying results...")

        # ── RESULTS ────────────────────────────────
        cls, label, color, sb = score_meta(final)

        st.markdown("---")
        st.markdown("### 📊 Your Application Analysis Results")

        if translated:
            st.markdown(
                f"<span class='chip chip-purple'>🌍 Detected: {lang_nm} → Translated to English</span><br>",
                unsafe_allow_html=True)

        # Score card
        r1, r2 = st.columns([1, 2])
        with r1:
            st.markdown(f"""
            <div style='text-align:center;'>
                <div class='sb {sb}' style='width:90px; height:90px; margin:0 auto 12px;'>
                    <div class='sb-val' style='font-size:20px;'>{final}%</div>
                    <div class='sb-lbl'>Match</div>
                </div>
                <div style='font-weight:700; color:{color}; font-size:15px;'>{label}</div>
                <div style='font-size:12px; color:#8E8E93; margin-top:4px;'>{domain}</div>
            </div>
            """, unsafe_allow_html=True)

        with r2:
            st.write(f"**👤 Name:** {cand_name}")
            st.write(f"**📧 Email:** {email}")
            st.write(f"**📱 Phone:** {info.get('phone', 'N/A')}")
            s1, s2, s3 = st.columns(3)
            s1.metric("TF-IDF",      f"{tfidf}%")
            s2.metric("BERT Semantic",f"{bert}%")
            s3.metric("Skill Match", f"{skill_pct}%")
            st.markdown(f"""
            <div style='margin-top:8px;'>
                <div style='font-size:11px; color:#8E8E93; margin-bottom:4px;'>
                    Hybrid Score = TF-IDF(20%) + BERT(50%) + Skills(30%)
                </div>
                {pbar(final)}
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

        # AI Detection Badge
        det_c = detection["color"]
        st.markdown(f"""
        <div style='background:#F9F9F9; border:2px solid {det_c};
        border-radius:14px; padding:16px 20px; display:flex;
        align-items:center; gap:16px; margin-bottom:16px;'>
            <div style='text-align:center; min-width:90px;'>
                <div style='font-size:26px; font-weight:900; color:{det_c};'>
                    {detection["ai_probability"]}
                </div>
                <div style='font-size:11px; font-weight:700; color:{det_c};'>
                    {detection["verdict"]}
                </div>
                <div style='font-size:10px; color:#8E8E93;'>AI Probability</div>
            </div>
            <div>
                <div style='font-size:13px; font-weight:700; color:#1D1D1F; margin-bottom:4px;'>
                    🕵️ Resume Authenticity Check
                </div>
                <div style='font-size:12px; color:#6E6E73;'>{detection["message"]}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        if detection.get("buzzwords_found"):
            st.markdown("**AI Buzzwords Found:**")
            st.markdown(chips(detection["buzzwords_found"][:8], "chip-red"),
                        unsafe_allow_html=True)

        # Skills + Info
        a, b = st.columns(2)
        with a:
            st.markdown("**💡 Skills Detected**")
            st.markdown(chips(skills, "chip-blue"), unsafe_allow_html=True)
            st.markdown("**🎓 Education**")
            for e in info.get("education", ["Not detected"])[:3]:
                st.write(f"• {e}")
        with b:
            st.markdown("**🛠️ Projects**")
            for p in info.get("projects", ["Not detected"])[:2]:
                st.write(f"• {p}")
            st.markdown("**📜 Certifications**")
            for c in info.get("certifications", ["Not detected"])[:2]:
                st.write(f"• {c}")

        # ── GEMINI / LLM INSIGHTS ─────────────────────
        with st.expander("🤖 AI Candidate Summary (Gemini LLM)"):
            st.markdown(summary)

        with st.expander("💡 AI Match Explanation (Gemini)"):
            with st.spinner("Generating Gemini match explanation..."):
                st.markdown(generate_match_explanation(rag_ctx, final, matched))

        with st.expander("📈 Skill Gap Analysis & Learning Roadmap (Gemini)"):
            st.markdown(gap_text)

        with st.expander("🎤 AI Interview Questions (Gemini)"):
            with st.spinner("Generating personalised interview questions..."):
                st.markdown(generate_interview_questions(rag_ctx, gaps))

        with st.expander("🔎 Explainable AI / XAI Analysis (Gemini)"):
            with st.spinner("Generating XAI explanation..."):
                ranking_position = 1 + sum(1 for r in mine if len(r) > 6 and r[6] > final)
                st.markdown(generate_xai_explanation(rag_ctx, final, matched, gaps, ranking_position))

        # Final verdict
        if   final >= 75:
            st.success("🔥 Excellent match! You are highly likely to be shortlisted by HR!")
        elif final >= 50:
            st.info("👍 Good match! Improve a few skills to boost your score.")
        else:
            st.warning("⚠️ Partial match. Check the Skill Gap section for a personalised roadmap.")

        st.markdown("""
        <div style='background:#F0FDF4; border:1px solid #BBF7D0; border-radius:12px;
        padding:14px 18px; margin-top:12px;'>
            <b style='color:#166534;'>✅ Your application has been submitted!</b>
            <div style='font-size:12px; color:#166534; margin-top:4px;'>
                HR will review your profile in the screening dashboard. Check My Results for updates.
            </div>
        </div>
        """, unsafe_allow_html=True)

    elif submit and not uploaded:
        st.error("⚠️ Please upload your resume before submitting.")


def show_candidate_portal():
    email = st.session_state.user['email']
    mine  = get_mine(email)

    with st.sidebar:
        st.markdown("<div class='sidebar-logo'>🎯 HireAI</div>", unsafe_allow_html=True)
        st.caption("Candidate Portal")
        st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
        st.markdown(f"""
        <div class='sidebar-user'>
            <div style='font-size:10px; color:#8E8E93; text-transform:uppercase;
            letter-spacing:0.3px;'>Signed in as</div>
            <div style='font-size:12px; font-weight:700; color:#1D1D1F;
            word-break:break-all; margin-top:3px;'>{email}</div>
            <div style='background:#1D1D1F; color:white; display:inline-block;
            padding:2px 10px; border-radius:50px; font-size:9px;
            font-weight:700; margin-top:6px;'>CANDIDATE</div>
        </div>
        """, unsafe_allow_html=True)

        # ── SIDEBAR NAVIGATION ──
        cand_nav_options = [
            "🏠 Dashboard",
            "📁 My Resumes",
            "📊 My Results",
            "💼 Job Applications",
            "🎯 Skill Gap & Recommendations",
            "⚙️ My Profile",
        ]

        pending = st.session_state.get("cand_nav_target")
        if pending in cand_nav_options:
            current = st.session_state.get("cand_page", "🏠 Dashboard")
            if current != pending:
                _push_history("cand", current)
            st.session_state["cand_navigation"] = pending
            st.session_state["cand_page"] = pending
            st.session_state["cand_last_page"] = pending
            st.session_state["cand_nav_target"] = None

        page = st.radio(
            "Navigation",
            cand_nav_options,
            key="cand_navigation",
            on_change=_record_radio_navigation,
            args=("cand",),
            label_visibility="collapsed"
        )
        st.session_state["cand_page"] = page

    render_portal_nav("cand", page, "🏠 Dashboard")

    # ════════════════════════════════
    # 🏠 DASHBOARD
    # ════════════════════════════════
    if page == "🏠 Dashboard":
        st.markdown("<div class='page-title'>🏠 Candidate Dashboard</div>", unsafe_allow_html=True)
        st.markdown("<div class='page-sub'>Welcome back! Here's your recruitment overview.</div>", unsafe_allow_html=True)

        total   = len(mine)
        best    = max([r[6] for r in mine], default=0)
        domains = len(set([r[7] for r in mine]))

        st.markdown(f"""
        <div class='mstrip'>
            <div class='mc mc-blue'>
                <div class='mc-val'>{total}</div>
                <div class='mc-lbl'>Resumes Submitted</div>
            </div>
            <div class='mc mc-green'>
                <div class='mc-val'>{best:.1f}%</div>
                <div class='mc-lbl'>Best Score</div>
            </div>
            <div class='mc mc-amber'>
                <div class='mc-val'>{domains}</div>
                <div class='mc-lbl'>Domains Applied</div>
            </div>
            <div class='mc mc-purple'>
                <div class='mc-val'>{'Active' if total > 0 else 'New'}</div>
                <div class='mc-lbl'>Status</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<div class='sec-hdr'>🤖 AI Resume Analysis & Gemini Insights</div>", unsafe_allow_html=True)
        st.markdown("<div class='page-sub'>Upload your resume here to run the complete AI pipeline and view Gemini-powered insights. No separate Resume Screening page is required.</div>", unsafe_allow_html=True)
        render_candidate_ai_analysis(email, mine)

        if total > 0:
            st.markdown("<div class='sec-hdr'>📋 Recent Applications</div>", unsafe_allow_html=True)
            for r in sorted(mine, key=lambda x: x[9], reverse=True)[:3]:
                cls, label, color, sb = score_meta(r[6])
                disp_name = fix_name(r[1], r[2])
                st.markdown(f"""
                <div class='cand-row {cls}'>
                    <div style='display:flex; justify-content:space-between; align-items:center;'>
                        <div>
                            <div class='cand-name'>💼 {r[7]}</div>
                            <div class='cand-info'>📄 {r[8]} &nbsp;·&nbsp; 🕐 {str(r[9])[:10]}</div>
                            <div style='margin-top:6px;'>
                                <span style='color:{color}; font-weight:700; font-size:13px;'>{label}</span>
                            </div>
                        </div>
                        <div class='sb {sb}'>
                            <div class='sb-val'>{r[6]}%</div>
                            <div class='sb-lbl'>Score</div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("<div class='sec-hdr'>💡 Quick Tips</div>", unsafe_allow_html=True)
        t1, t2, t3 = st.columns(3)
        for col, icon, title, desc in [
            (t1, "🎯", "Improve Score",    "Check Skill Gap section to see missing skills"),
            (t2, "📄", "Update Resume",    "Add latest projects and certifications"),
            (t3, "💼", "Apply More Roles", "Try different domains to find your best match"),
        ]:
            with col:
                st.markdown(f"""
                <div class='card' style='text-align:center;'>
                    <div style='font-size:24px; margin-bottom:8px;'>{icon}</div>
                    <div style='font-size:13px; font-weight:700; color:#1D1D1F; margin-bottom:4px;'>{title}</div>
                    <div style='font-size:11px; color:#8E8E93; line-height:1.5;'>{desc}</div>
                </div>
                """, unsafe_allow_html=True)

    # ════════════════════════════════
    # 📁 MY RESUMES
    # ════════════════════════════════
    elif page == "📁 My Resumes":
        st.markdown("<div class='page-title'>📁 My Resumes</div>", unsafe_allow_html=True)
        st.markdown("<div class='page-sub'>All resumes you have submitted through HireAI.</div>", unsafe_allow_html=True)

        if mine:
            st.success(f"You have submitted **{len(mine)}** resume(s)")
            for r in sorted(mine, key=lambda x: x[9], reverse=True):
                cls, label, color, sb = score_meta(r[6])
                st.markdown(f"""
                <div class='cand-row {cls}'>
                    <div style='display:flex; justify-content:space-between;
                    align-items:center; flex-wrap:wrap; gap:10px;'>
                        <div>
                            <div class='cand-name'>📄 {r[8]}</div>
                            <div class='cand-info'>💼 {r[7]} &nbsp;·&nbsp; 🕐 {str(r[9])[:16]}</div>
                            <div style='margin-top:6px;'>
                                <span class='chip chip-blue'>{r[7]}</span>
                                <span style='color:{color}; font-size:12px;
                                font-weight:700; margin-left:6px;'>{label}</span>
                            </div>
                            <div style='margin-top:4px;'>
                                {chips(r[4].split(",")[:4], "chip-blue")}
                            </div>
                        </div>
                        <div class='sb {sb}'>
                            <div class='sb-val'>{r[6]}%</div>
                            <div class='sb-lbl'>Score</div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class='empty-box'>
                <div style='font-size:44px;'>📁</div>
                <div style='font-size:18px; font-weight:700; color:#1D1D1F; margin-top:12px;'>
                    No Resumes Yet
                </div>
                <div style='font-size:13px; color:#8E8E93; margin-top:6px;'>
                    Use the AI Resume Analysis section on the Dashboard to upload your first resume.
                </div>
            </div>
            """, unsafe_allow_html=True)

    # ════════════════════════════════
    # 📊 MY RESULTS
    # ════════════════════════════════
    elif page == "📊 My Results":
        st.markdown("<div class='page-title'>📊 My Results</div>", unsafe_allow_html=True)
        st.markdown("<div class='page-sub'>Your AI match scores across all submissions.</div>", unsafe_allow_html=True)

        if mine:
            best_r = max(mine, key=lambda x: x[6])
            avg_sc = round(sum(r[6] for r in mine) / len(mine), 1)
            st.markdown(f"""
            <div class='mstrip'>
                <div class='mc mc-blue'><div class='mc-val'>{len(mine)}</div><div class='mc-lbl'>Total Submissions</div></div>
                <div class='mc mc-green'><div class='mc-val'>{best_r[6]}%</div><div class='mc-lbl'>Best Score</div></div>
                <div class='mc mc-amber'><div class='mc-val'>{avg_sc}%</div><div class='mc-lbl'>Average Score</div></div>
                <div class='mc mc-purple'><div class='mc-val'>{best_r[7][:12]}</div><div class='mc-lbl'>Best Domain</div></div>
            </div>
            """, unsafe_allow_html=True)

            for r in sorted(mine, key=lambda x: x[6], reverse=True):
                cls, label, color, sb = score_meta(r[6])
                st.markdown(f"""
                <div class='card'>
                    <div style='display:flex; justify-content:space-between; align-items:center;'>
                        <div style='flex:1;'>
                            <div style='font-size:15px; font-weight:700; color:#1D1D1F;'>{r[7]}</div>
                            <div style='font-size:12px; color:#8E8E93; margin-top:2px;'>
                                📄 {r[8]} &nbsp;·&nbsp; {str(r[9])[:10]}
                            </div>
                            <div style='margin-top:8px;'>
                                <span style='color:{color}; font-weight:700;'>{label}</span>
                            </div>
                            <div style='margin-top:8px;'>{pbar(r[6])}</div>
                        </div>
                        <div style='text-align:right; margin-left:20px;'>
                            <div style='font-size:32px; font-weight:900; color:{color};'>{r[6]}%</div>
                            <div style='font-size:11px; color:#8E8E93;'>AI Score</div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No results yet. Upload a resume from the **AI Resume Analysis** section on the Dashboard to see your scores!")

    # ════════════════════════════════
    # 💼 JOB APPLICATIONS
    # ════════════════════════════════
    elif page == "💼 Job Applications":
        st.markdown("<div class='page-title'>💼 Job Applications</div>", unsafe_allow_html=True)
        st.markdown("<div class='page-sub'>Track all your domain applications and status.</div>", unsafe_allow_html=True)

        if mine:
            applied = set([r[7] for r in mine])
            st.markdown("<div class='sec-hdr'>✅ Applied Domains</div>", unsafe_allow_html=True)

            for domain in applied:
                apps = [r for r in mine if r[7] == domain]
                best = max(apps, key=lambda x: x[6])
                cls, label, color, sb = score_meta(best[6])
                st.markdown(f"""
                <div class='card'>
                    <div style='display:flex; justify-content:space-between; align-items:center;'>
                        <div style='flex:1;'>
                            <div style='font-size:15px; font-weight:700; color:#1D1D1F;'>💼 {domain}</div>
                            <div style='font-size:12px; color:#8E8E93; margin-top:4px;'>
                                {len(apps)} submission(s) &nbsp;·&nbsp; Latest: {str(best[9])[:10]}
                            </div>
                            <div style='margin-top:8px;'>
                                <span class='chip chip-blue'>Best: {best[6]}%</span>
                                <span style='color:{color}; font-size:12px;
                                font-weight:700; margin-left:8px;'>{label}</span>
                            </div>
                        </div>
                        <div class='sb {sb}'>
                            <div class='sb-val'>{best[6]}%</div>
                            <div class='sb-lbl'>Best</div>
                        </div>
                    </div>
                    <div style='margin-top:10px;'>{pbar(best[6])}</div>
                </div>
                """, unsafe_allow_html=True)

            not_applied = [d for d in DOMAIN_JD if d not in applied]
            if not_applied:
                st.markdown("<div class='sec-hdr'>📋 Available Domains (Not Applied)</div>", unsafe_allow_html=True)
                cols = st.columns(2)
                for i, domain in enumerate(not_applied):
                    with cols[i % 2]:
                        st.markdown(f"""
                        <div class='card' style='opacity:0.7;'>
                            <div style='font-size:14px; font-weight:600; color:#1D1D1F;'>💼 {domain}</div>
                            <div style='font-size:11px; color:#8E8E93; margin-top:4px;'>
                                Not yet applied — use AI Resume Analysis on the Dashboard to apply
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
        else:
            st.info("No applications yet. Use **AI Resume Analysis** on the Dashboard to upload your resume!")

    # ════════════════════════════════
    # 🎯 SKILL GAP
    # ════════════════════════════════
    elif page == "🎯 Skill Gap & Recommendations":
        st.markdown("<div class='page-title'>🎯 Skill Gap & Recommendations</div>", unsafe_allow_html=True)
        st.markdown("<div class='page-sub'>AI-powered skill analysis and personalised learning roadmap.</div>", unsafe_allow_html=True)

        domain = st.selectbox("Select Domain to Analyse", list(DOMAIN_JD.keys()))
        domain_mine = [r for r in mine if r[7] == domain]

        if domain_mine:
            best    = max(domain_mine, key=lambda x: x[6])
            skills  = [s.strip() for s in best[4].split(",") if s.strip()]
            req     = ALL_SKILLS[:15]
            matched = [s for s in req if s.lower() in [sk.lower() for sk in skills]]
            missing = [s for s in req if s.lower() not in [sk.lower() for sk in skills]]
            cov     = round((len(matched) / max(len(req), 1)) * 100, 1)

            st.markdown(f"""
            <div class='mstrip'>
                <div class='mc mc-green'><div class='mc-val'>{len(matched)}</div><div class='mc-lbl'>Skills You Have</div></div>
                <div class='mc mc-red'><div class='mc-val'>{len(missing)}</div><div class='mc-lbl'>Skills to Learn</div></div>
                <div class='mc mc-blue'><div class='mc-val'>{cov}%</div><div class='mc-lbl'>Coverage</div></div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown(f"""
            <div style='margin-bottom:4px; font-size:13px; font-weight:600; color:#1D1D1F;'>
                Skill Coverage: {cov}%
            </div>
            {pbar(cov)}
            """, unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)

            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f"""
                <div style='background:#F0FDF4; border:1px solid #BBF7D0;
                border-radius:12px; padding:18px;'>
                    <div style='font-size:13px; font-weight:700; color:#166534; margin-bottom:10px;'>
                        ✅ Skills You Have ({len(matched)})
                    </div>
                    {chips(matched, "chip-green")}
                </div>
                """, unsafe_allow_html=True)
            with c2:
                st.markdown(f"""
                <div style='background:#FFF1F2; border:1px solid #FECDD3;
                border-radius:12px; padding:18px;'>
                    <div style='font-size:13px; font-weight:700; color:#9F1239; margin-bottom:10px;'>
                        ❌ Skills to Learn ({len(missing)})
                    </div>
                    {chips(missing, "chip-red")}
                </div>
                """, unsafe_allow_html=True)

            st.markdown("<div class='sec-hdr'>🤖 AI Learning Roadmap (Powered by Gemini)</div>", unsafe_allow_html=True)
            with st.spinner("Generating personalised roadmap..."):
                rag_ctx = build_rag_context(
                    DOMAIN_JD[domain],
                    {"name": "Candidate", "skills": skills, "education": [],
                     "experience": [], "projects": [], "certifications": []},
                    ""
                )
                gap_text, _ = identify_skill_gaps(rag_ctx, req, skills)
            st.markdown(gap_text)
        else:
            st.info(f"Upload a resume for **{domain}** first to see your skill gap analysis!")

    # ════════════════════════════════
    # ⚙️ MY PROFILE
    # ════════════════════════════════
    elif page == "⚙️ My Profile":
        st.markdown("<div class='page-title'>⚙️ My Profile</div>", unsafe_allow_html=True)
        st.markdown("<div class='page-sub'>Your account and profile information.</div>", unsafe_allow_html=True)

        latest = max(mine, key=lambda x: x[9]) if mine else None
        _, col, _ = st.columns([1, 2, 1])
        with col:
            cand_name = fix_name(latest[1] if latest else "", email)
            initial   = cand_name[0].upper() if cand_name else "?"

            st.markdown(f"""
            <div style='text-align:center; margin-bottom:24px;'>
                <div style='width:80px; height:80px; border-radius:50%;
                background:linear-gradient(135deg,#6366F1,#8B5CF6);
                display:flex; align-items:center; justify-content:center;
                color:white; font-size:32px; font-weight:800; margin:0 auto 14px;'>
                    {initial}
                </div>
                <div style='font-size:20px; font-weight:700; color:#1D1D1F;'>{cand_name}</div>
                <div style='font-size:13px; color:#8E8E93;'>{email}</div>
                <div style='background:#1D1D1F; color:white; display:inline-block;
                padding:3px 14px; border-radius:50px; font-size:10px;
                font-weight:700; margin-top:8px;'>CANDIDATE</div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<div class='card'>", unsafe_allow_html=True)
            st.markdown("**Account Information**")
            st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
            st.write(f"📧 **Email:** {email}")
            st.write(f"📱 **Phone:** {latest[3] if latest else 'Not provided'}")
            st.write(f"📋 **Total Applications:** {len(mine)}")
            if mine:
                best = max(mine, key=lambda x: x[6])
                st.write(f"🏆 **Best Score:** {best[6]}%")
                st.write(f"💼 **Best Domain:** {best[7]}")
                st.write(f"🕐 **Last Active:** {str(latest[9])[:10]}")
            st.markdown("</div>", unsafe_allow_html=True)

            if latest:
                st.markdown("<div class='card'>", unsafe_allow_html=True)
                st.markdown("**💡 My Skills**")
                st.markdown(chips(latest[4].split(",")[:12], "chip-blue"),
                            unsafe_allow_html=True)
                st.markdown("**🎓 Education**")
                st.write(latest[5] or "Not provided")
                st.markdown("</div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════
# HR PORTAL
# ══════════════════════════════════════════════
def show_hr_portal():
    email    = st.session_state.user['email']
    all_rows = get_all_candidates()
    df_all   = pd.DataFrame(
        all_rows,
        columns=["ID","Name","Email","Phone","Skills","Education","Score","Domain","File","Date"]
    ) if all_rows else pd.DataFrame()
    total = len(df_all)

    # Fix names in dataframe
    if total > 0:
        df_all["DisplayName"] = df_all.apply(
            lambda row: fix_name(row["Name"], row["Email"]), axis=1
        )

    with st.sidebar:
        st.markdown("<div class='sidebar-logo'>🎯 HireAI</div>", unsafe_allow_html=True)
        st.caption("HR Portal")
        st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
        st.markdown(f"""
        <div class='sidebar-user'>
            <div style='font-size:10px; color:#8E8E93; text-transform:uppercase;
            letter-spacing:0.3px;'>Signed in as</div>
            <div style='font-size:12px; font-weight:700; color:#1D1D1F;
            word-break:break-all; margin-top:3px;'>{email}</div>
            <div style='background:#1D1D1F; color:white; display:inline-block;
            padding:2px 10px; border-radius:50px; font-size:9px;
            font-weight:700; margin-top:6px;'>HR MANAGER</div>
        </div>
        """, unsafe_allow_html=True)

        # ── SIDEBAR NAVIGATION ──
        hr_nav_options = [
            "📊 Dashboard",
            "🔍 Resume Screening",
            "📂 Uploaded Resumes",
            "📋 All Applications",
            "🔎 Search",
            "🔗 ATS Export",
        ]

        pending = st.session_state.get("hr_nav_target")
        if pending in hr_nav_options:
            current = st.session_state.get("hr_page", "📊 Dashboard")
            if current != pending:
                _push_history("hr", current)
            st.session_state["hr_navigation"] = pending
            st.session_state["hr_page"] = pending
            st.session_state["hr_last_page"] = pending
            st.session_state["hr_nav_target"] = None

        page = st.radio(
            "Navigation",
            hr_nav_options,
            key="hr_navigation",
            on_change=_record_radio_navigation,
            args=("hr",),
            label_visibility="collapsed"
        )
        st.session_state["hr_page"] = page

        # Sidebar stats
        st.markdown(f"""
        <div style='background:#F2F2F7; border-radius:10px;
        padding:10px 14px; margin-bottom:8px;'>
            <div style='font-size:10px; color:#8E8E93; text-transform:uppercase;
            letter-spacing:0.3px;'>Total Resumes</div>
            <div style='font-size:24px; font-weight:800; color:#1D1D1F;'>{total}</div>
            <div style='font-size:11px; color:#8E8E93;'>Uploaded by candidates</div>
        </div>
        <div style='background:#F2F2F7; border-radius:10px;
        padding:10px 14px; margin-bottom:10px;'>
            <div style='font-size:10px; color:#8E8E93; text-transform:uppercase;
            letter-spacing:0.3px;'>FAISS Index</div>
            <div style='font-size:24px; font-weight:800; color:#1D1D1F;'>{get_faiss_count()}</div>
            <div style='font-size:11px; color:#8E8E93;'>Vectors indexed</div>
        </div>
        """, unsafe_allow_html=True)
        

    # ════════════════════════════════
    # 📊 DASHBOARD
    # ════════════════════════════════
    if page == "📊 Dashboard":
        st.markdown("<div class='page-title'>📊 HR Dashboard</div>", unsafe_allow_html=True)
        st.markdown("<div class='page-sub'>Complete overview of all recruitment activity.</div>", unsafe_allow_html=True)

        strong = len(df_all[df_all["Score"] >= 75]) if total > 0 else 0
        avg_m  = len(df_all[(df_all["Score"] >= 50) & (df_all["Score"] < 75)]) if total > 0 else 0
        low    = len(df_all[df_all["Score"] < 50]) if total > 0 else 0

        # ── TOP METRICS ───────────────────────────
        st.markdown(f"""
        <div class='mstrip'>
            <div class='mc mc-blue'>
                <div class='mc-val'>{total}</div>
                <div class='mc-lbl'>Total Resumes Uploaded</div>
            </div>
            <div class='mc mc-green'>
                <div class='mc-val'>{strong}</div>
                <div class='mc-lbl'>Strong Matches (75%+)</div>
            </div>
            <div class='mc mc-amber'>
                <div class='mc-val'>{avg_m}</div>
                <div class='mc-lbl'>Average (50–74%)</div>
            </div>
            <div class='mc mc-red'>
                <div class='mc-val'>{low}</div>
                <div class='mc-lbl'>Low (Below 50%)</div>
            </div>
            <div class='mc mc-purple'>
                <div class='mc-val'>{get_faiss_count()}</div>
                <div class='mc-lbl'>FAISS Indexed</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        if total == 0:
            st.markdown("""
            <div class='empty-box'>
                <div style='font-size:44px;'>📭</div>
                <div style='font-size:18px; font-weight:700; color:#1D1D1F; margin-top:12px;'>
                    No Applications Yet
                </div>
                <div style='font-size:13px; color:#8E8E93; margin-top:6px;'>
                    Share the candidate portal link to start receiving resumes.
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            # ── DOMAIN BREAKDOWN ──────────────────
            st.markdown("<div class='sec-hdr'>📂 Resumes by Domain</div>", unsafe_allow_html=True)
            domain_counts = df_all["Domain"].value_counts()
            mc_colors     = ["mc-blue","mc-green","mc-amber","mc-red","mc-purple"]
            d_cols        = st.columns(min(len(domain_counts), 3))
            for i, (dom_name, count) in enumerate(domain_counts.items()):
                with d_cols[i % 3]:
                    pct = round((count / total) * 100, 1)
                    st.markdown(f"""
                    <div class='mc {mc_colors[i % 5]}'>
                        <div class='mc-val'>{count}</div>
                        <div class='mc-lbl'>{dom_name}</div>
                        <div style='font-size:11px; color:#6E6E73; margin-top:2px;'>
                            {pct}% of total
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

            # ── SCORE DISTRIBUTION ────────────────
            st.markdown("<div class='sec-hdr'>📈 Score Distribution</div>", unsafe_allow_html=True)
            s1, s2, s3 = st.columns(3)

            spct_s = round((strong / total) * 100) if total > 0 else 0
            spct_a = round((avg_m  / total) * 100) if total > 0 else 0
            spct_l = round((low    / total) * 100) if total > 0 else 0

            with s1:
                st.markdown(f"""
                <div style='background:#F0FDF4; border:2px solid #30D158;
                border-radius:14px; padding:20px; text-align:center; margin-bottom:10px;'>
                    <div style='font-size:44px; font-weight:900; color:#166534;'>{strong}</div>
                    <div style='font-size:13px; font-weight:700; color:#166534; margin-top:6px;'>
                        Strong Match
                    </div>
                    <div style='font-size:11px; color:#6E6E73; margin-top:2px;'>Score 75% and above</div>
                    <div style='background:#E5E5EA; border-radius:50px; height:10px;
                    margin-top:12px; overflow:hidden;'>
                        <div style='background:#30D158; height:100%;
                        width:{spct_s}%; border-radius:50px;'></div>
                    </div>
                    <div style='font-size:12px; color:#166534; font-weight:600; margin-top:6px;'>
                        {spct_s}% of candidates
                    </div>
                </div>
                """, unsafe_allow_html=True)
                if st.button("🔍  View Strong Candidates", key="btn_strong",
                             use_container_width=True, type="primary"):
                    # Store filter and navigate
                    st.session_state["hr_filter_score"] = "Strong (75%+)"
                    st.session_state["hr_nav_target"]   = "📂 Uploaded Resumes"
                    st.rerun()

            with s2:
                st.markdown(f"""
                <div style='background:#FFFBEB; border:2px solid #FF9F0A;
                border-radius:14px; padding:20px; text-align:center; margin-bottom:10px;'>
                    <div style='font-size:44px; font-weight:900; color:#92400E;'>{avg_m}</div>
                    <div style='font-size:13px; font-weight:700; color:#92400E; margin-top:6px;'>
                        Average Match
                    </div>
                    <div style='font-size:11px; color:#6E6E73; margin-top:2px;'>Score 50% to 74%</div>
                    <div style='background:#E5E5EA; border-radius:50px; height:10px;
                    margin-top:12px; overflow:hidden;'>
                        <div style='background:#FF9F0A; height:100%;
                        width:{spct_a}%; border-radius:50px;'></div>
                    </div>
                    <div style='font-size:12px; color:#92400E; font-weight:600; margin-top:6px;'>
                        {spct_a}% of candidates
                    </div>
                </div>
                """, unsafe_allow_html=True)
                if st.button("🔍  View Average Candidates", key="btn_avg",
                             use_container_width=True):
                    st.session_state["hr_filter_score"] = "Average (50-74%)"
                    st.session_state["hr_nav_target"]   = "📂 Uploaded Resumes"
                    st.rerun()

            with s3:
                st.markdown(f"""
                <div style='background:#FFF1F2; border:2px solid #FF3B30;
                border-radius:14px; padding:20px; text-align:center; margin-bottom:10px;'>
                    <div style='font-size:44px; font-weight:900; color:#9F1239;'>{low}</div>
                    <div style='font-size:13px; font-weight:700; color:#9F1239; margin-top:6px;'>
                        Low Match
                    </div>
                    <div style='font-size:11px; color:#6E6E73; margin-top:2px;'>Score below 50%</div>
                    <div style='background:#E5E5EA; border-radius:50px; height:10px;
                    margin-top:12px; overflow:hidden;'>
                        <div style='background:#FF3B30; height:100%;
                        width:{spct_l}%; border-radius:50px;'></div>
                    </div>
                    <div style='font-size:12px; color:#9F1239; font-weight:600; margin-top:6px;'>
                        {spct_l}% of candidates
                    </div>
                </div>
                """, unsafe_allow_html=True)
                if st.button("🔍  View Low Score Candidates", key="btn_low",
                             use_container_width=True):
                    st.session_state["hr_filter_score"] = "Low (<50%)"
                    st.session_state["hr_nav_target"]   = "📂 Uploaded Resumes"
                    st.rerun()

            # ── QUICK ACTIONS ─────────────────────
            st.markdown("<div class='sec-hdr'>⚡ Quick Actions</div>", unsafe_allow_html=True)
            q1, q2, q3 = st.columns(3)

            with q1:
                st.markdown("""
                <div class='action-card'>
                    <div class='action-icon'>🔍</div>
                    <div class='action-title'>Screen Candidates</div>
                    <div class='action-sub'>Select domain and skills to AI-rank candidates</div>
                </div>
                """, unsafe_allow_html=True)
                if st.button("Go to Screening →", key="qa_screen",
                             use_container_width=True, type="primary"):
                    st.session_state["hr_nav_target"] = "🔍 Resume Screening"
                    st.rerun()

            with q2:
                st.markdown("""
                <div class='action-card'>
                    <div class='action-icon'>📂</div>
                    <div class='action-title'>View All Resumes</div>
                    <div class='action-sub'>Browse and filter uploaded applications</div>
                </div>
                """, unsafe_allow_html=True)
                if st.button("Go to Resumes →", key="qa_resumes",
                             use_container_width=True, type="primary"):
                    st.session_state["hr_filter_score"] = "All"
                    st.session_state["hr_nav_target"]   = "📂 Uploaded Resumes"
                    st.rerun()

            with q3:
                st.markdown("""
                <div class='action-card'>
                    <div class='action-icon'>🔗</div>
                    <div class='action-title'>Export to ATS</div>
                    <div class='action-sub'>Download CSV or JSON for your ATS system</div>
                </div>
                """, unsafe_allow_html=True)
                if st.button("Go to ATS Export →", key="qa_ats",
                             use_container_width=True, type="primary"):
                    st.session_state["hr_nav_target"] = "🔗 ATS Export"
                    st.rerun()

            # ── RECENT UPLOADS ────────────────────
            st.markdown("<div class='sec-hdr'>🕐 Recent Resume Uploads</div>", unsafe_allow_html=True)
            recent = df_all.sort_values("Date", ascending=False).head(5)
            for _, row in recent.iterrows():
                cls, label, color, sb = score_meta(row["Score"])
                dn      = fix_name(row["Name"], row["Email"])
                initial = dn[0].upper() if dn else "?"
                st.markdown(f"""
                <div class='cand-row {cls}'>
                    <div style='display:flex; justify-content:space-between;
                    align-items:center; flex-wrap:wrap; gap:10px;'>
                        <div style='display:flex; align-items:center; gap:12px; flex:1;'>
                            <div style='width:42px; height:42px; border-radius:50%;
                            background:linear-gradient(135deg,#6366F1,#8B5CF6);
                            display:flex; align-items:center; justify-content:center;
                            color:white; font-size:16px; font-weight:800; flex-shrink:0;'>
                                {initial}
                            </div>
                            <div>
                                <div class='cand-name'>{dn}</div>
                                <div class='cand-info'>
                                    📧 {row["Email"]} &nbsp;·&nbsp;
                                    💼 {row["Domain"]} &nbsp;·&nbsp;
                                    🕐 {str(row["Date"])[:16]}
                                </div>
                                <div style='margin-top:5px;'>
                                    <span class='chip chip-gray'>📄 {row["File"]}</span>
                                    <span style='color:{color}; font-size:12px;
                                    font-weight:700; margin-left:8px;'>{label}</span>
                                </div>
                            </div>
                        </div>
                        <div class='sb {sb}'>
                            <div class='sb-val'>{row["Score"]}%</div>
                            <div class='sb-lbl'>Score</div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            if st.button("View All Uploaded Resumes →", key="dash_view_all",
                         use_container_width=True):
                st.session_state["hr_filter_score"] = "All"
                st.session_state["hr_nav_target"]   = "📂 Uploaded Resumes"
                st.rerun()

    # ════════════════════════════════
    # 🔍 RESUME SCREENING
    # ════════════════════════════════
    elif page == "🔍 Resume Screening":
        st.markdown("<div class='page-title'>🔍 Resume Screening</div>", unsafe_allow_html=True)
        st.markdown("<div class='page-sub'>Select domain and required skills to AI-rank all candidates.</div>", unsafe_allow_html=True)

        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown("**⚙️ Screening Configuration**")
        c1, c2 = st.columns([1, 2])
        with c1:
            domain = st.selectbox("Job Domain", list(DOMAIN_JD.keys()))
        with c2:
            sel = st.multiselect(
                "Required Skills — candidates must match 70%+", ALL_SKILLS)
        c3, c4 = st.columns(2)
        with c3: top_n  = st.slider("Top N Candidates", 1, 20, 5)
        with c4: thresh = st.slider("Min Score (%)", 0, 100, 40)
        st.markdown("<br>", unsafe_allow_html=True)
        run = st.button("🔍  Run AI Screening Pipeline",
                        use_container_width=True, type="primary")
        st.markdown("</div>", unsafe_allow_html=True)

        if run:
            if not sel:
                st.error("Please select at least one required skill.")
            else:
                rows = get_candidates_by_domain(domain)
                if not rows:
                    st.markdown(f"""
                    <div class='empty-box'>
                        <div style='font-size:44px;'>📭</div>
                        <div style='font-size:18px; font-weight:700; margin-top:12px;'>
                            No Applications for {domain}
                        </div>
                        <div style='font-size:13px; color:#8E8E93; margin-top:6px;'>
                            No candidates have applied for this domain yet.
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    filtered = []
                    with st.spinner("🤖 Running AI pipeline on all candidates..."):
                        for row in rows:
                            cskills = [s.strip() for s in row[4].split(",")]
                            matched = [s for s in sel
                                       if s.lower() in [c.lower() for c in cskills]]
                            pct     = (len(matched) / max(len(sel), 1)) * 100
                            if pct >= 70 and row[6] >= thresh:
                                filtered.append({
                                    "ID":       row[0],
                                    "Name":     fix_name(row[1], row[2]),
                                    "Email":    row[2],
                                    "Phone":    row[3],
                                    "Skills":   cskills,
                                    "Education":row[5],
                                    "Score":    row[6],
                                    "File":     row[8],
                                    "Date":     row[9],
                                    "Matched":  matched,
                                    "Gaps":     [s for s in sel if s not in matched],
                                    "SkillPct": round(pct, 1)
                                })

                    if not filtered:
                        st.warning("No candidates matched 70%+ of selected skills. Try fewer skills or lower the threshold.")
                    else:
                        filtered = sorted(filtered, key=lambda x: x["Score"], reverse=True)
                        top      = filtered[:min(top_n, len(filtered))]
                        medals   = ["🥇","🥈","🥉"]
                        pcls     = ["p-gold","p-silver","p-bronze"]
                        avg_sk   = sum(c["SkillPct"] for c in filtered) / len(filtered)

                        st.success(f"✅ **{len(filtered)}** candidate(s) shortlisted from **{len(rows)}** applicants")

                        st.markdown(f"""
                        <div class='mstrip'>
                            <div class='mc mc-blue'><div class='mc-val'>{len(rows)}</div><div class='mc-lbl'>Total Applicants</div></div>
                            <div class='mc mc-green'><div class='mc-val'>{len(filtered)}</div><div class='mc-lbl'>Shortlisted</div></div>
                            <div class='mc mc-amber'><div class='mc-val'>{filtered[0]["Score"]}%</div><div class='mc-lbl'>Top Score</div></div>
                            <div class='mc mc-red'><div class='mc-val'>{avg_sk:.0f}%</div><div class='mc-lbl'>Avg Skill Match</div></div>
                        </div>
                        """, unsafe_allow_html=True)

                        # LLM Recommendation
                        with st.expander("🤖 LLM Overall Ranking Recommendation"):
                            with st.spinner("Asking Gemini..."):
                                csum = "\n".join([
                                    f"{i+1}. {c['Name']} Score:{c['Score']}% Skills:{','.join(c['Matched'])}"
                                    for i, c in enumerate(top)
                                ])
                                st.markdown(rank_candidates_with_llm(csum, DOMAIN_JD[domain]))

                        # Podium
                        st.markdown("<div class='sec-hdr'>🏆 Top Candidates Leaderboard</div>",
                                    unsafe_allow_html=True)
                        n     = min(3, len(top))
                        pcols = st.columns(n)
                        for i in range(n):
                            c = top[i]
                            with pcols[i]:
                                st.markdown(f"""
                                <div class='podium {pcls[i]}'>
                                    <div class='p-medal'>{medals[i]}</div>
                                    <div class='p-name'>{c["Name"]}</div>
                                    <div class='p-score'>{c["Score"]}%</div>
                                    <div class='p-sub'>Skill Match: {c["SkillPct"]}%</div>
                                    <div class='p-sub'>{c["Email"]}</div>
                                </div>
                                """, unsafe_allow_html=True)

                        # Full ranking table
                        st.markdown("<div class='sec-hdr'>📊 Full Ranking Table</div>",
                                    unsafe_allow_html=True)
                        tdata = [{
                            "Rank":           i + 1,
                            "Name":           c["Name"],
                            "Email":          c["Email"],
                            "Matched Skills": ", ".join(c["Matched"]),
                            "Skill Match %":  c["SkillPct"],
                            "AI Score %":     c["Score"],
                            "Applied":        c["Date"][:10]
                        } for i, c in enumerate(filtered)]
                        tdf = pd.DataFrame(tdata).set_index("Rank")
                        st.dataframe(tdf,width="stretch")
                        # Candidate profile cards
                        st.markdown("<div class='sec-hdr'>👥 Candidate Profiles + AI Analysis</div>",
                                    unsafe_allow_html=True)
                        for i, c in enumerate(top):
                            sc   = c["Score"]
                            spct = c["SkillPct"]
                            med  = medals[i] if i < 3 else f"#{i+1}"
                            cls, label, color, sb = score_meta(sc)

                            st.markdown(f"""
                            <div class='cand-row {cls}'>
                                <div style='display:flex; justify-content:space-between;
                                align-items:center; flex-wrap:wrap; gap:10px;'>
                                    <div>
                                        <div class='cand-name'>{med} {c["Name"]}</div>
                                        <div class='cand-info'>
                                            📧 {c["Email"]} &nbsp;·&nbsp;
                                            📱 {c["Phone"]} &nbsp;·&nbsp;
                                            Applied: {c["Date"][:10]}
                                        </div>
                                        <div style='margin-top:6px;'>
                                            <span class='chip chip-blue'>Skill: {spct}%</span>
                                            <span style='color:{color}; font-size:12px;
                                            font-weight:700; margin-left:8px;'>{label}</span>
                                        </div>
                                    </div>
                                    <div class='sb {sb}'>
                                        <div class='sb-val'>{sc}%</div>
                                        <div class='sb-lbl'>Score</div>
                                    </div>
                                </div>
                            </div>
                            """, unsafe_allow_html=True)

                            with st.expander(f"📂 Full Profile + AI Analysis — {c['Name']}"):
                                e1, e2, e3 = st.columns([2, 2, 1])
                                with e1:
                                    st.markdown("**📌 Contact**")
                                    st.write(f"📧 {c['Email']}")
                                    st.write(f"📱 {c['Phone']}")
                                    st.markdown("**🎓 Education**")
                                    st.write(c["Education"] or "Not detected")
                                with e2:
                                    st.markdown("**💡 All Skills**")
                                    st.markdown(chips(c["Skills"],"chip-blue"), unsafe_allow_html=True)
                                    st.markdown("**✅ Matched Skills**")
                                    st.markdown(chips(c["Matched"],"chip-green"), unsafe_allow_html=True)
                                    st.markdown("**❌ Missing Skills**")
                                    st.markdown(chips(c["Gaps"],"chip-red"), unsafe_allow_html=True)
                                with e3:
                                    st.markdown("**📊 Scores**")
                                    st.metric("Score", f"{sc}%")
                                    st.metric("Skills", f"{spct}%")
                                    st.markdown(pbar(sc), unsafe_allow_html=True)
                                    st.markdown("<br>", unsafe_allow_html=True)
                                    if st.button("✉️ Invite", key=f"inv_{i}",
                                                 use_container_width=True, type="primary"):
                                        ok, msg = send_interview_email(
                                            c["Name"], c["Email"], domain, sc)
                                        st.success("✅ Invite sent!") if ok else st.error(msg)
                                    if st.button("❌ Reject", key=f"rej_{i}",
                                                 use_container_width=True):
                                        ok, msg = send_rejection_email(
                                            c["Name"], c["Email"], domain)
                                        st.success("✅ Rejection sent!") if ok else st.error(msg)

                                rag_ctx = build_rag_context(
                                    DOMAIN_JD[domain],
                                    {"name": c["Name"], "skills": c["Skills"],
                                     "education": [c["Education"]], "experience": [],
                                     "projects": [], "certifications": []},
                                    ""
                                )
                                t1, t2, t3, t4 = st.tabs([
                                    "🤖 Match Analysis",
                                    "❓ Interview Questions",
                                    "📈 Skill Gaps",
                                    "🔍 XAI Explanation"
                                ])
                                with t1:
                                    with st.spinner("Generating..."):
                                        st.markdown(generate_match_explanation(
                                            rag_ctx, sc, c["Matched"]))
                                with t2:
                                    with st.spinner("Generating..."):
                                        st.markdown(generate_interview_questions(
                                            rag_ctx, c["Gaps"]))
                                with t3:
                                    with st.spinner("Generating..."):
                                        gt, _ = identify_skill_gaps(
                                            rag_ctx, sel, c["Skills"])
                                        st.markdown(gt)
                                with t4:
                                    with st.spinner("Generating..."):
                                        st.markdown(generate_xai_explanation(
                                            rag_ctx, sc, c["Matched"], c["Gaps"], i + 1))

                        st.markdown("<br>", unsafe_allow_html=True)
                        st.download_button(
                            "📥 Download Shortlist CSV",
                            data=tdf.to_csv(),
                            file_name="shortlisted.csv",
                            mime="text/csv",
                            width="stretch"
                        )

    # ════════════════════════════════
    # 📂 UPLOADED RESUMES
    # ════════════════════════════════
    elif page == "📂 Uploaded Resumes":
        st.markdown("<div class='page-title'>📂 Uploaded Resumes</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='page-sub'>All resumes submitted by candidates — <b>{total} total</b>.</div>",
                    unsafe_allow_html=True)

        if not df_all.empty:
            # Pick up filter from dashboard button if set
            default_score_filter = st.session_state.pop("hr_filter_score", "All")

            f1, f2, f3 = st.columns(3)
            with f1:
                score_opts = ["All","Strong (75%+)","Average (50-74%)","Low (<50%)"]
                sc_f = st.selectbox("Filter by Score", score_opts,
                                    index=score_opts.index(default_score_filter)
                                    if default_score_filter in score_opts else 0)
            with f2:
                dom_f = st.selectbox(
                    "Filter by Domain",
                    ["All Domains"] + sorted(df_all["Domain"].unique().tolist())
                )
            with f3:
                sort_f = st.selectbox("Sort By", [
                    "Score ↓","Score ↑","Date ↓","Name A-Z"
                ])

            fdf = df_all.copy()
            if sc_f == "Strong (75%+)":       fdf = fdf[fdf["Score"] >= 75]
            elif sc_f == "Average (50-74%)":   fdf = fdf[(fdf["Score"]>=50)&(fdf["Score"]<75)]
            elif sc_f == "Low (<50%)":          fdf = fdf[fdf["Score"] < 50]
            if dom_f != "All Domains":         fdf = fdf[fdf["Domain"] == dom_f]
            if sort_f   == "Score ↓":          fdf = fdf.sort_values("Score", ascending=False)
            elif sort_f == "Score ↑":          fdf = fdf.sort_values("Score", ascending=True)
            elif sort_f == "Date ↓":           fdf = fdf.sort_values("Date",  ascending=False)
            elif sort_f == "Name A-Z":         fdf = fdf.sort_values("DisplayName", ascending=True)

            st.info(f"Showing **{len(fdf)}** of **{total}** resumes")

            for _, row in fdf.iterrows():
                cls, label, color, sb = score_meta(row["Score"])
                dn      = row["DisplayName"]
                initial = dn[0].upper() if dn else "?"

                st.markdown(f"""
                <div class='cand-row {cls}'>
                    <div style='display:flex; justify-content:space-between;
                    align-items:center; flex-wrap:wrap; gap:10px;'>
                        <div style='display:flex; align-items:center; gap:12px; flex:1;'>
                            <div style='width:42px; height:42px; border-radius:50%;
                            background:linear-gradient(135deg,#6366F1,#8B5CF6);
                            display:flex; align-items:center; justify-content:center;
                            color:white; font-size:16px; font-weight:800; flex-shrink:0;'>
                                {initial}
                            </div>
                            <div>
                                <div class='cand-name'>{dn}</div>
                                <div class='cand-info'>
                                    📧 {row["Email"]} &nbsp;·&nbsp; 📱 {row["Phone"]}
                                </div>
                                <div style='margin-top:6px;'>
                                    <span class='chip chip-blue'>{row["Domain"]}</span>
                                    <span class='chip chip-gray'>📄 {row["File"]}</span>
                                    <span class='chip chip-gray'>🕐 {str(row["Date"])[:10]}</span>
                                    <span style='color:{color}; font-size:12px;
                                    font-weight:700; margin-left:4px;'>{label}</span>
                                </div>
                                <div style='margin-top:4px;'>
                                    {chips(row["Skills"].split(",")[:4], "chip-blue")}
                                </div>
                            </div>
                        </div>
                        <div class='sb {sb}'>
                            <div class='sb-val'>{row["Score"]}%</div>
                            <div class='sb-lbl'>Score</div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            b1, b2 = st.columns(2)
            with b1:
                st.download_button(
                    "📥 Export CSV",
                    data=fdf[["DisplayName","Email","Score","Domain","Skills","Date"]].to_csv(index=False),
                    file_name="resumes.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            with b2:
                if st.button("🗑️ Clear All Records", use_container_width=True):
                    delete_all_candidates()
                    st.success("All records cleared!")
                    st.rerun()
        else:
            st.markdown("""
            <div class='empty-box'>
                <div style='font-size:44px;'>📭</div>
                <div style='font-size:18px; font-weight:700; color:#1D1D1F; margin-top:12px;'>
                    No Resumes Uploaded Yet
                </div>
                <div style='font-size:13px; color:#8E8E93; margin-top:6px;'>
                    Share the candidate portal link to start receiving applications.
                </div>
            </div>
            """, unsafe_allow_html=True)

    # ════════════════════════════════
    # 📋 ALL APPLICATIONS
    # ════════════════════════════════
    elif page == "📋 All Applications":
        st.markdown("<div class='page-title'>📋 All Applications</div>", unsafe_allow_html=True)
        st.markdown("<div class='page-sub'>Complete list of all candidate applications.</div>", unsafe_allow_html=True)

        if not df_all.empty:
            st.markdown(f"""
            <div class='mstrip'>
                <div class='mc mc-blue'><div class='mc-val'>{total}</div><div class='mc-lbl'>Total</div></div>
                <div class='mc mc-green'><div class='mc-val'>{len(df_all[df_all["Score"]>=75])}</div><div class='mc-lbl'>Strong</div></div>
                <div class='mc mc-amber'><div class='mc-val'>{df_all["Score"].max():.1f}%</div><div class='mc-lbl'>Top Score</div></div>
                <div class='mc mc-red'><div class='mc-val'>{df_all["Score"].mean():.1f}%</div><div class='mc-lbl'>Avg Score</div></div>
            </div>
            """, unsafe_allow_html=True)

            dom_f = st.selectbox(
                "Filter by Domain",
                ["All Domains"] + sorted(df_all["Domain"].unique().tolist())
            )
            fdf  = df_all if dom_f == "All Domains" else df_all[df_all["Domain"] == dom_f]
            disp = fdf[["DisplayName","Email","Score","Domain","Skills","Date"]]\
                .sort_values("Score", ascending=False)\
                .reset_index(drop=True)
            disp.index += 1
            disp.index.name = "Rank"
            disp.columns    = ["Name","Email","Score","Domain","Skills","Date"]

            st.dataframe(disp, use_container_width=True, height=420)

            b1, b2 = st.columns(2)
            with b1:
                st.download_button("📥 Export CSV", data=disp.to_csv(),
                                   file_name="all_applications.csv",
                                   mime="text/csv", use_container_width=True)
            with b2:
                if st.button("🗑️ Clear All", use_container_width=True):
                    delete_all_candidates()
                    st.success("Cleared!"); st.rerun()
        else:
            st.info("No applications yet.")

    # ════════════════════════════════
    # 🔎 SEARCH
    # ════════════════════════════════
    elif page == "🔎 Search":
        st.markdown("<div class='page-title'>🔎 Search Candidates</div>", unsafe_allow_html=True)
        st.markdown("<div class='page-sub'>Search by name, skill, or domain.</div>", unsafe_allow_html=True)

        kw = st.text_input("", placeholder="Type name, skill or domain...",
                           label_visibility="collapsed")
        if kw:
            rows = search_candidates(kw)
            if rows:
                st.success(f"Found **{len(rows)}** result(s) for **'{kw}'**")
                sdf  = pd.DataFrame(
                    rows,
                    columns=["ID","Name","Email","Phone","Skills",
                             "Education","Score","Domain","File","Date"]
                )
                sdf["Name"] = sdf.apply(lambda r: fix_name(r["Name"], r["Email"]), axis=1)
                disp = sdf[["Name","Email","Score","Domain","Skills","Date"]]\
                    .sort_values("Score", ascending=False)\
                    .reset_index(drop=True)
                disp.index += 1; disp.index.name = "Rank"
                st.dataframe(disp, use_container_width=True)
            else:
                st.warning(f"No results found for '{kw}'.")

    # ════════════════════════════════
    # 🔗 ATS EXPORT
    # ════════════════════════════════
    elif page == "🔗 ATS Export":
        st.markdown("<div class='page-title'>🔗 ATS Integration</div>", unsafe_allow_html=True)
        st.markdown("<div class='page-sub'>Export results to any Applicant Tracking System.</div>", unsafe_allow_html=True)

        if not df_all.empty:
            dom_f  = st.selectbox(
                "Select Domain to Export",
                ["All Domains"] + sorted(df_all["Domain"].unique().tolist())
            )
            exp_df = df_all if dom_f == "All Domains" else df_all[df_all["Domain"] == dom_f]
            cands  = exp_df.to_dict("records")
            summary= generate_ats_summary(cands, dom_f)

            st.markdown("<div class='sec-hdr'>Export Summary</div>", unsafe_allow_html=True)
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Total Screened", summary.get("Total Screened", 0))
            s2.metric("Shortlisted",    summary.get("Shortlisted", 0))
            s3.metric("Avg Score",      summary.get("Average AI Score", "N/A"))
            s4.metric("Top Score",      summary.get("Top Score", "N/A"))

            st.markdown("<div class='sec-hdr'>Download Options</div>", unsafe_allow_html=True)
            b1, b2 = st.columns(2)
            with b1:
                csv_path = export_to_ats_csv(cands, dom_f)
                with open(csv_path, "r") as f:
                    st.download_button(
                        "📥 Download ATS CSV",
                        data=f.read(),
                        file_name="ats_export.csv",
                        mime="text/csv",
                        use_container_width=True
                    )
            with b2:
                import json
                json_path = export_to_ats_json(cands, dom_f, "Job Description")
                with open(json_path, "r") as f:
                    st.download_button(
                        "📥 Download ATS JSON",
                        data=f.read(),
                        file_name="ats_export.json",
                        mime="application/json",
                        use_container_width=True
                    )

            st.markdown("""
            <div style='background:#EFF6FF; border:1px solid #BFDBFE;
            border-radius:12px; padding:18px; margin-top:14px;'>
                <b style='color:#1E40AF;'>Compatible ATS Systems:</b><br><br>
                ✅ Workday &nbsp;·&nbsp; ✅ Greenhouse &nbsp;·&nbsp;
                ✅ Lever &nbsp;·&nbsp; ✅ BambooHR &nbsp;·&nbsp; ✅ SAP SuccessFactors
            </div>
            """, unsafe_allow_html=True)
        else:
            st.info("No candidates to export yet.")

# ══════════════════════════════════════════════
# ROUTER
# ══════════════════════════════════════════════
# ══════════════════════════════════════════════
# ROUTER
# ══════════════════════════════════════════════
def hr_router_bar():
    page = st.session_state.get("hr_nav_target") or st.session_state.get("hr_page", "📊 Dashboard")
    c1, c2, _ = st.columns([1.6, 1.3, 5])
    with c1:
        if page != "📊 Dashboard":
            if st.button("← Back to Dashboard", key="rt_back",
                         use_container_width=True, type="primary"):
                st.session_state["hr_nav_target"] = "📊 Dashboard"
                st.rerun()
    with c2:
        if st.button("🚪 Exit Portal", key="rt_exit", use_container_width=True):
            exit_portal()
    st.markdown("<div class='top-nav-divider'></div>", unsafe_allow_html=True)


if st.session_state.user is not None:
    if   st.session_state.user["role"] == "candidate":
        show_candidate_portal()
    elif st.session_state.user["role"] == "hr":
        hr_router_bar()
        show_hr_portal()
elif st.session_state.nav_page == "login":
    show_login()
else:
    show_landing()