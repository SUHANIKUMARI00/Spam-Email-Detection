import streamlit as st
import joblib
import pandas as pd
import numpy as np
from datetime import datetime
import plotly.graph_objects as go

# ==========================================================
# PAGE CONFIG
# ==========================================================
st.set_page_config(
    page_title="AI Spam Email Detection",
    page_icon="📧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================================
# LOAD MODEL
# ==========================================================
@st.cache_resource
def load_model():
    return joblib.load("model/spam_detector.pkl")

try:
    model = load_model()
    model_loaded = True
except Exception as e:
    model_loaded = False
    load_error = str(e)

# ==========================================================
# BACKGROUND IMAGE (hotlinked from Unsplash - no download needed)
# ==========================================================
BG_IMAGE_URL = "https://images.unsplash.com/photo-1550751827-4bd374c3f58b?auto=format&fit=crop&w=1600&q=80"

app_background = f"""
background:
    linear-gradient(180deg, rgba(5,7,13,0.86) 0%, rgba(5,7,13,0.78) 45%, rgba(5,7,13,0.92) 100%),
    url("{BG_IMAGE_URL}");
background-size: cover;
background-position: center;
background-attachment: fixed;
background-repeat: no-repeat;
"""

# ==========================================================
# SESSION STATE
# ==========================================================
if "history" not in st.session_state:
    st.session_state.history = []

# ==========================================================
# FONT LOADING (preconnect + swap = faster perceived load,
# only the weights actually used are requested)
# ==========================================================
st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Syne:wght@700;800&family=Unbounded:wght@600;700&family=Outfit:wght@400;500;600&display=swap" rel="stylesheet">
""", unsafe_allow_html=True)

# ==========================================================
# CUSTOM CSS
# ==========================================================
CSS_TEMPLATE = """
<style>

/* ==========================================================
   TYPOGRAPHY SYSTEM
   Hero: Syne 800 | H1: Syne 700 | H2/H3: Unbounded 600
   Body/Nav/Forms: Outfit 400/500 | Buttons: Outfit 600
   Card Titles: Syne 700 | Stats: Unbounded 700
   ========================================================== */

:root {
    --font-display: 'Syne', sans-serif;
    --font-section: 'Unbounded', sans-serif;
    --font-body: 'Outfit', sans-serif;
}

html, body, [class*="css"] {
    font-family: var(--font-body);
    font-weight: 400;
    line-height: 1.6;
    -webkit-font-smoothing: antialiased;
    text-rendering: optimizeLegibility;
}

/* Body text */
p, .stMarkdown p, li, span, div {
    font-family: var(--font-body);
    line-height: 1.6;
}

/* Generic headings rendered by Streamlit (st.header/st.subheader etc.) */
h1 {
    font-family: var(--font-display);
    font-weight: 700;
    letter-spacing: -0.02em;
    line-height: 1.15;
    margin-top: 2.2rem;
    margin-bottom: 1rem;
}

h2, h3 {
    font-family: var(--font-section);
    font-weight: 600;
    letter-spacing: -0.01em;
    line-height: 1.35;
    margin-top: 1.9rem;
    margin-bottom: 1rem;
    font-size: clamp(1.05rem, 1.6vw, 1.5rem);
}

.stApp {
    __APP_BACKGROUND__
}

section[data-testid="stSidebar"] {
    background: #0d1220;
    border-right: 1px solid rgba(255,255,255,0.06);
}

/* Sidebar / Navigation text */
section[data-testid="stSidebar"] * {
    font-family: var(--font-body);
}

section[data-testid="stSidebar"] h1 {
    font-family: var(--font-section);
    font-weight: 600;
    font-size: clamp(1.1rem, 1.8vw, 1.4rem);
    letter-spacing: -0.01em;
    margin-top: 0.6rem;
}

/* Tab labels = navigation */
button[data-baseweb="tab"] {
    font-family: var(--font-body) !important;
    font-weight: 500 !important;
    letter-spacing: 0.1px;
}

.hero {
    text-align: center;
    padding: 44px 20px 26px 20px;
}

.hero h1 {
    font-family: var(--font-display);
    font-weight: 800;
    font-size: clamp(2.1rem, 5vw, 3.4rem);
    letter-spacing: -0.03em;
    line-height: 1.1;
    background: linear-gradient(90deg, #60a5fa, #a855f7, #f472b6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 10px;
    margin-top: 0;
}

.hero p {
    font-family: var(--font-body);
    font-weight: 400;
    color: #94a3b8;
    font-size: clamp(0.95rem, 1.3vw, 1.1rem);
    line-height: 1.6;
    letter-spacing: 0.2px;
    margin-top: 8px;
}

.glass-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    backdrop-filter: blur(10px);
    border-radius: 18px;
    padding: 30px;
    box-shadow: 0 8px 30px rgba(0,0,0,0.35);
    margin-bottom: 8px;
}

/* Card / section titles inside glass cards -> Syne Bold */
.glass-card h2, .glass-card h3 {
    font-family: var(--font-display);
    font-weight: 700;
    letter-spacing: -0.01em;
    margin-top: 0;
    margin-bottom: 0.9rem;
}

.badge-spam {
    background: linear-gradient(90deg, #ef4444, #b91c1c);
    color: white;
    text-align: center;
    padding: 18px;
    border-radius: 14px;
    font-family: var(--font-section);
    font-size: 22px;
    font-weight: 700;
    letter-spacing: -0.01em;
    box-shadow: 0 0 25px rgba(239,68,68,0.45);
}

.badge-ham {
    background: linear-gradient(90deg, #22c55e, #15803d);
    color: white;
    text-align: center;
    padding: 18px;
    border-radius: 14px;
    font-family: var(--font-section);
    font-size: 22px;
    font-weight: 700;
    letter-spacing: -0.01em;
    box-shadow: 0 0 25px rgba(34,197,94,0.45);
}

.stat-pill {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 12px;
    padding: 18px 14px;
    text-align: center;
}

/* Statistics & numbers -> Unbounded Bold */
.stat-pill b {
    font-family: var(--font-section);
    font-weight: 700;
    letter-spacing: -0.01em;
    font-size: 1.05rem;
}

.stat-pill span {
    font-family: var(--font-body);
    font-weight: 400;
    letter-spacing: 0.2px;
}

.footer {
    text-align: center;
    color: #64748b;
    padding: 36px 0 14px 0;
    font-family: var(--font-body);
    font-weight: 400;
    font-size: 13px;
    line-height: 1.6;
}

/* Metric numbers (Ham/Spam probability etc.) -> Unbounded Bold */
div[data-testid="stMetricValue"] {
    font-family: var(--font-section) !important;
    font-weight: 700 !important;
    letter-spacing: -0.01em;
    font-size: clamp(1.3rem, 2vw, 1.7rem) !important;
}

div[data-testid="stMetricLabel"] {
    font-family: var(--font-body) !important;
    font-weight: 500 !important;
}

/* Form labels & inputs -> Outfit Regular */
label, .stTextArea label, .stFileUploader label, .stTextInput label {
    font-family: var(--font-body) !important;
    font-weight: 400 !important;
    letter-spacing: 0.1px;
}

.stTextArea textarea {
    border-radius: 14px !important;
    background: rgba(255,255,255,0.03) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    color: #e2e8f0 !important;
    font-family: var(--font-body) !important;
    font-weight: 400 !important;
    line-height: 1.6 !important;
}

/* Buttons -> Outfit SemiBold */
.stButton button, .stDownloadButton button {
    border-radius: 10px;
    font-family: var(--font-body) !important;
    font-weight: 600 !important;
    letter-spacing: 0.2px;
    padding: 0.6rem 1rem;
}

/* Dataframe / table text stays clean and readable */
.stDataFrame, .stDataFrame * {
    font-family: var(--font-body) !important;
}

/* Responsive scaling adjustments for tablet/mobile */
@media (max-width: 768px) {
    .hero { padding: 30px 14px 16px 14px; }
    .glass-card { padding: 22px; }
}

/* ==========================================================
   TOP NAVBAR
   ========================================================== */
.topnav {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 16px 24px;
    background: rgba(13,18,32,0.75);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 16px;
    backdrop-filter: blur(10px);
    margin-bottom: 6px;
    flex-wrap: wrap;
    gap: 12px;
}

.topnav-brand {
    font-family: var(--font-display);
    font-weight: 800;
    font-size: 1.4rem;
    letter-spacing: -0.02em;
    background: linear-gradient(90deg, #60a5fa, #a855f7);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.topnav-links {
    display: flex;
    gap: 26px;
}

.topnav-links span {
    font-family: var(--font-body);
    font-weight: 500;
    font-size: 0.92rem;
    color: #94a3b8;
    letter-spacing: 0.1px;
}

.topnav-links span.active {
    color: #e2e8f0;
    border-bottom: 2px solid #60a5fa;
    padding-bottom: 4px;
}

.topnav-right {
    display: flex;
    align-items: center;
    gap: 14px;
}

.status-pill {
    display: flex;
    align-items: center;
    gap: 8px;
    background: rgba(34,197,94,0.1);
    border: 1px solid rgba(34,197,94,0.3);
    color: #4ade80;
    font-family: var(--font-body);
    font-weight: 500;
    font-size: 0.82rem;
    padding: 7px 14px;
    border-radius: 999px;
    letter-spacing: 0.2px;
}

.status-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #4ade80;
    box-shadow: 0 0 8px #4ade80;
}

.status-pill.offline {
    background: rgba(239,68,68,0.1);
    border: 1px solid rgba(239,68,68,0.3);
    color: #f87171;
}
.status-pill.offline .status-dot {
    background: #f87171;
    box-shadow: 0 0 8px #f87171;
}

.nav-cta {
    background: linear-gradient(90deg, #60a5fa, #a855f7);
    color: white !important;
    font-family: var(--font-body);
    font-weight: 600;
    font-size: 0.85rem;
    padding: 9px 18px;
    border-radius: 10px;
    letter-spacing: 0.2px;
}

/* ==========================================================
   DASHBOARD CARDS (Command Center section)
   ========================================================== */
.dash-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    backdrop-filter: blur(10px);
    border-radius: 18px;
    padding: 22px;
    box-shadow: 0 8px 30px rgba(0,0,0,0.35);
    height: 100%;
}

.dash-card-title {
    font-family: var(--font-section);
    font-weight: 600;
    font-size: 0.85rem;
    letter-spacing: 0.6px;
    text-transform: uppercase;
    color: #94a3b8;
    margin-bottom: 14px;
}

.event-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 9px 0;
    border-bottom: 1px solid rgba(255,255,255,0.06);
    font-family: var(--font-body);
    font-size: 0.85rem;
}

.event-row:last-child { border-bottom: none; }

.event-tag-spam {
    color: #f87171;
    font-weight: 500;
}
.event-tag-ham {
    color: #4ade80;
    font-weight: 500;
}

.progress-track {
    background: rgba(255,255,255,0.06);
    border-radius: 999px;
    height: 6px;
    width: 100%;
    overflow: hidden;
    margin-top: 6px;
}
.progress-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #4ade80, #22c55e);
}
.progress-fill.spam {
    background: linear-gradient(90deg, #f87171, #ef4444);
}

.health-card {
    text-align: center;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    height: 100%;
    padding: 26px 20px;
}

.health-ring {
    width: 150px;
    height: 150px;
    border-radius: 50%;
    border: 3px solid rgba(96,165,250,0.35);
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    box-shadow: 0 0 35px rgba(96,165,250,0.15);
    margin-bottom: 14px;
}

.health-ring .num {
    font-family: var(--font-section);
    font-weight: 700;
    font-size: 2.1rem;
    letter-spacing: -0.01em;
    color: #e2e8f0;
}

.health-ring .lbl {
    font-family: var(--font-body);
    font-size: 0.75rem;
    color: #60a5fa;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 4px;
}

.health-caption {
    font-family: var(--font-body);
    font-weight: 500;
    color: #cbd5e1;
    font-size: 0.95rem;
}

.distribution-photo {
    width: 100%;
    border-radius: 12px;
    margin-bottom: 16px;
    display: block;
    object-fit: cover;
    max-height: 130px;
}

.dist-row {
    margin-bottom: 14px;
}

.dist-row-top {
    display: flex;
    justify-content: space-between;
    font-family: var(--font-body);
    font-size: 0.88rem;
    color: #e2e8f0;
    margin-bottom: 4px;
}

/* Sidebar nav-style list */
.sb-navitem {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 10px 12px;
    border-radius: 10px;
    font-family: var(--font-body);
    font-weight: 500;
    font-size: 0.9rem;
    color: #94a3b8;
    margin-bottom: 4px;
}

.sb-navitem.active {
    background: rgba(34,197,94,0.12);
    border: 1px solid rgba(34,197,94,0.35);
    color: #4ade80;
}

.sb-profile {
    display: flex;
    align-items: center;
    gap: 12px;
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 14px;
    padding: 14px;
    margin-bottom: 18px;
}

.sb-profile-icon {
    width: 40px;
    height: 40px;
    border-radius: 10px;
    background: linear-gradient(135deg, #60a5fa, #a855f7);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.2rem;
}

.sb-profile-name {
    font-family: var(--font-section);
    font-weight: 600;
    font-size: 0.92rem;
    color: #e2e8f0;
}

.sb-profile-sub {
    font-family: var(--font-body);
    font-size: 0.78rem;
    color: #60a5fa;
}

</style>
"""

st.markdown(CSS_TEMPLATE.replace("__APP_BACKGROUND__", app_background), unsafe_allow_html=True)

# ==========================================================
# TOP NAVBAR
# ==========================================================
status_class = "" if model_loaded else "offline"
status_text = "MODEL: OPERATIONAL" if model_loaded else "MODEL: OFFLINE"
status_dot_text = "🟢" if model_loaded else "🔴"

st.markdown(f"""
<div class="topnav">
    <div class="topnav-brand">🛡️ SpamGuard</div>
    <div class="topnav-links">
        <span class="active">Detector</span>
        <span>Batch Scanner</span>
        <span>History</span>
    </div>
    <div class="topnav-right">
        <div class="status-pill {status_class}"><span class="status-dot"></span>{status_text}</div>
        <div class="nav-cta">New Scan</div>
    </div>
</div>
""", unsafe_allow_html=True)

# ==========================================================
# HERO HEADER
# ==========================================================
st.markdown("""
<div class="hero">
    <h1>📧 AI Spam Email Detection</h1>
    <p>TF-IDF + Multinomial Naive Bayes · Trained on the SMS Spam Collection dataset</p>
</div>
""", unsafe_allow_html=True)

col_a, col_b, col_c = st.columns(3)
with col_a:
    st.markdown('<div class="stat-pill">🎯<br><b>97.87%</b><br><span style="color:#94a3b8;font-size:13px;">Accuracy</span></div>', unsafe_allow_html=True)
with col_b:
    st.markdown('<div class="stat-pill">⚡<br><b>TF-IDF</b><br><span style="color:#94a3b8;font-size:13px;">Vectorizer</span></div>', unsafe_allow_html=True)
with col_c:
    st.markdown('<div class="stat-pill">🧠<br><b>Naive Bayes</b><br><span style="color:#94a3b8;font-size:13px;">Classifier</span></div>', unsafe_allow_html=True)

st.write("")

# ==========================================================
# COMMAND CENTER DASHBOARD (Live Event Log / Health / Threat Distribution)
# ==========================================================
DIST_PHOTO_URL = "https://images.unsplash.com/photo-1551288049-bebda4e38f71?auto=format&fit=crop&w=800&q=80"

hist_len = len(st.session_state.history)
spam_so_far = sum(1 for h in st.session_state.history if h["Prediction"] == "SPAM")
ham_so_far = hist_len - spam_so_far
spam_pct = round((spam_so_far / hist_len) * 100) if hist_len else 0
ham_pct = 100 - spam_pct if hist_len else 0

dash_left, dash_mid, dash_right = st.columns([1.1, 0.9, 1.1])

EVENT_LOG_PHOTO_URL = "https://images.unsplash.com/photo-1558494949-ef010cbdcc31?auto=format&fit=crop&w=700&q=80"

with dash_left:
    st.markdown('<div class="dash-card">', unsafe_allow_html=True)
    st.markdown(f'<img src="{EVENT_LOG_PHOTO_URL}" class="distribution-photo" style="max-height:90px;">', unsafe_allow_html=True)
    st.markdown('<div class="dash-card-title">Live Event Log</div>', unsafe_allow_html=True)
    if hist_len:
        rows_html = ""
        for h in list(reversed(st.session_state.history))[:6]:
            tag_class = "event-tag-spam" if h["Prediction"] == "SPAM" else "event-tag-ham"
            rows_html += f"""<div class="event-row"><span>{h['Time'][-8:]} · {h['Source'][:14]}</span><span class="{tag_class}">{h['Prediction']}</span></div>"""
        st.markdown(rows_html, unsafe_allow_html=True)
    else:
        st.markdown('<div class="event-row"><span style="color:#64748b;">No events yet this session</span></div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div style="margin-top:14px;">
        <div class="dist-row-top"><span>Total predictions</span><b>{hist_len}</b></div>
        <div class="progress-track"><div class="progress-fill" style="width:{min(hist_len*8,100)}%;"></div></div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

HEALTH_PHOTO_URL = "https://images.unsplash.com/photo-1526374965328-7f61d4dc18c5?auto=format&fit=crop&w=400&q=80"

with dash_mid:
    st.markdown(f"""
    <div class="dash-card health-card">
        <div class="health-ring" style="background-image: linear-gradient(rgba(11,15,28,0.82), rgba(11,15,28,0.82)), url('{HEALTH_PHOTO_URL}'); background-size: cover; background-position: center;">
            <div class="lbl">Accuracy</div>
            <div class="num">97.9%</div>
        </div>
        <div class="health-caption">Active Model Defenses</div>
    </div>
    """, unsafe_allow_html=True)

with dash_right:
    st.markdown('<div class="dash-card">', unsafe_allow_html=True)
    st.markdown('<div class="dash-card-title">Threat Distribution</div>', unsafe_allow_html=True)
    st.markdown(f'<img src="{DIST_PHOTO_URL}" class="distribution-photo">', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="dist-row">
        <div class="dist-row-top"><span>Ham (Safe)</span><b>{ham_pct if hist_len else 68}%</b></div>
        <div class="progress-track"><div class="progress-fill" style="width:{ham_pct if hist_len else 68}%;"></div></div>
    </div>
    <div class="dist-row">
        <div class="dist-row-top"><span>Spam</span><b>{spam_pct if hist_len else 32}%</b></div>
        <div class="progress-track"><div class="progress-fill spam" style="width:{spam_pct if hist_len else 32}%;"></div></div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

st.write("")

# ==========================================================
# SIDEBAR
# ==========================================================
SIDEBAR_AVATAR_URL = "https://images.unsplash.com/photo-1550751827-4bd374c3f58b?auto=format&fit=crop&w=100&q=80"

with st.sidebar:
    st.markdown(f"""
    <div class="sb-profile">
        <img src="{SIDEBAR_AVATAR_URL}" style="width:40px;height:40px;border-radius:10px;object-fit:cover;">
        <div>
            <div class="sb-profile-name">Detector Engine</div>
            <div class="sb-profile-sub">TF-IDF · Naive Bayes</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="sb-navitem active">📊&nbsp;&nbsp;Overview</div>
    <div class="sb-navitem">🌐&nbsp;&nbsp;Threat Map</div>
    <div class="sb-navitem">🔍&nbsp;&nbsp;Live Scanner</div>
    <div class="sb-navitem">🧠&nbsp;&nbsp;Model Info</div>
    <div class="sb-navitem">🕘&nbsp;&nbsp;History</div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("""
    **Pipeline**
    - Text cleaning & normalization
    - TF-IDF (1–2 grams)
    - Multinomial Naive Bayes
    - GridSearchCV tuning

    **Dataset**
    SMS Spam Collection (ham / spam)
    """)

    st.divider()

    if model_loaded:
        st.success("✅ Model loaded successfully")
    else:
        st.error("❌ Model failed to load")
        st.caption(load_error)

    st.divider()
    st.caption(f"Session predictions: {len(st.session_state.history)}")
    if st.session_state.history and st.button("🗑 Clear history", use_container_width=True):
        st.session_state.history = []
        st.rerun()

# ==========================================================
# HELPER: run a prediction + render results
# ==========================================================
def run_prediction(text, source_label="Manual"):
    prediction = model.predict([text])[0]
    probability = model.predict_proba([text])[0]

    ham_prob = probability[0] * 100
    spam_prob = probability[1] * 100
    confidence = max(probability) * 100
    result = "SPAM" if prediction == 1 else "HAM"

    st.session_state.history.append({
        "Time": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
        "Source": source_label,
        "Prediction": result,
        "Confidence": f"{confidence:.2f}%"
    })

    st.write("")
    if prediction == 1:
        st.markdown('<div class="badge-spam">🚨 SPAM DETECTED</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="badge-ham">✅ SAFE MESSAGE (HAM)</div>', unsafe_allow_html=True)

    st.write("")

    viz_col, gauge_col = st.columns([1.3, 1])

    # 3D-style bar chart (Plotly Bar3d-like using Mesh/Scatter3d for a modern look)
    with viz_col:
        fig3d = go.Figure(data=[
            go.Scatter3d(
                x=["Ham", "Spam"],
                y=[0, 0],
                z=[ham_prob, spam_prob],
                mode="markers",
                marker=dict(
                    size=[ham_prob / 2 + 10, spam_prob / 2 + 10],
                    color=[ham_prob, spam_prob],
                    colorscale=[[0, "#22c55e"], [1, "#ef4444"]],
                    opacity=0.9,
                    line=dict(color="white", width=1)
                )
            )
        ])
        fig3d.update_layout(
            scene=dict(
                xaxis=dict(title="", backgroundcolor="#0b0f1c", color="#94a3b8"),
                yaxis=dict(visible=False),
                zaxis=dict(title="Probability (%)", backgroundcolor="#0b0f1c", color="#94a3b8", range=[0, 100]),
            ),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0", family="Outfit"),
            margin=dict(l=0, r=0, t=10, b=0),
            height=340
        )
        st.plotly_chart(fig3d, use_container_width=True)

    # Confidence gauge
    with gauge_col:
        gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=confidence,
            number={"suffix": "%", "font": {"size": 34, "color": "#e2e8f0", "family": "Unbounded"}},
            title={"text": "Model Confidence", "font": {"size": 16, "color": "#94a3b8", "family": "Outfit"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#94a3b8"},
                "bar": {"color": "#ef4444" if prediction == 1 else "#22c55e"},
                "bgcolor": "rgba(0,0,0,0)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 50], "color": "rgba(255,255,255,0.05)"},
                    {"range": [50, 100], "color": "rgba(255,255,255,0.1)"}
                ],
            }
        ))
        gauge.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0", family="Outfit"),
            margin=dict(l=10, r=10, t=40, b=10),
            height=340
        )
        st.plotly_chart(gauge, use_container_width=True)

    m1, m2 = st.columns(2)
    m1.metric("Ham Probability", f"{ham_prob:.2f}%")
    m2.metric("Spam Probability", f"{spam_prob:.2f}%")

# ==========================================================
# MAIN TABS
# ==========================================================
tab1, tab2, tab3 = st.tabs(["✍️ Single Message", "📂 Upload / Batch", "📊 History"])

# ---------------- TAB 1: Single message ----------------
with tab1:
    left, right = st.columns([2, 1])

    with left:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        message = st.text_area(
            "Enter a message",
            height=220,
            placeholder="Type or paste your email / SMS text here..."
        )
        c1, c2 = st.columns(2)
        predict = c1.button("🔍 Predict", use_container_width=True, type="primary")
        clear = c2.button("♻️ Clear", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.image("https://img.icons8.com/color/480/email-open.png", width=200)
        st.caption("Paste any message and check instantly whether it's spam or safe.")

    if clear:
        st.rerun()

    if predict and model_loaded:
        if message.strip() == "":
            st.warning("⚠️ Please enter a message first.")
        else:
            run_prediction(message, source_label="Manual")
    elif predict and not model_loaded:
        st.error("Model isn't loaded — check the sidebar for details.")

# ---------------- TAB 2: Upload / Batch ----------------
with tab2:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("Single text file")
    uploaded_txt = st.file_uploader("Upload a .txt file", type=["txt"], key="txt_upload")

    if uploaded_txt:
        text = uploaded_txt.read().decode("utf-8")
        st.text_area("File content", text, height=160)
        if st.button("Predict uploaded file") and model_loaded:
            run_prediction(text, source_label=uploaded_txt.name)
    st.markdown("</div>", unsafe_allow_html=True)

    st.write("")

    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("Batch prediction (CSV)")
    st.caption("CSV must have a column named **message**.")
    uploaded_csv = st.file_uploader("Upload a .csv file", type=["csv"], key="csv_upload")

    if uploaded_csv and model_loaded:
        batch_df = pd.read_csv(uploaded_csv)
        if "message" not in batch_df.columns:
            st.error("No 'message' column found in this CSV.")
        else:
            preds = model.predict(batch_df["message"].astype(str))
            probs = model.predict_proba(batch_df["message"].astype(str))
            batch_df["Prediction"] = np.where(preds == 1, "SPAM", "HAM")
            batch_df["Confidence"] = (np.max(probs, axis=1) * 100).round(2)
            st.dataframe(batch_df, use_container_width=True)

            spam_count = int((preds == 1).sum())
            ham_count = int((preds == 0).sum())
            b1, b2 = st.columns(2)
            b1.metric("Spam messages", spam_count)
            b2.metric("Ham messages", ham_count)

            csv_out = batch_df.to_csv(index=False).encode("utf-8")
            st.download_button("⬇️ Download results as CSV", csv_out, "predictions.csv", "text/csv")

            st.write("")
            st.markdown("##### Batch distribution (3D)")
            max_count = max(spam_count, ham_count, 1)
            fig3d_batch = go.Figure(data=[
                go.Scatter3d(
                    x=["Ham", "Spam"],
                    y=[0, 0],
                    z=[ham_count, spam_count],
                    mode="markers",
                    marker=dict(
                        size=[(ham_count / max_count) * 40 + 12, (spam_count / max_count) * 40 + 12],
                        color=[ham_count, spam_count],
                        colorscale=[[0, "#22c55e"], [1, "#ef4444"]],
                        opacity=0.9,
                        line=dict(color="white", width=1)
                    )
                )
            ])
            fig3d_batch.update_layout(
                scene=dict(
                    xaxis=dict(title="", backgroundcolor="#0b0f1c", color="#94a3b8"),
                    yaxis=dict(visible=False),
                    zaxis=dict(title="Message count", backgroundcolor="#0b0f1c", color="#94a3b8"),
                ),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e2e8f0", family="Outfit"),
                margin=dict(l=0, r=0, t=10, b=0),
                height=340
            )
            st.plotly_chart(fig3d_batch, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

# ---------------- TAB 3: History ----------------
with tab3:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    if st.session_state.history:
        hist_df = pd.DataFrame(st.session_state.history)
        st.dataframe(hist_df, use_container_width=True, height=360)

        spam_total = (hist_df["Prediction"] == "SPAM").sum()
        ham_total = (hist_df["Prediction"] == "HAM").sum()

        chart_col, pie_col = st.columns([1.3, 1])

        with chart_col:
            st.markdown("##### Confidence timeline (3D)")
            hist_df["Idx"] = range(1, len(hist_df) + 1)
            hist_df["ConfidenceNum"] = hist_df["Confidence"].str.rstrip("%").astype(float)
            point_colors = hist_df["Prediction"].map({"HAM": "#22c55e", "SPAM": "#ef4444"})

            fig3d_hist = go.Figure(data=[
                go.Scatter3d(
                    x=hist_df["Idx"],
                    y=hist_df["ConfidenceNum"],
                    z=hist_df["Prediction"].map({"HAM": 0, "SPAM": 1}),
                    mode="markers",
                    marker=dict(
                        size=7,
                        color=point_colors,
                        opacity=0.85,
                        line=dict(color="white", width=1)
                    ),
                    text=hist_df["Time"],
                    hovertemplate="Prediction #%{x}<br>Confidence: %{y:.1f}%<br>%{text}<extra></extra>"
                )
            ])
            fig3d_hist.update_layout(
                scene=dict(
                    xaxis=dict(title="Prediction #", backgroundcolor="#0b0f1c", color="#94a3b8"),
                    yaxis=dict(title="Confidence (%)", backgroundcolor="#0b0f1c", color="#94a3b8", range=[0, 100]),
                    zaxis=dict(
                        title="Class", backgroundcolor="#0b0f1c", color="#94a3b8",
                        tickvals=[0, 1], ticktext=["Ham", "Spam"]
                    ),
                ),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e2e8f0", family="Outfit"),
                margin=dict(l=0, r=0, t=10, b=0),
                height=360
            )
            st.plotly_chart(fig3d_hist, use_container_width=True)

        with pie_col:
            pie = go.Figure(data=[go.Pie(
                labels=["Ham", "Spam"],
                values=[ham_total, spam_total],
                hole=0.55,
                marker=dict(colors=["#22c55e", "#ef4444"])
            )])
            pie.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e2e8f0", family="Outfit"),
                margin=dict(l=10, r=10, t=10, b=10),
                height=360
            )
            st.plotly_chart(pie, use_container_width=True)
    else:
        st.info("No predictions yet this session. Try one in the first tab.")
    st.markdown("</div>", unsafe_allow_html=True)

# ==========================================================
# FOOTER
# ==========================================================
st.markdown("""
<div class="footer">
    Built with Streamlit · TF-IDF + Multinomial Naive Bayes · SMS Spam Collection dataset
</div>
""", unsafe_allow_html=True)