import streamlit as st
import joblib
import os
from pathlib import Path

# =====================================================
# PROJECT PATHS
# =====================================================

BASE_DIR = Path(__file__).parent

MODEL_PATH = BASE_DIR / "model" / "spam_detector.pkl"
STYLE_PATH = BASE_DIR / "assets" / "style.css"
CONFUSION_MATRIX = BASE_DIR / "plots" / "confusion_matrix.png"
METRICS_FILE = BASE_DIR / "reports" / "metrics.txt"
REPORT_FILE = BASE_DIR / "reports" / "classification_report.txt"


# =====================================================
# LOAD CSS
# =====================================================

def load_css():

    if STYLE_PATH.exists():

        with open(STYLE_PATH, "r", encoding="utf-8") as f:

            st.markdown(
                f"<style>{f.read()}</style>",
                unsafe_allow_html=True
            )


# =====================================================
# LOAD MODEL
# =====================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():

        st.error("Model not found.")

        st.stop()

    return joblib.load(MODEL_PATH)


# =====================================================
# LOAD METRICS
# =====================================================

def load_metrics():

    if METRICS_FILE.exists():

        with open(METRICS_FILE, "r") as f:

            return f.read()

    return "Metrics not available."


# =====================================================
# LOAD CLASSIFICATION REPORT
# =====================================================

def load_report():

    if REPORT_FILE.exists():

        with open(REPORT_FILE, "r") as f:

            return f.read()

    return "Report not found."


# =====================================================
# SHOW SUCCESS CARD
# =====================================================

def success_card(text):

    st.markdown(
        f"""
        <div class='success'>
        {text}
        </div>
        """,
        unsafe_allow_html=True
    )


# =====================================================
# SHOW ERROR CARD
# =====================================================

def error_card(text):

    st.markdown(
        f"""
        <div class='danger'>
        {text}
        </div>
        """,
        unsafe_allow_html=True
    )


# =====================================================
# HERO TITLE
# =====================================================

def hero(title, subtitle):

    st.markdown(
        f"""
        <div class='glass'>

        <div class='hero-title'>

        {title}

        </div>

        <div class='hero-sub'>

        {subtitle}

        </div>

        </div>
        """,
        unsafe_allow_html=True
    )


# =====================================================
# KPI CARD
# =====================================================

def metric_card(title, value):

    st.markdown(
        f"""
        <div class='metric'>

        <h1>{value}</h1>

        <p>{title}</p>

        </div>
        """,
        unsafe_allow_html=True
    )