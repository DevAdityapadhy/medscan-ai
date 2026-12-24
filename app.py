"""MedScan AI — Multi-disease screening application.

A Streamlit-based tool for preliminary risk screening of Diabetes,
Heart Disease, and Parkinson's Disease using pre-trained ML models.
Features luxury dark UI, per-page patient input, hover tooltips for
every medical field, and healthy default values.
"""

import csv
import io
import os
import pickle
import time
from datetime import datetime

import numpy as np

import streamlit as st
from streamlit_option_menu import option_menu

import db

# ──────────────────────────────────────────────────────────────
# Page configuration
# ──────────────────────────────────────────────────────────────

st.set_page_config(page_title="MedScan AI", layout="wide", page_icon="🧬")

# ──────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────

WORKING_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_FILES = {
    "diabetes": "trained_model.sav",
    "heart": "trained_model_h.sav",
    "parkinsons": "trained_model_p.sav",
}

# Heart-disease category maps with patient-friendly labels
SEX_MAP = {"Female": 0, "Male": 1}

# Codes follow notebooks/heart_disease_data.csv, which renumbers the original
# UCI codes. See the Heart Disease section of REFERENCE_GUIDE.md.
CHEST_PAIN_MAP = {
    "Typical chest tightness during activity": 3,
    "Unusual chest discomfort (not classic)": 1,
    "Sharp pain, usually not heart-related": 2,
    "No chest pain at all": 0,
}

FASTING_BS_MAP = {
    "Normal (120 mg/dl or below)": 0,
    "Higher than normal (above 120 mg/dl)": 1,
}

RESTING_ECG_MAP = {
    "Normal": 1,
    "Minor irregularity (ST-T wave change)": 2,
    "Signs of thickened heart wall": 0,
}

EXERCISE_ANGINA_MAP = {
    "No — no chest pain during exercise": 0,
    "Yes — chest pain during exercise": 1,
}

SLOPE_MAP = {
    "Going up (normal)": 2,
    "Flat (possible concern)": 1,
    "Going down (higher concern)": 0,
}

THAL_MAP = {
    "Unknown / not tested": 0,
    "Normal blood flow": 2,
    "Fixed reduced blood flow": 1,
    "Reversible reduced blood flow": 3,
}

# Parkinson's input field definitions
PARKINSONS_FIELDS = [
    ("MDVP:Fo(Hz)", "fo", 0.0, 500.0, 119.992, 0.001),
    ("MDVP:Fhi(Hz)", "fhi", 0.0, 600.0, 157.302, 0.001),
    ("MDVP:Flo(Hz)", "flo", 0.0, 500.0, 74.997, 0.001),
    ("MDVP:Jitter(%)", "jitter_percent", 0.0, 2.0, 0.007, 0.001),
    ("MDVP:Jitter(Abs)", "jitter_abs", 0.0, 1.0, 0.00007, 0.00001),
    ("MDVP:RAP", "rap", 0.0, 1.0, 0.0037, 0.0001),
    ("MDVP:PPQ", "ppq", 0.0, 1.0, 0.00554, 0.0001),
    ("Jitter:DDP", "ddp", 0.0, 1.0, 0.0111, 0.0001),
    ("MDVP:Shimmer", "shimmer", 0.0, 2.0, 0.04374, 0.0001),
    ("MDVP:Shimmer(dB)", "shimmer_db", 0.0, 3.0, 0.426, 0.001),
    ("Shimmer:APQ3", "apq3", 0.0, 1.0, 0.02182, 0.0001),
    ("Shimmer:APQ5", "apq5", 0.0, 1.0, 0.0313, 0.0001),
    ("MDVP:APQ", "apq", 0.0, 1.0, 0.02971, 0.0001),
    ("Shimmer:DDA", "dda", 0.0, 1.0, 0.06545, 0.0001),
    ("NHR", "nhr", 0.0, 1.0, 0.02211, 0.0001),
    ("HNR", "hnr", 0.0, 60.0, 21.033, 0.001),
    ("RPDE", "rpde", 0.0, 1.0, 0.414783, 0.0001),
    ("DFA", "dfa", 0.0, 1.0, 0.815285, 0.0001),
    ("spread1", "spread1", -20.0, 5.0, -4.813031, 0.0001),
    ("spread2", "spread2", 0.0, 2.0, 0.266482, 0.0001),
    ("D2", "d2", 0.0, 5.0, 2.301442, 0.0001),
    ("PPE", "ppe", 0.0, 1.0, 0.284654, 0.0001),
]
PARKINSONS_KEY_ORDER = [f[1] for f in PARKINSONS_FIELDS]

# Parkinson's tooltips — explain each technical field
PARKINSONS_TOOLTIPS = {
    "fo": "Average vocal fundamental frequency — pitch of voice in Hz",
    "fhi": "Maximum vocal fundamental frequency — highest pitch recorded",
    "flo": "Minimum vocal fundamental frequency — lowest pitch recorded",
    "jitter_percent": "Variation in pitch from cycle to cycle (in %)",
    "jitter_abs": "Absolute variation in pitch timing (in seconds)",
    "rap": "Relative amplitude perturbation — short-term pitch variation",
    "ppq": "Five-point period perturbation — pitch regularity measure",
    "ddp": "Average absolute difference of pitch periods",
    "shimmer": "Variation in voice loudness from cycle to cycle",
    "shimmer_db": "Variation in voice loudness measured in decibels",
    "apq3": "Three-point amplitude perturbation — loudness regularity",
    "apq5": "Five-point amplitude perturbation — loudness regularity",
    "apq": "Overall amplitude perturbation quotient",
    "dda": "Average absolute loudness difference between consecutive cycles",
    "nhr": "Noise-to-harmonics ratio — amount of noise in voice",
    "hnr": "Harmonics-to-noise ratio — voice clarity (higher = clearer)",
    "rpde": "Recurrence period density entropy — voice signal complexity",
    "dfa": "Detrended fluctuation analysis — voice signal scaling property",
    "spread1": "Nonlinear measure of fundamental frequency variation",
    "spread2": "Nonlinear measure of fundamental frequency variation (2nd)",
    "d2": "Correlation dimension — voice signal complexity measure",
    "ppe": "Pitch period entropy — irregularity in pitch timing",
}

HEALTH_TIPS = {
    "diabetes": [
        "🍬  Cut down added sugar and sweet drinks.",
        "🚶  Walk at least 30 minutes daily.",
        "📊  Track weight and fasting glucose consistently.",
    ],
    "heart": [
        "🧂  Reduce salt and trans-fat intake.",
        "🏃  Exercise regularly and avoid smoking.",
        "💉  Monitor blood pressure and cholesterol.",
    ],
    "parkinsons": [
        "🏋️  Maintain regular exercise and balance training.",
        "😴  Prioritize good sleep and stress management.",
        "🩺  Follow up early with a neurologist for persistent symptoms.",
    ],
}


# ──────────────────────────────────────────────────────────────
# LUXURY DARK THEME
# ──────────────────────────────────────────────────────────────

def inject_custom_css() -> None:
    """Inject luxury dark theme CSS with gold/rose accents and rich animations."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&family=Playfair+Display:wght@700;800;900&display=swap');

        /* ── Animations ── */
        @keyframes fadeInUp {
            from { opacity: 0; transform: translateY(30px); }
            to   { opacity: 1; transform: translateY(0); }
        }
        @keyframes fadeInLeft {
            from { opacity: 0; transform: translateX(-40px); }
            to   { opacity: 1; transform: translateX(0); }
        }
        @keyframes fadeInRight {
            from { opacity: 0; transform: translateX(40px); }
            to   { opacity: 1; transform: translateX(0); }
        }
        @keyframes fadeInScale {
            from { opacity: 0; transform: scale(0.85); }
            to   { opacity: 1; transform: scale(1); }
        }
        @keyframes slideDown {
            from { opacity: 0; transform: translateY(-20px); }
            to   { opacity: 1; transform: translateY(0); }
        }
        @keyframes goldPulse {
            0%, 100% { box-shadow: 0 0 15px rgba(255,185,50,0.15), 0 0 30px rgba(255,185,50,0.05); }
            50%      { box-shadow: 0 0 25px rgba(255,185,50,0.30), 0 0 50px rgba(255,185,50,0.10); }
        }
        @keyframes borderGlow {
            0%, 100% { border-color: rgba(255,185,50,0.2); }
            50%      { border-color: rgba(255,185,50,0.5); }
        }
        @keyframes gradientFlow {
            0%   { background-position: 0% 50%; }
            50%  { background-position: 100% 50%; }
            100% { background-position: 0% 50%; }
        }
        @keyframes shimmer {
            0%   { background-position: -200% 0; }
            100% { background-position: 200% 0; }
        }
        @keyframes float {
            0%, 100% { transform: translateY(0); }
            50%      { transform: translateY(-8px); }
        }
        @keyframes rotateIn {
            from { opacity: 0; transform: rotate(-8deg) scale(0.9); }
            to   { opacity: 1; transform: rotate(0deg) scale(1); }
        }
        @keyframes breathe {
            0%, 100% { opacity: 0.7; }
            50%      { opacity: 1; }
        }
        @keyframes navSlideIn {
            from { opacity: 0; transform: translateX(-24px); }
            to   { opacity: 1; transform: translateX(0); }
        }
        @keyframes iconBounce {
            0%, 100% { transform: scale(1); }
            40%      { transform: scale(1.25); }
            60%      { transform: scale(0.95); }
        }
        @keyframes scanLine {
            0%   { top: 0%; }
            50%  { top: 100%; }
            100% { top: 0%; }
        }
        @keyframes scanPulse {
            0%, 100% { opacity: 0.5; transform: scale(0.98); }
            50%      { opacity: 1; transform: scale(1); }
        }
        @keyframes progressFill {
            0%   { width: 0%; }
            100% { width: 100%; }
        }

        /* ── Global ── */
        .stApp {
            background: radial-gradient(ellipse at 20% 50%, #110E1A 0%, #080610 40%, #050408 100%) !important;
            font-family: 'Inter', sans-serif !important;
            color: #F1F0F5 !important;
        }
        .main .block-container {
            animation: fadeInUp 0.7s cubic-bezier(0.16, 1, 0.3, 1);
            max-width: 1100px;
        }
        .stMarkdown p, .stMarkdown li {
            color: #EDEAF2 !important;
            font-size: 0.95rem;
            line-height: 1.65;
        }
        label, .stCaption p {
            color: #C4BFD2 !important;
        }

        /* ── Sidebar ── */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0C0918 0%, #100D1F 50%, #0A0814 100%) !important;
            border-right: 1px solid rgba(255,185,50,0.08) !important;
        }
        section[data-testid="stSidebar"] .stMarkdown p,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] span {
            color: #A899C2 !important;
        }
        section[data-testid="stSidebar"] .stCaption p {
            color: #7A6B96 !important;
        }

        /* ── Headings ── */
        h1 {
            font-family: 'Playfair Display', serif !important;
            background: linear-gradient(135deg, #FFB932, #FF8F6B, #E879A8, #FFB932) !important;
            background-size: 300% auto;
            -webkit-background-clip: text !important;
            -webkit-text-fill-color: transparent !important;
            background-clip: text !important;
            font-weight: 900 !important;
            font-size: 2.4rem !important;
            letter-spacing: -0.5px !important;
            animation: gradientFlow 5s ease infinite, fadeInLeft 0.7s cubic-bezier(0.16, 1, 0.3, 1);
        }
        h2 {
            color: #F5F0FA !important;
            font-weight: 800 !important;
            font-size: 1.4rem !important;
            animation: fadeInLeft 0.6s cubic-bezier(0.16, 1, 0.3, 1);
        }
        h3 { color: #D4CBE5 !important; font-weight: 700 !important; }

        /* ── Metric cards ── */
        div[data-testid="stMetric"] {
            background: linear-gradient(145deg, rgba(18,14,30,0.95), rgba(12,9,24,0.9)) !important;
            border: 1px solid rgba(255,185,50,0.15);
            border-radius: 18px !important;
            padding: 22px 26px !important;
            backdrop-filter: blur(16px);
            animation: fadeInScale 0.6s cubic-bezier(0.16, 1, 0.3, 1) backwards, goldPulse 3s ease-in-out infinite;
            transition: all 0.4s cubic-bezier(0.16, 1, 0.3, 1);
        }
        div[data-testid="stMetric"]:hover {
            border-color: rgba(255,185,50,0.45);
            transform: translateY(-4px) scale(1.02);
            box-shadow: 0 12px 40px rgba(255,185,50,0.12);
        }
        div[data-testid="stMetric"] label {
            color: #8B7FAA !important;
            font-size: 0.75rem !important;
            text-transform: uppercase;
            letter-spacing: 1.5px;
            font-weight: 700 !important;
        }
        div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
            background: linear-gradient(135deg, #FFB932, #FF8F6B) !important;
            -webkit-background-clip: text !important;
            -webkit-text-fill-color: transparent !important;
            font-weight: 900 !important;
            font-size: 2.2rem !important;
        }

        /* ── Buttons ── */
        .stButton > button {
            background: linear-gradient(135deg, #9333EA, #7C3AED, #6D28D9) !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 14px !important;
            padding: 0.65rem 2rem !important;
            font-weight: 700 !important;
            font-size: 0.92rem !important;
            transition: all 0.4s cubic-bezier(0.16, 1, 0.3, 1) !important;
            box-shadow: 0 4px 20px rgba(147,51,234,0.3);
        }
        .stButton > button:hover {
            transform: translateY(-3px) !important;
            box-shadow: 0 10px 35px rgba(147,51,234,0.5) !important;
        }

        /* ── Form submit ── */
        .stFormSubmitButton > button {
            background: linear-gradient(135deg, #FFB932, #E8980A) !important;
            color: #0A0610 !important;
            border: none !important;
            border-radius: 16px !important;
            padding: 0.75rem 2.5rem !important;
            font-weight: 800 !important;
            font-size: 1.05rem !important;
            width: 100%;
            box-shadow: 0 4px 25px rgba(255,185,50,0.3);
            transition: all 0.4s cubic-bezier(0.16, 1, 0.3, 1) !important;
        }
        .stFormSubmitButton > button:hover {
            transform: translateY(-3px) scale(1.01) !important;
            box-shadow: 0 10px 40px rgba(255,185,50,0.45) !important;
        }

        /* ── Inputs ── */
        .stTextInput input, .stNumberInput input {
            background: rgba(12,9,24,0.8) !important;
            border: 1px solid rgba(180,160,220,0.2) !important;
            border-radius: 12px !important;
            color: #F1F0F5 !important;
            font-size: 0.95rem !important;
            transition: all 0.35s ease !important;
        }
        .stTextInput input:focus, .stNumberInput input:focus {
            border-color: #FFB932 !important;
            box-shadow: 0 0 0 3px rgba(255,185,50,0.12) !important;
        }
        .stSelectbox > div > div {
            background: rgba(12,9,24,0.8) !important;
            border: 1px solid rgba(180,160,220,0.2) !important;
            border-radius: 12px !important;
            color: #F1F0F5 !important;
        }

        /* ── Forms ── */
        [data-testid="stForm"] {
            background: linear-gradient(160deg, rgba(18,14,32,0.85), rgba(10,7,18,0.7)) !important;
            border: 1px solid rgba(180,160,220,0.1) !important;
            border-radius: 20px !important;
            padding: 32px !important;
            animation: fadeInUp 0.7s cubic-bezier(0.16, 1, 0.3, 1) 0.2s backwards;
            backdrop-filter: blur(20px);
        }

        /* ── Progress bar ── */
        .stProgress > div > div {
            background: linear-gradient(90deg, #FFB932, #FF8F6B, #E879A8, #FFB932) !important;
            background-size: 300% auto;
            animation: shimmer 2.5s linear infinite;
            border-radius: 12px !important;
        }
        .stProgress > div {
            background: rgba(25,20,40,0.8) !important;
            border-radius: 12px !important;
        }

        /* ── Alerts ── */
        .stAlert, [data-testid="stAlert"] {
            border-radius: 14px !important;
            animation: fadeInScale 0.5s cubic-bezier(0.16, 1, 0.3, 1);
        }

        /* ── Download button ── */
        .stDownloadButton > button {
            background: linear-gradient(135deg, #059669, #10B981) !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 14px !important;
            font-weight: 700 !important;
            box-shadow: 0 4px 18px rgba(16,185,129,0.25);
            transition: all 0.4s cubic-bezier(0.16, 1, 0.3, 1) !important;
        }
        .stDownloadButton > button:hover {
            transform: translateY(-3px) !important;
            box-shadow: 0 10px 30px rgba(16,185,129,0.4) !important;
        }

        /* ── Dataframe ── */
        .stDataFrame {
            border-radius: 16px !important;
            overflow: hidden;
            animation: fadeInUp 0.6s cubic-bezier(0.16, 1, 0.3, 1);
        }

        /* ── Result banners ── */
        .result-positive {
            background: linear-gradient(135deg, rgba(232,75,85,0.12), rgba(200,50,60,0.05));
            border: 1px solid rgba(255,90,95,0.25);
            border-left: 5px solid #FF5A5F;
            border-radius: 18px;
            padding: 26px 30px;
            margin: 20px 0;
            animation: fadeInScale 0.6s cubic-bezier(0.16, 1, 0.3, 1);
        }
        .result-negative {
            background: linear-gradient(135deg, rgba(16,185,129,0.10), rgba(16,185,129,0.03));
            border: 1px solid rgba(16,185,129,0.25);
            border-left: 5px solid #10B981;
            border-radius: 18px;
            padding: 26px 30px;
            margin: 20px 0;
            animation: fadeInScale 0.6s cubic-bezier(0.16, 1, 0.3, 1);
        }
        .result-positive h3 { color: #FF8A8D !important; -webkit-text-fill-color: #FF8A8D !important; margin: 0 0 8px; font-size: 1.3rem; }
        .result-negative h3 { color: #6EE7B7 !important; -webkit-text-fill-color: #6EE7B7 !important; margin: 0 0 8px; font-size: 1.3rem; }
        .result-positive p { color: #FFC9CA !important; margin: 4px 0 0; font-size: 1rem; }
        .result-negative p { color: #A7F3D0 !important; margin: 4px 0 0; font-size: 1rem; }

        /* ── Feature cards ── */
        .feature-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(270px, 1fr));
            gap: 22px;
            margin: 24px 0;
        }
        .feature-card {
            background: linear-gradient(155deg, rgba(18,14,32,0.9), rgba(12,9,22,0.75));
            border: 1px solid rgba(255,185,50,0.1);
            border-radius: 20px;
            padding: 32px 24px;
            text-align: center;
            transition: all 0.45s cubic-bezier(0.16, 1, 0.3, 1);
            animation: fadeInUp 0.7s cubic-bezier(0.16, 1, 0.3, 1) backwards;
            position: relative;
            overflow: hidden;
        }
        .feature-card::before {
            content: '';
            position: absolute;
            top: 0; left: 0; right: 0;
            height: 3px;
            background: linear-gradient(90deg, #FFB932, #FF8F6B, #E879A8);
            opacity: 0;
            transition: opacity 0.4s ease;
        }
        .feature-card:hover::before { opacity: 1; }
        .feature-card:nth-child(1) { animation-delay: 0.15s; }
        .feature-card:nth-child(2) { animation-delay: 0.30s; }
        .feature-card:nth-child(3) { animation-delay: 0.45s; }
        .feature-card:hover {
            border-color: rgba(255,185,50,0.35);
            box-shadow: 0 12px 45px rgba(255,185,50,0.08);
            transform: translateY(-6px);
        }
        .feature-icon {
            font-size: 3rem;
            margin-bottom: 14px;
            display: inline-block;
            animation: float 3.5s ease-in-out infinite;
        }
        .feature-card:nth-child(2) .feature-icon { animation-delay: 0.6s; }
        .feature-card:nth-child(3) .feature-icon { animation-delay: 1.2s; }
        .feature-title {
            font-family: 'Playfair Display', serif;
            font-weight: 800;
            font-size: 1.2rem;
            margin-bottom: 8px;
            background: linear-gradient(135deg, #FFB932, #FF8F6B);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .feature-desc { color: #A899C2; font-size: 0.88rem; line-height: 1.5; }

        /* ── Step badges ── */
        .step-badge {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 36px; height: 36px;
            background: linear-gradient(135deg, #FFB932, #E8980A);
            color: #0A0610;
            border-radius: 50%;
            font-weight: 900;
            font-size: 0.85rem;
            margin-right: 16px;
            flex-shrink: 0;
            box-shadow: 0 3px 12px rgba(255,185,50,0.25);
        }
        .step-row {
            display: flex;
            align-items: center;
            padding: 14px 0;
            font-size: 1.02rem;
            color: #E8E3F0;
            animation: fadeInRight 0.6s cubic-bezier(0.16, 1, 0.3, 1) backwards;
        }
        .step-row:nth-child(1) { animation-delay: 0.1s; }
        .step-row:nth-child(2) { animation-delay: 0.18s; }
        .step-row:nth-child(3) { animation-delay: 0.26s; }
        .step-row:nth-child(4) { animation-delay: 0.34s; }
        .step-row:nth-child(5) { animation-delay: 0.42s; }

        /* ── Patient card ── */
        .patient-card {
            background: linear-gradient(155deg, rgba(18,14,32,0.85), rgba(12,9,22,0.6));
            border: 1px solid rgba(255,185,50,0.15);
            border-radius: 18px;
            padding: 20px 26px;
            margin-bottom: 22px;
            animation: slideDown 0.5s cubic-bezier(0.16, 1, 0.3, 1), borderGlow 3s ease-in-out infinite;
        }
        .patient-card-label {
            background: linear-gradient(135deg, #FFB932, #FF8F6B);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-weight: 800;
            font-size: 0.92rem;
            letter-spacing: 1px;
            margin-bottom: 8px;
        }

        /* ── Risk display ── */
        .risk-display {
            text-align: center;
            padding: 20px 0;
            animation: fadeInScale 0.7s cubic-bezier(0.16, 1, 0.3, 1);
        }
        .risk-label {
            font-family: 'Playfair Display', serif;
            font-size: 1.6rem;
            font-weight: 800;
        }
        .risk-sub { color: #8B7FAA; font-size: 0.82rem; margin-top: 4px; }

        /* ── Divider ── */
        hr {
            border: none;
            height: 1px;
            background: linear-gradient(90deg, transparent, rgba(255,185,50,0.2), rgba(232,121,168,0.15), transparent);
            margin: 32px 0;
        }

        /* ── Hero ── */
        .hero-section {
            text-align: center;
            padding: 20px 0 10px;
            animation: fadeInUp 0.8s cubic-bezier(0.16, 1, 0.3, 1);
        }
        .hero-icon {
            font-size: 3.5rem;
            display: inline-block;
            animation: float 3s ease-in-out infinite, rotateIn 0.8s cubic-bezier(0.16, 1, 0.3, 1);
        }
        .hero-title {
            font-family: 'Playfair Display', serif;
            font-size: 3rem;
            font-weight: 900;
            background: linear-gradient(135deg, #FFB932, #FF8F6B, #E879A8);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 8px 0 4px;
        }
        .hero-sub {
            color: #A899C2;
            font-size: 1.1rem;
            animation: breathe 3s ease-in-out infinite;
        }

        /* ── Sidebar brand ── */
        .sidebar-brand {
            text-align: center;
            padding: 20px 0 10px;
            animation: fadeInScale 0.6s cubic-bezier(0.16, 1, 0.3, 1);
        }
        .sidebar-brand-icon {
            font-size: 2.5rem;
            display: inline-block;
            animation: float 3s ease-in-out infinite;
        }
        .sidebar-brand-name {
            font-family: 'Playfair Display', serif;
            font-size: 1.5rem;
            font-weight: 900;
            background: linear-gradient(135deg, #FFB932, #FF8F6B);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 4px 0 2px;
        }
        .sidebar-brand-tag {
            font-size: 0.68rem;
            color: #6B5D8A;
            letter-spacing: 2.5px;
            text-transform: uppercase;
            font-weight: 600;
        }

        /* ── Nav Item Animations ── */
        [data-testid="stSidebar"] .nav-link {
            animation: navSlideIn 0.5s cubic-bezier(0.16,1,0.3,1) backwards;
            position: relative;
            overflow: hidden;
        }
        [data-testid="stSidebar"] .nav-link:nth-child(1) { animation-delay: 0.05s; }
        [data-testid="stSidebar"] .nav-link:nth-child(2) { animation-delay: 0.12s; }
        [data-testid="stSidebar"] .nav-link:nth-child(3) { animation-delay: 0.19s; }
        [data-testid="stSidebar"] .nav-link:nth-child(4) { animation-delay: 0.26s; }
        [data-testid="stSidebar"] .nav-link:nth-child(5) { animation-delay: 0.33s; }
        [data-testid="stSidebar"] .nav-link:hover {
            transform: translateX(4px) scale(1.02);
            box-shadow: 0 0 18px rgba(255,185,50,0.12), 0 0 6px rgba(255,185,50,0.08);
            background: rgba(255,185,50,0.06) !important;
        }
        [data-testid="stSidebar"] .nav-link:hover .nav-link-icon {
            animation: iconBounce 0.5s ease;
        }
        [data-testid="stSidebar"] .nav-link-selected {
            border-left: 3px solid #FFB932 !important;
            box-shadow: inset 4px 0 12px -4px rgba(255,185,50,0.2);
        }
        [data-testid="stSidebar"] .nav-link::after {
            content: '';
            position: absolute; inset: 0;
            background: linear-gradient(90deg, transparent, rgba(255,185,50,0.06), transparent);
            transform: translateX(-100%);
            transition: transform 0.5s ease;
        }
        [data-testid="stSidebar"] .nav-link:hover::after {
            transform: translateX(100%);
        }

        /* ── Analysis Overlay ── */
        .analysis-overlay {
            background: linear-gradient(135deg, rgba(17,14,26,0.97), rgba(8,6,16,0.99));
            border: 1px solid rgba(255,185,50,0.15);
            border-radius: 20px;
            padding: 40px;
            text-align: center;
            animation: fadeInScale 0.5s cubic-bezier(0.16,1,0.3,1);
            position: relative;
            overflow: hidden;
            margin: 20px 0;
        }
        .analysis-overlay::before {
            content: '';
            position: absolute;
            left: 0; right: 0;
            height: 2px;
            background: linear-gradient(90deg, transparent, #FFB932, #E879A8, transparent);
            animation: scanLine 2s ease-in-out infinite;
        }
        .analysis-icon {
            font-size: 3.5rem;
            display: inline-block;
            animation: float 1.5s ease-in-out infinite;
            margin-bottom: 12px;
        }
        .analysis-title {
            font-family: 'Playfair Display', serif;
            font-size: 1.6rem;
            font-weight: 700;
            background: linear-gradient(135deg, #FFB932, #E879A8);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 8px;
        }
        .analysis-status {
            color: #A899C2;
            font-size: 0.95rem;
            animation: scanPulse 1.5s ease-in-out infinite;
            margin-bottom: 20px;
        }
        .analysis-progress-track {
            background: rgba(255,255,255,0.05);
            border-radius: 10px;
            height: 6px;
            width: 80%;
            margin: 0 auto;
            overflow: hidden;
        }
        .analysis-progress-bar {
            height: 100%;
            border-radius: 10px;
            background: linear-gradient(90deg, #FFB932, #E879A8);
            animation: progressFill 2.4s ease-out forwards;
        }

        /* ── Patient Card (History) ── */
        .patient-history-card {
            background: linear-gradient(135deg, rgba(255,255,255,0.03), rgba(255,255,255,0.01));
            border: 1px solid rgba(255,185,50,0.1);
            border-radius: 16px;
            padding: 20px;
            margin-bottom: 16px;
            animation: fadeInUp 0.5s cubic-bezier(0.16,1,0.3,1) backwards;
        }
        .patient-id-badge {
            display: inline-block;
            background: linear-gradient(135deg, rgba(255,185,50,0.15), rgba(232,121,168,0.1));
            border: 1px solid rgba(255,185,50,0.25);
            border-radius: 8px;
            padding: 3px 10px;
            font-size: 0.72rem;
            font-weight: 700;
            color: #FFB932;
            letter-spacing: 1.5px;
            margin-left: 8px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ──────────────────────────────────────────────────────────────
# Model loading
# ──────────────────────────────────────────────────────────────

@st.cache_resource
def load_models() -> tuple[dict, list, object | None]:
    """Load ML models and the diabetes scaler from disk."""
    models: dict = {}
    missing: list[str] = []
    for model_key, filename in MODEL_FILES.items():
        model_path = os.path.join(WORKING_DIR, filename)
        if not os.path.exists(model_path):
            missing.append(filename)
            continue
        try:
            with open(model_path, "rb") as f:
                models[model_key] = pickle.load(f)
        except Exception as exc:
            missing.append(f"{filename} (load error: {exc})")

    # Load the StandardScaler used during diabetes training
    diabetes_scaler = None
    scaler_path = os.path.join(WORKING_DIR, "diabetes_scaler.sav")
    if os.path.exists(scaler_path):
        try:
            with open(scaler_path, "rb") as f:
                diabetes_scaler = pickle.load(f)
        except Exception:
            pass  # scaler is optional; prediction still works, just less accurate
    return models, missing, diabetes_scaler


# ──────────────────────────────────────────────────────────────
# Session helpers
# ──────────────────────────────────────────────────────────────

def init_session_state() -> None:
    """Create default session-state keys and load history from database."""
    if "prediction_history" not in st.session_state:
        # Try to load from database first
        if db.is_connected():
            st.session_state.prediction_history = db.get_all_predictions()
        else:
            st.session_state.prediction_history = []
    if "patient_registry" not in st.session_state:
        st.session_state.patient_registry = {}   # name -> PAT-XXX
    if "patient_counter" not in st.session_state:
        st.session_state.patient_counter = 0
    if "db_connected" not in st.session_state:
        st.session_state.db_connected = db.is_connected()


def render_patient_input(page_key: str) -> str:
    """Render patient name input on the disease page. Returns the name."""
    st.markdown(
        '<div class="patient-card">'
        '<div class="patient-card-label">👤 PATIENT DETAILS</div>'
        '</div>',
        unsafe_allow_html=True,
    )
    patient_name = st.text_input(
        "Patient Name",
        key=f"patient_name_{page_key}",
        placeholder="Enter patient's full name to proceed",
        help="Required. The patient's name is used to tag predictions in history.",
    ).strip()
    if not patient_name:
        st.warning("⚠️ Enter the patient's name above to unlock the prediction form.")
    return patient_name


def get_patient_id(name: str) -> str:
    """Return existing patient ID or create a new one (DB-backed if connected)."""
    # Try database first
    if db.is_connected():
        pid = db.get_or_create_patient(name)
        if pid:
            return pid

    # Fallback to session state
    key = name.strip().lower()
    if key not in st.session_state.patient_registry:
        st.session_state.patient_counter += 1
        pid = f"PAT-{st.session_state.patient_counter:03d}"
        st.session_state.patient_registry[key] = pid
    return st.session_state.patient_registry[key]


# ──────────────────────────────────────────────────────────────
# Prediction utilities
# ──────────────────────────────────────────────────────────────

def get_disease_probability(model, features: list[float]):
    """Return probability of disease (class 1) or None if unavailable."""
    if hasattr(model, "predict_proba"):
        return float(model.predict_proba([features])[0][1])
    return None


def get_risk_level(probability: float) -> tuple[str, str]:
    """Classify probability into a risk level with color."""
    if probability >= 0.75:
        return "🔴 High Risk", "#FF5A5F"
    if probability >= 0.45:
        return "🟡 Moderate Risk", "#FFB932"
    return "🟢 Low Risk", "#10B981"


def safe_predict(model, features: list[float], disease_name: str, scaler=None):
    """Run prediction safely. Returns (prediction, probability) or None.

    If *scaler* is provided the raw *features* are transformed before being
    passed to the model (needed for the diabetes SVM which was trained on
    StandardScaler-transformed data).
    """
    try:
        input_row = [features]
        if scaler is not None:
            input_row = scaler.transform(np.array(input_row))
        prediction = int(model.predict(input_row)[0])
        probability = get_disease_probability(model, input_row[0])
        return prediction, probability
    except Exception as exc:
        st.error(f"⚠️ Prediction failed for **{disease_name}**: `{exc}`")
        return None


def add_to_history(patient_name: str, disease: str, prediction: int, probability, values: dict) -> None:
    """Insert a prediction record — saves to both session state and database."""
    patient_id = get_patient_id(patient_name)
    pred_str = "Positive" if prediction == 1 else "Negative"
    prob_str = f"{(probability * 100):.2f}%" if probability is not None else "N/A"

    record = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "patient_id": patient_id,
        "patient_name": patient_name,
        "disease": disease,
        "prediction": pred_str,
        "probability": prob_str,
        "inputs": str(values),
    }

    # Save to session state
    st.session_state.prediction_history.insert(0, record)

    # Save to database
    db.save_prediction(
        patient_id=patient_id,
        patient_name=patient_name,
        disease=disease,
        prediction=pred_str,
        probability=prob_str,
        inputs=values,
    )


# ──────────────────────────────────────────────────────────────
# Result rendering
# ──────────────────────────────────────────────────────────────

def render_analysis_animation(disease_name: str) -> None:
    """Show a dramatic 'analyzing' overlay before revealing the result."""
    DISEASE_ICONS = {"Diabetes": "🩸", "Heart Disease": "❤️", "Parkinson's Disease": "🧠"}
    icon = DISEASE_ICONS.get(disease_name, "🧬")
    steps = [
        "Analyzing patient vitals…",
        "Cross-referencing patterns…",
        "Generating risk assessment…",
    ]
    placeholder = st.empty()
    for i, msg in enumerate(steps):
        placeholder.markdown(
            f"""
            <div class="analysis-overlay">
                <div class="analysis-icon">{icon}</div>
                <div class="analysis-title">MedScan AI Analysis</div>
                <div class="analysis-status">{msg}</div>
                <div class="analysis-progress-track">
                    <div class="analysis-progress-bar" style="animation-duration:{0.8*(i+1)}s;"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        time.sleep(0.8)
    placeholder.empty()


def render_result(disease_name: str, prediction: int, probability) -> None:
    """Display styled prediction result."""
    if prediction == 1:
        st.markdown(
            f"""<div class="result-positive">
                <h3>⚠️ Higher Likelihood Detected</h3>
                <p>The model indicates a <strong>higher likelihood</strong> of <strong>{disease_name}</strong>.</p>
            </div>""",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""<div class="result-negative">
                <h3>✅ Lower Likelihood Detected</h3>
                <p>The model indicates a <strong>lower likelihood</strong> of <strong>{disease_name}</strong>.</p>
            </div>""",
            unsafe_allow_html=True,
        )

    if probability is not None:
        risk_label, risk_color = get_risk_level(probability)
        col_a, col_b = st.columns([2, 1])
        with col_a:
            st.metric("Model Confidence", f"{probability * 100:.2f}%")
            st.progress(min(max(probability, 0.0), 1.0))
        with col_b:
            st.markdown(
                f'<div class="risk-display">'
                f'<div class="risk-label" style="color:{risk_color};">{risk_label}</div>'
                f'<div class="risk-sub">Risk Assessment</div></div>',
                unsafe_allow_html=True,
            )

    st.info("ℹ️ This tool is for **early screening support only** — not a final medical diagnosis.")


def render_tips(disease_key: str) -> None:
    """Show health tips."""
    st.subheader("💡 Recommended Next Steps")
    for tip in HEALTH_TIPS[disease_key]:
        st.write(f"- {tip}")


def render_input_summary(values: dict) -> None:
    """Display expandable summary of submitted inputs."""
    with st.expander("📋 View Input Summary", expanded=False):
        cols = st.columns(3)
        items = list(values.items())
        for idx, (label, val) in enumerate(items):
            with cols[idx % 3]:
                display_label = label.replace("_", " ").title()
                st.markdown(f"**{display_label}:** `{val}`")


# ──────────────────────────────────────────────────────────────
# PAGES
# ──────────────────────────────────────────────────────────────

def render_home(models: dict) -> None:
    """Render overview / landing page."""
    st.markdown(
        '<div class="hero-section">'
        '<div class="hero-icon">🧬</div>'
        '<div class="hero-title">MedScan AI</div>'
        '<div class="hero-sub">Intelligent Disease Screening · Powered by Machine Learning</div>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.markdown("---")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Models Loaded", len(models))
    with col2:
        st.metric("Session Predictions", len(st.session_state.prediction_history))
    with col3:
        diseases_tested = len({r["disease"] for r in st.session_state.prediction_history})
        st.metric("Diseases Tested", diseases_tested)

    st.markdown("---")

    st.subheader("🚀 How It Works")
    steps = [
        "Select a disease screening test from the sidebar",
        "Enter the patient details on the test page",
        "Fill in the clinical values and submit",
        "Review the risk assessment and health tips",
        "Check History to download CSV reports",
    ]
    for i, step_text in enumerate(steps, 1):
        st.markdown(
            f'<div class="step-row"><span class="step-badge">{i}</span>{step_text}</div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")

    st.subheader("🔬 Available Screenings")
    st.markdown(
        """
        <div class="feature-grid">
            <div class="feature-card">
                <div class="feature-icon">🩸</div>
                <div class="feature-title">Diabetes</div>
                <div class="feature-desc">Glucose, BMI, insulin & 5 more biomarkers — 8 features total</div>
            </div>
            <div class="feature-card">
                <div class="feature-icon">❤️</div>
                <div class="feature-title">Heart Disease</div>
                <div class="feature-desc">13 cardiovascular risk factors including ECG, cholesterol & thal</div>
            </div>
            <div class="feature-card">
                <div class="feature-icon">🧠</div>
                <div class="feature-title">Parkinson's</div>
                <div class="feature-desc">22 voice-measurement features for early neurological detection</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ──────────────────────────────────────────────────────────────
# Diabetes — HEALTHY DEFAULTS + TOOLTIPS
# ──────────────────────────────────────────────────────────────

def render_diabetes(models: dict, diabetes_scaler=None) -> None:
    """Render the Diabetes risk prediction form."""
    st.title("🩸 Diabetes Risk Prediction")

    patient_name = render_patient_input("diabetes")
    if not patient_name:
        return

    with st.form("diabetes_form"):
        col1, col2 = st.columns(2)
        with col1:
            pregnancies = st.number_input(
                "Number of Pregnancies",
                min_value=0, max_value=20, value=0, step=1,
                help="How many times has the patient been pregnant? Enter 0 if male or never pregnant.",
            )
            blood_pressure = st.number_input(
                "Blood Pressure (mm Hg)",
                min_value=0.0, max_value=200.0, value=72.0, step=1.0,
                help="Diastolic blood pressure reading. Normal is around 60–80 mm Hg. Measured by a BP monitor.",
            )
            insulin = st.number_input(
                "Insulin Level (μU/ml)",
                min_value=0.0, max_value=900.0, value=80.0, step=1.0,
                help="2-hour serum insulin level from a blood test. Normal fasting range is roughly 16–166 μU/ml.",
            )
            pedigree = st.number_input(
                "Family Diabetes Score",
                min_value=0.0, max_value=3.0, value=0.34, step=0.01,
                help="A score (0–2.5) that indicates how likely diabetes is based on family history. Lower = less family risk.",
            )
        with col2:
            glucose = st.number_input(
                "Glucose Level (mg/dl)",
                min_value=0.0, max_value=300.0, value=99.0, step=1.0,
                help="Blood sugar after fasting. Normal: below 100 mg/dl. Pre-diabetic: 100–125. Diabetic: 126+.",
            )
            skin_thickness = st.number_input(
                "Skin Fold Thickness (mm)",
                min_value=0.0, max_value=100.0, value=20.0, step=1.0,
                help="Triceps skin fold thickness in mm, measured on the back of the upper arm. Used to estimate body fat.",
            )
            bmi = st.number_input(
                "BMI (Body Mass Index)",
                min_value=0.0, max_value=70.0, value=23.0, step=0.1,
                help="Weight divided by height squared. Normal: 18.5–24.9. Overweight: 25–29.9. Obese: 30+.",
            )
            age = st.number_input(
                "Age (years)",
                min_value=1, max_value=120, value=28, step=1,
                help="Patient's age in years.",
            )
        submitted = st.form_submit_button("🔍 Run Diabetes Prediction")

    if submitted:
        input_values = {
            "pregnancies": pregnancies, "glucose": glucose,
            "blood_pressure": blood_pressure, "skin_thickness": skin_thickness,
            "insulin": insulin, "bmi": bmi, "pedigree": pedigree, "age": age,
        }
        render_input_summary(input_values)
        features = [float(v) for v in input_values.values()]
        result = safe_predict(models["diabetes"], features, "Diabetes", scaler=diabetes_scaler)
        if result is None:
            return
        prediction, probability = result
        render_analysis_animation("Diabetes")
        render_result("Diabetes", prediction, probability)
        render_tips("diabetes")
        add_to_history(patient_name=patient_name, disease="Diabetes",
                       prediction=prediction, probability=probability, values=input_values)


# ──────────────────────────────────────────────────────────────
# Heart Disease — HEALTHY DEFAULTS + TOOLTIPS + SIMPLE LABELS
# ──────────────────────────────────────────────────────────────

def render_heart(models: dict) -> None:
    """Render the Heart Disease risk prediction form."""
    st.title("❤️ Heart Disease Risk Prediction")

    patient_name = render_patient_input("heart")
    if not patient_name:
        return

    with st.form("heart_form"):
        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input(
                "Age (years)", min_value=1, max_value=120, value=35, step=1,
                help="Patient's age in years.",
            )
            sex_label = st.selectbox(
                "Sex", options=list(SEX_MAP.keys()),
                help="Biological sex of the patient.",
            )
            chest_pain_label = st.selectbox(
                "Type of Chest Pain",
                options=list(CHEST_PAIN_MAP.keys()),
                index=3,
                help="Select the kind of chest discomfort the patient experiences. "
                     "'No chest pain at all' means asymptomatic.",
            )
            resting_bp = st.number_input(
                "Resting Blood Pressure (mm Hg)",
                min_value=80.0, max_value=250.0, value=120.0, step=1.0,
                help="Blood pressure when resting. Normal: around 120 mm Hg. High: above 140.",
            )
            cholesterol = st.number_input(
                "Cholesterol Level (mg/dl)",
                min_value=100.0, max_value=600.0, value=200.0, step=1.0,
                help="Total cholesterol from a blood test. Healthy: below 200. Borderline: 200–239. High: 240+.",
            )
            fasting_bs_label = st.selectbox(
                "Fasting Blood Sugar",
                options=list(FASTING_BS_MAP.keys()),
                help="Is fasting blood sugar higher than 120 mg/dl? Normal fasting sugar is below 100.",
            )
            resting_ecg_label = st.selectbox(
                "Resting Heart Rhythm (ECG)",
                options=list(RESTING_ECG_MAP.keys()),
                help="Result of an ECG test taken at rest. "
                     "'Normal' means no irregularities were found.",
            )
        with col2:
            max_hr = st.number_input(
                "Maximum Heart Rate Achieved",
                min_value=60.0, max_value=250.0, value=170.0, step=1.0,
                help="Highest heart rate during an exercise test. "
                     "Rough max = 220 minus age. Higher values during exercise are generally healthier.",
            )
            exercise_angina_label = st.selectbox(
                "Chest Pain During Exercise?",
                options=list(EXERCISE_ANGINA_MAP.keys()),
                help="Did the patient feel chest pain while exercising? "
                     "'No' is the healthier answer.",
            )
            oldpeak = st.number_input(
                "ST Depression During Exercise",
                min_value=0.0, max_value=10.0, value=0.0, step=0.1,
                help="ST depression on an ECG during exercise vs. rest. "
                     "0 = normal. Higher values (>2) suggest reduced blood flow to the heart.",
            )
            slope_label = st.selectbox(
                "Heart Activity Slope After Exercise",
                options=list(SLOPE_MAP.keys()),
                help="Shape of the ST segment during peak exercise. "
                     "'Going up (normal)' is the healthiest pattern.",
            )
            major_vessels = st.selectbox(
                "Number of Major Blood Vessels Visible",
                options=[0, 1, 2, 3],
                format_func=lambda x: f"{x} vessel(s)",
                help="Number of major heart blood vessels visible on a fluoroscopy scan. "
                     "0 is typical for a healthy person.",
            )
            thal_label = st.selectbox(
                "Heart Blood Flow (Thalassemia Test)",
                options=list(THAL_MAP.keys()),
                index=1,
                help="Result of a thallium stress test. "
                     "'Normal blood flow' means the heart receives adequate blood during exercise.",
            )
        submitted = st.form_submit_button("🔍 Run Heart Disease Prediction")

    if submitted:
        features = [
            float(age), float(SEX_MAP[sex_label]), float(CHEST_PAIN_MAP[chest_pain_label]),
            float(resting_bp), float(cholesterol), float(FASTING_BS_MAP[fasting_bs_label]),
            float(RESTING_ECG_MAP[resting_ecg_label]), float(max_hr),
            float(EXERCISE_ANGINA_MAP[exercise_angina_label]), float(oldpeak),
            float(SLOPE_MAP[slope_label]), float(major_vessels), float(THAL_MAP[thal_label]),
        ]
        input_values = {
            "age": age, "sex": sex_label, "chest_pain_type": chest_pain_label,
            "resting_blood_pressure": resting_bp, "cholesterol": cholesterol,
            "fasting_blood_sugar": fasting_bs_label, "resting_ecg": resting_ecg_label,
            "max_heart_rate": max_hr, "exercise_induced_angina": exercise_angina_label,
            "oldpeak": oldpeak, "st_slope": slope_label, "major_vessels": major_vessels,
            "thal": thal_label,
        }
        render_input_summary(input_values)
        result = safe_predict(models["heart"], features, "Heart Disease")
        if result is None:
            return
        prediction, probability = result
        render_analysis_animation("Heart Disease")
        render_result("Heart Disease", prediction, probability)
        render_tips("heart")
        add_to_history(patient_name=patient_name, disease="Heart Disease",
                       prediction=prediction, probability=probability, values=input_values)


# ──────────────────────────────────────────────────────────────
# Parkinson's — TOOLTIPS
# ──────────────────────────────────────────────────────────────

def render_parkinsons(models: dict) -> None:
    """Render the Parkinson's risk prediction form."""
    st.title("🧠 Parkinson's Risk Prediction")

    patient_name = render_patient_input("parkinsons")
    if not patient_name:
        return

    st.info(
        "ℹ️ **About these values:** Parkinson's screening uses voice recordings analysed by software. "
        "The values below come from a **voice analysis report** — they are not entered manually by the patient. "
        "Hover over the **?** icon next to each field for an explanation."
    )

    values: dict = {}
    with st.form("parkinsons_form"):
        cols = st.columns(3)
        for index, (label, key, min_val, max_val, default, step) in enumerate(PARKINSONS_FIELDS):
            with cols[index % 3]:
                values[key] = st.number_input(
                    label,
                    min_value=float(min_val), max_value=float(max_val),
                    value=float(default), step=float(step),
                    help=PARKINSONS_TOOLTIPS.get(key, ""),
                )
        submitted = st.form_submit_button("🔍 Run Parkinson's Prediction")

    if submitted:
        render_input_summary(values)
        features = [float(values[k]) for k in PARKINSONS_KEY_ORDER]
        result = safe_predict(models["parkinsons"], features, "Parkinson's Disease")
        if result is None:
            return
        prediction, probability = result
        render_analysis_animation("Parkinson's Disease")
        render_result("Parkinson's Disease", prediction, probability)
        render_tips("parkinsons")
        add_to_history(patient_name=patient_name, disease="Parkinson's",
                       prediction=prediction, probability=probability, values=values)


# ──────────────────────────────────────────────────────────────
# History
# ──────────────────────────────────────────────────────────────

def history_to_csv(history_rows: list[dict]) -> str:
    """Convert history rows to CSV string."""
    if not history_rows:
        return ""
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=history_rows[0].keys())
    writer.writeheader()
    writer.writerows(history_rows)
    return output.getvalue()


def render_history() -> None:
    """Render prediction history page with patient-grouped cards."""
    st.title("📋 Prediction History")

    # Show DB connection status
    if db.is_connected():
        st.caption("🟢 Connected to database — history is saved permanently")
    else:
        st.caption("🟡 No database — history is session-only (resets on app restart)")

    # Load from database if connected, else use session state
    if db.is_connected():
        history_rows = db.get_all_predictions()
        # Also update session state cache
        st.session_state.prediction_history = history_rows
    else:
        history_rows = st.session_state.prediction_history

    if not history_rows:
        st.info("No predictions yet. Run any disease screening to build history.")
        return

    # Build patient list from history
    patient_names = sorted(
        {row.get("patient_name", "") for row in history_rows if row.get("patient_name", "")}
    )
    filter_options = ["All Patients"] + patient_names
    selected_filter = st.selectbox("Filter by patient", options=filter_options, index=0)

    if selected_filter != "All Patients" and db.is_connected():
        filtered_rows = db.get_predictions_by_patient(selected_filter)
    else:
        filtered_rows = (
            history_rows if selected_filter == "All Patients"
            else [row for row in history_rows if row.get("patient_name") == selected_filter]
        )

    if not filtered_rows:
        st.info("No records for the selected patient.")
        return

    # ── Group rows by patient ────────────────────────────────
    from collections import OrderedDict
    grouped: OrderedDict[str, list[dict]] = OrderedDict()
    for row in filtered_rows:
        name = row.get("patient_name", "Unknown")
        grouped.setdefault(name, []).append(row)

    for idx, (name, rows) in enumerate(grouped.items()):
        pid = rows[0].get("patient_id", "—")
        total = len(rows)
        positive = sum(1 for r in rows if r.get("prediction") == "Positive")
        negative = total - positive

        with st.container():
            with st.expander(
                f"👤 {name}    ·    {pid}    ·    {total} test{'s' if total != 1 else ''}  ·  ✅ {negative}  ·  ⚠️ {positive}",
                expanded=(selected_filter != "All Patients"),
            ):
                display_rows = [
                    {
                        "Time": r.get("timestamp", ""),
                        "Disease": r.get("disease", ""),
                        "Result": r.get("prediction", ""),
                        "Confidence": r.get("probability", "N/A"),
                    }
                    for r in rows
                ]
                st.dataframe(display_rows, use_container_width=True, hide_index=True)

    # ── Download + Clear ────────────────────────────────────
    st.markdown("---")
    csv_data = history_to_csv(filtered_rows)
    if csv_data:
        file_suffix = selected_filter.replace(" ", "_") if selected_filter != "All Patients" else "all_patients"
        st.download_button(
            label="⬇️ Download Filtered History as CSV",
            data=csv_data,
            file_name=f"medscan_predictions_{file_suffix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
        )

    col1, col2 = st.columns(2)
    with col1:
        if st.button("🗑️ Clear Selected Patient History", key="btn_clear_patient"):
            if selected_filter == "All Patients":
                st.warning("Select a specific patient first.")
            else:
                # Delete from database
                db.delete_patient_predictions(selected_filter)
                # Delete from session state
                st.session_state.prediction_history = [
                    row for row in st.session_state.prediction_history
                    if row.get("patient_name", "").strip() != selected_filter.strip()
                ]
                st.rerun()
    with col2:
        if st.button("🗑️ Clear Entire History", key="btn_clear_all"):
            # Delete from database
            db.delete_all_predictions()
            # Delete from session state
            st.session_state.prediction_history = []
            st.session_state.patient_registry = {}
            st.session_state.patient_counter = 0
            st.rerun()


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────

def main() -> None:
    """Application entry point."""
    inject_custom_css()
    init_session_state()
    models, missing_files, diabetes_scaler = load_models()

    with st.sidebar:
        st.markdown(
            '<div class="sidebar-brand">'
            '<div class="sidebar-brand-icon">🧬</div>'
            '<div class="sidebar-brand-name">MedScan AI</div>'
            '<div class="sidebar-brand-tag">Intelligent Screening</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        st.markdown("---")

        selected = option_menu(
            "",
            ["Overview", "Diabetes", "Heart Disease", "Parkinson's", "History"],
            menu_icon=None,
            icons=["house-fill", "droplet-fill", "heart-pulse-fill", "cpu-fill", "clock-history"],
            default_index=0,
            styles={
                "container": {"background-color": "transparent", "padding": "0"},
                "icon": {"color": "#FFB932", "font-size": "17px"},
                "nav-link": {
                    "font-size": "14px",
                    "color": "#A899C2",
                    "border-radius": "12px",
                    "margin": "3px 0",
                    "padding": "11px 16px",
                    "transition": "all 0.3s cubic-bezier(0.16,1,0.3,1)",
                },
                "nav-link-selected": {
                    "background": "linear-gradient(135deg, rgba(255,185,50,0.14), rgba(232,121,168,0.08))",
                    "color": "#FFB932",
                    "font-weight": "700",
                    "border": "1px solid rgba(255,185,50,0.2)",
                },
            },
        )

        st.markdown("---")
        st.caption("⚡ Built for quick risk screening")

    if missing_files:
        st.error("⚠️ Missing model files: **" + ", ".join(missing_files) + "**")
        return

    page_map = {
        "Overview": lambda: render_home(models),
        "Diabetes": lambda: render_diabetes(models, diabetes_scaler),
        "Heart Disease": lambda: render_heart(models),
        "Parkinson's": lambda: render_parkinsons(models),
        "History": render_history,
    }
    page_map.get(selected, render_history)()


if __name__ == "__main__":
    main()
