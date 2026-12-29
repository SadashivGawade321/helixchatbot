"""
Helix the Chatbot — Responsive Hospital-Themed 3D Advanced RAG Platform
Features:
  1. Clinical RAG Chat (Centerpiece 3D Hospital Core, Hybrid FAISS + BM25 + Cross-Encoder Re-Ranking, Vision, Voice)
  2. RAG Evaluation Lab (Accuracy, Recall@K, Precision@K, F1, MRR, NDCG@K, Context Fact Recall & LLM Judge)
  3. Pipeline Tuning & Architecture
"""

import base64
import hashlib
import hmac
import html
import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from langchain_core.messages import HumanMessage

from evaluate_rag import DEFAULT_RESULTS_PATH, run_evaluation
from rag_engine import (
    DEFAULT_GEMINI_VISION_MODEL,
    DEFAULT_GROQ_MODEL,
    GROQ_MODEL_FALLBACKS,
    SUPPORTED_LANGUAGES,
    AdvancedMedicalRetriever,
    extract_text_content,
    get_api_status,
    load_gemini_llm,
    load_groq_client,
    run_rag_query,
    synthesize_speech_mp3,
    translate_medical_answer,
)

# =========================
# PAGE CONFIG (MOBILE AUTO-SIDEBAR)
# =========================
st.set_page_config(
    page_title="Helix the Chatbot | Hospital AI",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="auto",
)

# =========================
# SESSION STATE
# =========================
defaults: Dict[str, Any] = {
    "messages": [],
    "questions_asked": 0,
    "images_analyzed": 0,
    "estimated_tokens": 0,
    "retrieval_mode": "advanced",
    "top_k": 5,
    "candidate_k": 25,
    "dense_weight": 0.55,
    "use_query_expansion": True,
    "persona": "Doctor Mode (Clinical, technical)",
    "llm_model": DEFAULT_GROQ_MODEL,
    "language": "English",
    "admin_unlocked": False,
    "pending_prompt": None,
    "last_audio_hash": None,
    "tts_audio_cache": {},
    "active_tts_idx": None,
}
ADMIN_PASSWORD_HASH = "a20a2b7bb0842d5cf8a0c06c626421fd51ec103925c1819a51271f2779afa730"
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


UI_COPY: Dict[str, Dict[str, Any]] = {
    "English": {
        "welcome_sub": "Your 3D Smart Hospital AI Assistant. Ask clinical questions, upload X-Ray scans, or listen in English, Hindi & Marathi.",
        "quick_title": "**Quick Clinical Consultations (English):**",
        "samples": [
            "How is ACS classified and what are its main presenting clinical features?",
            "How should IgA nephropathy patients with proteinuria over 1 g/day or HTN be treated?",
            "What causes constrictive pericarditis and how does it impair cardiac function?",
            "Why is the 24-hour free cortisol urine test ordered for diagnosing Cushing syndrome?",
        ],
        "chat_placeholder": "Ask Helix the Chatbot a clinical question or attach X-Ray scans...",
        "voice_btn": "🔊 AI Voice (Read Answer)",
    },
    "Hindi": {
        "welcome_sub": "आपका 3D स्मार्ट हॉस्पिटल AI सहायक। हिंदी, अंग्रेजी या मराठी में चिकित्सा प्रश्न पूछें, एक्स-रे स्कैन अपलोड करें या उत्तर सुनें।",
        "quick_title": "**त्वरित नैदानिक प्रश्न (हिन्दी):**",
        "samples": [
            "एक्यूट कोरोनरी सिंड्रोम (ACS) का वर्गीकरण कैसे किया जाता है और इसके मुख्य लक्षण क्या हैं?",
            "IgA नेफ्रोपैथी के रोगियों में प्रोटीनूरिया या उच्च रक्तचाप (HTN) का उपचार कैसे किया जाता है?",
            "कॉन्स्ट्रिक्टिव पेरिकार्डिटिस के कारण क्या हैं और यह हृदय की कार्यक्षमता को कैसे प्रभावित करता है?",
            "कुशिंग सिंड्रोम के निदान के लिए 24-घंटे का फ्री कोर्टिसोल यूरिन टेस्ट क्यों किया जाता है?",
        ],
        "chat_placeholder": "हेलिक्स चैटबॉट से हिन्दी में चिकित्सा प्रश्न पूछें या एक्स-रे स्कैन अपलोड करें...",
        "voice_btn": "🔊 AI आवाज़ (उत्तर सुनें)",
    },
    "Marathi": {
        "welcome_sub": "तुमचा 3D स्मार्ट हॉस्पिटल AI सहाय्यक. मराठी, हिंदी किंवा इंग्रजीमध्ये वैद्यकीय प्रश्न विचारा, एक्स-रे अपलोड करा किंवा उत्तर ऐका.",
        "quick_title": "**त्वरित वैद्यकीय प्रश्न (मराठी):**",
        "samples": [
            "अॅक्युट कोरोनरी सिंड्रोम (ACS) चे वर्गीकरण कसे केले जाते आणि त्याची मुख्य लक्षणे कोणती?",
            "IgA नेफ्रोपॅथीच्या रुग्णांमध्ये प्रोटीन्युरिया किंवा उच्च रक्तदाब (HTN) वर उपचार कसे केले जातात?",
            "कन्स्ट्रिक्टिव्ह पेरीकार्डायटिस कशामुळे होतो आणि त्यामुळे हृदयाच्या कार्यावर कसा परिणाम होतो?",
            "कुशिंग सिंड्रोमच्या निदानासाठी 24-तासांची फ्री कॉर्टिसोल लघवी तपासणी का केली जाते?",
        ],
        "chat_placeholder": "हेलिक्स चॅटबॉटला मराठीत वैद्यकीय प्रश्न विचारा किंवा एक्स-रे स्कॅन जोडा...",
        "voice_btn": "🔊 AI आवाज (उत्तर ऐका)",
    },
}


# =========================
# HOSPITAL NEO-BRUTALISM 3D THEME & RESPONSIVE CSS
# =========================
st.markdown(
    """
<style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    :root {
        --paper: #F4F1EA;
        --ink: #0B0B0F;
        --white: #FFFFFF;
        --yellow: #FFE600;
        --cyan: #00E5FF;
        --mint: #4ADE80;
        --coral: #FF5A5F;
        --violet: #C4B5FD;
        --border: 3px solid #000000;
        --shadow: 6px 6px 0px #000000;
    }

    .stApp {
        background-color: var(--paper) !important;
        background-image:
            linear-gradient(to right, rgba(0, 0, 0, 0.06) 1px, transparent 1px),
            linear-gradient(to bottom, rgba(0, 0, 0, 0.06) 1px, transparent 1px);
        background-size: 32px 32px;
        color: var(--ink) !important;
        font-family: 'Space Grotesk', 'Inter', system-ui, -apple-system, sans-serif;
    }

    .stApp p, .stApp span, .stApp label, .stApp li,
    .stApp h1, .stApp h2, .stApp h3, .stApp h4,
    [data-testid="stMarkdownContainer"] {
        color: var(--ink);
    }

    .stApp code {
        background: var(--yellow) !important;
        color: #000000 !important;
        border: 1.5px solid #000000 !important;
        border-radius: 0px !important;
        padding: 0.1rem 0.35rem !important;
        font-weight: 700 !important;
    }

    .main .block-container {
        max-width: 1140px;
        padding: 1.25rem 1.5rem 4rem 1.5rem;
    }

    /* =========================
       BRUTALIST SIDEBAR & SELECTBOXES
       ========================= */
    [data-testid="stSidebar"] {
        background-color: #FFFDF7 !important;
        border-right: 4px solid #000000 !important;
    }

    [data-testid="stSidebar"] * {
        color: #000000 !important;
    }

    [data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        border: 3px solid #000000 !important;
        border-radius: 0px !important;
        box-shadow: 3px 3px 0px #000000 !important;
        color: #000000 !important;
        font-weight: 700 !important;
    }

    [data-baseweb="select"] span,
    [data-baseweb="select"] div,
    [data-baseweb="select"] svg {
        color: #000000 !important;
        fill: #000000 !important;
    }

    [data-baseweb="popover"] > div,
    [role="listbox"] {
        background-color: #FFFFFF !important;
        border: 3px solid #000000 !important;
        border-radius: 0px !important;
        box-shadow: 5px 5px 0px #000000 !important;
        color: #000000 !important;
    }

    [role="option"] {
        background-color: #FFFFFF !important;
        color: #000000 !important;
        font-weight: 700 !important;
    }

    [role="option"]:hover,
    [role="option"][aria-selected="true"] {
        background-color: #FFE600 !important;
        color: #000000 !important;
    }

    [data-testid="stPopover"] button {
        background-color: #FFFFFF !important;
        border: 3px solid #000000 !important;
        border-radius: 0px !important;
        box-shadow: 4px 4px 0px #000000 !important;
        color: #000000 !important;
        font-weight: 800 !important;
    }

    [data-testid="stPopover"] button:hover {
        background-color: #FFE600 !important;
    }

    [data-baseweb="tooltip"] > div,
    [role="tooltip"] {
        background-color: #FFE600 !important;
        color: #000000 !important;
        border: 2.5px solid #000000 !important;
        border-radius: 0px !important;
        box-shadow: 3px 3px 0px #000000 !important;
        font-weight: 800 !important;
    }

    [data-testid="stTextInput"] > div > div {
        background-color: #FFFFFF !important;
        border: 3px solid #000000 !important;
        border-radius: 0px !important;
        box-shadow: 4px 4px 0px #000000 !important;
    }

    [data-testid="stTextInput"] input {
        color: #000000 !important;
        font-weight: 700 !important;
    }

    /* =========================
       BRUTALIST METRICS & EXPANDERS
       ========================= */
    [data-testid="stMetric"] {
        background: var(--white) !important;
        border: 3px solid #000000 !important;
        border-radius: 0px !important;
        padding: 0.75rem 0.9rem !important;
        box-shadow: 4px 4px 0px #000000 !important;
    }

    [data-testid="stMetricLabel"] p {
        font-size: 0.76rem !important;
        font-weight: 800 !important;
        text-transform: uppercase !important;
        letter-spacing: 0.04em !important;
        color: #111827 !important;
    }

    [data-testid="stMetricValue"] {
        font-weight: 900 !important;
        color: #000000 !important;
    }

    [data-testid="stMetricDelta"] {
        font-weight: 800 !important;
        background: var(--mint) !important;
        color: #000000 !important;
        border: 1.5px solid #000000 !important;
        padding: 0.08rem 0.4rem !important;
        width: fit-content !important;
    }

    [data-testid="stExpander"] {
        background: var(--white) !important;
        border: 3px solid #000000 !important;
        border-radius: 0px !important;
        box-shadow: 5px 5px 0px #000000 !important;
    }

    /* =========================
       HOSPITAL TOP COMMAND BAR
       ========================= */
    .hospital-topbar {
        background: var(--yellow);
        border: 3.5px solid #000000;
        border-radius: 0px;
        padding: 1rem 1.35rem;
        margin-bottom: 1.1rem;
        box-shadow: 7px 7px 0px #000000;
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.85rem;
    }

    .hospital-brand {
        display: flex;
        align-items: center;
        gap: 0.85rem;
    }

    .hospital-badge-icon {
        width: 46px;
        height: 46px;
        border-radius: 0px;
        background: var(--cyan);
        border: 3px solid #000000;
        box-shadow: 3px 3px 0px #000000;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.4rem;
        flex-shrink: 0;
    }

    .hospital-title {
        font-size: clamp(1.1rem, 2.3vw, 1.5rem);
        font-weight: 900;
        text-transform: uppercase;
        letter-spacing: -0.02em;
        color: #000000 !important;
        margin: 0;
        line-height: 1.1;
    }

    .hospital-sub {
        font-size: clamp(0.74rem, 1.3vw, 0.84rem);
        font-weight: 700;
        color: #111827 !important;
        margin: 0.2rem 0 0 0;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }

    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        align-items: center;
    }

    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.26rem 0.65rem;
        border-radius: 0px;
        font-size: 0.74rem;
        font-weight: 800;
        text-transform: uppercase;
        background: var(--white);
        border: 2.5px solid #000000;
        box-shadow: 3px 3px 0px #000000;
        color: #000000 !important;
        white-space: nowrap;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }

    .pill-ok {
        background: var(--mint);
    }

    .pill-warn {
        background: var(--coral);
        color: #FFFFFF !important;
    }

    .vital-dot {
        width: 9px;
        height: 9px;
        border-radius: 0px;
        background: #000000;
        display: inline-block;
        animation: vitalBlink 1.1s steps(2, start) infinite;
    }

    /* =========================
       CENTERPIECE 3D BRUTALIST LOADER
       ========================= */
    .helix-centerpiece-stage {
        position: relative;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        text-align: center;
        padding: 2.6rem 1.4rem 1.85rem 1.4rem;
        margin: 0.5rem auto 1.35rem auto;
        border-radius: 0px;
        background: var(--white);
        border: 4px solid #000000;
        box-shadow: 10px 10px 0px #000000;
        overflow: hidden;
    }

    .helix-centerpiece-stage::before {
        content: "";
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 14px;
        background: repeating-linear-gradient(
            -45deg,
            #FFE600,
            #FFE600 12px,
            #000000 12px,
            #000000 24px
        );
        border-bottom: 3px solid #000000;
    }

    .cube-3d-viewport {
        position: relative;
        width: 156px;
        height: 156px;
        perspective: 900px;
        display: flex;
        align-items: center;
        justify-content: center;
        margin-bottom: 0.5rem;
    }

    .brutal-orbit-frame {
        position: absolute;
        inset: 8px;
        border: 3px dashed #000000;
        transform-style: preserve-3d;
        animation: frameSpinA 5.5s linear infinite;
        pointer-events: none;
    }

    .brutal-orbit-frame.f2 {
        inset: 18px;
        border: 3px solid #00E5FF;
        box-shadow: 0 0 0 2px #000000;
        animation: frameSpinB 4.2s linear infinite;
    }

    .brutal-cube-3d {
        position: relative;
        width: 74px;
        height: 74px;
        transform-style: preserve-3d;
        animation: cubeRotate3D 6.5s linear infinite;
    }

    .helix-centerpiece-stage.hyper .brutal-cube-3d {
        animation-duration: 2.4s;
    }
    .helix-centerpiece-stage.hyper .brutal-orbit-frame {
        animation-duration: 2.2s;
    }
    .helix-centerpiece-stage.hyper .brutal-orbit-frame.f2 {
        animation-duration: 1.8s;
    }

    .cube-face {
        position: absolute;
        width: 74px;
        height: 74px;
        border: 3.5px solid #000000;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 900;
        font-size: 1.65rem;
        color: #000000;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        backface-visibility: visible;
    }

    .face-front  { background: #00E5FF; transform: rotateY(0deg) translateZ(37px); }
    .face-back   { background: #FFE600; transform: rotateY(180deg) translateZ(37px); }
    .face-right  { background: #4ADE80; transform: rotateY(90deg) translateZ(37px); }
    .face-left   { background: #FF5A5F; color: #FFFFFF; transform: rotateY(-90deg) translateZ(37px); }
    .face-top    { background: #FFFFFF; transform: rotateX(90deg) translateZ(37px); }
    .face-bottom { background: #C4B5FD; transform: rotateX(-90deg) translateZ(37px); }

    .stage-floor-shadow {
        width: 96px;
        height: 12px;
        background: #000000;
        margin-bottom: 0.7rem;
        animation: brutalShadow 3.2s ease-in-out infinite;
    }

    .center-ecg-svg {
        width: min(290px, 84%);
        height: 30px;
        margin: 0.1rem auto 0.55rem auto;
        display: block;
    }

    .center-ecg-path {
        fill: none;
        stroke: #FF2E2E;
        stroke-width: 3.2;
        stroke-linecap: square;
        stroke-linejoin: miter;
        stroke-dasharray: 280;
        stroke-dashoffset: 280;
        animation: ecgSweep 1.6s linear infinite;
    }

    .helix-main-name {
        font-size: clamp(1.6rem, 4.6vw, 2.55rem);
        font-weight: 900;
        text-transform: uppercase;
        letter-spacing: -0.03em;
        color: #000000 !important;
        background: var(--cyan);
        border: 3.5px solid #000000;
        box-shadow: 5px 5px 0px #000000;
        padding: 0.28rem 1rem;
        margin: 0.15rem 0 0 0;
        line-height: 1.1;
    }

    .helix-role-tag {
        display: inline-block;
        margin-top: 0.65rem;
        padding: 0.25rem 0.85rem;
        border-radius: 0px;
        font-size: 0.76rem;
        font-weight: 900;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #FFE600 !important;
        background: #000000;
        border: 2px solid #000000;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }

    .helix-center-sub {
        max-width: 580px;
        font-size: clamp(0.84rem, 1.8vw, 0.96rem);
        font-weight: 600;
        color: #111827 !important;
        margin: 0.6rem auto 0 auto;
        line-height: 1.45;
    }

    /* =========================
       BRUTALIST CARDS & SOURCES
       ========================= */
    .glass-box {
        background: var(--white);
        border: 3px solid #000000;
        border-radius: 0px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.9rem;
        box-shadow: 5px 5px 0px #000000;
        color: #000000 !important;
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }

    .glass-box:hover {
        transform: translate(-2px, -2px);
        box-shadow: 7px 7px 0px #000000;
    }

    .source-card {
        background: #FFFDF7;
        border: 2.5px solid #000000;
        border-left: 8px solid #00E5FF;
        border-radius: 0px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.7rem;
        box-shadow: 4px 4px 0px #000000;
        color: #000000 !important;
    }

    /* =========================
       BRUTALIST CHAT, TABS & BUTTONS
       ========================= */
    .stChatMessage {
        background: var(--white) !important;
        border: 3px solid #000000 !important;
        border-radius: 0px !important;
        padding: 1rem 1.15rem !important;
        margin-bottom: 0.9rem !important;
        box-shadow: 6px 6px 0px #000000 !important;
        color: #000000 !important;
    }

    [data-testid="chatAvatarIcon-user"] {
        background: var(--yellow) !important;
        color: #000000 !important;
        border: 2.5px solid #000000 !important;
        border-radius: 0px !important;
    }

    [data-testid="chatAvatarIcon-assistant"] {
        background: var(--cyan) !important;
        color: #000000 !important;
        border: 2.5px solid #000000 !important;
        border-radius: 0px !important;
    }

    .stChatInputContainer > div,
    [data-testid="stChatInput"] > div {
        background: var(--white) !important;
        border: 3px solid #000000 !important;
        border-radius: 0px !important;
        box-shadow: 5px 5px 0px #000000 !important;
    }

    [data-testid="stChatInput"] div,
    [data-testid="stChatInput"] textarea {
        background-color: #FFFFFF !important;
        color: #000000 !important;
        font-weight: 600 !important;
    }

    [data-testid="stChatInput"] textarea::placeholder {
        color: #4B5563 !important;
        opacity: 1 !important;
    }

    [data-testid="stChatInput"] button {
        background-color: var(--yellow) !important;
        color: #000000 !important;
        border: 2px solid #000000 !important;
        border-radius: 0px !important;
        margin: 4px !important;
        min-height: 36px !important;
        min-width: 36px !important;
    }

    [data-testid="stChatInput"] button:hover {
        background-color: var(--cyan) !important;
    }

    [data-testid="stChatInput"] button svg {
        color: #000000 !important;
        fill: currentColor !important;
    }

    .study-notice-banner {
        background: #FFE600;
        border: 3px solid #000000;
        box-shadow: 5px 5px 0px #000000;
        padding: 0.7rem 1rem;
        margin-bottom: 0.9rem;
        color: #000000 !important;
        font-weight: 800;
        font-size: clamp(0.78rem, 1.5vw, 0.9rem);
        line-height: 1.4;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 0.55rem;
        background: transparent;
        padding: 0.25rem 0 0.55rem 0;
        border: none;
        overflow-x: auto;
        scrollbar-width: none;
    }

    .stTabs [data-baseweb="tab"] {
        border-radius: 0px !important;
        border: 3px solid #000000 !important;
        background: var(--white) !important;
        color: #000000 !important;
        padding: 0.5rem 1.05rem !important;
        font-weight: 800 !important;
        text-transform: uppercase;
        white-space: nowrap;
        min-height: 44px;
        box-shadow: 4px 4px 0px #000000 !important;
    }

    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        background: var(--yellow) !important;
        transform: translate(-1px, -1px);
        box-shadow: 6px 6px 0px #000000 !important;
    }

    .stTabs [data-baseweb="tab-highlight"] {
        display: none !important;
    }

    .stButton > button, .stDownloadButton > button {
        border-radius: 0px !important;
        min-height: 44px !important;
        border: 3px solid #000000 !important;
        background: var(--white) !important;
        color: #000000 !important;
        font-weight: 800 !important;
        box-shadow: 4px 4px 0px #000000 !important;
        transition: transform 0.12s ease, box-shadow 0.12s ease !important;
    }

    .stButton > button:hover, .stDownloadButton > button:hover {
        transform: translate(-2px, -2px);
        background: var(--cyan) !important;
        box-shadow: 6px 6px 0px #000000 !important;
    }

    .stButton > button:active {
        transform: translate(3px, 3px);
        box-shadow: 1px 1px 0px #000000 !important;
    }

    .stButton > button[kind="primary"] {
        background: var(--yellow) !important;
        color: #000000 !important;
        font-weight: 900 !important;
        text-transform: uppercase;
    }

    /* =========================
       KEYFRAMES
       ========================= */
    @keyframes vitalBlink {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.15; }
    }

    @keyframes cubeRotate3D {
        0%   { transform: rotateX(-22deg) rotateY(0deg) rotateZ(0deg); }
        50%  { transform: rotateX(22deg) rotateY(180deg) rotateZ(10deg); }
        100% { transform: rotateX(-22deg) rotateY(360deg) rotateZ(0deg); }
    }

    @keyframes frameSpinA {
        0%   { transform: rotateX(64deg) rotateY(-18deg) rotateZ(0deg); }
        100% { transform: rotateX(64deg) rotateY(-18deg) rotateZ(360deg); }
    }

    @keyframes frameSpinB {
        0%   { transform: rotateX(-52deg) rotateY(36deg) rotateZ(0deg); }
        100% { transform: rotateX(-52deg) rotateY(36deg) rotateZ(-360deg); }
    }

    @keyframes brutalShadow {
        0%, 100% { transform: scaleX(1); }
        50% { transform: scaleX(0.82); }
    }

    @keyframes ecgSweep {
        0%   { stroke-dashoffset: 280; }
        100% { stroke-dashoffset: -280; }
    }

    /* =========================
       MOBILE RESPONSIVE BREAKPOINTS
       ========================= */
    @media (max-width: 768px) {
        .main .block-container {
            padding: 0.7rem 0.65rem 3.5rem 0.65rem !important;
        }
        .hospital-topbar {
            padding: 0.85rem 0.95rem;
            box-shadow: 5px 5px 0px #000000;
        }
        .helix-centerpiece-stage {
            padding: 2.1rem 0.9rem 1.35rem 0.9rem;
            box-shadow: 7px 7px 0px #000000;
        }
        .cube-3d-viewport {
            width: 126px;
            height: 126px;
        }
        .brutal-cube-3d, .cube-face {
            width: 58px;
            height: 58px;
            font-size: 1.3rem;
        }
        .face-front  { transform: rotateY(0deg) translateZ(29px); }
        .face-back   { transform: rotateY(180deg) translateZ(29px); }
        .face-right  { transform: rotateY(90deg) translateZ(29px); }
        .face-left   { transform: rotateY(-90deg) translateZ(29px); }
        .face-top    { transform: rotateX(90deg) translateZ(29px); }
        .face-bottom { transform: rotateX(-90deg) translateZ(29px); }
        .stTabs [data-baseweb="tab"] {
            padding: 0.42rem 0.75rem !important;
            font-size: 0.8rem !important;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.25rem !important;
        }
    }

    @media (max-width: 480px) {
        .status-pill {
            font-size: 0.68rem;
            padding: 0.2rem 0.5rem;
            box-shadow: 2px 2px 0px #000000;
        }
        .hospital-badge-icon {
            width: 38px;
            height: 38px;
            font-size: 1.15rem;
        }
        .helix-main-name {
            padding: 0.22rem 0.7rem;
            box-shadow: 4px 4px 0px #000000;
        }
        .stChatMessage {
            padding: 0.78rem 0.85rem !important;
            box-shadow: 4px 4px 0px #000000 !important;
        }
    }
</style>
""",
    unsafe_allow_html=True,
)


def render_helix_centerpiece_3d(
    subtitle: str,
    badge: str = "Hospital AI Neural Core",
    hyper: bool = False,
) -> str:
    """Render the Brutalist 3D isometric hospital cube centerpiece with 'Helix the Chatbot' downside."""
    stage_cls = "helix-centerpiece-stage hyper" if hyper else "helix-centerpiece-stage"
    safe_sub = html.escape(subtitle)
    safe_badge = html.escape(badge)
    return (
        f'<div class="{stage_cls}" role="region" aria-label="Helix the Chatbot 3D Centerpiece">'
        '<div class="cube-3d-viewport">'
        '<div class="brutal-orbit-frame"></div>'
        '<div class="brutal-orbit-frame f2"></div>'
        '<div class="brutal-cube-3d">'
        '<div class="cube-face face-front">+</div>'
        '<div class="cube-face face-back">+</div>'
        '<div class="cube-face face-right">AI</div>'
        '<div class="cube-face face-left">3D</div>'
        '<div class="cube-face face-top">⚕</div>'
        '<div class="cube-face face-bottom">RX</div>'
        "</div>"
        "</div>"
        '<div class="stage-floor-shadow"></div>'
        '<svg class="center-ecg-svg" viewBox="0 0 280 28" preserveAspectRatio="none">'
        '<polyline class="center-ecg-path" points="0,14 60,14 72,14 80,4 88,24 96,2 104,26 112,14 136,14 166,14 178,14 186,6 194,22 202,4 210,24 218,14 280,14" />'
        "</svg>"
        '<h2 class="helix-main-name">Helix the Chatbot</h2>'
        f'<span class="helix-role-tag">{safe_badge}</span>'
        f'<p class="helix-center-sub">{safe_sub}</p>'
        "</div>"
    )


# =========================
# CACHED ENGINE LOADER
# =========================
@st.cache_resource(show_spinner=False)
def get_retriever() -> AdvancedMedicalRetriever:
    return AdvancedMedicalRetriever(use_reranker=True)


def load_saved_eval_results() -> Dict[str, Any] | None:
    p = Path(DEFAULT_RESULTS_PATH)
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def encode_image(uploaded_file) -> str:
    return base64.b64encode(uploaded_file.getvalue()).decode("utf-8")


def render_trace_expander(trace: Dict[str, Any]) -> None:
    """Render cited sources publicly, and full retrieval/re-ranking/accuracy metrics only when admin is unlocked."""
    if not st.session_state.admin_unlocked:
        with st.expander("📚 View Cited Medical Sources"):
            for ch in trace["chunks"]:
                safe_src = html.escape(str(ch["source"]))
                safe_page = html.escape(str(ch["page"]))
                safe_content = html.escape(str(ch["content"]))
                st.markdown(
                    (
                        '<div class="source-card">'
                        f'<strong>#{ch["rank"]} {safe_src}</strong> (Page {safe_page})<br/>'
                        f'<span style="font-size:0.9rem; color:#000000;">{safe_content}</span>'
                        "</div>"
                    ),
                    unsafe_allow_html=True,
                )
        return

    with st.expander("🔍 Retrieval, Re-Ranking & Groundedness Trace"):
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Mode", trace["mode"].upper())
        m2.metric("Retrieval + ReRank", f"{trace['retrieval_ms'] + trace['rerank_ms']:.1f} ms")
        m3.metric("Context Relevance", f"{trace['context_relevance']*100:.1f}%")
        m4.metric("Groundedness", f"{trace['groundedness']*100:.1f}%")
        if trace.get("expanded_query") and trace["expanded_query"] != trace.get("original_query"):
            st.caption(f"**Expanded Query:** `{trace['expanded_query']}`")
        for ch in trace["chunks"]:
            safe_src = html.escape(str(ch["source"]))
            safe_page = html.escape(str(ch["page"]))
            safe_content = html.escape(str(ch["content"]))
            score_line = (
                f"Re-Rank: <strong>{ch['rerank_score']}</strong> | "
                f"Dense: {ch['dense_score']} | "
                f"BM25: {ch['bm25_score']} | "
                f"RRF: {ch['rrf_score']}"
            )
            st.markdown(
                (
                    '<div class="source-card">'
                    f'<strong>#{ch["rank"]} {safe_src}</strong> (Page {safe_page})<br/>'
                    f'<small style="color:#111827; font-weight:700;">{score_line}</small><br/>'
                    f'<span style="font-size:0.9rem; color:#000000;">{safe_content}</span>'
                    "</div>"
                ),
                unsafe_allow_html=True,
            )


def render_admin_password_gate(section_key: str, section_title: str) -> bool:
    """Require the admin password to view Evaluation Lab and Pipeline Architecture tabs."""
    if st.session_state.admin_unlocked:
        bar_l, bar_r = st.columns([4, 1.2])
        bar_l.caption(f"🔓 **Admin Mode Active** — Viewing protected `{section_title}`")
        if bar_r.button("🔒 Lock Admin Tabs", key=f"lock_btn_{section_key}", use_container_width=True):
            st.session_state.admin_unlocked = False
            st.rerun()
        return True

    st.markdown(
        (
            '<div class="glass-box" style="background:#FFE600;">'
            f'<h3 style="margin:0 0 0.25rem 0; font-weight:900;">🔒 RESTRICTED ACCESS // {html.escape(section_title.upper())}</h3>'
            '<p style="margin:0; font-weight:700;">This section contains internal RAG accuracy benchmarks, evaluation metrics, and pipeline tuning. Enter the owner password to unlock.</p>'
            "</div>"
        ),
        unsafe_allow_html=True,
    )
    with st.form(f"admin_unlock_form_{section_key}"):
        pwd = st.text_input(
            "Admin Password",
            type="password",
            placeholder="Enter password to unlock Evaluation & Pipeline...",
            key=f"pwd_input_{section_key}",
        )
        submit_unlock = st.form_submit_button("🔓 Unlock Protected Section", type="primary", use_container_width=True)
        if submit_unlock:
            entered_hash = hashlib.sha256(pwd.strip().encode("utf-8")).hexdigest()
            if hmac.compare_digest(entered_hash, ADMIN_PASSWORD_HASH):
                st.session_state.admin_unlocked = True
                st.rerun()
            else:
                st.error("❌ Incorrect password. Access denied.")
    return False


def render_assistant_actions(msg_idx: int, message: Dict[str, Any]) -> None:
    """Render AI Voice Read-Aloud button and instant EN / HI / MR translation buttons under an assistant message."""
    msg_lang = message.get("lang", st.session_state.language)
    lang_code = SUPPORTED_LANGUAGES.get(msg_lang, SUPPORTED_LANGUAGES["English"])["code"]
    voice_label = UI_COPY.get(st.session_state.language, UI_COPY["English"])["voice_btn"]

    c_voice, c_en, c_hi, c_mr = st.columns([2.2, 0.9, 0.9, 0.9])
    if c_voice.button(voice_label, key=f"tts_btn_{msg_idx}", use_container_width=True):
        cache_key = (msg_idx, lang_code)
        if cache_key not in st.session_state.tts_audio_cache:
            try:
                st.session_state.tts_audio_cache[cache_key] = synthesize_speech_mp3(
                    message["content"], lang_code=lang_code
                )
            except Exception as exc:
                st.error(f"Voice synthesis error: {exc}")
        st.session_state.active_tts_idx = msg_idx

    for col_widget, target_lang, btn_text in [
        (c_en, "English", "🌐 EN"),
        (c_hi, "Hindi", "🌐 हिं"),
        (c_mr, "Marathi", "🌐 म"),
    ]:
        is_current = msg_lang == target_lang
        if col_widget.button(
            btn_text,
            key=f"tr_{target_lang}_{msg_idx}",
            type="primary" if is_current else "secondary",
            use_container_width=True,
        ):
            if not is_current:
                try:
                    with st.spinner(f"Translating to {target_lang}..."):
                        translated = translate_medical_answer(
                            message["content"],
                            target_language=target_lang,
                            preferred_model=st.session_state.llm_model,
                        )
                    st.session_state.messages[msg_idx]["content"] = translated
                    st.session_state.messages[msg_idx]["lang"] = target_lang
                    # Drop stale audio cache for this message so voice matches new language
                    st.session_state.tts_audio_cache = {
                        k: v for k, v in st.session_state.tts_audio_cache.items() if k[0] != msg_idx
                    }
                    st.rerun()
                except Exception as exc:
                    st.error(f"Translation error: {exc}")

    cache_key = (msg_idx, lang_code)
    if st.session_state.active_tts_idx == msg_idx and cache_key in st.session_state.tts_audio_cache:
        st.audio(st.session_state.tts_audio_cache[cache_key], format="audio/mp3", autoplay=True)


# =========================
# STARTUP CENTERPIECE LOADER & SIDEBAR
# =========================
api_status = get_api_status()
init_loader_slot = st.empty()
init_loader_slot.markdown(
    render_helix_centerpiece_3d(
        subtitle="Initializing FAISS vector memory, BM25 lexical index & Cross-Encoder clinical re-ranker...",
        badge="Hospital AI Booting",
        hyper=True,
    ),
    unsafe_allow_html=True,
)
retriever = get_retriever()
init_loader_slot.empty()

with st.sidebar:
    st.markdown("## 🏥 Helix Hospital AI")
    st.caption("Clinical Decision & Diagnostic RAG Unit")
    st.divider()

    st.markdown("### 🔌 Hospital Systems (`.env`)")
    st.write(f"- Groq LLM & Whisper: {'✅ Online' if api_status['GROQ_API_KEY'] else '⚠️ Offline'}")
    st.write(f"- Gemini Vision: {'✅ Online' if api_status['GOOGLE_API_KEY'] else '⚠️ Offline'}")

    st.divider()
    st.markdown("### 🎛️ Clinical Controls")
    st.session_state.language = st.selectbox(
        "🌐 Answer Language",
        options=list(SUPPORTED_LANGUAGES.keys()),
        format_func=lambda l: SUPPORTED_LANGUAGES[l]["native"],
        index=list(SUPPORTED_LANGUAGES.keys()).index(st.session_state.language),
    )
    st.session_state.persona = st.selectbox(
        "Response Style",
        ["Doctor Mode (Clinical, technical)", "Patient Mode (Simple, reassuring)"],
        index=0 if "Doctor" in st.session_state.persona else 1,
    )
    if st.session_state.admin_unlocked:
        mode_labels = {
            "advanced": "Advanced (Hybrid + Re-Rank)",
            "hybrid": "Hybrid (FAISS + BM25)",
            "naive": "Naive (FAISS Dense)",
        }
        st.session_state.retrieval_mode = st.selectbox(
            "Retrieval Strategy",
            options=list(mode_labels.keys()),
            format_func=lambda m: mode_labels[m],
            index=list(mode_labels.keys()).index(st.session_state.retrieval_mode),
        )
        model_choices = GROQ_MODEL_FALLBACKS + [DEFAULT_GEMINI_VISION_MODEL]
        st.session_state.llm_model = st.selectbox(
            "Chat LLM Model",
            options=model_choices,
            index=model_choices.index(st.session_state.llm_model) if st.session_state.llm_model in model_choices else 0,
        )
        st.session_state.top_k = st.slider("Top-K Evidence Chunks", 3, 8, st.session_state.top_k)

    st.divider()
    st.markdown("### 📈 Ward Telemetry")
    c_a, c_b = st.columns(2)
    c_a.metric("Consults", st.session_state.questions_asked)
    c_b.metric("Scans", st.session_state.images_analyzed)
    if st.session_state.admin_unlocked:
        st.metric("Medical Chunks", f"{len(retriever.doc_ids):,}")

    if st.session_state.messages:
        chat_history = "\n\n".join(
            [f"**{m['role'].capitalize()}**: {m['content']}" for m in st.session_state.messages]
        )
        st.download_button(
            "📄 Export Report (.md)",
            data=chat_history,
            file_name="helix_medical_report.md",
            mime="text/markdown",
            use_container_width=True,
        )
        if st.button("🗑️ New Consultation", use_container_width=True):
            st.session_state.messages = []
            st.session_state.tts_audio_cache = {}
            st.session_state.active_tts_idx = None
            st.rerun()


# =========================
# STUDY PROJECT NOTIFICATION & TOP COMMAND BAR
# =========================
st.markdown(
    '<div class="study-notice-banner">📢 NOTICE: This project is only for the student project, not for the official government or any type of guaranteed project. This is only for study purpose.</div>',
    unsafe_allow_html=True,
)

groq_pill = "pill-ok" if api_status["GROQ_API_KEY"] else "pill-warn"
gemini_pill = "pill-ok" if api_status["GOOGLE_API_KEY"] else "pill-warn"
rerank_pill = "pill-ok" if retriever.reranker_loaded else "pill-warn"

admin_pills = (
    f'<span class="status-pill pill-ok">📚 {len(retriever.doc_ids):,} Chunks</span>'
    f'<span class="status-pill {rerank_pill}">🎯 Re-Ranker</span>'
    if st.session_state.admin_unlocked
    else ""
)

st.markdown(
    (
        '<div class="hospital-topbar">'
        '<div class="hospital-brand">'
        '<div class="hospital-badge-icon">🏥</div>'
        '<div>'
        '<h1 class="hospital-title">Helix Hospital Command Center</h1>'
        '<p class="hospital-sub">Multilingual Clinical AI • Voice &amp; Vision Diagnostics</p>'
        '</div>'
        '</div>'
        '<div class="pill-row">'
        '<span class="status-pill pill-ok"><span class="vital-dot"></span> Triage Ready</span>'
        f"{admin_pills}"
        f'<span class="status-pill {groq_pill}">⚡ LLM</span>'
        f'<span class="status-pill {gemini_pill}">🩻 Vision</span>'
        '</div>'
        '</div>'
    ),
    unsafe_allow_html=True,
)


# =========================
# MAIN NAVIGATION TABS
# =========================
eval_tab_label = "📊 Evaluation Lab" if st.session_state.admin_unlocked else "🔒 Evaluation Lab"
pipe_tab_label = "⚙️ Pipeline & 3D Core" if st.session_state.admin_unlocked else "🔒 Pipeline & 3D Core"
tab_chat, tab_eval, tab_config = st.tabs(
    ["💬 Clinical Chat", eval_tab_label, pipe_tab_label]
)


# =====================================================================
# TAB 1: CLINICAL RAG CHAT
# =====================================================================
with tab_chat:
    # Brutalist 3-Language Quick Switcher Bar
    l_cols = st.columns([1.2, 1, 1, 1])
    l_cols[0].markdown("**🌐 Language / भाषा:**")
    for col_btn, lang_key, label_txt in [
        (l_cols[1], "English", "English"),
        (l_cols[2], "Hindi", "हिन्दी (Hindi)"),
        (l_cols[3], "Marathi", "मराठी (Marathi)"),
    ]:
        if col_btn.button(
            label_txt,
            key=f"lang_bar_{lang_key}",
            type="primary" if st.session_state.language == lang_key else "secondary",
            use_container_width=True,
        ):
            st.session_state.language = lang_key
            st.rerun()

    active_copy = UI_COPY.get(st.session_state.language, UI_COPY["English"])

    # Centerpiece 3D Welcome Stage on landing (before first message)
    if not st.session_state.messages:
        st.markdown(
            render_helix_centerpiece_3d(
                subtitle=active_copy["welcome_sub"],
                badge=f"Hospital AI • {SUPPORTED_LANGUAGES[st.session_state.language]['native']}",
                hyper=False,
            ),
            unsafe_allow_html=True,
        )

        st.markdown(active_copy["quick_title"])
        sample_queries = active_copy["samples"]
        q_cols = st.columns(2)
        for idx, sq in enumerate(sample_queries):
            if q_cols[idx % 2].button(sq, key=f"sample_{st.session_state.language}_{idx}", use_container_width=True):
                st.session_state.pending_prompt = sq
                st.rerun()

    # Render chat history
    for idx, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                render_assistant_actions(idx, message)
            trace = message.get("trace")
            if trace:
                render_trace_expander(trace)

    with st.popover("🎙️ Voice Consultation (Whisper)"):
        audio_file = st.audio_input("Record your medical question", key="voice_rec")

    chat_input_val = st.chat_input(
        active_copy["chat_placeholder"],
        accept_file="multiple",
        file_type=["png", "jpg", "jpeg"],
    )

    user_text = None
    uploaded_files: List[Any] = []

    if st.session_state.pending_prompt:
        user_text = st.session_state.pending_prompt
        st.session_state.pending_prompt = None
    elif chat_input_val:
        user_text = chat_input_val.text
        uploaded_files = chat_input_val.get("files", [])

    if audio_file is not None:
        audio_bytes = audio_file.getvalue()
        audio_hash = hash(audio_bytes)
        if audio_hash == st.session_state.last_audio_hash:
            audio_file = None
        else:
            st.session_state.last_audio_hash = audio_hash

    if user_text or uploaded_files or audio_file is not None:
        st.session_state.questions_asked += 1

        if audio_file is not None:
            groq_client = load_groq_client()
            if groq_client is None:
                st.warning("`GROQ_API_KEY` is required in `.env` for voice transcription.")
                st.stop()
            voice_loader = st.empty()
            voice_loader.markdown(
                render_helix_centerpiece_3d(
                    subtitle="Transcribing clinical audio via Whisper Large v3 Turbo...",
                    badge="Voice Triage Processing",
                    hyper=True,
                ),
                unsafe_allow_html=True,
            )
            active_lang_code = SUPPORTED_LANGUAGES[st.session_state.language]["code"]
            transcription = groq_client.audio.transcriptions.create(
                file=("audio.wav", audio_file.getvalue()),
                model="whisper-large-v3-turbo",
                language=active_lang_code,
            )
            voice_loader.empty()
            user_text = transcription.text if transcription.text else user_text

        with st.chat_message("user"):
            if user_text:
                st.markdown(user_text)
                st.session_state.messages.append({"role": "user", "content": user_text})
            if uploaded_files:
                cols = st.columns(len(uploaded_files))
                for idx, uf in enumerate(uploaded_files):
                    cols[idx].image(uf, width=240, caption=uf.name)
                st.session_state.images_analyzed += len(uploaded_files)
                filenames = ", ".join(uf.name for uf in uploaded_files)
                st.session_state.messages.append({"role": "user", "content": f"*[Uploaded Images: {filenames}]*"})
                if not user_text:
                    user_text = (
                        "Please compare these medical images and highlight any differences or progression."
                        if len(uploaded_files) > 1
                        else "Please analyze this medical image."
                    )

        with st.chat_message("assistant"):
            try:
                if uploaded_files:
                    vision_llm = load_gemini_llm(DEFAULT_GEMINI_VISION_MODEL)
                    if vision_llm is None:
                        st.warning("`GOOGLE_API_KEY` is missing in `.env` for image analysis.")
                    else:
                        vision_loader = st.empty()
                        vision_loader.markdown(
                            render_helix_centerpiece_3d(
                                subtitle="Scanning uploaded radiography / medical imagery with Gemini 2.5 Flash Vision...",
                                badge="3D Radiology Scan",
                                hyper=True,
                            ),
                            unsafe_allow_html=True,
                        )
                        lang_inst = SUPPORTED_LANGUAGES[st.session_state.language]["prompt_instruction"]
                        content = [
                            {
                                "type": "text",
                                "text": (
                                    f"Respond in this style: {st.session_state.persona}. "
                                    f"Write your ENTIRE response in {lang_inst}. "
                                    f"Provide 3 Suggested Follow-ups in {lang_inst} at the end.\n\n{user_text}"
                                ),
                            }
                        ]
                        for uf in uploaded_files:
                            b64 = encode_image(uf)
                            content.append(
                                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
                            )
                        resp = vision_llm.invoke([HumanMessage(content=content)])
                        vision_loader.empty()
                        answer = extract_text_content(resp.content)
                        st.markdown(answer)
                        st.session_state.estimated_tokens += len(answer.split()) * 2
                        st.session_state.messages.append(
                            {"role": "assistant", "content": answer, "lang": st.session_state.language}
                        )
                        new_idx = len(st.session_state.messages) - 1
                        render_assistant_actions(new_idx, st.session_state.messages[new_idx])
                else:
                    if not get_api_status()["GROQ_API_KEY"] and not get_api_status()["GOOGLE_API_KEY"]:
                        st.warning("Add `GROQ_API_KEY` or `GOOGLE_API_KEY` to `.env` to enable live clinical responses.")
                        preview_chunks, _ = retriever.retrieve(
                            query=user_text,
                            mode=st.session_state.retrieval_mode,
                            top_k=st.session_state.top_k,
                            candidate_k=st.session_state.candidate_k,
                            dense_weight=st.session_state.dense_weight,
                            use_query_expansion=st.session_state.use_query_expansion,
                        )
                        with st.expander("📚 Retrieved & Re-Ranked Evidence Preview (Offline Mode)", expanded=True):
                            for ch in preview_chunks:
                                st.info(
                                    f"**#{ch.final_rank} {ch.source} (Page {ch.page})** | "
                                    f"Re-Rank: {ch.rerank_score} | Dense: {ch.dense_score} | BM25: {ch.bm25_score}\n\n{ch.content}"
                                )
                    else:
                        rag_loader = st.empty()
                        rag_loader.markdown(
                            render_helix_centerpiece_3d(
                                subtitle="Running Hybrid Search (FAISS + BM25) → Cross-Encoder Re-Ranking → Grounded Synthesis...",
                                badge="Analyzing Clinical Evidence",
                                hyper=True,
                            ),
                            unsafe_allow_html=True,
                        )
                        rag_res = run_rag_query(
                            retriever=retriever,
                            query=user_text,
                            mode=st.session_state.retrieval_mode,
                            persona=st.session_state.persona,
                            top_k=st.session_state.top_k,
                            dense_weight=st.session_state.dense_weight,
                            use_query_expansion=st.session_state.use_query_expansion,
                            groq_model=st.session_state.llm_model,
                            language=st.session_state.language,
                        )
                        rag_loader.empty()
                        st.markdown(rag_res.answer)
                        st.session_state.estimated_tokens += len(rag_res.answer.split()) * 2

                        trace_data = {
                            "mode": rag_res.mode,
                            "original_query": rag_res.original_query,
                            "expanded_query": rag_res.expanded_query,
                            "retrieval_ms": rag_res.retrieval_latency_ms,
                            "rerank_ms": rag_res.rerank_latency_ms,
                            "context_relevance": rag_res.context_relevance,
                            "groundedness": rag_res.groundedness_score,
                            "chunks": [
                                {
                                    "rank": c.final_rank,
                                    "source": c.source,
                                    "page": c.page,
                                    "rerank_score": c.rerank_score,
                                    "dense_score": c.dense_score,
                                    "bm25_score": c.bm25_score,
                                    "rrf_score": c.rrf_score,
                                    "content": c.content,
                                }
                                for c in rag_res.chunks
                            ],
                        }
                        st.session_state.messages.append(
                            {
                                "role": "assistant",
                                "content": rag_res.answer,
                                "lang": st.session_state.language,
                                "trace": trace_data,
                            }
                        )
                        new_idx = len(st.session_state.messages) - 1
                        render_assistant_actions(new_idx, st.session_state.messages[new_idx])
                        render_trace_expander(trace_data)
            except Exception as exc:
                st.error(f"Error processing query: {exc}")

    st.caption("⚕️ *Hospital AI research assistant — always verify clinical decisions with a qualified physician.*")


# =====================================================================
# TAB 2: EVALUATION LAB (PASSWORD PROTECTED)
# =====================================================================
with tab_eval:
    if render_admin_password_gate("eval_gate", "Evaluation Lab"):
        st.markdown("### 📊 RAG Evaluation Lab — Baseline vs Hybrid vs Re-Ranked")
        st.caption(
            "Evaluated across 20 verified clinical benchmark queries spanning Cardiology, Endocrinology, Neurology, Hematology, Pediatrics, Nephrology, and Pharmacology."
        )

        ctrl1, ctrl2, ctrl3 = st.columns([1.2, 2.0, 1.5])
        eval_k = ctrl1.selectbox("Evaluate Top-K", [3, 5, 8], index=1)
        include_llm = ctrl2.checkbox(
            "Include End-to-End LLM Generation + Judge (uses Groq API)",
            value=False,
            disabled=not api_status["GROQ_API_KEY"],
        )
        run_btn = ctrl3.button("🚀 Run Full Benchmark", type="primary", use_container_width=True)

        eval_report = load_saved_eval_results()

        if run_btn:
            bench_loader = st.empty()
            bench_loader.markdown(
                render_helix_centerpiece_3d(
                    subtitle="Benchmarking Naive FAISS vs Hybrid RRF vs Cross-Encoder Re-Ranking across 20 clinical queries...",
                    badge="Running Clinical Benchmark",
                    hyper=True,
                ),
                unsafe_allow_html=True,
            )
            prog = st.progress(0.0, text="Starting evaluation...")
            eval_report = run_evaluation(
                top_k=eval_k,
                run_generation=include_llm,
                max_gen_queries=10,
                retriever=retriever,
                progress_callback=lambda frac, msg: prog.progress(frac, text=msg),
            )
            prog.empty()
            bench_loader.empty()
            st.success(f"Evaluation completed at {eval_report['timestamp']}!")

        if eval_report is None:
            st.info("No saved benchmark found yet. Click **🚀 Run Full Benchmark** above to compute metrics.")
        else:
            summary_df = pd.DataFrame(eval_report["summary"])
            naive_row = summary_df[summary_df["mode"] == "naive"].iloc[0]
            adv_row = summary_df[summary_df["mode"] == "advanced"].iloc[0]

            st.caption(
                f"Last Run: **{eval_report['timestamp']}** | Queries: **{eval_report['num_queries']}** | "
                f"Top-K: **{eval_report['top_k']}** | Reranker: `{eval_report['reranker_model']}`"
            )

            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric(
                "Accuracy (Hit@K)",
                f"{adv_row['accuracy_strict_hit_rate']*100:.1f}%",
                f"{(adv_row['accuracy_strict_hit_rate'] - naive_row['accuracy_strict_hit_rate'])*100:+.1f}% vs Naive",
            )
            k2.metric(
                "Recall@K",
                f"{adv_row['recall_at_k']*100:.1f}%",
                f"{(adv_row['recall_at_k'] - naive_row['recall_at_k'])*100:+.1f}% vs Naive",
            )
            k3.metric(
                "Precision@K",
                f"{adv_row['precision_at_k']*100:.1f}%",
                f"{(adv_row['precision_at_k'] - naive_row['precision_at_k'])*100:+.1f}% vs Naive",
            )
            k4.metric(
                "MRR",
                f"{adv_row['mrr']:.3f}",
                f"{(adv_row['mrr'] - naive_row['mrr']):+.3f} vs Naive",
            )
            k5.metric(
                "Context Fact Recall",
                f"{adv_row['context_fact_recall']*100:.1f}%",
                f"{(adv_row['context_fact_recall'] - naive_row['context_fact_recall'])*100:+.1f}% vs Naive",
            )

            display_df = pd.DataFrame(
                {
                    "Pipeline": summary_df["mode_label"],
                    "Accuracy (Hit@K)": (summary_df["accuracy_strict_hit_rate"] * 100).round(1).astype(str) + "%",
                    "Recall@K": (summary_df["recall_at_k"] * 100).round(1).astype(str) + "%",
                    "Precision@K": (summary_df["precision_at_k"] * 100).round(1).astype(str) + "%",
                    "F1@K": (summary_df["f1_at_k"] * 100).round(1).astype(str) + "%",
                    "MRR": summary_df["mrr"].round(3),
                    "NDCG@K": summary_df["ndcg_at_k"].round(3),
                    "Context Fact Recall": (summary_df["context_fact_recall"] * 100).round(1).astype(str) + "%",
                    "Avg Latency (ms)": summary_df["avg_total_retrieval_ms"].round(1),
                }
            )
            st.dataframe(display_df, use_container_width=True, hide_index=True)

            chart_metrics = [
                ("accuracy_strict_hit_rate", "Accuracy (Hit@K)"),
                ("recall_at_k", "Recall@K"),
                ("precision_at_k", "Precision@K"),
                ("f1_at_k", "F1@K"),
                ("mrr", "MRR"),
                ("ndcg_at_k", "NDCG@K"),
                ("context_fact_recall", "Context Fact Recall"),
            ]
            melt_rows = []
            for _, row in summary_df.iterrows():
                for col_key, label in chart_metrics:
                    melt_rows.append(
                        {
                            "Pipeline": row["mode_label"],
                            "Metric": label,
                            "Score (%)": round(float(row[col_key]) * 100.0, 2),
                        }
                    )
            melt_df = pd.DataFrame(melt_rows)

            c_left, c_right = st.columns([2, 1])
            with c_left:
                fig = px.bar(
                    melt_df,
                    x="Metric",
                    y="Score (%)",
                    color="Pipeline",
                    barmode="group",
                    title="Retrieval Quality Comparison Across RAG Architectures",
                    color_discrete_sequence=["#111827", "#00E5FF", "#4ADE80"],
                )
                fig.update_traces(marker_line_color="#000000", marker_line_width=1.8)
                fig.update_layout(
                    paper_bgcolor="#FFFFFF",
                    plot_bgcolor="#F4F1EA",
                    font_color="#000000",
                    yaxis_range=[0, 108],
                    yaxis=dict(gridcolor="rgba(0,0,0,0.12)", linecolor="#000000", linewidth=2),
                    xaxis=dict(linecolor="#000000", linewidth=2),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                )
                st.plotly_chart(fig, use_container_width=True)

            with c_right:
                lat_fig = go.Figure(
                    data=[
                        go.Bar(
                            name="Retrieval (ms)",
                            x=summary_df["mode"],
                            y=summary_df["avg_retrieval_ms"],
                            marker_color="#00E5FF",
                            marker_line_color="#000000",
                            marker_line_width=1.8,
                        ),
                        go.Bar(
                            name="Re-Ranking (ms)",
                            x=summary_df["mode"],
                            y=summary_df["avg_rerank_ms"],
                            marker_color="#FFE600",
                            marker_line_color="#000000",
                            marker_line_width=1.8,
                        ),
                    ]
                )
                lat_fig.update_layout(
                    barmode="stack",
                    title="Avg Query Latency Breakdown (ms)",
                    paper_bgcolor="#FFFFFF",
                    plot_bgcolor="#F4F1EA",
                    font_color="#000000",
                    yaxis=dict(gridcolor="rgba(0,0,0,0.12)", linecolor="#000000", linewidth=2),
                    xaxis=dict(linecolor="#000000", linewidth=2),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                )
                st.plotly_chart(lat_fig, use_container_width=True)

            if eval_report.get("generation_evaluated"):
                st.markdown("#### 🧠 End-to-End Generation & LLM-as-a-Judge Metrics")
                gen_df = pd.DataFrame(
                    {
                        "Pipeline": summary_df["mode_label"],
                        "Answer Fact Accuracy": (summary_df["answer_fact_accuracy"] * 100).round(1).astype(str) + "%",
                        "Semantic Similarity": (summary_df["answer_semantic_similarity"] * 100).round(1).astype(str) + "%",
                        "Faithfulness": (summary_df["faithfulness"] * 100).round(1).astype(str) + "%",
                        "Answer Relevancy": (summary_df["answer_relevancy"] * 100).round(1).astype(str) + "%",
                        "LLM Judge Accuracy": (summary_df["judge_accuracy"] * 100).round(1).astype(str) + "%",
                    }
                )
                st.dataframe(gen_df, use_container_width=True, hide_index=True)

            with st.expander("🔎 Inspect All 20 Benchmark Queries"):
                pq_df = pd.DataFrame(eval_report["per_query"])
                filter_mode = st.selectbox(
                    "Filter Pipeline",
                    options=["advanced", "hybrid", "naive"],
                    index=0,
                    key="pq_filter",
                )
                sub_pq = pq_df[pq_df["mode"] == filter_mode][
                    ["id", "category", "question", "strict_hit", "recall_at_k", "precision_at_k", "mrr", "ndcg_at_k", "context_fact_recall", "total_retrieval_ms"]
                ].copy()
                sub_pq.columns = ["ID", "Category", "Question", "Hit@K", "Recall@K", "Prec@K", "MRR", "NDCG@K", "FactCov", "Latency(ms)"]
                st.dataframe(sub_pq, use_container_width=True, hide_index=True)

            st.download_button(
                "⬇️ Download Full Evaluation Report (JSON)",
                data=json.dumps(eval_report, indent=2),
                file_name="eval_results.json",
                mime="application/json",
            )


# =====================================================================
# TAB 3: PIPELINE TUNING & 3D CORE (PASSWORD PROTECTED)
# =====================================================================
with tab_config:
    if render_admin_password_gate("pipeline_gate", "Pipeline & Architecture"):
        st.markdown(
            render_helix_centerpiece_3d(
                subtitle="Interactive 3D Smart Hospital Neural Engine — tune hybrid retrieval weights and clinical query expansion below.",
                badge="3D Bio-Core Active",
                hyper=False,
            ),
            unsafe_allow_html=True,
        )

        col_tune, col_arch = st.columns([1, 1.2])

        with col_tune:
            st.markdown("### 🎛️ Advanced Retrieval Tuning")
            st.session_state.candidate_k = st.slider(
                "Candidate Pool per Retriever (FAISS & BM25)", 10, 40, st.session_state.candidate_k
            )
            st.session_state.dense_weight = st.slider(
                "Hybrid RRF Balance (0.0 = Pure BM25, 1.0 = Pure Dense FAISS)",
                0.0,
                1.0,
                st.session_state.dense_weight,
                step=0.05,
            )
            st.session_state.use_query_expansion = st.toggle(
                "Enable Medical Abbreviation Query Expansion (e.g. ACS, HTN, CHF)",
                value=st.session_state.use_query_expansion,
            )

        with col_arch:
            st.markdown("### 🏗️ How Accuracy Is Improved (Pipeline Steps)")
            st.markdown(
                (
                    '<div class="glass-box"><strong>1. Medical Query Expansion</strong><br/>'
                    'Automatically expands clinical abbreviations (e.g., <code>ACS</code> → <em>acute coronary syndrome</em>, <code>HTN</code> → <em>hypertension</em>) so both semantic embeddings and keyword search match textbook terminology.</div>'
                    '<div class="glass-box"><strong>2. Hybrid Search (FAISS Dense + BM25 Sparse)</strong><br/>'
                    'Combines <strong>FAISS</strong> (<code>all-MiniLM-L6-v2</code> semantic meaning) with <strong>BM25Okapi</strong> (exact keyword/drug/gene matching like <code>MEFV</code>, <code>Ramstedt</code>, <code>24-hour free cortisol</code>) via <strong>Weighted Reciprocal Rank Fusion (RRF)</strong>.</div>'
                    '<div class="glass-box"><strong>3. Overlap Deduplication</strong><br/>'
                    'Filters out >85% Jaccard-similar overlapping chunks from the 50-character PDF window so the LLM receives diverse, non-redundant evidence.</div>'
                    '<div class="glass-box"><strong>4. Cross-Encoder Re-Ranking (<code>ms-marco-MiniLM-L-6-v2</code>)</strong><br/>'
                    'Jointly attends across every <code>(query, candidate_chunk)</code> pair in the top-18 fused pool, pushing the most accurate answer chunks to Rank #1–#5.</div>'
                    '<div class="glass-box"><strong>5. Grounded Clinical Synthesis & Live Telemetry</strong><br/>'
                    'Strict citation prompting + real-time <strong>Context Relevance</strong> and <strong>Groundedness</strong> scoring under every chat response.</div>'
                ),
                unsafe_allow_html=True,
            )
