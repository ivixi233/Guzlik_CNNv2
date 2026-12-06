from __future__ import annotations

import base64
import time
from pathlib import Path
from typing import Any

import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

from model_v2 import VehicleCNNv2


# ============================================================
# 1. PROJECT SETTINGS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent
ASSETS_DIR = PROJECT_ROOT / "assets"
BACKGROUND_PATH = ASSETS_DIR / "background.webp"
LOGO_PATH = ASSETS_DIR / "mai_logo.png"
MODEL_PATH = PROJECT_ROOT / "models" / "best_cnn_v2.pth"

APP_NAME = "Guzlik_CNNv2"
IMAGE_SIZE = 224
CLASS_NAMES = ["Motorcycle", "Car", "Bus", "Truck"]
CLASS_NAMES_RU = {
    "Motorcycle": "Мотоцикл",
    "Car": "Автомобиль",
    "Bus": "Автобус",
    "Truck": "Грузовик",
}
CLASS_EMOJI = {
    "Motorcycle": "🏍️",
    "Car": "🚗",
    "Bus": "🚌",
    "Truck": "🚚",
}

st.set_page_config(
    page_title=f"{APP_NAME} | МАИ",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Play the animated welcome only once per Streamlit browser session.
SHOW_INTRO = not st.session_state.get("_guzlik_intro_seen", False)
st.session_state["_guzlik_intro_seen"] = True


# ============================================================
# 2. ASSET HELPERS
# ============================================================

def image_as_data_uri(path: Path, mime_type: str) -> str:
    if not path.exists():
        return ""
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


background_uri = image_as_data_uri(BACKGROUND_PATH, "image/webp")
logo_uri = image_as_data_uri(LOGO_PATH, "image/png")

if background_uri:
    background_layer = (
        "linear-gradient(90deg, rgba(255,255,255,0.20) 0%, "
        "rgba(255,255,255,0.04) 48%, rgba(255,255,255,0.00) 100%), "
        f"url('{background_uri}')"
    )
else:
    background_layer = "linear-gradient(135deg, #f8fafc, #edf1f5)"


# ============================================================
# 3. WHITE GLASS DESIGN SYSTEM
# ============================================================

first_load_rules = """
.st-key-app_shell { opacity: 0; animation: app-content-show 760ms cubic-bezier(.2,.72,.2,1) 3.62s both; }
.intro-overlay { animation: intro-overlay-hide 560ms ease 3.05s both; }
.intro-mascot-wrap { animation: mascot-run-away 3.32s cubic-bezier(.42,0,.2,1) 120ms both; }
.mascot-assistant { animation-delay: 3.72s; }
""" if (SHOW_INTRO and logo_uri) else """
.st-key-app_shell { opacity: 1; animation: none; }
.intro-overlay { display: none !important; }
.mascot-assistant { animation: none; }
"""

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {{
        --ink: #202630;
        --ink-soft: #485361;
        --muted: #6b7582;
        --gold: #c28d32;
        --gold-deep: #a87520;
        --gold-pale: #f5e7c9;
        --line: rgba(255,255,255,0.88);
        --glass: rgba(255,255,255,0.68);
        --glass-strong: rgba(255,255,255,0.82);
        --track: rgba(42,52,64,0.10);
    }}

    html, body {{
        font-family: 'Manrope', 'Segoe UI', sans-serif !important;
        color: var(--ink);
    }}

    .stApp {{
        background-image: {background_layer};
        background-size: cover;
        background-position: center center;
        background-repeat: no-repeat;
        background-attachment: fixed;
        color: var(--ink);
    }}

    /* Keep Streamlit's Material Symbols font intact. In particular, this
       prevents the uploader icon from appearing as the literal word "upload". */
    .stApp, .stApp p, .stApp label, .stApp input, .stApp textarea,
    .stApp button:not([data-testid="stIconMaterial"]) {{
        font-family: 'Manrope', 'Segoe UI', sans-serif !important;
    }}

    [data-testid="stIconMaterial"], .material-symbols-rounded,
    .material-symbols-outlined {{
        font-family: 'Material Symbols Rounded', 'Material Icons', sans-serif !important;
        font-feature-settings: 'liga';
        font-weight: normal;
        font-style: normal;
    }}

    [data-testid="stHeader"] {{ background: transparent; }}
    [data-testid="stToolbar"] {{ right: 1rem; }}
    [data-testid="stDecoration"] {{ display: none; }}

    .stMainBlockContainer {{
        max-width: 1380px;
        padding-top: 1.35rem;
        padding-bottom: 3rem;
    }}

    h1, h2, h3, h4 {{
        color: var(--ink) !important;
        font-family: 'Manrope', 'Segoe UI', sans-serif !important;
        font-weight: 800 !important;
        letter-spacing: -0.045em !important;
    }}

    p, label {{ color: var(--ink-soft); }}

    /* ---------------- Header ---------------- */
    .app-header {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1.3rem;
        margin: 0.15rem 0 1.4rem 0;
        animation: enter-up 760ms cubic-bezier(.2,.72,.2,1) both;
    }}

    .brand-wrap {{ display: flex; align-items: center; gap: 0.95rem; min-width: 0; }}

    .brand-logo-shell {{
        display: flex;
        width: 76px;
        height: 76px;
        flex: 0 0 76px;
        align-items: center;
        justify-content: center;
        animation: logo-float 5.2s ease-in-out 900ms infinite;
        transform-origin: 50% 70%;
        filter: drop-shadow(0 10px 12px rgba(34,39,45,0.13));
    }}

    .brand-logo {{
        display: block;
        width: 100%;
        height: 100%;
        object-fit: contain;
        animation: logo-appear 920ms cubic-bezier(.18,.84,.24,1) both;
    }}

    .brand-logo-fallback {{
        width: 62px;
        height: 62px;
        display: grid;
        place-items: center;
        border-radius: 19px;
        background: rgba(255,255,255,0.74);
        border: 1px solid rgba(255,255,255,0.95);
        color: var(--ink);
        font-weight: 800;
    }}

    .brand-title {{
        color: var(--ink);
        font-size: clamp(1.65rem, 3vw, 2.35rem);
        line-height: 1.05;
        font-weight: 800;
        letter-spacing: -0.065em;
    }}

    .brand-subtitle {{
        margin-top: 0.38rem;
        color: #64707d;
        font-size: 0.91rem;
        font-weight: 600;
        letter-spacing: -0.015em;
    }}

    .model-chip {{
        display: inline-flex;
        align-items: center;
        gap: 0.56rem;
        padding: 0.72rem 1.02rem;
        border-radius: 999px;
        border: 1px solid rgba(255,255,255,0.92);
        background: rgba(255,255,255,0.70);
        color: #36404b;
        font-size: 0.82rem;
        font-weight: 800;
        white-space: nowrap;
        box-shadow: 0 8px 26px rgba(40,48,57,0.08), inset 0 1px 0 rgba(255,255,255,0.96);
        backdrop-filter: blur(22px) saturate(155%);
        -webkit-backdrop-filter: blur(22px) saturate(155%);
    }}

    .status-dot {{
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #64a77b;
        box-shadow: 0 0 0 4px rgba(100,167,123,0.14);
    }}

    /* ---------------- Navigation: flat underline, no pill ---------------- */
    div[data-testid="stTabs"] {{ animation: enter-up 760ms 100ms cubic-bezier(.2,.72,.2,1) both; }}

    div[data-testid="stTabs"] [data-baseweb="tab-list"] {{
        gap: 1.45rem;
        background: transparent !important;
        border-bottom: 1px solid rgba(40,50,62,0.13);
        border-radius: 0 !important;
        padding: 0 0 0.05rem 0;
        width: fit-content;
        margin-bottom: 1.35rem;
        box-shadow: none !important;
    }}

    div[data-testid="stTabs"] button[data-baseweb="tab"] {{
        position: relative;
        color: #687380 !important;
        background: transparent !important;
        border: 0 !important;
        border-radius: 0 !important;
        padding: 0.72rem 0.08rem 0.82rem 0.08rem !important;
        font-family: 'Manrope', 'Segoe UI', sans-serif !important;
        font-size: 0.92rem !important;
        font-weight: 800 !important;
        transition: color 180ms ease, transform 180ms ease;
    }}

    div[data-testid="stTabs"] button[data-baseweb="tab"]:hover {{
        color: #242c36 !important;
        transform: translateY(-1px);
    }}

    div[data-testid="stTabs"] button[aria-selected="true"] {{
        color: #202630 !important;
        background: transparent !important;
        box-shadow: none !important;
    }}

    div[data-testid="stTabs"] button[aria-selected="true"]::after {{
        content: "";
        position: absolute;
        left: 0;
        right: 0;
        bottom: -1px;
        height: 3px;
        border-radius: 999px;
        background: linear-gradient(90deg, #b9852d, #e1bd76);
    }}

    div[data-testid="stTabs"] [data-baseweb="tab-highlight"],
    div[data-testid="stTabs"] [data-baseweb="tab-border"] {{ display: none !important; }}

    /* ---------------- White Liquid Glass panels ---------------- */
    .st-key-upload_panel, .st-key-result_panel, .st-key-analytics_panel {{
        position: relative;
        isolation: isolate;
        overflow: hidden;
        background:
            linear-gradient(145deg,
                rgba(255,255,255,0.88) 0%,
                rgba(255,255,255,0.64) 44%,
                rgba(255,255,255,0.74) 100%) !important;
        border: 1px solid rgba(255,255,255,0.96) !important;
        border-radius: 25px !important;
        padding: 1.35rem 1.4rem 1.4rem 1.4rem !important;
        box-shadow:
            0 20px 52px rgba(39,48,58,0.10),
            0 3px 12px rgba(39,48,58,0.045),
            inset 0 1px 0 rgba(255,255,255,0.98),
            inset 0 -1px 0 rgba(255,255,255,0.55);
        backdrop-filter: blur(28px) saturate(160%);
        -webkit-backdrop-filter: blur(28px) saturate(160%);
    }}

    .st-key-upload_panel::before, .st-key-result_panel::before, .st-key-analytics_panel::before {{
        content: "";
        position: absolute;
        z-index: -1;
        inset: 0;
        border-radius: inherit;
        pointer-events: none;
        background: radial-gradient(125% 80% at 0% 0%, rgba(255,255,255,0.72), transparent 58%);
    }}

    .st-key-upload_panel, .st-key-result_panel {{
        width: min(590px, 100%);
        max-width: 590px;
    }}
    .st-key-upload_panel {{ margin-bottom: 1.08rem; animation: enter-up 820ms 220ms cubic-bezier(.2,.72,.2,1) both; }}
    .st-key-result_panel {{ animation: enter-up 820ms 340ms cubic-bezier(.2,.72,.2,1) both; }}
    .st-key-analytics_panel {{ width: 100%; animation: enter-up 820ms 220ms cubic-bezier(.2,.72,.2,1) both; }}

    .panel-title {{
        display: flex;
        align-items: center;
        gap: 0.65rem;
        color: #252d37;
        font-size: 1.08rem;
        font-weight: 800;
        letter-spacing: -0.04em;
        margin: 0 0 0.78rem 0;
    }}

    .panel-title-icon {{
        width: 30px;
        height: 30px;
        display: inline-grid;
        place-items: center;
        border-radius: 10px;
        color: #91651f;
        background: linear-gradient(145deg, #fbf3e4, #f1e2c4);
        border: 1px solid rgba(192,141,50,0.13);
        font-size: 0.92rem;
    }}

    .panel-note {{
        color: #66717e;
        font-size: 0.83rem;
        font-weight: 600;
        line-height: 1.62;
        margin-bottom: 0.55rem;
    }}

    /* ---------------- File uploader ---------------- */
    [data-testid="stFileUploaderDropzone"] {{
        border: 1.5px dashed rgba(102,116,132,0.30) !important;
        border-radius: 18px !important;
        padding: 0.78rem 0.86rem !important;
        background: rgba(255,255,255,0.60) !important;
        box-shadow: inset 0 1px 0 rgba(255,255,255,0.96);
        transition: border-color 180ms ease, background 180ms ease, box-shadow 180ms ease;
    }}

    [data-testid="stFileUploaderDropzone"]:hover {{
        border-color: rgba(184,133,45,0.60) !important;
        background: rgba(255,255,255,0.80) !important;
        box-shadow: 0 8px 22px rgba(45,55,67,0.06), inset 0 1px 0 #fff;
    }}

    [data-testid="stFileUploaderDropzone"] section {{ background: transparent !important; }}
    [data-testid="stFileUploaderDropzone"] small,
    [data-testid="stFileUploaderDropzone"] span,
    [data-testid="stFileUploaderDropzone"] label {{
        color: #5d6875 !important;
        font-weight: 650 !important;
    }}

    [data-testid="stFileUploaderDropzone"] button {{
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        gap: 0.42rem !important;
        width: auto !important;
        min-width: 132px !important;
        min-height: 42px !important;
        padding: 0.55rem 1rem !important;
        border-radius: 12px !important;
        border: 1px solid rgba(71,83,98,0.16) !important;
        background: linear-gradient(180deg, #ffffff, #f5f7f9) !important;
        color: #26313d !important;
        font-size: 0.84rem !important;
        font-weight: 800 !important;
        line-height: 1.25 !important;
        white-space: nowrap !important;
        overflow: visible !important;
        box-shadow: 0 3px 9px rgba(34,45,58,0.06), inset 0 1px 0 #fff !important;
        transition: transform 160ms ease, box-shadow 160ms ease, border-color 160ms ease;
    }}

    [data-testid="stFileUploaderDropzone"] button:hover {{
        transform: translateY(-1px);
        border-color: rgba(184,133,45,0.48) !important;
        box-shadow: 0 7px 16px rgba(34,45,58,0.10), inset 0 1px 0 #fff !important;
    }}

    /* Hide only the broken ligature glyph if the Streamlit build renders it as text. */
    [data-testid="stFileUploaderDropzone"] button [data-testid="stIconMaterial"] {{
        display: none !important;
    }}

    [data-testid="stImage"] img {{
        border-radius: 17px;
        max-height: 370px;
        object-fit: contain;
        background: rgba(255,255,255,0.35);
        box-shadow: 0 10px 28px rgba(35,45,57,0.09);
        animation: image-reveal 520ms ease-out both;
    }}

    /* ---------------- Prediction ---------------- */
    .prediction-card {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.8rem;
        padding: 1rem 1.1rem;
        border-radius: 18px;
        background: linear-gradient(135deg, rgba(255,255,255,0.94), rgba(250,247,240,0.78));
        border: 1px solid rgba(255,255,255,0.98);
        box-shadow: 0 8px 22px rgba(35,45,57,0.065), inset 0 1px 0 #fff;
        margin: 0.58rem 0 1.12rem 0;
        animation: result-reveal 540ms cubic-bezier(.2,.72,.2,1) both;
    }}

    .prediction-name {{
        color: #202832;
        font-size: 1.12rem;
        font-weight: 800;
        letter-spacing: -0.04em;
    }}

    .confidence-pill {{
        color: #78551c;
        font-size: 0.88rem;
        font-weight: 800;
        padding: 0.43rem 0.78rem;
        border-radius: 999px;
        background: linear-gradient(135deg, #f8edcf, #ead39a);
        border: 1px solid rgba(182,137,48,0.20);
        box-shadow: inset 0 1px 0 rgba(255,255,255,0.9);
        white-space: nowrap;
        font-variant-numeric: tabular-nums;
    }}

    .prob-row {{
        display: grid;
        grid-template-columns: 108px 1fr 54px;
        align-items: center;
        gap: 0.68rem;
        margin: 0.84rem 0;
        color: #5b6673;
        font-size: 0.82rem;
        font-weight: 700;
        letter-spacing: -0.015em;
    }}

    .prob-track {{
        height: 8px;
        border-radius: 999px;
        overflow: hidden;
        background: rgba(38,49,62,0.09);
        box-shadow: inset 0 1px 2px rgba(30,40,52,0.08);
    }}

    .prob-fill {{
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, #b98229 0%, #d7ae5d 58%, #e8cc8d 100%);
        box-shadow: 0 0 12px rgba(190,145,54,0.22);
        animation: bar-grow 900ms cubic-bezier(.2,.72,.2,1) both;
        transform-origin: left center;
    }}

    .prob-value {{
        text-align: right;
        color: #303a46;
        font-weight: 800;
        font-variant-numeric: tabular-nums;
    }}

    .empty-result {{
        padding: 1.1rem 0.08rem 0.42rem 0.08rem;
        color: #6c7784;
        line-height: 1.72;
        font-weight: 600;
        font-size: 0.88rem;
    }}

    .technical-note {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.42rem 0.65rem;
        margin-top: 1rem;
        color: #687381;
        font-size: 0.75rem;
        font-weight: 700;
    }}

    .technical-note span {{
        padding: 0.34rem 0.58rem;
        border-radius: 999px;
        border: 1px solid rgba(95,108,123,0.12);
        background: rgba(255,255,255,0.55);
    }}

    /* ---------------- Analytics ---------------- */
    .metric-card {{
        height: 100%;
        border: 1px solid rgba(255,255,255,0.94);
        background: linear-gradient(145deg, rgba(255,255,255,0.88), rgba(255,255,255,0.58));
        border-radius: 20px;
        padding: 1.05rem 1.15rem;
        box-shadow: 0 12px 30px rgba(39,48,58,0.075), inset 0 1px 0 #fff;
        backdrop-filter: blur(22px) saturate(150%);
        -webkit-backdrop-filter: blur(22px) saturate(150%);
    }}

    .metric-label {{ color: #697481; font-size: 0.8rem; font-weight: 750; }}
    .metric-value {{
        color: #232c37;
        font-size: 2rem;
        font-weight: 800;
        letter-spacing: -0.06em;
        margin-top: 0.18rem;
        font-variant-numeric: tabular-nums;
    }}

    .class-score-row {{
        display: grid;
        grid-template-columns: 130px 1fr 56px;
        align-items: center;
        gap: 0.8rem;
        margin: 0.78rem 0;
        color: #5c6875;
        font-size: 0.85rem;
        font-weight: 750;
    }}

    .class-score-track {{ height: 9px; border-radius: 999px; background: rgba(38,49,62,0.09); overflow: hidden; }}
    .class-score-fill {{
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, #b98229, #e0c27e);
        animation: bar-grow 850ms cubic-bezier(.2,.72,.2,1) both;
    }}
    .class-score-value {{ text-align: right; color: #303a46; font-weight: 800; font-variant-numeric: tabular-nums; }}

    [data-testid="stDataFrame"] {{
        background: rgba(255,255,255,0.70);
        border: 1px solid rgba(255,255,255,0.92);
        border-radius: 16px;
        overflow: hidden;
        box-shadow: 0 8px 24px rgba(39,48,58,0.06);
    }}

    [data-testid="stCaptionContainer"] p {{
        color: #727d89 !important;
        font-weight: 600;
        line-height: 1.58;
    }}

    /* ---------------- Alerts, spinner and footer ---------------- */
    [data-testid="stAlert"] {{
        background: rgba(255,255,255,0.84) !important;
        border: 1px solid rgba(255,255,255,0.96) !important;
        border-radius: 16px !important;
        color: var(--ink) !important;
        backdrop-filter: blur(20px);
    }}

    [data-testid="stSpinner"] {{ color: #303a46 !important; }}

    .footer-note {{
        color: rgba(77,88,101,0.76);
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.01em;
        margin-top: 1.5rem;
        text-align: center;
        animation: enter-up 800ms 420ms ease both;
    }}

    /* ---------------- Motion ---------------- */
    @keyframes enter-up {{
        from {{ opacity: 0; transform: translateY(15px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}

    @keyframes logo-appear {{
        0% {{ opacity: 0; transform: scale(0.78) rotate(-8deg); }}
        70% {{ opacity: 1; transform: scale(1.06) rotate(2deg); }}
        100% {{ opacity: 1; transform: scale(1) rotate(0deg); }}
    }}

    @keyframes logo-float {{
        0%, 100% {{ transform: translateY(0) rotate(-1deg); }}
        50% {{ transform: translateY(-6px) rotate(1deg); }}
    }}

    @keyframes image-reveal {{
        from {{ opacity: 0; transform: translateY(7px) scale(0.99); }}
        to {{ opacity: 1; transform: translateY(0) scale(1); }}
    }}

    @keyframes result-reveal {{
        from {{ opacity: 0; transform: translateY(9px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}

    @keyframes bar-grow {{ from {{ width: 0; }} }}

    @media (max-width: 900px) {{
        .app-header {{ align-items: flex-start; flex-direction: column; }}
        .brand-logo-shell {{ width: 66px; height: 66px; flex-basis: 66px; }}
        .brand-title {{ font-size: 1.72rem; }}
        .stMainBlockContainer {{ padding-left: 1rem; padding-right: 1rem; }}
        .st-key-upload_panel, .st-key-result_panel, .st-key-analytics_panel {{ padding: 1.08rem !important; }}
    }}

    @media (max-width: 560px) {{
        .brand-wrap {{ gap: 0.65rem; }}
        .brand-logo-shell {{ width: 54px; height: 54px; flex-basis: 54px; }}
        .brand-title {{ font-size: 1.38rem; }}
        .brand-subtitle {{ font-size: 0.76rem; }}
        .model-chip {{ font-size: 0.74rem; padding: 0.58rem 0.8rem; }}
        .prob-row {{ grid-template-columns: 90px 1fr 48px; gap: 0.48rem; font-size: 0.75rem; }}
        .class-score-row {{ grid-template-columns: 105px 1fr 48px; gap: 0.5rem; }}
    }}

    /* ---------------- App shell and mascot intro ---------------- */
    .st-key-app_shell {{
        position: relative;
        z-index: 1;
        border: 0 !important;
        background: transparent !important;
        box-shadow: none !important;
        padding: 0 !important;
    }}

    .intro-overlay {{
        position: fixed;
        inset: 0;
        z-index: 999999;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-direction: column;
        overflow: hidden;
        background:
            radial-gradient(circle at 50% 43%, rgba(255,255,255,0.98) 0%, rgba(249,250,252,0.98) 45%, rgba(238,242,246,0.98) 100%);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        pointer-events: none;
    }}

    .intro-mascot-wrap {{
        position: relative;
        width: min(250px, 58vw);
        display: flex;
        align-items: center;
        justify-content: center;
        transform-origin: 50% 80%;
        filter: drop-shadow(0 22px 22px rgba(28,38,50,0.14));
    }}

    .intro-mascot {{
        display: block;
        width: 100%;
        height: auto;
        object-fit: contain;
    }}

    .intro-speech {{
        position: absolute;
        left: calc(100% - 8px);
        top: 10%;
        width: max-content;
        max-width: min(250px, 46vw);
        padding: 0.8rem 1rem;
        border-radius: 18px 18px 18px 5px;
        color: #27313d;
        background: rgba(255,255,255,0.88);
        border: 1px solid rgba(255,255,255,0.98);
        box-shadow: 0 12px 32px rgba(36,48,62,0.12), inset 0 1px 0 #fff;
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
        font-size: 0.9rem;
        font-weight: 800;
        line-height: 1.4;
        animation: intro-bubble-pop 520ms 450ms cubic-bezier(.2,.8,.2,1) both;
    }}

    .intro-title {{
        margin-top: 1rem;
        color: #202630;
        font-size: clamp(1.45rem, 3vw, 2rem);
        font-weight: 800;
        letter-spacing: -0.055em;
        animation: intro-title-appear 700ms 250ms ease both;
    }}

    .intro-subtitle {{
        margin-top: 0.35rem;
        color: #6b7582;
        font-size: 0.88rem;
        font-weight: 650;
        animation: intro-title-appear 700ms 420ms ease both;
    }}

    /* Small permanent assistant. Its six lines rotate in 12-second slots. */
    .mascot-assistant {{
        position: fixed;
        right: 22px;
        bottom: 18px;
        z-index: 900;
        display: flex;
        align-items: flex-end;
        gap: 9px;
        max-width: min(390px, calc(100vw - 24px));
        pointer-events: none;
        animation: assistant-appear 650ms cubic-bezier(.2,.72,.2,1) both;
    }}

    .assistant-bubble {{
        position: relative;
        display: flex;
        align-items: center;
        width: 258px;
        min-height: 68px;
        padding: 0.85rem 1rem;
        overflow: hidden;
        border-radius: 19px 19px 5px 19px;
        border: 1px solid rgba(255,255,255,0.96);
        color: #303a46;
        background: linear-gradient(145deg, rgba(255,255,255,0.93), rgba(255,255,255,0.76));
        box-shadow: 0 12px 30px rgba(37,48,61,0.12), inset 0 1px 0 #fff;
        backdrop-filter: blur(22px) saturate(155%);
        -webkit-backdrop-filter: blur(22px) saturate(155%);
    }}

    .assistant-bubble::after {{
        content: "";
        position: absolute;
        right: -1px;
        bottom: 11px;
        width: 10px;
        height: 10px;
        background: rgba(255,255,255,0.9);
        border-right: 1px solid rgba(255,255,255,0.95);
        border-bottom: 1px solid rgba(255,255,255,0.95);
        transform: rotate(-45deg) translateX(5px);
    }}

    .assistant-label {{
        position: absolute;
        top: 7px;
        left: 13px;
        color: #a17b36;
        font-size: 0.64rem;
        line-height: 1;
        font-weight: 800;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }}

    .assistant-phrases {{
        position: relative;
        width: 100%;
        min-height: 2.3rem;
        margin-top: 0.55rem;
    }}

    .assistant-phrase {{
        position: absolute;
        inset: 0;
        display: flex;
        align-items: center;
        color: #303a46;
        font-size: 0.78rem;
        font-weight: 750;
        line-height: 1.42;
        opacity: 0;
        animation: phrase-rotation 72s linear infinite;
    }}

    .assistant-phrase:nth-child(1) {{ animation-delay: 0s; }}
    .assistant-phrase:nth-child(2) {{ animation-delay: 12s; }}
    .assistant-phrase:nth-child(3) {{ animation-delay: 24s; }}
    .assistant-phrase:nth-child(4) {{ animation-delay: 36s; }}
    .assistant-phrase:nth-child(5) {{ animation-delay: 48s; }}
    .assistant-phrase:nth-child(6) {{ animation-delay: 60s; }}

    .assistant-avatar {{
        width: 70px;
        height: 82px;
        flex: 0 0 70px;
        display: flex;
        align-items: flex-end;
        justify-content: center;
        filter: drop-shadow(0 7px 9px rgba(34,44,56,0.13));
        animation: assistant-float 3.8s ease-in-out infinite;
    }}

    .assistant-avatar img {{
        display: block;
        width: 100%;
        height: 100%;
        object-fit: contain;
    }}

    @keyframes mascot-run-away {{
        0% {{ opacity: 0; transform: translateX(-58vw) translateY(28px) rotate(-8deg) scale(.56); }}
        11% {{ opacity: 1; transform: translateX(-17vw) translateY(-9px) rotate(-4deg) scale(.9); }}
        22% {{ opacity: 1; transform: translateX(0) translateY(0) rotate(0) scale(1); }}
        32% {{ transform: translateX(0) translateY(-13px) rotate(-2deg) scale(1.035); }}
        42% {{ transform: translateX(0) translateY(0) rotate(1deg) scale(1); }}
        52% {{ transform: translateX(10vw) translateY(-12px) rotate(6deg) scale(.98); }}
        68% {{ opacity: 1; transform: translateX(35vw) translateY(5px) rotate(12deg) scale(.82); }}
        88% {{ opacity: .8; transform: translateX(100vw) translateY(26px) rotate(20deg) scale(.58); }}
        100% {{ opacity: 0; transform: translateX(132vw) translateY(34px) rotate(25deg) scale(.42); }}
    }}

    @keyframes intro-overlay-hide {{
        0%, 74% {{ opacity: 1; visibility: visible; }}
        100% {{ opacity: 0; visibility: hidden; }}
    }}

    @keyframes app-content-show {{
        from {{ opacity: 0; }}
        to {{ opacity: 1; }}
    }}

    @keyframes intro-title-appear {{
        from {{ opacity: 0; transform: translateY(8px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}

    @keyframes intro-bubble-pop {{
        from {{ opacity: 0; transform: translateY(8px) scale(.92); }}
        to {{ opacity: 1; transform: translateY(0) scale(1); }}
    }}

    @keyframes assistant-appear {{
        from {{ opacity: 0; transform: translateY(18px) scale(.96); }}
        to {{ opacity: 1; transform: translateY(0) scale(1); }}
    }}

    @keyframes assistant-float {{
        0%, 100% {{ transform: translateY(0) rotate(0); }}
        50% {{ transform: translateY(-5px) rotate(1.2deg); }}
    }}

    @keyframes phrase-rotation {{
        0%, 15.5% {{ opacity: 1; transform: translateY(0); }}
        16.66%, 100% {{ opacity: 0; transform: translateY(4px); }}
    }}

    /* ---------------- Phone and small-tablet layout ---------------- */
    @media (max-width: 900px) {{
        .stMainBlockContainer {{ padding-left: 1rem; padding-right: 1rem; }}
        .app-header {{ align-items: flex-start; flex-direction: column; gap: 0.8rem; }}
        .model-chip {{ align-self: flex-start; white-space: normal; max-width: 100%; }}
    }}

    @media (max-width: 700px) {{
        html, body, .stApp {{ max-width: 100%; overflow-x: hidden !important; }}
        .stApp {{
            background-size: 155% auto;
            background-position: 54% 5.5rem;
            background-attachment: scroll;
        }}
        .stMainBlockContainer {{
            width: 100%;
            max-width: 100%;
            padding: 0.7rem 0.72rem 9.5rem 0.72rem !important;
        }}
        .st-key-app_shell {{ width: 100%; }}
        .app-header {{ margin: 0.1rem 0 0.9rem 0; gap: 0.62rem; }}
        .brand-wrap {{ gap: 0.62rem; width: 100%; }}
        .brand-logo-shell {{ width: 50px; height: 50px; flex-basis: 50px; }}
        .brand-title {{ font-size: clamp(1.28rem, 6.1vw, 1.72rem); line-height: 1.08; overflow-wrap: anywhere; }}
        .brand-subtitle {{ margin-top: 0.25rem; font-size: 0.74rem; line-height: 1.35; }}
        .model-chip {{ font-size: 0.71rem; padding: 0.5rem 0.72rem; gap: 0.45rem; }}

        div[data-testid="stTabs"] {{ width: 100%; }}
        div[data-testid="stTabs"] [data-baseweb="tab-list"] {{
            width: 100%;
            display: flex;
            justify-content: flex-start;
            gap: 0.35rem;
            margin-bottom: 0.85rem;
        }}
        div[data-testid="stTabs"] button[data-baseweb="tab"] {{
            flex: 0 1 auto;
            min-width: 0;
            padding: 0.68rem 0.42rem 0.76rem 0.42rem !important;
            font-size: 0.77rem !important;
            white-space: nowrap;
        }}

        /* Streamlit columns become a single vertical stack on phones. */
        div[data-testid="stHorizontalBlock"] {{ flex-direction: column !important; gap: 0.72rem !important; }}
        div[data-testid="column"] {{ width: 100% !important; flex: 1 1 100% !important; min-width: 100% !important; }}

        .st-key-upload_panel, .st-key-result_panel, .st-key-analytics_panel {{
            width: 100% !important;
            max-width: 100% !important;
            margin-left: 0 !important;
            margin-right: 0 !important;
            padding: 0.95rem !important;
            border-radius: 20px !important;
        }}
        .st-key-upload_panel {{ margin-bottom: 0.78rem; }}
        .panel-title {{ font-size: 0.98rem; gap: 0.52rem; margin-bottom: 0.65rem; }}
        .panel-title-icon {{ width: 28px; height: 28px; flex: 0 0 28px; }}
        .panel-note {{ font-size: 0.76rem; line-height: 1.5; }}

        [data-testid="stFileUploaderDropzone"] {{ padding: 0.58rem !important; border-radius: 15px !important; }}
        [data-testid="stFileUploaderDropzone"] section {{
            display: flex !important;
            flex-direction: column !important;
            align-items: stretch !important;
            gap: 0.5rem !important;
        }}
        [data-testid="stFileUploaderDropzone"] button {{
            width: 100% !important;
            min-width: 0 !important;
            min-height: 45px !important;
            padding: 0.65rem 0.8rem !important;
            white-space: normal !important;
        }}
        [data-testid="stFileUploaderDropzone"] small {{ font-size: 0.68rem !important; line-height: 1.35 !important; }}
        [data-testid="stImage"] img {{ max-height: 285px; border-radius: 14px; }}

        .prediction-card {{ gap: 0.55rem; padding: 0.82rem 0.88rem; border-radius: 15px; }}
        .prediction-name {{ font-size: 0.96rem; }}
        .confidence-pill {{ font-size: 0.78rem; padding: 0.35rem 0.62rem; }}
        .prob-row {{ grid-template-columns: minmax(78px, 0.85fr) minmax(0, 1.5fr) 44px; gap: 0.42rem; margin: 0.76rem 0; font-size: 0.71rem; }}
        .prob-row > div:first-child {{ overflow-wrap: anywhere; line-height: 1.25; }}
        .prob-track {{ height: 7px; }}
        .technical-note {{ gap: 0.35rem; margin-top: 0.8rem; font-size: 0.68rem; }}
        .technical-note span {{ padding: 0.28rem 0.46rem; }}

        .metric-card {{ min-height: 92px; padding: 0.88rem 0.95rem; border-radius: 17px; }}
        .metric-label {{ font-size: 0.72rem; }}
        .metric-value {{ font-size: 1.65rem; }}
        .class-score-row {{ grid-template-columns: 90px minmax(0, 1fr) 42px; gap: 0.48rem; font-size: 0.73rem; }}
        [data-testid="stDataFrame"] {{ max-width: 100%; overflow-x: auto; }}
        [data-testid="stDataFrame"] [role="grid"] {{ min-width: 520px; }}

        .intro-mascot-wrap {{ width: min(190px, 54vw); }}
        .intro-speech {{ left: 60%; top: -18%; max-width: 43vw; padding: 0.65rem 0.78rem; font-size: 0.72rem; }}
        .intro-title {{ font-size: 1.42rem; text-align: center; }}
        .intro-subtitle {{ max-width: 84vw; text-align: center; font-size: 0.76rem; }}

        /* Keep the helper compact and leave room for it at the bottom of the page. */
        .mascot-assistant {{ right: 7px; bottom: 7px; gap: 4px; max-width: calc(100vw - 14px); }}
        .assistant-bubble {{ width: min(190px, calc(100vw - 67px)); min-height: 68px; padding: 0.66rem 0.7rem; border-radius: 16px 16px 4px 16px; }}
        .assistant-avatar {{ width: 48px; height: 60px; flex-basis: 48px; }}
        .assistant-phrase {{ font-size: 0.68rem; line-height: 1.35; }}
        .assistant-label {{ font-size: 0.55rem; top: 6px; left: 9px; }}
        .assistant-phrases {{ margin-top: 0.42rem; min-height: 2.25rem; }}
        .footer-note {{ font-size: 0.65rem; line-height: 1.45; padding: 0 0.4rem; margin-top: 1.1rem; }}
    }}

    @media (max-width: 390px) {{
        .stMainBlockContainer {{ padding-left: 0.58rem !important; padding-right: 0.58rem !important; }}
        .brand-title {{ font-size: 1.28rem; }}
        .brand-logo-shell {{ width: 45px; height: 45px; flex-basis: 45px; }}
        .model-chip {{ font-size: 0.67rem; }}
        div[data-testid="stTabs"] button[data-baseweb="tab"] {{ font-size: 0.71rem !important; padding-left: 0.28rem !important; padding-right: 0.28rem !important; }}
        .st-key-upload_panel, .st-key-result_panel, .st-key-analytics_panel {{ padding: 0.82rem !important; }}
        .prob-row {{ grid-template-columns: 75px minmax(0, 1fr) 41px; gap: 0.34rem; font-size: 0.67rem; }}
        .class-score-row {{ grid-template-columns: 78px minmax(0, 1fr) 38px; gap: 0.34rem; font-size: 0.68rem; }}
        .assistant-bubble {{ width: min(174px, calc(100vw - 62px)); }}
        .assistant-avatar {{ width: 43px; height: 54px; flex-basis: 43px; }}
        .assistant-phrase {{ font-size: 0.64rem; }}
    }}

    /* Extra-small phones: respect device safe areas and prevent horizontal drift. */
    @media (max-width: 360px) {{
        .stMainBlockContainer {{
            padding-left: 0.48rem !important;
            padding-right: 0.48rem !important;
            padding-bottom: calc(10.5rem + env(safe-area-inset-bottom)) !important;
        }}
        .brand-title {{ font-size: 1.18rem; letter-spacing: -0.055em !important; }}
        .brand-subtitle {{ font-size: 0.69rem; }}
        .model-chip {{ font-size: 0.63rem; padding: 0.46rem 0.62rem; }}
        .panel-title {{ font-size: 0.91rem; }}
        .prob-row {{ grid-template-columns: 70px minmax(0, 1fr) 38px; font-size: 0.64rem; }}
        .class-score-row {{ grid-template-columns: 72px minmax(0, 1fr) 36px; font-size: 0.64rem; }}
        .mascot-assistant {{ right: 6px; bottom: calc(8px + env(safe-area-inset-bottom)); gap: 3px; }}
        .assistant-bubble {{ width: min(160px, calc(100vw - 58px)); min-height: 64px; padding: 0.58rem 0.62rem; }}
        .assistant-avatar {{ width: 40px; height: 50px; flex-basis: 40px; }}
        .assistant-label {{ font-size: 0.51rem; }}
        .assistant-phrase {{ font-size: 0.61rem; }}
    }}

    @media (max-width: 700px) {{
        /* Keep the floating assistant above the browser home-indicator area. */
        .mascot-assistant {{ bottom: calc(9px + env(safe-area-inset-bottom)); }}
        .stMainBlockContainer {{ padding-bottom: calc(10rem + env(safe-area-inset-bottom)) !important; }}
        [data-testid="stFileUploaderDropzone"] {{ width: 100%; box-sizing: border-box; }}
        [data-testid="stImage"] {{ width: 100%; }}
        [data-testid="stImage"] img {{ width: 100%; height: auto; }}
        .st-key-app_shell, .st-key-upload_panel, .st-key-result_panel, .st-key-analytics_panel {{ min-width: 0; }}
    }}

    @media (prefers-reduced-motion: reduce) {{
        *, *::before, *::after {{ animation-duration: 0.01ms !important; animation-iteration-count: 1 !important; animation-delay: 0ms !important; transition-duration: 0.01ms !important; }}
    }}

    {first_load_rules}
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 4. LOAD TRAINED MODEL
# ============================================================

@st.cache_resource(show_spinner=False)
def load_model(model_path: str, device_name: str, checkpoint_mtime_ns: int):
    """Load the trained custom CNN v2 once and cache it."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Не найден файл весов: {path}\n"
            "Проверь, что best_cnn_v2.pth находится в папке models."
        )

    device = torch.device(device_name)
    try:
        checkpoint: Any = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)

    model = VehicleCNNv2(num_classes=len(CLASS_NAMES)).to(device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model.eval()
    return model, device, checkpoint


# ============================================================
# 5. IMAGE TRANSFORM AND INFERENCE
# ============================================================

inference_transform = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    ]
)


def predict_image(model: torch.nn.Module, image: Image.Image, device: torch.device):
    input_tensor = inference_transform(image.convert("RGB")).unsqueeze(0).to(device)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start_time = time.perf_counter()

    with torch.inference_mode():
        logits = model(input_tensor)
        probabilities = torch.softmax(logits, dim=1)[0]

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    elapsed_ms = (time.perf_counter() - start_time) * 1000
    values = probabilities.detach().cpu().tolist()
    best_index = max(range(len(values)), key=values.__getitem__)
    return CLASS_NAMES[best_index], values, elapsed_ms


# ============================================================
# 6. INTRO SCREEN AND MAIN APP SHELL
# ============================================================

if SHOW_INTRO and logo_uri:
    st.markdown(
        f"""
        <div class="intro-overlay" aria-label="Приветствие Guzlik CNNv2">
          <div class="intro-mascot-wrap">
            <img class="intro-mascot" src="{logo_uri}" alt="Маскот МАИ">
            <div class="intro-speech">Привет! Сейчас всё распознаем.</div>
          </div>
          <div class="intro-title">{APP_NAME}</div>
          <div class="intro-subtitle">Загружаю нейросеть и готовлюсь к работе</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with st.container(key="app_shell"):
    # ============================================================
    # 7. HEADER AND NAVIGATION
    # ============================================================

    logo_markup = (
        f'<div class="brand-logo-shell"><img class="brand-logo" src="{logo_uri}" alt="МАИ mascot logo"></div>'
        if logo_uri
        else '<div class="brand-logo-fallback">МАИ</div>'
    )

    st.markdown(
        f"""
        <div class="app-header">
          <div class="brand-wrap">
            {logo_markup}
            <div>
              <div class="brand-title">{APP_NAME}</div>
              <div class="brand-subtitle">Система распознавания транспортных средств</div>
            </div>
          </div>
          <div class="model-chip"><span class="status-dot"></span> Активная модель&nbsp; · &nbsp;{APP_NAME}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


    tab_recognition, tab_analytics = st.tabs(["⌂  Распознавание", "▥  Аналитика"])


    # ============================================================
    # 7. RECOGNITION PAGE
    # ============================================================

    with tab_recognition:
        # One content column works naturally on mobile; the mascot stays in the page background.
        left_column = st.container()

        with left_column:
            with st.container(key="upload_panel"):
                st.markdown(
                    '<div class="panel-title"><span class="panel-title-icon">↥</span>Загрузите фотографию</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    '<div class="panel-note">Выберите изображение транспорта для классификации. Поддерживаются PNG, JPG и JPEG.</div>',
                    unsafe_allow_html=True,
                )
                uploaded_file = st.file_uploader(
                    "Загрузить фотографию",
                    type=["png", "jpg", "jpeg"],
                    label_visibility="collapsed",
                    key="vehicle_image_uploader",
                )

                uploaded_image = None
                if uploaded_file is not None:
                    try:
                        uploaded_image = Image.open(uploaded_file).convert("RGB")
                        st.image(uploaded_image, caption=uploaded_file.name, use_container_width=True)
                    except Exception as error:
                        st.error(f"Не удалось открыть изображение: {error}")
                        uploaded_image = None

            with st.container(key="result_panel"):
                st.markdown(
                    '<div class="panel-title"><span class="panel-title-icon">▥</span>Результат классификации</div>',
                    unsafe_allow_html=True,
                )

                if uploaded_image is None:
                    st.markdown(
                        '<div class="empty-result">Результат появится здесь после загрузки фотографии. Выберите изображение, чтобы запустить классификацию.</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                    try:
                        with st.spinner(f"{APP_NAME} анализирует изображение..."):
                            checkpoint_mtime_ns = MODEL_PATH.stat().st_mtime_ns if MODEL_PATH.exists() else 0
                            model, device_obj, _checkpoint = load_model(
                                str(MODEL_PATH), device, checkpoint_mtime_ns
                            )
                            predicted_class, probabilities, elapsed_ms = predict_image(
                                model, uploaded_image, device_obj
                            )

                        confidence = probabilities[CLASS_NAMES.index(predicted_class)]
                        st.markdown(
                            f"""
                            <div class="prediction-card">
                              <div class="prediction-name">{CLASS_EMOJI[predicted_class]}&nbsp; {CLASS_NAMES_RU[predicted_class]}</div>
                              <div class="confidence-pill">{confidence * 100:.1f}%</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                        for class_name, probability in zip(CLASS_NAMES, probabilities):
                            percent = probability * 100
                            st.markdown(
                                f"""
                                <div class="prob-row">
                                  <div>{CLASS_NAMES_RU[class_name]}</div>
                                  <div class="prob-track"><div class="prob-fill" style="width:{percent:.2f}%"></div></div>
                                  <div class="prob-value">{percent:.1f}%</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

                        st.markdown(
                            f'<div class="technical-note"><span>Время: {elapsed_ms:.1f} мс</span><span>Устройство: {str(device_obj).upper()}</span><span>{APP_NAME}</span></div>',
                            unsafe_allow_html=True,
                        )
                        st.caption(
                            "Показатели Softmax отражают относительную уверенность модели и не являются гарантированно откалиброванными вероятностями."
                        )

                    except FileNotFoundError as error:
                        st.error(str(error))
                        st.info(
                            "Положи файл best_cnn_v2.pth в папку models внутри проекта. "
                            "Файл model_v2.py должен находиться рядом с app.py."
                        )
                    except Exception as error:
                        st.error(f"Не удалось выполнить распознавание: {error}")
                        st.info(
                            "Проверь, что model_v2.py соответствует архитектуре, "
                            "на которой обучалась best_cnn_v2.pth."
                        )


    # ============================================================
    # 8. ANALYTICS — INTERNAL TEST RESULTS
    # ============================================================

    with tab_analytics:
        with st.container(key="analytics_panel"):
            st.markdown(f"### Результаты тестирования {APP_NAME}")
            st.markdown(
                '<div class="panel-note">Сохранённые результаты проверки на внутренней тестовой выборке из 33 919 изображений. Это метрики тестовой выборки, а не текущей загруженной фотографии.</div>',
                unsafe_allow_html=True,
            )

            metric_columns = st.columns(3, gap="medium")
            metric_data = [
                ("Test Accuracy", "98,35%"),
                ("Test Macro F1", "91,69%"),
                ("Test Weighted F1", "98,39%"),
            ]

            for column, (label, value) in zip(metric_columns, metric_data):
                with column:
                    st.markdown(
                        f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div></div>',
                        unsafe_allow_html=True,
                    )

            st.markdown("#### F1-score по классам")
            class_f1 = [
                ("Мотоцикл", 90),
                ("Автомобиль", 99),
                ("Автобус", 91),
                ("Грузовик", 87),
            ]

            for class_name, score in class_f1:
                st.markdown(
                    f"""
                    <div class="class-score-row">
                      <div>{class_name}</div>
                      <div class="class-score-track"><div class="class-score-fill" style="width:{score}%"></div></div>
                      <div class="class-score-value">{score}%</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown("#### Матрица ошибок")
            confusion_matrix_rows = [
                {"Фактический класс": "Мотоцикл", "Мотоцикл": 177, "Автомобиль": 21, "Автобус": 0, "Грузовик": 0},
                {"Фактический класс": "Автомобиль", "Мотоцикл": 17, "Автомобиль": 30850, "Автобус": 92, "Грузовик": 245},
                {"Фактический класс": "Автобус", "Мотоцикл": 0, "Автомобиль": 11, "Автобус": 974, "Грузовик": 47},
                {"Фактический класс": "Грузовик", "Мотоцикл": 3, "Автомобиль": 88, "Автобус": 36, "Грузовик": 1358},
            ]
            st.dataframe(confusion_matrix_rows, hide_index=True, use_container_width=True)
            st.caption(
                "Строки матрицы — фактические классы, столбцы — предсказанные. "
                "Значения F1-score округлены до целых процентов из тестового отчёта."
            )


    st.markdown(
        f'<div class="footer-note">{APP_NAME} · MAI student project · Собственная свёрточная нейронная сеть</div>',
        unsafe_allow_html=True,
    )


    # Floating mascot with a rotating phrase every 12 seconds.
    if logo_uri:
        st.markdown(
            f"""
            <div class="mascot-assistant" aria-label="Маскот-помощник Guzlik">
              <div class="assistant-bubble">
                <div class="assistant-label">Guzlik говорит</div>
                <div class="assistant-phrases">
                  <span class="assistant-phrase">Я не завис — я просто думаю свёрточно.</span>
                  <span class="assistant-phrase">У меня все дороги ведут к хорошему F1.</span>
                  <span class="assistant-phrase">Пикап? Конечно, это автомобиль. Я помню!</span>
                  <span class="assistant-phrase">Не грусти: даже loss стремится к нулю.</span>
                  <span class="assistant-phrase">Каждый пиксель сегодня под подозрением.</span>
                  <span class="assistant-phrase">Я бы пошутил про пробку, но я её не распознал.</span>
                </div>
              </div>
              <div class="assistant-avatar">
                <img src="{logo_uri}" alt="Маскот Guzlik">
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
