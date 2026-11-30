"""
app.py

Aerospace-Grade, Security-Hardened Space Weather AI Mission Control Dashboard.
- Verifies SHA-256 checksums in models/checksums.sha256 before loading any model artifact.
- Zero pickle/joblib loading:
    * LightGBM native Booster text models (models/lgbm_t+*h.txt)
    * PyTorch weights with weights_only=True (models/mlp_weights.pt)
    * Skops scaler & metadata with explicit empty untrusted-type check (models/artifacts.skops)
    * Compressed NumPy SHAP arrays with allow_pickle=False (models/shap_values.npz)
- Live NOAA SWPC JSON telemetry stream with 5s timeout and automatic fallback to historical presets.
- 5-Tab Aerospace Command Center (Space Grotesk + JetBrains Mono, #0d1117 / #111827 glassmorphic UI).
"""

from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import shap
import skops.io as sio
import streamlit as st
import torch
import torch.nn as nn
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


# =============================================================================
# CONSTANTS & PATHS
# =============================================================================
MODELS_DIR = Path("models")
DATA_PATH = Path("data/real_nasa_omni_data_v3.csv")
CHECKSUM_FILE = MODELS_DIR / "checksums.sha256"

NOAA_WIND_URL = "https://services.swpc.noaa.gov/json/rtsw/rtsw_wind_1m.json"
NOAA_MAG_URL = "https://services.swpc.noaa.gov/json/rtsw/rtsw_mag_1m.json"
NOAA_DST_URL = "https://services.swpc.noaa.gov/products/kyoto-dst.json"

ALLOWED_SKOPS_TYPES: List[str] = []

PRESETS: Dict[str, Dict[str, float]] = {
    "Quiet Solar Wind": {
        "Velocity": 420.0,
        "Proton_Density": 4.5,
        "Temperature": 150000.0,
        "IMF_Bx": -1.0,
        "IMF_By": 4.2,
        "IMF_Bz": -1.2,
        "Dst": -5.0,
    },
    "G3 Moderate Storm": {
        "Velocity": 560.0,
        "Proton_Density": 10.5,
        "Temperature": 240000.0,
        "IMF_Bx": -5.2,
        "IMF_By": 6.5,
        "IMF_Bz": -14.0,
        "Dst": -119.0,
    },
    "May 2024 G5 Superstorm Peak": {
        "Velocity": 719.1,
        "Proton_Density": 24.0,
        "Temperature": 439243.0,
        "IMF_Bx": -7.3,
        "IMF_By": -14.1,
        "IMF_Bz": -25.2,
        "Dst": -406.0,
    },
}

UNIFIED_HOVERLABEL = dict(
    bgcolor="#111827",
    bordercolor="#38bdf8",
    font=dict(family="JetBrains Mono, monospace", size=12, color="#f0f6fc"),
)


# =============================================================================
# PAGE CONFIG & AEROSPACE MISSION CONTROL CSS
# =============================================================================
st.set_page_config(
    page_title="Space Weather AI | Mission Control",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

    /* Hide default Streamlit chrome & tighten top padding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    [data-testid="stDeployButton"] {display: none !important;}
    [data-testid="stToolbar"] {visibility: hidden; height: 0 !important;}
    header[data-testid="stHeader"] {
        background: rgba(13, 17, 23, 0.0);
        height: 1.5rem;
    }

    .stApp {
        background-color: #0d1117;
        background-image:
            radial-gradient(circle at 18% 0%, rgba(56, 189, 248, 0.08) 0%, transparent 42%),
            radial-gradient(circle at 86% 12%, rgba(16, 185, 129, 0.05) 0%, transparent 36%);
        color: #e6edf3;
        font-family: 'Space Grotesk', sans-serif;
    }

    .block-container {
        padding-top: 1.2rem !important;
        padding-bottom: 2rem !important;
        max-width: 1520px;
    }

    h1, h2, h3, h4 {
        font-family: 'Space Grotesk', sans-serif !important;
        letter-spacing: -0.02em;
    }

    /* Monospace typography for telemetry, tables, numeric inputs */
    .mono, [data-testid="stDataFrame"], [data-testid="stNumberInput"] input,
    [data-testid="stSlider"] [data-testid="stTickBarMin"],
    [data-testid="stSlider"] [data-testid="stTickBarMax"],
    [data-testid="stThumbValue"] {
        font-family: 'JetBrains Mono', monospace !important;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #090d14;
        border-right: 1px solid #1f2937;
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.1rem !important;
    }

    /* Electric Cyan (#38bdf8) Sliders & Toggles */
    div[data-baseweb="slider"] [role="slider"] {
        background-color: #38bdf8 !important;
        border: 2px solid #e0f2fe !important;
        box-shadow: 0 0 10px rgba(56, 189, 248, 0.65) !important;
    }
    div[data-baseweb="slider"] div[data-testid="stThumbValue"] {
        color: #38bdf8 !important;
        font-weight: 600 !important;
    }
    /* Filled slider track */
    div[data-baseweb="slider"] > div > div > div:first-child > div {
        background: linear-gradient(90deg, #0284c7, #38bdf8) !important;
    }
    /* Toggle active state */
    label[data-baseweb="checkbox"] input:checked + div {
        background-color: #38bdf8 !important;
        border-color: #38bdf8 !important;
    }
    div[data-testid="stToggle"] label > div[aria-checked="true"],
    div[data-baseweb="checkbox"] div[aria-checked="true"] {
        background-color: #38bdf8 !important;
    }
    /* Radio active accent */
    div[role="radiogroup"] label[data-baseweb="radio"] > div:first-child {
        border-color: #38bdf8 !important;
    }

    /* Sleek Aerospace Mission Control Header */
    .mc-header {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
        background: linear-gradient(135deg, rgba(17, 24, 39, 0.94) 0%, rgba(11, 17, 30, 0.92) 100%);
        border: 1px solid #1f2937;
        border-left: 3px solid #38bdf8;
        border-radius: 12px;
        padding: 14px 20px;
        margin-bottom: 14px;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.35);
    }
    .mc-header-left {
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .mc-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.42rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0;
        line-height: 1.15;
    }
    .mc-subtitle {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        color: #94a3b8;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-top: 2px;
    }
    .mc-pills {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 8px;
    }
    .mc-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 5px 11px;
        border-radius: 999px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.73rem;
        font-weight: 600;
        letter-spacing: 0.03em;
        border: 1px solid #1f2937;
        background: rgba(15, 23, 42, 0.9);
        color: #cbd5e1;
    }
    .mc-pill-cyan {
        border-color: rgba(56, 189, 248, 0.45);
        background: rgba(56, 189, 248, 0.10);
        color: #7dd3fc;
    }
    .mc-pill-emerald {
        border-color: rgba(16, 185, 129, 0.5);
        background: rgba(16, 185, 129, 0.12);
        color: #34d399;
    }
    .mc-pill-amber {
        border-color: rgba(245, 158, 11, 0.5);
        background: rgba(245, 158, 11, 0.12);
        color: #fbbf24;
    }
    .mc-pill-crimson {
        border-color: rgba(239, 68, 68, 0.55);
        background: rgba(239, 68, 68, 0.14);
        color: #f87171;
    }

    /* Live Pulsing Status Dot */
    .pulse-dot {
        width: 10px;
        height: 10px;
        border-radius: 50%;
        display: inline-block;
        position: relative;
        flex-shrink: 0;
    }
    .pulse-dot-live {
        background-color: #10b981;
        box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.75);
        animation: mc-pulse-green 2s infinite;
    }
    .pulse-dot-sim {
        background-color: #38bdf8;
        box-shadow: 0 0 0 0 rgba(56, 189, 248, 0.75);
        animation: mc-pulse-cyan 2.2s infinite;
    }
    @keyframes mc-pulse-green {
        0%   { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.75); }
        70%  { box-shadow: 0 0 0 10px rgba(16, 185, 129, 0); }
        100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
    }
    @keyframes mc-pulse-cyan {
        0%   { box-shadow: 0 0 0 0 rgba(56, 189, 248, 0.7); }
        70%  { box-shadow: 0 0 0 10px rgba(56, 189, 248, 0); }
        100% { box-shadow: 0 0 0 0 rgba(56, 189, 248, 0); }
    }

    /* Glassmorphic Severity-Reactive KPI Cards */
    .kpi-card {
        background: linear-gradient(155deg, rgba(17, 24, 39, 0.92) 0%, rgba(15, 23, 42, 0.85) 100%);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border: 1px solid #1f2937;
        border-radius: 12px;
        padding: 15px 18px;
        margin-bottom: 14px;
        min-height: 124px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        transition: border-color 0.2s ease, transform 0.2s ease;
    }
    .kpi-emerald {
        border-top: 2px solid #10b981;
        border-left: 3px solid #10b981;
        box-shadow: 0 0 20px -8px rgba(16, 185, 129, 0.45);
    }
    .kpi-amber {
        border-top: 2px solid #f59e0b;
        border-left: 3px solid #f59e0b;
        box-shadow: 0 0 22px -8px rgba(245, 158, 11, 0.50);
    }
    .kpi-crimson {
        border-top: 2px solid #ef4444;
        border-left: 3px solid #ef4444;
        box-shadow: 0 0 26px -6px rgba(239, 68, 68, 0.60);
    }
    .kpi-cyan {
        border-top: 2px solid #38bdf8;
        border-left: 3px solid #38bdf8;
        box-shadow: 0 0 20px -8px rgba(56, 189, 248, 0.45);
    }
    .kpi-label {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 0.74rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.09em;
        color: #94a3b8;
        margin-bottom: 6px;
    }
    .kpi-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.72rem;
        font-weight: 700;
        color: #f8fafc;
        line-height: 1.15;
    }
    .kpi-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
        margin-top: 9px;
    }
    .micro-badge {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 6px;
        background: rgba(30, 41, 59, 0.88);
        border: 1px solid #334155;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.70rem;
        color: #cbd5e1;
    }

    /* Unified #111827 Glass Panel Containers */
    .mc-panel {
        background: #111827;
        border: 1px solid #1f2937;
        border-radius: 12px;
        padding: 16px 18px;
        margin-bottom: 12px;
    }
    .mc-panel-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: #38bdf8;
        margin-bottom: 10px;
    }

    /* Clean Two-Column Aligned Telemetry Grid */
    .kv-grid {
        display: grid;
        grid-template-columns: 1fr auto;
        row-gap: 9px;
        column-gap: 12px;
        align-items: center;
    }
    .kv-key {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 0.84rem;
        color: #94a3b8;
    }
    .kv-val {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.86rem;
        font-weight: 600;
        color: #f1f5f9;
        text-align: right;
    }
    .kv-divider {
        grid-column: 1 / -1;
        height: 1px;
        background: #1f2937;
        margin: 2px 0;
    }

    /* Bold Pill-Style Tab Navigation with Active Cyan Glow Underline */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        background-color: #111827;
        padding: 8px 10px;
        border-radius: 12px;
        border: 1px solid #1f2937;
        margin-bottom: 12px;
    }
    .stTabs [data-baseweb="tab"] {
        font-family: 'Space Grotesk', sans-serif !important;
        font-size: 0.90rem !important;
        font-weight: 600 !important;
        color: #94a3b8 !important;
        background-color: transparent !important;
        border-radius: 8px !important;
        padding: 10px 18px !important;
        border: 1px solid transparent !important;
        transition: all 0.2s ease;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: #e2e8f0 !important;
        background-color: rgba(56, 189, 248, 0.08) !important;
    }
    .stTabs [aria-selected="true"] {
        background-color: rgba(56, 189, 248, 0.14) !important;
        color: #f8fafc !important;
        border: 1px solid rgba(56, 189, 248, 0.35) !important;
        border-bottom: 2.5px solid #38bdf8 !important;
        box-shadow: 0 6px 18px -6px rgba(56, 189, 248, 0.65) !important;
    }
    .stTabs [data-baseweb="tab-highlight"] {
        display: none !important;
    }

    /* Compact sidebar parameter container */
    div[data-testid="stSidebar"] div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #111827;
        border-color: #1f2937 !important;
        border-radius: 10px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# MODEL ARCHITECTURE & CRYPTOGRAPHIC INTEGRITY VERIFICATION
# =============================================================================
class SpaceWeatherMLP(nn.Module):
    """PyTorch Deep Multi-Layer Perceptron matching pipeline.py architecture."""

    def __init__(self, in_features: int, out_features: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.10),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, out_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def compute_sha256(file_path: Path) -> str:
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_model_checksums(models_dir: Path = MODELS_DIR) -> Dict[str, str]:
    """Verify every artifact listed in models/checksums.sha256 before loading."""
    manifest_path = models_dir / "checksums.sha256"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing integrity manifest '{manifest_path}'. Run `python pipeline.py` first."
        )

    verified: Dict[str, str] = {}
    lines = [
        ln.strip()
        for ln in manifest_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    if not lines:
        raise RuntimeError("Integrity manifest models/checksums.sha256 is empty.")

    for line in lines:
        parts = line.split("  ", maxsplit=1)
        if len(parts) != 2:
            raise RuntimeError(f"Malformed checksum entry: {line}")
        expected_hash, filename = parts
        artifact_path = models_dir / filename
        if not artifact_path.exists():
            raise FileNotFoundError(f"Required model artifact missing: {artifact_path}")
        actual_hash = compute_sha256(artifact_path)
        if actual_hash != expected_hash:
            raise RuntimeError(
                f"SHA-256 MISMATCH for '{filename}'! Expected {expected_hash[:12]}..., got {actual_hash[:12]}..."
            )
        verified[filename] = actual_hash
    return verified


@st.cache_resource(show_spinner="Verifying SHA-256 signatures and loading safe model artifacts...")
def load_verified_artifacts() -> Dict[str, Any]:
    """Load all models and metadata safely after SHA-256 verification."""
    verified_hashes = verify_model_checksums(MODELS_DIR)

    # 1. Load skops metadata & scaler with strict untrusted-type verification
    skops_path = MODELS_DIR / "artifacts.skops"
    untrusted = sio.get_untrusted_types(file=skops_path)
    disallowed = [t for t in untrusted if t not in ALLOWED_SKOPS_TYPES]
    if disallowed:
        raise RuntimeError(f"Blocked untrusted types in artifacts.skops: {disallowed}")
    meta = sio.load(skops_path, trusted=ALLOWED_SKOPS_TYPES)

    # 2. Load native LightGBM Boosters
    lgb_boosters: Dict[str, lgb.Booster] = {}
    for horizon, fname in meta["lgbm_files"].items():
        lgb_boosters[horizon] = lgb.Booster(model_file=str(MODELS_DIR / fname))

    # 3. Load PyTorch MLP strictly with weights_only=True
    arch = meta["mlp_architecture"]
    mlp = SpaceWeatherMLP(in_features=arch["in_features"], out_features=arch["out_features"])
    state_dict = torch.load(
        MODELS_DIR / meta["mlp_weights_file"],
        map_location="cpu",
        weights_only=True,
    )
    mlp.load_state_dict(state_dict)
    mlp.eval()

    # 4. Load SHAP arrays (allow_pickle=False) & summary JSON
    shap_summary = json.loads((MODELS_DIR / "shap_summary.json").read_text(encoding="utf-8"))
    with np.load(MODELS_DIR / meta["shap_file"], allow_pickle=False) as npz:
        shap_arrays = {
            "shap_values": npz["shap_values"].copy(),
            "base_values": npz["base_values"].copy(),
            "sample_data": npz["sample_data"].copy(),
        }

    explainer_1h = shap.TreeExplainer(lgb_boosters["Dst_t+1h"])

    return {
        "verified_hashes": verified_hashes,
        "meta": meta,
        "scaler": meta["scaler"],
        "feature_names": meta["feature_names"],
        "horizons": meta["horizons"],
        "horizon_labels": meta["horizon_labels"],
        "conformal_bounds": meta["conformal_bounds"],
        "lgb_metrics": meta["lgb_metrics"],
        "nn_metrics": meta["nn_metrics"],
        "lgb_boosters": lgb_boosters,
        "mlp": mlp,
        "shap_summary": shap_summary,
        "shap_arrays": shap_arrays,
        "explainer_1h": explainer_1h,
    }


@st.cache_data(show_spinner="Loading verified NASA historical dataset...")
def load_historical_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    return df


# =============================================================================
# LIVE NOAA SWPC TELEMETRY FETCHER (5-SECOND TIMEOUT + FALLBACK)
# =============================================================================
def _safe_float(val: Any) -> Optional[float]:
    try:
        if val is None or val == "":
            return None
        f = float(val)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


@st.cache_data(ttl=60, show_spinner=False)
def fetch_live_noaa_swpc() -> Tuple[Optional[Dict[str, float]], str]:
    """Fetch real-time solar wind plasma, IMF, and Kyoto Dst from NOAA SWPC (5s timeout)."""
    try:
        r_wind = requests.get(NOAA_WIND_URL, timeout=5)
        r_wind.raise_for_status()
        wind_data = r_wind.json()

        r_mag = requests.get(NOAA_MAG_URL, timeout=5)
        r_mag.raise_for_status()
        mag_data = r_mag.json()

        r_dst = requests.get(NOAA_DST_URL, timeout=5)
        r_dst.raise_for_status()
        dst_data = r_dst.json()

        velocity = density = temp = None
        wind_ts = ""
        for row in reversed(wind_data):
            if not isinstance(row, dict):
                continue
            v = _safe_float(row.get("proton_speed") or row.get("speed"))
            n = _safe_float(row.get("proton_density") or row.get("density"))
            t = _safe_float(row.get("proton_temperature") or row.get("temperature"))
            if v is not None and n is not None:
                velocity = float(np.clip(v, 0.0, 2000.0))
                density = float(np.clip(n, 0.0, 200.0))
                temp = float(np.clip(t if t is not None else 150000.0, 1000.0, 5000000.0))
                wind_ts = str(row.get("time_tag", ""))
                break

        bx = by = bz = None
        for row in reversed(mag_data):
            if not isinstance(row, dict):
                continue
            x = _safe_float(row.get("bx_gsm"))
            y = _safe_float(row.get("by_gsm"))
            z = _safe_float(row.get("bz_gsm"))
            if z is not None:
                bx = float(np.clip(x if x is not None else 0.0, -100.0, 100.0))
                by = float(np.clip(y if y is not None else 0.0, -100.0, 100.0))
                bz = float(np.clip(z, -100.0, 100.0))
                break

        dst_val = None
        if isinstance(dst_data, list) and len(dst_data) > 1:
            for row in reversed(dst_data[1:]):
                if isinstance(row, list) and len(row) >= 2:
                    d = _safe_float(row[1])
                    if d is not None:
                        dst_val = float(np.clip(d, -600.0, 150.0))
                        break

        if velocity is None or bz is None:
            return None, "NOAA SWPC payload incomplete; using historical preset."

        telemetry = {
            "Velocity": velocity,
            "Proton_Density": density if density is not None else 5.0,
            "Temperature": temp if temp is not None else 150000.0,
            "IMF_Bx": bx if bx is not None else 0.0,
            "IMF_By": by if by is not None else 0.0,
            "IMF_Bz": bz,
            "Dst": dst_val if dst_val is not None else -10.0,
        }
        return telemetry, f"NOAA SWPC LIVE ({wind_ts or 'UTC'})"
    except Exception as exc:
        return None, f"NOAA SWPC offline ({type(exc).__name__}); using historical preset."


# =============================================================================
# SPACE PHYSICS & FEATURE ENGINEERING FOR INFERENCE
# =============================================================================
def classify_noaa_storm(dst_nT: float) -> Tuple[str, str, str, str]:
    """Return (G-scale label, descriptive category, hex color, severity css class)."""
    if dst_nT <= -250.0:
        return "G5 Extreme", "Extreme Superstorm", "#f87171", "kpi-crimson"
    if dst_nT <= -200.0:
        return "G4 Severe", "Severe Geomagnetic Storm", "#ef4444", "kpi-crimson"
    if dst_nT <= -100.0:
        return "G3 Strong", "Strong Geomagnetic Storm", "#f87171", "kpi-crimson"
    if dst_nT <= -50.0:
        return "G1–G2 Storm", "Minor to Moderate Storm", "#fbbf24", "kpi-amber"
    if dst_nT <= -30.0:
        return "G0 Unsettled", "Unsettled Magnetosphere", "#34d399", "kpi-emerald"
    return "G0 Quiet", "Quiet Geomagnetic Field", "#34d399", "kpi-emerald"


def compute_physics_diagnostics(
    velocity: float,
    density: float,
    temperature: float,
    bx: float,
    by: float,
    bz: float,
    dst_pred_1h: float,
) -> Dict[str, Any]:
    """Calculate Magnetopause Standoff (Rₘₚ), GIC risk, Drag, HF Radio Blackout, and Plasma Beta."""
    b_strength = float(np.sqrt(bx**2 + by**2 + bz**2))
    b_t = float(np.sqrt(by**2 + bz**2))
    theta_c = float(np.arctan2(abs(by), bz))
    e_y = float(-1e-3 * velocity * bz)  # mV/m
    p_dyn = float(1.6726e-6 * density * (velocity**2))  # nPa
    newell = float(
        (max(velocity, 1.0) ** (4.0 / 3.0))
        * (max(b_t, 0.1) ** (2.0 / 3.0))
        * (np.sin(theta_c / 2.0) ** (8.0 / 3.0))
    )

    # Shue et al. (1998) Magnetopause standoff distance Rₘₚ in Earth radii (Rₑ)
    r_mp = float(
        (10.22 + 1.29 * np.tanh(0.184 * (bz + 8.14)))
        * (max(p_dyn, 0.05) ** (-1.0 / 6.6))
    )
    r_mp = float(np.clip(r_mp, 4.0, 16.0))

    # Plasma Beta = P_thermal / P_magnetic
    k_b = 1.380649e-23
    mu_0 = 4.0 * np.pi * 1e-7
    p_thermal = (density * 1e6) * k_b * max(temperature, 1e3)
    p_mag = ((max(b_strength, 0.1) * 1e-9) ** 2) / (2.0 * mu_0)
    plasma_beta = float(np.clip(p_thermal / max(p_mag, 1e-18), 0.001, 100.0))

    if plasma_beta < 0.5 and b_strength > 10.0:
        regime = "ICME / Magnetic Cloud"
        regime_pill = "mc-pill-crimson"
    elif velocity > 520.0 and plasma_beta >= 0.5:
        regime = "CIR / High-Speed Stream"
        regime_pill = "mc-pill-amber"
    else:
        regime = "Ambient Solar Wind"
        regime_pill = "mc-pill-emerald"

    storm_mag = max(0.0, -dst_pred_1h)
    gic_a_per_km = float(np.clip(0.04 * storm_mag + 0.18 * max(e_y, 0.0) + 0.15 * p_dyn, 0.0, 45.0))
    drag_multiplier = float(np.clip(1.0 + 0.012 * storm_mag + 0.03 * p_dyn, 1.0, 8.5))

    hf_score = float(np.clip((storm_mag / 65.0) + (max(e_y, 0.0) / 10.0), 0.0, 5.0))
    hf_level = int(np.clip(np.floor(hf_score + 0.4), 0, 5))

    return {
        "B_Strength": b_strength,
        "E_y": e_y,
        "Dynamic_Pressure": p_dyn,
        "Newell_Coupling": newell,
        "R_mp": r_mp,
        "Plasma_Beta": plasma_beta,
        "Regime": regime,
        "Regime_Pill": regime_pill,
        "GIC_A_per_km": gic_a_per_km,
        "Drag_Multiplier": drag_multiplier,
        "HF_Score": hf_score,
        "HF_Level": hf_level,
    }


def build_feature_vector(
    feature_names: List[str],
    df_hist: pd.DataFrame,
    inputs: Dict[str, float],
    phys: Dict[str, Any],
) -> pd.DataFrame:
    """Construct strictly ordered 50-feature inference row from telemetry."""
    nearest_idx = int((df_hist["Dst"] - inputs["Dst"]).abs().idxmin())
    row = df_hist.loc[nearest_idx, feature_names].copy()

    direct_overrides = {
        "Velocity": inputs["Velocity"],
        "Proton_Density": inputs["Proton_Density"],
        "Temperature": inputs["Temperature"],
        "IMF_Bx": inputs["IMF_Bx"],
        "IMF_By": inputs["IMF_By"],
        "IMF_Bz": inputs["IMF_Bz"],
        "B_Strength": phys["B_Strength"],
        "Dst": inputs["Dst"],
        "E_y": phys["E_y"],
        "Dynamic_Pressure": phys["Dynamic_Pressure"],
        "Newell_Coupling": phys["Newell_Coupling"],
        "Velocity_lag1": inputs["Velocity"] * 0.98,
        "Velocity_lag3": inputs["Velocity"] * 0.95,
        "Velocity_lag6": inputs["Velocity"] * 0.92,
        "IMF_Bz_lag1": inputs["IMF_Bz"] * 0.95,
        "IMF_Bz_lag3": inputs["IMF_Bz"] * 0.85,
        "IMF_Bz_lag6": inputs["IMF_Bz"] * 0.75,
        "Dst_lag1": inputs["Dst"] * 0.95,
        "Dst_lag3": inputs["Dst"] * 0.85,
        "Dst_lag6": inputs["Dst"] * 0.75,
        "Velocity_rolling_mean_6h": inputs["Velocity"] * 0.96,
        "Velocity_rolling_mean_24h": inputs["Velocity"] * 0.90,
        "Proton_Density_rolling_mean_6h": inputs["Proton_Density"] * 0.95,
        "Proton_Density_rolling_mean_24h": inputs["Proton_Density"] * 0.88,
        "Temperature_rolling_mean_6h": inputs["Temperature"] * 0.95,
        "Temperature_rolling_mean_24h": inputs["Temperature"] * 0.90,
        "IMF_Bz_rolling_mean_6h": inputs["IMF_Bz"] * 0.88,
        "IMF_Bz_rolling_mean_24h": inputs["IMF_Bz"] * 0.72,
        "Dynamic_Pressure_rolling_mean_6h": phys["Dynamic_Pressure"] * 0.92,
        "Dynamic_Pressure_rolling_mean_24h": phys["Dynamic_Pressure"] * 0.80,
        "Newell_Coupling_rolling_mean_6h": phys["Newell_Coupling"] * 0.90,
        "Newell_Coupling_rolling_mean_24h": phys["Newell_Coupling"] * 0.75,
        "dBz_dt": inputs["IMF_Bz"] * 0.05,
        "dV_dt": inputs["Velocity"] * 0.02,
        "Thermospheric_Density_Multiplier": phys["Drag_Multiplier"],
        "GIC_Risk_A_per_km": phys["GIC_A_per_km"],
        "Plasma_Beta": phys["Plasma_Beta"],
        "Regime_Code": 2.0 if "ICME" in phys["Regime"] else (1.0 if "CIR" in phys["Regime"] else 0.0),
    }

    for key, val in direct_overrides.items():
        if key in row.index:
            row[key] = float(val)

    return pd.DataFrame([row.values], columns=feature_names, dtype=float)


def run_safe_inference(
    artifacts: Dict[str, Any],
    X_row: pd.DataFrame,
) -> Dict[str, Dict[str, float]]:
    """Run LightGBM Boosters and PyTorch MLP inside guarded inference logic."""
    horizons = artifacts["horizons"]
    lgb_preds: Dict[str, float] = {}
    for h in horizons:
        lgb_preds[h] = float(artifacts["lgb_boosters"][h].predict(X_row)[0])

    X_sc = artifacts["scaler"].transform(X_row)
    with torch.no_grad():
        nn_raw = artifacts["mlp"](torch.tensor(X_sc, dtype=torch.float32)).numpy()[0]
    nn_preds = {h: float(nn_raw[i]) for i, h in enumerate(horizons)}

    blend_preds = {h: float(0.5 * lgb_preds[h] + 0.5 * nn_preds[h]) for h in horizons}
    return {"LightGBM": lgb_preds, "PyTorch MLP": nn_preds, "Ensemble Blend": blend_preds}


# =============================================================================
# VISUALIZATION BUILDERS
# =============================================================================
def build_3d_aurora_globe(
    dst_pred_1h: float,
    center_lon: float,
    center_lat: float,
) -> go.Figure:
    """
    Aerospace-grade Plotly 3D Orthographic Globe with deep ocean (#060b19),
    glowing slate/cyan continent outlines (#1e3a5f), atmospheric rim halo,
    expanding polar Auroral Oval rings, and bottom-overlaid legend.
    """
    storm_mag = max(0.0, -dst_pred_1h)
    eq_lat = float(np.clip(68.0 - 0.068 * storm_mag, 40.0, 69.0))
    pole_lat = float(np.clip(eq_lat + 7.5 + 0.015 * storm_mag, eq_lat + 6.0, 82.0))
    mid_lat = 0.5 * (eq_lat + pole_lat)

    lons = np.linspace(-180.0, 180.0, 260)
    tilt_rad = np.deg2rad(lons + 72.6)
    north_eq = np.clip(eq_lat + 4.5 * np.cos(tilt_rad), 35.0, 85.0)
    north_mid = np.clip(mid_lat + 4.0 * np.cos(tilt_rad), 38.0, 87.0)
    north_pole = np.clip(pole_lat + 3.5 * np.cos(tilt_rad), 42.0, 89.0)

    south_eq = -np.clip(eq_lat + 4.5 * np.cos(tilt_rad + np.pi), 35.0, 85.0)
    south_mid = -np.clip(mid_lat + 4.0 * np.cos(tilt_rad + np.pi), 38.0, 87.0)

    if dst_pred_1h <= -200:
        oval_color, glow_color = "#fb7185", "rgba(244, 63, 94, 0.36)"
    elif dst_pred_1h <= -100:
        oval_color, glow_color = "#c084fc", "rgba(192, 132, 252, 0.34)"
    elif dst_pred_1h <= -50:
        oval_color, glow_color = "#38bdf8", "rgba(56, 189, 248, 0.34)"
    else:
        oval_color, glow_color = "#34d399", "rgba(52, 211, 153, 0.34)"

    fig = go.Figure()

    # Northern Auroral Oval
    fig.add_trace(
        go.Scattergeo(
            lon=lons,
            lat=north_eq,
            mode="lines",
            line=dict(width=3.6, color=oval_color),
            name=f"North Oval (~{eq_lat:.1f}°N)",
            hovertemplate="<b>North Auroral Boundary</b><br>Lat: %{lat:.1f}° | Lon: %{lon:.1f}°<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scattergeo(
            lon=lons,
            lat=north_mid,
            mode="lines",
            line=dict(width=11, color=glow_color),
            name="Auroral Peak Glow",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scattergeo(
            lon=lons,
            lat=north_pole,
            mode="lines",
            line=dict(width=1.6, color=oval_color, dash="dot"),
            showlegend=False,
            hoverinfo="skip",
        )
    )

    # Southern Auroral Oval
    fig.add_trace(
        go.Scattergeo(
            lon=lons,
            lat=south_eq,
            mode="lines",
            line=dict(width=3.6, color=oval_color),
            name=f"South Oval (~{eq_lat:.1f}°S)",
            hovertemplate="<b>South Auroral Boundary</b><br>Lat: %{lat:.1f}° | Lon: %{lon:.1f}°<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scattergeo(
            lon=lons,
            lat=south_mid,
            mode="lines",
            line=dict(width=11, color=glow_color),
            showlegend=False,
            hoverinfo="skip",
        )
    )

    # LEO Orbital Ground Track
    sat_lon = np.linspace(-180, 180, 140)
    sat_lat = 53.0 * np.sin(np.deg2rad(sat_lon * 1.5))
    fig.add_trace(
        go.Scattergeo(
            lon=sat_lon,
            lat=sat_lat,
            mode="lines",
            line=dict(width=1.6, color="#38bdf8", dash="dash"),
            name="LEO Orbit (53°)",
            hovertemplate="<b>LEO Orbital Track</b><br>Lat: %{lat:.1f}° | Lon: %{lon:.1f}°<extra></extra>",
        )
    )

    fig.update_geos(
        projection_type="orthographic",
        projection_rotation=dict(lon=center_lon, lat=center_lat, roll=0),
        showframe=True,
        framecolor="rgba(56, 189, 248, 0.55)",
        framewidth=2.2,
        showcoastlines=True,
        coastlinecolor="#38bdf8",
        coastlinewidth=0.85,
        showland=True,
        landcolor="#1e3a5f",
        showocean=True,
        oceancolor="#060b19",
        showcountries=True,
        countrycolor="#284c77",
        countrywidth=0.6,
        showlakes=False,
        lataxis=dict(showgrid=True, gridcolor="rgba(56, 189, 248, 0.12)", dtick=30),
        lonaxis=dict(showgrid=True, gridcolor="rgba(56, 189, 248, 0.12)", dtick=30),
        bgcolor="rgba(0,0,0,0)",
    )
    fig.update_layout(
        paper_bgcolor="#111827",
        plot_bgcolor="#111827",
        font=dict(family="JetBrains Mono, monospace", color="#e6edf3", size=11),
        hoverlabel=UNIFIED_HOVERLABEL,
        height=540,
        margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=0.02,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(13, 17, 23, 0.82)",
            bordercolor="rgba(56, 189, 248, 0.35)",
            borderwidth=1,
            font=dict(family="JetBrains Mono, monospace", size=10.5, color="#e2e8f0"),
        ),
    )
    return fig


def build_magnetopause_figure(r_mp: float) -> go.Figure:
    """Compact Magnetopause Standoff (Rₘₚ) gauge vs. Geosynchronous Orbit (6.6 Rₑ)."""
    bar_color = "#ef4444" if r_mp <= 6.6 else ("#f59e0b" if r_mp <= 8.5 else "#10b981")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=r_mp,
            number={"suffix": " Rₑ", "font": {"family": "JetBrains Mono, monospace", "color": "#f8fafc", "size": 30}},
            delta={
                "reference": 10.5,
                "suffix": " Rₑ",
                "font": {"family": "JetBrains Mono, monospace", "size": 13},
                "increasing": {"color": "#10b981"},
                "decreasing": {"color": "#ef4444"},
            },
            title={
                "text": "Magnetopause Standoff (Rₘₚ)<br><span style='font-size:11px;color:#94a3b8'>GEO Orbit Threshold: 6.6 Rₑ</span>",
                "font": {"family": "Space Grotesk, sans-serif", "color": "#e2e8f0", "size": 14},
            },
            gauge={
                "axis": {"range": [4, 15], "tickcolor": "#64748b", "tickfont": {"family": "JetBrains Mono, monospace", "size": 10}},
                "bar": {"color": bar_color},
                "bgcolor": "#0d1117",
                "bordercolor": "#1f2937",
                "steps": [
                    {"range": [4, 6.6], "color": "rgba(239, 68, 68, 0.28)"},
                    {"range": [6.6, 8.5], "color": "rgba(245, 158, 11, 0.22)"},
                    {"range": [8.5, 15], "color": "rgba(16, 185, 129, 0.16)"},
                ],
                "threshold": {
                    "line": {"color": "#38bdf8", "width": 3},
                    "thickness": 0.8,
                    "value": 6.6,
                },
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="#111827",
        font=dict(family="JetBrains Mono, monospace", color="#e6edf3"),
        height=250,
        margin=dict(l=16, r=16, t=52, b=6),
    )
    return fig


def build_multi_horizon_chart(
    current_dst: float,
    preds_all: Dict[str, Dict[str, float]],
    active_engine: str,
    horizons: List[str],
    conformal_bounds: Dict[str, Dict[str, float]],
) -> go.Figure:
    """Interactive multi-horizon trajectory with 95% conformal bands & NOAA thresholds."""
    x_hours = [0, 1, 3, 6, 12]
    x_labels = ["Now (t+0h)", "t+1h", "t+3h", "t+6h", "t+12h"]

    active_y = [current_dst] + [preds_all[active_engine][h] for h in horizons]
    lgb_y = [current_dst] + [preds_all["LightGBM"][h] for h in horizons]
    mlp_y = [current_dst] + [preds_all["PyTorch MLP"][h] for h in horizons]
    margins = [0.0] + [conformal_bounds[h]["margin_nT"] for h in horizons]

    upper = [y + m for y, m in zip(active_y, margins)]
    lower = [y - m for y, m in zip(active_y, margins)]

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=x_hours + x_hours[::-1],
            y=upper + lower[::-1],
            fill="toself",
            fillcolor="rgba(56, 189, 248, 0.16)",
            line=dict(color="rgba(56, 189, 248, 0.0)"),
            hoverinfo="skip",
            name="95% Conformal Uncertainty Band",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=x_hours,
            y=active_y,
            mode="lines+markers+text",
            text=[f"{v:.0f}" for v in active_y],
            textposition="top center",
            textfont=dict(family="JetBrains Mono, monospace", size=11, color="#e0f2fe"),
            line=dict(color="#38bdf8", width=3.5),
            marker=dict(size=10, color="#38bdf8", line=dict(color="#0d1117", width=2)),
            name=f"Active ({active_engine})",
            hovertemplate="<b>Horizon +%{x}h</b><br>Predicted Dst: %{y:.1f} nT<extra></extra>",
        )
    )

    if active_engine != "LightGBM":
        fig.add_trace(
            go.Scatter(
                x=x_hours,
                y=lgb_y,
                mode="lines+markers",
                line=dict(color="#34d399", width=2, dash="dot"),
                marker=dict(size=6),
                name="LightGBM Booster",
                hovertemplate="<b>LightGBM (+%{x}h)</b><br>Dst: %{y:.1f} nT<extra></extra>",
            )
        )
    if active_engine != "PyTorch MLP":
        fig.add_trace(
            go.Scatter(
                x=x_hours,
                y=mlp_y,
                mode="lines+markers",
                line=dict(color="#c084fc", width=2, dash="dash"),
                marker=dict(size=6),
                name="PyTorch MLP",
                hovertemplate="<b>PyTorch MLP (+%{x}h)</b><br>Dst: %{y:.1f} nT<extra></extra>",
            )
        )

    thresholds = [
        (-30, "Unsettled (-30 nT)", "#38bdf8"),
        (-50, "G1 Active (-50 nT)", "#fbbf24"),
        (-100, "G3 Strong (-100 nT)", "#fb923c"),
        (-200, "G4/G5 Severe (-200 nT)", "#f87171"),
    ]
    for level, label, color in thresholds:
        fig.add_hline(
            y=level,
            line_dash="dash",
            line_color=color,
            line_width=1.2,
            annotation_text=label,
            annotation_position="bottom right",
            annotation_font=dict(family="JetBrains Mono, monospace", color=color, size=10.5),
        )

    y_min = min(min(lower), -220) - 25
    y_max = max(max(upper), 30) + 20

    fig.update_layout(
        paper_bgcolor="#111827",
        plot_bgcolor="#0b1120",
        font=dict(family="JetBrains Mono, monospace", color="#e6edf3", size=11),
        hoverlabel=UNIFIED_HOVERLABEL,
        height=450,
        xaxis=dict(
            title=dict(text="Forecast Horizon", font=dict(family="Space Grotesk, sans-serif", size=13)),
            tickmode="array",
            tickvals=x_hours,
            ticktext=x_labels,
            gridcolor="#1f2937",
        ),
        yaxis=dict(
            title=dict(text="Geomagnetic Dst Index (nT)", font=dict(family="Space Grotesk, sans-serif", size=13)),
            range=[y_min, y_max],
            gridcolor="#1f2937",
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=20, r=20, t=42, b=20),
    )
    return fig


def build_risk_gauge(
    title: str,
    value: float,
    max_val: float,
    suffix: str,
    thresholds: Tuple[float, float],
) -> go.Figure:
    """Aerospace-styled Plotly gauge for Infrastructure Risk Matrix."""
    t_warn, t_crit = thresholds
    bar_color = "#ef4444" if value >= t_crit else ("#f59e0b" if value >= t_warn else "#10b981")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            number={"suffix": suffix, "font": {"family": "JetBrains Mono, monospace", "color": "#f8fafc", "size": 28}},
            title={"text": title, "font": {"family": "Space Grotesk, sans-serif", "color": "#e2e8f0", "size": 14}},
            gauge={
                "axis": {"range": [0, max_val], "tickcolor": "#64748b", "tickfont": {"family": "JetBrains Mono, monospace", "size": 10}},
                "bar": {"color": bar_color},
                "bgcolor": "#0d1117",
                "bordercolor": "#1f2937",
                "steps": [
                    {"range": [0, t_warn], "color": "rgba(16, 185, 129, 0.16)"},
                    {"range": [t_warn, t_crit], "color": "rgba(245, 158, 11, 0.22)"},
                    {"range": [t_crit, max_val], "color": "rgba(239, 68, 68, 0.28)"},
                ],
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="#111827",
        font=dict(family="JetBrains Mono, monospace", color="#e6edf3"),
        height=255,
        margin=dict(l=16, r=16, t=52, b=8),
    )
    return fig


def build_shap_waterfall(
    explainer: shap.TreeExplainer,
    X_row: pd.DataFrame,
    feature_names: List[str],
    top_k: int = 12,
) -> Tuple[go.Figure, List[Tuple[str, float, float]]]:
    """Compute live SHAP contributions for active telemetry and render Plotly Waterfall."""
    shap_vals = np.asarray(explainer.shap_values(X_row), dtype=float).reshape(-1)
    base_val = float(np.asarray(explainer.expected_value).reshape(-1)[0])
    feat_vals = X_row.iloc[0].values

    order = np.argsort(np.abs(shap_vals))[::-1][:top_k]
    top_items = [(feature_names[i], float(shap_vals[i]), float(feat_vals[i])) for i in order]
    other_sum = float(np.sum(shap_vals) - sum(item[1] for item in top_items))

    labels = ["Base Value"] + [f"{f} ({v:.1f})" for f, _, v in top_items] + ["Other Features", "Predicted Dst (t+1h)"]
    measures = ["absolute"] + ["relative"] * len(top_items) + ["relative", "total"]
    y_vals = [base_val] + [s for _, s, _ in top_items] + [other_sum, 0.0]

    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=measures,
            x=labels,
            y=y_vals,
            connector={"line": {"color": "#334155"}},
            increasing={"marker": {"color": "#10b981"}},
            decreasing={"marker": {"color": "#ef4444"}},
            totals={"marker": {"color": "#38bdf8"}},
            text=[
                f"{v:+.1f}" if m == "relative" else f"{(base_val + np.sum(shap_vals)) if m == 'total' else v:.1f}"
                for v, m in zip(y_vals, measures)
            ],
            textposition="outside",
            textfont=dict(family="JetBrains Mono, monospace", size=10.5),
            hovertemplate="<b>%{x}</b><br>Contribution: %{y:+.2f} nT<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(
            text="Live Feature Contributions to Dst (t+1h) Prediction (nT)",
            font=dict(family="Space Grotesk, sans-serif", size=15, color="#f8fafc"),
        ),
        paper_bgcolor="#111827",
        plot_bgcolor="#0b1120",
        font=dict(family="JetBrains Mono, monospace", color="#e6edf3", size=11),
        hoverlabel=UNIFIED_HOVERLABEL,
        height=460,
        xaxis=dict(tickangle=-35, gridcolor="#1f2937"),
        yaxis=dict(
            title=dict(text="Dst Contribution (nT)", font=dict(family="Space Grotesk, sans-serif", size=12)),
            gridcolor="#1f2937",
        ),
        margin=dict(l=20, r=20, t=52, b=112),
    )
    return fig, top_items


# =============================================================================
# REPORTLAB PDF MISSION REPORT GENERATOR
# =============================================================================
def generate_mission_pdf(
    source_label: str,
    active_engine: str,
    inputs: Dict[str, float],
    phys: Dict[str, Any],
    preds_all: Dict[str, Dict[str, float]],
    conformal_bounds: Dict[str, Dict[str, float]],
    horizons: List[str],
    top_shap: List[Tuple[str, float, float]],
    briefing_text: str,
    verified_hashes: Dict[str, str],
) -> bytes:
    """Generate an executive Space Weather Mission Report PDF in memory using ReportLab."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "MCTitle", parent=styles["Title"], textColor=colors.HexColor("#0284c7"), fontSize=17, spaceAfter=6
    )
    h2_style = ParagraphStyle(
        "MCH2", parent=styles["Heading2"], textColor=colors.HexColor("#0f172a"), fontSize=12, spaceBefore=10, spaceAfter=4
    )
    body_style = ParagraphStyle("MCBody", parent=styles["BodyText"], fontSize=9.5, leading=13)
    mono_style = ParagraphStyle("MCMono", parent=styles["Code"], fontSize=7.5, leading=10)

    ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    dst_1h = preds_all[active_engine]["Dst_t+1h"]
    g_scale, g_desc, _, _ = classify_noaa_storm(dst_1h)

    story = [
        Paragraph("SPACE WEATHER AI — MISSION CONTROL SITUATIONAL REPORT", title_style),
        Paragraph(
            f"<b>Generated:</b> {ts_utc} &nbsp;|&nbsp; <b>Telemetry Source:</b> {source_label} &nbsp;|&nbsp; "
            f"<b>Engine:</b> {active_engine}",
            body_style,
        ),
        Paragraph(
            f"<b>Alert Classification:</b> {g_scale} ({g_desc}) &nbsp;|&nbsp; "
            f"<b>Solar Wind Regime:</b> {phys['Regime']}",
            body_style,
        ),
        Spacer(1, 8),
        Paragraph("1. Executive Threat Briefing", h2_style),
        Paragraph(briefing_text.replace("\n", "<br/>"), body_style),
        Spacer(1, 8),
        Paragraph("2. Multi-Horizon Dst Forecast & 95% Conformal Bounds", h2_style),
    ]

    forecast_rows = [["Horizon", "Active Forecast (nT)", "LightGBM (nT)", "PyTorch MLP (nT)", "95% Conformal Margin"]]
    for h in horizons:
        m = conformal_bounds[h]["margin_nT"]
        forecast_rows.append(
            [
                h,
                f"{preds_all[active_engine][h]:.1f} nT",
                f"{preds_all['LightGBM'][h]:.1f} nT",
                f"{preds_all['PyTorch MLP'][h]:.1f} nT",
                f"+/- {m:.2f} nT",
            ]
        )

    t_fc = Table(forecast_rows, colWidths=[1.1 * inch, 1.5 * inch, 1.3 * inch, 1.3 * inch, 1.6 * inch])
    t_fc.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"),
            ]
        )
    )
    story.append(t_fc)
    story.append(Spacer(1, 8))

    story.append(Paragraph("3. Telemetry & Infrastructure Risk Matrix", h2_style))
    risk_rows = [
        ["Parameter", "Current Value", "Operational Assessment"],
        ["Solar Wind Velocity", f"{inputs['Velocity']:.1f} km/s", "High-speed stream" if inputs["Velocity"] > 550 else "Nominal"],
        ["IMF Bz (GSM)", f"{inputs['IMF_Bz']:.1f} nT", "Strong southward coupling" if inputs["IMF_Bz"] < -10 else "Moderate/Quiet"],
        ["Magnetopause Standoff (Rmp)", f"{phys['R_mp']:.2f} Re", "GEO SATELLITE EXPOSURE" if phys["R_mp"] <= 6.6 else "Outside GEO (6.6 Re)"],
        ["Power Grid GIC Risk", f"{phys['GIC_A_per_km']:.2f} A/km", "Transformer alert" if phys["GIC_A_per_km"] >= 8 else "Nominal"],
        ["LEO Satellite Drag Factor", f"{phys['Drag_Multiplier']:.2f}x", "Elevated orbit decay" if phys["Drag_Multiplier"] >= 2.5 else "Nominal"],
        ["Polar HF Radio Blackout", f"R{phys['HF_Level']}", "Polar route degradation" if phys["HF_Level"] >= 3 else "Nominal"],
        ["Plasma Beta", f"{phys['Plasma_Beta']:.3f}", phys["Regime"]],
    ]
    t_risk = Table(risk_rows, colWidths=[2.1 * inch, 1.5 * inch, 3.2 * inch])
    t_risk.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
            ]
        )
    )
    story.append(t_risk)
    story.append(Spacer(1, 8))

    story.append(Paragraph("4. Top SHAP Feature Drivers (t+1h)", h2_style))
    shap_lines = ", ".join([f"{f}: {s:+.2f} nT" for f, s, _ in top_shap[:6]])
    story.append(Paragraph(shap_lines, body_style))
    story.append(Spacer(1, 8))

    story.append(Paragraph("5. Cryptographic Integrity Manifest (SHA-256 Verified)", h2_style))
    hash_summary = "<br/>".join([f"{k}: {v[:24]}..." for k, v in sorted(verified_hashes.items())])
    story.append(Paragraph(hash_summary, mono_style))

    doc.build(story)
    return buffer.getvalue()


# =============================================================================
# MAIN APPLICATION
# =============================================================================
def main() -> None:
    try:
        artifacts = load_verified_artifacts()
        df_hist = load_historical_data()
    except Exception as exc:
        st.error(f"CRITICAL SECURITY / INITIALIZATION ERROR: {exc}")
        st.stop()

    # -------------------------------------------------------------------------
    # COMPACT SIDEBAR: LIVE STREAM, PRESET, ENGINE, 2-COL TELEMETRY PARAMETERS
    # -------------------------------------------------------------------------
    with st.sidebar:
        st.markdown(
            """
            <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:8px;">
                <span style="font-family:'Space Grotesk',sans-serif;font-size:1.15rem;font-weight:700;color:#f8fafc;">🛰️ Mission Control</span>
                <span class="mc-pill mc-pill-emerald" style="font-size:0.65rem;padding:2px 8px;">SHA-256 OK</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        live_enabled = st.toggle("Connect to Live NOAA SWPC Stream", value=False)
        preset_name = st.selectbox(
            "Scenario Preset / Fallback",
            options=list(PRESETS.keys()),
            index=2,
        )

        active_defaults = PRESETS[preset_name].copy()
        source_label = f"PRESET: {preset_name.upper()}"
        is_live_connected = False

        if live_enabled:
            live_data, status_msg = fetch_live_noaa_swpc()
            if live_data is not None:
                active_defaults = live_data
                source_label = status_msg
                is_live_connected = True
                st.success(status_msg)
            else:
                st.warning(status_msg)

        active_engine = st.selectbox(
            "Forecasting Engine",
            options=["Ensemble Blend", "LightGBM", "PyTorch MLP"],
            index=0,
        )

        with st.container(border=True):
            st.markdown(
                '<div class="mc-panel-title" style="margin-bottom:6px;">Telemetry Parameters</div>',
                unsafe_allow_html=True,
            )

            velocity = st.slider(
                "Solar Wind Velocity (km/s)",
                min_value=0.0,
                max_value=2000.0,
                value=float(np.clip(active_defaults["Velocity"], 0.0, 2000.0)),
                step=5.0,
            )
            imf_bz = st.slider(
                "IMF Bz GSM (nT)",
                min_value=-100.0,
                max_value=100.0,
                value=float(np.clip(active_defaults["IMF_Bz"], -100.0, 100.0)),
                step=0.5,
            )
            current_dst = st.slider(
                "Current Observed Dst (nT)",
                min_value=-600.0,
                max_value=150.0,
                value=float(np.clip(active_defaults["Dst"], -600.0, 150.0)),
                step=1.0,
            )

            col_d, col_t = st.columns(2)
            with col_d:
                density = st.number_input(
                    "Density (cm⁻³)",
                    min_value=0.0,
                    max_value=200.0,
                    value=float(np.clip(active_defaults["Proton_Density"], 0.0, 200.0)),
                    step=0.5,
                )
            with col_t:
                temperature = st.number_input(
                    "Temp (K)",
                    min_value=1000.0,
                    max_value=5000000.0,
                    value=float(np.clip(active_defaults["Temperature"], 1000.0, 5000000.0)),
                    step=10000.0,
                )

            col_bx, col_by = st.columns(2)
            with col_bx:
                imf_bx = st.number_input(
                    "IMF Bx (nT)",
                    min_value=-100.0,
                    max_value=100.0,
                    value=float(np.clip(active_defaults["IMF_Bx"], -100.0, 100.0)),
                    step=0.5,
                )
            with col_by:
                imf_by = st.number_input(
                    "IMF By (nT)",
                    min_value=-100.0,
                    max_value=100.0,
                    value=float(np.clip(active_defaults["IMF_By"], -100.0, 100.0)),
                    step=0.5,
                )

    inputs = {
        "Velocity": float(velocity),
        "Proton_Density": float(density),
        "Temperature": float(temperature),
        "IMF_Bx": float(imf_bx),
        "IMF_By": float(imf_by),
        "IMF_Bz": float(imf_bz),
        "Dst": float(current_dst),
    }

    # -------------------------------------------------------------------------
    # GUARDED INFERENCE PIPELINE
    # -------------------------------------------------------------------------
    try:
        prelim_phys = compute_physics_diagnostics(
            velocity, density, temperature, imf_bx, imf_by, imf_bz, current_dst
        )
        X_row = build_feature_vector(artifacts["feature_names"], df_hist, inputs, prelim_phys)
        preds_all = run_safe_inference(artifacts, X_row)
        dst_1h = preds_all[active_engine]["Dst_t+1h"]
        phys = compute_physics_diagnostics(
            velocity, density, temperature, imf_bx, imf_by, imf_bz, dst_1h
        )
        shap_fig, top_shap = build_shap_waterfall(
            artifacts["explainer_1h"], X_row, artifacts["feature_names"], top_k=12
        )
    except Exception as exc:
        st.error(f"Inference error — inputs rejected or model failed safely: {exc}")
        st.stop()

    g_scale, g_desc, g_color, severity_cls = classify_noaa_storm(dst_1h)
    margin_1h = artifacts["conformal_bounds"]["Dst_t+1h"]["margin_nT"]
    mp_cls = "kpi-crimson" if phys["R_mp"] <= 6.6 else ("kpi-amber" if phys["R_mp"] <= 8.5 else "kpi-emerald")
    mp_color = "#f87171" if phys["R_mp"] <= 6.6 else ("#fbbf24" if phys["R_mp"] <= 8.5 else "#34d399")
    dot_cls = "pulse-dot-live" if is_live_connected else "pulse-dot-sim"
    source_pill_cls = "mc-pill-emerald" if is_live_connected else "mc-pill-cyan"

    # -------------------------------------------------------------------------
    # SLEEK AEROSPACE TOP HEADER BAR
    # -------------------------------------------------------------------------
    st.markdown(
        f"""
        <div class="mc-header">
            <div class="mc-header-left">
                <span class="pulse-dot {dot_cls}"></span>
                <div>
                    <div class="mc-title">SPACE WEATHER AI // MISSION CONTROL</div>
                    <div class="mc-subtitle">DSCOVR L1 TELEMETRY &bull; MULTI-HORIZON GEOMAGNETIC FORECASTING</div>
                </div>
            </div>
            <div class="mc-pills">
                <span class="mc-pill {source_pill_cls}">{source_label}</span>
                <span class="mc-pill mc-pill-cyan">ENGINE: {active_engine.upper()}</span>
                <span class="mc-pill mc-pill-emerald">SHA-256 VERIFIED</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # -------------------------------------------------------------------------
    # FOUR SEVERITY-REACTIVE GLASSMORPHIC KPI CARDS
    # -------------------------------------------------------------------------
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""<div class="kpi-card {severity_cls}">
                <div class="kpi-label">Predicted Dst (t+1h)</div>
                <div class="kpi-value" style="color:{g_color};">{dst_1h:.1f} nT</div>
                <div class="kpi-badges">
                    <span class="micro-badge">95% CI: ±{margin_1h:.1f} nT</span>
                    <span class="micro-badge">Now: {current_dst:.0f} nT</span>
                </div>
            </div>""",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""<div class="kpi-card {severity_cls}">
                <div class="kpi-label">NOAA Storm Alert</div>
                <div class="kpi-value" style="color:{g_color};">{g_scale}</div>
                <div class="kpi-badges">
                    <span class="micro-badge">{g_desc}</span>
                </div>
            </div>""",
            unsafe_allow_html=True,
        )
    with c3:
        mp_status = "GEO EXPOSED (< 6.6 Rₑ)" if phys["R_mp"] <= 6.6 else "OUTSIDE GEO (6.6 Rₑ)"
        st.markdown(
            f"""<div class="kpi-card {mp_cls}">
                <div class="kpi-label">Magnetopause Standoff (Rₘₚ)</div>
                <div class="kpi-value" style="color:{mp_color};">{phys['R_mp']:.2f} Rₑ</div>
                <div class="kpi-badges">
                    <span class="micro-badge">{mp_status}</span>
                </div>
            </div>""",
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f"""<div class="kpi-card kpi-cyan">
                <div class="kpi-label">Coupling &amp; Dynamic Pressure</div>
                <div class="kpi-value" style="color:#7dd3fc;">{phys['E_y']:.1f} mV/m</div>
                <div class="kpi-badges">
                    <span class="micro-badge">Pdyn: {phys['Dynamic_Pressure']:.1f} nPa</span>
                    <span class="micro-badge">β: {phys['Plasma_Beta']:.2f}</span>
                </div>
            </div>""",
            unsafe_allow_html=True,
        )

    # -------------------------------------------------------------------------
    # FIVE-TAB COMMAND CENTER
    # -------------------------------------------------------------------------
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "🌍 3D Earth & Aurora Globe",
            "📈 Multi-Horizon Forecast",
            "⚡ Infrastructure Risk Matrix",
            "🧠 SHAP AI Diagnostics",
            "📋 Executive Copilot & PDF Export",
        ]
    )

    # --- TAB 1: 3D EARTH & AURORA GLOBE ---
    with tab1:
        col_globe, col_mp = st.columns([1.85, 1.15])
        with col_globe:
            viewpoint = st.radio(
                "Orbital Camera Viewpoint",
                options=["North Pole / Americas", "Europe / North Atlantic", "Asia-Pacific", "South Pole"],
                horizontal=True,
            )
            cam_map = {
                "North Pole / Americas": (-85.0, 58.0),
                "Europe / North Atlantic": (10.0, 58.0),
                "Asia-Pacific": (125.0, 50.0),
                "South Pole": (0.0, -70.0),
            }
            clon, clat = cam_map[viewpoint]
            st.plotly_chart(build_3d_aurora_globe(dst_1h, clon, clat), use_container_width=True)

        with col_mp:
            st.plotly_chart(build_magnetopause_figure(phys["R_mp"]), use_container_width=True)
            eq_lat = float(np.clip(68.0 - 0.068 * max(0.0, -dst_1h), 40.0, 69.0))
            st.markdown(
                f"""
                <div class="mc-panel">
                    <div class="mc-panel-title">Magnetospheric Geometry</div>
                    <div class="kv-grid">
                        <div class="kv-key">Auroral Reach</div>
                        <div class="kv-val">~{eq_lat:.1f}° Geomagnetic Lat</div>
                        <div class="kv-divider"></div>
                        <div class="kv-key">Total IMF |B|</div>
                        <div class="kv-val">{phys['B_Strength']:.1f} nT</div>
                        <div class="kv-divider"></div>
                        <div class="kv-key">Newell Coupling</div>
                        <div class="kv-val">{phys['Newell_Coupling']:,.0f}</div>
                        <div class="kv-divider"></div>
                        <div class="kv-key">Dynamic Pressure (Pdyn)</div>
                        <div class="kv-val">{phys['Dynamic_Pressure']:.2f} nPa</div>
                        <div class="kv-divider"></div>
                        <div class="kv-key">Solar Wind Regime</div>
                        <div class="kv-val"><span class="mc-pill {phys['Regime_Pill']}" style="font-size:0.70rem;padding:3px 9px;">{phys['Regime']}</span></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # --- TAB 2: MULTI-HORIZON FORECAST ---
    with tab2:
        st.plotly_chart(
            build_multi_horizon_chart(
                current_dst,
                preds_all,
                active_engine,
                artifacts["horizons"],
                artifacts["conformal_bounds"],
            ),
            use_container_width=True,
        )

        rows = []
        for lbl, h in zip(artifacts["horizon_labels"], artifacts["horizons"]):
            cb = artifacts["conformal_bounds"][h]
            lgb_m = artifacts["lgb_metrics"][h]
            nn_m = artifacts["nn_metrics"][h]
            rows.append(
                {
                    "Horizon": lbl,
                    "Active Pred (nT)": round(preds_all[active_engine][h], 2),
                    "LightGBM (nT)": round(preds_all["LightGBM"][h], 2),
                    "PyTorch MLP (nT)": round(preds_all["PyTorch MLP"][h], 2),
                    "95% Margin (±nT)": round(cb["margin_nT"], 2),
                    "LGBM Test RMSE": round(lgb_m["RMSE"], 2),
                    "MLP Test RMSE": round(nn_m["RMSE"], 2),
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        with st.expander("Historical Benchmark: May 10–12, 2024 G5 Superstorm Replay"):
            storm_df = df_hist[
                (df_hist["Timestamp"] >= "2024-05-10") & (df_hist["Timestamp"] <= "2024-05-13")
            ]
            if not storm_df.empty:
                fig_replay = go.Figure()
                fig_replay.add_trace(
                    go.Scatter(
                        x=storm_df["Timestamp"],
                        y=storm_df["Dst"],
                        mode="lines",
                        name="Observed Kyoto Dst (nT)",
                        line=dict(color="#f87171", width=2.5),
                    )
                )
                fig_replay.add_trace(
                    go.Scatter(
                        x=storm_df["Timestamp"],
                        y=storm_df["IMF_Bz"] * 10.0,
                        mode="lines",
                        name="IMF Bz × 10 (nT)",
                        line=dict(color="#38bdf8", width=1.6, dash="dot"),
                    )
                )
                fig_replay.update_layout(
                    paper_bgcolor="#111827",
                    plot_bgcolor="#0b1120",
                    font=dict(family="JetBrains Mono, monospace", color="#e6edf3", size=11),
                    hoverlabel=UNIFIED_HOVERLABEL,
                    height=300,
                    margin=dict(l=20, r=20, t=20, b=20),
                )
                st.plotly_chart(fig_replay, use_container_width=True)

    # --- TAB 3: INFRASTRUCTURE RISK MATRIX ---
    with tab3:
        g1, g2, g3 = st.columns(3)
        with g1:
            st.plotly_chart(
                build_risk_gauge("Power Grid GIC Load", phys["GIC_A_per_km"], 35.0, " A/km", (6.0, 14.0)),
                use_container_width=True,
            )
        with g2:
            st.plotly_chart(
                build_risk_gauge("LEO Satellite Drag Factor", phys["Drag_Multiplier"], 8.0, "x", (2.2, 4.5)),
                use_container_width=True,
            )
        with g3:
            st.plotly_chart(
                build_risk_gauge(
                    f"Aviation Polar HF Blackout (R{phys['HF_Level']})",
                    float(phys["HF_Level"]),
                    5.0,
                    " / 5",
                    (2.0, 4.0),
                ),
                use_container_width=True,
            )

        r_col1, r_col2 = st.columns(2)
        with r_col1:
            st.markdown(
                f"""
                <div class="mc-panel">
                    <div class="mc-panel-title">CME vs. CIR Plasma Beta Classification</div>
                    <div class="kv-grid">
                        <div class="kv-key">Classified Regime</div>
                        <div class="kv-val"><span class="mc-pill {phys['Regime_Pill']}">{phys['Regime']}</span></div>
                        <div class="kv-divider"></div>
                        <div class="kv-key">Plasma Beta (β)</div>
                        <div class="kv-val">{phys['Plasma_Beta']:.3f}</div>
                        <div class="kv-divider"></div>
                        <div class="kv-key">Dynamic Pressure (Pdyn)</div>
                        <div class="kv-val">{phys['Dynamic_Pressure']:.2f} nPa</div>
                    </div>
                    <div style="font-size:0.80rem;color:#94a3b8;margin-top:10px;">
                        Low β (&lt; 0.5) paired with elevated |B| (&gt; 10 nT) indicates a coherent Magnetic Cloud / ICME driver.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with r_col2:
            grid_msg = "Initiate transformer reactive-power reserve & GIC monitoring." if phys["GIC_A_per_km"] >= 6 else "Nominal high-voltage grid operations."
            sat_msg = "Schedule LEO drag-compensation burns & attitude margin checks." if phys["Drag_Multiplier"] >= 2.2 else "Standard ephemeris updates."
            hf_msg = f"Prepare SATCOM backup for high-latitude HF blackout (R{phys['HF_Level']})." if phys["HF_Level"] >= 2 else "Clear polar HF radio propagation."
            st.markdown(
                f"""
                <div class="mc-panel">
                    <div class="mc-panel-title">Critical Infrastructure Guidance</div>
                    <div class="kv-grid">
                        <div class="kv-key">Power Grids</div>
                        <div class="kv-val" style="font-family:'Space Grotesk',sans-serif;font-weight:500;">{grid_msg}</div>
                        <div class="kv-divider"></div>
                        <div class="kv-key">LEO Satellites</div>
                        <div class="kv-val" style="font-family:'Space Grotesk',sans-serif;font-weight:500;">{sat_msg}</div>
                        <div class="kv-divider"></div>
                        <div class="kv-key">Polar Aviation</div>
                        <div class="kv-val" style="font-family:'Space Grotesk',sans-serif;font-weight:500;">{hf_msg}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # --- TAB 4: SHAP AI DIAGNOSTICS ---
    with tab4:
        st.plotly_chart(shap_fig, use_container_width=True)

        st.markdown('<div class="mc-panel-title" style="margin-top:8px;">Global Test-Set Feature Importance (Mean |SHAP|)</div>', unsafe_allow_html=True)
        top_global = pd.DataFrame(artifacts["shap_summary"]["top_features"][:15])
        fig_global = go.Figure(
            go.Bar(
                x=top_global["mean_abs_shap"][::-1],
                y=top_global["feature"][::-1],
                orientation="h",
                marker_color="#38bdf8",
                hovertemplate="<b>%{y}</b><br>Mean |SHAP|: %{x:.3f} nT<extra></extra>",
            )
        )
        fig_global.update_layout(
            paper_bgcolor="#111827",
            plot_bgcolor="#0b1120",
            font=dict(family="JetBrains Mono, monospace", color="#e6edf3", size=11),
            hoverlabel=UNIFIED_HOVERLABEL,
            height=400,
            xaxis=dict(
                title=dict(text="Mean |SHAP Value| (nT)", font=dict(family="Space Grotesk, sans-serif", size=12)),
                gridcolor="#1f2937",
            ),
            yaxis=dict(gridcolor="#1f2937"),
            margin=dict(l=20, r=20, t=16, b=20),
        )
        st.plotly_chart(fig_global, use_container_width=True)

    # --- TAB 5: EXECUTIVE COPILOT & PDF EXPORT ---
    with tab5:
        dst_6h = preds_all[active_engine]["Dst_t+6h"]
        dst_12h = preds_all[active_engine]["Dst_t+12h"]
        top_driver_str = ", ".join([f"{f} ({s:+.1f} nT)" for f, s, _ in top_shap[:3]])

        briefing_text = (
            f"Current solar wind telemetry ({velocity:.0f} km/s, IMF Bz = {imf_bz:.1f} nT, "
            f"Pdyn = {phys['Dynamic_Pressure']:.1f} nPa) is classified under the "
            f"{phys['Regime']} regime (Plasma Beta = {phys['Plasma_Beta']:.3f}).\n\n"
            f"The {active_engine} forecasting engine projects Dst reaching {dst_1h:.1f} nT (+/- {margin_1h:.1f} nT) "
            f"at t+1h ({g_scale} — {g_desc}), evolving to {dst_6h:.1f} nT at t+6h and {dst_12h:.1f} nT at t+12h. "
            f"Primary AI attribution drivers for the 1-hour forecast are {top_driver_str}.\n\n"
            f"Magnetopause standoff (Rₘₚ) is compressed to {phys['R_mp']:.2f} Rₑ "
            f"({'WARNING: inside geosynchronous orbit at 6.6 Rₑ' if phys['R_mp'] <= 6.6 else 'safely outside geosynchronous orbit at 6.6 Rₑ'}). "
            f"Estimated infrastructure impacts: Power Grid GIC load of {phys['GIC_A_per_km']:.2f} A/km, "
            f"LEO thermospheric drag multiplier of {phys['Drag_Multiplier']:.2f}x, and Polar Aviation HF Blackout level R{phys['HF_Level']}."
        )

        st.markdown(
            f"""
            <div class="mc-panel">
                <div class="mc-panel-title">Executive Copilot Situational Briefing</div>
                <div style="font-size:0.95rem;line-height:1.65;color:#e2e8f0;">
                    {briefing_text.replace(chr(10), "<br/>")}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        pdf_bytes = generate_mission_pdf(
            source_label=source_label,
            active_engine=active_engine,
            inputs=inputs,
            phys=phys,
            preds_all=preds_all,
            conformal_bounds=artifacts["conformal_bounds"],
            horizons=artifacts["horizons"],
            top_shap=top_shap,
            briefing_text=briefing_text,
            verified_hashes=artifacts["verified_hashes"],
        )

        st.download_button(
            label="📄 Download Mission Report (PDF)",
            data=pdf_bytes,
            file_name=f"space_weather_mission_report_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M')}.pdf",
            mime="application/pdf",
            type="primary",
        )

        with st.expander("Cryptographic Artifact Integrity Audit (SHA-256)"):
            audit_df = pd.DataFrame(
                [{"Artifact": k, "SHA-256": v, "Status": "VERIFIED"} for k, v in sorted(artifacts["verified_hashes"].items())]
            )
            st.dataframe(audit_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
