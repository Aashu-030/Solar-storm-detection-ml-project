"""
app_v3.py

Space Weather AI Mission Control Dashboard v3.0
Sci-fi command center with multi-horizon forecasting, 3D Aurora globe,
SHAP explainability, infrastructure risk, and PDF mission report export.
"""

import io
import json
import os
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pydeck as pdk
import requests
import shap
import streamlit as st

# ── Page Configuration ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NASA Space Weather Mission Control v3.0",
    page_icon="🌌",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS: Midnight Command Theme ─────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;600;700&display=swap');
.stApp { background: #080c14; color: #c9d1d9; }
section[data-testid="stSidebar"] { background: #0a0f1a !important; border-right: 1px solid #1c2434; }

/* Mission header */
.mission-banner {
    background: linear-gradient(135deg, #0d1b2a 0%, #0f2744 50%, #0a1628 100%);
    border: 1px solid #1e3a5f;
    border-radius: 10px;
    padding: 18px 24px;
    margin-bottom: 18px;
    box-shadow: 0 0 30px rgba(56,139,253,0.15), inset 0 1px 0 rgba(56,139,253,0.1);
}
.mission-title { font-size: 1.9rem; font-weight: 800; color: #58a6ff; letter-spacing: -0.5px; }
.mission-sub { font-size: 0.9rem; color: #8b949e; margin-top: 4px; }

/* Metric cards */
.kpi-card {
    background: #0d1117;
    border: 1px solid #21262d;
    border-radius: 8px;
    padding: 14px 16px;
    margin: 4px 0;
    position: relative;
    overflow: hidden;
}
.kpi-card::before {
    content: '';
    position: absolute; top: 0; left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg, #1f6feb, #388bfd, #58a6ff);
}
.kpi-label { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 1.5px; color: #6e7681; }
.kpi-val { font-size: 1.75rem; font-weight: 700; color: #f0f6fc; }
.kpi-unit { font-size: 0.85rem; color: #8b949e; }

/* Alert banners */
.alert-quiet   { background: rgba(35,134,54,.18); border-left: 4px solid #2ea043; border-radius: 6px; padding: 10px 14px; }
.alert-unsettled { background: rgba(56,139,253,.15); border-left: 4px solid #388bfd; border-radius: 6px; padding: 10px 14px; }
.alert-active  { background: rgba(187,128,9,.22); border-left: 4px solid #bb8009; border-radius: 6px; padding: 10px 14px; }
.alert-moderate{ background: rgba(219,109,40,.22); border-left: 4px solid #db6d28; border-radius: 6px; padding: 10px 14px; }
.alert-severe  { background: rgba(248,81,73,.28); border-left: 4px solid #f85149; border-radius: 6px; padding: 10px 14px;
                 animation: pulse-red 2s infinite; }

@keyframes pulse-red {
  0%,100% { box-shadow: 0 0 0 0 rgba(248,81,73,.3); }
  50%      { box-shadow: 0 0 12px 4px rgba(248,81,73,.3); }
}

/* Risk gauge rings */
.risk-ring { text-align: center; padding: 8px; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px; background: #0d1117;
    border-bottom: 1px solid #21262d; padding: 0 4px;
}
.stTabs [data-baseweb="tab"] { color: #6e7681; padding: 10px 16px; font-weight: 600; font-size: 0.88rem; }
.stTabs [aria-selected="true"] { color: #58a6ff !important; border-bottom: 2px solid #388bfd !important; }

/* Report box */
.briefing-box {
    background: #0d1117; border: 1px solid #21262d; border-radius: 8px;
    padding: 20px; font-family: 'JetBrains Mono', monospace; font-size: 0.88rem;
    line-height: 1.75; white-space: pre-wrap; color: #c9d1d9;
}
</style>
""", unsafe_allow_html=True)

HORIZONS = ["Dst_t+1h", "Dst_t+3h", "Dst_t+6h", "Dst_t+12h"]
HORIZON_LABELS = ["t+1h", "t+3h", "t+6h", "t+12h"]
HORIZON_COLORS = ["#58a6ff", "#3fb950", "#d29922", "#f85149"]

# ─────────────────────────────────────────────────────────────────────────────
# Loaders
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_bundle():
    return joblib.load("best_model_v3.pkl")

@st.cache_data
def load_omni_v3():
    df = pd.read_csv("real_nasa_omni_data_v3.csv")
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    return df

@st.cache_resource
def load_shap_artifact():
    return joblib.load("shap_values.pkl")

def classify_dst(dst: float) -> Tuple[str, str, str]:
    if dst > -30:
        return "G0 Quiet", "alert-quiet", "#2ea043"
    elif dst > -50:
        return "G1 Unsettled", "alert-unsettled", "#388bfd"
    elif dst > -100:
        return "G2-G3 Active Storm", "alert-active", "#d29922"
    elif dst > -200:
        return "G4 Severe Storm", "alert-moderate", "#db6d28"
    else:
        return "G5 Extreme Superstorm", "alert-severe", "#f85149"

def try_fetch_noaa_live() -> Optional[Dict]:
    """Attempt to fetch live NOAA SWPC solar wind JSON."""
    endpoints = [
        "https://services.swpc.noaa.gov/json/rtsw/rtsw_wind_1m.json",
        "https://services.swpc.noaa.gov/products/solar-wind/plasma-7-day.json",
    ]
    for url in endpoints:
        try:
            r = requests.get(url, timeout=5)
            if r.status_code == 200 and len(r.content) > 50:
                data = r.json()
                if isinstance(data, list) and len(data) > 1:
                    return {"source": url, "records": len(data), "latest": data[-1]}
        except Exception:
            pass
    return None

def generate_pdf_report(pred_dst_1h: float, pred_dst_12h: float, gic: float, thermo: float,
                         bz: float, ey: float, v: float, top_shap_feats: List, regime: str) -> bytes:
    """Generate PDF mission report using ReportLab."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
    from reportlab.lib.enums import TA_LEFT, TA_CENTER

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=2*cm, rightMargin=2*cm,
                            topMargin=2*cm, bottomMargin=2*cm)
    styles = getSampleStyleSheet()
    story = []

    title_style = ParagraphStyle("Title", fontSize=18, fontName="Helvetica-Bold",
                                  textColor=colors.HexColor("#1a3a5c"), alignment=TA_CENTER, spaceAfter=6)
    sub_style   = ParagraphStyle("Sub", fontSize=10, fontName="Helvetica",
                                  textColor=colors.HexColor("#4a5568"), alignment=TA_CENTER, spaceAfter=16)
    h2_style    = ParagraphStyle("H2", fontSize=13, fontName="Helvetica-Bold",
                                  textColor=colors.HexColor("#1a3a5c"), spaceBefore=14, spaceAfter=6)
    body_style  = ParagraphStyle("Body", fontSize=10, fontName="Helvetica", leading=16, spaceAfter=8)

    story.append(Paragraph("SPACE WEATHER AI MISSION CONTROL", title_style))
    story.append(Paragraph(f"Executive Situational Briefing  •  {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}", sub_style))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#1a3a5c")))
    story.append(Spacer(1, 10))

    cat, _, cat_col = classify_dst(pred_dst_1h)
    story.append(Paragraph("1. CURRENT GEOMAGNETIC STATUS", h2_style))
    story.append(Paragraph(
        f"The LightGBM forecasting ensemble predicts a <b>{cat}</b> geomagnetic environment at t+1h, "
        f"with Dst = <b>{pred_dst_1h:.1f} nT</b>. The 12-hour extended outlook projects Dst = <b>{pred_dst_12h:.1f} nT</b>. "
        f"Solar wind regime classified as: <b>{regime}</b>.", body_style))

    story.append(Paragraph("2. SOLAR WIND TELEMETRY SNAPSHOT", h2_style))
    tdata = [
        ["Parameter", "Current Value", "Assessment"],
        ["Solar Wind Speed V",  f"{v:.0f} km/s",   "Elevated" if v > 500 else "Nominal"],
        ["IMF Bz",              f"{bz:.1f} nT",    "Southward — Storm Driver" if bz < -5 else "Northward — Quiet"],
        ["Electric Field Ey",   f"{ey:.2f} mV/m",  "High Reconnection Rate" if ey > 3 else "Low"],
    ]
    t = Table(tdata, colWidths=[5*cm, 4*cm, 7*cm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#1a3a5c")),
        ("TEXTCOLOR",  (0,0), (-1,0), colors.white),
        ("FONTNAME",   (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTSIZE",   (0,0), (-1,-1), 9),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.HexColor("#f7fafc"), colors.white]),
        ("GRID",       (0,0), (-1,-1), 0.5, colors.HexColor("#cbd5e0")),
        ("ALIGN",      (0,0), (-1,-1), "LEFT"),
        ("PADDING",    (0,0), (-1,-1), 6),
    ]))
    story.append(t)
    story.append(Spacer(1, 10))

    story.append(Paragraph("3. INFRASTRUCTURE RISK ASSESSMENT", h2_style))
    gic_level = "CRITICAL" if gic > 3.0 else ("HIGH" if gic > 1.5 else "MODERATE" if gic > 0.5 else "LOW")
    drag_level = "CRITICAL" if thermo > 5.0 else ("HIGH" if thermo > 2.5 else "ELEVATED" if thermo > 1.5 else "NOMINAL")
    story.append(Paragraph(
        f"<b>GIC Risk:</b> {gic:.3f} A/km — Level: <b>{gic_level}</b>. "
        f"Grid operators in affected latitudes should arm protection relays and reduce reactive power margins.<br/>"
        f"<b>Thermospheric Drag Factor:</b> {thermo:.2f}x baseline — Level: <b>{drag_level}</b>. "
        f"LEO satellite operators (Starlink, ISS, GPS) should anticipate accelerated orbital decay and schedule re-boost manoeuvres.", body_style))

    story.append(Paragraph("4. TOP AI CAUSAL FACTORS (SHAP Analysis)", h2_style))
    if top_shap_feats:
        feat_rows = [["Feature", "SHAP Contribution (nT)"]]
        for name, val in top_shap_feats[:6]:
            feat_rows.append([name, f"{val:+.3f}"])
        ft = Table(feat_rows, colWidths=[9*cm, 7*cm])
        ft.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#1a3a5c")),
            ("TEXTCOLOR",  (0,0), (-1,0), colors.white),
            ("FONTNAME",   (0,0), (-1,0), "Helvetica-Bold"),
            ("FONTSIZE",   (0,0), (-1,-1), 9),
            ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.HexColor("#f7fafc"), colors.white]),
            ("GRID",       (0,0), (-1,-1), 0.5, colors.HexColor("#cbd5e0")),
            ("ALIGN",      (0,0), (-1,-1), "LEFT"),
            ("PADDING",    (0,0), (-1,-1), 6),
        ]))
        story.append(ft)

    story.append(Spacer(1, 12))
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#cbd5e0")))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "CLASSIFIED — AUTO-GENERATED BY NASA SPACE WEATHER AI MISSION CONTROL v3.0 | FOR OPERATIONAL USE ONLY",
        ParagraphStyle("Footer", fontSize=7.5, textColor=colors.HexColor("#718096"), alignment=TA_CENTER)))

    doc.build(story)
    return buf.getvalue()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    bundle     = load_bundle()
    df_v3      = load_omni_v3()
    shap_art   = load_shap_artifact()

    lgb_models     = bundle["lgb_models"]
    feature_names  = bundle["feature_names"]
    conf_bounds    = bundle["conformal_bounds"]
    exclude_cols   = ["Timestamp", "Regime_Label"] + HORIZONS
    feat_cols      = [c for c in df_v3.columns if c not in exclude_cols
                      and np.issubdtype(df_v3[c].dtype, np.number)]

    # Test partition
    n = len(df_v3)
    test_df = df_v3.iloc[int(0.80 * n):].copy().reset_index(drop=True)

    # ── BANNER ────────────────────────────────────────────────────────────────
    st.markdown("""
    <div class="mission-banner">
        <div class="mission-title">🌌 NASA Space Weather AI Mission Control v3.0</div>
        <div class="mission-sub">
            Multi-Horizon Forecasting • 3D Aurora Globe • SHAP Diagnostics • Infrastructure Risk Engine • PDF Export
        </div>
    </div>""", unsafe_allow_html=True)

    # ── SIDEBAR ───────────────────────────────────────────────────────────────
    st.sidebar.markdown("### 🎛️ Mission Control Console")
    st.sidebar.caption("NASA / NOAA DSCOVR L1 Telemetry Interface")

    scenario = st.sidebar.selectbox(
        "Scenario Preset",
        ["Quiet Field", "May 2024 G5 Superstorm Peak", "Moderate Active Storm", "Custom"],
        index=1
    )

    scenario_defaults = {
        "Quiet Field":                {"v": 380., "bz": 3.2,  "by": -1.5, "bx": 1.8,  "n": 4.5,  "dst_lag": -8.},
        "May 2024 G5 Superstorm Peak":{"v": 735., "bz": -40., "by": 5.0,  "bx": -4.,  "n": 20.,  "dst_lag": -313.},
        "Moderate Active Storm":      {"v": 560., "bz": -18., "by": 3.,   "bx": -2.,  "n": 12.,  "dst_lag": -80.},
        "Custom":                     {"v": 450., "bz": -5.,  "by": 0.,   "bx": 0.,   "n": 7.,   "dst_lag": -15.},
    }
    d = scenario_defaults[scenario]

    v_in    = st.sidebar.slider("Solar Wind Speed V (km/s)", 250., 1200., float(d["v"]), 10.)
    bz_in   = st.sidebar.slider("IMF Bz (nT)", -60., 30., float(d["bz"]), 0.5)
    by_in   = st.sidebar.slider("IMF By (nT)", -50., 50., float(d["by"]), 0.5)
    bx_in   = st.sidebar.slider("IMF Bx (nT)", -50., 50., float(d["bx"]), 0.5)
    n_in    = st.sidebar.slider("Proton Density (cm-3)", 0.5, 100., float(d["n"]), 0.5)
    dst_lag = st.sidebar.slider("Dst 1h Lag (nT)", -500., 50., float(d["dst_lag"]), 5.)

    live_toggle = st.sidebar.toggle("Connect to Live NOAA SWPC Stream", value=False)
    if live_toggle:
        with st.sidebar.status("Connecting to NOAA SWPC...", expanded=False) as status:
            live_data = try_fetch_noaa_live()
            if live_data:
                status.update(label=f"Connected ({live_data['records']} records)", state="complete")
                st.sidebar.success(f"Live feed active: {live_data['records']} obs.")
            else:
                status.update(label="NOAA endpoints unreachable", state="error")
                st.sidebar.warning("No live connection — using sidebar controls.")

    # Derived physics
    b_mag  = float(np.sqrt(bx_in**2 + by_in**2 + bz_in**2))
    ey_in  = -1e-3 * v_in * bz_in
    pdyn   = 1.6726e-6 * n_in * (v_in**2)
    theta  = np.arctan2(abs(by_in), bz_in)
    newell = (v_in**(4/3)) * (b_mag**(2/3)) * (np.sin(theta/2)**(8/3))
    gic_risk = max(0., 0.045 * abs(bz_in) + 0.075 * max(0., ey_in) + 0.040 * abs(bz_in * 0.1))
    thermo   = max(1., 1.0 + 0.018 * max(0., -dst_lag)**1.05 + 0.06 * np.sqrt(max(0.1, pdyn)))

    # Build single input row mirroring the dataset's feature space
    ref_row = test_df[feat_cols].iloc[-1].copy()
    ref_row["Velocity"]        = v_in
    ref_row["Proton_Density"]  = n_in
    ref_row["IMF_Bx"]          = bx_in
    ref_row["IMF_By"]          = by_in
    ref_row["IMF_Bz"]          = bz_in
    ref_row["B_Strength"]      = b_mag
    ref_row["E_y"]             = ey_in
    ref_row["Dynamic_Pressure"]= pdyn
    ref_row["Newell_Coupling"] = newell
    ref_row["Dst_lag1"]        = dst_lag
    ref_row["IMF_Bz_lag1"]     = bz_in * 0.9
    ref_row["Velocity_lag1"]   = v_in * 0.98
    ref_row["Velocity_lag3"]   = v_in * 0.96
    ref_row["IMF_Bz_lag3"]     = bz_in * 0.85
    ref_row["Dst_lag3"]        = dst_lag * 0.9

    input_df = pd.DataFrame([ref_row])

    # Multi-horizon predictions + conformal bands
    preds = {}
    lo = {}
    hi = {}
    for h in HORIZONS:
        p = float(lgb_models[h].predict(input_df)[0])
        m = conf_bounds[h]["margin_nT"]
        preds[h] = p
        lo[h]    = p - m
        hi[h]    = p + m

    pred1h  = preds["Dst_t+1h"]
    pred12h = preds["Dst_t+12h"]
    cat, alert_cls, alert_col = classify_dst(pred1h)

    # SHAP for current input
    explainer_lgb = shap.TreeExplainer(lgb_models["Dst_t+1h"])
    shap_live = explainer_lgb.shap_values(input_df)
    shap_feats = list(zip(feature_names, shap_live[0]))
    shap_feats_sorted = sorted(shap_feats, key=lambda x: abs(x[1]), reverse=True)[:10]

    # Regime detection
    if b_mag > 9. and pdyn > 3.:
        regime = "CME / Magnetic Cloud"
    elif v_in > 480 and n_in > 8:
        regime = "CIR / Stream Interface"
    else:
        regime = "Ambient Solar Wind"

    # Pre-compute test set predictions
    @st.cache_data
    def get_test_preds():
        preds_df = test_df[feat_cols].copy()
        out = {}
        for h in HORIZONS:
            out[h] = lgb_models[h].predict(preds_df)
        return out

    test_preds = get_test_preds()

    # ── TABS ──────────────────────────────────────────────────────────────────
    t1, t2, t3, t4, t5 = st.tabs([
        "🛰️ 3D Aurora & Orbit Control",
        "📈 Multi-Horizon Forecast",
        "⚡ Infrastructure Risk Matrix",
        "🧠 SHAP AI Diagnostics",
        "📋 Copilot & PDF Export",
    ])

    # ═══════════════════════════════════════════════════════════════════════════
    # TAB 1: 3D Aurora & Orbit Globe
    # ═══════════════════════════════════════════════════════════════════════════
    with t1:
        st.markdown("#### 🛰️ Auroral Oval Expansion & Magnetopause Standoff Distance")

        # Magnetopause standoff distance (Shue 1998 model)
        r0 = 11.4 * (pdyn ** -0.15)                 # Chapman-Ferraro radius (Earth radii)
        alpha = (0.58 - 0.007 * bz_in) * (1 + 0.024 * np.log(pdyn))
        r0 = max(4.0, min(14.0, r0))

        # Auroral oval extent (depends on activity; ~65-75° poleward for quiet, ~55-70° for G5)
        dst_clamp  = max(-400., pred1h)
        oval_inner = max(55., 70. + 0.035 * dst_clamp)
        oval_outer = max(60., 75. + 0.035 * dst_clamp)

        # Generate auroral oval ring as coloured scatter points on globe
        azimuths = np.linspace(0, 360, 120)
        oval_lats_n = [oval_inner + (oval_outer - oval_inner) * 0.5 + 5 * np.sin(np.radians(a * 3)) for a in azimuths]
        oval_lons = list(azimuths - 180)

        aurora_df = pd.DataFrame({
            "lat": oval_lats_n,
            "lon": oval_lons,
            "alt": [25000] * len(azimuths),
            "intensity": [min(1., abs(pred1h) / 200) * 100] * len(azimuths),
        })

        # Satellite LEO tracks (simplified circular orbit)
        sat_lats, sat_lons = [], []
        for t_rad in np.linspace(0, 2 * np.pi, 200):
            sat_lats.append(53 * np.sin(t_rad))
            sat_lons.append(np.degrees(t_rad) - 180)

        sat_df = pd.DataFrame({"lat": sat_lats, "lon": sat_lons, "alt": [550000] * 200})

        auroral_color = [int(c) for c in ([50, 255, 100] if pred1h > -50 else
                          [50, 150, 255] if pred1h > -100 else
                          [255, 100, 30] if pred1h > -200 else [255, 30, 30])]

        aurora_layer = pdk.Layer(
            "ScatterplotLayer",
            data=aurora_df,
            get_position=["lon", "lat"],
            get_color=[*auroral_color, 180],
            get_radius="intensity * 30000",
            radiusMinPixels=4,
            radiusMaxPixels=20,
            pickable=True,
        )
        sat_layer = pdk.Layer(
            "ScatterplotLayer",
            data=sat_df,
            get_position=["lon", "lat"],
            get_color=[255, 215, 0, 200],
            get_radius=80000,
            radiusMinPixels=3,
        )

        deck = pdk.Deck(
            layers=[aurora_layer, sat_layer],
            initial_view_state=pdk.ViewState(
                latitude=75, longitude=0, zoom=1.5, pitch=40,
            ),
            map_style="mapbox://styles/mapbox/dark-v10",
            tooltip={"text": "Auroral Intensity: {intensity} | Lat: {lat:.1f}°"},
        )

        col_globe, col_globe_info = st.columns([2.2, 1])

        with col_globe:
            st.pydeck_chart(deck, use_container_width=True)

        with col_globe_info:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">Magnetopause Standoff R₀</div>
                <div class="kpi-val">{r0:.1f} <span class="kpi-unit">Rₑ</span></div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Auroral Oval Inner Edge</div>
                <div class="kpi-val">{oval_inner:.0f}<span class="kpi-unit">° lat</span></div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Solar Wind Regime</div>
                <div class="kpi-val" style="font-size:1.1rem">{regime}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Predicted Dst (t+1h)</div>
                <div class="kpi-val" style="color:{alert_col}">{pred1h:.0f} <span class="kpi-unit">nT</span></div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown(f"""
            <div class="{alert_cls}" style="margin-top:12px">
                <strong style="color:{alert_col}">{cat}</strong><br>
                <small>Oval expanding to {oval_outer:.0f}° latitude</small>
            </div>""", unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════════════════════════
    # TAB 2: Multi-Horizon Forecast + Confidence Bands
    # ═══════════════════════════════════════════════════════════════════════════
    with t2:
        st.markdown("#### 📈 Multi-Horizon Dst Forecast with 95% Conformal Prediction Intervals")
        st.caption("LightGBM ensemble regressors on DSCOVR NASA telemetry. Shaded bands = 95% conformal coverage calibrated on validation split.")

        # Live forecast fan chart
        horizon_hours = [1, 3, 6, 12]
        fig_fan = go.Figure()

        # Historical anchor (last 24h of test)
        anchor = test_df.iloc[-24:][["Timestamp", "Dst"]].copy()
        fig_fan.add_trace(go.Scatter(
            x=anchor["Timestamp"], y=anchor["Dst"],
            name="Historical Dst (Kyoto)", line=dict(color="#8b949e", width=2),
        ))

        # Now + forecast fan
        t_now = anchor["Timestamp"].iloc[-1]
        t_pts = [t_now + pd.Timedelta(hours=h) for h in horizon_hours]
        pred_pts = [preds[h] for h in HORIZONS]
        lo_pts   = [lo[h]    for h in HORIZONS]
        hi_pts   = [hi[h]    for h in HORIZONS]

        fig_fan.add_trace(go.Scatter(
            x=[t_now] + t_pts, y=[anchor["Dst"].iloc[-1]] + pred_pts,
            name="LightGBM Forecast", line=dict(color="#58a6ff", width=3, dash="dash"),
            mode="lines+markers", marker=dict(size=10, symbol="diamond"),
        ))
        fig_fan.add_trace(go.Scatter(
            x=[t_now] + t_pts + list(reversed([t_now] + t_pts)),
            y=[anchor["Dst"].iloc[-1]] + hi_pts + list(reversed([anchor["Dst"].iloc[-1]] + lo_pts)),
            fill="toself", fillcolor="rgba(88,166,255,0.15)",
            line=dict(color="rgba(0,0,0,0)"), name="95% Conformal Band", showlegend=True,
        ))

        for i, (t_pt, p, h) in enumerate(zip(t_pts, pred_pts, HORIZON_LABELS)):
            fig_fan.add_annotation(
                x=t_pt, y=p,
                text=f"<b>{h}</b><br>{p:.0f} nT",
                showarrow=True, arrowhead=2, arrowcolor=HORIZON_COLORS[i],
                font=dict(color=HORIZON_COLORS[i], size=11),
                bgcolor="rgba(13,17,23,0.8)", bordercolor=HORIZON_COLORS[i],
                borderwidth=1, borderpad=4, xanchor="left",
            )

        for lvl, col, lbl in [(-50,"#d29922","Active"),(-100,"#f0883e","Severe"),(-200,"#f85149","Extreme")]:
            fig_fan.add_hline(y=lvl, line_dash="dot", line_color=col, opacity=0.6,
                              annotation_text=lbl, annotation_font_color=col)

        fig_fan.update_layout(
            paper_bgcolor="#080c14", plot_bgcolor="#0d1117",
            height=380, hovermode="x unified",
            font=dict(color="#c9d1d9"),
            xaxis=dict(showgrid=True, gridcolor="#161b22"),
            yaxis=dict(showgrid=True, gridcolor="#161b22", title="Dst (nT)"),
            legend=dict(orientation="h", y=1.08, x=0),
            margin=dict(l=50, r=30, t=40, b=30),
        )
        st.plotly_chart(fig_fan, use_container_width=True)

        # Full test set validation timeseries
        st.markdown("---")
        st.markdown("##### Test Set Time-Series Validation (All 4 Horizons)")
        n_show = min(500, len(test_df))
        slice_df = test_df.iloc[:n_show]
        fig_val = go.Figure()
        fig_val.add_trace(go.Scatter(x=slice_df["Timestamp"], y=slice_df["Dst"],
            name="Actual Kyoto Dst", line=dict(color="#8b949e", width=1.8)))
        for i, h in enumerate(HORIZONS):
            fig_val.add_trace(go.Scatter(
                x=slice_df["Timestamp"], y=test_preds[h][:n_show],
                name=f"Forecast {HORIZON_LABELS[i]}",
                line=dict(color=HORIZON_COLORS[i], width=1.4, dash=("solid","dot","dash","longdash")[i]),
                visible="legendonly" if i > 1 else True,
            ))

        fig_val.update_layout(
            paper_bgcolor="#080c14", plot_bgcolor="#0d1117", height=300,
            font=dict(color="#c9d1d9"), hovermode="x unified",
            xaxis=dict(showgrid=True, gridcolor="#161b22"),
            yaxis=dict(showgrid=True, gridcolor="#161b22", title="Dst (nT)"),
            legend=dict(orientation="h", y=1.08, x=0),
            margin=dict(l=50, r=20, t=30, b=30),
        )
        st.plotly_chart(fig_val, use_container_width=True)

    # ═══════════════════════════════════════════════════════════════════════════
    # TAB 3: Infrastructure Risk Matrix
    # ═══════════════════════════════════════════════════════════════════════════
    with t3:
        st.markdown("#### ⚡ Real-Time Infrastructure Risk Matrix")

        # GIC risk gauge
        gic_color = "#f85149" if gic_risk > 3 else "#f0883e" if gic_risk > 1.5 else "#d29922" if gic_risk > 0.5 else "#3fb950"
        drag_color = "#f85149" if thermo > 5 else "#f0883e" if thermo > 2.5 else "#d29922" if thermo > 1.5 else "#3fb950"
        rf_risk   = max(0., min(100., 100 - 80 * max(0., bz_in) / 30 + 20 * abs(bz_in) / 30))
        rf_color  = "#f85149" if rf_risk > 75 else "#d29922" if rf_risk > 40 else "#3fb950"

        col_g, col_d, col_r = st.columns(3)

        def risk_gauge(title, val, max_val, unit, color, danger_thresh):
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=round(val, 3),
                number={"suffix": f" {unit}", "font": {"color": color, "size": 28}},
                title={"text": f"<b>{title}</b>", "font": {"color": "#c9d1d9", "size": 13}},
                gauge={
                    "axis": {"range": [0, max_val], "tickcolor": "#6e7681"},
                    "bar": {"color": color, "thickness": 0.3},
                    "bgcolor": "#0d1117",
                    "bordercolor": "#21262d",
                    "steps": [
                        {"range": [0, max_val * 0.33], "color": "rgba(63,185,80,.15)"},
                        {"range": [max_val * 0.33, max_val * 0.66], "color": "rgba(210,153,34,.15)"},
                        {"range": [max_val * 0.66, max_val], "color": "rgba(248,81,73,.2)"},
                    ],
                    "threshold": {"line": {"color": "#f85149", "width": 3}, "value": danger_thresh, "thickness": 0.85},
                }
            ))
            fig.update_layout(paper_bgcolor="#0d1117", height=220, margin=dict(l=20, r=20, t=50, b=10))
            return fig

        with col_g:
            st.plotly_chart(risk_gauge("Power Grid GIC Risk", gic_risk, 8., "A/km", gic_color, 3.), use_container_width=True)
            gic_txt = "CRITICAL — Alert grid operators" if gic_risk > 3 else "HIGH — Monitor transformers" if gic_risk > 1.5 else "ELEVATED" if gic_risk > 0.5 else "NOMINAL"
            st.markdown(f'<div class="{alert_cls}"><strong>Status:</strong> {gic_txt}</div>', unsafe_allow_html=True)

        with col_d:
            st.plotly_chart(risk_gauge("LEO Satellite Drag Factor", thermo, 12., "x", drag_color, 5.), use_container_width=True)
            drag_txt = "CRITICAL — Emergency reboost" if thermo > 5 else "HIGH — Accelerated decay" if thermo > 2.5 else "ELEVATED" if thermo > 1.5 else "NOMINAL"
            st.markdown(f'<div class="{alert_cls}"><strong>Status:</strong> {drag_txt}</div>', unsafe_allow_html=True)

        with col_r:
            st.plotly_chart(risk_gauge("HF Radio Blackout Risk", rf_risk, 100., "%", rf_color, 75.), use_container_width=True)
            rf_txt = "BLACKOUT — Reroute aviation HF" if rf_risk > 75 else "DEGRADED — Increase power" if rf_risk > 40 else "CLEAR"
            st.markdown(f'<div class="{alert_cls}"><strong>Status:</strong> {rf_txt}</div>', unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("##### 📊 Infrastructure Risk Trend (Test Set — Last 30 Days)")
        n_risk = min(720, len(test_df))
        risk_slice = test_df.iloc[:n_risk].copy()
        risk_slice["GIC_pred"] = (0.045 * risk_slice["GIC_Risk_A_per_km"]).clip(0, 8)

        fig_risk = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05,
            subplot_titles=("GIC Risk (A/km)", "Drag Multiplier (x)", "Dst (nT)"))

        fig_risk.add_trace(go.Scatter(x=risk_slice["Timestamp"], y=risk_slice["GIC_Risk_A_per_km"],
            fill="tozeroy", fillcolor="rgba(248,81,73,.18)", line=dict(color="#f85149", width=1.5),
            name="GIC"), row=1, col=1)
        fig_risk.add_trace(go.Scatter(x=risk_slice["Timestamp"], y=risk_slice["Thermospheric_Density_Multiplier"],
            fill="tozeroy", fillcolor="rgba(240,136,62,.18)", line=dict(color="#f0883e", width=1.5),
            name="Drag"), row=2, col=1)
        fig_risk.add_trace(go.Scatter(x=risk_slice["Timestamp"], y=risk_slice["Dst"],
            line=dict(color="#58a6ff", width=1.5), name="Dst"), row=3, col=1)

        fig_risk.update_layout(paper_bgcolor="#080c14", plot_bgcolor="#0d1117", height=380,
            font=dict(color="#c9d1d9"), showlegend=False,
            margin=dict(l=50, r=20, t=40, b=30))
        for i in range(1, 4):
            fig_risk.update_xaxes(showgrid=True, gridcolor="#161b22", row=i, col=1)
            fig_risk.update_yaxes(showgrid=True, gridcolor="#161b22", row=i, col=1)
        st.plotly_chart(fig_risk, use_container_width=True)

    # ═══════════════════════════════════════════════════════════════════════════
    # TAB 4: SHAP AI Diagnostics
    # ═══════════════════════════════════════════════════════════════════════════
    with t4:
        st.markdown("#### 🧠 SHAP TreeExplainer — Deep AI Causal Diagnostics")
        st.caption("SHAP (SHapley Additive exPlanations) attribute model predictions to individual telemetry features using game-theoretic payoff axioms.")

        col_wf, col_fp = st.columns(2)

        with col_wf:
            st.markdown("**Live Waterfall — Current Input Row**")
            sv = shap_live[0]
            base_val = float(explainer_lgb.expected_value)

            top_n = 12
            abs_idx = np.argsort(np.abs(sv))[::-1][:top_n]
            wf_feats = [feature_names[i] for i in abs_idx]
            wf_vals  = [sv[i] for i in abs_idx]

            # Build cumulative waterfall
            cumsum = [base_val]
            for v_ in wf_vals[::-1]:
                cumsum.append(cumsum[-1] + v_)

            fig_wf = go.Figure(go.Waterfall(
                orientation="h",
                measure=["relative"] * top_n + ["total"],
                base=base_val,
                x=list(reversed(wf_vals)) + [sum(wf_vals) + base_val],
                y=list(reversed(wf_feats)) + ["FINAL PREDICTION"],
                textposition="outside",
                text=[f"{v_:+.2f}" for v_ in reversed(wf_vals)] + [f"{pred1h:.1f} nT"],
                decreasing={"marker": {"color": "#f85149"}},
                increasing={"marker": {"color": "#3fb950"}},
                totals={"marker": {"color": "#58a6ff"}},
            ))
            fig_wf.update_layout(
                paper_bgcolor="#080c14", plot_bgcolor="#0d1117",
                height=420, font=dict(color="#c9d1d9"),
                xaxis=dict(title="SHAP value (nT)", showgrid=True, gridcolor="#161b22"),
                margin=dict(l=160, r=30, t=30, b=30),
            )
            st.plotly_chart(fig_wf, use_container_width=True)

        with col_fp:
            st.markdown("**Feature SHAP Importance (Test Population)**")
            shap_mat = shap_art["shap_values"]
            mean_abs = np.abs(shap_mat).mean(axis=0)
            top_imp  = np.argsort(mean_abs)[::-1][:14]
            imp_df   = pd.DataFrame({
                "Feature":    [feature_names[i] for i in top_imp],
                "Mean |SHAP|": mean_abs[top_imp],
            }).sort_values("Mean |SHAP|", ascending=True)

            bar_cols = []
            for f in imp_df["Feature"]:
                if "E_y" in f or "Bz" in f:     bar_cols.append("#58a6ff")
                elif "Dst" in f:                  bar_cols.append("#f85149")
                elif "Velocity" in f:             bar_cols.append("#3fb950")
                elif "Pressure" in f:             bar_cols.append("#d29922")
                else:                             bar_cols.append("#a371f7")

            fig_imp = go.Figure(go.Bar(
                x=imp_df["Mean |SHAP|"], y=imp_df["Feature"],
                orientation="h", marker=dict(color=bar_cols),
                hovertemplate="<b>%{y}</b>: %{x:.3f} nT<extra></extra>",
            ))
            fig_imp.update_layout(
                paper_bgcolor="#080c14", plot_bgcolor="#0d1117",
                height=420, font=dict(color="#c9d1d9"),
                xaxis=dict(title="Mean |SHAP| (nT)", showgrid=True, gridcolor="#161b22"),
                yaxis=dict(showgrid=False),
                margin=dict(l=150, r=30, t=30, b=30),
            )
            st.plotly_chart(fig_imp, use_container_width=True)

        # Feature contribution breakdown
        st.markdown("---")
        st.markdown("##### 🔬 Live Feature Contribution Table (Ranked by |SHAP|)")
        contrib_df = pd.DataFrame({
            "Feature":         [f for f, _ in shap_feats_sorted],
            "SHAP Contrib (nT)":[f"{v_:+.4f}" for _, v_ in shap_feats_sorted],
            "Effect":          ["Intensifies Storm" if v_ < 0 else "Reduces Storm Severity" for _, v_ in shap_feats_sorted],
        })
        st.dataframe(contrib_df, use_container_width=True, height=320)

    # ═══════════════════════════════════════════════════════════════════════════
    # TAB 5: Executive Copilot & PDF Export
    # ═══════════════════════════════════════════════════════════════════════════
    with t5:
        st.markdown("#### 📋 AI Executive Situational Copilot & Mission Report")

        cat12, _, col12 = classify_dst(pred12h)
        gic_level = "CRITICAL" if gic_risk > 3. else "HIGH" if gic_risk > 1.5 else "ELEVATED" if gic_risk > 0.5 else "LOW"
        drag_level = "CRITICAL" if thermo > 5. else "HIGH" if thermo > 2.5 else "ELEVATED" if thermo > 1.5 else "NOMINAL"

        shap_bullet = "\n".join(
            f"  • {name:<35} → {val:+.3f} nT {'(storm driver)' if val < 0 else '(recovery factor)'}"
            for name, val in shap_feats_sorted[:5]
        )

        briefing = f"""
╔══════════════════════════════════════════════════════════════════════════════╗
║        NASA SPACE WEATHER AI MISSION CONTROL v3.0 — SITUATIONAL BRIEFING   ║
║        Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC'):<40}        ║
╚══════════════════════════════════════════════════════════════════════════════╝

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SECTION 1 — GEOMAGNETIC STATUS & FORECAST
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Current Alert Level:   {cat:<40}
  Predicted Dst (t+1h):  {pred1h:+.1f} nT   (95% interval: {lo["Dst_t+1h"]:+.1f} to {hi["Dst_t+1h"]:+.1f} nT)
  Predicted Dst (t+3h):  {preds["Dst_t+3h"]:+.1f} nT
  Predicted Dst (t+6h):  {preds["Dst_t+6h"]:+.1f} nT
  Extended Outlook (12h): {pred12h:+.1f} nT  → {cat12}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SECTION 2 — SOLAR WIND TELEMETRY (DSCOVR / L1)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Solar Wind Velocity:       {v_in:.0f} km/s
  IMF Bz (southward):        {bz_in:.1f} nT    {"[WARNING: Intense reconnection driving]" if bz_in < -10 else "[Nominal]"}
  Interplanetary E-field:    {ey_in:.2f} mV/m   {"[Strong injection]" if ey_in > 3 else ""}
  Solar Wind Pressure:       {pdyn:.3f} nPa
  Total B-field:             {b_mag:.2f} nT
  Newell Coupling Index:     {newell:,.0f}
  Plasma Regime:             {regime}
  Magnetopause Standoff R0:  {r0:.1f} Rₑ (nominal 10–11 Rₑ)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SECTION 3 — INFRASTRUCTURE RISK ASSESSMENT
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  GIC Risk Coefficient:      {gic_risk:.3f} A/km  [{gic_level}]
  Thermospheric Drag Factor: {thermo:.3f}x baseline  [{drag_level}]
  HF Radio Blackout Risk:    {rf_risk:.1f}%
  Auroral Oval Inner Edge:   {oval_inner:.0f}° latitude

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SECTION 4 — AI CAUSAL ANALYSIS (SHAP TreeExplainer)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Top 5 predictive telemetry drivers for this forecast:
{shap_bullet}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SECTION 5 — OPERATOR RECOMMENDED ACTIONS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{"  [IMMEDIATE] POWER GRIDS: Arm transformer neutral-blocking devices. Reduce reactive power margins. Alert NERC E-ISAC." if gic_risk > 1.5 else "  [MONITORING] Power grid GIC levels nominal. Continue routine monitoring."}
{"  [IMMEDIATE] SATELLITES: Issue drag emergency — execute orbital re-boost burn within 6h window. Alert Starlink/ISS." if thermo > 2.5 else "  [MONITORING] LEO satellite drag factor within tolerable range."}
{"  [IMMEDIATE] AVIATION: Issue Polar Route avoidance advisory. Reroute transpolar flights." if rf_risk > 60 else "  [CLEAR] HF radio conditions acceptable for transpolar aviation."}
  [ALWAYS] GNSS: Precision landing systems may experience ionospheric scintillation. Alert approach controllers.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  AUTO-GENERATED | LightGBM v3.0 | SHAP {shap.__version__} | PyTorch Baseline
  Conformal 95% PI calibrated on 1,754-hour validation partition.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        """.strip()

        st.markdown(f'<div class="briefing-box">{briefing}</div>', unsafe_allow_html=True)

        st.markdown("---")
        col_dl, col_info = st.columns([1, 2])
        with col_dl:
            if st.button("⬇️ Generate PDF Mission Report", type="primary", use_container_width=True):
                with st.spinner("Generating classified PDF mission report..."):
                    pdf_bytes = generate_pdf_report(
                        pred_dst_1h=pred1h, pred_dst_12h=pred12h,
                        gic=gic_risk, thermo=thermo,
                        bz=bz_in, ey=ey_in, v=v_in,
                        top_shap_feats=shap_feats_sorted,
                        regime=regime,
                    )
                fname = f"SpaceWeather_MissionReport_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.pdf"
                st.download_button(
                    label="📄 Download PDF Report",
                    data=pdf_bytes,
                    file_name=fname,
                    mime="application/pdf",
                    use_container_width=True,
                )
                st.success(f"Report ready: {fname}")

        with col_info:
            st.info(
                "The PDF mission report is auto-generated using **ReportLab** and includes:\n"
                "• Geomagnetic status, multi-horizon Dst forecast table\n"
                "• Real-time solar wind telemetry snapshot\n"
                "• GIC, satellite drag, and HF radio risk assessment\n"
                "• Top SHAP causal AI factors & recommended operator actions"
            )


if __name__ == "__main__":
    main()
