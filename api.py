"""
api.py

Production FastAPI Backend for the Space Weather AI Mission Control Platform.
- Cryptographically verified zero-pickle artifact loading (all 14 files in models/checksums.sha256):
    * LightGBM native Boosters (models/lgbm_t+*h.txt)
    * XGBoost native Boosters (models/xgb_t+*h.json)
    * PyTorch TemporalGRUNet (models/mlp_weights.pt, weights_only=True)
    * Skops scalers, Ridge stackers, Mondrian conformal bounds (models/artifacts.skops, trusted=[])
    * Academic benchmark suite (models/benchmark_metrics.json)
- Physics-Guided Residual Inference: Dst_pred(t+h) = Dst_OBrien_McPherron(t+h) + y_residual_pred(t+h)
- Mondrian 95% conformal intervals (Quiet |Bz| <= 10 nT vs. Disturbed |Bz| > 10 nT)
- Multi-storm 72h historical replays (May 2024 G5, Sep 2017 G4, Mar 2015 St. Patrick's Day G4)
- Chart-embedded ReportLab + Matplotlib PDF mission reports
- Endpoints:
    * GET  /api/health
    * GET  /api/presets
    * GET  /api/benchmarks
    * GET  /api/live-noaa
    * POST /api/predict
    * POST /api/report/pdf
"""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
import lightgbm as lgb
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image as RLImage, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
import requests
import shap
import skops.io as sio
import torch
import torch.nn as nn
import xgboost as xgb


# =============================================================================
# PATHS & CONSTANTS
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATA_CANDIDATES = [
    BASE_DIR / "data" / "real_nasa_omni_data_v3.csv",
    BASE_DIR / "real_nasa_omni_data_v3.csv",
]

NOAA_WIND_URL = "https://services.swpc.noaa.gov/json/rtsw/rtsw_wind_1m.json"
NOAA_MAG_URL = "https://services.swpc.noaa.gov/json/rtsw/rtsw_mag_1m.json"
NOAA_DST_URL = "https://services.swpc.noaa.gov/products/kyoto-dst.json"

ALLOWED_SKOPS_TYPES: List[str] = []
HORIZON_STEPS = [1, 3, 6, 12]
HORIZON_HOURS = {"Dst_t+1h": 1, "Dst_t+3h": 3, "Dst_t+6h": 6, "Dst_t+12h": 12}

PRESETS: Dict[str, Dict[str, float]] = {
    "Quiet Solar Wind": {
        "velocity": 420.0,
        "proton_density": 4.5,
        "temperature": 150000.0,
        "imf_bx": -1.0,
        "imf_by": 4.2,
        "imf_bz": -1.2,
        "current_dst": -5.0,
    },
    "G3 Moderate Storm": {
        "velocity": 560.0,
        "proton_density": 10.5,
        "temperature": 240000.0,
        "imf_bx": -5.2,
        "imf_by": 6.5,
        "imf_bz": -14.0,
        "current_dst": -119.0,
    },
    "May 2024 G5 Superstorm Peak": {
        "velocity": 719.1,
        "proton_density": 24.0,
        "temperature": 439243.0,
        "imf_bx": -7.3,
        "imf_by": -14.1,
        "imf_bz": -25.2,
        "current_dst": -406.0,
    },
}

HISTORIC_STORMS: List[Tuple[str, str, str]] = [
    ("May 10–12, 2024 (G5 Superstorm, -412 nT)", "2024-05-10 00:00:00", "2024-05-12 23:59:59"),
    ("September 7–9, 2017 (G4 Severe Storm, -124 nT)", "2017-09-07 00:00:00", "2017-09-09 23:59:59"),
    ("March 17–19, 2015 (St. Patrick's Day G4 Storm, -223 nT)", "2015-03-17 00:00:00", "2015-03-19 23:59:59"),
]


# =============================================================================
# MODEL ARCHITECTURE & CRYPTOGRAPHICALLY VERIFIED LOADER
# =============================================================================
class TemporalGRUNet(nn.Module):
    """2-Layer GRU + LayerNorm + Residual Head matching pipeline.py."""

    def __init__(self, seq_dim: int, tab_dim: int, hidden_dim: int = 64, out_features: int = 4):
        super().__init__()
        self.gru = nn.GRU(
            input_size=seq_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.15,
        )
        self.gru_norm = nn.LayerNorm(hidden_dim)
        self.tab_proj = nn.Sequential(
            nn.Linear(tab_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.10),
        )
        self.res_block = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.fuse_skip = nn.Linear(hidden_dim * 2, hidden_dim)
        self.head = nn.Linear(hidden_dim, out_features)

    def forward(self, x_seq: torch.Tensor, x_tab: torch.Tensor) -> torch.Tensor:
        gru_out, _ = self.gru(x_seq)
        h_seq = self.gru_norm(gru_out[:, -1, :])
        h_tab = self.tab_proj(x_tab)
        fused = torch.cat([h_seq, h_tab], dim=-1)
        res = torch.nn.functional.gelu(self.res_block(fused) + self.fuse_skip(fused))
        return self.head(res)


def compute_sha256(file_path: Path) -> str:
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_checksums(models_dir: Path) -> Dict[str, str]:
    manifest = models_dir / "checksums.sha256"
    if not manifest.exists():
        raise FileNotFoundError(f"Checksum manifest not found: {manifest}")

    verified: Dict[str, str] = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected_hash, filename = line.split("  ", maxsplit=1)
        target = models_dir / filename
        if not target.exists():
            raise FileNotFoundError(f"Missing artifact listed in manifest: {target}")
        actual_hash = compute_sha256(target)
        if actual_hash != expected_hash:
            raise RuntimeError(f"SHA-256 mismatch for {filename}")
        verified[filename] = actual_hash
    return verified


def load_hardened_models(models_dir: Path) -> Dict[str, Any]:
    verified_hashes = verify_checksums(models_dir)

    skops_path = models_dir / "artifacts.skops"
    untrusted = sio.get_untrusted_types(file=skops_path)
    disallowed = [t for t in untrusted if t not in ALLOWED_SKOPS_TYPES]
    if disallowed:
        raise RuntimeError(f"Blocked untrusted types in artifacts.skops: {disallowed}")
    meta = sio.load(skops_path, trusted=ALLOWED_SKOPS_TYPES)

    lgb_models: Dict[str, lgb.Booster] = {}
    for horizon, fname in meta["lgbm_files"].items():
        lgb_models[horizon] = lgb.Booster(model_file=str(models_dir / fname))

    xgb_models: Dict[str, xgb.Booster] = {}
    for horizon, fname in meta.get("xgb_files", {}).items():
        booster = xgb.Booster()
        booster.load_model(str(models_dir / fname))
        xgb_models[horizon] = booster

    arch = meta["mlp_architecture"]
    gru_model = TemporalGRUNet(
        seq_dim=arch["seq_dim"],
        tab_dim=arch["tab_dim"],
        hidden_dim=arch.get("hidden_dim", 64),
        out_features=arch["out_features"],
    )
    state_dict = torch.load(
        models_dir / meta["mlp_weights_file"],
        map_location="cpu",
        weights_only=True,
    )
    gru_model.load_state_dict(state_dict)
    gru_model.eval()

    explainer_1h = shap.TreeExplainer(lgb_models["Dst_t+1h"])

    benchmark_path = models_dir / meta.get("benchmark_file", "benchmark_metrics.json")
    benchmarks = json.loads(benchmark_path.read_text(encoding="utf-8")) if benchmark_path.exists() else {}

    return {
        "artifact_mode": meta.get("prediction_mode", "physics_guided_residual_obrien_mcpherron"),
        "sha256_verified": True,
        "verified_hashes": verified_hashes,
        "scaler": meta["scaler"],
        "seq_scaler": meta["seq_scaler"],
        "seq_channels": meta["seq_channels"],
        "seq_len": int(meta.get("seq_len", 24)),
        "stacking_models": meta["stacking_models"],
        "feature_names": meta["feature_names"],
        "horizons": meta["horizons"],
        "horizon_labels": meta["horizon_labels"],
        "conformal_bounds": meta["conformal_bounds"],
        "lgb_models": lgb_models,
        "xgb_models": xgb_models,
        "gru_model": gru_model,
        "explainer_1h": explainer_1h,
        "benchmarks": benchmarks,
    }


def load_dataset() -> Tuple[pd.DataFrame, Path]:
    for candidate in DATA_CANDIDATES:
        if candidate.exists():
            df = pd.read_csv(candidate)
            df["Timestamp"] = pd.to_datetime(df["Timestamp"])
            return df, candidate
    raise FileNotFoundError(
        "Dataset real_nasa_omni_data_v3.csv not found in data/ or project root."
    )


def extract_replay_frames(df: pd.DataFrame, start: str, end: str) -> List[Dict[str, Any]]:
    sub = df[(df["Timestamp"] >= start) & (df["Timestamp"] <= end)]
    return [
        {
            "timestamp": row["Timestamp"].strftime("%Y-%m-%dT%H:%M:%SZ"),
            "velocity": round(float(row["Velocity"]), 2),
            "proton_density": round(float(row["Proton_Density"]), 2),
            "temperature": round(float(row["Temperature"]), 1),
            "imf_bx": round(float(row["IMF_Bx"]), 2),
            "imf_by": round(float(row["IMF_By"]), 2),
            "imf_bz": round(float(row["IMF_Bz"]), 2),
            "current_dst": round(float(row["Dst"]), 1),
        }
        for _, row in sub.iterrows()
    ]


STATE: Dict[str, Any] = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    STATE["models"] = load_hardened_models(MODELS_DIR)
    df, data_path = load_dataset()
    STATE["df"] = df
    STATE["data_path"] = str(data_path)

    # Pre-extract 72-hour replay trajectories for all 3 historic geomagnetic storms
    storm_replays: Dict[str, Dict[str, Any]] = {}
    for label, start_ts, end_ts in HISTORIC_STORMS:
        frames = extract_replay_frames(df, start_ts, end_ts)
        storm_replays[label] = {
            "event": label,
            "frame_count": len(frames),
            "frames": frames,
        }
    STATE["storm_replays"] = storm_replays
    STATE["superstorm_replay"] = storm_replays[HISTORIC_STORMS[0][0]]
    yield
    STATE.clear()


app = FastAPI(
    title="Space Weather AI Mission Control API",
    version="4.0.0",
    description="Physics-guided residual geomagnetic storm forecasting, multi-storm replays, academic benchmarks, and chart-embedded PDF briefings.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:3005",
        "http://127.0.0.1:3005",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =============================================================================
# PYDANTIC SCHEMAS
# =============================================================================
class TelemetryInput(BaseModel):
    velocity: float = Field(..., ge=0.0, le=2000.0, description="Solar wind speed (km/s)")
    proton_density: float = Field(..., ge=0.0, le=200.0, description="Proton density (cm^-3)")
    imf_bz: float = Field(..., ge=-100.0, le=100.0, description="IMF Bz GSM component (nT)")
    imf_bx: float = Field(0.0, ge=-100.0, le=100.0, description="IMF Bx GSM component (nT)")
    imf_by: float = Field(0.0, ge=-100.0, le=100.0, description="IMF By GSM component (nT)")
    temperature: float = Field(150000.0, ge=1000.0, le=5000000.0, description="Proton temperature (K)")
    current_dst: float = Field(-10.0, ge=-600.0, le=150.0, description="Current observed Dst index (nT)")
    engine: Literal["ensemble", "gru", "mlp", "lightgbm", "xgboost", "ode"] = Field(
        "ensemble", description="Forecasting engine: ensemble | gru | mlp | lightgbm | xgboost | ode"
    )
    source_label: Optional[str] = Field("API Telemetry Request", max_length=120)
    replay_timestamp: Optional[str] = Field(None, description="Optional ISO UTC timestamp for exact 24h sequence lookup")

    @field_validator("engine", mode="before")
    @classmethod
    def normalize_engine(cls, v: Any) -> str:
        if not isinstance(v, str):
            return "ensemble"
        cleaned = v.strip().lower()
        mapping = {
            "ensemble": "ensemble",
            "stacking ensemble": "ensemble",
            "ensemble blend": "ensemble",
            "blend": "ensemble",
            "gru": "gru",
            "pytorch temporal gru": "gru",
            "temporal gru": "gru",
            "mlp": "gru",
            "pytorch deep mlp": "gru",
            "pytorch mlp": "gru",
            "lightgbm": "lightgbm",
            "lgbm": "lightgbm",
            "xgboost": "xgboost",
            "xgb": "xgboost",
            "ode": "ode",
            "o'brien-mcpherron": "ode",
        }
        return mapping.get(cleaned, cleaned)


# =============================================================================
# SPACE PHYSICS, O'BRIEN-MCPHERRON ODE & RESIDUAL INFERENCE
# =============================================================================
def classify_noaa_storm(dst_nt: float) -> Dict[str, Any]:
    if dst_nt <= -250.0:
        return {"g_scale": "G5", "label": "G5 Extreme", "category": "Extreme Superstorm", "severity": "critical", "color": "#E5534B"}
    if dst_nt <= -200.0:
        return {"g_scale": "G4", "label": "G4 Severe", "category": "Severe Geomagnetic Storm", "severity": "critical", "color": "#E5534B"}
    if dst_nt <= -100.0:
        return {"g_scale": "G3", "label": "G3 Strong", "category": "Strong Geomagnetic Storm", "severity": "high", "color": "#E5534B"}
    if dst_nt <= -50.0:
        return {"g_scale": "G1-G2", "label": "G1–G2 Minor/Moderate", "category": "Active Geomagnetic Storm", "severity": "moderate", "color": "#D29922"}
    if dst_nt <= -30.0:
        return {"g_scale": "G0", "label": "G0 Unsettled", "category": "Unsettled Magnetosphere", "severity": "low", "color": "#4B6B94"}
    return {"g_scale": "G0", "label": "G0 Quiet", "category": "Quiet Geomagnetic Field", "severity": "nominal", "color": "#2EA043"}


def compute_obrien_mcpherron_ode(dst_0: float, e_y: float, p_dyn: float) -> Dict[str, float]:
    """O'Brien & McPherron (2000) empirical ring-current ODE baseline over h = 1, 3, 6, 12 hours."""
    b_coeff = 7.26
    c_coeff = 11.0
    p_term = b_coeff * np.sqrt(max(p_dyn, 0.05)) - c_coeff
    dst_star_0 = dst_0 - p_term
    v_bs = max(0.0, e_y)
    q_inj = -4.4 * (v_bs - 0.5) if v_bs > 0.5 else 0.0
    tau = float(2.40 * np.exp(9.74 / (4.69 + v_bs)))

    out: Dict[str, float] = {}
    for h in HORIZON_STEPS:
        decay = float(np.exp(-float(h) / tau))
        dst_star_h = dst_star_0 * decay + (q_inj * tau) * (1.0 - decay)
        out[f"Dst_t+{h}h"] = float(dst_star_h + p_term)
    return out


def compute_physics(payload: TelemetryInput, dst_ref: float) -> Dict[str, Any]:
    v = payload.velocity
    n = payload.proton_density
    t = payload.temperature
    bx, by, bz = payload.imf_bx, payload.imf_by, payload.imf_bz

    b_strength = float(np.sqrt(bx**2 + by**2 + bz**2))
    b_t = float(np.sqrt(by**2 + bz**2))
    theta_c = float(np.arctan2(abs(by), bz))
    e_y = float(-1e-3 * v * bz)
    p_dyn = float(1.6726e-6 * n * (v**2))
    newell = float(
        (max(v, 1.0) ** (4.0 / 3.0))
        * (max(b_t, 0.1) ** (2.0 / 3.0))
        * (np.sin(theta_c / 2.0) ** (8.0 / 3.0))
    )

    r_mp = float(
        np.clip(
            (10.22 + 1.29 * np.tanh(0.184 * (bz + 8.14)))
            * (max(p_dyn, 0.05) ** (-1.0 / 6.6)),
            4.0,
            16.0,
        )
    )

    k_b = 1.380649e-23
    mu_0 = 4.0 * np.pi * 1e-7
    p_thermal = (n * 1e6) * k_b * max(t, 1e3)
    p_mag = ((max(b_strength, 0.1) * 1e-9) ** 2) / (2.0 * mu_0)
    plasma_beta = float(np.clip(p_thermal / max(p_mag, 1e-18), 0.001, 100.0))

    if plasma_beta < 0.5 and b_strength > 10.0:
        regime = "ICME / Magnetic Cloud"
    elif v > 520.0 and plasma_beta >= 0.5:
        regime = "CIR / High-Speed Stream"
    else:
        regime = "Ambient Solar Wind"

    storm_mag = max(0.0, -dst_ref)
    auroral_lat = float(np.clip(68.0 - 0.068 * storm_mag, 40.0, 69.0))
    gic_a_per_km = float(np.clip(0.04 * storm_mag + 0.18 * max(e_y, 0.0) + 0.15 * p_dyn, 0.0, 45.0))
    drag_mult = float(np.clip(1.0 + 0.012 * storm_mag + 0.03 * p_dyn, 1.0, 8.5))
    hf_score = float(np.clip((storm_mag / 65.0) + (max(e_y, 0.0) / 10.0), 0.0, 5.0))
    hf_level = int(np.clip(np.floor(hf_score + 0.4), 1 if storm_mag > 30 else 0, 5))

    return {
        "b_strength_nt": round(b_strength, 3),
        "e_y_mv_m": round(e_y, 3),
        "p_dyn_npa": round(p_dyn, 3),
        "newell_coupling": round(newell, 1),
        "r_mp_re": round(r_mp, 3),
        "geo_exposed": bool(r_mp <= 6.6),
        "auroral_equatorward_lat_deg": round(auroral_lat, 2),
        "plasma_beta": round(plasma_beta, 4),
        "regime": regime,
        "gic_a_per_km": round(gic_a_per_km, 2),
        "drag_multiplier": round(drag_mult, 2),
        "hf_level_int": hf_level,
        "hf_blackout_scale": f"R{hf_level}",
    }


def build_features_and_sequence(
    payload: TelemetryInput,
    phys: Dict[str, Any],
) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Build the exact tabular feature row (1, n_features) AND 24-hour sequence window (1, 24, seq_dim)
    for TemporalGRUNet using trailing historical context anchored to replay_timestamp or nearest Dst state.
    """
    df = STATE["df"]
    models = STATE["models"]
    feature_names: List[str] = models["feature_names"]
    seq_channels: List[str] = models["seq_channels"]
    seq_len: int = models["seq_len"]

    anchor_idx: Optional[int] = None
    if payload.replay_timestamp:
        try:
            target_ts = pd.to_datetime(payload.replay_timestamp).tz_localize(None)
            anchor_idx = int((df["Timestamp"] - target_ts).abs().idxmin())
        except Exception:
            anchor_idx = None

    if anchor_idx is None:
        anchor_idx = int((df["Dst"] - payload.current_dst).abs().idxmin())

    row = df.loc[anchor_idx, feature_names].copy()

    overrides = {
        "Velocity": payload.velocity,
        "Proton_Density": payload.proton_density,
        "Temperature": payload.temperature,
        "IMF_Bx": payload.imf_bx,
        "IMF_By": payload.imf_by,
        "IMF_Bz": payload.imf_bz,
        "B_Strength": phys["b_strength_nt"],
        "Dst": payload.current_dst,
        "E_y": phys["e_y_mv_m"],
        "Dynamic_Pressure": phys["p_dyn_npa"],
        "Newell_Coupling": phys["newell_coupling"],
        "Velocity_lag1": payload.velocity * 0.98,
        "Velocity_lag3": payload.velocity * 0.95,
        "Velocity_lag6": payload.velocity * 0.92,
        "IMF_Bz_lag1": payload.imf_bz * 0.95,
        "IMF_Bz_lag3": payload.imf_bz * 0.85,
        "IMF_Bz_lag6": payload.imf_bz * 0.75,
        "Dst_lag1": payload.current_dst * 0.95,
        "Dst_lag3": payload.current_dst * 0.85,
        "Dst_lag6": payload.current_dst * 0.75,
        "Velocity_rolling_mean_6h": payload.velocity * 0.96,
        "Velocity_rolling_mean_24h": payload.velocity * 0.90,
        "Proton_Density_rolling_mean_6h": payload.proton_density * 0.95,
        "Proton_Density_rolling_mean_24h": payload.proton_density * 0.88,
        "Temperature_rolling_mean_6h": payload.temperature * 0.95,
        "Temperature_rolling_mean_24h": payload.temperature * 0.90,
        "IMF_Bz_rolling_mean_6h": payload.imf_bz * 0.88,
        "IMF_Bz_rolling_mean_24h": payload.imf_bz * 0.72,
        "Dynamic_Pressure_rolling_mean_6h": phys["p_dyn_npa"] * 0.92,
        "Dynamic_Pressure_rolling_mean_24h": phys["p_dyn_npa"] * 0.80,
        "Newell_Coupling_rolling_mean_6h": phys["newell_coupling"] * 0.90,
        "Newell_Coupling_rolling_mean_24h": phys["newell_coupling"] * 0.75,
        "dBz_dt": payload.imf_bz * 0.05,
        "dV_dt": payload.velocity * 0.02,
        "Thermospheric_Density_Multiplier": phys["drag_multiplier"],
        "GIC_Risk_A_per_km": phys["gic_a_per_km"],
        "Plasma_Beta": phys["plasma_beta"],
        "Regime_Code": 2.0 if "ICME" in phys["regime"] else (1.0 if "CIR" in phys["regime"] else 0.0),
    }
    for k, v in overrides.items():
        if k in row.index:
            row[k] = float(v)
    X_row = pd.DataFrame([row.values], columns=feature_names, dtype=np.float32)

    # Construct 24-hour lookback sequence (seq_len, seq_dim)
    start = anchor_idx - seq_len + 1
    if start < 0:
        pad = np.repeat(df.loc[0:0, seq_channels].values.astype(np.float32), -start, axis=0)
        seq_raw = np.vstack([pad, df.loc[0:anchor_idx, seq_channels].values.astype(np.float32)])
    else:
        seq_raw = df.loc[start:anchor_idx, seq_channels].values.astype(np.float32)

    # Override final timestep t=0 with active live telemetry values
    seq_raw = seq_raw.copy()
    for col_i, ch in enumerate(seq_channels):
        if ch in overrides:
            seq_raw[-1, col_i] = float(overrides[ch])

    seq_scaled = models["seq_scaler"].transform(seq_raw).astype(np.float32)
    return X_row, seq_scaled[np.newaxis, :, :]  # (1, 24, seq_dim)


def execute_prediction(payload: TelemetryInput) -> Dict[str, Any]:
    models = STATE["models"]
    horizons: List[str] = models["horizons"]
    feature_names: List[str] = models["feature_names"]
    conformal = models["conformal_bounds"]

    prelim_phys = compute_physics(payload, payload.current_dst)
    ode_preds = compute_obrien_mcpherron_ode(
        payload.current_dst, prelim_phys["e_y_mv_m"], prelim_phys["p_dyn_npa"]
    )
    X_row, X_seq = build_features_and_sequence(payload, prelim_phys)

    # 1. LightGBM Residual Predictions
    lgb_res = {h: float(models["lgb_models"][h].predict(X_row)[0]) for h in horizons}

    # 2. XGBoost Residual Predictions
    dmat = xgb.DMatrix(X_row)
    xgb_res = {h: float(models["xgb_models"][h].predict(dmat)[0]) for h in horizons}

    # 3. PyTorch Temporal GRU Residual Predictions
    X_tab_sc = models["scaler"].transform(X_row.values).astype(np.float32)
    with torch.no_grad():
        gru_raw = models["gru_model"](
            torch.from_numpy(X_seq),
            torch.from_numpy(X_tab_sc),
        ).numpy()[0]
    gru_res = {h: float(gru_raw[i]) for i, h in enumerate(horizons)}

    # 4. Ridge Stacking Residual Predictions + Physics Reconstruction
    is_disturbed = abs(payload.imf_bz) > 10.0
    conformal_regime = "disturbed" if is_disturbed else "quiet"

    forecasts = []
    for h in horizons:
        ode_val = ode_preds[h]
        lgb_val = ode_val + lgb_res[h]
        xgb_val = ode_val + xgb_res[h]
        gru_val = ode_val + gru_res[h]

        meta_in = np.array([[lgb_res[h], xgb_res[h], gru_res[h]]], dtype=np.float64)
        stack_res = float(models["stacking_models"][h].predict(meta_in)[0])
        stack_val = ode_val + stack_res

        if payload.engine == "lightgbm":
            active_val = lgb_val
        elif payload.engine == "xgboost":
            active_val = xgb_val
        elif payload.engine in ("gru", "mlp"):
            active_val = gru_val
        elif payload.engine == "ode":
            active_val = ode_val
        else:
            active_val = stack_val

        cb = conformal[h]
        margin = float(cb["disturbed_margin_nT"] if is_disturbed else cb["quiet_margin_nT"])

        forecasts.append(
            {
                "horizon": h.replace("Dst_", ""),
                "target": h,
                "hours_ahead": HORIZON_HOURS[h],
                "predicted_dst": round(active_val, 2),
                "lower_95": round(active_val - margin, 2),
                "upper_95": round(active_val + margin, 2),
                "conformal_margin": round(margin, 2),
                "conformal_regime": conformal_regime,
                "ode_dst": round(ode_val, 2),
                "lgbm_dst": round(lgb_val, 2),
                "xgb_dst": round(xgb_val, 2),
                "gru_dst": round(gru_val, 2),
                "mlp_dst": round(gru_val, 2),  # Alias for seamless UI compatibility
                "stacking_dst": round(stack_val, 2),
            }
        )

    dst_1h = forecasts[0]["predicted_dst"]
    phys = compute_physics(payload, dst_1h)
    storm_cls = classify_noaa_storm(dst_1h)
    storm_cls["dst_1h"] = dst_1h

    # Live Top-8 SHAP residual attributions for Dst_t+1h
    explainer = models["explainer_1h"]
    shap_vals = np.asarray(explainer.shap_values(X_row), dtype=float).reshape(-1)
    base_val = float(np.asarray(explainer.expected_value).reshape(-1)[0])
    feat_vals = X_row.iloc[0].values
    top_idx = np.argsort(np.abs(shap_vals))[::-1][:8]
    shap_top8 = [
        {
            "feature": feature_names[i],
            "value": round(float(feat_vals[i]), 3),
            "shap_impact": round(float(shap_vals[i]), 3),
        }
        for i in top_idx
    ]

    gic_val = phys["gic_a_per_km"]
    drag_val = phys["drag_multiplier"]
    infra_risk = {
        "gic_a_per_km": gic_val,
        "gic_level": "critical" if gic_val >= 14.0 else ("elevated" if gic_val >= 6.0 else "nominal"),
        "satellite_drag_multiplier": drag_val,
        "drag_level": "critical" if drag_val >= 4.5 else ("elevated" if drag_val >= 2.2 else "nominal"),
        "hf_blackout_scale": phys["hf_blackout_scale"],
        "hf_level_int": phys["hf_level_int"],
    }

    return {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "engine": payload.engine,
        "artifact_mode": models["artifact_mode"],
        "sha256_verified": models["sha256_verified"],
        "conformal_regime": conformal_regime,
        "forecasts": forecasts,
        "storm_classification": storm_cls,
        "physics": {
            "r_mp_re": phys["r_mp_re"],
            "geo_exposed": phys["geo_exposed"],
            "auroral_equatorward_lat_deg": phys["auroral_equatorward_lat_deg"],
            "e_y_mv_m": phys["e_y_mv_m"],
            "p_dyn_npa": phys["p_dyn_npa"],
            "newell_coupling": phys["newell_coupling"],
            "b_strength_nt": phys["b_strength_nt"],
            "plasma_beta": phys["plasma_beta"],
            "regime": phys["regime"],
        },
        "infrastructure_risk": infra_risk,
        "shap_base_value": round(base_val, 3),
        "shap_attributions": shap_top8,
    }


# =============================================================================
# MATPLOTLIB + REPORTLAB CHART-EMBEDDED PDF GENERATOR
# =============================================================================
def _render_forecast_chart_png(payload: TelemetryInput, result: Dict[str, Any]) -> io.BytesIO:
    fc = result["forecasts"]
    xs = [0] + [f["hours_ahead"] for f in fc]
    x_labels = ["Now"] + [f["horizon"] for f in fc]
    y_pred = [payload.current_dst] + [f["predicted_dst"] for f in fc]
    y_ode = [payload.current_dst] + [f["ode_dst"] for f in fc]
    y_low = [payload.current_dst] + [f["lower_95"] for f in fc]
    y_high = [payload.current_dst] + [f["upper_95"] for f in fc]

    fig, ax = plt.subplots(figsize=(6.8, 2.7), dpi=180)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#f8fafc")

    ax.fill_between(xs, y_low, y_high, color="#3b82f6", alpha=0.18, label="95% Mondrian Conformal Band")
    ax.plot(xs, y_ode, linestyle="--", color="#64748b", linewidth=1.4, label="O'Brien-McPherron ODE")
    ax.plot(xs, y_pred, marker="o", color="#0f172a", linewidth=2.2, markersize=5, label=f"Active ({payload.engine})")

    for thresh, lbl, col in [(-30, "Unsettled (-30)", "#3b82f6"), (-50, "G1 (-50)", "#d97706"), (-100, "G3 (-100)", "#ea580c"), (-200, "G4/G5 (-200)", "#dc2626")]:
        ax.axhline(thresh, linestyle=":", linewidth=1.0, color=col, alpha=0.8)
        ax.text(12.1, thresh, lbl, fontsize=7, color=col, va="center")

    ax.set_xticks(xs)
    ax.set_xticklabels(x_labels, fontsize=8)
    ax.set_xlim(-0.3, 14.3)
    ax.set_ylabel("Dst Index (nT)", fontsize=8.5, fontweight="bold")
    ax.set_title("Multi-Horizon Geomagnetic Dst Forecast & 95% Conformal Bounds", fontsize=9.5, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", fontsize=7.5, frameon=True)
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180)
    plt.close(fig)
    buf.seek(0)
    return buf


def _render_shap_chart_png(result: Dict[str, Any]) -> io.BytesIO:
    attrs = result["shap_attributions"][::-1]
    features = [a["feature"] for a in attrs]
    impacts = [a["shap_impact"] for a in attrs]
    bar_colors = ["#dc2626" if v < 0 else "#16a34a" for v in impacts]

    fig, ax = plt.subplots(figsize=(6.8, 2.6), dpi=180)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#f8fafc")

    ax.barh(features, impacts, color=bar_colors, height=0.62)
    ax.axvline(0.0, color="#334155", linewidth=1.0)
    ax.set_xlabel("Residual SHAP Impact on Dst t+1h (nT)", fontsize=8.5, fontweight="bold")
    ax.set_title("Top-8 Physics-Guided SHAP Feature Attributions (t+1h)", fontsize=9.5, fontweight="bold")
    ax.tick_params(axis="both", labelsize=7.5)
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180)
    plt.close(fig)
    buf.seek(0)
    return buf


def generate_pdf_bytes(payload: TelemetryInput, result: Dict[str, Any]) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
    )
    styles = getSampleStyleSheet()
    title_st = ParagraphStyle("TitleMC", parent=styles["Title"], textColor=colors.HexColor("#0f172a"), fontSize=16, spaceAfter=4)
    h2_st = ParagraphStyle("H2MC", parent=styles["Heading2"], textColor=colors.HexColor("#0f172a"), fontSize=11, spaceBefore=8, spaceAfter=4)
    body_st = ParagraphStyle("BodyMC", parent=styles["BodyText"], fontSize=9.0, leading=12.5)

    storm = result["storm_classification"]
    phys = result["physics"]
    risk = result["infrastructure_risk"]
    fc = result["forecasts"]
    top_drivers = ", ".join([f"{x['feature']} ({x['shap_impact']:+.2f} nT)" for x in result["shap_attributions"][:4]])

    briefing = (
        f"Incoming L1 telemetry ({payload.velocity:.1f} km/s, IMF Bz = {payload.imf_bz:.1f} nT, "
        f"Pdyn = {phys['p_dyn_npa']:.2f} nPa) indicates a <b>{phys['regime']}</b> regime (Plasma Beta = {phys['plasma_beta']:.3f}). "
        f"Using physics-guided residual reconstruction over the O'Brien-McPherron (2000) ODE, the <b>{payload.engine}</b> engine "
        f"forecasts Dst reaching <b>{fc[0]['predicted_dst']:.1f} nT</b> (+/- {fc[0]['conformal_margin']:.1f} nT, "
        f"{result['conformal_regime']} Mondrian regime) at t+1h ({storm['label']} — {storm['category']}). "
        f"Magnetopause standoff Rmp = {phys['r_mp_re']:.2f} Re "
        f"({'GEO EXPOSURE WARNING' if phys['geo_exposed'] else 'outside GEO at 6.6 Re'}). "
        f"Top SHAP residual drivers: {top_drivers}."
    )

    fc_png = _render_forecast_chart_png(payload, result)
    shap_png = _render_shap_chart_png(result)

    story: List[Any] = [
        Paragraph("SPACE WEATHER OPERATIONS — EXECUTIVE MISSION BRIEFING", title_st),
        Paragraph(
            f"<b>Generated:</b> {result['timestamp_utc']} | <b>Source:</b> {payload.source_label} | "
            f"<b>SHA-256 Verified:</b> {result['sha256_verified']} ({len(STATE['models']['verified_hashes'])} artifacts)",
            body_st,
        ),
        Spacer(1, 6),
        Paragraph("1. Operational Threat Summary", h2_st),
        Paragraph(briefing, body_st),
        Spacer(1, 6),
        Paragraph("2. Multi-Horizon Forecast Trajectory (Physics-Guided Residual Ensemble)", h2_st),
        RLImage(fc_png, width=6.8 * inch, height=2.65 * inch),
        Spacer(1, 6),
    ]

    fc_rows = [["Horizon", "Active Dst", "95% Band", "ODE Baseline", "LightGBM", "XGBoost", "Temporal GRU"]]
    for item in fc:
        fc_rows.append(
            [
                item["horizon"],
                f"{item['predicted_dst']:.1f} nT",
                f"[{item['lower_95']:.1f}, {item['upper_95']:.1f}]",
                f"{item['ode_dst']:.1f}",
                f"{item['lgbm_dst']:.1f}",
                f"{item['xgb_dst']:.1f}",
                f"{item['gru_dst']:.1f}",
            ]
        )
    t_fc = Table(fc_rows, colWidths=[0.75 * inch, 0.95 * inch, 1.35 * inch, 0.95 * inch, 0.9 * inch, 0.9 * inch, 1.0 * inch])
    t_fc.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"),
            ]
        )
    )
    story.append(t_fc)
    story.append(Spacer(1, 8))

    story.append(Paragraph("3. SHAP Residual Feature Attributions (t+1h)", h2_st))
    story.append(RLImage(shap_png, width=6.8 * inch, height=2.55 * inch))
    story.append(Spacer(1, 6))

    story.append(Paragraph("4. Infrastructure Risk Assessment", h2_st))
    risk_rows = [
        ["Domain", "Metric", "Status"],
        ["Power Grid GIC Load", f"{risk['gic_a_per_km']:.2f} A/km", risk["gic_level"].upper()],
        ["LEO Thermospheric Drag", f"{risk['satellite_drag_multiplier']:.2f}x", risk["drag_level"].upper()],
        ["Polar Aviation HF Blackout", risk["hf_blackout_scale"], f"Level {risk['hf_level_int']} / 5"],
        ["Auroral Equatorward Reach", f"{phys['auroral_equatorward_lat_deg']:.1f} deg", storm["label"]],
    ]
    t_r = Table(risk_rows, colWidths=[2.6 * inch, 2.0 * inch, 2.2 * inch])
    t_r.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
            ]
        )
    )
    story.append(t_r)

    doc.build(story)
    return buf.getvalue()


def _safe_float(val: Any) -> Optional[float]:
    try:
        if val is None or val == "":
            return None
        f = float(val)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


# =============================================================================
# REST ENDPOINTS
# =============================================================================
@app.get("/api/health")
def get_health() -> Dict[str, Any]:
    models = STATE["models"]
    return {
        "status": "ok",
        "artifact_mode": models["artifact_mode"],
        "sha256_verified": models["sha256_verified"],
        "verified_artifacts_count": len(models["verified_hashes"]),
        "available_engines": ["ensemble", "gru", "lightgbm", "xgboost", "ode"],
        "horizons": models["horizon_labels"],
        "dataset_rows": int(len(STATE["df"])),
        "dataset_path": STATE["data_path"],
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


@app.get("/api/presets")
def get_presets() -> Dict[str, Any]:
    return {
        "presets": PRESETS,
        "superstorm_replay": STATE["superstorm_replay"],
        "storm_replays": STATE["storm_replays"],
    }


@app.get("/api/benchmarks")
def get_benchmarks() -> Dict[str, Any]:
    benchmarks = STATE["models"].get("benchmarks")
    if not benchmarks:
        raise HTTPException(status_code=404, detail="models/benchmark_metrics.json not found.")
    return benchmarks


@app.get("/api/live-noaa")
def get_live_noaa() -> Dict[str, Any]:
    try:
        r_wind = requests.get(NOAA_WIND_URL, timeout=5)
        r_wind.raise_for_status()
        wind_data = r_wind.json()

        r_mag = requests.get(NOAA_MAG_URL, timeout=5)
        r_mag.raise_for_status()
        mag_data = r_mag.json()

        dst_val = -10.0
        try:
            r_dst = requests.get(NOAA_DST_URL, timeout=5)
            r_dst.raise_for_status()
            dst_data = r_dst.json()
            if isinstance(dst_data, list) and len(dst_data) > 1:
                for row in reversed(dst_data[1:]):
                    if isinstance(row, list) and len(row) >= 2:
                        d = _safe_float(row[1])
                        if d is not None:
                            dst_val = float(np.clip(d, -600.0, 150.0))
                            break
        except Exception:
            pass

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

        if velocity is None or bz is None:
            raise ValueError("Missing valid plasma or IMF samples in NOAA feed")

        return {
            "live": True,
            "status": f"Connected to NOAA SWPC RTSW ({wind_ts or 'UTC'})",
            "timestamp_utc": wind_ts or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "telemetry": {
                "velocity": round(velocity, 2),
                "proton_density": round(density if density is not None else 5.0, 2),
                "temperature": round(temp if temp is not None else 150000.0, 1),
                "imf_bx": round(bx if bx is not None else 0.0, 2),
                "imf_by": round(by if by is not None else 0.0, 2),
                "imf_bz": round(bz, 2),
                "current_dst": round(dst_val, 1),
            },
        }
    except Exception as exc:
        return {
            "live": False,
            "status": f"NOAA SWPC offline/timeout ({type(exc).__name__}); returning Quiet Solar Wind fallback.",
            "fallback_preset": "Quiet Solar Wind",
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "telemetry": PRESETS["Quiet Solar Wind"],
        }


@app.post("/api/predict")
def post_predict(payload: TelemetryInput) -> Dict[str, Any]:
    try:
        return execute_prediction(payload)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc


@app.post("/api/report/pdf")
def post_report_pdf(payload: TelemetryInput) -> StreamingResponse:
    try:
        result = execute_prediction(payload)
        pdf_bytes = generate_pdf_bytes(payload, result)
        filename = f"space_weather_mission_report_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M')}.pdf"
        return StreamingResponse(
            io.BytesIO(pdf_bytes),
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"PDF generation failed: {exc}") from exc
