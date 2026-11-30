"""
pipeline.py

Research-Grade Heliophysics Multi-Year Space Weather Forecasting Pipeline (2014-2024).
- Multi-Year NASA SPDF OMNI2 Data Ingestion (2014-2024, ~96,000 hourly observations)
  with local caching in data/raw_omni/ and clean offline fallback.
- Scientific & Empirical Physics Baselines:
    * Persistence Baseline: Dst_pred(t+h) = Dst(t)
    * O'Brien & McPherron (2000) Ring-Current ODE Baseline
- Expanding-Window Walk-Forward Cross-Validation (4 chronological folds + 2023-2024 Hold-Out)
- Multi-Horizon Ensemble Suite (t+1h, t+3h, t+6h, t+12h) with Zero-Pickle Serialization:
    * LightGBM Regressors (models/lgbm_t+*h.txt)
    * XGBoost Regressors (models/xgb_t+*h.json)
    * PyTorch Temporal GRU Sequence Network (24h lookback, models/mlp_weights.pt)
    * Out-of-Fold Ridge Stacking Meta-Learner (models/artifacts.skops)
    * Mondrian / Volatility-Stratified 95% Conformal Prediction Intervals
    * SHAP Feature Attributions (models/shap_attributions.skops, shap_values.npz, shap_summary.json)
    * Academic Benchmark Export (models/benchmark_metrics.json)
    * Cryptographic Manifest (models/checksums.sha256)
"""

from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import lightgbm as lgb
from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd
import requests
import shap
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import skops.io as sio
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from xgboost import XGBRegressor


# =============================================================================
# CONFIGURATION & CONSTANTS
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_OMNI_DIR = DATA_DIR / "raw_omni"
DATASET_PATH = DATA_DIR / "real_nasa_omni_data_v3.csv"
MODELS_DIR = BASE_DIR / "models"

OMNI_BASE_URL = "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni"
OMNI_YEARS = list(range(2014, 2025))  # 2014 through 2024 inclusive

TARGET_COLS = ["Dst_t+1h", "Dst_t+3h", "Dst_t+6h", "Dst_t+12h"]
HORIZON_LABELS = ["t+1h", "t+3h", "t+6h", "t+12h"]
HORIZON_STEPS = [1, 3, 6, 12]

SEQ_LEN = 24
SEQ_CHANNELS = [
    "Velocity",
    "Proton_Density",
    "Temperature",
    "IMF_Bx",
    "IMF_By",
    "IMF_Bz",
    "B_Strength",
    "Dst",
    "E_y",
    "Dynamic_Pressure",
    "Newell_Coupling",
    "Plasma_Beta",
]

PHYSICAL_BOUNDS: Dict[str, Tuple[float, float]] = {
    "Velocity": (0.0, 2000.0),         # km/s
    "Proton_Density": (0.0, 200.0),    # cm^-3
    "IMF_Bz": (-100.0, 100.0),         # nT
}


# =============================================================================
# 1. MULTI-YEAR NASA SPDF OMNI2 INGESTION & FEATURE ENGINEERING
# =============================================================================
def download_omni2_year(year: int, cache_dir: Path) -> Optional[Path]:
    """Download and cache a single yearly OMNI2 ASCII file from NASA SPDF."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    local_path = cache_dir / f"omni2_{year}.dat"
    if local_path.exists() and local_path.stat().st_size > 100_000:
        return local_path

    url = f"{OMNI_BASE_URL}/omni2_{year}.dat"
    try:
        resp = requests.get(url, timeout=12)
        resp.raise_for_status()
        if len(resp.content) > 100_000:
            local_path.write_bytes(resp.content)
            return local_path
    except Exception as exc:
        print(f"  [OMNI2] Could not fetch {year} ({type(exc).__name__})")
    return None


def parse_omni2_file(file_path: Path) -> pd.DataFrame:
    """
    Parse NASA SPDF OMNI2 hourly ASCII file using standard column indices:
      0: Year, 1: DOY (1..366), 2: Hour (0..23),
      8: |B| (nT), 12: Bx GSM, 15: By GSM, 16: Bz GSM,
      22: Proton Temp (K), 23: Proton Density (cm^-3), 24: Solar Wind Speed (km/s),
      38: Kp*10, 40: Dst Index (nT)
    """
    rows: List[Tuple[Any, ...]] = []
    with file_path.open("r", encoding="ascii", errors="ignore") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 42:
                continue
            try:
                yr = int(parts[0])
                doy = int(parts[1])
                hr = int(parts[2])
                ts = datetime(yr, 1, 1) + timedelta(days=doy - 1, hours=hr)
                b_mag = float(parts[8])
                bx = float(parts[12])
                by = float(parts[15])
                bz = float(parts[16])
                temp = float(parts[22])
                dens = float(parts[23])
                vel = float(parts[24])
                kp_raw = float(parts[38])
                dst = float(parts[40])
                rows.append((ts, vel, dens, temp, bx, by, bz, b_mag, kp_raw, dst))
            except ValueError:
                continue

    df = pd.DataFrame(
        rows,
        columns=[
            "Timestamp", "Velocity", "Proton_Density", "Temperature",
            "IMF_Bx", "IMF_By", "IMF_Bz", "B_Strength", "Kp", "Dst",
        ],
    )

    # Replace official NASA OMNI2 missing value sentinels with NaN
    df.loc[df["B_Strength"] >= 999.0, "B_Strength"] = np.nan
    for col in ("IMF_Bx", "IMF_By", "IMF_Bz"):
        df.loc[df[col].abs() >= 999.0, col] = np.nan
    df.loc[df["Temperature"] >= 9999990.0, "Temperature"] = np.nan
    df.loc[df["Proton_Density"] >= 999.0, "Proton_Density"] = np.nan
    df.loc[df["Velocity"] >= 9999.0, "Velocity"] = np.nan
    df.loc[df["Kp"] >= 99.0, "Kp"] = np.nan
    df["Kp"] = df["Kp"] / 10.0
    df.loc[df["Dst"].abs() >= 9999.0, "Dst"] = np.nan
    return df


def engineer_heliophysics_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean sentinels via time-aware interpolation (limit=6h) + ffill/bfill,
    compute derived space physics features, lags, rolling statistics, and
    multi-horizon targets (Dst_t+1h..Dst_t+12h).
    """
    df = raw_df.sort_values("Timestamp").drop_duplicates(subset=["Timestamp"]).reset_index(drop=True)

    # Time-aware interpolation (limit 6h) followed by ffill/bfill
    df = df.set_index("Timestamp")
    num_cols = [c for c in df.columns if np.issubdtype(df[c].dtype, np.number)]
    df[num_cols] = df[num_cols].interpolate(method="time", limit=6).ffill().bfill()
    df = df.reset_index()

    # Clamp physical outliers before derived physics
    df["Velocity"] = df["Velocity"].clip(0.0, 2000.0)
    df["Proton_Density"] = df["Proton_Density"].clip(0.0, 200.0)
    df["IMF_Bz"] = df["IMF_Bz"].clip(-100.0, 100.0)
    df["IMF_Bx"] = df["IMF_Bx"].clip(-100.0, 100.0)
    df["IMF_By"] = df["IMF_By"].clip(-100.0, 100.0)
    df["Temperature"] = df["Temperature"].clip(1000.0, 5_000_000.0)

    # Derived Space Physics Variables
    v = df["Velocity"].values
    n = df["Proton_Density"].values
    t = df["Temperature"].values
    bx = df["IMF_Bx"].values
    by = df["IMF_By"].values
    bz = df["IMF_Bz"].values
    b_mag = np.maximum(df["B_Strength"].values, np.sqrt(bx**2 + by**2 + bz**2))
    df["B_Strength"] = b_mag

    b_t = np.sqrt(by**2 + bz**2)
    theta_c = np.arctan2(np.abs(by), bz)
    df["E_y"] = -1e-3 * v * bz
    df["Dynamic_Pressure"] = 1.6726e-6 * n * (v**2)
    df["Newell_Coupling"] = (
        (np.maximum(v, 1.0) ** (4.0 / 3.0))
        * (np.maximum(b_t, 0.1) ** (2.0 / 3.0))
        * (np.sin(theta_c / 2.0) ** (8.0 / 3.0))
    )

    # Plasma Beta = P_thermal / P_magnetic
    k_b = 1.380649e-23
    mu_0 = 4.0 * np.pi * 1e-7
    p_thermal = (n * 1e6) * k_b * np.maximum(t, 1e3)
    p_mag = ((np.maximum(b_mag, 0.1) * 1e-9) ** 2) / (2.0 * mu_0)
    df["Plasma_Beta"] = np.clip(p_thermal / np.maximum(p_mag, 1e-18), 0.001, 100.0)

    # Infrastructure & Regime Features
    storm_mag = np.maximum(0.0, -df["Dst"].values)
    df["Thermospheric_Density_Multiplier"] = np.clip(
        1.0 + 0.012 * storm_mag + 0.03 * df["Dynamic_Pressure"].values, 1.0, 8.5
    )
    df["GIC_Risk_A_per_km"] = np.clip(
        0.04 * storm_mag + 0.18 * np.maximum(df["E_y"].values, 0.0) + 0.15 * df["Dynamic_Pressure"].values,
        0.0,
        45.0,
    )

    is_icme = (df["Plasma_Beta"] < 0.5) & (df["B_Strength"] > 10.0)
    is_cir = (~is_icme) & (df["Velocity"] > 520.0)
    df["Regime_Label"] = np.where(is_icme, "ICME", np.where(is_cir, "CIR", "Ambient"))
    df["Regime_Code"] = np.where(is_icme, 2, np.where(is_cir, 1, 0))

    # Time-Series Lags (1h, 3h, 6h)
    for lag in (1, 3, 6):
        df[f"Velocity_lag{lag}"] = df["Velocity"].shift(lag)
        df[f"IMF_Bz_lag{lag}"] = df["IMF_Bz"].shift(lag)
        df[f"Dst_lag{lag}"] = df["Dst"].shift(lag)

    # Rolling Statistics (6h and 24h mean & std)
    roll_cols = [
        "Velocity", "Proton_Density", "Temperature",
        "IMF_Bz", "Dynamic_Pressure", "Newell_Coupling",
    ]
    for col in roll_cols:
        for win in (6, 24):
            df[f"{col}_rolling_mean_{win}h"] = df[col].rolling(win, min_periods=1).mean()
            df[f"{col}_rolling_std_{win}h"] = df[col].rolling(win, min_periods=1).std().fillna(0.0)

    # Rates of Change
    df["dBz_dt"] = df["IMF_Bz"].diff().fillna(0.0)
    df["dV_dt"] = df["Velocity"].diff().fillna(0.0)

    # Multi-Horizon Targets
    for step, col in zip(HORIZON_STEPS, TARGET_COLS):
        df[col] = df["Dst"].shift(-step)

    df = df.dropna(subset=["Velocity_lag6", "Dst_lag6"] + TARGET_COLS).reset_index(drop=True)
    return df


def load_or_build_multiyear_dataset() -> Tuple[pd.DataFrame, str]:
    """
    Download and parse NASA SPDF OMNI2 (2014-2024) into data/real_nasa_omni_data_v3.csv.
    Falls back cleanly to existing local data/real_nasa_omni_data_v3.csv if offline.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("[1/6] Checking / ingesting NASA SPDF OMNI2 hourly dataset (2014-2024)...")

    # Check if already consolidated multi-year CSV (>= 50,000 rows)
    if DATASET_PATH.exists():
        existing = pd.read_csv(DATASET_PATH)
        if len(existing) >= 50_000:
            existing["Timestamp"] = pd.to_datetime(existing["Timestamp"])
            print(f"  Using cached multi-year dataset: {len(existing):,} rows ({existing['Timestamp'].min()} to {existing['Timestamp'].max()})")
            return existing, "cached_multiyear_omni2"

    # Attempt to load/download 2014-2024 from NASA SPDF
    yearly_dfs: List[pd.DataFrame] = []
    for yr in OMNI_YEARS:
        fpath = download_omni2_year(yr, RAW_OMNI_DIR)
        if fpath is not None:
            parsed = parse_omni2_file(fpath)
            if len(parsed) > 1000:
                yearly_dfs.append(parsed)

    if len(yearly_dfs) >= 2:
        combined = pd.concat(yearly_dfs, ignore_index=True)
        print(f"  Parsed {len(yearly_dfs)} OMNI2 yearly files ({len(combined):,} raw hourly rows). Engineering features...")
        engineered = engineer_heliophysics_features(combined)
        engineered.to_csv(DATASET_PATH, index=False)
        print(f"  Saved multi-year dataset to {DATASET_PATH} ({len(engineered):,} rows, {engineered.shape[1]} cols).")
        return engineered, "nasa_spdf_omni2_2014_2024"

    # Offline fallback to existing dataset
    if DATASET_PATH.exists():
        fallback = pd.read_csv(DATASET_PATH)
        fallback["Timestamp"] = pd.to_datetime(fallback["Timestamp"])
        print(f"  [OFFLINE FALLBACK] NASA SPDF unreachable; using local {DATASET_PATH} ({len(fallback):,} rows).")
        return fallback, "offline_local_fallback"

    raise FileNotFoundError(
        f"Could not download NASA SPDF OMNI2 data and no fallback dataset exists at {DATASET_PATH}."
    )


def validate_physical_schema(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Enforce strict physical bounds against sensor corruption / data poisoning."""
    n_initial = len(df)
    valid_mask = pd.Series(True, index=df.index)
    report: Dict[str, int] = {}

    for col, (low, high) in PHYSICAL_BOUNDS.items():
        vals = pd.to_numeric(df[col], errors="coerce")
        ok = vals.notna() & np.isfinite(vals) & (vals >= low) & (vals <= high)
        report[col] = int((~ok).sum())
        valid_mask &= ok

    target_ok = df[TARGET_COLS].apply(lambda s: pd.to_numeric(s, errors="coerce")).notna().all(axis=1)
    report["Targets_NonFinite"] = int((~target_ok).sum())
    valid_mask &= target_ok

    clean_df = df.loc[valid_mask].reset_index(drop=True)
    report["Total_Dropped"] = int(n_initial - len(clean_df))
    assert len(clean_df) > 500, "Insufficient valid rows after physical schema validation!"
    for col, (low, high) in PHYSICAL_BOUNDS.items():
        assert (clean_df[col] >= low).all() and (clean_df[col] <= high).all()
    print(f"  Physical schema verified: {len(clean_df):,} / {n_initial:,} rows retained ({report['Total_Dropped']} dropped).")
    return clean_df, report


# =============================================================================
# 2. SCIENTIFIC & EMPIRICAL PHYSICS BASELINES
# =============================================================================
def predict_persistence(df_slice: pd.DataFrame) -> np.ndarray:
    """Persistence Baseline: Dst_pred(t+h) = Dst(t) for all horizons."""
    dst_now = df_slice["Dst"].values.astype(float)
    return np.column_stack([dst_now for _ in HORIZON_STEPS])


def predict_obrien_mcpherron(df_slice: pd.DataFrame) -> np.ndarray:
    """
    O'Brien & McPherron (2000) Empirical Ring-Current ODE Baseline:
      Dst*(t) = Dst(t) - b * sqrt(P_dyn) + c    (b = 7.26, c = 11.0)
      dDst*/dt = Q(V_Bs) - Dst* / tau(V_Bs)
      Q(V_Bs) = -4.4 * (V_Bs - 0.5) if V_Bs > 0.5 else 0.0   (V_Bs = max(0, Ey) in mV/m)
      tau(V_Bs) = 2.40 * exp(9.74 / (4.69 + V_Bs))            (hours)
    Integrates forward causally over h = 1, 3, 6, 12 hours using Euler/exact exponential step.
    """
    b_coeff = 7.26
    c_coeff = 11.0

    dst_0 = df_slice["Dst"].values.astype(float)
    p_dyn = np.maximum(df_slice["Dynamic_Pressure"].values.astype(float), 0.05)
    e_y = df_slice["E_y"].values.astype(float)
    v_bs = np.maximum(0.0, e_y)

    # Pressure-corrected ring current Dst*
    p_term = b_coeff * np.sqrt(p_dyn) - c_coeff
    dst_star_0 = dst_0 - p_term

    q_inj = np.where(v_bs > 0.5, -4.4 * (v_bs - 0.5), 0.0)
    tau = 2.40 * np.exp(9.74 / (4.69 + v_bs))

    preds = []
    for h in HORIZON_STEPS:
        # Exact solution of linear constant-coefficient ODE over horizon h (hours):
        # Dst*(t+h) = Dst*(t)*exp(-h/tau) + Q*tau*(1 - exp(-h/tau))
        decay = np.exp(-float(h) / tau)
        dst_star_h = dst_star_0 * decay + (q_inj * tau) * (1.0 - decay)
        dst_h = dst_star_h + p_term
        preds.append(dst_h)
    return np.column_stack(preds)


# =============================================================================
# 3. PYTORCH TEMPORAL GRU SEQUENCE NETWORK
# =============================================================================
class TemporalGRUNet(nn.Module):
    """
    2-Layer GRU + LayerNorm + Residual Head operating on 24-hour solar wind sequences
    (batch, 24, seq_dim) fused with standardized tabular context (batch, tab_dim).
    """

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


class SequenceWindowDataset(Dataset):
    """Memory-efficient sliding window dataset over pre-scaled sequence & tabular arrays."""

    def __init__(
        self,
        seq_array: np.ndarray,
        tab_array: np.ndarray,
        targets: np.ndarray,
        indices: np.ndarray,
        seq_len: int = SEQ_LEN,
    ):
        self.seq_array = seq_array
        self.tab_array = tab_array
        self.targets = targets
        self.indices = indices
        self.seq_len = seq_len

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pos = int(self.indices[idx])
        start = pos - self.seq_len + 1
        if start < 0:
            pad = np.repeat(self.seq_array[0:1], -start, axis=0)
            window = np.vstack([pad, self.seq_array[0 : pos + 1]])
        else:
            window = self.seq_array[start : pos + 1]
        return (
            torch.from_numpy(window),
            torch.from_numpy(self.tab_array[pos]),
            torch.from_numpy(self.targets[pos]),
        )


def train_temporal_gru(
    seq_scaled: np.ndarray,
    tab_scaled: np.ndarray,
    y_all: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    epochs: int = 16,
    batch_size: int = 256,
) -> TemporalGRUNet:
    """Train PyTorch 2-layer Temporal GRU with cosine LR schedule and best-val checkpoint."""
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cpu")

    train_ds = SequenceWindowDataset(seq_scaled, tab_scaled, y_all, train_idx, SEQ_LEN)
    val_ds = SequenceWindowDataset(seq_scaled, tab_scaled, y_all, val_idx, SEQ_LEN)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False)

    model = TemporalGRUNet(
        seq_dim=seq_scaled.shape[1],
        tab_dim=tab_scaled.shape[1],
        hidden_dim=64,
        out_features=len(TARGET_COLS),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.HuberLoss(delta=15.0)

    best_val_loss = float("inf")
    best_state = None

    for _ in range(epochs):
        model.train()
        for bx_seq, bx_tab, by in train_loader:
            optimizer.zero_grad()
            pred = model(bx_seq, bx_tab)
            loss = criterion(pred, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        val_losses = []
        with torch.no_grad():
            for bx_seq, bx_tab, by in val_loader:
                val_losses.append(float(criterion(model(bx_seq, bx_tab), by).item()))
        mean_val = float(np.mean(val_losses))
        if mean_val < best_val_loss:
            best_val_loss = mean_val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def predict_temporal_gru(
    model: TemporalGRUNet,
    seq_scaled: np.ndarray,
    tab_scaled: np.ndarray,
    y_dummy: np.ndarray,
    indices: np.ndarray,
) -> np.ndarray:
    ds = SequenceWindowDataset(seq_scaled, tab_scaled, y_dummy, indices, SEQ_LEN)
    loader = DataLoader(ds, batch_size=512, shuffle=False)
    preds = []
    model.eval()
    with torch.no_grad():
        for bx_seq, bx_tab, _ in loader:
            preds.append(model(bx_seq, bx_tab).numpy())
    return np.vstack(preds)


# =============================================================================
# 4. METRICS, MONDRIAN CONFORMAL INTERVALS & WALK-FORWARD SPLITS
# =============================================================================
def compute_scientific_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_pers: np.ndarray,
    storm_thresh: float = -50.0,
) -> Dict[str, float]:
    """Compute RMSE, MAE, R2, Storm-Time RMSE, Skill Score vs Persistence, Precision/Recall/F1/TSS."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))

    mse_model = float(mean_squared_error(y_true, y_pred))
    mse_pers = float(mean_squared_error(y_true, y_pers))
    ss_pers = float(1.0 - (mse_model / max(mse_pers, 1e-9)))

    storm_mask = y_true <= storm_thresh
    storm_rmse = (
        float(np.sqrt(mean_squared_error(y_true[storm_mask], y_pred[storm_mask])))
        if np.any(storm_mask)
        else rmse
    )

    actual_pos = y_true <= storm_thresh
    pred_pos = y_pred <= storm_thresh
    tp = int(np.sum(actual_pos & pred_pos))
    fp = int(np.sum((~actual_pos) & pred_pos))
    fn = int(np.sum(actual_pos & (~pred_pos)))
    tn = int(np.sum((~actual_pos) & (~pred_pos)))

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    tss = float(recall - fpr)

    return {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "r2": round(r2, 4),
        "storm_rmse": round(storm_rmse, 4),
        "skill_score_persistence": round(ss_pers, 4),
        "precision": round(precision * 100.0, 2),
        "recall": round(recall * 100.0, 2),
        "f1": round(f1 * 100.0, 2),
        "tss": round(tss, 4),
        "storm_hours_actual": int(np.sum(actual_pos)),
        "storm_hours_detected": tp,
    }


def compute_mondrian_conformal(
    y_val: np.ndarray,
    y_val_pred: np.ndarray,
    bz_val: np.ndarray,
    y_test: np.ndarray,
    y_test_pred: np.ndarray,
    bz_test: np.ndarray,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """
    Volatility-Stratified (Mondrian) 95% Conformal Intervals:
      - Quiet regime:     |IMF_Bz| <= 10 nT
      - Disturbed regime: |IMF_Bz| > 10 nT (CME shocks / sheath)
    """
    val_res = np.abs(y_val - y_val_pred)
    test_res = np.abs(y_test - y_test_pred)

    def _conf_q(residuals: np.ndarray) -> float:
        n = len(residuals)
        if n < 5:
            return float(np.quantile(val_res, 1.0 - alpha))
        q = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
        return float(np.quantile(residuals, q))

    q_all = _conf_q(val_res)
    q_quiet = _conf_q(val_res[np.abs(bz_val) <= 10.0])
    q_disturbed = _conf_q(val_res[np.abs(bz_val) > 10.0])

    test_disturbed = np.abs(bz_test) > 10.0
    test_margins = np.where(test_disturbed, q_disturbed, q_quiet)
    cov_mondrian = float(np.mean(test_res <= test_margins) * 100.0)
    cov_quiet = float(np.mean(test_res[~test_disturbed] <= q_quiet) * 100.0) if np.any(~test_disturbed) else 100.0
    cov_disturbed = float(np.mean(test_res[test_disturbed] <= q_disturbed) * 100.0) if np.any(test_disturbed) else 100.0

    return {
        "margin_nT": round(q_all, 3),
        "quiet_margin_nT": round(q_quiet, 3),
        "disturbed_margin_nT": round(q_disturbed, 3),
        "empirical_coverage": round(cov_mondrian, 2),
        "quiet_coverage": round(cov_quiet, 2),
        "disturbed_coverage": round(cov_disturbed, 2),
    }


def build_walk_forward_splits(df: pd.DataFrame) -> Tuple[List[Tuple[str, np.ndarray, np.ndarray]], np.ndarray, np.ndarray, np.ndarray]:
    """
    Build 4 expanding-window chronological walk-forward folds across 2014-2022
    and hold out 2023-2024 as a strict unseen test set (containing May 2024 G5 Superstorm).
    Automatically adapts cleanly if running on the single-year offline fallback dataset.
    """
    ts = pd.to_datetime(df["Timestamp"])
    n = len(df)
    idx_all = np.arange(n)

    has_multiyear = (ts.dt.year.min() <= 2016) and (ts.dt.year.max() >= 2024)
    if has_multiyear:
        test_idx = idx_all[ts >= "2023-01-01"]
        pre_mask = ts < "2023-01-01"
        train_final_idx = idx_all[ts < "2022-01-01"]
        val_final_idx = idx_all[(ts >= "2022-01-01") & pre_mask]

        folds = [
            ("Fold 1 (Val 2017-2018)", idx_all[ts < "2017-01-01"], idx_all[(ts >= "2017-01-01") & (ts < "2019-01-01")]),
            ("Fold 2 (Val 2019-2020)", idx_all[ts < "2019-01-01"], idx_all[(ts >= "2019-01-01") & (ts < "2021-01-01")]),
            ("Fold 3 (Val 2021)",      idx_all[ts < "2021-01-01"], idx_all[(ts >= "2021-01-01") & (ts < "2022-01-01")]),
            ("Fold 4 (Val 2022)",      idx_all[ts < "2022-01-01"], idx_all[(ts >= "2022-01-01") & (ts < "2023-01-01")]),
        ]
        return folds, train_final_idx, val_final_idx, test_idx

    # Fallback expanding folds on smaller local dataset (final 20% unseen test)
    test_start = int(n * 0.80)
    val_start = int(n * 0.65)
    test_idx = idx_all[test_start:]
    train_final_idx = idx_all[:val_start]
    val_final_idx = idx_all[val_start:test_start]

    folds = [
        ("Fold 1", idx_all[: int(n * 0.30)], idx_all[int(n * 0.30) : int(n * 0.42)]),
        ("Fold 2", idx_all[: int(n * 0.42)], idx_all[int(n * 0.42) : int(n * 0.54)]),
        ("Fold 3", idx_all[: int(n * 0.54)], idx_all[int(n * 0.54) : int(n * 0.66)]),
        ("Fold 4", idx_all[: int(n * 0.66)], idx_all[int(n * 0.66) : test_start]),
    ]
    return folds, train_final_idx, val_final_idx, test_idx


def compute_sha256(file_path: Path) -> str:
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def write_and_verify_checksums(models_dir: Path, artifact_files: List[Path]) -> Path:
    checksum_path = models_dir / "checksums.sha256"
    lines = []
    for path in sorted(artifact_files, key=lambda p: p.name):
        lines.append(f"{compute_sha256(path)}  {path.name}")
    checksum_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    for line in checksum_path.read_text(encoding="utf-8").strip().splitlines():
        digest_str, filename = line.split("  ", maxsplit=1)
        assert compute_sha256(models_dir / filename) == digest_str, f"SHA-256 check failed: {filename}"
    return checksum_path


# =============================================================================
# MAIN RESEARCH PIPELINE
# =============================================================================
def run_research_pipeline() -> None:
    print("=" * 94)
    print("SPACE WEATHER AI — RESEARCH-GRADE HELIOPHYSICS FORECASTING PIPELINE (2014-2024)")
    print("=" * 94)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df_raw, data_source = load_or_build_multiyear_dataset()
    df, violation_report = validate_physical_schema(df_raw)

    exclude_cols = {"Timestamp", "Regime_Label", *TARGET_COLS}
    feature_names = [
        c for c in df.columns
        if c not in exclude_cols and np.issubdtype(df[c].dtype, np.number)
    ]

    X_all = df[feature_names].astype(np.float32)
    Y_all = df[TARGET_COLS].values.astype(np.float32)
    ode_all = predict_obrien_mcpherron(df).astype(np.float32)
    Y_res_all = Y_all - ode_all

    folds, train_idx, val_idx, test_idx = build_walk_forward_splits(df)
    print(f"  Dataset Source: {data_source} | Total Rows: {len(df):,} | Features: {len(feature_names)}")
    print(f"  Formulation: Physics-Guided Residual Learning (y_res = Dst_actual - Dst_OBrien_McPherron)")
    print(f"  Final Split -> Train: {len(train_idx):,} | Calib/Val: {len(val_idx):,} | Unseen Test (2023-2024): {len(test_idx):,}\n")

    # -------------------------------------------------------------------------
    # [2/6] EXPANDING-WINDOW WALK-FORWARD CROSS-VALIDATION (4 FOLDS)
    # -------------------------------------------------------------------------
    print("[2/6] Running 4-Fold Expanding-Window Walk-Forward Cross-Validation (Physics-Guided LightGBM)...")
    cv_fold_results: List[Dict[str, Any]] = []
    for fold_name, f_tr, f_va in folds:
        m_1h = LGBMRegressor(
            n_estimators=250, learning_rate=0.04, max_depth=6, num_leaves=31,
            subsample=0.85, colsample_bytree=0.85, random_state=42, n_jobs=-1, verbose=-1,
        )
        m_1h.fit(
            X_all.iloc[f_tr], Y_res_all[f_tr, 0],
            eval_set=[(X_all.iloc[f_va], Y_res_all[f_va, 0])],
            callbacks=[lgb.early_stopping(25, verbose=False)],
        )
        p_1h = ode_all[f_va, 0] + m_1h.predict(X_all.iloc[f_va])
        pers_1h = df["Dst"].values[f_va]
        met_1h = compute_scientific_metrics(Y_all[f_va, 0], p_1h, pers_1h)

        m_6h = LGBMRegressor(
            n_estimators=250, learning_rate=0.04, max_depth=6, num_leaves=31,
            subsample=0.85, colsample_bytree=0.85, random_state=42, n_jobs=-1, verbose=-1,
        )
        m_6h.fit(
            X_all.iloc[f_tr], Y_res_all[f_tr, 2],
            eval_set=[(X_all.iloc[f_va], Y_res_all[f_va, 2])],
            callbacks=[lgb.early_stopping(25, verbose=False)],
        )
        p_6h = ode_all[f_va, 2] + m_6h.predict(X_all.iloc[f_va])
        met_6h = compute_scientific_metrics(Y_all[f_va, 2], p_6h, pers_1h)

        cv_fold_results.append(
            {
                "fold": fold_name,
                "train_hours": int(len(f_tr)),
                "val_hours": int(len(f_va)),
                "t+1h_rmse": met_1h["rmse"],
                "t+1h_r2": met_1h["r2"],
                "t+1h_skill_vs_pers": met_1h["skill_score_persistence"],
                "t+6h_rmse": met_6h["rmse"],
                "t+6h_r2": met_6h["r2"],
            }
        )
        print(
            f"  {fold_name:<24} | t+1h RMSE: {met_1h['rmse']:6.2f} nT (R2={met_1h['r2']:.3f}, SS={met_1h['skill_score_persistence']:+.3f}) "
            f"| t+6h RMSE: {met_6h['rmse']:6.2f} nT"
        )

    # -------------------------------------------------------------------------
    # [3/6] SCIENTIFIC BASELINES + PHYSICS-GUIDED LIGHTGBM & XGBOOST
    # -------------------------------------------------------------------------
    print("\n[3/6] Training Physics-Guided Residual LightGBM & XGBoost multi-horizon ensembles...")
    X_tr, X_va, X_te = X_all.iloc[train_idx], X_all.iloc[val_idx], X_all.iloc[test_idx]
    Y_tr, Y_va, Y_te = Y_all[train_idx], Y_all[val_idx], Y_all[test_idx]
    Y_res_tr, Y_res_va = Y_res_all[train_idx], Y_res_all[val_idx]

    ode_va = ode_all[val_idx]
    ode_test = ode_all[test_idx]
    pers_test = predict_persistence(df.iloc[test_idx])

    lgb_models: Dict[str, LGBMRegressor] = {}
    xgb_models: Dict[str, XGBRegressor] = {}
    lgb_val_res = np.zeros_like(Y_va)
    lgb_test_res = np.zeros_like(Y_te)
    xgb_val_res = np.zeros_like(Y_va)
    xgb_test_res = np.zeros_like(Y_te)
    saved_artifacts: List[Path] = []

    for i, (lbl, col) in enumerate(zip(HORIZON_LABELS, TARGET_COLS)):
        # LightGBM on O'Brien-McPherron residuals
        lgbm = LGBMRegressor(
            n_estimators=400, learning_rate=0.035, max_depth=6, num_leaves=31,
            subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0,
            random_state=42 + i, n_jobs=-1, verbose=-1,
        )
        lgbm.fit(
            X_tr, Y_res_tr[:, i],
            eval_set=[(X_va, Y_res_va[:, i])],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        lgb_models[col] = lgbm
        lgb_val_res[:, i] = lgbm.predict(X_va)
        lgb_test_res[:, i] = lgbm.predict(X_te)

        lgb_path = MODELS_DIR / f"lgbm_{lbl}.txt"
        lgbm.booster_.save_model(str(lgb_path))
        saved_artifacts.append(lgb_path)

        # XGBoost on O'Brien-McPherron residuals
        xgb = XGBRegressor(
            n_estimators=400, learning_rate=0.035, max_depth=6,
            subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0,
            tree_method="hist", early_stopping_rounds=30,
            random_state=42 + i, n_jobs=-1,
        )
        xgb.fit(X_tr, Y_res_tr[:, i], eval_set=[(X_va, Y_res_va[:, i])], verbose=False)
        xgb_models[col] = xgb
        xgb_val_res[:, i] = xgb.predict(X_va)
        xgb_test_res[:, i] = xgb.predict(X_te)

        xgb_path = MODELS_DIR / f"xgb_{lbl}.json"
        xgb.get_booster().save_model(str(xgb_path))
        saved_artifacts.append(xgb_path)

    lgb_test_preds = ode_test + lgb_test_res
    xgb_test_preds = ode_test + xgb_test_res

    # -------------------------------------------------------------------------
    # [4/6] PYTORCH TEMPORAL GRU SEQUENCE NETWORK (24H LOOKBACK, RESIDUAL TARGET)
    # -------------------------------------------------------------------------
    print("[4/6] Training Physics-Guided PyTorch Temporal GRU (24h sequence + LayerNorm + Residual head)...")
    tab_scaler = StandardScaler()
    tab_scaler.fit(X_tr.values)
    tab_scaled_all = tab_scaler.transform(X_all.values).astype(np.float32)

    seq_cols_present = [c for c in SEQ_CHANNELS if c in df.columns]
    seq_scaler = StandardScaler()
    seq_raw_all = df[seq_cols_present].values.astype(np.float32)
    seq_scaler.fit(seq_raw_all[train_idx])
    seq_scaled_all = seq_scaler.transform(seq_raw_all).astype(np.float32)

    gru_model = train_temporal_gru(
        seq_scaled_all, tab_scaled_all, Y_res_all,
        train_idx=train_idx, val_idx=val_idx,
        epochs=16, batch_size=256,
    )
    gru_val_res = predict_temporal_gru(gru_model, seq_scaled_all, tab_scaled_all, Y_res_all, val_idx)
    gru_test_res = predict_temporal_gru(gru_model, seq_scaled_all, tab_scaled_all, Y_res_all, test_idx)
    gru_test_preds = ode_test + gru_test_res

    gru_weights_path = MODELS_DIR / "mlp_weights.pt"
    torch.save(gru_model.state_dict(), gru_weights_path)
    saved_artifacts.append(gru_weights_path)

    # -------------------------------------------------------------------------
    # [5/6] OUT-OF-FOLD RIDGE STACKING & MONDRIAN CONFORMAL CALIBRATION
    # -------------------------------------------------------------------------
    print("[5/6] Fitting Residual Ridge Stacking Meta-Learner & Mondrian 95% Conformal Intervals...")
    stacking_models: Dict[str, Ridge] = {}
    stack_val_preds = np.zeros_like(Y_va)
    stack_test_preds = np.zeros_like(Y_te)
    conformal_bounds: Dict[str, Dict[str, float]] = {}

    bz_val = df["IMF_Bz"].values[val_idx]
    bz_test = df["IMF_Bz"].values[test_idx]

    # Split validation set 50/50 chronologically: first half fits Ridge stacker, second half calibrates conformal bounds
    mid_val = len(val_idx) // 2

    for i, col in enumerate(TARGET_COLS):
        V_meta = np.column_stack([lgb_val_res[:, i], xgb_val_res[:, i], gru_val_res[:, i]])
        T_meta = np.column_stack([lgb_test_res[:, i], xgb_test_res[:, i], gru_test_res[:, i]])

        ridge = Ridge(alpha=10.0)
        ridge.fit(V_meta[:mid_val], Y_res_va[:mid_val, i])
        stacking_models[col] = ridge

        stack_val_preds[:, i] = ode_va[:, i] + ridge.predict(V_meta)
        stack_test_preds[:, i] = ode_test[:, i] + ridge.predict(T_meta)

        conformal_bounds[col] = compute_mondrian_conformal(
            Y_va[mid_val:, i],
            stack_val_preds[mid_val:, i],
            bz_val[mid_val:],
            Y_te[:, i],
            stack_test_preds[:, i],
            bz_test,
            alpha=0.05,
        )

    # Evaluate all 6 models across all 4 horizons on strict unseen 2023-2024 Hold-Out
    model_preds_map = {
        "Persistence": pers_test,
        "O'Brien-McPherron Physics ODE": ode_test,
        "LightGBM": lgb_test_preds,
        "XGBoost": xgb_test_preds,
        "PyTorch Temporal GRU": gru_test_preds,
        "Stacking Ensemble": stack_test_preds,
    }

    per_horizon_benchmarks: Dict[str, Dict[str, Dict[str, float]]] = {}
    lgb_metrics_compat: Dict[str, Dict[str, float]] = {}
    nn_metrics_compat: Dict[str, Dict[str, float]] = {}

    for i, (lbl, col) in enumerate(zip(HORIZON_LABELS, TARGET_COLS)):
        per_horizon_benchmarks[lbl] = {}
        for m_name, m_preds in model_preds_map.items():
            metrics = compute_scientific_metrics(Y_te[:, i], m_preds[:, i], pers_test[:, i])
            if m_name == "Stacking Ensemble":
                metrics["conformal_coverage_95"] = conformal_bounds[col]["empirical_coverage"]
                metrics["quiet_margin_nT"] = conformal_bounds[col]["quiet_margin_nT"]
                metrics["disturbed_margin_nT"] = conformal_bounds[col]["disturbed_margin_nT"]
            else:
                # Nominal empirical coverage using the calibrated overall margin for reference
                cov = float(np.mean(np.abs(Y_te[:, i] - m_preds[:, i]) <= conformal_bounds[col]["margin_nT"]) * 100.0)
                metrics["conformal_coverage_95"] = round(cov, 2)
            per_horizon_benchmarks[lbl][m_name] = metrics

        lgb_metrics_compat[col] = {
            "MAE": per_horizon_benchmarks[lbl]["LightGBM"]["mae"],
            "RMSE": per_horizon_benchmarks[lbl]["LightGBM"]["rmse"],
            "R2": per_horizon_benchmarks[lbl]["LightGBM"]["r2"],
            "Recall": per_horizon_benchmarks[lbl]["LightGBM"]["recall"],
        }
        nn_metrics_compat[col] = {
            "MAE": per_horizon_benchmarks[lbl]["PyTorch Temporal GRU"]["mae"],
            "RMSE": per_horizon_benchmarks[lbl]["PyTorch Temporal GRU"]["rmse"],
            "R2": per_horizon_benchmarks[lbl]["PyTorch Temporal GRU"]["r2"],
            "Recall": per_horizon_benchmarks[lbl]["PyTorch Temporal GRU"]["recall"],
        }

    # Add Hold-Out row to Walk-Forward CV table
    cv_fold_results.append(
        {
            "fold": "2023-2024 Hold-Out (Unseen)",
            "train_hours": int(len(train_idx)),
            "val_hours": int(len(test_idx)),
            "t+1h_rmse": per_horizon_benchmarks["t+1h"]["Stacking Ensemble"]["rmse"],
            "t+1h_r2": per_horizon_benchmarks["t+1h"]["Stacking Ensemble"]["r2"],
            "t+1h_skill_vs_pers": per_horizon_benchmarks["t+1h"]["Stacking Ensemble"]["skill_score_persistence"],
            "t+6h_rmse": per_horizon_benchmarks["t+6h"]["Stacking Ensemble"]["rmse"],
            "t+6h_r2": per_horizon_benchmarks["t+6h"]["Stacking Ensemble"]["r2"],
        }
    )

    # Sample 300 parity scatter points from unseen test set (75 per horizon, stratified to include extreme storm hours)
    parity_samples: List[Dict[str, Any]] = []
    ts_test = df["Timestamp"].iloc[test_idx].dt.strftime("%Y-%m-%dT%H:%M:%SZ").values
    for i, lbl in enumerate(HORIZON_LABELS):
        storm_pos = np.where(Y_te[:, i] <= -50.0)[0]
        quiet_pos = np.where(Y_te[:, i] > -50.0)[0]
        n_storm = min(35, len(storm_pos))
        n_quiet = 75 - n_storm
        sel_storm = storm_pos[np.linspace(0, len(storm_pos) - 1, n_storm, dtype=int)] if n_storm > 0 else np.array([], dtype=int)
        sel_quiet = quiet_pos[np.linspace(0, len(quiet_pos) - 1, min(n_quiet, len(quiet_pos)), dtype=int)]
        selected = np.sort(np.concatenate([sel_storm, sel_quiet]))
        for idx_local in selected:
            parity_samples.append(
                {
                    "horizon": lbl,
                    "timestamp": str(ts_test[idx_local]),
                    "actual_dst": round(float(Y_te[idx_local, i]), 2),
                    "predicted_dst": round(float(stack_test_preds[idx_local, i]), 2),
                    "persistence_dst": round(float(pers_test[idx_local, i]), 2),
                }
            )

    # -------------------------------------------------------------------------
    # [6/6] SHAP ATTRIBUTIONS, BENCHMARK JSON, SKOPS & SHA-256 MANIFEST
    # -------------------------------------------------------------------------
    print("[6/6] Exporting SHAP attributions, benchmark_metrics.json, skops artifacts, and SHA-256 manifest...")
    sample_n = min(300, len(X_te))
    sample_pos = np.linspace(0, len(X_te) - 1, sample_n, dtype=int)
    X_shap = X_te.iloc[sample_pos].copy()
    explainer = shap.TreeExplainer(lgb_models["Dst_t+1h"])
    shap_exp = explainer(X_shap)

    shap_vals_arr = np.asarray(shap_exp.values, dtype=np.float32)
    base_vals_arr = np.asarray(getattr(shap_exp, "base_values", explainer.expected_value), dtype=np.float32)
    sample_data_arr = np.asarray(X_shap.values, dtype=np.float32)

    # Save SHAP safely via skops AND compressed npz + summary json
    shap_skops_path = MODELS_DIR / "shap_attributions.skops"
    sio.dump(
        {
            "shap_values": shap_vals_arr,
            "base_values": base_vals_arr,
            "sample_data": sample_data_arr,
            "feature_names": feature_names,
            "horizon": "Dst_t+1h",
        },
        shap_skops_path,
    )
    saved_artifacts.append(shap_skops_path)

    shap_npz_path = MODELS_DIR / "shap_values.npz"
    np.savez_compressed(
        shap_npz_path,
        shap_values=shap_vals_arr,
        base_values=base_vals_arr,
        sample_data=sample_data_arr,
    )
    saved_artifacts.append(shap_npz_path)

    mean_abs_shap = np.mean(np.abs(shap_vals_arr), axis=0)
    shap_ranking = sorted(
        [{"feature": f, "mean_abs_shap": round(float(v), 4)} for f, v in zip(feature_names, mean_abs_shap)],
        key=lambda x: x["mean_abs_shap"],
        reverse=True,
    )
    shap_summary_path = MODELS_DIR / "shap_summary.json"
    shap_summary_path.write_text(
        json.dumps(
            {
                "horizon": "Dst_t+1h",
                "sample_size": int(sample_n),
                "feature_names": feature_names,
                "top_features": shap_ranking,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    saved_artifacts.append(shap_summary_path)

    # Export formal academic benchmark JSON
    benchmark_payload = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset_source": data_source,
        "prediction_mode": "physics_guided_residual_obrien_mcpherron",
        "total_hours": int(len(df)),
        "train_hours": int(len(train_idx)),
        "calibration_hours": int(len(val_idx)),
        "holdout_test_hours": int(len(test_idx)),
        "date_range": {
            "start": str(df["Timestamp"].min()),
            "end": str(df["Timestamp"].max()),
            "holdout_start": str(df["Timestamp"].iloc[test_idx[0]]),
            "holdout_end": str(df["Timestamp"].iloc[test_idx[-1]]),
        },
        "horizons": HORIZON_LABELS,
        "models": list(model_preds_map.keys()),
        "per_horizon_metrics": per_horizon_benchmarks,
        "mondrian_conformal": conformal_bounds,
        "walk_forward_cv": cv_fold_results,
        "parity_scatter_samples": parity_samples,
    }
    benchmark_path = MODELS_DIR / "benchmark_metrics.json"
    benchmark_path.write_text(json.dumps(benchmark_payload, indent=2), encoding="utf-8")
    saved_artifacts.append(benchmark_path)

    # Save unified skops artifact bundle
    artifacts_payload = {
        "prediction_mode": "physics_guided_residual_obrien_mcpherron",
        "scaler": tab_scaler,
        "seq_scaler": seq_scaler,
        "seq_channels": seq_cols_present,
        "seq_len": SEQ_LEN,
        "stacking_models": stacking_models,
        "feature_names": feature_names,
        "horizons": TARGET_COLS,
        "horizon_labels": HORIZON_LABELS,
        "physical_bounds": PHYSICAL_BOUNDS,
        "violation_report": violation_report,
        "conformal_bounds": conformal_bounds,
        "lgb_metrics": lgb_metrics_compat,
        "nn_metrics": nn_metrics_compat,
        "mlp_architecture": {
            "type": "TemporalGRUNet",
            "seq_dim": len(seq_cols_present),
            "tab_dim": len(feature_names),
            "hidden_dim": 64,
            "in_features": len(feature_names),
            "out_features": len(TARGET_COLS),
        },
        "lgbm_files": {col: f"lgbm_{lbl}.txt" for lbl, col in zip(HORIZON_LABELS, TARGET_COLS)},
        "xgb_files": {col: f"xgb_{lbl}.json" for lbl, col in zip(HORIZON_LABELS, TARGET_COLS)},
        "mlp_weights_file": "mlp_weights.pt",
        "shap_file": "shap_values.npz",
        "shap_skops_file": "shap_attributions.skops",
        "benchmark_file": "benchmark_metrics.json",
    }
    skops_path = MODELS_DIR / "artifacts.skops"
    sio.dump(artifacts_payload, skops_path)
    saved_artifacts.append(skops_path)

    # Verify zero-pickle round-trip loading & write SHA-256 manifest
    _ = lgb.Booster(model_file=str(MODELS_DIR / "lgbm_t+1h.txt"))
    _ = torch.load(gru_weights_path, map_location="cpu", weights_only=True)
    with np.load(shap_npz_path, allow_pickle=False) as check_npz:
        assert "shap_values" in check_npz
    untrusted_art = sio.get_untrusted_types(file=skops_path)
    _ = sio.load(skops_path, trusted=untrusted_art)

    checksum_path = write_and_verify_checksums(MODELS_DIR, saved_artifacts)
    print(f"  Verified {len(saved_artifacts)} artifacts and wrote {checksum_path}\n")

    # Print Academic Comparison Table (2023-2024 Unseen Hold-Out)
    print("=" * 108)
    print("UNSEEN HOLD-OUT BENCHMARK (2023-2024): SCIENTIFIC BASELINES vs ENSEMBLE & TEMPORAL GRU")
    print("=" * 108)
    print(f"{'Horizon':<7} | {'Model':<29} | {'RMSE':>7} | {'StormRMSE':>9} | {'R2':>7} | {'SS_pers':>8} | {'F1%':>6} | {'TSS':>6}")
    print("-" * 108)
    for lbl in HORIZON_LABELS:
        for m_name, met in per_horizon_benchmarks[lbl].items():
            print(
                f"{lbl:<7} | {m_name:<29} | {met['rmse']:7.2f} | {met['storm_rmse']:9.2f} | "
                f"{met['r2']:7.3f} | {met['skill_score_persistence']:+8.3f} | {met['f1']:6.1f} | {met['tss']:6.3f}"
            )
        print("-" * 108)

    print("\nMONDRIAN 95% CONFORMAL INTERVALS (QUIET |Bz|<=10 nT vs DISTURBED |Bz|>10 nT):")
    for lbl, col in zip(HORIZON_LABELS, TARGET_COLS):
        cb = conformal_bounds[col]
        print(
            f"  {lbl:<5} | Quiet: +/-{cb['quiet_margin_nT']:5.2f} nT ({cb['quiet_coverage']:5.1f}%) | "
            f"Disturbed: +/-{cb['disturbed_margin_nT']:5.2f} nT ({cb['disturbed_coverage']:5.1f}%) | "
            f"Overall Cov: {cb['empirical_coverage']:5.1f}%"
        )


if __name__ == "__main__":
    run_research_pipeline()
