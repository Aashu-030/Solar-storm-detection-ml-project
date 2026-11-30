# Space Weather AI Mission Control Platform

*Physics-Guided Multi-Horizon Geomagnetic Storm Forecasting and Infrastructure Risk Mission Control Platform*

---

## Architecture Overview

This platform provides real-time and historical multi-horizon geomagnetic storm forecasting (`Dst` index at `t+1h`, `t+3h`, `t+6h`, and `t+12h`) paired with magnetospheric physics diagnostics and critical infrastructure risk assessment.

- **Multi-Year Heliophysics Dataset (`2014–2024`):** Engineered from 11 years of hourly NASA SPDF OMNI2 solar wind plasma, interplanetary magnetic field (IMF GSM), and Kyoto WDC `Dst` observations (**96,414 hourly rows**, **56 features** including Interplanetary Electric Field $E_y$, Dynamic Pressure $P_{\text{dyn}}$, Newell Coupling, Plasma Beta, Thermospheric Drag Multiplier, GIC Risk, time lags, and 6h/24h rolling volatility).
- **Physics-Guided Residual Learning:** Instead of predicting raw `Dst` directly (which limits tree extrapolation during extreme solar storms), LightGBM, XGBoost, and a PyTorch 2-layer **24-hour Temporal GRU** predict the residual correction over the empirical **O'Brien–McPherron (2000) Ring-Current ODE** baseline:
  $$\widehat{\text{Dst}}(t+h) = \text{Dst}_{\text{ODE}}(t+h) + \hat{y}_{\text{residual}}(t+h)$$
  An out-of-fold **Ridge Stacking Meta-Learner** combines all three residual models across every horizon.
- **Mondrian 95% Conformal Uncertainty Quantification:** Calibrates separate distribution-free 95% prediction intervals for Quiet (`|IMF Bz| <= 10 nT`) and Disturbed (`|IMF Bz| > 10 nT`) CME/sheath regimes so uncertainty bands widen automatically during geomagnetic shocks.
- **Zero-Pickle Security & Integrity:** All 14 production artifacts in `models/` are serialized using safe native formats (`lgbm_t+*h.txt`, `xgb_t+*h.json`, PyTorch `weights_only=True` in `mlp_weights.pt`, `skops.io` with `trusted=[]` in `artifacts.skops`, compressed NumPy `allow_pickle=False` for SHAP) and cryptographically verified on startup via `models/checksums.sha256`.
- **Aerospace Mission Control UI:** Full-stack FastAPI (`127.0.0.1:8000`) + React/TypeScript/Tailwind CSS (`localhost:3005`) interface featuring an offline-resilient 3D WebGL Earth & Auroral Oval globe with wireframe Magnetopause compression (`Rₘₚ` vs. `6.6 Rₑ` GEO threshold), Multi-Horizon Forecast with 3 historic 72-hour storm replays (`May 2024 G5`, `Sep 2017 G4`, `Mar 2015 G4`), Infrastructure Risk Matrix, SHAP Attribution, Academic Validation & Benchmarks, Live NOAA SWPC telemetry ingestion, and chart-embedded ReportLab PDF mission reports.

---

## Unseen 2023–2024 Hold-Out Benchmarks

Evaluated chronologically on **17,532 unseen hourly observations** (`2023-01-01` to `2024-12-31`, including the May 10–12, 2024 G5 Superstorm) after training on `2014–2022` (`70,122` train / `8,760` calibration hours). Metrics sourced directly from [`models/benchmark_metrics.json`](models/benchmark_metrics.json):

| Horizon | Model | Overall RMSE (nT) | Storm RMSE (`Dst <= -50 nT`) | $R^2$ | Skill Score ($SS_{\text{pers}}$) | Storm F1% | TSS | Empirical 95% Cov. |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **t+1h** | Persistence | 5.19 | 13.26 | 0.960 | +0.000 | 90.2 | 0.896 | 89.2% |
| **t+1h** | O'Brien–McPherron ODE | 4.41 | 10.54 | 0.971 | +0.277 | 91.1 | 0.895 | 92.4% |
| **t+1h** | **Stacking Ensemble** | **3.99** | **9.64** | **0.977** | **+0.410** | **91.2** | 0.876 | **93.8%** |
| **t+3h** | Persistence | 10.64 | 30.41 | 0.832 | +0.000 | 80.2 | 0.790 | 90.1% |
| **t+3h** | O'Brien–McPherron ODE | 10.01 | 26.06 | 0.852 | +0.116 | 79.8 | 0.799 | 91.6% |
| **t+3h** | **Stacking Ensemble** | **8.90** | **25.01** | **0.883** | **+0.301** | **82.1** | 0.739 | **93.6%** |
| **t+6h** | Persistence | 15.75 | 49.16 | 0.633 | +0.000 | 70.1 | 0.683 | 89.1% |
| **t+6h** | O'Brien–McPherron ODE | 15.74 | 43.00 | 0.633 | +0.001 | 64.7 | 0.676 | 89.4% |
| **t+6h** | **Stacking Ensemble** | **13.10** | **41.06** | **0.746** | **+0.309** | 69.1 | 0.564 | **93.1%** |
| **t+12h** | Persistence | 22.36 | 75.68 | 0.260 | +0.000 | 54.2 | 0.514 | 86.2% |
| **t+12h** | O'Brien–McPherron ODE | 24.10 | 68.49 | 0.141 | −0.161 | 42.6 | 0.478 | 84.3% |
| **t+12h** | **Stacking Ensemble** | **18.70** | **63.95** | **0.482** | **+0.300** | 51.9 | 0.369 | **91.7%** |

---

## Quickstart

### 1. Install Dependencies
```powershell
python -m pip install -r requirements.txt
cd frontend
npm install
cd ..
```

### 2. One-Click Full-Stack Launch
Double-click **`launch_ui.bat`** in File Explorer, or run:
```powershell
python start_mission_control.py
```
This automatically starts the FastAPI backend (`http://127.0.0.1:8000`), starts the Vite React frontend (`http://127.0.0.1:3005`), waits for health checks, and opens **[http://localhost:3005](http://localhost:3005)** in your default browser.

### 3. Run Automated API Verification Tests
```powershell
python -m pytest -v
```

---

## Directory Structure

```text
.
├── api.py                        # FastAPI backend (port 8000): inference, benchmarks, replays, PDF reports
├── pipeline.py                   # Multi-year OMNI2 (2014-2024) ingestion, residual training, CV & benchmarking
├── start_mission_control.py      # Full-stack launcher (FastAPI :8000 + React :3005 + browser auto-open)
├── launch_ui.bat                 # Windows one-click batch launcher
├── requirements.txt              # Locked Python dependencies
├── data/
│   └── real_nasa_omni_data_v3.csv # Consolidated 96,414-row NASA OMNI2 + Kyoto Dst dataset
├── models/
│   ├── artifacts.skops           # Scalers, Ridge stackers, Mondrian conformal bounds (trusted=[])
│   ├── benchmark_metrics.json    # Formal 6-model benchmark suite, 4-fold CV & 300 parity points
│   ├── checksums.sha256          # SHA-256 cryptographic manifest for all 14 model artifacts
│   ├── lgbm_t+{1,3,6,12}h.txt    # Native LightGBM residual boosters
│   ├── xgb_t+{1,3,6,12}h.json    # Native XGBoost residual boosters
│   ├── mlp_weights.pt            # PyTorch 24h Temporal GRU weights (weights_only=True)
│   ├── shap_attributions.skops   # SHAP attributions (skops)
│   ├── shap_values.npz           # SHAP numeric arrays (allow_pickle=False)
│   └── shap_summary.json         # Global SHAP feature ranking
├── frontend/
│   ├── public/textures/          # Local offline WebGL Earth night & topology textures
│   ├── src/components/           # OrbitalGlobe, MultiHorizon, InfrastructureRisk, SHAP & Benchmarks views
│   └── vite.config.ts            # Vite + Tailwind CSS v4 config (port 3005)
└── tests/
    └── test_api.py               # Automated pytest + FastAPI TestClient verification suite
```
