"""
processor_v3.py

Space Weather AI Platform v3.0 Data & Physics Engine.
Extends real NASA/NOAA/Kyoto telemetry with:
- Multi-horizon forecasting targets: Dst_t+1h, Dst_t+3h, Dst_t+6h, Dst_t+12h
- Thermospheric Density Enhancement Multiplier (LEO satellite orbital drag risk)
- Geomagnetically Induced Current (GIC) Risk Coefficient (A/km for power grids)
- Space Plasma Beta (thermal vs magnetic pressure ratio) for CME vs CIR classification
"""

import os
from typing import Tuple
import numpy as np
import pandas as pd


def compute_space_physics_v3(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute domain-specific space weather infrastructure risk variables and plasma regimes.
    """
    df_out = df.copy()

    # Ensure Timestamp sorting
    if "Timestamp" in df_out.columns:
        df_out["Timestamp"] = pd.to_datetime(df_out["Timestamp"])
        df_out = df_out.sort_values("Timestamp").reset_index(drop=True)

    # 1. Multi-Horizon Forecasting Targets (1h, 3h, 6h, 12h ahead)
    df_out["Dst_t+1h"] = df_out["Dst"].shift(-1)
    df_out["Dst_t+3h"] = df_out["Dst"].shift(-3)
    df_out["Dst_t+6h"] = df_out["Dst"].shift(-6)
    df_out["Dst_t+12h"] = df_out["Dst"].shift(-12)

    # 2. Thermospheric Neutral Density Multiplier (rho / rho_0)
    # Empirically models atmospheric drag surge on LEO satellites (Starlink, ISS)
    # Scales with ring current Joule heating (-Dst) and magnetopause solar wind compression (P_dyn)
    dst_drop = np.maximum(0.0, -df_out["Dst"])
    p_dyn = np.maximum(0.1, df_out["Dynamic_Pressure"])
    df_out["Thermospheric_Density_Multiplier"] = (
        1.0 + 0.018 * (dst_drop ** 1.05) + 0.06 * np.sqrt(p_dyn)
    )

    # 3. Geomagnetically Induced Current (GIC) Risk Coefficient (A/km)
    # GIC is proportional to geoelectric induction |dDst/dt| and electric field reconnection (E_y)
    d_dst_dt = np.abs(df_out["Dst"].diff().fillna(0.0))
    ey_dusk = np.maximum(0.0, df_out["E_y"])
    dbz_dt = np.abs(df_out["dBz_dt"]) if "dBz_dt" in df_out.columns else np.abs(df_out["IMF_Bz"].diff().fillna(0.0))

    df_out["GIC_Risk_A_per_km"] = (
        0.045 * d_dst_dt + 0.075 * ey_dusk + 0.040 * dbz_dt
    )

    # 4. Plasma Beta (beta = P_thermal / P_magnetic)
    # Standard formula: beta = 3.47e-5 * (n * T) / (B^2)
    # where n is in cm^-3, T is in K, and B is in nT.
    n_prot = np.maximum(0.1, df_out["Proton_Density"])
    temp = np.maximum(1000.0, df_out["Temperature"])
    b_mag = np.maximum(0.5, df_out["B_Strength"])

    plasma_beta = 3.47e-5 * (n_prot * temp) / (b_mag ** 2)
    df_out["Plasma_Beta"] = np.clip(plasma_beta, 0.001, 100.0)

    # 5. Solar Wind Driver Regime Classification (CME vs CIR vs Ambient Wind)
    # - Coronal Mass Ejection (CME): Low plasma beta (< 0.4), high B-field (> 10 nT), high speed
    # - Corotating Interaction Region (CIR): High plasma beta (>= 1.0), turbulent high speed
    # - Ambient Solar Wind: Moderate beta, slow speed
    regime_conditions = [
        (df_out["Plasma_Beta"] < 0.45) & (df_out["B_Strength"] > 9.0),
        (df_out["Plasma_Beta"] >= 0.90) & (df_out["Velocity"] > 480.0),
    ]
    regime_labels = ["CME / Magnetic Cloud", "CIR / Stream Interface"]
    df_out["Regime_Label"] = np.select(regime_conditions, regime_labels, default="Ambient Solar Wind")

    # Numeric code for machine learning models: 0=Ambient, 1=CIR, 2=CME
    regime_code_map = {"Ambient Solar Wind": 0, "CIR / Stream Interface": 1, "CME / Magnetic Cloud": 2}
    df_out["Regime_Code"] = df_out["Regime_Label"].map(regime_code_map)

    # Drop the terminal rows where multi-horizon shift(-12) has no ground truth
    df_clean = df_out.dropna(subset=["Dst_t+1h", "Dst_t+3h", "Dst_t+6h", "Dst_t+12h"]).copy()
    df_clean = df_clean.reset_index(drop=True)

    return df_clean


def run_processor_v3(
    input_csv: str = "real_nasa_omni_data.csv",
    output_csv: str = "real_nasa_omni_data_v3.csv",
) -> pd.DataFrame:
    """
    Load real NASA data, calculate v3 physics and multi-horizon targets, and save to CSV.
    """
    print("=" * 80)
    print("SPACE WEATHER AI PLATFORM v3.0 - FEATURE & RISK ENGINE")
    print("=" * 80)
    print(f"--> Ingesting raw telemetry from '{input_csv}'...")
    df_raw = pd.read_csv(input_csv)
    print(f"    Raw records: {len(df_raw):,} rows, {df_raw.shape[1]} columns.")

    print("--> Computing Multi-Horizon Targets (t+1h, t+3h, t+6h, t+12h)...")
    print("--> Computing Thermospheric Density Multipliers (LEO satellite drag risk)...")
    print("--> Computing Geomagnetically Induced Current (GIC) Risk Coefficients (A/km)...")
    print("--> Calculating Plasma Beta and Solar Wind Regime (CME vs CIR classification)...")
    df_v3 = compute_space_physics_v3(df_raw)

    print(f"--> Processed dataset shape: {df_v3.shape[0]:,} rows, {df_v3.shape[1]} columns.")
    print(f"--> Exporting upgraded dataset to '{output_csv}'...")
    df_v3.to_csv(output_csv, index=False)
    print("    Export completed successfully.\n")

    return df_v3


if __name__ == "__main__":
    df_result = run_processor_v3()

    print("=" * 80)
    print("INFRASTRUCTURE RISK & MULTI-HORIZON VALIDATION SUMMARY:")
    print("=" * 80)
    print(f"Time Range: {df_result['Timestamp'].min()} to {df_result['Timestamp'].max()}")

    risk_cols = [
        "Thermospheric_Density_Multiplier",
        "GIC_Risk_A_per_km",
        "Plasma_Beta",
        "Dst",
        "Dst_t+1h",
        "Dst_t+3h",
        "Dst_t+6h",
        "Dst_t+12h",
    ]
    print("\nSummary Statistics of Risk Variables & Multi-Horizon Targets:")
    print(df_result[risk_cols].describe().T[["mean", "std", "min", "50%", "max"]].to_string())

    print("\nSolar Wind Driver Regime Breakdown:")
    regime_counts = df_result["Regime_Label"].value_counts()
    for reg, cnt in regime_counts.items():
        print(f" - {reg}: {cnt:,} hours ({cnt / len(df_result) * 100:.1f}%)")

    print("\nSample Peak G5 Storm Infrastructure Telemetry (May 10-11, 2024):")
    sample_peak = df_result[
        (df_result["Timestamp"] >= "2024-05-10 21:00:00")
        & (df_result["Timestamp"] <= "2024-05-11 05:00:00")
    ][
        [
            "Timestamp",
            "Regime_Label",
            "Plasma_Beta",
            "Thermospheric_Density_Multiplier",
            "GIC_Risk_A_per_km",
            "Dst",
            "Dst_t+1h",
            "Dst_t+3h",
        ]
    ]
    print(sample_peak.to_string(index=False))
