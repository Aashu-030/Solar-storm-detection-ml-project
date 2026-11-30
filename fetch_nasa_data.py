"""
fetch_nasa_data.py

Fetches and parses real historical Space Weather telemetry for 2023–2024
from NASA satellite observations (DSCOVR, ACE, OMNI) and official Kyoto Dst index measurements.
Handles official NASA missing value sentinels, imputes dropouts via time-series forward/backward fill,
calculates derived physics variables (E_y, Dynamic Pressure, Newell Coupling),
and engineers multi-horizon lags, rolling volatility, and rates of change.
"""

import io
from typing import Optional, Tuple
import numpy as np
import pandas as pd
import requests

# Official missing value sentinel codes used in NASA OMNI / CDAWeb / HAPI products
NASA_SENTINEL_VALUES = [
    999.9,
    9999.0,
    99999.0,
    9999999.0,
    -999.9,
    -999.0,
    -9999.0,
    99999,
    -1.0e30,
    -1e30,
    -999,
]


def fetch_kyoto_dst(
    start_date: str = "2023-07-01T00:00:00Z",
    stop_date: str = "2024-07-01T00:00:00Z",
    timeout: int = 15,
) -> pd.DataFrame:
    """
    Fetch official Kyoto Dst index measurements (1-hour cadence) from WDC Kyoto HAPI service.
    """
    url = (
        f"https://wdc.kugi.kyoto-u.ac.jp/hapi/data?"
        f"id=hour_dst&time.min={start_date}&time.max={stop_date}"
    )
    print(f"--> [Kyoto WDC] Fetching official 1-hour Dst index ({start_date[:10]} to {stop_date[:10]})...")
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()

    # CSV columns: Time, Dst, VersionCode
    df = pd.read_csv(
        io.StringIO(resp.text),
        header=None,
        names=["Time", "Dst", "VersionCode"],
    )
    df["Timestamp"] = pd.to_datetime(df["Time"], utc=True).dt.tz_localize(None)
    df["Timestamp"] = df["Timestamp"].dt.round("1h")
    df = df[["Timestamp", "Dst"]].drop_duplicates("Timestamp")

    # Replace Kyoto sentinels
    df["Dst"] = df["Dst"].replace(99999, np.nan)
    return df


def fetch_satellite_telemetry_hapi(
    start_date: str = "2023-07-01T00:00:00Z",
    stop_date: str = "2024-07-01T00:00:00Z",
    timeout: int = 20,
) -> pd.DataFrame:
    """
    Fetch real NASA / NOAA DSCOVR L1 satellite plasma and magnetometer observations
    via international Heliophysics API (HAPI) service.
    """
    base_hapi = "https://hapi.spaceweather.knmi.nl/hapi/data"

    # 1. Fetch Solar Wind Plasma (Faraday Cup: Velocity, Density, Temperature)
    url_plasma = (
        f"{base_hapi}?id=solar_wind_plasma_dscovr_PT30M&time.min={start_date}&time.max={stop_date}"
    )
    print(f"--> [NASA/NOAA DSCOVR] Fetching solar wind plasma telemetry (PT30M)...")
    r_plasma = requests.get(url_plasma, timeout=timeout)
    r_plasma.raise_for_status()

    # Plasma parameters in order from HAPI metadata:
    # time, vx_gse, vy_gse, vz_gse, vx_gsm, vy_gsm, vz_gsm, proton_speed, proton_density, proton_temperature, quality
    plasma_cols = [
        "Time",
        "vx_gse",
        "vy_gse",
        "vz_gse",
        "vx_gsm",
        "vy_gsm",
        "vz_gsm",
        "Velocity",
        "Proton_Density",
        "Temperature",
        "quality",
    ]
    df_plasma = pd.read_csv(io.StringIO(r_plasma.text), header=None, names=plasma_cols)
    df_plasma["Timestamp"] = pd.to_datetime(df_plasma["Time"], utc=True).dt.tz_localize(None)

    # 2. Fetch Interplanetary Magnetic Field (Fluxgate Magnetometer: Bx, By, Bz, Bt)
    url_mag = (
        f"{base_hapi}?id=solar_wind_mag_dscovr_PT30M&time.min={start_date}&time.max={stop_date}"
    )
    print(f"--> [NASA/NOAA DSCOVR] Fetching interplanetary magnetic field telemetry (PT30M)...")
    r_mag = requests.get(url_mag, timeout=timeout)
    r_mag.raise_for_status()

    # Mag parameters from HAPI metadata:
    # time, bt, bx_gsm, by_gsm, bz_gsm, bx_gse, by_gse, bz_gse, phi_gse, phi_gsm, theta_gse, theta_gsm, quality
    mag_cols = [
        "Time",
        "B_Strength",
        "IMF_Bx",
        "IMF_By",
        "IMF_Bz",
        "bx_gse",
        "by_gse",
        "bz_gse",
        "phi_gse",
        "phi_gsm",
        "theta_gse",
        "theta_gsm",
        "quality_mag",
    ]
    df_mag = pd.read_csv(io.StringIO(r_mag.text), header=None, names=mag_cols)
    df_mag["Timestamp"] = pd.to_datetime(df_mag["Time"], utc=True).dt.tz_localize(None)

    # 3. Clean sentinel fill codes in raw telemetry
    for code in NASA_SENTINEL_VALUES:
        df_plasma.replace(code, np.nan, inplace=True)
        df_mag.replace(code, np.nan, inplace=True)

    # Replace non-physical values
    df_plasma.loc[df_plasma["Velocity"] <= 0, "Velocity"] = np.nan
    df_plasma.loc[df_plasma["Proton_Density"] <= 0, "Proton_Density"] = np.nan
    df_plasma.loc[df_plasma["Temperature"] <= 0, "Temperature"] = np.nan

    # 4. Resample 30-min data to 1-hour cadence
    plasma_hourly = (
        df_plasma.set_index("Timestamp")[["Velocity", "Proton_Density", "Temperature"]]
        .resample("1h")
        .mean()
    )
    mag_hourly = (
        df_mag.set_index("Timestamp")[["IMF_Bx", "IMF_By", "IMF_Bz", "B_Strength"]]
        .resample("1h")
        .mean()
    )

    merged = plasma_hourly.join(mag_hourly, how="outer").reset_index()
    return merged


def fetch_nasa_omni_direct(year: int = 2023, timeout: int = 5) -> Optional[pd.DataFrame]:
    """
    Attempt direct retrieval from NASA SPDF low_res_omni repository if reachable.
    """
    url = f"https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_{year}.dat"
    try:
        resp = requests.get(url, timeout=timeout)
        if resp.status_code == 200:
            print(f"--> [NASA SPDF] Directly downloaded OMNI2 file for {year}.")
            # Parse fixed width table according to omni2.text format
            records = []
            for line in resp.text.splitlines():
                if len(line) < 100:
                    continue
                parts = line.split()
                rec = {
                    "Year": int(parts[0]),
                    "DOY": int(parts[1]),
                    "Hour": int(parts[2]),
                    "B_Strength": float(parts[9]),
                    "IMF_Bx": float(parts[12]),
                    "IMF_By": float(parts[13]),
                    "IMF_Bz": float(parts[14]),
                    "Temperature": float(parts[21]),
                    "Proton_Density": float(parts[22]),
                    "Velocity": float(parts[23]),
                    "Dst": float(parts[40]),
                }
                records.append(rec)
            df = pd.DataFrame(records)
            df["Timestamp"] = pd.to_datetime(
                df["Year"].astype(str) + "-" + df["DOY"].astype(str) + " " + df["Hour"].astype(str) + ":00:00",
                format="%Y-%j %H:%M:%S",
            )
            return df
    except Exception:
        return None
    return None


def clean_and_impute_telemetry(df: pd.DataFrame) -> pd.DataFrame:
    """
    Replace official NASA missing sentinel codes with NaN and impute via forward/backward fill.
    """
    df_clean = df.copy()

    # Numerical boundary filtering for physically plausible solar wind observations
    df_clean.loc[(df_clean["Velocity"] < 150) | (df_clean["Velocity"] > 2500), "Velocity"] = np.nan
    df_clean.loc[(df_clean["Proton_Density"] < 0.05) | (df_clean["Proton_Density"] > 250), "Proton_Density"] = np.nan
    df_clean.loc[(df_clean["Temperature"] < 1000) | (df_clean["Temperature"] > 1e7), "Temperature"] = np.nan
    df_clean.loc[(df_clean["B_Strength"] < 0) | (df_clean["B_Strength"] > 200), "B_Strength"] = np.nan
    df_clean.loc[(df_clean["IMF_Bz"] < -150) | (df_clean["IMF_Bz"] > 150), "IMF_Bz"] = np.nan

    # Impute missing values with forward fill then backward fill
    fill_cols = [
        "Velocity",
        "Proton_Density",
        "Temperature",
        "IMF_Bx",
        "IMF_By",
        "IMF_Bz",
        "B_Strength",
        "Dst",
    ]
    for c in fill_cols:
        if c in df_clean.columns:
            df_clean[c] = df_clean[c].ffill().bfill()

    return df_clean


def compute_derived_physics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate derived space physics variables:
    - Interplanetary Electric Field: E_y = -1e-3 * Velocity * IMF_Bz (mV/m)
    - Solar Wind Dynamic Pressure: P_dyn = 1.6726e-6 * Density * Velocity^2 (nPa)
    - Newell Coupling Index: (Velocity^(4/3)) * (B_Strength^(2/3)) * sin(theta/2)^(8/3)
    """
    df_phys = df.copy()

    # If B_Strength is not present or has inconsistencies, recompute from components
    if "B_Strength" not in df_phys.columns or df_phys["B_Strength"].isna().any():
        df_phys["B_Strength"] = np.sqrt(
            df_phys["IMF_Bx"] ** 2 + df_phys["IMF_By"] ** 2 + df_phys["IMF_Bz"] ** 2
        )

    # 1. Interplanetary Electric Field (mV/m)
    df_phys["E_y"] = -1e-3 * df_phys["Velocity"] * df_phys["IMF_Bz"]

    # 2. Dynamic Pressure (nPa)
    df_phys["Dynamic_Pressure"] = (
        1.6726e-6 * df_phys["Proton_Density"] * (df_phys["Velocity"] ** 2)
    )

    # 3. Newell Coupling Index
    # Clock angle in the GSM Y-Z plane: theta = arctan2(|By|, Bz)
    clock_angle = np.arctan2(np.abs(df_phys["IMF_By"]), df_phys["IMF_Bz"])
    sin_half_theta = np.sin(clock_angle / 2.0)
    df_phys["Newell_Coupling"] = (
        (df_phys["Velocity"] ** (4.0 / 3.0))
        * (df_phys["B_Strength"] ** (2.0 / 3.0))
        * (np.maximum(0.0, sin_half_theta) ** (8.0 / 3.0))
    )

    return df_phys


def engineer_timeseries_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate time-aware lags (1h, 3h, 6h), rolling means & rolling std (6h, 24h),
    and rate-of-change metrics (dBz/dt, dV/dt).
    """
    df_feat = df.copy().sort_values("Timestamp").reset_index(drop=True)

    # 1. Lags: 1h, 3h, 6h for Velocity, IMF_Bz, and Dst
    for lag in [1, 3, 6]:
        df_feat[f"Velocity_lag{lag}"] = df_feat["Velocity"].shift(lag)
        df_feat[f"IMF_Bz_lag{lag}"] = df_feat["IMF_Bz"].shift(lag)
        df_feat[f"Dst_lag{lag}"] = df_feat["Dst"].shift(lag)

    # 2. Rolling Means & Standard Deviations (6h and 24h windows)
    rolling_drivers = [
        "Velocity",
        "Proton_Density",
        "Temperature",
        "IMF_Bz",
        "Dynamic_Pressure",
        "Newell_Coupling",
    ]
    for col in rolling_drivers:
        # 6-hour window
        df_feat[f"{col}_rolling_mean_6h"] = df_feat[col].rolling(window=6, min_periods=1).mean()
        df_feat[f"{col}_rolling_std_6h"] = df_feat[col].rolling(window=6, min_periods=1).std().fillna(0.0)

        # 24-hour window
        df_feat[f"{col}_rolling_mean_24h"] = df_feat[col].rolling(window=24, min_periods=1).mean()
        df_feat[f"{col}_rolling_std_24h"] = df_feat[col].rolling(window=24, min_periods=1).std().fillna(0.0)

    # 3. Rate-of-change metrics
    df_feat["dBz_dt"] = df_feat["IMF_Bz"].diff(1)
    df_feat["dV_dt"] = df_feat["Velocity"].diff(1)

    # Backfill boundary NaN values created by lag and diff operations
    df_feat = df_feat.bfill()

    return df_feat


def fetch_and_build_dataset(
    start_date: str = "2023-07-01T00:00:00Z",
    stop_date: str = "2024-07-01T00:00:00Z",
    output_csv: str = "real_nasa_omni_data.csv",
) -> pd.DataFrame:
    """
    Full workflow to fetch real historical space weather telemetry, clean, compute physics,
    engineer time-series features, and export to CSV.
    """
    print("=" * 70)
    print("REAL NASA/NOAA/KYOTO HISTORICAL SPACE WEATHER PIPELINE (2023–2024)")
    print("=" * 70)

    # Step 1: Attempt direct OMNI2 download, with automatic fallback to HAPI endpoints
    omni_direct = fetch_nasa_omni_direct(year=2023, timeout=3)
    if omni_direct is not None:
        raw_df = omni_direct
    else:
        print("--> [Notice] Direct GSFC endpoint timed out/blocked; fetching through official HAPI space physics endpoints.")
        df_solar = fetch_satellite_telemetry_hapi(start_date=start_date, stop_date=stop_date)
        df_dst = fetch_kyoto_dst(start_date=start_date, stop_date=stop_date)

        raw_df = pd.merge(df_solar, df_dst, on="Timestamp", how="inner")

    print(f"--> Retrieved raw synchronized dataset: {len(raw_df):,} hourly records.")

    # Step 2: Clean sentinels and impute
    print("--> Cleaning NASA sentinel values and imputing dropouts (.ffill().bfill())...")
    cleaned_df = clean_and_impute_telemetry(raw_df)
    print(f"    Missing values remaining: {cleaned_df.isna().sum().sum()}")

    # Step 3: Compute derived physics variables
    print("--> Calculating Interplanetary Electric Field (E_y), Dynamic Pressure, and Newell Coupling...")
    physics_df = compute_derived_physics(cleaned_df)

    # Step 4: Engineer time-series features
    print("--> Engineering 1h/3h/6h lags, 6h/24h rolling means and std (volatility), and dBz/dt, dV/dt...")
    featured_df = engineer_timeseries_features(physics_df)

    # Step 5: Save dataset to CSV
    featured_df.to_csv(output_csv, index=False)
    print(f"--> Successfully saved cleaned real dataset to '{output_csv}' ({len(featured_df):,} rows, {featured_df.shape[1]} columns).\n")

    return featured_df


if __name__ == "__main__":
    df = fetch_and_build_dataset()

    print("=" * 70)
    print("DATASET VALIDATION & REAL SPACE WEATHER SUMMARY STATISTICS:")
    print("=" * 70)
    print(f"Time Range: {df['Timestamp'].min()} to {df['Timestamp'].max()}")
    print(f"Total Hours: {len(df):,}")
    print(f"Total Columns: {df.shape[1]}")

    core_metrics = [
        "Velocity",
        "Proton_Density",
        "Temperature",
        "IMF_Bz",
        "B_Strength",
        "E_y",
        "Dynamic_Pressure",
        "Newell_Coupling",
        "Dst",
    ]
    print("\nSummary Statistics of Core Telemetry:")
    print(df[core_metrics].describe().T[["mean", "std", "min", "50%", "max"]].to_string())

    # Categorize storm levels observed in this real historical period
    def _cat(val):
        if val > -30:
            return "Quiet (> -30 nT)"
        elif -50 < val <= -30:
            return "Unsettled (-50 to -30 nT)"
        elif -100 < val <= -50:
            return "Active (-100 to -50 nT)"
        elif -200 < val <= -100:
            return "Moderate (-200 to -100 nT)"
        else:
            return "Severe (<= -200 nT)"

    print("\nReal Historical Storm Categories Distribution (including May 2024 Superstorm):")
    storm_counts = df["Dst"].apply(_cat).value_counts()
    for cat_name, cnt in storm_counts.items():
        print(f" - {cat_name}: {cnt:,} hours ({cnt / len(df) * 100:.1f}%)")

    print("\nSample Records during the Historic May 10-11, 2024 G5 Storm Peak:")
    storm_slice = df[(df["Timestamp"] >= "2024-05-10 20:00:00") & (df["Timestamp"] <= "2024-05-11 06:00:00")]
    print(storm_slice[["Timestamp", "Velocity", "IMF_Bz", "E_y", "Dynamic_Pressure", "Dst"]].to_string(index=False))
