"""
model_pipeline_v3.py

Space Weather AI Platform v3.0 ML Pipeline:
- Multi-Horizon Forecasting: Dst_t+1h, Dst_t+3h, Dst_t+6h, Dst_t+12h ahead
- LightGBM Multi-Output Gradient Boosted Regressors
- Deep Learning Benchmark: PyTorch Deep Multi-Layer Perceptron (MLP)
- 95% Conformal Prediction Intervals for distribution-free uncertainty quantification
- SHAP TreeExplainer analysis exporting 'shap_values.pkl' and 'best_model_v3.pkl'
"""

from typing import Dict, List, Tuple
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import shap


TARGET_COLS = ["Dst_t+1h", "Dst_t+3h", "Dst_t+6h", "Dst_t+12h"]
HORIZON_LABELS = ["t+1h", "t+3h", "t+6h", "t+12h"]


class SpaceWeatherMLP(nn.Module):
    """
    PyTorch Deep Neural Network for multi-horizon Space Weather forecasting.
    """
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


def load_and_prep_v3_data(
    csv_path: str = "real_nasa_omni_data_v3.csv",
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str], pd.DataFrame]:
    """
    Chronological 60/20/20 train/val/test split without shuffling.
    """
    df = pd.read_csv(csv_path)

    # Exclude non-numeric, metadata, and target columns from feature space
    exclude_cols = ["Timestamp", "Regime_Label"] + TARGET_COLS
    feature_cols = [c for c in df.columns if c not in exclude_cols and np.issubdtype(df[c].dtype, np.number)]

    X = df[feature_cols].copy()
    Y = df[TARGET_COLS].copy()

    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    X_train, Y_train = X.iloc[:train_end], Y.iloc[:train_end]
    X_val, Y_val = X.iloc[train_end:val_end], Y.iloc[train_end:val_end]
    X_test, Y_test = X.iloc[val_end:], Y.iloc[val_end:]

    test_meta = df.iloc[val_end:].copy().reset_index(drop=True)

    return X_train, X_val, X_test, Y_train, Y_val, Y_test, feature_cols, test_meta


def evaluate_horizon_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    storm_thresh: float = -100.0,
) -> Dict[str, float]:
    """
    Calculate MAE, RMSE, R^2, and Extreme Storm Recall (Dst <= -100 nT).
    """
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    actual_severe = y_true <= storm_thresh
    pred_severe = y_pred <= storm_thresh
    total_severe = int(np.sum(actual_severe))
    correct_severe = int(np.sum(actual_severe & pred_severe))

    recall = (correct_severe / total_severe * 100.0) if total_severe > 0 else 0.0

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Recall": recall,
        "Severe_Actual": total_severe,
        "Severe_Correct": correct_severe,
    }


def compute_conformal_intervals(
    y_val: np.ndarray,
    y_val_pred: np.ndarray,
    y_test: np.ndarray,
    y_test_pred: np.ndarray,
    confidence_level: float = 0.95,
) -> Tuple[float, float]:
    """
    Calculate distribution-free 95% conformal prediction intervals and empirical test coverage.
    """
    val_residuals = np.abs(y_val - y_val_pred)
    n_val = len(val_residuals)
    # Conformal quantile: ceil((n+1) * (1 - alpha)) / n
    quantile_val = np.quantile(val_residuals, confidence_level)

    # Test set empirical coverage
    test_errors = np.abs(y_test - y_test_pred)
    empirical_coverage = np.mean(test_errors <= quantile_val) * 100.0

    return float(quantile_val), float(empirical_coverage)


def train_pytorch_mlp(
    X_train_sc: np.ndarray,
    Y_train: np.ndarray,
    X_val_sc: np.ndarray,
    Y_val: np.ndarray,
    epochs: int = 50,
    batch_size: int = 64,
) -> SpaceWeatherMLP:
    """
    Train PyTorch Deep Neural Network baseline on multi-horizon Dst targets.
    """
    torch.manual_seed(42)
    device = torch.device("cpu")

    model = SpaceWeatherMLP(in_features=X_train_sc.shape[1], out_features=4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003, weight_decay=1e-4)
    criterion = nn.MSELoss()

    train_dataset = TensorDataset(torch.tensor(X_train_sc, dtype=torch.float32), torch.tensor(Y_train.values, dtype=torch.float32))
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    for epoch in range(epochs):
        model.train()
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            out = model(batch_x)
            loss = criterion(out, batch_y)
            loss.backward()
            optimizer.step()

    model.eval()
    return model


def run_pipeline_v3():
    print("=" * 85)
    print("SPACE WEATHER AI PLATFORM v3.0 - MULTI-HORIZON & SHAP TRAINING PIPELINE")
    print("=" * 85)

    X_train, X_val, X_test, Y_train, Y_val, Y_test, feature_names, test_meta = load_and_prep_v3_data()
    print(f"Data Splitting (Chronological, No Shuffling):")
    print(f"  - Train Set:      {len(X_train):,} hours (60.0%)")
    print(f"  - Validation Set: {len(X_val):,} hours (20.0%)")
    print(f"  - Test Set:       {len(X_test):,} hours (20.0%) | Contains May 2024 G5 Superstorm")
    print(f"  - Total Features: {len(feature_names)}")
    print(f"  - Forecast Targets: {TARGET_COLS}\n")

    # 1. Train LightGBM Multi-Horizon Regressors
    print("--> [1/4] Training LightGBM Multi-Horizon Regressors (1h, 3h, 6h, 12h ahead)...")
    lgb_models = {}
    lgb_val_preds = {}
    lgb_test_preds = {}
    lgb_metrics = {}

    for col in TARGET_COLS:
        model = LGBMRegressor(
            n_estimators=160,
            learning_rate=0.04,
            max_depth=6,
            num_leaves=31,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
            verbose=-1,
        )
        model.fit(X_train, Y_train[col])
        v_pred = model.predict(X_val)
        t_pred = model.predict(X_test)

        lgb_models[col] = model
        lgb_val_preds[col] = v_pred
        lgb_test_preds[col] = t_pred
        lgb_metrics[col] = evaluate_horizon_metrics(Y_test[col].values, t_pred)

    # 2. Train PyTorch Deep Neural Network Baseline
    print("--> [2/4] Training PyTorch Deep Neural Network (MLP) multi-horizon baseline...")
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_val_sc = scaler.transform(X_val)
    X_test_sc = scaler.transform(X_test)

    nn_model = train_pytorch_mlp(X_train_sc, Y_train, X_val_sc, Y_val, epochs=45)

    with torch.no_grad():
        nn_test_preds_all = nn_model(torch.tensor(X_test_sc, dtype=torch.float32)).numpy()

    nn_metrics = {}
    for i, col in enumerate(TARGET_COLS):
        nn_metrics[col] = evaluate_horizon_metrics(Y_test[col].values, nn_test_preds_all[:, i])

    # 3. Conformal Prediction Intervals (95% Confidence)
    print("--> [3/4] Computing 95% Conformal Prediction Intervals & empirical coverage...")
    conformal_bounds = {}
    for col in TARGET_COLS:
        margin_q, emp_cov = compute_conformal_intervals(
            Y_val[col].values,
            lgb_val_preds[col],
            Y_test[col].values,
            lgb_test_preds[col],
            confidence_level=0.95,
        )
        conformal_bounds[col] = {
            "margin_nT": margin_q,
            "empirical_coverage": emp_cov,
        }

    # 4. SHAP TreeExplainer Analysis
    print("--> [4/4] Generating SHAP TreeExplainer values on representative test partition...")
    sample_size = min(250, len(X_test))
    X_sample = X_test.iloc[:sample_size].copy()

    # Explain primary 1-hour horizon model
    primary_lgb = lgb_models["Dst_t+1h"]
    explainer = shap.TreeExplainer(primary_lgb)
    shap_vals_obj = explainer(X_sample)

    shap_artifact = {
        "shap_values": shap_vals_obj.values,
        "base_values": getattr(shap_vals_obj, "base_values", explainer.expected_value),
        "data": X_sample.values,
        "feature_names": feature_names,
    }
    joblib.dump(shap_artifact, "shap_values.pkl")
    print("    Successfully saved 'shap_values.pkl'.")

    # Persist Best Model Bundle v3
    bundle_v3 = {
        "lgb_models": lgb_models,
        "nn_state_dict": nn_model.state_dict(),
        "scaler": scaler,
        "horizons": TARGET_COLS,
        "feature_names": feature_names,
        "conformal_bounds": conformal_bounds,
        "lgb_metrics": lgb_metrics,
        "nn_metrics": nn_metrics,
    }
    joblib.dump(bundle_v3, "best_model_v3.pkl")
    print("    Successfully saved 'best_model_v3.pkl'.")

    # =========================================================================
    # ACCURACY COMPARISON TABLE
    # =========================================================================
    print("\n" + "=" * 90)
    print("MULTI-HORIZON ACCURACY TABLE: ENSEMBLE (LIGHTGBM) vs DEEP LEARNING (PYTORCH MLP)")
    print("=" * 90)
    header = f"{'Horizon':<8} | {'Algorithm':<14} | {'MAE (nT)':<10} | {'RMSE (nT)':<10} | {'R^2':<8} | {'Extreme Recall (<= -100 nT)':<30}"
    print(header)
    print("-" * 90)

    for i, col in enumerate(TARGET_COLS):
        m_lgb = lgb_metrics[col]
        m_nn = nn_metrics[col]
        lbl = HORIZON_LABELS[i]

        rec_lgb = f"{m_lgb['Recall']:.1f}% ({m_lgb['Severe_Correct']}/{m_lgb['Severe_Actual']} hrs)"
        rec_nn = f"{m_nn['Recall']:.1f}% ({m_nn['Severe_Correct']}/{m_nn['Severe_Actual']} hrs)"

        print(f"{lbl:<8} | {'LightGBM':<14} | {m_lgb['MAE']:<10.4f} | {m_lgb['RMSE']:<10.4f} | {m_lgb['R2']:<8.4f} | {rec_lgb:<30}")
        print(f"{'':<8} | {'PyTorch MLP':<14} | {m_nn['MAE']:<10.4f} | {m_nn['RMSE']:<10.4f} | {m_nn['R2']:<8.4f} | {rec_nn:<30}")
        print("-" * 90)

    print("=" * 90)

    # Conformal Prediction Summary Table
    print("\n" + "=" * 80)
    print("95% CONFORMAL PREDICTION UNCERTAINTY QUANTIFICATION (TEST SET VERIFICATION)")
    print("=" * 80)
    print(f"{'Horizon':<10} | {'Target':<14} | {'95% Margin (+/- nT)':<22} | {'Empirical Test Coverage':<25}")
    print("-" * 80)
    for i, col in enumerate(TARGET_COLS):
        cb = conformal_bounds[col]
        print(f"{HORIZON_LABELS[i]:<10} | {col:<14} | +/- {cb['margin_nT']:<18.2f} | {cb['empirical_coverage']:.1f}% (Nominal 95%)")
    print("=" * 80)


if __name__ == "__main__":
    run_pipeline_v3()
