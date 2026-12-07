import numpy as np
import pandas as pd


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    """Average Pinball Loss (quantile loss) for a single quantile q."""
    diff = y_true - y_pred
    loss = np.maximum(q * diff, (q - 1.0) * diff)
    return float(np.mean(loss))


def weighted_quantile_loss(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    """Weighted Quantile Loss (wQL) for a single quantile q (commonly used in multi-series retail evaluation to eliminate scale differences)."""
    diff = y_true - y_pred
    loss = np.maximum(q * diff, (q - 1.0) * diff)
    denom = np.sum(np.abs(y_true))
    if denom <= 1e-8:
        return 0.0
    return float(2.0 * np.sum(loss) / denom)


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Symmetric Mean Absolute Percentage Error (sMAPE), safely handling zero sales for intermittent/long-tail demand."""
    denom = np.abs(y_true) + np.abs(y_pred)
    mask = denom > 1e-8
    if not np.any(mask):
        return 0.0
    return float(np.mean(2.0 * np.abs(y_true[mask] - y_pred[mask]) / denom[mask]) * 100.0)


def compute_mase(df_pred: pd.DataFrame, train_df: pd.DataFrame, season_length: int = 7) -> float:
    """Compute per-series seasonal MASE (scaled by 7-day lagged errors on the training set, suited for long-tail and intermittent sales)."""
    train_sorted = train_df.sort_values(["series_id", "date"])
    train_sorted["lag_sales"] = train_sorted.groupby("series_id")["unit_sales"].shift(season_length)
    train_sorted["abs_diff"] = (train_sorted["unit_sales"] - train_sorted["lag_sales"]).abs()

    scale_map = train_sorted.groupby("series_id")["abs_diff"].mean()

    merged = df_pred[["series_id", "y_true", "q_0.5"]].copy()
    merged["abs_err"] = (merged["y_true"] - merged["q_0.5"]).abs()
    merged["scale"] = merged["series_id"].map(scale_map)

    valid = merged[merged["scale"] > 1e-8]
    if valid.empty:
        return np.nan
    return float((valid["abs_err"] / valid["scale"]).mean())


def evaluate_quantile_predictions(
    df_pred: pd.DataFrame,
    quantiles: list,
    train_df: pd.DataFrame = None,
    model_name: str = "model",
) -> dict:
    """Evaluate the quantile prediction table uniformly and return all core metrics required for model comparison."""
    y_true = df_pred["y_true"].to_numpy(dtype=np.float64)
    y_med = df_pred["q_0.5"].to_numpy(dtype=np.float64)

    metrics = {"model": model_name}
    pinball_list = []
    wql_list = []

    for q in quantiles:
        col = f"q_{q}"
        y_q = df_pred[col].to_numpy(dtype=np.float64)
        pl = pinball_loss(y_true, y_q, q)
        wql = weighted_quantile_loss(y_true, y_q, q)
        metrics[f"wQL_{q}"] = round(wql, 4)
        pinball_list.append(pl)
        wql_list.append(wql)

    metrics["Mean_Pinball"] = round(float(np.mean(pinball_list)), 4)
    metrics["Mean_wQL"] = round(float(np.mean(wql_list)), 4)
    metrics["MAE_q0.5"] = round(float(np.mean(np.abs(y_true - y_med))), 4)
    metrics["RMSE_q0.5"] = round(float(np.sqrt(np.mean((y_true - y_med) ** 2))), 4)
    metrics["sMAPE_q0.5(%)"] = round(smape(y_true, y_med), 2)

    if train_df is not None:
        metrics["MASE_q0.5"] = round(compute_mase(df_pred, train_df, season_length=7), 4)

    return metrics