import numpy as np
import pandas as pd
import lightgbm as lgb
from src.config import FORECAST_CONFIG, SEED


def _enforce_valid_quantiles(df_pred: pd.DataFrame, quantiles: list) -> pd.DataFrame:
    """Post-processing: clip predicted sales to non-negative values and enforce monotonic quantiles (prevent quantile crossing)."""
    q_cols = [f"q_{q}" for q in quantiles]
    vals = np.clip(df_pred[q_cols].to_numpy(dtype=np.float32), a_min=0.0, a_max=None)
    vals = np.sort(vals, axis=1)
    df_pred[q_cols] = vals
    return df_pred


def run_seasonal_naive(panel: pd.DataFrame, quantiles: list = None) -> pd.DataFrame:
    """Baseline 1: Seasonal Naive empirical quantile method (computes empirical quantiles from the same day of week over the past 8 weeks)."""
    if quantiles is None:
        quantiles = FORECAST_CONFIG["quantiles"]

    df = panel.sort_values(["series_id", "date"]).copy()
    lag_cols = []
    for k in range(1, 9):
        col_name = f"lag_{7 * k}"
        df[col_name] = df.groupby("series_id")["unit_sales"].shift(7 * k)
        lag_cols.append(col_name)

    test_df = df[df["split"] == "test"].copy()
    lag_matrix = test_df[lag_cols].to_numpy(dtype=np.float32)

    all_nan = np.isnan(lag_matrix).all(axis=1)
    lag_matrix[all_nan, :] = 0.0

    pred_df = test_df[["store_nbr", "item_nbr", "series_id", "family", "date"]].copy()
    pred_df["y_true"] = test_df["unit_sales"].astype("float32").values

    for q in quantiles:
        pred_df[f"q_{q}"] = np.nanquantile(lag_matrix, q, axis=1).astype("float32")

    return _enforce_valid_quantiles(pred_df, quantiles).reset_index(drop=True)


def _add_lgbm_features(panel: pd.DataFrame) -> tuple[pd.DataFrame, list, list]:
    """Construct leakage-free tabular time-series features (all lags >= 7 days)."""
    df = panel.sort_values(["series_id", "date"]).copy()
    grp = df.groupby("series_id")["unit_sales"]

    for lag in [7, 14, 21, 28]:
        df[f"lag_{lag}"] = grp.shift(lag)

    df["roll_mean_7"] = grp.transform(lambda s: s.shift(7).rolling(7, min_periods=1).mean())
    df["roll_std_7"] = grp.transform(lambda s: s.shift(7).rolling(7, min_periods=1).std()).fillna(0.0)
    df["roll_mean_28"] = grp.transform(lambda s: s.shift(7).rolling(28, min_periods=1).mean())
    df["roll_zero_rate_28"] = grp.transform(lambda s: (s.shift(7) == 0).rolling(28, min_periods=1).mean())

    cat_cols = ["store_nbr", "item_nbr", "family", "class", "cluster"]
    for c in cat_cols:
        df[c] = df[c].astype("category")

    feature_cols = cat_cols + [
        "onpromotion",
        "day_of_week",
        "is_weekend",
        "day_of_month",
        "month",
        "is_holiday_or_event",
        "lag_7",
        "lag_14",
        "lag_21",
        "lag_28",
        "roll_mean_7",
        "roll_std_7",
        "roll_mean_28",
        "roll_zero_rate_28",
    ]
    return df, feature_cols, cat_cols


def run_lgbm_quantile(panel: pd.DataFrame, quantiles: list = None) -> pd.DataFrame:
    """Baseline 2: LightGBM multi-quantile regression."""
    if quantiles is None:
        quantiles = FORECAST_CONFIG["quantiles"]

    df, feature_cols, cat_cols = _add_lgbm_features(panel)

    train_df = df[df["split"] == "train"].dropna(subset=["lag_28"])
    val_df = df[df["split"] == "val"]
    test_df = df[df["split"] == "test"]

    X_train, y_train = train_df[feature_cols], train_df["unit_sales"].to_numpy(dtype=np.float32)
    X_val, y_val = val_df[feature_cols], val_df["unit_sales"].to_numpy(dtype=np.float32)
    X_test = test_df[feature_cols]

    pred_df = test_df[["store_nbr", "item_nbr", "series_id", "family", "date"]].copy()
    pred_df["y_true"] = test_df["unit_sales"].astype("float32").values

    for q in quantiles:
        print(f"  Training LightGBM quantile model for q={q} ...")
        model = lgb.LGBMRegressor(
            objective="quantile",
            alpha=q,
            n_estimators=800,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=SEED,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            categorical_feature=cat_cols,
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )
        pred_df[f"q_{q}"] = model.predict(X_test).astype("float32")

    return _enforce_valid_quantiles(pred_df, quantiles).reset_index(drop=True)