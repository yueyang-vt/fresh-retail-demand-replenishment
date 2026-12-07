import pandas as pd
from src.config import PROCESSED_DATA_DIR, PREDICTIONS_DIR, RESULTS_DIR, FORECAST_CONFIG
from src.baselines import run_seasonal_naive, run_lgbm_quantile
from src.deep_models import run_tft_quantile
from src.metrics import evaluate_quantile_predictions

# Debug switch: set to False to quickly validate baselines only; keep True for full model run
RUN_TFT = True


def load_panel() -> pd.DataFrame:
    parquet_path = PROCESSED_DATA_DIR / "panel_dataset.parquet"
    csv_path = PROCESSED_DATA_DIR / "panel_dataset.csv"
    if parquet_path.exists():
        df = pd.read_parquet(parquet_path)
    elif csv_path.exists():
        df = pd.read_csv(csv_path, parse_dates=["date"])
    else:
        raise FileNotFoundError("Cleaned panel dataset not found. Please run main_1_prepare.py first!")
    df["date"] = pd.to_datetime(df["date"])
    return df


def main():
    panel = load_panel()
    quantiles = FORECAST_CONFIG["quantiles"]

    print("================ Pre-Training Dataset Split Verification ================")
    print(panel.groupby("split")["date"].agg(["min", "max", "count"]))
    print(f"Target quantiles: {quantiles}\n")

    train_df = panel[panel["split"] == "train"]
    results = []

    # 1. Baseline Model 1: Seasonal Naive
    print("[1/3] Running baseline model: Seasonal Naive ...")
    pred_sn = run_seasonal_naive(panel, quantiles=quantiles)
    pred_sn.to_parquet(PREDICTIONS_DIR / "pred_seasonal_naive.parquet", index=False)
    results.append(evaluate_quantile_predictions(pred_sn, quantiles, train_df=train_df, model_name="Seasonal_Naive"))

    # 2. Baseline Model 2: LightGBM Quantile
    print("\n[2/3] Running baseline model: LightGBM Quantile ...")
    pred_lgb = run_lgbm_quantile(panel, quantiles=quantiles)
    pred_lgb.to_parquet(PREDICTIONS_DIR / "pred_lgbm_quantile.parquet", index=False)
    results.append(evaluate_quantile_predictions(pred_lgb, quantiles, train_df=train_df, model_name="LightGBM_Quantile"))

    # 3. Core Deep Learning Model: TFT Quantile
    if RUN_TFT:
        print("\n[3/3] Running deep quantile model: TFT Quantile ...")
        pred_tft = run_tft_quantile(panel, quantiles=quantiles)
        pred_tft.to_parquet(PREDICTIONS_DIR / "pred_tft_quantile.parquet", index=False)
        results.append(evaluate_quantile_predictions(pred_tft, quantiles, train_df=train_df, model_name="TFT_Quantile"))

    # Aggregate and save evaluation metrics across all models
    metrics_df = pd.DataFrame(results)
    out_csv = RESULTS_DIR / "forecast_metrics_all.csv"
    metrics_df.to_csv(out_csv, index=False)

    print("\n================ Test-Set Multi-Model Quantile Forecast Evaluation ================")
    print(metrics_df.to_string(index=False))
    print(f"\nPredictions saved to: {PREDICTIONS_DIR}")
    print(f"Evaluation summary saved to: {out_csv}")


if __name__ == "__main__":
    main()