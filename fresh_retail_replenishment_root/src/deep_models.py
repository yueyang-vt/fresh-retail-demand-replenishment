import warnings
import numpy as np
import pandas as pd
import torch

try:
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import EarlyStopping
except ImportError:
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import EarlyStopping

from pytorch_forecasting import TimeSeriesDataSet, TemporalFusionTransformer
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.metrics import QuantileLoss

from src.config import FORECAST_CONFIG, MODELS_DIR, SEED
from src.baselines import _enforce_valid_quantiles

warnings.filterwarnings("ignore", category=UserWarning)


def _prepare_tft_dataframe(panel: pd.DataFrame) -> pd.DataFrame:
    """Format panel data to match strict pytorch-forecasting dtype requirements (cast categorical columns to str and target column to float32)."""
    df = panel.sort_values(["series_id", "time_idx"]).copy()
    cat_cols = [
        "series_id",
        "store_nbr",
        "item_nbr",
        "family",
        "class",
        "cluster",
        "onpromotion",
        "day_of_week",
        "is_weekend",
        "month",
        "is_holiday_or_event",
    ]
    for col in cat_cols:
        df[col] = df[col].astype(str)

    df["time_idx"] = df["time_idx"].astype(int)
    df["day_of_month"] = df["day_of_month"].astype(float)
    df["unit_sales"] = df["unit_sales"].astype("float32")
    return df


def run_tft_quantile(
    panel: pd.DataFrame,
    quantiles: list = None,
    max_epochs: int = None,
    hidden_size: int = 16,
    attention_head_size: int = 2,
    dropout: float = 0.1,
) -> pd.DataFrame:
    """
    Core Deep Learning Model: Temporal Fusion Transformer (TFT) multi-horizon quantile forecasting.
    - Directly optimizes multi-horizon quantile distributions using QuantileLoss.
    - Generates a complete test-set forecast table using non-overlapping 7-day prediction blocks (with the trailing <7 days padded by the final window).
    """
    if quantiles is None:
        quantiles = FORECAST_CONFIG["quantiles"]
    if max_epochs is None:
        max_epochs = FORECAST_CONFIG["max_epochs"]

    pl.seed_everything(SEED, workers=True)
    df = _prepare_tft_dataframe(panel)

    encoder_len = FORECAST_CONFIG["encoder_length"]
    pred_len = FORECAST_CONFIG["prediction_length"]
    batch_size = FORECAST_CONFIG["batch_size"]

    train_max_idx = int(df.loc[df["split"] == "train", "time_idx"].max())
    val_max_idx = int(df.loc[df["split"] == "val", "time_idx"].max())
    test_min_idx = int(df.loc[df["split"] == "test", "time_idx"].min())
    test_max_idx = int(df.loc[df["split"] == "test", "time_idx"].max())

    # 1. Build train / validation / test TimeSeriesDataSet instances
    training = TimeSeriesDataSet(
        df[df["time_idx"] <= train_max_idx],
        time_idx="time_idx",
        target="unit_sales",
        group_ids=["series_id"],
        min_encoder_length=encoder_len,
        max_encoder_length=encoder_len,
        min_prediction_length=pred_len,
        max_prediction_length=pred_len,
        static_categoricals=["store_nbr", "item_nbr", "family", "class", "cluster"],
        time_varying_known_categoricals=[
            "onpromotion",
            "day_of_week",
            "is_weekend",
            "month",
            "is_holiday_or_event",
        ],
        time_varying_known_reals=["time_idx", "day_of_month"],
        time_varying_unknown_reals=["unit_sales"],
        target_normalizer=GroupNormalizer(groups=["series_id"], transformation="softplus"),
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
    )

    validation = TimeSeriesDataSet.from_dataset(
        training,
        df[df["time_idx"] <= val_max_idx],
        min_prediction_idx=train_max_idx + 1,
        stop_randomization=True,
    )

    testing = TimeSeriesDataSet.from_dataset(
        training,
        df,
        min_prediction_idx=test_min_idx,
        stop_randomization=True,
    )

    # Setting num_workers=0 is safest on Windows to avoid multiprocessing serialization deadlocks
    train_loader = training.to_dataloader(train=True, batch_size=batch_size, num_workers=0)
    val_loader = validation.to_dataloader(train=False, batch_size=batch_size * 2, num_workers=0)
    test_loader = testing.to_dataloader(train=False, batch_size=batch_size * 2, num_workers=0)

    # 2. Initialize TFT model and Trainer
    accelerator = "gpu" if torch.cuda.is_available() else "cpu"
    print(f"  TFT training device: {accelerator.upper()} | max_epochs={max_epochs} | hidden_size={hidden_size}")

    tft = TemporalFusionTransformer.from_dataset(
        training,
        learning_rate=FORECAST_CONFIG["learning_rate"],
        hidden_size=hidden_size,
        attention_head_size=attention_head_size,
        dropout=dropout,
        hidden_continuous_size=max(8, hidden_size // 2),
        output_size=len(quantiles),
        loss=QuantileLoss(quantiles=quantiles),
        reduce_on_plateau_patience=3,
    )

    early_stop = EarlyStopping(
        monitor="val_loss",
        min_delta=1e-4,
        patience=3,
        verbose=False,
        mode="min",
    )

    trainer = pl.Trainer(
        max_epochs=max_epochs,
        accelerator=accelerator,
        devices=1,
        gradient_clip_val=0.1,
        callbacks=[early_stop],
        enable_checkpointing=False,
        logger=False,
        enable_model_summary=False,
    )

    trainer.fit(tft, train_dataloaders=train_loader, val_dataloaders=val_loader)

    # Save model weights for reproducibility
    torch.save(tft.state_dict(), MODELS_DIR / "tft_quantile_state.pt")

    # 3. Generate multi-horizon quantile predictions on the test set and reshape into a daily panel matching baselines
    raw_preds = tft.predict(
        test_loader,
        mode="quantiles",
        return_index=True,
        trainer_kwargs={"accelerator": accelerator, "logger": False},
    )

    if hasattr(raw_preds, "output"):
        q_arr = raw_preds.output.detach().cpu().numpy()
        index_df = raw_preds.index.copy()
    else:
        q_arr = raw_preds[0].detach().cpu().numpy()
        index_df = raw_preds[1].copy()

    # q_arr shape: [N_windows, pred_len, n_quantiles]
    last_valid_start = test_max_idx - pred_len + 1
    records = []
    start_times = index_df["time_idx"].to_numpy(dtype=int)
    series_ids = index_df["series_id"].astype(str).to_numpy()

    for i in range(len(index_df)):
        st = start_times[i]
        # Prioritize non-overlapping 7-day blocks starting from test_min_idx (priority=0); cover any trailing <7 days using the final window (priority=1)
        if (st - test_min_idx) % pred_len == 0:
            priority = 0
        elif st == last_valid_start:
            priority = 1
        else:
            continue

        sid = series_ids[i]
        for h in range(pred_len):
            t_cur = st + h
            if test_min_idx <= t_cur <= test_max_idx:
                row = {"series_id": sid, "time_idx": t_cur, "priority": priority}
                for qi, q in enumerate(quantiles):
                    row[f"q_{q}"] = float(q_arr[i, h, qi])
                records.append(row)

    pred_long = (
        pd.DataFrame(records)
        .sort_values(["series_id", "time_idx", "priority"])
        .drop_duplicates(subset=["series_id", "time_idx"], keep="first")
        .drop(columns=["priority"])
    )

    # Merge ground-truth sales and metadata to keep output columns 100% aligned with Seasonal Naive / LightGBM
    test_meta = panel[panel["split"] == "test"][
        ["store_nbr", "item_nbr", "series_id", "family", "date", "time_idx", "unit_sales"]
    ].copy()
    test_meta["series_id"] = test_meta["series_id"].astype(str)

    pred_df = test_meta.merge(pred_long, on=["series_id", "time_idx"], how="left")
    pred_df = pred_df.rename(columns={"unit_sales": "y_true"}).drop(columns=["time_idx"])

    # Safely fill any rare missing entries with 0, then apply non-negativity and monotonicity post-processing
    for q in quantiles:
        pred_df[f"q_{q}"] = pred_df[f"q_{q}"].fillna(0.0).astype("float32")
    pred_df["y_true"] = pred_df["y_true"].astype("float32")

    return _enforce_valid_quantiles(pred_df, quantiles).reset_index(drop=True)