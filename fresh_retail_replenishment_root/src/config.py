from pathlib import Path

# 1. Automatic project path resolution (anchored at fresh_retail_replenishment_root)
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

OUTPUT_DIR = ROOT_DIR / "outputs"
MODELS_DIR = OUTPUT_DIR / "models"
PREDICTIONS_DIR = OUTPUT_DIR / "predictions"
RESULTS_DIR = OUTPUT_DIR / "results"

for _d in [PROCESSED_DATA_DIR, MODELS_DIR, PREDICTIONS_DIR, RESULTS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# 2. Global random seed
SEED = 42

# 3. Sample subset and time window configuration (scalable: set target_stores=None to auto-select top_n_stores by activity)
DATA_CONFIG = {
    "only_perishable": True,            # Retain only perishable items (perishable == 1 in items.csv)
    "target_stores": None,              # Specify a list e.g. [1, 2, 3, 4]; if None, auto-select top_n_stores most active stores
    "top_n_stores": 4,                  # Recommended starting baseline: 4-6 stores
    "target_families": None,            # Specify a list e.g. ["DAIRY", "BREAD/BAKERY", "PRODUCE"]; None includes all perishable families
    "max_skus": 80,                     # Upper limit on selected perishable SKUs (recommended 60-120, scalable)
    "min_nonzero_ratio": 0.15,          # Minimum non-zero sales day ratio threshold to filter out ultra-sparse SKUs
    "start_date": "2015-01-01",         # Panel start date (can be set back to "2013-01-01" for full history)
    "end_date": "2017-08-15",           # Final date in the Favorita training dataset
    "val_days": 30,                     # Validation window length (days)
    "test_days": 30,                    # Test window length (days, used for forecast evaluation and replenishment simulation)
    # Core covariate switches
    "use_promotion": True,
    "use_holidays": True,
    "use_calendar": True,
    # Optional extended covariate switches (disabled by default for baseline pipeline)
    "use_transactions_lag": False,
    "use_oil": False,
}

# 4. Forecasting model and quantile configuration
FORECAST_CONFIG = {
    "quantiles": [0.1, 0.3, 0.5, 0.7, 0.9],
    "encoder_length": 28,               # Historical lookback window (days)
    "prediction_length": 7,             # Multi-horizon forecast step length (days)
    "batch_size": 128,
    "max_epochs": 15,
    "learning_rate": 1e-3,
}

# 5. Category-level empirical shelf-life and spoilage rate assumptions (exogenous parameters, adjustable for sensitivity analysis)
# Units: shelf_life_days (days), daily_spoilage_rate (daily natural spoilage rate)
PERISHABLE_ASSUMPTIONS = {
    "default": {"shelf_life_days": 3, "daily_spoilage_rate": 0.05, "unit_cost": 1.0, "unit_price": 1.6, "stockout_penalty": 0.4, "salvage_value": 0.1},
    "DAIRY": {"shelf_life_days": 5, "daily_spoilage_rate": 0.03, "unit_cost": 1.0, "unit_price": 1.5, "stockout_penalty": 0.35, "salvage_value": 0.1},
    "BREAD/BAKERY": {"shelf_life_days": 2, "daily_spoilage_rate": 0.08, "unit_cost": 1.0, "unit_price": 1.7, "stockout_penalty": 0.45, "salvage_value": 0.05},
    "PRODUCE": {"shelf_life_days": 3, "daily_spoilage_rate": 0.07, "unit_cost": 1.0, "unit_price": 1.8, "stockout_penalty": 0.5, "salvage_value": 0.1},
    "MEATS": {"shelf_life_days": 2, "daily_spoilage_rate": 0.09, "unit_cost": 1.0, "unit_price": 2.0, "stockout_penalty": 0.5, "salvage_value": 0.1},
    "EGGS": {"shelf_life_days": 7, "daily_spoilage_rate": 0.02, "unit_cost": 1.0, "unit_price": 1.4, "stockout_penalty": 0.3, "salvage_value": 0.15},
    "SEAFOOD": {"shelf_life_days": 2, "daily_spoilage_rate": 0.10, "unit_cost": 1.0, "unit_price": 2.1, "stockout_penalty": 0.55, "salvage_value": 0.05},
}

# 6. Bounded sensitivity analysis grid (forecast error / demand shift x spoilage rate multiplier)
SENSITIVITY_CONFIG = {
    "demand_scale_factors": [0.85, 0.95, 1.00, 1.05, 1.15],   # Simulate forecast bias / demand shift factors
    "spoilage_scale_factors": [0.5, 1.0, 1.5, 2.0],           # Simulate spoilage rate assumption multipliers
}