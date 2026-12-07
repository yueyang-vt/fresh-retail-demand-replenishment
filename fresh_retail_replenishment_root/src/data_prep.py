import pandas as pd
import numpy as np
from src.config import RAW_DATA_DIR, PROCESSED_DATA_DIR, DATA_CONFIG


def select_stores_and_items():
    """Step 1: Read lightweight metadata tables to determine target store list and all perishable SKUs."""
    items = pd.read_csv(RAW_DATA_DIR / "items.csv")
    stores = pd.read_csv(RAW_DATA_DIR / "stores.csv")

    # 1. Filter perishable items (optionally filter by specified product families)
    if DATA_CONFIG["only_perishable"]:
        items = items[items["perishable"] == 1].copy()
    if DATA_CONFIG["target_families"] is not None:
        items = items[items["family"].isin(DATA_CONFIG["target_families"])].copy()

    perishable_item_ids = set(items["item_nbr"].unique())

    # 2. Filter stores: if not manually specified in config, select top_n_stores most active stores by total transactions in transactions.csv
    if DATA_CONFIG["target_stores"] is not None:
        selected_stores = list(DATA_CONFIG["target_stores"])
    else:
        tx = pd.read_csv(RAW_DATA_DIR / "transactions.csv")
        tx = tx[(tx["date"] >= DATA_CONFIG["start_date"]) & (tx["date"] <= DATA_CONFIG["end_date"])]
        top_stores = (
            tx.groupby("store_nbr")["transactions"]
            .sum()
            .sort_values(ascending=False)
            .head(DATA_CONFIG["top_n_stores"])
            .index.tolist()
        )
        selected_stores = top_stores

    stores_sub = stores[stores["store_nbr"].isin(selected_stores)].copy()
    return selected_stores, perishable_item_ids, items, stores_sub


def load_filtered_sales(selected_stores, perishable_item_ids, chunksize=1_000_000):
    """Step 2: Stream 4.8GB train.csv in chunks, retaining only target dates, stores, and perishable SKUs."""
    usecols = ["date", "store_nbr", "item_nbr", "unit_sales", "onpromotion"]
    dtypes = {
        "store_nbr": "int16",
        "item_nbr": "int32",
        "unit_sales": "float32",
    }

    start_date = DATA_CONFIG["start_date"]
    end_date = DATA_CONFIG["end_date"]
    store_set = set(selected_stores)

    chunks = []
    reader = pd.read_csv(
        RAW_DATA_DIR / "train.csv",
        usecols=usecols,
        dtype=dtypes,
        chunksize=chunksize,
        low_memory=False,
    )

    for i, chunk in enumerate(reader, start=1):
        # Strictly filter by date range, target stores, and perishable items
        mask = (
            (chunk["date"] >= start_date)
            & (chunk["date"] <= end_date)
            & (chunk["store_nbr"].isin(store_set))
            & (chunk["item_nbr"].isin(perishable_item_ids))
        )
        filtered = chunk.loc[mask].copy()
        if not filtered.empty:
            chunks.append(filtered)
        if i % 25 == 0:
            print(f"  Scanned {i * chunksize:,} raw records...")

    if not chunks:
        raise ValueError("No sales records remain after filtering. Please check the date, store, or family settings in config.py!")

    sales = pd.concat(chunks, ignore_index=True)

    # Clean negative return quantities (clip to 0) and missing promotion flags (convert uniformly to 0/1 integers)
    sales["unit_sales"] = sales["unit_sales"].clip(lower=0.0).astype("float32")
    promo_map = {True: 1, False: 0, "True": 1, "False": 0, 1: 1, 0: 0, 1.0: 1, 0.0: 0}
    sales["onpromotion"] = sales["onpromotion"].map(promo_map).fillna(0).astype("int8")
    sales["date"] = pd.to_datetime(sales["date"])
    return sales


def build_balanced_panel(sales, items, stores_sub):
    """Step 3: Filter high-frequency active SKUs and construct a complete Store x SKU x Date balanced panel."""
    all_dates = pd.date_range(DATA_CONFIG["start_date"], DATA_CONFIG["end_date"], freq="D")
    total_days = len(all_dates)
    n_stores = sales["store_nbr"].nunique()

    # Compute non-zero sales day ratio and total sales for each SKU across selected stores
    sku_stats = (
        sales.groupby("item_nbr")
        .agg(
            nonzero_records=("unit_sales", lambda s: (s > 0).sum()),
            total_sales=("unit_sales", "sum"),
        )
        .reset_index()
    )
    sku_stats["nonzero_ratio"] = sku_stats["nonzero_records"] / (total_days * n_stores)

    # Filter out ultra-sparse low-demand SKUs and select top max_skus by total sales
    valid_skus = (
        sku_stats[sku_stats["nonzero_ratio"] >= DATA_CONFIG["min_nonzero_ratio"]]
        .sort_values("total_sales", ascending=False)
        .head(DATA_CONFIG["max_skus"])["item_nbr"]
        .tolist()
    )
    if not valid_skus:
        raise ValueError("No SKUs meet the min_nonzero_ratio threshold. Please lower the threshold appropriately.")

    sales = sales[sales["item_nbr"].isin(valid_skus)].copy()

    # Build full Cartesian product index: Store x Selected SKU x Continuous Dates (filling 0 sales for days with no transactions)
    idx = pd.MultiIndex.from_product(
        [sorted(sales["store_nbr"].unique()), sorted(valid_skus), all_dates],
        names=["store_nbr", "item_nbr", "date"],
    )
    panel = (
        sales.set_index(["store_nbr", "item_nbr", "date"])
        .reindex(idx)
        .reset_index()
    )
    panel["unit_sales"] = panel["unit_sales"].fillna(0.0).astype("float32")
    panel["onpromotion"] = panel["onpromotion"].fillna(0).astype("int8")

    # Merge static item and store attributes
    panel = panel.merge(items[["item_nbr", "family", "class", "perishable"]], on="item_nbr", how="left")
    panel = panel.merge(stores_sub[["store_nbr", "city", "state", "type", "cluster"]], on="store_nbr", how="left")
    return panel


def add_covariates_and_splits(panel):
    """Step 4: Merge core covariates (calendar, holidays/events), optional covariates, and perform strict chronological split."""
    # 1. Calendar features and continuous time index (TFT/DeepAR require integer time_idx and unique series_id)
    if DATA_CONFIG["use_calendar"]:
        panel["day_of_week"] = panel["date"].dt.dayofweek.astype("int8")
        panel["is_weekend"] = (panel["day_of_week"] >= 5).astype("int8")
        panel["day_of_month"] = panel["date"].dt.day.astype("int8")
        panel["month"] = panel["date"].dt.month.astype("int8")

    panel["time_idx"] = (panel["date"] - panel["date"].min()).dt.days.astype("int32")
    panel["series_id"] = panel["store_nbr"].astype(str) + "_" + panel["item_nbr"].astype(str)

    # 2. Holiday and event features (exclude transferred original dates and match precisely by National/Regional/Local scope)
    if DATA_CONFIG["use_holidays"]:
        hol = pd.read_csv(RAW_DATA_DIR / "holidays_events.csv")
        hol["date"] = pd.to_datetime(hol["date"])
        hol = hol[(~hol["transferred"]) & (hol["type"] != "Work Day")].copy()

        nat_dates = set(hol[hol["locale"] == "National"]["date"])
        reg_pairs = set(zip(hol[hol["locale"] == "Regional"]["date"], hol[hol["locale"] == "Regional"]["locale_name"]))
        loc_pairs = set(zip(hol[hol["locale"] == "Local"]["date"], hol[hol["locale"] == "Local"]["locale_name"]))

        is_nat = panel["date"].isin(nat_dates)
        is_reg = [((d, s) in reg_pairs) for d, s in zip(panel["date"], panel["state"])]
        is_loc = [((d, c) in loc_pairs) for d, c in zip(panel["date"], panel["city"])]
        panel["is_holiday_or_event"] = (is_nat | pd.Series(is_reg, index=panel.index) | pd.Series(is_loc, index=panel.index)).astype("int8")

    # 3. Optional extended covariate: macroeconomic oil price (forward-fill + backward-fill missing values)
    if DATA_CONFIG["use_oil"]:
        oil = pd.read_csv(RAW_DATA_DIR / "oil.csv")
        oil["date"] = pd.to_datetime(oil["date"])
        oil = oil.set_index("date").reindex(pd.date_range(panel["date"].min(), panel["date"].max(), freq="D"))
        oil["dcoilwtico"] = oil["dcoilwtico"].ffill().bfill().astype("float32")
        panel = panel.merge(oil.reset_index().rename(columns={"index": "date"}), on="date", how="left")

    # 4. Optional extended covariate: 7-day lagged store transaction counts (lagged to prevent contemporaneous data leakage)
    if DATA_CONFIG["use_transactions_lag"]:
        tx = pd.read_csv(RAW_DATA_DIR / "transactions.csv")
        tx["date"] = pd.to_datetime(tx["date"])
        tx = tx.sort_values(["store_nbr", "date"])
        tx["tx_lag7"] = tx.groupby("store_nbr")["transactions"].shift(7)
        panel = panel.merge(tx[["date", "store_nbr", "tx_lag7"]], on=["date", "store_nbr"], how="left")
        panel["tx_lag7"] = panel.groupby("store_nbr")["tx_lag7"].ffill().bfill().astype("float32")

    # 5. Strictly split into train / val / test in chronological order
    max_date = panel["date"].max()
    test_start = max_date - pd.Timedelta(days=DATA_CONFIG["test_days"] - 1)
    val_start = test_start - pd.Timedelta(days=DATA_CONFIG["val_days"])

    panel["split"] = "train"
    panel.loc[(panel["date"] >= val_start) & (panel["date"] < test_start), "split"] = "val"
    panel.loc[panel["date"] >= test_start, "split"] = "test"

    panel = panel.sort_values(["store_nbr", "item_nbr", "date"]).reset_index(drop=True)
    return panel


def run_data_preparation():
    """Execute the full data preparation pipeline and save the processed panel and metadata summary."""
    print("[1/4] Loading store and item metadata...")
    selected_stores, perishable_item_ids, items, stores_sub = select_stores_and_items()
    print("Selected store details (including geographic location):")
    print(stores_sub[["store_nbr", "city", "state", "type", "cluster"]].to_string(index=False))

    print("\n[2/4] Streaming and filtering train.csv in chunks (~4.8GB file, please wait 1-2 minutes)...")
    sales = load_filtered_sales(selected_stores, perishable_item_ids)
    print(f"Filtered raw record count: {len(sales):,}")

    print("\n[3/4] Filtering active SKUs and constructing balanced Store x SKU x Date panel...")
    panel = build_balanced_panel(sales, items, stores_sub)

    print("\n[4/4] Merging covariates and applying chronological split...")
    panel = add_covariates_and_splits(panel)

    # Save panel dataset (prefer compressed .parquet format; fall back to .csv if engine is unavailable)
    out_parquet = PROCESSED_DATA_DIR / "panel_dataset.parquet"
    try:
        panel.to_parquet(out_parquet, index=False)
        print(f"\nPanel dataset saved to: {out_parquet}")
    except ImportError:
        out_csv = PROCESSED_DATA_DIR / "panel_dataset.csv"
        panel.to_csv(out_csv, index=False)
        print(f"\nParquet engine not detected; saved as CSV instead: {out_csv}")

    # Output an additional SKU & category summary table (for data documentation and audit dictionary)
    summary_path = PROCESSED_DATA_DIR / "selected_sku_summary.csv"
    sku_summary = (
        panel.groupby(["item_nbr", "family", "class"])
        .agg(
            total_sales=("unit_sales", "sum"),
            mean_daily_sales=("unit_sales", "mean"),
            zero_rate=("unit_sales", lambda s: (s == 0).mean()),
            promo_rate=("onpromotion", "mean"),
        )
        .reset_index()
        .sort_values("total_sales", ascending=False)
    )
    sku_summary.to_csv(summary_path, index=False)

    print("\n================ Data Preparation Diagnostic Report ================")
    print(f"Total panel rows: {len(panel):,} | Unique series (Store x SKU): {panel['series_id'].nunique()}")
    print(f"Date range: {panel['date'].min().date()} to {panel['date'].max().date()}")
    print("Dataset split summary:\n", panel.groupby("split")["date"].agg(["min", "max", "count"]))
    print("\nSelected perishable SKU count by family:\n", panel.groupby("family")["item_nbr"].nunique().sort_values(ascending=False))
    print(f"\nSKU summary dictionary saved to: {summary_path}")
    return panel