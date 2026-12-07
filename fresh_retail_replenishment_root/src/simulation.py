import numpy as np
import pandas as pd
from src.config import PERISHABLE_ASSUMPTIONS, FORECAST_CONFIG, SENSITIVITY_CONFIG


def get_family_params(family: str) -> dict:
    """Retrieve category-level shelf-life, spoilage rate, and proxy economic parameters (unconfigured categories fall back to default)."""
    return PERISHABLE_ASSUMPTIONS.get(family, PERISHABLE_ASSUMPTIONS["default"])


def compute_critical_quantile(params: dict) -> float:
    """
    Newsvendor model critical fractile:
    tau* = Cu / (Cu + Co)
    where Cu = (unit_price - unit_cost) + stockout_penalty (marginal underage / stockout loss per unit)
          Co = unit_cost - salvage_value (net overage cost per unit)
    """
    cu = (params["unit_price"] - params["unit_cost"]) + params["stockout_penalty"]
    co = max(1e-6, params["unit_cost"] - params["salvage_value"])
    return float(cu / (cu + co))


def interpolate_target_quantile(row_q_vals: np.ndarray, quantiles: list, target_q: float) -> float:
    """Perform linear interpolation over the predicted quantile grid to obtain the target inventory level for any continuous critical fractile."""
    q_arr = np.asarray(quantiles, dtype=np.float64)
    clipped_q = float(np.clip(target_q, q_arr.min(), q_arr.max()))
    return float(np.interp(clipped_q, q_arr, row_q_vals))


def simulate_single_series(
    demands: np.ndarray,
    order_up_to_levels: np.ndarray,
    params: dict,
    demand_scale: float = 1.0,
    spoilage_scale: float = 1.0,
) -> pd.DataFrame:
    """
    Daily FIFO (First-In, First-Out) perishable inventory simulation for a single Store x SKU series.
    Daily workflow:
      1) Morning replenishment up to target level S_t (new arrivals enter the age=0 bucket).
      2) Realized demand arrives and is fulfilled via FIFO from oldest stock (age=L-1) to newest; any shortfall is recorded as lost sales.
      3) End-of-day settlement: unsold inventory reaching maximum shelf life (age=L-1) expires and is written off (recovering salvage value);
         unexpired inventory incurs daily natural spoilage and ages by 1 day.
    """
    L = max(1, int(params["shelf_life_days"]))
    eff_spoilage = float(np.clip(params["daily_spoilage_rate"] * spoilage_scale, 0.0, 0.99))

    unit_cost = params["unit_cost"]
    unit_price = params["unit_price"]
    stockout_penalty = params["stockout_penalty"]
    salvage_value = params["salvage_value"]

    # inv[age] denotes on-hand inventory of age days (0 = arrived today, L-1 = expires tonight)
    inv = np.zeros(L, dtype=np.float64)
    n_days = len(demands)

    records = []
    for t in range(n_days):
        actual_d = max(0.0, float(demands[t]) * demand_scale)
        target_s = max(0.0, float(order_up_to_levels[t]))

        # 1. Morning replenishment
        on_hand_before = float(np.sum(inv))
        order_qty = max(0.0, target_s - on_hand_before)
        inv[0] += order_qty

        # 2. Fulfill demand via FIFO (sell oldest stock first)
        rem_d = actual_d
        sold_qty = 0.0
        for age in range(L - 1, -1, -1):
            if rem_d <= 0.0:
                break
            take = min(inv[age], rem_d)
            inv[age] -= take
            sold_qty += take
            rem_d -= take
        lost_sales = rem_d

        # 3. End-of-day expiration write-off and natural spoilage
        expired_qty = float(inv[L - 1])
        if L > 1:
            younger = inv[: L - 1]
            natural_spoilage = float(np.sum(younger * eff_spoilage))
            surviving = younger * (1.0 - eff_spoilage)
            new_inv = np.zeros(L, dtype=np.float64)
            new_inv[1:] = surviving
            inv = new_inv
        else:
            natural_spoilage = 0.0
            inv = np.zeros(1, dtype=np.float64)

        write_off_qty = expired_qty + natural_spoilage

        # 4. Proxy economic settlement
        revenue = sold_qty * unit_price
        salvage_rev = expired_qty * salvage_value
        purchase_cost = order_qty * unit_cost
        stockout_cost = lost_sales * stockout_penalty
        profit_proxy = revenue + salvage_rev - purchase_cost - stockout_cost

        records.append(
            {
                "demand": actual_d,
                "order_qty": order_qty,
                "sold_qty": sold_qty,
                "lost_sales": lost_sales,
                "expired_qty": expired_qty,
                "natural_spoilage": natural_spoilage,
                "write_off_qty": write_off_qty,
                "profit_proxy": profit_proxy,
                "stockout_flag": 1 if lost_sales > 1e-6 else 0,
            }
        )

    return pd.DataFrame(records)


def run_replenishment_simulation(
    pred_df: pd.DataFrame,
    policy: str = "loss_aware_cr",
    fixed_q: float = 0.5,
    quantiles: list = None,
    demand_scale: float = 1.0,
    spoilage_scale: float = 1.0,
) -> tuple[pd.DataFrame, dict]:
    """
    Run replenishment simulation across the entire test set (Store x SKU x Date).
    Supported policies:
      - "loss_aware_cr" : Order via interpolation at the category-specific Newsvendor critical fractile (core loss-aware policy)
      - "fixed_quantile": Order at a specified fixed quantile (e.g., q_0.5 / q_0.7 / q_0.9)
      - "column_direct" : Directly use pred_df["order_target"] as the order-up-to level (for non-forecast moving-average baseline)
    """
    if quantiles is None:
        quantiles = FORECAST_CONFIG["quantiles"]

    q_cols = [f"q_{q}" for q in quantiles]
    all_daily_logs = []

    for (sid, fam), grp in pred_df.sort_values(["series_id", "date"]).groupby(["series_id", "family"], sort=False):
        params = get_family_params(fam)
        demands = grp["y_true"].to_numpy(dtype=np.float64)

        if policy == "column_direct":
            targets = grp["order_target"].to_numpy(dtype=np.float64)
        elif policy == "fixed_quantile":
            col = f"q_{fixed_q}"
            targets = grp[col].to_numpy(dtype=np.float64)
        elif policy == "loss_aware_cr":
            tau_star = compute_critical_quantile(params)
            q_mat = grp[q_cols].to_numpy(dtype=np.float64)
            targets = np.array(
                [interpolate_target_quantile(row, quantiles, tau_star) for row in q_mat],
                dtype=np.float64,
            )
        else:
            raise ValueError(f"Unknown replenishment policy: {policy}")

        sim_df = simulate_single_series(
            demands=demands,
            order_up_to_levels=targets,
            params=params,
            demand_scale=demand_scale,
            spoilage_scale=spoilage_scale,
        )
        sim_df["series_id"] = sid
        sim_df["family"] = fam
        sim_df["date"] = grp["date"].values
        all_daily_logs.append(sim_df)

    detail_df = pd.concat(all_daily_logs, ignore_index=True)

    # Aggregate core operational metrics + financial/business-analytics risk-return metrics
    total_demand = detail_df["demand"].sum()
    total_order = detail_df["order_qty"].sum()
    total_sold = detail_df["sold_qty"].sum()
    total_lost = detail_df["lost_sales"].sum()
    total_write_off = detail_df["write_off_qty"].sum()
    total_profit = detail_df["profit_proxy"].sum()

    # Aggregate daily store-portfolio profit to measure portfolio volatility and downside tail risk (CVaR 10%)
    daily_portfolio_profit = detail_df.groupby("date")["profit_proxy"].sum()
    daily_mean = float(daily_portfolio_profit.mean())
    daily_std = float(daily_portfolio_profit.std(ddof=1)) if len(daily_portfolio_profit) > 1 else 0.0
    sharpe_like = daily_mean / daily_std if daily_std > 1e-8 else 0.0
    worst_10_thresh = float(np.quantile(daily_portfolio_profit, 0.10))
    cvar_10 = float(daily_portfolio_profit[daily_portfolio_profit <= worst_10_thresh].mean())

    summary = {
        "Total_Profit_Proxy": round(float(total_profit), 2),
        "Daily_Portfolio_Mean": round(daily_mean, 2),
        "Daily_Portfolio_Std": round(daily_std, 2),
        "Risk_Adj_Return_Ratio": round(sharpe_like, 4),
        "Downside_CVaR_10%": round(cvar_10, 2),
        "Fill_Rate(%)": round(float(total_sold / max(1e-8, total_demand) * 100.0), 2),
        "Cycle_Service_Level(%)": round(float((1.0 - detail_df["stockout_flag"].mean()) * 100.0), 2),
        "Write_Off_Rate(%)": round(float(total_write_off / max(1e-8, total_order) * 100.0), 2),
        "Lost_Sales_Rate(%)": round(float(total_lost / max(1e-8, total_demand) * 100.0), 2),
    }
    return detail_df, summary


def build_moving_avg_baseline_df(panel: pd.DataFrame, window: int = 7) -> pd.DataFrame:
    """Construct the non-forecast baseline: order based on trailing window-day realized sales mean (strictly shifted by 1 day to prevent leakage)."""
    df = panel.sort_values(["series_id", "date"]).copy()
    df["order_target"] = (
        df.groupby("series_id")["unit_sales"]
        .transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())
        .fillna(0.0)
    )
    test_df = df[df["split"] == "test"][
        ["store_nbr", "item_nbr", "series_id", "family", "date", "unit_sales", "order_target"]
    ].copy()
    return test_df.rename(columns={"unit_sales": "y_true"}).reset_index(drop=True)


def run_sensitivity_grid(
    model_pred_df: pd.DataFrame,
    ma_baseline_df: pd.DataFrame,
    model_label: str,
) -> pd.DataFrame:
    """Run 2D bounded sensitivity analysis: forecast error / demand shift multiplier x spoilage rate assumption multiplier."""
    rows = []
    for d_scale in SENSITIVITY_CONFIG["demand_scale_factors"]:
        for s_scale in SENSITIVITY_CONFIG["spoilage_scale_factors"]:
            _, res_model = run_replenishment_simulation(
                model_pred_df,
                policy="loss_aware_cr",
                demand_scale=d_scale,
                spoilage_scale=s_scale,
            )
            _, res_ma = run_replenishment_simulation(
                ma_baseline_df,
                policy="column_direct",
                demand_scale=d_scale,
                spoilage_scale=s_scale,
            )
            rows.append(
                {
                    "Demand_Scale": d_scale,
                    "Spoilage_Scale": s_scale,
                    f"{model_label}_Profit": res_model["Total_Profit_Proxy"],
                    "MA7_Profit": res_ma["Total_Profit_Proxy"],
                    "Profit_Gain_vs_MA7": round(res_model["Total_Profit_Proxy"] - res_ma["Total_Profit_Proxy"], 2),
                    f"{model_label}_WriteOff(%)": res_model["Write_Off_Rate(%)"],
                    "MA7_WriteOff(%)": res_ma["Write_Off_Rate(%)"],
                    f"{model_label}_FillRate(%)": res_model["Fill_Rate(%)"],
                    "MA7_FillRate(%)": res_ma["Fill_Rate(%)"],
                }
            )
    return pd.DataFrame(rows)