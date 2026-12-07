# Distributional Demand Forecasting & Loss-Aware Replenishment for Fresh Retail

An end-to-end empirical pipeline for perishable grocery demand forecasting and FIFO inventory replenishment optimization, built on the public Kaggle Corporación Favorita retail dataset.

## Project Overview
Fresh-food retail requires balancing stockout penalties against spoilage write-offs under strict shelf-life constraints. This repository implements a modular workflow pairing multi-horizon quantile demand forecasting with a discrete-event First-In, First-Out (FIFO) perishable inventory simulator.

## Repository Structure
* `main_1_prepare.py` — Data ingestion, filtering of perishable product families, and panel dataset construction.
* `main_2_forecast.py` — Training and out-of-sample distributional evaluation across statistical, gradient-boosted, and deep learning models.
* `main_3_simulate.py` — Rolling FIFO replenishment simulation and 20-scenario demand/spoilage stress testing.
* `src/config.py` — Centralized experimental hyperparameters, unit economics, and path configurations.
* `src/data_prep.py` — Feature engineering, missing-value imputation, and chronological train/validation/test splitting.
* `src/baselines.py` — Benchmark forecasting models (`Seasonal Naive` and `LightGBM Quantile`).
* `src/deep_models.py` — Deep distributional forecasting architecture (`Temporal Fusion Transformer` trained with pinball/quantile loss).
* `src/metrics.py` — Distributional and point evaluation metrics (`Mean wQL`, `Mean Pinball Loss`, `MAE`, `RMSE`, `MASE`).
* `src/simulation.py` — Age-tracked FIFO inventory engine evaluating `Median (q0.5)`, `Fixed Quantile (q0.7)`, and `Loss-Aware Critical Ratio` policies against a 7-day moving average baseline.

## Key Experimental Results
* **Forecasting Accuracy:** `TFT_Quantile` achieves the lowest distributional error (`Mean wQL = 0.1789`) across out-of-sample test horizons.
* **Profit vs. Spoilage Trade-off:** `LightGBM_Quantile` (`Fixed_q0.7`) delivers the highest total profit proxy (`+18.77%` lift over the 7-day moving average baseline), while `TFT_Quantile` attains the highest risk-adjusted return ratio (`4.84`) and lowest spoilage write-off rate (`1.47%–2.23%`).
* **Stress-Test Robustness:** Across all 20 perturbed demand and spoilage-rate scenarios, quantile-driven loss-aware replenishment outperforms the non-forecast baseline (`20/20` scenarios).

## Data & Reproducibility Note
Raw datasets and trained model checkpoints are excluded from this repository. To reproduce the workflow, download the public Corporación Favorita Grocery Sales Forecasting dataset from Kaggle and configure the local data path in `src/config.py`.
