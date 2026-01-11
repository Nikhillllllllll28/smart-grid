from __future__ import annotations

import argparse
import os
from typing import Dict, Any, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

from config import FORECAST_CONFIG
from feature_engineering import build_forecast_frame
from utils import (
    setup_logging,
    find_column,
    parse_timestamp,
    validate_columns,
    time_split,
    regression_metrics,
    save_json,
)


LOGGER = setup_logging("train_forecasting")


def load_csv(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing file: {path}")
    return pd.read_csv(path)


def detect_timestamp(df: pd.DataFrame) -> str:
    ts_col = find_column(df.columns.tolist(), ["timestamp", "time", "date"])
    if not ts_col:
        raise ValueError("Could not detect Timestamp column")
    return ts_col


def detect_bus(df: pd.DataFrame) -> str | None:
    return find_column(df.columns.tolist(), ["bus_id", "bus"])


def build_pipeline(X: pd.DataFrame) -> Pipeline:
    categorical_cols = [c for c in X.columns if X[c].dtype == "object"]
    numeric_cols = [c for c in X.columns if c not in categorical_cols]
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
            ("num", "passthrough", numeric_cols),
        ]
    )
    model = XGBRegressor(**FORECAST_CONFIG.model_params)
    return Pipeline(steps=[("preprocess", preprocessor), ("model", model)])


def train_forecast_model(
    df: pd.DataFrame, target_col: str, ts_col: str, bus_col: str
) -> Dict[str, Any]:
    df = df.copy()
    drop_like = ["stability", "fault", "status"]
    drop_cols = [c for c in df.columns if any(k in c.lower() for k in drop_like)]
    df = df.drop(columns=drop_cols, errors="ignore")
    df_feat, feature_cols = build_forecast_frame(
        df,
        ts_col=ts_col,
        group_col=bus_col,
        target_col=target_col,
        lags=FORECAST_CONFIG.lags,
        windows=FORECAST_CONFIG.windows,
    )
    if df_feat.empty:
        raise ValueError(f"Not enough history to build features for {target_col}")
    train_df, test_df = time_split(df_feat, ts_col, FORECAST_CONFIG.train_ratio)
    X_train = train_df[feature_cols]
    y_train = train_df[target_col]
    X_test = test_df[feature_cols]
    y_test = test_df[target_col]

    pipeline = build_pipeline(X_train)
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    overall = regression_metrics(y_test.values, preds)
    per_bus = {}
    for bus, group in test_df.assign(pred=preds).groupby(bus_col):
        per_bus[str(bus)] = regression_metrics(group[target_col].values, group["pred"].values)

    return {
        "model": pipeline,
        "metrics": {"overall": overall, "per_bus": per_bus},
        "feature_cols": feature_cols,
    }


def merge_on_keys(
    left: pd.DataFrame, right: pd.DataFrame, ts_col: str, bus_col: str
) -> pd.DataFrame:
    if ts_col in right.columns and bus_col in right.columns:
        return left.merge(right, on=[ts_col, bus_col], how="left")
    return left


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--out_dir", type=str, default="./artifacts")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    load_path = os.path.join(args.data_dir, "load_timeseries.csv")
    renew_path = os.path.join(args.data_dir, "renewable_generation.csv")
    integrated_path = os.path.join(args.data_dir, "integrated_ml_power_grid_dataset.csv")

    load_df = load_csv(load_path)
    renew_df = load_csv(renew_path)
    integrated_df = load_csv(integrated_path)

    ts_col = detect_timestamp(load_df)
    bus_col = detect_bus(load_df)
    if not bus_col:
        raise ValueError("Bus_ID column not found in load_timeseries.csv")
    load_df = parse_timestamp(load_df, ts_col)
    renew_ts = detect_timestamp(renew_df)
    renew_df = parse_timestamp(renew_df, renew_ts)
    integrated_ts = detect_timestamp(integrated_df)
    integrated_df = parse_timestamp(integrated_df, integrated_ts)

    load_target = find_column(load_df.columns.tolist(), ["active_power_load_mw", "load", "active_power"])
    if not load_target:
        raise ValueError("Active_Power_Load_MW column not found in load_timeseries.csv")

    LOGGER.info("Training load forecasting model")
    load_result = train_forecast_model(load_df, load_target, ts_col, bus_col)
    joblib.dump(load_result["model"], os.path.join(args.out_dir, "load_forecast_model.pkl"))
    save_json(os.path.join(args.out_dir, "load_forecast_metrics.json"), load_result["metrics"])
    save_json(
        os.path.join(args.out_dir, "load_forecast_feature_cols.json"),
        {"feature_cols": load_result["feature_cols"]},
    )

    renew_bus = detect_bus(renew_df)
    if renew_ts != ts_col:
        renew_df = renew_df.rename(columns={renew_ts: ts_col})
    if not renew_bus:
        renew_df[bus_col] = "global"
    elif renew_bus != bus_col:
        renew_df = renew_df.rename(columns={renew_bus: bus_col})

    integrated_bus = detect_bus(integrated_df)
    if integrated_ts != ts_col:
        integrated_df = integrated_df.rename(columns={integrated_ts: ts_col})
    if integrated_bus and integrated_bus != bus_col:
        integrated_df = integrated_df.rename(columns={integrated_bus: bus_col})

    renew_df = merge_on_keys(renew_df, integrated_df, ts_col, bus_col)
    renew_df = renew_df.dropna(axis=1, how="all")

    solar_target = find_column(renew_df.columns.tolist(), ["solar_generation_mw", "solar"])
    wind_target = find_column(renew_df.columns.tolist(), ["wind_generation_mw", "wind"])
    if not solar_target or not wind_target:
        raise ValueError("Solar_Generation_MW or Wind_Generation_MW column not found in renewable_generation.csv")

    LOGGER.info("Training solar forecasting model")
    solar_result = train_forecast_model(renew_df, solar_target, ts_col, bus_col)
    joblib.dump(solar_result["model"], os.path.join(args.out_dir, "solar_forecast_model.pkl"))
    save_json(os.path.join(args.out_dir, "solar_forecast_metrics.json"), solar_result["metrics"])
    save_json(
        os.path.join(args.out_dir, "solar_forecast_feature_cols.json"),
        {"feature_cols": solar_result["feature_cols"]},
    )

    LOGGER.info("Training wind forecasting model")
    wind_result = train_forecast_model(renew_df, wind_target, ts_col, bus_col)
    joblib.dump(wind_result["model"], os.path.join(args.out_dir, "wind_forecast_model.pkl"))
    save_json(os.path.join(args.out_dir, "wind_forecast_metrics.json"), wind_result["metrics"])
    save_json(
        os.path.join(args.out_dir, "wind_forecast_feature_cols.json"),
        {"feature_cols": wind_result["feature_cols"]},
    )

    LOGGER.info("Forecasting training complete")


if __name__ == "__main__":
    main()
