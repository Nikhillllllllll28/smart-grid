from __future__ import annotations

import argparse
import os
from typing import Dict, Any, Tuple

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from config import FORECAST_CONFIG, CLASSIFICATION_CONFIG
from feature_engineering import build_forecast_frame, add_time_features
from utils import (
    setup_logging,
    find_column,
    parse_timestamp,
    time_split,
    time_train_val_test_split,
    regression_metrics,
    classification_metrics,
    encode_binary_labels,
    save_json,
)


LOGGER = setup_logging("evaluate")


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


def merge_on_keys(
    left: pd.DataFrame, right: pd.DataFrame, ts_col: str, bus_col: str
) -> pd.DataFrame:
    if ts_col in right.columns and bus_col in right.columns:
        return left.merge(right, on=[ts_col, bus_col], how="left")
    return left


def plot_series(actual, pred, title, path):
    plt.figure(figsize=(10, 4))
    plt.plot(actual, label="actual")
    plt.plot(pred, label="pred")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def evaluate_forecast(
    df: pd.DataFrame,
    target_col: str,
    ts_col: str,
    bus_col: str,
    model_path: str,
    out_dir: str,
    tag: str,
) -> Dict[str, Any]:
    df_feat, feature_cols = build_forecast_frame(
        df,
        ts_col=ts_col,
        group_col=bus_col,
        target_col=target_col,
        lags=FORECAST_CONFIG.lags,
        windows=FORECAST_CONFIG.windows,
    )
    train_df, test_df = time_split(df_feat, ts_col, FORECAST_CONFIG.train_ratio)
    X_test = test_df[feature_cols]
    y_test = test_df[target_col]

    model = joblib.load(model_path)
    preds = model.predict(X_test)
    metrics = regression_metrics(y_test.values, preds)

    sample_bus = str(test_df[bus_col].iloc[0])
    sample = test_df[test_df[bus_col].astype(str) == sample_bus]
    if not sample.empty:
        sample_preds = model.predict(sample[feature_cols])
        plot_series(
            sample[target_col].values,
            sample_preds,
            f"{tag} forecast - bus {sample_bus}",
            os.path.join(out_dir, f"{tag}_forecast_bus_{sample_bus}.png"),
        )

    return metrics


def evaluate_classification(
    df: pd.DataFrame,
    target_col: str,
    ts_col: str,
    model_path: str,
) -> Dict[str, Any]:
    df = df.dropna(subset=[target_col, ts_col]).copy()
    df = add_time_features(df, ts_col)
    drop_cols = {target_col, ts_col}
    X = df[[c for c in df.columns if c not in drop_cols]]
    y = encode_binary_labels(df[target_col])

    _, _, test_df = time_train_val_test_split(
        df, ts_col, CLASSIFICATION_CONFIG.train_ratio, CLASSIFICATION_CONFIG.val_ratio
    )
    test_df = test_df.dropna(subset=[target_col, ts_col]).copy()
    test_df = add_time_features(test_df, ts_col)
    X_test = test_df[[c for c in test_df.columns if c not in drop_cols]]
    y_test = encode_binary_labels(test_df[target_col])

    model = joblib.load(model_path)
    proba = model.predict_proba(X_test)[:, 1]
    preds = (proba >= 0.5).astype(int)
    metrics = classification_metrics(y_test.values, preds, proba)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--artifacts_dir", type=str, default="./artifacts")
    args = parser.parse_args()

    os.makedirs(args.artifacts_dir, exist_ok=True)

    load_df = load_csv(os.path.join(args.data_dir, "load_timeseries.csv"))
    renew_df = load_csv(os.path.join(args.data_dir, "renewable_generation.csv"))
    integrated_df = load_csv(os.path.join(args.data_dir, "integrated_ml_power_grid_dataset.csv"))
    labels_df = load_csv(os.path.join(args.data_dir, "grid_stability_labels.csv"))

    ts_col = detect_timestamp(load_df)
    bus_col = detect_bus(load_df)
    if not bus_col:
        raise ValueError("Bus_ID column not found in load_timeseries.csv")
    load_df = parse_timestamp(load_df, ts_col)
    renew_ts = detect_timestamp(renew_df)
    renew_df = parse_timestamp(renew_df, renew_ts)
    integrated_ts = detect_timestamp(integrated_df)
    integrated_df = parse_timestamp(integrated_df, integrated_ts)
    labels_ts = detect_timestamp(labels_df)
    labels_df = parse_timestamp(labels_df, labels_ts)

    load_target = find_column(load_df.columns.tolist(), ["active_power_load_mw", "load", "active_power"])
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

    metrics = {}
    metrics["load"] = evaluate_forecast(
        load_df,
        load_target,
        ts_col,
        bus_col,
        os.path.join(args.artifacts_dir, "load_forecast_model.pkl"),
        args.artifacts_dir,
        "load",
    )
    metrics["solar"] = evaluate_forecast(
        renew_df,
        solar_target,
        ts_col,
        bus_col,
        os.path.join(args.artifacts_dir, "solar_forecast_model.pkl"),
        args.artifacts_dir,
        "solar",
    )
    metrics["wind"] = evaluate_forecast(
        renew_df,
        wind_target,
        ts_col,
        bus_col,
        os.path.join(args.artifacts_dir, "wind_forecast_model.pkl"),
        args.artifacts_dir,
        "wind",
    )

    labels_bus = detect_bus(labels_df)
    if labels_ts != ts_col:
        labels_df = labels_df.rename(columns={labels_ts: ts_col})
    if labels_bus and labels_bus != bus_col:
        labels_df = labels_df.rename(columns={labels_bus: bus_col})

    label_cols = {"Fault", "Grid_Stability_Status"}
    if labels_bus:
        cls_df = integrated_df.merge(labels_df, on=[ts_col, bus_col], how="left")
    else:
        integrated_df = integrated_df.drop(columns=[c for c in integrated_df.columns if c in label_cols], errors="ignore")
        cls_df = integrated_df.merge(labels_df, on=[ts_col], how="left")
    stability_col = find_column(cls_df.columns.tolist(), ["grid_stability_status", "stability"])
    fault_col = find_column(cls_df.columns.tolist(), ["fault", "fault_status"])

    metrics["stability"] = evaluate_classification(
        cls_df, stability_col, ts_col, os.path.join(args.artifacts_dir, "stability_classifier.pkl")
    )
    metrics["fault"] = evaluate_classification(
        cls_df, fault_col, ts_col, os.path.join(args.artifacts_dir, "fault_classifier.pkl")
    )

    save_json(os.path.join(args.artifacts_dir, "evaluation_metrics.json"), metrics)
    LOGGER.info("Evaluation complete")


if __name__ == "__main__":
    main()
