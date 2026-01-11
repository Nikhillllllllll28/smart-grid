from __future__ import annotations

import argparse
import os
from typing import Dict, Any, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from config import CLASSIFICATION_CONFIG
from feature_engineering import add_time_features
from utils import (
    setup_logging,
    find_column,
    parse_timestamp,
    time_train_val_test_split,
    classification_metrics,
    encode_binary_labels,
    save_json,
)


LOGGER = setup_logging("train_classification")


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


def build_pipeline(X: pd.DataFrame, scale_pos_weight: float) -> Pipeline:
    categorical_cols = [c for c in X.columns if X[c].dtype == "object"]
    numeric_cols = [c for c in X.columns if c not in categorical_cols]
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
            ("num", "passthrough", numeric_cols),
        ]
    )
    params = dict(CLASSIFICATION_CONFIG.model_params)
    params["scale_pos_weight"] = scale_pos_weight
    model = XGBClassifier(**params)
    return Pipeline(steps=[("preprocess", preprocessor), ("model", model)])


def choose_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    thresholds = np.linspace(0.1, 0.9, 81)
    best_f1 = -1.0
    best_t = 0.5
    for t in thresholds:
        preds = (y_proba >= t).astype(int)
        f1 = classification_metrics(y_true, preds)["f1"]
        if f1 > best_f1:
            best_f1 = f1
            best_t = t
    return float(best_t)


def prepare_features(df: pd.DataFrame, ts_col: str, target_col: str) -> Tuple[pd.DataFrame, pd.Series]:
    df = df.copy()
    df = add_time_features(df, ts_col)
    drop_cols = {target_col, ts_col}
    X = df[[c for c in df.columns if c not in drop_cols]]
    y = encode_binary_labels(df[target_col])
    return X, y


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--out_dir", type=str, default="./artifacts")
    parser.add_argument("--calibrate", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    integrated_path = os.path.join(args.data_dir, "integrated_ml_power_grid_dataset.csv")
    labels_path = os.path.join(args.data_dir, "grid_stability_labels.csv")

    integrated_df = load_csv(integrated_path)
    labels_df = load_csv(labels_path)

    ts_col = detect_timestamp(integrated_df)
    bus_col = detect_bus(integrated_df)
    if not bus_col:
        raise ValueError("Bus_ID column not found in integrated dataset")
    integrated_df = parse_timestamp(integrated_df, ts_col)
    labels_ts = detect_timestamp(labels_df)
    labels_df = parse_timestamp(labels_df, labels_ts)

    labels_bus = detect_bus(labels_df)
    if labels_ts != ts_col:
        labels_df = labels_df.rename(columns={labels_ts: ts_col})
    if labels_bus and labels_bus != bus_col:
        labels_df = labels_df.rename(columns={labels_bus: bus_col})

    label_cols = {"Fault", "Grid_Stability_Status"}
    if labels_bus:
        df = integrated_df.merge(labels_df, on=[ts_col, bus_col], how="left")
    else:
        integrated_df = integrated_df.drop(columns=[c for c in integrated_df.columns if c in label_cols], errors="ignore")
        df = integrated_df.merge(labels_df, on=[ts_col], how="left")

    stability_col = find_column(df.columns.tolist(), ["grid_stability_status", "stability"])
    fault_col = find_column(df.columns.tolist(), ["fault", "fault_status"])

    if not stability_col:
        raise ValueError("Grid_Stability_Status column not found")
    if not fault_col:
        raise ValueError("Fault column not found")

    results: Dict[str, Any] = {}

    for task_name, target_col in [("stability", stability_col), ("fault", fault_col)]:
        task_df = df.dropna(subset=[target_col, ts_col]).copy()
        X, y = prepare_features(task_df, ts_col, target_col)
        task_df = task_df.loc[X.index]
        train_df, val_df, test_df = time_train_val_test_split(
            task_df, ts_col, CLASSIFICATION_CONFIG.train_ratio, CLASSIFICATION_CONFIG.val_ratio
        )

        X_train, y_train = prepare_features(train_df, ts_col, target_col)
        X_val, y_val = prepare_features(val_df, ts_col, target_col)
        X_test, y_test = prepare_features(test_df, ts_col, target_col)

        pos = y_train.sum()
        neg = len(y_train) - pos
        scale_pos_weight = float(neg / pos) if pos > 0 else 1.0

        pipeline = build_pipeline(X_train, scale_pos_weight)
        pipeline.fit(X_train, y_train)

        if args.calibrate:
            calibrated = CalibratedClassifierCV(pipeline, method="isotonic", cv="prefit")
            calibrated.fit(X_val, y_val)
            model = calibrated
        else:
            model = pipeline

        val_proba = model.predict_proba(X_val)[:, 1]
        threshold = choose_threshold(y_val.values, val_proba)

        test_proba = model.predict_proba(X_test)[:, 1]
        test_pred = (test_proba >= threshold).astype(int)

        metrics = classification_metrics(y_test.values, test_pred, test_proba)
        metrics["threshold"] = threshold

        out_path = os.path.join(args.out_dir, f"{task_name}_classifier.pkl")
        joblib.dump(model, out_path)
        save_json(os.path.join(args.out_dir, f"{task_name}_metrics.json"), metrics)
        save_json(
            os.path.join(args.out_dir, f"{task_name}_feature_cols.json"),
            {"feature_cols": X_train.columns.tolist()},
        )

        results[task_name] = metrics
        LOGGER.info("Completed %s classification", task_name)

    LOGGER.info("Classification training complete")


if __name__ == "__main__":
    main()
