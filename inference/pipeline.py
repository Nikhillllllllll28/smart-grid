from __future__ import annotations

import json
import os
from typing import Dict, Any

import joblib
import pandas as pd
import numpy as np

from training.config import FORECAST_CONFIG
from training.feature_engineering import build_forecast_frame, add_time_features
from training.utils import find_column, parse_timestamp


class ModelRegistry:
    def __init__(self, artifacts_dir: str):
        self.artifacts_dir = artifacts_dir
        self.models: Dict[str, Any] = {}

    def load(self, name: str) -> Any:
        if name not in self.models:
            path = os.path.join(self.artifacts_dir, name)
            if not os.path.exists(path):
                raise FileNotFoundError(f"Missing artifact: {path}")
            self.models[name] = joblib.load(path)
        return self.models[name]


def load_feature_cols(artifacts_dir: str, name: str) -> list[str] | None:
    path = os.path.join(artifacts_dir, name)
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return payload.get("feature_cols")


def align_features(
    df: pd.DataFrame, feature_cols: list[str], categorical_cols: list[str] | None = None
) -> pd.DataFrame:
    df = df.copy()
    categorical_cols = categorical_cols or []
    missing = [c for c in feature_cols if c not in df.columns]
    for col in missing:
        if col in categorical_cols:
            df[col] = "unknown"
        else:
            df[col] = np.nan
    for col in feature_cols:
        if col not in df.columns:
            continue
        if col in categorical_cols:
            df[col] = df[col].astype(str).fillna("unknown")
            continue
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    return df[feature_cols]


def ensure_suffix_columns(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    df = df.copy()
    for col in feature_cols:
        if col.endswith("_x") or col.endswith("_y"):
            base = col[:-2]
            if base in df.columns and col not in df.columns:
                df[col] = df[base]
    return df


def infer_target_prefix(feature_cols: list[str]) -> str | None:
    for col in feature_cols:
        if col.endswith("_lag_1"):
            return col.rsplit("_lag_1", 1)[0]
    return None


def get_categorical_cols(model: Any) -> list[str]:
    candidate = model
    if hasattr(candidate, "named_steps"):
        preprocessor = candidate.named_steps.get("preprocess")
    elif hasattr(candidate, "base_estimator"):
        candidate = candidate.base_estimator
        preprocessor = candidate.named_steps.get("preprocess") if hasattr(candidate, "named_steps") else None
    elif hasattr(candidate, "base_estimator_"):
        candidate = candidate.base_estimator_
        preprocessor = candidate.named_steps.get("preprocess") if hasattr(candidate, "named_steps") else None
    elif hasattr(candidate, "calibrated_classifiers_"):
        candidate = candidate.calibrated_classifiers_[0].estimator
        preprocessor = candidate.named_steps.get("preprocess") if hasattr(candidate, "named_steps") else None
    else:
        preprocessor = None

    if preprocessor and hasattr(preprocessor, "transformers_"):
        for name, _transformer, cols in preprocessor.transformers_:
            if name == "cat":
                if isinstance(cols, (list, tuple, np.ndarray, pd.Index)):
                    return list(cols)
                if isinstance(cols, str):
                    return [cols]
    return []


def _detect_timestamp(df: pd.DataFrame) -> str:
    ts_col = find_column(df.columns.tolist(), ["timestamp", "time", "date"])
    if not ts_col:
        raise ValueError("Could not detect Timestamp column")
    return ts_col


def _detect_bus(df: pd.DataFrame) -> str | None:
    return find_column(df.columns.tolist(), ["bus_id", "bus"])


def predict_load(df: pd.DataFrame, registry: ModelRegistry) -> pd.DataFrame:
    ts_col = _detect_timestamp(df)
    bus_col = _detect_bus(df)
    if not bus_col:
        raise ValueError("Bus_ID column not found in input")
    df = parse_timestamp(df, ts_col)
    target_col = find_column(df.columns.tolist(), ["active_power_load_mw", "load", "active_power"])
    if not target_col:
        raise ValueError("Active_Power_Load_MW column not found in input")

    feature_cols = load_feature_cols(registry.artifacts_dir, "load_forecast_feature_cols.json")
    target_prefix = infer_target_prefix(feature_cols) if feature_cols else None
    if target_prefix and target_col != target_prefix:
        if target_col in df.columns and target_prefix not in df.columns:
            df = df.rename(columns={target_col: target_prefix})
            target_col = target_prefix

    if feature_cols:
        df = ensure_suffix_columns(df, feature_cols)

    df_feat, computed_cols = build_forecast_frame(
        df,
        ts_col=ts_col,
        group_col=bus_col,
        target_col=target_col,
        lags=FORECAST_CONFIG.lags,
        windows=FORECAST_CONFIG.windows,
    )
    if df_feat.empty:
        raise ValueError("Not enough history to build lag features")
    model = registry.load("load_forecast_model.pkl")
    feature_cols = feature_cols or computed_cols
    cat_cols = get_categorical_cols(model) or [bus_col]
    X = align_features(df_feat, feature_cols, categorical_cols=cat_cols)
    preds = model.predict(X)
    output = df_feat[[ts_col, bus_col]].copy()
    output["prediction"] = preds
    return output


def predict_renewables(df: pd.DataFrame, registry: ModelRegistry, target: str) -> pd.DataFrame:
    ts_col = _detect_timestamp(df)
    bus_col = _detect_bus(df)
    df = parse_timestamp(df, ts_col)
    if target not in {"solar", "wind"}:
        raise ValueError("Target must be 'solar' or 'wind'")

    # Align target column name with training-time merge suffixes.
    if target == "solar":
        target_col = find_column(df.columns.tolist(), ["solar_generation_mw", "solar"])
        model_name = "solar_forecast_model.pkl"
    else:
        target_col = find_column(df.columns.tolist(), ["wind_generation_mw", "wind"])
        model_name = "wind_forecast_model.pkl"

    if not target_col:
        raise ValueError("Target column not found in input")

    if not bus_col:
        df["Bus_ID"] = "global"
        bus_col = "Bus_ID"

    feature_cols = load_feature_cols(
        registry.artifacts_dir,
        "solar_forecast_feature_cols.json" if target == "solar" else "wind_forecast_feature_cols.json",
    )
    target_prefix = infer_target_prefix(feature_cols) if feature_cols else None
    if target_prefix and target_col != target_prefix:
        if target_col in df.columns and target_prefix not in df.columns:
            df = df.rename(columns={target_col: target_prefix})
            target_col = target_prefix

    if feature_cols:
        df = ensure_suffix_columns(df, feature_cols)

    df_feat, computed_cols = build_forecast_frame(
        df,
        ts_col=ts_col,
        group_col=bus_col,
        target_col=target_col,
        lags=FORECAST_CONFIG.lags,
        windows=FORECAST_CONFIG.windows,
    )
    if df_feat.empty:
        raise ValueError("Not enough history to build lag features")
    model = registry.load(model_name)
    feature_cols = feature_cols or computed_cols
    cat_cols = get_categorical_cols(model) or [bus_col]
    X = align_features(df_feat, feature_cols, categorical_cols=cat_cols)
    preds = model.predict(X)
    output = df_feat[[ts_col, bus_col]].copy()
    output["prediction"] = preds
    return output


def predict_classification(df: pd.DataFrame, registry: ModelRegistry, task: str) -> pd.DataFrame:
    ts_col = _detect_timestamp(df)
    bus_col = _detect_bus(df)
    if not bus_col:
        raise ValueError("Bus_ID column not found in input")
    df = parse_timestamp(df, ts_col)
    df = add_time_features(df, ts_col)

    if task == "stability":
        model = registry.load("stability_classifier.pkl")
    elif task == "fault":
        model = registry.load("fault_classifier.pkl")
    else:
        raise ValueError("Task must be 'stability' or 'fault'")

    drop_cols = {ts_col}
    X = df[[c for c in df.columns if c not in drop_cols]]
    feature_cols = load_feature_cols(
        registry.artifacts_dir,
        "stability_feature_cols.json" if task == "stability" else "fault_feature_cols.json",
    )
    cat_cols = get_categorical_cols(model) or [bus_col]
    if feature_cols:
        X = ensure_suffix_columns(X, feature_cols)
        if "Avg_Voltage_pu" in feature_cols and "Avg_Voltage_pu" not in X.columns:
            if "Voltage_pu" in X.columns:
                X["Avg_Voltage_pu"] = X["Voltage_pu"]
            else:
                X["Avg_Voltage_pu"] = np.nan
        X = align_features(X, feature_cols, categorical_cols=cat_cols)
    proba = model.predict_proba(X)[:, 1]
    preds = (proba >= 0.5).astype(int)
    output = df[[ts_col, bus_col]].copy()
    output["prediction"] = preds
    output["probability"] = proba
    return output
