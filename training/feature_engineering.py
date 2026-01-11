from __future__ import annotations

from typing import List, Tuple
import pandas as pd


def add_time_features(df: pd.DataFrame, ts_col: str) -> pd.DataFrame:
    df = df.copy()
    df["hour"] = df[ts_col].dt.hour
    df["dayofweek"] = df[ts_col].dt.dayofweek
    df["month"] = df[ts_col].dt.month
    df["is_weekend"] = df[ts_col].dt.dayofweek.isin([5, 6]).astype(int)
    return df


def add_lag_features(
    df: pd.DataFrame, group_col: str, target_col: str, lags: List[int], ts_col: str
) -> pd.DataFrame:
    df = df.copy()
    df = df.sort_values([group_col, ts_col])
    for lag in lags:
        df[f"{target_col}_lag_{lag}"] = df.groupby(group_col)[target_col].shift(lag)
    return df


def add_rolling_features(
    df: pd.DataFrame, group_col: str, target_col: str, windows: List[int]
) -> pd.DataFrame:
    df = df.copy()
    grouped = df.groupby(group_col)[target_col]
    shifted = grouped.shift(1)
    for window in windows:
        rolling = shifted.groupby(df[group_col]).rolling(window)
        df[f"{target_col}_roll_mean_{window}"] = rolling.mean().reset_index(level=0, drop=True)
        df[f"{target_col}_roll_std_{window}"] = rolling.std().reset_index(level=0, drop=True)
        df[f"{target_col}_roll_min_{window}"] = rolling.min().reset_index(level=0, drop=True)
        df[f"{target_col}_roll_max_{window}"] = rolling.max().reset_index(level=0, drop=True)
    return df


def build_forecast_frame(
    df: pd.DataFrame,
    ts_col: str,
    group_col: str,
    target_col: str,
    lags: List[int],
    windows: List[int],
) -> Tuple[pd.DataFrame, List[str]]:
    df = df.copy()
    df = df.sort_values([group_col, ts_col])
    df = add_time_features(df, ts_col)
    df = add_lag_features(df, group_col, target_col, lags, ts_col)
    df = add_rolling_features(df, group_col, target_col, windows)

    feature_cols = [
        c
        for c in df.columns
        if c not in {target_col, ts_col}
    ]

    df = df.dropna(subset=feature_cols + [target_col])
    return df, feature_cols
