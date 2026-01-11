from __future__ import annotations

import os
from typing import Dict, Any, Tuple, List

import joblib
import pandas as pd
import shap

from training.utils import find_column, parse_timestamp
from training.feature_engineering import add_time_features


def _unwrap_pipeline(model: Any) -> Tuple[Any, Any]:
    if hasattr(model, "named_steps"):
        preprocessor = model.named_steps.get("preprocess")
        estimator = model.named_steps.get("model")
        return preprocessor, estimator
    if hasattr(model, "base_estimator"):
        return _unwrap_pipeline(model.base_estimator)
    if hasattr(model, "base_estimator_"):
        return _unwrap_pipeline(model.base_estimator_)
    if hasattr(model, "calibrated_classifiers_"):
        return _unwrap_pipeline(model.calibrated_classifiers_[0].estimator)
    raise ValueError("Unable to unwrap model pipeline for SHAP")


def explain_stability(sample: Dict[str, Any], artifacts_dir: str, top_k: int = 5) -> Dict[str, Any]:
    model_path = os.path.join(artifacts_dir, "stability_classifier.pkl")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Missing artifact: {model_path}")

    model = joblib.load(model_path)
    preprocessor, estimator = _unwrap_pipeline(model)

    df = pd.DataFrame([sample])
    ts_col = find_column(df.columns.tolist(), ["timestamp", "time", "date"])
    if ts_col:
        df = parse_timestamp(df, ts_col)
        df = add_time_features(df, ts_col)
        df = df.drop(columns=[ts_col])

    if preprocessor is None or estimator is None:
        raise ValueError("Model pipeline missing preprocessor or estimator")

    X_transformed = preprocessor.transform(df)
    feature_names = preprocessor.get_feature_names_out().tolist()
    explainer = shap.TreeExplainer(estimator)
    shap_values = explainer.shap_values(X_transformed)

    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    values = shap_values[0]
    ranked = sorted(
        zip(feature_names, values), key=lambda x: abs(x[1]), reverse=True
    )[:top_k]

    return {"top_features": [{"feature": k, "shap_value": float(v)} for k, v in ranked]}
