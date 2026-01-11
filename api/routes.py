from __future__ import annotations

import os
from typing import List

import pandas as pd
from fastapi import APIRouter, HTTPException

from api.schemas import PredictRequest, PredictResponse, ExplainResponse
from inference.pipeline import ModelRegistry, predict_load, predict_renewables, predict_classification
from inference.explain import explain_stability


router = APIRouter()
ARTIFACTS_DIR = os.getenv("ARTIFACTS_DIR", "./artifacts")
REGISTRY = ModelRegistry(ARTIFACTS_DIR)


def _to_response(df: pd.DataFrame, ts_col: str, bus_col: str, include_proba: bool) -> PredictResponse:
    items = []
    for _, row in df.iterrows():
        item = {
            "timestamp": str(row.get(ts_col)) if ts_col in df.columns else None,
            "bus_id": str(row.get(bus_col)) if bus_col in df.columns else None,
            "prediction": float(row["prediction"]),
        }
        if include_proba and "probability" in df.columns:
            item["probability"] = float(row["probability"])
        items.append(item)
    return PredictResponse(predictions=items)


@router.post("/predict/load", response_model=PredictResponse)
def predict_load_endpoint(req: PredictRequest):
    try:
        df = pd.DataFrame(req.to_samples())
        result = predict_load(df, REGISTRY)
        ts_col = next((c for c in result.columns if "time" in c.lower()), None) or "Timestamp"
        bus_col = next((c for c in result.columns if "bus" in c.lower()), None) or "Bus_ID"
        return _to_response(result, ts_col, bus_col, include_proba=False)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/predict/renewables", response_model=PredictResponse)
def predict_renewables_endpoint(req: PredictRequest, target: str):
    try:
        df = pd.DataFrame(req.to_samples())
        result = predict_renewables(df, REGISTRY, target=target)
        ts_col = next((c for c in result.columns if "time" in c.lower()), None) or "Timestamp"
        bus_col = next((c for c in result.columns if "bus" in c.lower()), None) or "Bus_ID"
        return _to_response(result, ts_col, bus_col, include_proba=False)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/predict/stability", response_model=PredictResponse)
def predict_stability_endpoint(req: PredictRequest):
    try:
        df = pd.DataFrame(req.to_samples())
        result = predict_classification(df, REGISTRY, task="stability")
        ts_col = next((c for c in result.columns if "time" in c.lower()), None) or "Timestamp"
        bus_col = next((c for c in result.columns if "bus" in c.lower()), None) or "Bus_ID"
        return _to_response(result, ts_col, bus_col, include_proba=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/predict/fault", response_model=PredictResponse)
def predict_fault_endpoint(req: PredictRequest):
    try:
        df = pd.DataFrame(req.to_samples())
        result = predict_classification(df, REGISTRY, task="fault")
        ts_col = next((c for c in result.columns if "time" in c.lower()), None) or "Timestamp"
        bus_col = next((c for c in result.columns if "bus" in c.lower()), None) or "Bus_ID"
        return _to_response(result, ts_col, bus_col, include_proba=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/explain/stability", response_model=ExplainResponse)
def explain_stability_endpoint(req: PredictRequest):
    try:
        sample = req.to_samples()[0]
        result = explain_stability(sample, ARTIFACTS_DIR, top_k=5)
        return ExplainResponse(**result)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
