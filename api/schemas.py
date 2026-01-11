from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, root_validator


class PredictRequest(BaseModel):
    sample: Optional[Dict[str, Any]] = None
    samples: Optional[List[Dict[str, Any]]] = None

    @root_validator(pre=True)
    def check_samples(cls, values):
        sample = values.get("sample")
        samples = values.get("samples")
        if sample is None and samples is None:
            raise ValueError("Provide either 'sample' or 'samples'")
        return values

    def to_samples(self) -> List[Dict[str, Any]]:
        if self.samples is not None:
            return self.samples
        return [self.sample] if self.sample is not None else []


class PredictionItem(BaseModel):
    timestamp: Optional[str] = None
    bus_id: Optional[str] = None
    prediction: float
    probability: Optional[float] = None


class PredictResponse(BaseModel):
    predictions: List[PredictionItem]


class ExplainResponse(BaseModel):
    top_features: List[Dict[str, Any]]
