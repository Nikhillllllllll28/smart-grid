from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Dict, Any


@dataclass
class ForecastConfig:
    lags: List[int] = field(default_factory=lambda: [1, 2, 3, 4, 8, 12, 24, 48])
    windows: List[int] = field(default_factory=lambda: [4, 12, 24, 48])
    train_ratio: float = 0.8
    random_state: int = 42
    model_params: Dict[str, Any] = field(
        default_factory=lambda: {
            "n_estimators": 500,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "reg_alpha": 0.0,
            "reg_lambda": 1.0,
            "objective": "reg:squarederror",
            "tree_method": "hist",
            "random_state": 42,
        }
    )


@dataclass
class ClassificationConfig:
    train_ratio: float = 0.7
    val_ratio: float = 0.1
    random_state: int = 42
    model_params: Dict[str, Any] = field(
        default_factory=lambda: {
            "n_estimators": 500,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "reg_alpha": 0.0,
            "reg_lambda": 1.0,
            "objective": "binary:logistic",
            "tree_method": "hist",
            "random_state": 42,
        }
    )


@dataclass
class PathsConfig:
    data_dir: str = "./data"
    artifacts_dir: str = "./artifacts"


FORECAST_CONFIG = ForecastConfig()
CLASSIFICATION_CONFIG = ClassificationConfig()
PATHS = PathsConfig()
