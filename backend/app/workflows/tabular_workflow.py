"""Orchestration for shared tabular training preparation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import pandas as pd

from app.core import eda as eda_core
from app.core import model_selector as model_selector_core
from app.core import preprocessing as preprocessing_core
from app.core.preprocessing import IntelligentPreprocessor
from app.schemas.preprocessing import PreprocessingConfig


@dataclass(frozen=True)
class PreparedTrainingData:
    """Prepared training inputs and an unfitted preprocessing blueprint."""

    X: pd.DataFrame
    y: pd.Series
    target_operations: list[dict[str, Any]]
    preprocessor: IntelligentPreprocessor
    preprocessing_operations: list[dict[str, Any]]
    preprocessing_config: dict[str, Any]


class TabularWorkflow:
    """Coordinate existing tabular preparation operations without persistence."""

    def detect_target_column(
        self,
        df: pd.DataFrame,
        explicit_target: str | None = None,
    ) -> dict[str, Any]:
        return model_selector_core.detect_target_column(
            df,
            explicit_target=explicit_target,
        )

    def run_eda(
        self,
        df: pd.DataFrame,
        target: str | None = None,
        task_type: str | None = None,
    ) -> dict[str, Any]:
        return eda_core.run_eda(df, target=target, task_type=task_type)

    def prepare_training_data(
        self,
        df: pd.DataFrame,
        target: str,
        preprocessing_config: dict[str, Any] | PreprocessingConfig | None = None,
        *,
        before_preprocessor_build: Callable[[pd.DataFrame, pd.Series], None] | None = None,
    ) -> PreparedTrainingData:
        normalized_config = preprocessing_core.normalize_preprocessing_config(
            preprocessing_config
        )
        X, y, target_operations = preprocessing_core.prepare_xy_for_training(
            df, target
        )

        # Adapters can preserve side-effect ordering without moving persistence here.
        if before_preprocessor_build is not None:
            before_preprocessor_build(X, y)

        preprocessor, preprocessing_operations = (
            preprocessing_core.build_preprocessor(X, normalized_config)
        )
        return PreparedTrainingData(
            X=X,
            y=y,
            target_operations=target_operations,
            preprocessor=preprocessor,
            preprocessing_operations=preprocessing_operations,
            preprocessing_config=normalized_config,
        )
