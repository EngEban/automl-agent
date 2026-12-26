"""Validated user-configurable preprocessing choices."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class PreprocessingConfig(BaseModel):
    """Optional overrides for the existing leakage-safe feature pipeline."""

    model_config = ConfigDict(extra="forbid")

    numeric_imputation: Literal["median", "mean", "most_frequent", "constant"] | None = None
    numeric_fill_value: float | None = None
    numeric_missing_indicator: bool | None = None
    categorical_imputation: Literal["most_frequent", "constant"] | None = None
    categorical_fill_value: str | None = None
    categorical_missing_indicator: bool | None = None
    scaling: Literal["automatic", "standard", "none"] | None = None
    categorical_unknown_handling: Literal["infrequent_if_exist", "ignore"] | None = None
    rare_threshold: float | None = Field(default=None, gt=0, le=1)
    max_categories: int | None = Field(default=None, ge=2, le=500)
    keep_identifier_columns: bool | None = None

    @model_validator(mode="after")
    def validate_fill_values(self):
        if self.numeric_fill_value is not None and self.numeric_imputation != "constant":
            raise ValueError(
                "numeric_fill_value is valid only when numeric_imputation is 'constant'."
            )
        if self.categorical_fill_value is not None and self.categorical_imputation != "constant":
            raise ValueError(
                "categorical_fill_value is valid only when categorical_imputation is 'constant'."
            )
        if self.numeric_imputation == "constant" and self.numeric_fill_value is None:
            raise ValueError(
                "numeric_fill_value is required when numeric_imputation is 'constant'."
            )
        if self.categorical_imputation == "constant" and self.categorical_fill_value is None:
            raise ValueError(
                "categorical_fill_value is required when categorical_imputation is 'constant'."
            )
        return self
