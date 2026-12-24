"""Strict configuration for training-pipeline feature selection."""
from __future__ import annotations

from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator


FeatureSelectionMethod = Literal[
    "variance_filter",
    "correlation_filter",
    "mutual_information",
    "univariate_test",
    "chi2",
    "extra_trees",
    "l1_model",
    "rfe",
    "sfs",
]


class FeatureSelectionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    method: FeatureSelectionMethod
    threshold: float | None = Field(default=None, ge=0, le=1_000_000_000_000)
    top_k: int | None = Field(default=None, ge=1, le=300)
    min_features: int = Field(default=1, ge=1, le=300)
    n_estimators: int | None = Field(default=None, ge=10, le=200)
    alpha: float | None = Field(default=None, gt=0, le=1000)
    C: float | None = Field(default=None, gt=0, le=1000)
    max_iter: int | None = Field(default=None, ge=100, le=20000)
    direction: Literal["forward", "backward"] | None = None
    # RFE step follows scikit-learn semantics: a fraction in (0, 1) removes that
    # share of features per cycle; a whole number >= 1 removes that many features.
    # The upper bound of 100 keeps a single cycle from eliminating more than a
    # third of the 300-feature scoring ceiling at once.
    step: float | None = Field(default=None, gt=0, le=100)

    @model_validator(mode="after")
    def validate_method_parameters(self):
        if self.method == "variance_filter":
            if self.threshold is None:
                object.__setattr__(self, "threshold", 0.0)
            if self.top_k is not None or self.n_estimators is not None:
                raise ValueError("variance_filter accepts threshold and min_features only.")
        elif self.method == "correlation_filter":
            if self.threshold is None:
                object.__setattr__(self, "threshold", 0.95)
            elif self.threshold > 1:
                raise ValueError("correlation_filter threshold must be between 0 and 1.")
            if self.n_estimators is not None:
                raise ValueError("correlation_filter does not accept n_estimators.")
        elif self.method in {"mutual_information", "univariate_test", "chi2"}:
            if self.top_k is None:
                raise ValueError(f"{self.method} requires top_k.")
            if self.threshold is not None or self.n_estimators is not None:
                raise ValueError(f"{self.method} accepts top_k and min_features only.")
        elif self.method == "extra_trees":
            if self.top_k is None:
                raise ValueError("extra_trees requires top_k.")
            if self.threshold is not None:
                raise ValueError("extra_trees does not accept threshold.")
            if self.n_estimators is None:
                object.__setattr__(self, "n_estimators", 50)
        elif self.method == "l1_model":
            if self.top_k is None:
                raise ValueError("l1_model requires top_k.")
            if self.threshold is not None or self.n_estimators is not None:
                raise ValueError(
                    "l1_model accepts top_k, min_features, alpha, C, and max_iter only."
                )
        elif self.method == "rfe":
            if self.top_k is None:
                raise ValueError("rfe requires top_k.")
            if self.threshold is not None or self.n_estimators is not None:
                raise ValueError("rfe accepts top_k, min_features, and step only.")
            if (
                self.step is not None
                and self.step >= 1
                and float(self.step) != int(self.step)
            ):
                raise ValueError(
                    "rfe step must be a fraction below 1 or a whole number of "
                    "features to remove per cycle."
                )
        elif self.method == "sfs":
            if self.top_k is None:
                raise ValueError("sfs requires top_k.")
            if self.direction is None:
                object.__setattr__(self, "direction", "forward")
            if self.threshold is not None or self.n_estimators is not None:
                raise ValueError("sfs accepts top_k and direction only.")
            if self.min_features != 1:
                raise ValueError("sfs accepts top_k and direction only.")

        if self.method != "l1_model" and (
            self.alpha is not None or self.C is not None or self.max_iter is not None
        ):
            raise ValueError(f"{self.method} does not accept alpha, C, or max_iter.")

        if self.method != "rfe" and self.step is not None:
            raise ValueError(f"{self.method} does not accept step.")

        if self.method != "sfs" and self.direction is not None:
            raise ValueError(f"{self.method} does not accept direction.")

        if self.top_k is not None and self.min_features > self.top_k:
            raise ValueError("min_features cannot exceed top_k.")
        return self


class ManualFeatureSelectionRequest(BaseModel):
    """A manual proposal using the existing selector configuration contract."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["manual"]
    config: FeatureSelectionConfig


class AutoFeatureSelectionRequest(BaseModel):
    """Request the versioned Melyron policy to propose a selector."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["auto"]


FeatureSelectionRequest = Annotated[
    Union[ManualFeatureSelectionRequest, AutoFeatureSelectionRequest],
    Field(discriminator="mode"),
]
