"""Sampling settings; model selection is fixed to TabPFN v2.5."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class SamplerConfig:
    """Settings in the standardized numerical / one-hot encoded feature space.

    ``regularization=None`` means 1 / encoded feature dimension. ``noise_multiplier``
    multiplies sqrt(2 * step_size), and therefore changes the sampling temperature.
    Bootstrap initialization and tempered noise are optional practical adjustments.
    """

    steps: int = 800
    step_size: float = 0.001
    regularization: float | None = None
    covariance_floor: float = 0.001
    initialization: str = "gaussian"
    noise_multiplier: float = 1.0
    bootstrap_jitter: float = 0.01
    batch_size: int = 128
    enforce_bounds: bool = True

    def __post_init__(self):
        for key in ["steps", "batch_size"]:
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        for key in ["step_size", "covariance_floor"]:
            value = getattr(self, key)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{key} must be finite and positive")
        for key in ["noise_multiplier", "bootstrap_jitter"]:
            value = getattr(self, key)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{key} must be finite and nonnegative")
        if self.regularization is not None:
            value = self.regularization
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError("regularization must be finite and nonnegative, or None")
        if self.initialization not in {"gaussian", "class_gaussian", "bootstrap"}:
            raise ValueError("initialization must be gaussian, class_gaussian, or bootstrap")
        if not isinstance(self.enforce_bounds, bool):
            raise TypeError("enforce_bounds must be boolean")
