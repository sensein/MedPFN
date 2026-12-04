"""Synthetic tabular data generation guided by a frozen tabular foundation model."""

from .config import SamplerConfig
from .generator import MedPFNGenerator
from .prior import GaussianPrior
from .scorers import (
    Scorer,
    TabICLScorer,
    TabPFNScorer,
    available_scorers,
    make_scorer,
    register_scorer,
)

__all__ = [
    "GaussianPrior",
    "MedPFNGenerator",
    "SamplerConfig",
    "Scorer",
    "TabICLScorer",
    "TabPFNScorer",
    "available_scorers",
    "make_scorer",
    "register_scorer",
]
__version__ = "0.1.0"
