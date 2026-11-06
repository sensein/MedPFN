"""Synthetic tabular data generation with frozen TabPFN v2.5."""

from .config import SamplerConfig
from .generator import MedPFNGenerator

__all__ = ["MedPFNGenerator", "SamplerConfig"]
__version__ = "0.1.0"
