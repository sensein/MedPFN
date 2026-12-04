"""Gaussian prior for the sampler's Mahalanobis penalty and Gaussian initialization."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GaussianPrior:
    """Mean ``(d,)`` and symmetric positive semidefinite covariance ``(d, d)`` in encoded space.

    The sampler floors covariance eigenvalues by ``SamplerConfig.covariance_floor``.
    """

    mean: np.ndarray
    covariance: np.ndarray

    @classmethod
    def empirical(cls, x: np.ndarray, y: np.ndarray) -> "GaussianPrior":
        """Sample mean and covariance of the encoded training rows (the default prior)."""
        return cls(x.mean(0), np.atleast_2d(np.cov(x, rowvar=False)).astype(np.float64))

    def validated(self, dimension: int) -> "GaussianPrior":
        """Return float64 copies, or raise ValueError for a wrong shape or invalid covariance."""
        mean = np.asarray(self.mean, dtype=np.float64)
        covariance = np.asarray(self.covariance, dtype=np.float64)
        if mean.shape != (dimension,) or covariance.shape != (dimension, dimension):
            raise ValueError(
                f"prior must have mean ({dimension},) and covariance ({dimension}, {dimension})"
            )
        if not (np.isfinite(mean).all() and np.isfinite(covariance).all()):
            raise ValueError("prior mean and covariance must be finite")
        if not np.allclose(covariance, covariance.T):
            raise ValueError("prior covariance must be symmetric")
        values = np.linalg.eigvalsh(covariance)
        if values.min() < -1e-8 * max(1.0, abs(values).max()):  # float64 round-off tolerance
            raise ValueError("prior covariance must be positive semidefinite")
        return GaussianPrior(mean, covariance)
