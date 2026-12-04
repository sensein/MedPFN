"""Public DataFrame API for local synthetic table generation."""

import math
import numbers
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ._backend import select_context
from ._schema import TableSchema
from .config import SamplerConfig
from .prior import GaussianPrior
from .scorers import Scorer, available_scorers, make_scorer


def _integer(value, name, *, minimum=0):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


class MedPFNGenerator:
    """Fit on a private training table and sample a synthetic table of the same schema.

    ``scorer`` supplies d log p(y | x, D) / dx: a registered name ("tabpfn", the
    default TabPFN v2.5, or "tabicl"), a factory ``(checkpoint=None) -> Scorer``, or a
    Scorer instance. Names and factories receive ``checkpoint`` and are built per fit.
    ``prior`` is a GaussianPrior or a callable ``(x, y) -> GaussianPrior`` on the
    encoded training rows (default: their sample mean and covariance).
    Numerical means, imputation, categories and covariance use only the table
    passed to fit. No model, input table or generated table is uploaded by this wrapper.
    """

    def __init__(
        self,
        *,
        config: SamplerConfig | None = None,
        device: str = "auto",
        random_state: int = 42,
        checkpoint: str | Path | None = None,
        max_context_rows: int = 1024,
        scorer: str | Scorer | Callable[..., Scorer] = "tabpfn",
        prior: GaussianPrior | Callable[[np.ndarray, np.ndarray], GaussianPrior] | None = None,
    ):
        self.config = config if config is not None else SamplerConfig()
        if not isinstance(self.config, SamplerConfig):
            raise TypeError("config must be a SamplerConfig")
        self.device = device
        self.random_state = _integer(random_state, "random_state")
        self.checkpoint = checkpoint
        self.max_context_rows = _integer(max_context_rows, "max_context_rows", minimum=2)
        if isinstance(scorer, Scorer):
            if checkpoint is not None:
                raise ValueError("checkpoint applies to scorer names and factories, not instances")
        elif isinstance(scorer, str):
            if scorer not in available_scorers():
                raise ValueError(
                    f"unknown scorer {scorer!r}; choose from {sorted(available_scorers())}"
                )
        elif not callable(scorer):
            raise TypeError(
                "scorer must be a registered name, a Scorer, or a factory returning one"
            )
        self.scorer = scorer
        self.prior = GaussianPrior.empirical if prior is None else prior
        self._fitted = False

    def fit(self, data: pd.DataFrame, *, target: str, categorical_columns=None):
        """Learn schema, statistics and a frozen score from training rows only.

        Explicit categorical_columns can include numerically coded categories.
        Missing targets are rejected; feature missing values are mean/mode imputed.
        """
        self.close()
        if torch.is_inference_mode_enabled():
            raise RuntimeError(
                "fit() needs a gradient-compatible context; exit torch.inference_mode()"
            )
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame")
        if not data.columns.is_unique or not all(isinstance(c, str) for c in data.columns):
            raise ValueError("column names must be unique strings")
        if target not in data.columns:
            raise ValueError(f"target column {target!r} is missing")
        if len(data) < 2 or len(data.columns) < 2:
            raise ValueError("provide at least two rows and one predictor column")
        if data[target].isna().any():
            raise ValueError("target contains missing values; remove or label those rows first")
        if isinstance(categorical_columns, str):
            raise TypeError("categorical_columns must be a sequence of names, not a string")
        categorical_columns = [] if categorical_columns is None else list(categorical_columns)
        if target in categorical_columns:
            raise ValueError("categorical_columns describes predictors, not the target")
        y, classes = pd.factorize(data[target], sort=False)
        if len(classes) < 2:
            raise ValueError("target must contain at least two classes")
        self.classes_ = np.asarray(classes)
        self.target_ = target
        self._target_dtype = data[target].dtype
        self._column_order = list(data.columns)
        self._schema = TableSchema()
        self._x = self._schema.fit_transform(data.drop(columns=[target]), categorical_columns)
        self._y = y.astype(np.int64)
        if self.device == "auto":
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(self.device)
        if device.type not in {"cpu", "cuda", "mps"}:
            raise ValueError("device must be auto, cpu, mps, cuda, or a CUDA device such as cuda:1")
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable; use device='cpu' or install CUDA-enabled PyTorch"
            )
        self.device_ = device
        if self.checkpoint is not None and not Path(self.checkpoint).is_file():
            raise FileNotFoundError(f"checkpoint file not found: {self.checkpoint}")
        self._rng = np.random.default_rng(self.random_state)
        context_limit = (
            min(self.max_context_rows, 1000) if device.type == "cpu" else self.max_context_rows
        )
        context = select_context(self._y, context_limit, np.random.default_rng(self.random_state))
        self.n_context_rows_ = len(context)
        dimension = self._x.shape[1]
        self.n_features_encoded_ = dimension
        self.regularization_ = (
            (1.0 / dimension if dimension else 0.0)
            if self.config.regularization is None
            else float(self.config.regularization)
        )
        self._score = None
        if dimension:
            prior = self.prior(self._x, self._y) if callable(self.prior) else self.prior
            if not isinstance(prior, GaussianPrior):
                raise TypeError("prior must be a GaussianPrior or return one")
            prior = prior.validated(dimension)
            covariance = prior.covariance
            values, vectors = np.linalg.eigh(covariance)
            self.covariance_floor_ = self.config.covariance_floor * max(
                float(np.trace(covariance) / dimension), 1e-6
            )
            values = np.maximum(values, self.covariance_floor_)
            self._root = (vectors * np.sqrt(values)) @ vectors.T
            self._precision = torch.tensor(
                (vectors * (1.0 / values)) @ vectors.T, dtype=torch.float32, device=device
            )
            self._mean = prior.mean.astype(self._x.dtype)
            self._mu = torch.tensor(self._mean, device=device)
            self.effective_step_size_ = self.config.step_size
            if self.regularization_ > 0:
                self.effective_step_size_ = min(
                    self.effective_step_size_, 0.5 * float(values.min()) / self.regularization_
                )
            scorer = (
                self.scorer
                if isinstance(self.scorer, Scorer)
                else make_scorer(self.scorer, checkpoint=self.checkpoint)
            )
            self._score = scorer.fit(
                self._x[context], self._y[context], device=device, seed=self.random_state
            )
        else:
            self.effective_step_size_ = self.config.step_size
        self._fitted = True
        return self

    def _labels(self, n, class_balance, class_counts, rng):
        if class_counts is not None:
            if not isinstance(class_counts, Mapping):
                raise TypeError("class_counts must map fitted target labels to row counts")
            lookup = {value: i for i, value in enumerate(self.classes_)}
            blocks = []
            for label, count in class_counts.items():
                if label not in lookup:
                    raise ValueError(f"unknown target label: {label!r}")
                blocks.append(
                    np.full(_integer(count, "class count"), lookup[label], dtype=np.int64)
                )
            labels = np.concatenate(blocks) if blocks else np.empty(0, dtype=np.int64)
            if len(labels) != n:
                raise ValueError("class_counts must sum to n_rows")
        elif class_balance == "balanced":
            labels = np.resize(rng.permutation(len(self.classes_)), n)
        elif class_balance == "empirical":
            counts = np.bincount(self._y, minlength=len(self.classes_))
            labels = rng.choice(len(counts), n, p=counts / counts.sum())
        else:
            raise ValueError("class_balance must be empirical or balanced")
        rng.shuffle(labels)
        return labels

    def _initial(self, labels, rng):
        n, dimension = len(labels), self.n_features_encoded_
        cfg = self.config
        if cfg.initialization == "bootstrap":
            indices = np.empty(n, dtype=int)
            for c in np.unique(labels):
                where = np.flatnonzero(labels == c)
                indices[where] = rng.choice(np.flatnonzero(self._y == c), len(where))
            return self._x[indices] + rng.normal(0, cfg.bootstrap_jitter, (n, dimension))
        x = rng.normal(size=(n, dimension)) @ self._root.T + self._mean
        if cfg.initialization == "class_gaussian":
            for c in np.unique(labels):
                rows = self._x[self._y == c]
                covariance = (
                    np.atleast_2d(np.cov(rows, rowvar=False))
                    if len(rows) > 1
                    else np.zeros((dimension, dimension))
                )
                values, vectors = np.linalg.eigh(covariance)
                root = (vectors * np.sqrt(np.maximum(values, self.covariance_floor_))) @ vectors.T
                mask = labels == c
                x[mask] = rng.normal(size=(mask.sum(), dimension)) @ root.T + rows.mean(0)
        return x

    def sample(
        self,
        n_rows: int,
        *,
        class_balance: str = "empirical",
        class_counts=None,
        random_state: int | None = None,
        progress=None,
    ) -> pd.DataFrame:
        """Generate rows. Optional class_counts supplies exact original-label counts.

        A fixed random_state reproduces a call with the same device, dependency
        versions, configuration and batch size. Without it, calls advance this
        object's random stream. progress(done, total) is an optional callback.
        """
        if not self._fitted:
            raise RuntimeError("call fit() before sample()")
        if torch.is_inference_mode_enabled():
            raise RuntimeError(
                "sample() needs input gradients; call it outside torch.inference_mode()"
            )
        n = _integer(n_rows, "n_rows")
        rng = (
            self._rng
            if random_state is None
            else np.random.default_rng(_integer(random_state, "random_state"))
        )
        labels = self._labels(n, class_balance, class_counts, rng)
        dimension = self.n_features_encoded_
        if n and dimension:
            cfg = self.config
            chunks = []
            eta = self.effective_step_size_
            noise_rng = torch.Generator(device=self.device_).manual_seed(
                int(rng.integers(0, 2**32))
            )
            total = math.ceil(n / cfg.batch_size) * cfg.steps
            completed = 0
            for start in range(0, n, cfg.batch_size):
                local_y = labels[start : start + cfg.batch_size]
                x = torch.tensor(
                    self._initial(local_y, rng), device=self.device_, dtype=torch.float32
                )
                y = torch.tensor(local_y, device=self.device_, dtype=torch.long)
                for _ in range(cfg.steps):
                    gradient = self._score.gradient(x, y)
                    gradient -= self.regularization_ * ((x - self._mu) @ self._precision)
                    noise = torch.randn(x.shape, generator=noise_rng, device=self.device_)
                    x = x + eta * gradient + cfg.noise_multiplier * math.sqrt(2 * eta) * noise
                    if not torch.isfinite(x).all():
                        raise FloatingPointError(
                            "sampling became nonfinite; reduce step_size or noise_multiplier"
                        )
                    completed += 1
                    if progress is not None:
                        progress(completed, total)
                chunks.append(x.detach().cpu().numpy())
            encoded = np.concatenate(chunks)
        else:
            encoded = np.empty((n, dimension), dtype=np.float32)
        frame = self._schema.decode(encoded, enforce_bounds=self.config.enforce_bounds)
        frame[self.target_] = pd.Series(self.classes_[labels], dtype=self._target_dtype)
        return frame[self._column_order]

    def close(self):
        """Release references to the fitted context and model. Refit to reuse."""
        self._score = None
        self._x = None
        self._y = None
        self._precision = None
        self._schema = None
        self._mu = None
        self._mean = None
        self._root = None
        self.classes_ = None
        self.target_ = None
        self._target_dtype = None
        self._column_order = None
        self._fitted = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
