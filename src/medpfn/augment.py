"""Training-set augmentation for scikit-learn and imbalanced-learn pipelines."""

import copy
import math
import numbers
from collections.abc import Mapping

import numpy as np
import pandas as pd

try:
    import joblib
    from sklearn.base import BaseEstimator, ClassifierMixin, clone
    from sklearn.utils import check_random_state
    from sklearn.utils.metaestimators import available_if
except ImportError as error:  # pragma: no cover
    raise ImportError(
        "medpfn.augment needs the sklearn extra: pip install 'medpfn[sklearn]'"
    ) from error

from .generator import MedPFNGenerator
from .scorers import Scorer

TARGET = "y"  # internal target name; predictors are renamed x0, x1, ...
STRATEGIES = ("auto", "all", "minority", "not minority", "not majority")


def _count(value, real, label):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"synthetic amount for {label!r} must be a number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"synthetic amount for {label!r} must be finite and nonnegative")
    return int(value) if isinstance(value, numbers.Integral) else round(value * real)


def synthetic_counts(strategy, y) -> dict:
    """Synthetic rows per class for ``strategy`` given training labels ``y``."""
    classes, real = np.unique(y, return_counts=True)
    classes = classes.tolist()
    if isinstance(strategy, str):
        if strategy not in STRATEGIES:
            raise ValueError(f"sampling_strategy must be a number, a dict, or one of {STRATEGIES}")
        targeted = {
            "auto": real < real.max(),
            "not majority": real < real.max(),
            "all": np.ones(len(real), dtype=bool),
            "minority": real == real.min(),
            "not minority": real > real.min(),
        }[strategy]
        return {c: int(real.max() - n) if t else 0 for c, n, t in zip(classes, real, targeted)}
    if isinstance(strategy, Mapping):
        unknown = set(strategy) - set(classes)
        if unknown:
            raise ValueError(
                f"sampling_strategy names unknown classes: {sorted(map(repr, unknown))}"
            )
        return {c: _count(strategy[c], n, c) if c in strategy else 0 for c, n in zip(classes, real)}
    if isinstance(strategy, numbers.Real) and not isinstance(strategy, bool):
        return {c: _count(strategy, n, c) for c, n in zip(classes, real)}
    raise TypeError("sampling_strategy must be a number, a dict, or a strategy name")


class _Draws:
    """A fitted generator and its synthetic rows, drawn in seeded per-class chunks."""

    def __init__(self, generator):
        self.generator = generator
        self.chunks = {}

    def take(self, counts, seed):
        size = self.generator.config.batch_size
        frames = []
        for index, (label, n) in enumerate(counts.items()):
            for chunk in range(math.ceil(n / size)):
                if (index, chunk) not in self.chunks:
                    state = int(np.random.SeedSequence([seed, index, chunk]).generate_state(1)[0])
                    self.chunks[index, chunk] = self.generator.sample(
                        size, class_counts={label: size}, random_state=state
                    )
                frames.append(self.chunks[index, chunk].iloc[: n - chunk * size])
        return pd.concat(frames, ignore_index=True)


class GeneratorCache:
    """Fitted generators and their synthetic rows, shared by every clone of a sampler.

    Keyed on the training data, ``categorical_columns``, generator settings and seed, so
    a ``sampling_strategy`` grid fits one generator per training fold. Copies and clones
    share one cache; it is not shared across processes (``n_jobs``). Reuse needs an integer
    ``random_state`` and picklable settings. ``clear()`` releases the held generators and rows.
    """

    def __init__(self):
        self._entries = {}

    def draws(self, key, fitted):
        """Return the entry for ``key``, building it with ``fitted()`` on a miss."""
        if key not in self._entries:
            self._entries[key] = fitted()
        return self._entries[key]

    def __deepcopy__(self, memo):
        return self

    def __len__(self):
        return len(self._entries)

    def clear(self):
        for entry in self._entries.values():
            entry.generator.close()
        self._entries.clear()


class MedPFNSampler(BaseEstimator):
    """imbalanced-learn compatible over-sampler that appends MedPFN synthetic rows.

    ``fit_resample(X, y)`` fits a ``MedPFNGenerator`` on ``X, y`` and returns the input
    rows followed by the synthetic rows. ``sampling_strategy`` sets the synthetic rows
    per class: a number ``r`` adds ``round(r * n_c)`` to every class ``c``; a dict maps
    classes to a row count (int) or a multiple of that class's rows (float); a name
    ("auto" = "not majority", "all", "minority", "not minority") tops the named classes
    up to the majority count. ``scorer`` and ``generator_params`` (other
    ``MedPFNGenerator`` arguments) configure the generator. ``categorical_columns`` are
    column labels (positions for arrays). ``cache`` is an optional ``GeneratorCache``.
    """

    def __init__(
        self,
        sampling_strategy="auto",
        *,
        scorer="tabpfn",
        generator_params=None,
        categorical_columns=None,
        random_state=None,
        cache=None,
    ):
        self.sampling_strategy = sampling_strategy
        self.scorer = scorer
        self.generator_params = generator_params
        self.categorical_columns = categorical_columns
        self.random_state = random_state
        self.cache = cache

    def fit_resample(self, X, y):
        """Return ``X, y`` followed by the synthetic rows, in the input container types."""
        frame = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X))
        labels = y.to_numpy() if isinstance(y, pd.Series) else np.asarray(y)
        if frame.ndim != 2 or labels.ndim != 1 or len(frame) != len(labels):
            raise ValueError("X must be 2-D and y 1-D with the same number of rows")
        params = dict(self.generator_params or {})
        if "random_state" in params or "scorer" in params:
            raise ValueError("set random_state and scorer on the sampler, not in generator_params")
        names = [f"x{i}" for i in range(frame.shape[1])]
        categorical = [names[frame.columns.get_loc(c)] for c in (self.categorical_columns or [])]
        frame = frame.set_axis(names, axis=1).reset_index(drop=True)
        frame[TARGET] = labels
        counts = synthetic_counts(self.sampling_strategy, labels)
        self.synthetic_counts_ = counts
        random_state = self.random_state
        seed = (
            int(random_state)
            if isinstance(random_state, numbers.Integral)
            else int(check_random_state(random_state).randint(np.iinfo(np.int32).max))
        )
        if not any(counts.values()):
            synthetic = frame.iloc[:0]
        else:
            scorer = copy.deepcopy(self.scorer) if isinstance(self.scorer, Scorer) else self.scorer
            settings = {**params, "scorer": scorer, "random_state": seed}

            def fitted():
                generator = MedPFNGenerator(**settings)
                return _Draws(generator.fit(frame, target=TARGET, categorical_columns=categorical))

            if self.cache is None:
                draws = fitted()
                synthetic = draws.take(counts, seed)
                draws.generator.close()
            else:
                key = joblib.hash((frame, categorical, settings))
                synthetic = self.cache.draws(key, fitted).take(counts, seed)
        if isinstance(X, pd.DataFrame):
            x_new = synthetic[names].set_axis(X.columns, axis=1)
            x_res = pd.concat([X.reset_index(drop=True), x_new], ignore_index=True)
        else:
            x = np.asarray(X)
            x_res = np.concatenate([x, synthetic[names].to_numpy(dtype=x.dtype)])
        y_new = synthetic[TARGET].to_numpy(dtype=labels.dtype)
        if isinstance(y, pd.Series):
            y_res = pd.Series(np.concatenate([labels, y_new]), name=y.name, dtype=y.dtype)
        else:
            y_res = np.concatenate([labels, y_new])
        return x_res, y_res


def _estimator_has(attribute):
    return lambda self: hasattr(self.estimator, attribute)


class AugmentedClassifier(ClassifierMixin, BaseEstimator):
    """Fit a clone of ``estimator`` on ``sampler.fit_resample(X, y)``; predict unaugmented.

    ``sampler`` defaults to ``MedPFNSampler()``; any sampler whose output starts with the
    input rows works. ``synthetic_weight`` sets the ``sample_weight`` of synthetic rows
    (real rows keep theirs, default 1); ``None`` passes no weight unless one is given.
    """

    def __init__(self, estimator, sampler=None, *, synthetic_weight=None):
        self.estimator = estimator
        self.sampler = sampler
        self.synthetic_weight = synthetic_weight

    def fit(self, X, y, **fit_params):
        """Resample ``X, y`` and fit a clone of ``estimator``; returns self."""
        self.sampler_ = clone(MedPFNSampler() if self.sampler is None else self.sampler)
        x_res, y_res = self.sampler_.fit_resample(X, y)
        n_real, n_synthetic = len(y), len(y_res) - len(y)
        if n_synthetic < 0:
            raise ValueError("sampler must return the input rows followed by any new rows")
        weight = fit_params.pop("sample_weight", None)
        if weight is not None or self.synthetic_weight is not None:
            real = np.ones(n_real) if weight is None else np.asarray(weight, dtype=float)
            synthetic = 1.0 if self.synthetic_weight is None else float(self.synthetic_weight)
            fit_params["sample_weight"] = np.concatenate([real, np.full(n_synthetic, synthetic)])
        self.estimator_ = clone(self.estimator).fit(x_res, y_res, **fit_params)
        return self

    @property
    def classes_(self):
        return self.estimator_.classes_

    def predict(self, X):
        return self.estimator_.predict(X)

    @available_if(_estimator_has("predict_proba"))
    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    @available_if(_estimator_has("predict_log_proba"))
    def predict_log_proba(self, X):
        return self.estimator_.predict_log_proba(X)

    @available_if(_estimator_has("decision_function"))
    def decision_function(self, X):
        return self.estimator_.decision_function(X)


__all__ = ["AugmentedClassifier", "GeneratorCache", "MedPFNSampler", "synthetic_counts"]
