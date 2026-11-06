"""Training-only encoding and reconstruction of pandas table columns."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_complex_dtype,
    is_datetime64_any_dtype,
    is_integer_dtype,
    is_numeric_dtype,
    is_timedelta64_dtype,
)


@dataclass
class Column:
    name: str
    dtype: object
    kind: str
    start: int
    width: int
    mean: float = 0.0
    scale: float = 1.0
    low: float = 0.0
    high: float = 0.0
    levels: list | None = None
    fill: object = None
    all_missing: bool = False


class TableSchema:
    def fit_transform(self, frame: pd.DataFrame, categorical_columns=None):
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame")
        if not frame.columns.is_unique or not all(isinstance(c, str) for c in frame.columns):
            raise ValueError("column names must be unique strings")
        if isinstance(categorical_columns, str):
            raise TypeError("categorical_columns must be a sequence of names, not a string")
        categorical = set([] if categorical_columns is None else categorical_columns)
        unknown = categorical - set(frame.columns)
        if unknown:
            raise ValueError(f"unknown categorical columns: {sorted(unknown)}")
        self.columns = []
        blocks = []
        offset = 0
        for name in frame:
            series = frame[name]
            if is_complex_dtype(series):
                raise ValueError(f"complex column {name!r} is unsupported")
            if is_datetime64_any_dtype(series) or is_timedelta64_dtype(series):
                raise ValueError(f"convert datetime/timedelta column {name!r} before fitting")
            numeric = (
                is_numeric_dtype(series) and not is_bool_dtype(series) and name not in categorical
            )
            if numeric:
                if is_integer_dtype(series) and any(abs(int(v)) > 2**53 for v in series.dropna()):
                    raise ValueError(
                        f"integer values in {name!r} exceed exact float64 range; "
                        "rescale or declare categorical"
                    )
                values = series.to_numpy(dtype=np.float64, na_value=np.nan)
                if np.isinf(values).any():
                    raise ValueError(f"column {name!r} contains infinity")
                observed = values[~np.isnan(values)]
                mean = float(observed.mean()) if len(observed) else 0.0
                filled = np.where(np.isnan(values), mean, values)
                scale = float(filled.std())
                width = int(scale > 0)
                if offset + width > 2000:
                    raise ValueError("encoded table exceeds the v2.5 limit of 2000 features")
                spec = Column(
                    name,
                    series.dtype,
                    "numeric",
                    offset,
                    width,
                    mean=mean,
                    scale=scale if width else 1.0,
                    low=float(observed.min()) if len(observed) else 0.0,
                    high=float(observed.max()) if len(observed) else 0.0,
                    all_missing=not len(observed),
                )
                if width:
                    blocks.append(((filled - mean) / scale)[:, None])
            else:
                observed = series.dropna()
                try:
                    levels = list(pd.unique(observed))
                    fill = observed.value_counts().index[0] if len(observed) else None
                except TypeError as error:
                    raise ValueError(f"column {name!r} must contain scalar categories") from error
                width = len(levels) if len(levels) > 1 else 0
                if offset + width > 2000:
                    raise ValueError(
                        "encoded table exceeds the v2.5 limit of 2000 features; "
                        "remove identifiers or reduce categorical cardinality"
                    )
                spec = Column(
                    name,
                    series.dtype,
                    "categorical",
                    offset,
                    width,
                    levels=levels,
                    fill=fill,
                    all_missing=not len(levels),
                )
                if width:
                    lookup = {value: i for i, value in enumerate(levels)}
                    filled = series.astype(object).where(series.notna(), fill)
                    indices = np.array([lookup[value] for value in filled], dtype=int)
                    block = np.zeros((len(frame), width), dtype=np.float32)
                    block[np.arange(len(frame)), indices] = 1
                    blocks.append(block)
            self.columns.append(spec)
            offset += spec.width
        self.dimension = offset
        result = np.concatenate(blocks, axis=1) if blocks else np.empty((len(frame), 0))
        result = result.astype(np.float32)
        if not np.isfinite(result).all():
            raise ValueError("features overflow float32 after encoding; rescale the input")
        return result

    def decode(self, x: np.ndarray, *, enforce_bounds: bool):
        if x.ndim != 2 or x.shape[1] != self.dimension or not np.isfinite(x).all():
            raise ValueError("invalid encoded samples")
        data = {}
        n = len(x)
        for spec in self.columns:
            if spec.all_missing:
                # Nullable and numpy dtypes have different missing-value sentinels.
                values = pd.Series([pd.NA] * n)
                try:
                    data[spec.name] = values.astype(spec.dtype)
                except (TypeError, ValueError):
                    data[spec.name] = pd.Series([np.nan] * n, dtype=spec.dtype)
                continue
            if spec.kind == "numeric":
                values = (
                    x[:, spec.start].astype(np.float64) * spec.scale + spec.mean
                    if spec.width
                    else np.full(n, spec.mean)
                )
                if enforce_bounds:
                    values = np.clip(values, spec.low, spec.high)
                if is_integer_dtype(spec.dtype):
                    values = np.rint(values)
                    limits = np.iinfo(getattr(spec.dtype, "numpy_dtype", spec.dtype))
                    low, high = float(limits.min), float(limits.max)
                    if int(low) < int(limits.min):
                        low = np.nextafter(low, np.inf)
                    if int(high) > int(limits.max):
                        high = np.nextafter(high, -np.inf)
                    values = np.clip(values, low, high)
                try:
                    data[spec.name] = pd.Series(values, dtype=spec.dtype)
                except (TypeError, ValueError, OverflowError) as error:
                    raise ValueError(f"cannot restore numeric dtype for {spec.name!r}") from error
            else:
                if spec.width:
                    codes = x[:, spec.start : spec.start + spec.width].argmax(axis=1)
                    values = [spec.levels[i] for i in codes]
                else:
                    values = [spec.fill] * n
                data[spec.name] = pd.Series(values, dtype=spec.dtype)
        return pd.DataFrame(data, columns=[c.name for c in self.columns])
