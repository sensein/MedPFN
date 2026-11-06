import numpy as np
import pandas as pd
import pytest

from medpfn._schema import TableSchema


def test_schema_restores_domains_dtypes_and_constants(table):
    features = table.drop(columns="outcome")
    schema = TableSchema()
    x = schema.fit_transform(features)
    decoded = schema.decode(x, enforce_bounds=True)
    assert list(decoded) == list(features)
    assert decoded.dtypes.equals(features.dtypes)
    assert decoded["constant"].eq(7).all()
    assert decoded["missing"].isna().all()
    assert set(decoded["group"].unique()) <= {"a", "b"}
    assert decoded["count"].between(1, 3).all()
    np.testing.assert_allclose(decoded["value"], features["value"], atol=1e-6)


def test_numeric_categorical_override_and_projection():
    frame = pd.DataFrame({"code": [1, 2, 1, 2], "x": [0.0, 1.0, 2.0, 3.0]})
    schema = TableSchema()
    x = schema.fit_transform(frame, ["code"])
    x[:] = 100
    decoded = schema.decode(x, enforce_bounds=True)
    assert set(decoded["code"]) <= {1, 2}
    assert decoded["x"].eq(3).all()


@pytest.mark.parametrize(
    "frame",
    [
        pd.DataFrame({"x": [0.0, np.inf]}),
        pd.DataFrame({"x": [1 + 1j, 2 + 1j]}),
        pd.DataFrame({"x": pd.date_range("2025-01-01", periods=2)}),
        pd.DataFrame({"x": [2**60, 2**60 + 1]}),
    ],
)
def test_unsupported_numeric_inputs_are_rejected(frame):
    with pytest.raises(ValueError):
        TableSchema().fit_transform(frame)


def test_unknown_category_column_is_rejected():
    with pytest.raises(ValueError, match="unknown categorical"):
        TableSchema().fit_transform(pd.DataFrame({"x": [1, 2]}), ["absent"])


def test_cardinality_limit_is_checked_before_one_hot_allocation():
    frame = pd.DataFrame({"category": [f"c{i}" for i in range(2001)]})
    with pytest.raises(ValueError, match="2000 features"):
        TableSchema().fit_transform(frame)


def test_unbounded_large_integer_output_does_not_wrap():
    frame = pd.DataFrame({"unsigned": pd.Series([1, 2, 3], dtype="uint64")})
    schema = TableSchema()
    schema.fit_transform(frame)
    decoded = schema.decode(np.array([[1e30]], dtype=np.float32), enforce_bounds=False)
    assert int(decoded.unsigned.iloc[0]) > 2**63


def test_pandas_index_categorical_argument():
    frame = pd.DataFrame({"code": [1, 2, 1, 2]})
    schema = TableSchema()
    encoded = schema.fit_transform(frame, frame.columns)
    assert encoded.shape == (4, 2)
