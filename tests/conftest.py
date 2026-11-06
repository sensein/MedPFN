import numpy as np
import pandas as pd
import pytest
import torch


@pytest.fixture
def table():
    return pd.DataFrame(
        {
            "outcome": pd.Categorical(["yes", "no"] * 12),
            "value": np.linspace(-2.0, 2.0, 24),
            "count": pd.Series(np.resize([1, 2, 3, pd.NA], 24), dtype="Int64"),
            "group": pd.Series(np.resize(["a", "b", None], 24), dtype="string"),
            "flag": pd.Series(np.resize([True, False], 24), dtype="boolean"),
            "constant": np.full(24, 7),
            "missing": np.full(24, np.nan),
        }
    )


@pytest.fixture
def fake_score(monkeypatch):
    # A differentiable class-conditional quadratic, used only to isolate the
    # sampler, schema and CLI from network/checkpoint access in unit tests.
    class QuadraticScore:
        def __init__(self, x, y, **kwargs):
            self.means = torch.tensor(
                np.stack([x[y == c].mean(0) for c in np.unique(y)]),
                device=kwargs["device"],
                dtype=torch.float32,
            )

        def gradient(self, x, y):
            return self.means[y] - x

    monkeypatch.setattr("medpfn.generator.ScoreNode", QuadraticScore)
