"""Scorer contract for every registered backend that is installed and has weights."""

import importlib.util
import os

import numpy as np
import pandas as pd
import pytest
import torch

from medpfn import MedPFNGenerator, SamplerConfig, Scorer, make_scorer

# backend name -> (package, environment variable naming a required local checkpoint)
BACKENDS = {"tabpfn": ("tabpfn", "MEDPFN_TEST_CHECKPOINT"), "tabicl": ("tabicl", None)}


def _checkpoint(name):
    package, variable = BACKENDS[name]
    if importlib.util.find_spec(package) is None:
        pytest.skip(f"install the {name} extra")
    if variable is None:
        return None
    if not os.environ.get(variable):
        pytest.skip(f"set {variable} to a local {name} checkpoint")
    return os.environ[variable]


def _table(rng, n=60):
    frame = pd.DataFrame(rng.normal(size=(n, 4)), columns=list("abcd"))
    frame.loc[rng.random(n) < 0.1, "b"] = np.nan
    frame["group"] = np.resize(["left", "right"], n)
    frame["label"] = (frame["a"] + frame["c"] > 0).astype(int) + (frame["d"] > 1).astype(int)
    return frame


@pytest.fixture(params=sorted(BACKENDS))
def backend(request):
    return request.param, _checkpoint(request.param)


def test_scorer_contract(backend):
    name, checkpoint = backend
    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, 4)).astype(np.float32)
    y = (x[:, 0] > 0).astype(np.int64)
    scorer = make_scorer(name, checkpoint=checkpoint).fit(x, y, device=torch.device("cpu"), seed=0)
    assert isinstance(scorer, Scorer)
    assert all(not p.requires_grad for p in scorer.parameters())
    query, labels = torch.tensor(x[:4] + 0.1), torch.tensor(y[:4])
    gradient = scorer.gradient(query, labels)
    assert gradient.shape == query.shape
    assert torch.isfinite(gradient).all() and gradient.abs().max() > 0
    single = torch.cat([scorer.gradient(query[i : i + 1], labels[i : i + 1]) for i in range(4)])
    torch.testing.assert_close(gradient, single, atol=1e-4, rtol=1e-3)


def test_generation_end_to_end(backend):
    name, checkpoint = backend
    frame = _table(np.random.default_rng(4))
    config = SamplerConfig(steps=3, batch_size=8)
    with MedPFNGenerator(
        config=config, device="cpu", scorer=name, checkpoint=checkpoint
    ) as generator:
        generator.fit(frame, target="label")
        output = generator.sample(10, class_balance="balanced", random_state=3)
    assert output.shape == (10, frame.shape[1])
    assert output.dtypes.equals(frame.dtypes)
    assert set(output["label"]) <= set(frame["label"])
    assert output.drop(columns="label").notna().all().all()
