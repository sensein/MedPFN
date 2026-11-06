import numpy as np
import pandas as pd
import pytest
import torch

from medpfn import MedPFNGenerator, SamplerConfig
from medpfn._backend import select_context


@pytest.mark.parametrize("initialization", ["gaussian", "class_gaussian", "bootstrap"])
def test_sampling_domains_counts_reproducibility_and_rng(table, fake_score, initialization):
    original = table.copy(deep=True)
    config = SamplerConfig(steps=3, batch_size=4, initialization=initialization)
    state = torch.get_rng_state().clone()
    model = MedPFNGenerator(config=config, device="cpu").fit(table, target="outcome")
    progress = []
    first = model.sample(
        9,
        class_counts={"yes": 7, "no": 2},
        random_state=5,
        progress=lambda done, total: progress.append((done, total)),
    )
    second = model.sample(9, class_counts={"yes": 7, "no": 2}, random_state=5)
    pd.testing.assert_frame_equal(first, second)
    pd.testing.assert_frame_equal(table, original)
    assert first["outcome"].value_counts().to_dict() == {"yes": 7, "no": 2}
    assert first.dtypes.equals(table.dtypes)
    assert progress[-1] == (9, 9)
    assert torch.equal(state, torch.get_rng_state())
    assert model.effective_step_size_ <= config.step_size
    empty = model.sample(0)
    assert empty.shape == (0, table.shape[1])
    assert empty.dtypes.equals(table.dtypes)
    model.close()
    assert model._x is None and model._mean is None
    with pytest.raises(RuntimeError, match="fit"):
        model.sample(1)


def test_constant_schema_needs_no_model_or_download(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("constant tables must not load weights")

    monkeypatch.setattr("medpfn.generator.ScoreNode", forbidden)
    frame = pd.DataFrame({"x": [4, 4, 4, 4], "label": [0, 1, 0, 1]})
    with MedPFNGenerator(device="cpu") as model:
        model.fit(frame, target="label")
        result = model.sample(6, class_balance="balanced")
        assert result["x"].eq(4).all()
        assert result["label"].value_counts().to_dict() == {0: 3, 1: 3}


def test_invalid_sampling_calls(table, fake_score):
    model = MedPFNGenerator(config=SamplerConfig(steps=1), device="cpu")
    with pytest.raises(RuntimeError):
        model.sample(1)
    model.fit(table, target="outcome")
    for options in [
        {"class_balance": "unknown"},
        {"class_counts": {"unknown": 1}},
        {"class_counts": {"yes": 2}},
    ]:
        with pytest.raises(ValueError):
            model.sample(1, **options)
    with pytest.raises(ValueError):
        model.sample(-1)
    with torch.inference_mode(), pytest.raises(RuntimeError, match="gradients"):
        model.sample(1)


def test_invalid_fits(table, fake_score):
    model = MedPFNGenerator(device="cpu")
    missing = table.copy()
    missing.loc[0, "outcome"] = np.nan
    with pytest.raises(ValueError, match="missing"):
        model.fit(missing, target="outcome")
    with pytest.raises(ValueError, match="two classes"):
        model.fit(pd.DataFrame({"x": [1, 2], "y": [0, 0]}), target="y")
    with pytest.raises(ValueError, match="target column"):
        model.fit(table, target="absent")


def test_context_subsampling_preserves_singleton_class():
    y = np.array([0] * 99 + [1])
    first = select_context(y, 5, np.random.default_rng(2))
    second = select_context(y, 5, np.random.default_rng(2))
    np.testing.assert_array_equal(first, second)
    assert len(first) == 5 and 99 in first
    with pytest.raises(ValueError):
        select_context(np.arange(5), 4, np.random.default_rng(2))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"steps": 0},
        {"steps": True},
        {"batch_size": 0},
        {"step_size": float("nan")},
        {"noise_multiplier": -1},
        {"covariance_floor": 0},
        {"regularization": -1},
        {"initialization": "unknown"},
        {"step_size": True},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        SamplerConfig(**kwargs)
