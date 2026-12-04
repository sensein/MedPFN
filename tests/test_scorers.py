import numpy as np
import pandas as pd
import pytest
import torch

from medpfn import (
    GaussianPrior,
    MedPFNGenerator,
    SamplerConfig,
    Scorer,
    TabICLScorer,
    TabPFNScorer,
    available_scorers,
    make_scorer,
    register_scorer,
)


class RecordingScorer:
    """Zero-score scorer that records how the generator drives it."""

    def __init__(self):
        self.fits = []
        self.calls = 0

    def fit(self, x, y, *, device, seed):
        self.fits.append((x.copy(), y.copy(), device, seed))
        return self

    def gradient(self, x, y):
        self.calls += 1
        return torch.zeros_like(x)

    def parameters(self):
        return iter(())


@pytest.fixture
def numeric_table():
    rng = np.random.default_rng(3)
    frame = pd.DataFrame(rng.normal(size=(40, 3)), columns=["a", "b", "c"])
    frame["label"] = np.arange(40) % 2
    return frame


def test_scorers_satisfy_protocol():
    assert isinstance(RecordingScorer(), Scorer)
    assert isinstance(TabPFNScorer(), Scorer)


def test_generator_fits_and_drives_injected_scorer(numeric_table):
    scorer = RecordingScorer()
    config = SamplerConfig(steps=3, batch_size=4)
    generator = MedPFNGenerator(config=config, device="cpu", random_state=7, scorer=scorer)
    generator.fit(numeric_table, target="label")
    ((x, y, device, seed),) = scorer.fits
    assert x.shape == (40, 3) and set(y) == {0, 1}
    assert device == torch.device("cpu") and seed == 7
    generator.sample(8)
    assert scorer.calls == 2 * config.steps


def test_scorer_instance_and_checkpoint_are_exclusive(tmp_path):
    with pytest.raises(ValueError, match="checkpoint"):
        MedPFNGenerator(scorer=RecordingScorer(), checkpoint=tmp_path / "x.ckpt")
    with pytest.raises(TypeError, match="Scorer"):
        MedPFNGenerator(scorer=object())
    with pytest.raises(ValueError, match="unknown scorer"):
        MedPFNGenerator(scorer="absent")


def test_registry_names_and_checkpoint_forwarding(tmp_path):
    assert {"tabpfn", "tabicl"} <= set(available_scorers())
    assert isinstance(make_scorer("tabicl"), TabICLScorer)
    pfn = make_scorer("tabpfn", checkpoint=tmp_path / "v25.ckpt")
    assert isinstance(pfn, TabPFNScorer) and pfn.checkpoint == tmp_path / "v25.ckpt"
    assert make_scorer("tabicl", checkpoint="m.ckpt").options["model_path"] == "m.ckpt"


def test_registered_and_callable_scorers_are_built_per_fit(numeric_table, monkeypatch):
    built = []

    def factory(checkpoint=None):
        built.append(checkpoint)
        return RecordingScorer()

    monkeypatch.setattr("medpfn.scorers._REGISTRY", dict(available_scorers()))
    register_scorer("recording", factory)
    with pytest.raises(ValueError, match="already registered"):
        register_scorer("recording", factory)
    for spec in ["recording", factory]:
        generator = MedPFNGenerator(device="cpu", scorer=spec)
        generator.fit(numeric_table, target="label").fit(numeric_table, target="label")
        assert isinstance(generator._score, RecordingScorer)
    assert built == [None] * 4


def test_default_scorer_is_tabpfn(numeric_table, fake_score):
    generator = MedPFNGenerator(config=SamplerConfig(steps=1), device="cpu")
    generator.fit(numeric_table, target="label")
    assert isinstance(generator._score, TabPFNScorer)
    generator.close()
    assert generator._score is None


def test_default_prior_is_floored_sample_covariance(numeric_table):
    config = SamplerConfig()
    generator = MedPFNGenerator(config=config, device="cpu", scorer=RecordingScorer())
    generator.fit(numeric_table, target="label")
    x = generator._x
    values, vectors = np.linalg.eigh(np.cov(x, rowvar=False))
    values = np.maximum(values, config.covariance_floor * values.mean())
    np.testing.assert_array_equal(generator._mu.numpy(), x.mean(0))
    np.testing.assert_allclose(
        generator._precision.numpy(), (vectors / values) @ vectors.T, rtol=1e-5, atol=1e-6
    )


def test_injected_prior_sets_mean_and_precision(numeric_table):
    seen = []

    def prior(x, y):
        seen.append((x.shape, y.shape))
        return GaussianPrior(mean=np.full(x.shape[1], 5.0), covariance=np.eye(x.shape[1]))

    generator = MedPFNGenerator(device="cpu", scorer=RecordingScorer(), prior=prior)
    generator.fit(numeric_table, target="label")
    assert seen == [((40, 3), (40,))]
    np.testing.assert_allclose(generator._mu.cpu().numpy(), 5.0)
    np.testing.assert_allclose(generator._precision.cpu().numpy(), np.eye(3), atol=1e-6)


@pytest.mark.parametrize(
    "prior",
    [
        GaussianPrior(mean=np.zeros(2), covariance=np.eye(2)),
        GaussianPrior(mean=np.zeros(3), covariance=-np.eye(3)),
        GaussianPrior(mean=np.full(3, np.nan), covariance=np.eye(3)),
        GaussianPrior(mean=np.zeros(3), covariance=np.triu(np.ones((3, 3)))),
    ],
)
def test_invalid_prior_rejected(numeric_table, prior):
    generator = MedPFNGenerator(device="cpu", scorer=RecordingScorer(), prior=prior)
    with pytest.raises(ValueError, match="prior"):
        generator.fit(numeric_table, target="label")


def test_fit_once_then_sample_any_classes_repeatedly(numeric_table):
    scorer = RecordingScorer()
    config = SamplerConfig(steps=2, batch_size=4)
    generator = MedPFNGenerator(config=config, device="cpu", scorer=scorer)
    generator.fit(numeric_table, target="label")
    only_ones = generator.sample(5, class_counts={1: 5}, random_state=1)
    mixed = generator.sample(6, class_counts={0: 2, 1: 4}, random_state=2)
    again = generator.sample(5, class_counts={1: 5}, random_state=1)
    assert len(scorer.fits) == 1
    assert only_ones["label"].eq(1).all()
    assert mixed["label"].value_counts().to_dict() == {1: 4, 0: 2}
    pd.testing.assert_frame_equal(only_ones, again)
