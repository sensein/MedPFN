import numpy as np
import pandas as pd
import pytest
import torch

pytest.importorskip("sklearn")

from sklearn.base import clone  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402
from sklearn.utils.validation import check_is_fitted  # noqa: E402

from medpfn import SamplerConfig  # noqa: E402
from medpfn.augment import AugmentedClassifier, GeneratorCache, MedPFNSampler  # noqa: E402

FITS = []
FAST = {"config": SamplerConfig(steps=2, batch_size=4), "device": "cpu"}


class ZeroScorer:
    """Zero-gradient scorer that records the number of rows it is fitted on."""

    def fit(self, x, y, *, device, seed):
        FITS.append(len(x))
        return self

    def gradient(self, x, y):
        return torch.zeros_like(x)

    def parameters(self):
        return iter(())


def zero_scorer(checkpoint=None):
    return ZeroScorer()


@pytest.fixture
def fits(monkeypatch):
    monkeypatch.setattr(f"{__name__}.FITS", [])
    return lambda: FITS


def sampler(**kwargs):
    return MedPFNSampler(
        **{"scorer": zero_scorer, "generator_params": FAST, "random_state": 0, **kwargs}
    )


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(46, 3))
    y = np.repeat(np.array(["a", "b", "c"]), [30, 10, 6])
    x[:, 0] += (y == "b") * 2.0 - (y == "c") * 2.0
    return x, y


@pytest.mark.parametrize(
    "strategy, expected",
    [
        (0.5, {"a": 15, "b": 5, "c": 3}),
        (0.0, {"a": 0, "b": 0, "c": 0}),
        ({"c": 4}, {"a": 0, "b": 0, "c": 4}),
        ({"b": 0.5, "c": 2}, {"a": 0, "b": 5, "c": 2}),
        ("auto", {"a": 0, "b": 20, "c": 24}),
        ("not majority", {"a": 0, "b": 20, "c": 24}),
        ("all", {"a": 0, "b": 20, "c": 24}),
        ("minority", {"a": 0, "b": 0, "c": 24}),
        ("not minority", {"a": 0, "b": 20, "c": 0}),
    ],
)
def test_strategy_row_counts_and_labels(data, fits, strategy, expected):
    x, y = data
    resampler = sampler(sampling_strategy=strategy)
    x_res, y_res = resampler.fit_resample(x, y)
    total = sum(expected.values())
    assert x_res.shape == (len(x) + total, 3) and len(y_res) == len(x_res)
    np.testing.assert_array_equal(x_res[: len(x)], x)
    np.testing.assert_array_equal(y_res[: len(y)], y)
    labels, counts = np.unique(y_res[len(y) :], return_counts=True)
    assert dict(zip(labels.tolist(), counts.tolist())) == {k: v for k, v in expected.items() if v}
    assert resampler.synthetic_counts_ == expected
    assert fits() == ([len(x)] if total else [])


@pytest.mark.parametrize(
    "strategy", [-0.5, float("inf"), True, {"z": 1}, {"a": -1}, {"a": True}, "most", ["a"]]
)
def test_invalid_strategies(data, strategy):
    with pytest.raises((ValueError, TypeError)):
        sampler(sampling_strategy=strategy).fit_resample(*data)


def test_rejects_mismatched_inputs_and_reserved_parameters(data):
    x, y = data
    with pytest.raises(ValueError, match="rows"):
        sampler().fit_resample(x, y[:-1])
    with pytest.raises(ValueError, match="random_state"):
        MedPFNSampler(generator_params={"random_state": 1}).fit_resample(x, y)


def test_pandas_columns_dtypes_and_target_are_preserved(fits):
    rng = np.random.default_rng(1)
    frame = pd.DataFrame(
        {
            "age": rng.integers(20, 80, 24),
            3: rng.normal(size=24),
            "site": pd.Categorical(np.resize(["north", "south"], 24)),
        },
        index=np.arange(100, 124),
    )
    y = pd.Series(np.resize([0, 1], 24), name="outcome", index=frame.index)
    x_res, y_res = sampler(sampling_strategy=1.0, categorical_columns=["site"]).fit_resample(
        frame, y
    )
    assert list(x_res.columns) == ["age", 3, "site"]
    assert x_res.dtypes.equals(frame.dtypes)
    assert set(x_res["site"]) <= {"north", "south"}
    assert x_res["age"].between(20, 79).all()
    pd.testing.assert_frame_equal(x_res.iloc[:24], frame.reset_index(drop=True))
    assert isinstance(y_res, pd.Series) and y_res.name == "outcome" and y_res.dtype == y.dtype
    assert len(x_res) == 48 and y_res.value_counts().to_dict() == {0: 24, 1: 24}


def test_numpy_categorical_columns_are_positions(data, fits):
    x, y = data
    x = np.column_stack([x, np.resize([0.0, 1.0, 2.0], len(x))])
    x_res, _ = sampler(sampling_strategy=1.0, categorical_columns=[3]).fit_resample(x, y)
    assert set(np.unique(x_res[:, 3])) <= {0.0, 1.0, 2.0}


def test_random_state_determinism(data, fits):
    x, y = data
    first = sampler(sampling_strategy=0.5).fit_resample(x, y)
    second = sampler(sampling_strategy=0.5).fit_resample(x, y)
    np.testing.assert_array_equal(first[0], second[0])
    other = sampler(sampling_strategy=0.5, random_state=1).fit_resample(x, y)
    assert not np.array_equal(first[0], other[0])


def test_get_params_clone_round_trip():
    original = sampler(sampling_strategy={"b": 0.5}, categorical_columns=["site"])
    copy = clone(original)
    assert copy.get_params() == original.get_params()
    copy.set_params(sampling_strategy=2.0)
    assert copy.sampling_strategy == 2.0 and original.sampling_strategy == {"b": 0.5}


def test_scorer_instance_is_not_mutated(data):
    scorer = ZeroScorer()
    scorer.marker = []
    MedPFNSampler(scorer=scorer, generator_params=FAST, random_state=0).fit_resample(*data)
    assert vars(scorer) == {"marker": []}


def test_cache_fits_once_and_matches_uncached_rows(data, fits):
    x, y = data
    cache = GeneratorCache()
    large = sampler(sampling_strategy=1.0, cache=cache).fit_resample(x, y)
    small = clone(sampler(sampling_strategy=0.5, cache=cache)).fit_resample(x, y)
    assert fits() == [len(x)]
    uncached = sampler(sampling_strategy=0.5).fit_resample(x, y)
    np.testing.assert_array_equal(small[0], uncached[0])
    assert len(large[0]) == 2 * len(x)
    cache.clear()
    sampler(sampling_strategy=0.5, cache=cache).fit_resample(x, y)
    assert fits() == [len(x)] * 3


def test_cross_val_score_fits_generator_on_training_folds_only(data, fits):
    x, y = data
    folds = StratifiedKFold(3)
    model = AugmentedClassifier(LogisticRegression(), sampler(sampling_strategy=1.0))
    scores = cross_val_score(model, x, y, cv=folds)
    assert len(scores) == 3
    assert fits() == [len(train) for train, _ in folds.split(x, y)]


def test_grid_search_over_ratio_with_cache(data, fits):
    x, y = data
    folds = StratifiedKFold(3)
    model = AugmentedClassifier(LogisticRegression(), sampler(cache=GeneratorCache()))
    search = GridSearchCV(model, {"sampler__sampling_strategy": [0.0, 0.5, 1.0]}, cv=folds)
    search.fit(x, y)
    assert search.best_params_["sampler__sampling_strategy"] in {0.0, 0.5, 1.0}
    expected = [len(train) for train, _ in folds.split(x, y)]
    if search.best_params_["sampler__sampling_strategy"]:
        expected.append(len(x))
    assert fits() == expected


def test_augmented_classifier_delegates_and_weights(data, fits):
    x, y = data
    model = AugmentedClassifier(LogisticRegression(), sampler(sampling_strategy=1.0))
    with pytest.raises(Exception, match="not fitted"):
        check_is_fitted(model)
    model.fit(x, y)
    check_is_fitted(model)
    assert list(model.classes_) == ["a", "b", "c"]
    assert model.predict_proba(x).shape == (len(x), 3)
    assert model.decision_function(x).shape == (len(x), 3)
    assert model.predict(x).shape == (len(x),)
    assert fits() == [len(x)]
    assert not hasattr(AugmentedClassifier(DecisionTreeClassifier()), "decision_function")

    recorded = {}

    class Recording(LogisticRegression):
        def fit(self, X, y, sample_weight=None):
            recorded["weight"] = sample_weight
            return super().fit(X, y, sample_weight=sample_weight)

    weighted = AugmentedClassifier(
        Recording(), sampler(sampling_strategy=0.5), synthetic_weight=0.25
    )
    weighted.fit(x, y, sample_weight=np.full(len(x), 2.0))
    weight = recorded["weight"]
    assert len(weight) == len(x) + 23
    assert (weight[: len(x)] == 2.0).all() and (weight[len(x) :] == 0.25).all()


def test_imblearn_pipeline(data, fits):
    pipeline = pytest.importorskip("imblearn.pipeline")
    x, y = data
    model = pipeline.Pipeline(
        [("augment", sampler(sampling_strategy="auto")), ("model", LogisticRegression())]
    )
    folds = StratifiedKFold(3)
    assert len(cross_val_score(model, x, y, cv=folds)) == 3
    assert fits() == [len(train) for train, _ in folds.split(x, y)]
    assert model.fit(x, y).predict(x).shape == (len(x),)


def test_tabicl_backed_augmentation(data):
    pytest.importorskip("tabicl")
    from medpfn import TabICLScorer

    x, y = data
    resampler = MedPFNSampler(
        {"c": 4},
        scorer=TabICLScorer(n_estimators=2),
        generator_params=FAST,
        random_state=0,
    )
    x_res, y_res = resampler.fit_resample(x, y)
    assert x_res.shape == (len(x) + 4, 3) and list(y_res[len(y) :]) == ["c"] * 4
    assert np.isfinite(x_res).all()
