"""TabICL-specific checks; the checkpoint is fetched by tabicl on first use."""

import numpy as np
import pytest
import torch

pytest.importorskip("tabicl")

from medpfn import TabICLScorer  # noqa: E402

N_ESTIMATORS = 2  # one member per normalization method ("none", "power")


def _data(rng, n=120, d=5, classes=3):
    x = rng.normal(size=(n, d)).astype(np.float32)
    x[:, 1] = np.abs(x[:, 1]) ** 1.5  # skewed column so the power transform is not identity
    y = (x[:, 0] + 0.5 * x[:, 2] > 0).astype(np.int64) + (x[:, 3] > 1).astype(np.int64)
    return x, np.minimum(y, classes - 1)


@pytest.fixture(scope="module")
def fitted():
    x, y = _data(np.random.default_rng(0))
    scorer = TabICLScorer(n_estimators=N_ESTIMATORS)
    return scorer.fit(x, y, device=torch.device("cpu"), seed=0), x, y


def test_log_prob_matches_predict_proba(fitted):
    scorer, x, _ = fitted
    query = np.random.default_rng(1).normal(size=(6, x.shape[1])).astype(np.float32)
    expected = np.log(scorer.classifier_.predict_proba(query))
    tensor = torch.tensor(query)
    for label in range(expected.shape[1]):
        labels = torch.full((len(query),), label)
        got = scorer.log_prob(tensor, labels).detach().numpy()
        np.testing.assert_allclose(got, expected[:, label], atol=1e-4)


def test_gradient_matches_central_differences(fitted):
    scorer, x, _ = fitted
    query = torch.tensor(np.random.default_rng(2).normal(size=(4, x.shape[1])), dtype=torch.float32)
    labels = torch.tensor([0, 1, 2, 1])
    gradient = scorer.gradient(query, labels).double()
    step = 1e-3  # log p varies on ~5e-3 scales; float32 rounding dominates below 1e-4
    numeric = torch.zeros_like(gradient)
    for j in range(query.shape[1]):
        offset = torch.zeros_like(query)
        offset[:, j] = step
        up = scorer.log_prob(query + offset, labels).detach().double()
        down = scorer.log_prob(query - offset, labels).detach().double()
        numeric[:, j] = (up - down) / (2 * step)
    cosine = torch.nn.functional.cosine_similarity(gradient, numeric, dim=1)
    assert (cosine > 0.99).all(), cosine
    torch.testing.assert_close(gradient, numeric, atol=2e-2, rtol=5e-2)


def test_rejects_nondifferentiable_normalization():
    with pytest.raises(ValueError, match="norm_methods"):
        TabICLScorer(norm_methods=["quantile"])
