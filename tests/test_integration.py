"""Opt-in correctness checks with toy inputs and a local v2.5 checkpoint."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from medpfn import MedPFNGenerator, SamplerConfig


@pytest.mark.integration
@pytest.mark.parametrize("classes", [2, 13])
def test_real_v25_frozen_gradients_and_generation(classes):
    checkpoint = os.environ.get("MEDPFN_TEST_CHECKPOINT")
    if not checkpoint:
        pytest.skip("set MEDPFN_TEST_CHECKPOINT to a local v2.5 classifier checkpoint")
    assert Path(checkpoint).is_file()
    rng = np.random.default_rng(9)
    n = classes * 4
    data = pd.DataFrame(rng.normal(size=(n, 4)), columns=["a", "b", "c", "d"])
    data["category"] = np.resize(["left", "right"], n)
    data["target"] = np.arange(n) % classes
    config = SamplerConfig(steps=2, batch_size=4)
    with MedPFNGenerator(
        config=config, checkpoint=checkpoint, device=os.environ.get("MEDPFN_TEST_DEVICE", "cpu")
    ) as generator:
        generator.fit(data, target="target")
        assert all(not p.requires_grad for p in generator._score.parameters())
        query = torch.tensor(generator._x[:4], device=generator.device_)
        labels = torch.tensor(generator._y[:4], device=generator.device_)
        gradient = generator._score.gradient(query, labels)
        assert torch.isfinite(gradient).all() and gradient.abs().max() > 0
        single = torch.cat(
            [generator._score.gradient(query[i : i + 1], labels[i : i + 1]) for i in range(4)]
        )
        torch.testing.assert_close(gradient, single, atol=1e-4, rtol=1e-3)
        output = generator.sample(8, class_balance="balanced", random_state=11)
        assert output.shape == (8, data.shape[1])
        assert output.dtypes.equals(data.dtypes)
        assert set(output["target"]) <= set(data["target"])
        assert all(not p.requires_grad for p in generator._score.parameters())
