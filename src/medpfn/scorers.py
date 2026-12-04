"""Score functions d log p(y | x, D) / dx that drive the Langevin sampler."""

from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
import torch

from ._backend import ScoreNode
from ._tabicl import TabICLScorer


@runtime_checkable
class Scorer(Protocol):
    """A frozen classifier's input gradient of log p(y | x, D) in the encoded space.

    ``fit`` receives the encoded context rows and integer class codes; ``gradient``
    receives a float tensor batch on the fitted device and class codes, and returns
    a tensor of the same shape; ``parameters`` yields the frozen model parameters.
    """

    def fit(self, x: np.ndarray, y: np.ndarray, *, device: torch.device, seed: int) -> "Scorer": ...

    def gradient(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor: ...

    def parameters(self) -> Iterator[torch.nn.Parameter]: ...


class TabPFNScorer:
    """Frozen TabPFN v2.5 scorer; needs the ``tabpfn`` extra.

    ``checkpoint`` is an optional local v2.5 classifier checkpoint path.
    """

    def __init__(self, checkpoint: str | Path | None = None):
        self.checkpoint = checkpoint
        self._node = None

    def fit(self, x, y, *, device, seed):
        self._node = ScoreNode(x, y, device=device, checkpoint=self.checkpoint, seed=seed)
        return self

    def gradient(self, x, y):
        return self._node.gradient(x, y)

    def parameters(self):
        return self._node.parameters() if self._node is not None else iter(())


_REGISTRY: dict[str, Callable[..., Scorer]] = {"tabpfn": TabPFNScorer, "tabicl": TabICLScorer}


def available_scorers() -> Mapping[str, Callable[..., Scorer]]:
    """Registered scorer names and their factories."""
    return dict(_REGISTRY)


def register_scorer(name: str, factory: Callable[..., Scorer]) -> None:
    """Register ``factory(checkpoint=None) -> Scorer`` under ``name``."""
    if name in _REGISTRY:
        raise ValueError(f"scorer {name!r} is already registered")
    _REGISTRY[name] = factory


def make_scorer(
    spec: "str | Callable[..., Scorer]", checkpoint: str | Path | None = None
) -> Scorer:
    """Build a scorer from a registered name or a factory, passing ``checkpoint``."""
    if isinstance(spec, str):
        if spec not in _REGISTRY:
            raise ValueError(f"unknown scorer {spec!r}; choose from {sorted(_REGISTRY)}")
        spec = _REGISTRY[spec]
    scorer = spec(checkpoint=checkpoint)
    if not isinstance(scorer, Scorer):
        raise TypeError("scorer factory must return a Scorer (fit, gradient, parameters)")
    return scorer


__all__ = [
    "Scorer",
    "TabICLScorer",
    "TabPFNScorer",
    "available_scorers",
    "make_scorer",
    "register_scorer",
]
