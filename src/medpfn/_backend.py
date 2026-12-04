"""Frozen v2.5 scores through TabPFN's differentiable tensor API.

No installed package files are patched. A hierarchy extends the ten-class head.
"""

import math
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch


class ScoreNode:
    def __init__(self, x, y, *, device, checkpoint, seed):
        self.device = device
        self.classes = np.unique(y)
        self.children = []
        self.classifier = None
        self.active = np.flatnonzero(np.ptp(x, axis=0) > 1e-7)
        if len(self.active):
            _, unique = np.unique(x[:, self.active], axis=1, return_index=True)
            self.active = self.active[np.sort(unique)]
        self.indices = torch.tensor(self.active, device=device, dtype=torch.long)
        self.lookup = {int(c): i for i, c in enumerate(self.classes)}
        if len(self.classes) <= 1 or not len(self.active):
            return
        if len(self.classes) > 10:
            size = max(10, math.ceil(len(self.classes) / 10))
            partitions = [self.classes[i : i + size] for i in range(0, len(self.classes), size)]
            self.lookup = {int(c): i for i, group in enumerate(partitions) for c in group}
            local_y = np.array([self.lookup[int(c)] for c in y])
            for i, group in enumerate(partitions):
                mask = np.isin(y, group)
                self.children.append(
                    ScoreNode(
                        x[mask], y[mask], device=device, checkpoint=checkpoint, seed=seed + i + 1
                    )
                )
        else:
            local_y = np.array([self.lookup[int(c)] for c in y])
        try:
            from tabpfn import TabPFNClassifier
            from tabpfn.constants import ModelVersion
        except ImportError as error:
            raise ImportError(
                "TabPFNScorer needs the tabpfn extra: pip install 'medpfn[tabpfn]'"
            ) from error

        if version("tabpfn") != "9.2.0":
            raise RuntimeError("This release requires tabpfn==9.2.0; reinstall medpfn dependencies")
        options = dict(
            n_estimators=1,
            device=str(device),
            random_state=seed,
            differentiable_input=True,
            inference_precision=torch.float32,
            softmax_temperature=1.0,
            memory_saving_mode=False,
            inference_config={"FINGERPRINT_FEATURE": False, "POLYNOMIAL_FEATURES": "no"},
        )
        if checkpoint is not None:
            options["model_path"] = Path(checkpoint)
        devices = (
            [device.index if device.index is not None else torch.cuda.current_device()]
            if device.type == "cuda"
            else []
        )
        with torch.random.fork_rng(devices=devices):
            self.classifier = TabPFNClassifier.create_default_for_version(
                ModelVersion.V2_5, **options
            )
            tx = torch.tensor(x[:, self.active].copy(), device=device, dtype=torch.float32)
            ty = torch.tensor(local_y, device=device, dtype=torch.long)
            self.classifier.fit_with_differentiable_input(tx, ty)
        for model in self.classifier.models_:
            if type(model).__module__ != "tabpfn.architectures.tabpfn_v2_5":
                raise ValueError("checkpoint must contain a TabPFN v2.5 model")
            model.eval()
            for parameter in model.parameters():
                parameter.requires_grad_(False)

    def gradient(self, x, y):
        result = torch.zeros_like(x)
        if self.classifier is None:
            return result
        local_y = torch.tensor(
            [self.lookup[int(c)] for c in y.detach().cpu().tolist()],
            device=self.device,
            dtype=torch.long,
        )
        with torch.enable_grad():
            query = x.detach().requires_grad_(True)
            # The explicit output-shape flag is compatible with gradients because
            # differentiable_input=True disables the engine's torch.inference_mode.
            logits = self.classifier.forward(
                query.index_select(1, self.indices), use_inference_mode=True, return_logits=True
            )
            score = logits.log_softmax(-1).gather(1, local_y[:, None]).sum()
            result = torch.autograd.grad(score, query)[0].detach()
        for i, child in enumerate(self.children):
            mask = torch.where(local_y == i)[0]
            if len(mask):
                result[mask] += child.gradient(x[mask], y[mask])
        return result

    def parameters(self):
        if self.classifier is not None:
            for model in self.classifier.models_:
                yield from model.parameters()
        for child in self.children:
            yield from child.parameters()


def select_context(y, limit, rng):
    if len(y) <= limit:
        return np.arange(len(y))
    classes = np.unique(y)
    if len(classes) > limit:
        raise ValueError("max_context_rows must be at least the number of target classes")
    mandatory = np.array([rng.choice(np.flatnonzero(y == c)) for c in classes])
    remainder = np.setdiff1d(np.arange(len(y)), mandatory)
    extra = rng.choice(remainder, size=limit - len(mandatory), replace=False)
    return np.sort(np.concatenate([mandatory, extra]))
