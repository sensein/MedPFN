"""TabICL score: TabICLClassifier's fitted preprocessing replayed in torch for query rows."""

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

DIFFERENTIABLE_NORMS = ("none", "power")
SCALER_CLIP = 100.0  # tabicl CustomStandardScaler clip bound


def _yeo_johnson(x, lam, pos_log, neg_log):
    """scipy.stats.yeojohnson with per-column lambdas; branch masks fixed at fit."""
    pos = x.clamp(min=0)
    neg = (-x).clamp(min=0)
    pos_out = torch.where(pos_log, torch.log1p(pos), torch.expm1(lam * torch.log1p(pos)) / lam)
    neg_out = torch.where(
        neg_log, -torch.log1p(neg), -torch.expm1((2 - lam) * torch.log1p(neg)) / (2 - lam)
    )
    return torch.where(x >= 0, pos_out, neg_out)


class _View:
    """One normalization method's preprocessing, context and ensemble members."""

    def __init__(self, preprocessor, shuffles, class_patterns, y, device):
        def t(a):
            return torch.as_tensor(np.asarray(a, dtype=np.float32), device=device)

        scaler = preprocessor.standard_scaler_
        self.mean, self.scale = t(scaler.mean_), t(scaler.scale_)
        self.power = preprocessor.normalizer_
        if self.power is not None:
            lambdas = np.asarray(self.power.lambdas_, dtype=np.float64)
            eps = np.finfo(np.float64).eps
            self.pos_log = torch.as_tensor(np.abs(lambdas) < eps, device=device)
            self.neg_log = torch.as_tensor(np.abs(lambdas - 2) <= eps, device=device)
            safe = np.where(np.abs(lambdas) < eps, 1.0, lambdas)
            safe = np.where(np.abs(lambdas - 2) <= eps, 1.0, safe)
            self.lam = t(safe)
            self.power_mean = t(self.power._scaler.mean_)
            self.power_scale = t(self.power._scaler.scale_)
        remover = preprocessor.outlier_remover_
        self.lower, self.upper = t(remover.lower_bounds_), t(remover.upper_bounds_)
        self.context = t(preprocessor.X_transformed_)
        self.shuffles = torch.as_tensor(np.asarray(shuffles), device=device, dtype=torch.long)
        self.class_patterns = [torch.as_tensor(p, device=device) for p in class_patterns]
        self.labels = torch.stack([p[y] for p in self.class_patterns]).float()

    def transform(self, x):
        x = ((x - self.mean) / self.scale).clamp(-SCALER_CLIP, SCALER_CLIP)
        if self.power is not None:
            x = _yeo_johnson(x, self.lam, self.pos_log, self.neg_log)
            x = (x - self.power_mean) / self.power_scale
        x = torch.maximum(-torch.log1p(x.abs()) + self.lower, x)
        return torch.minimum(torch.log1p(x.abs()) + self.upper, x)


def _training_forward(model, table, labels):
    """TabICL's autograd-capable forward (fit checks dropout is 0); eval mode is restored."""
    model.train()
    try:
        return model(table, labels)
    finally:
        model.eval()


class TabICLScorer:
    """Frozen TabICL (BSD-3) scorer: log p(y | x, D) and its input gradient.

    ``checkpoint`` is a local TabICL classifier checkpoint (TabICLClassifier's
    ``model_path``). Options are TabICLClassifier keyword arguments (e.g.
    ``n_estimators``, ``checkpoint_version``). ``norm_methods`` is limited to
    ``"none"`` and ``"power"``, whose transforms are differentiable.
    """

    def __init__(self, *, checkpoint=None, norm_methods=DIFFERENTIABLE_NORMS, **options):
        norm_methods = [norm_methods] if isinstance(norm_methods, str) else list(norm_methods)
        unknown = set(norm_methods) - set(DIFFERENTIABLE_NORMS)
        if unknown:
            raise ValueError(
                f"norm_methods must be among {DIFFERENTIABLE_NORMS}; got {sorted(unknown)}"
            )
        self.norm_methods = norm_methods
        self.options = options if checkpoint is None else {**options, "model_path": checkpoint}
        self.classifier_ = None

    def fit(self, x, y, *, device, seed):
        try:
            from tabicl import TabICLClassifier
        except ImportError as error:
            raise ImportError(
                "TabICLScorer needs the tabicl extra: pip install 'medpfn[tabicl]'"
            ) from error

        classifier = TabICLClassifier(
            norm_methods=self.norm_methods,
            device=str(device),
            random_state=seed,
            use_amp=False,
            kv_cache=False,
            **self.options,
        ).fit(np.asarray(x, dtype=np.float32), np.asarray(y))
        model = classifier.model_
        if classifier.n_classes_ > model.max_classes:
            raise ValueError(
                f"TabICLScorer supports at most {model.max_classes} classes; "
                f"got {classifier.n_classes_}"
            )
        if classifier.model_config_.get("dropout", 0.0) != 0.0:
            raise ValueError("TabICLScorer needs a checkpoint with dropout 0")
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        generator = classifier.ensemble_generator_
        self.device = torch.device(device)
        self.classifier_ = classifier
        self.temperature = classifier.softmax_temperature
        self.keep = torch.as_tensor(
            np.flatnonzero(generator.unique_filter_.features_to_keep_), device=self.device
        )
        lookup = np.full(int(classifier.classes_.max()) + 1, -1)
        lookup[classifier.classes_] = np.arange(classifier.n_classes_)
        self.codes = torch.as_tensor(lookup, device=self.device)
        context_y = torch.as_tensor(generator.y_, device=self.device, dtype=torch.long)
        self.views = [
            _View(
                generator.preprocessors_[method],
                generator.feature_shuffles_[method],
                generator.class_shuffles_[method],
                context_y,
                self.device,
            )
            for method in generator.ensemble_configs_
        ]
        self.n_members = sum(len(view.class_patterns) for view in self.views)
        return self

    def log_prob(self, x, y):
        """log p(y | x, D) per row for a float tensor batch ``x`` and class codes ``y``."""
        query = x.index_select(1, self.keep)
        n_classes = len(self.classifier_.classes_)
        total = 0
        model = self.classifier_.model_
        for view in self.views:
            rows = torch.cat([view.context, view.transform(query)])
            for member, pattern in enumerate(view.class_patterns):
                arguments = (model, rows[:, view.shuffles[member]][None], view.labels[member, None])
                if torch.is_grad_enabled():  # keeps one member's activations alive at a time
                    logits = checkpoint(_training_forward, *arguments, use_reentrant=False)
                else:
                    logits = _training_forward(*arguments)
                total = total + logits[0, :, :n_classes][:, pattern]
        mean = total / self.n_members
        scores = torch.log_softmax(mean / self.temperature, dim=-1)
        return scores.gather(1, self.codes[y.long()][:, None])[:, 0]

    def gradient(self, x, y):
        with torch.enable_grad():
            query = x.detach().requires_grad_(True)
            score = self.log_prob(query, y).sum()
            return torch.autograd.grad(score, query)[0].detach()

    def parameters(self):
        if self.classifier_ is None:
            return iter(())
        return self.classifier_.model_.parameters()
