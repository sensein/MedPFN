# API guide

## `MedPFNGenerator`

```python
MedPFNGenerator(
    config=None,  # SamplerConfig(), if omitted
    device="auto",  # CUDA if available, otherwise CPU; "mps" is accepted
    random_state=42,
    checkpoint=None,  # upstream v2.5 loading; optional trusted local path
    max_context_rows=1024,
    scorer="tabpfn",  # registered name, factory (checkpoint=None) -> Scorer, or Scorer
    prior=None,  # GaussianPrior or callable (x, y) -> GaussianPrior; None means sample mean/covariance
)
```

Names and factories receive `checkpoint` and build a fresh scorer per fit; a
`Scorer` instance cannot be combined with `checkpoint`. A `Scorer` implements
`fit(x, y, *, device, seed)`, `gradient(x, y)` and `parameters()` on the
encoded table. `"tabpfn"` (`TabPFNScorer`, extra `tabpfn`) and `"tabicl"`
(`TabICLScorer`, extra `tabicl`, see [tabicl.md](tabicl.md)) are registered;
`register_scorer(name, factory)` adds others and `available_scorers()` lists them. A callable `prior` receives
the encoded training rows and integer class codes.

`fit(data, target=..., categorical_columns=None)` accepts a pandas DataFrame
with at least two rows, one predictor and two observed target classes. The
input is not mutated. Column names must be unique strings. Datetime,
timedelta and complex predictors need explicit conversion before fitting.
Integer predictors outside the exact float64 range must be rescaled or declared
categorical. Numerically coded categories should be listed explicitly.
The encoded table may contain at most 2,000 varying features, including one-hot
columns; high-cardinality identifiers should be removed before fitting.

`sample(n_rows, class_balance='empirical', class_counts=None,
random_state=None, progress=None)` returns a DataFrame in original units and
column order. `class_balance='balanced'` allocates approximately equal counts;
`class_counts` overrides this with exact counts whose sum must equal `n_rows`.
Its keys are original target values, not encoded class IDs. Zero-row requests
return an empty table with the fitted schema.

An explicit sampling `random_state` restarts that call's random stream. When
omitted, successive calls advance the generator's stream. Reproducibility
requires the same checkpoint, input order, configuration, batch size, device and
dependency versions. Use one generator per worker; concurrent calls on one fitted object
are not supported.

`progress(done, total)` is an optional per-step callback. Sampling requires
input gradients, so call both `fit` and `sample` outside `torch.inference_mode()`.

`close()` releases references to fitted data and models and invalidates the
fit. The context manager calls this automatically. Refit before sampling again.
There is intentionally no fitted-context export function.

After fitting, `classes_`, `n_context_rows_`, `n_features_encoded_`,
`regularization_`, `effective_step_size_` and `device_` describe the fitted
configuration. Treat all fitted state as potentially sensitive.

## Practical settings

```python
from medpfn import SamplerConfig

config = SamplerConfig(
    initialization="class_gaussian",
    steps=800,
    step_size=0.001,
    noise_multiplier=1.0,
    batch_size=64,
)
```

Reduce batch size and context size for limited memory. For large tables,
consider a training-only representative context rather than assuming that
backbone prediction size limits imply equally sized gradient-sampling workloads.
No checkpoint is downloaded by `medpfn doctor` or `--help`.

## Troubleshooting

- **Model access:** use the upstream setup flow or provide a local v2.5
  classifier checkpoint. Model access is separate from installing this wrapper.
- **CUDA unavailable:** install the appropriate PyTorch build, or choose CPU.
- **Out of memory:** reduce `batch_size` and/or `max_context_rows`.
- **Nonfinite sampling:** inspect input scales and reduce step size or noise.
- **Missing target:** label or remove those training rows before fitting.
- **Unknown categories:** sampling only emits training-observed categories.
- **Existing output:** use a new filename or explicitly pass `--overwrite`.
