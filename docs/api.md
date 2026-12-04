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

## Training-set augmentation

Needs the `sklearn` extra (`imblearn` for imbalanced-learn pipelines).

```python
from medpfn.augment import AugmentedClassifier, GeneratorCache, MedPFNSampler

MedPFNSampler(
    sampling_strategy="auto",  # ratio, dict, or "auto"/"not majority"/"minority"/"not minority"/"all"
    scorer="tabpfn",  # as MedPFNGenerator
    generator_params=None,  # other MedPFNGenerator arguments: config, device, checkpoint, ...
    categorical_columns=None,  # column labels; positions for arrays
    random_state=None,
    cache=None,  # GeneratorCache
)
AugmentedClassifier(estimator, sampler=None, synthetic_weight=None)
```

`MedPFNSampler.fit_resample(X, y)` follows imbalanced-learn's sampler
interface: it fits a generator on `X, y` and returns the input rows followed by
the synthetic rows, as a DataFrame and Series (index reset) or arrays to match
the input. Column labels and dtypes are kept, and the generator's schema
reconstruction and bounds apply. `sampling_strategy` sets synthetic rows per
class:

| `sampling_strategy` | Synthetic rows for class `c` with `n_c` rows |
| --- | --- |
| `r` (number) | `round(r * n_c)` for every class |
| `{c: k}` (int) | `k`; unlisted classes get none |
| `{c: r}` (float) | `round(r * n_c)`; unlisted classes get none |
| `"auto"`, `"not majority"` | up to the majority count, every other class |
| `"minority"` / `"not minority"` | up to the majority count, the smallest classes / all others |
| `"all"` | up to the majority count, every class |

`synthetic_counts_` records the resolved counts. Rows are drawn per class in
chunks of `config.batch_size`, each with its own seed derived from
`random_state`, so a smaller request returns a prefix of a larger one.

Each `fit_resample` call fits one generator, so tuning `sampling_strategy`
in `GridSearchCV` refits it per candidate and fold. A shared
`GeneratorCache()` keeps fitted generators and drawn rows keyed on the
training data, settings and seed: copies and clones share it, so a ratio grid
costs one generator fit per fold. It needs an integer `random_state`, holds
fitted private state in memory until `clear()`, and is not shared across
`n_jobs` processes.

`AugmentedClassifier.fit(X, y, **fit_params)` resamples with a clone of
`sampler` (default `MedPFNSampler()`) and fits a clone of `estimator`;
`predict`, `predict_proba`, `predict_log_proba` and `decision_function`
delegate without augmentation, and `classes_`, `estimator_` and `sampler_` are
set. `synthetic_weight` sets synthetic rows' `sample_weight`; real rows keep a
given `sample_weight` or 1. It assumes the sampler returns the input rows
first, as MedPFNSampler and imbalanced-learn's over-samplers do.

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
