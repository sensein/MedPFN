# MedPFN

Generate synthetic tabular rows locally using a frozen tabular foundation-model
classifier (**TabPFN v2.5** by default) and a Mahalanobis-regularized sampling process. MedPFN provides a pandas API and
a CSV command line, with mixed-type preprocessing, classification targets,
class-conditional sampling and schema reconstruction.

The default backbone is explicitly fixed to **model v2.5**, using the `tabpfn==9.2.0`
Python package. The package version is not the model version. Model weights are
not fine-tuned. Other backbones plug in as scorers; see [Choosing a scorer](#choosing-a-scorer).

## Install

Python 3.10 or newer is required. Install a PyTorch build suitable for your CPU
or CUDA device, then install MedPFN:

```bash
python -m pip install 'medpfn[tabpfn] @ git+https://github.com/huthvincent/MedPFN.git'
medpfn doctor
```

Each backbone is an optional extra: `tabpfn` (the default scorer) or `tabicl`.
A CUDA GPU is recommended for generation. CPU operation is supported for small
contexts. `doctor` checks the installation without downloading weights.

### Model access

Review the [official v2.5 model card and license](https://huggingface.co/Prior-Labs/tabpfn_2_5).
On first use, the upstream TabPFN loader handles model access and downloading.
For headless setup, see [Prior Labs' setup instructions](https://github.com/PriorLabs/TabPFN/tree/v9.2.0#installation--setup).

For offline use, download a trusted **v2.5 classifier** checkpoint from the
model card and supply its path with `checkpoint=` in Python or `--checkpoint`
on the command line. MedPFN does not redistribute checkpoints.

## Python

```python
import pandas as pd
from medpfn import MedPFNGenerator, SamplerConfig

# Supply training rows only. Exclude direct identifiers and other outcomes.
train = pd.read_csv("train.csv")

config = SamplerConfig(steps=800, batch_size=128)
with MedPFNGenerator(config=config, device="auto", random_state=42) as generator:
    generator.fit(train, target="outcome", categorical_columns=["group"])
    synthetic = generator.sample(1000, class_balance="balanced")

synthetic.to_csv("synthetic.csv", index=False)
```

`categorical_columns` is optional. Text, category and boolean predictors are
categorical automatically; use this argument for numerically coded categories.
The target is always treated as a classification label, including numeric labels.

To request exact original-label counts, replace the `sample` call **inside**
the context manager above with:

```python
synthetic = generator.sample(
    1000,
    class_counts={"negative": 500, "positive": 500},
    random_state=123,
)
```

Call `sample` while the generator is open. Closing the context releases its
references to the fitted data and model; fit it again before sampling further.

## Choosing a scorer

The sampler follows the input gradient of a frozen classifier's log p(y | x, D).
`scorer=` selects that classifier by registered name, factory or instance:

| `scorer` | Extra | Backbone | Weights licence |
| --- | --- | --- | --- |
| `"tabpfn"` (default) | `tabpfn` | TabPFN v2.5 | TABPFN-2.5 License v1.1 (non-commercial) |
| `"tabicl"` | `tabicl` | TabICL v2 (`tabicl==2.2.1`) | BSD-3-Clause |

```python
from medpfn import MedPFNGenerator, TabICLScorer

generator = MedPFNGenerator(scorer="tabicl")  # or scorer=TabICLScorer(n_estimators=4)
```

`checkpoint=` is passed to a named or factory scorer as its local checkpoint.
A new backbone implements the `Scorer` protocol (`fit(x, y, *, device, seed)`,
`gradient(x, y)`, `parameters()`) and can be registered with
`register_scorer(name, factory)`. `prior=` replaces the default sample mean and
covariance with a `GaussianPrior` or a callable on the encoded training rows.
The command line takes `--scorer`. TabICL usage and limits are in [docs/tabicl.md](docs/tabicl.md).

## Augmenting a training set with scikit-learn

`medpfn.augment` (extra `sklearn`; `imblearn` adds imbalanced-learn) fits the
generator on the training rows it receives and appends synthetic rows, so in a
pipeline or cross-validation only training folds are augmented.

```python
from imblearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_val_score
from medpfn.augment import AugmentedClassifier, GeneratorCache, MedPFNSampler

sampler = MedPFNSampler(sampling_strategy="auto", scorer="tabicl", random_state=0)
scores = cross_val_score(Pipeline([("augment", sampler), ("model", LogisticRegression())]), X, y)

model = AugmentedClassifier(LogisticRegression(), sampler.set_params(cache=GeneratorCache()))
search = GridSearchCV(model, {"sampler__sampling_strategy": [0.0, 0.5, 1.0]}).fit(X, y)
```

`sampling_strategy` is a synthetic:real ratio for every class, a dict of
per-class row counts (int) or ratios (float), or an imbalanced-learn name
(`"auto"`, `"not majority"`, `"minority"`, `"not minority"`, `"all"`) that tops
classes up to the majority count. Each `fit_resample` call fits one generator;
a `GeneratorCache` reuses it across clones with the same training data, so a
ratio grid costs one fit per fold. See the [API guide](docs/api.md#training-set-augmentation).

## Command line

```bash
medpfn generate \
  --input train.csv \
  --target outcome \
  --categorical group \
  --output synthetic.csv \
  --rows 1000 \
  --class-balance balanced \
  --device cuda \
  --seed 42
```

Use `--categorical` and `--drop-column` repeatedly for multiple columns. Existing
outputs are preserved unless `--overwrite` is given. The input CSV can never be
used as the output path. Only the requested synthetic CSV is written: no fitted
contexts, checkpoints or diagnostic reports are exported.

```bash
medpfn generate --help
python examples/toy_generation.py --checkpoint /path/to/v2.5-classifier.ckpt
```

The example creates toy input in memory and uses a short iteration count to
exercise the interface. It contains no clinical data or performance measurements.

## Sampling controls

The default settings use 800 steps, Gaussian initialization, unit noise
multiplier, and regularization `1 / d`, where `d` is the encoded feature
count. All settings are explicit in `SamplerConfig`:

- `step_size`: requested Langevin step; automatically capped for covariance stability.
- `regularization`: Mahalanobis coefficient, or `None` for `1 / d`; zero disables the term.
- `initialization`: `gaussian`, `class_gaussian` or `bootstrap`.
- `noise_multiplier`: scales the Gaussian noise; changing it changes the sampling temperature.
- `bootstrap_jitter`: feature-space jitter for bootstrap initialization.
- `batch_size`: number of generated rows advanced together.
- `enforce_bounds`: clip decoded numeric columns to their training ranges; defaults to `True`.

Bootstrap initialization and reduced noise can keep samples close to source
rows. They are optional adjustments, not a privacy mechanism. See
[method and data handling](docs/method.md) and the [API guide](docs/api.md).

## Data handling and scope

Numerical predictors are mean imputed and standardized. Categorical predictors
are mode imputed and one-hot encoded. Constant columns are restored, and
entirely missing columns remain missing. Generated categories are projected to
observed levels; integer and pandas extension dtypes are reconstructed. Output
column order matches the input.

The default score context uses up to 1,024 training rows, with at least one row
per observed target class. On CPU this is capped at 1,000. The empirical
statistics and output schema use the entire supplied training table. Set
`max_context_rows` to control the score context. For more than ten target
classes, a frozen hierarchical score is used explicitly.

Generation is local. Upstream authentication and model downloads may access
upstream services; the wrapper does not upload training tables. A fitted
object holds private context in memory and should be treated accordingly.
Synthetic data do **not** provide a formal differential privacy guarantee.
Keep independent test rows outside `fit` when assessing generalization.

## License

The MedPFN tool code is **MIT licensed**. TabPFN code and model weights retain
their own licenses. In particular, v2.5 weights and their outputs are governed
by the upstream TABPFN-2.5 license, including its non-commercial and
non-production terms. MIT licensing of this wrapper does not override those
terms. See [third-party notices](THIRD_PARTY_NOTICES.md).

## Development

```bash
git clone https://github.com/huthvincent/MedPFN.git
cd MedPFN
python -m pip install -e '.[dev,tabpfn,tabicl,imblearn]'
ruff check .
pytest -m 'not integration'
python -m build
```

Unit tests use programmatically constructed fixtures without checkpoint
access. `tests/test_backends.py` runs the scorer contract for each installed
backend; TabICL downloads its checkpoint on first use, TabPFN needs
`MEDPFN_TEST_CHECKPOINT`. Optional integration checks use a local v2.5 checkpoint:

```bash
MEDPFN_TEST_CHECKPOINT=/path/to/v2.5-classifier.ckpt \
MEDPFN_TEST_DEVICE=cuda pytest -m integration
```

This repository distributes the tool, documentation and correctness tests.
It contains no benchmark results, clinical datasets, generated tables or weights.

## Citation

Rui Zhu, Xiaopu Zhou, Ivy Liang, Stephen W. Scherer, Ke Xu and Lucila
Ohno-Machado. *Foundation Model–Guided Synthetic EHR Release: Performance
Enhancement with Privacy Preservation*. AMIA Joint Summits on Translational
Science Proceedings, 2026:614–622.
[Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC13274374/) · [CITATION.cff](CITATION.cff)

For the backbone, also follow the citation guidance in the
[TabPFN v2.5 model card](https://huggingface.co/Prior-Labs/tabpfn_2_5).
