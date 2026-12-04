# TabICL scorer

`TabICLScorer` drives the sampler with a frozen
[TabICL](https://github.com/soda-inria/tabicl) v2 classifier (`tabicl==2.2.1`,
code and weights BSD-3-Clause) instead of TabPFN v2.5.

```bash
python -m pip install 'medpfn[tabicl] @ git+https://github.com/huthvincent/MedPFN.git'
```

```python
from medpfn import MedPFNGenerator, SamplerConfig, TabICLScorer

scorer = TabICLScorer(n_estimators=4)  # other TabICLClassifier keyword arguments pass through
with MedPFNGenerator(config=SamplerConfig(), device="cuda", scorer=scorer) as generator:
    generator.fit(train, target="outcome")
    synthetic = generator.sample(1000, class_balance="balanced")
```

`scorer="tabicl"` builds `TabICLScorer()` with TabICL's defaults; `checkpoint=`
becomes TabICLClassifier's `model_path`. The checkpoint is downloaded from
Hugging Face on first use unless a local one is given. On the command line,
pass `--scorer tabicl`.

## How the gradient is computed

`fit` fits `TabICLClassifier` on the encoded context rows. For a query batch,
`log_prob` replays the classifier's fitted preprocessing in torch (feature
filter, standard scaling with its ±100 clip, Yeo-Johnson power transform with the
fitted lambdas, and the soft outlier clip), runs each ensemble member through
TabICL's autograd-capable forward, undoes the class shuffles, averages logits
and applies the softmax temperature, exactly as `predict_proba` does.
`gradient` differentiates the sum of per-row log probabilities. Each member's
forward is checkpointed, so peak memory holds one member's activations.

## Limits

- `norm_methods` is limited to `"none"` and `"power"` (TabICL's default), the
  differentiable transforms; `"quantile"`, `"quantile_rtdl"` and `"robust"` are rejected.
- At most `max_classes` (10) target classes; there is no class hierarchy as for TabPFN.
- The checkpoint must have dropout 0, because the training-mode forward is used.
- TabICL's log probability varies on a scale of about 0.005 in standardized
  units, so its gradient is locally accurate but rough. Central finite
  differences agree with autograd at step 1e-3, not at 1e-2.
- Every step re-encodes the full context, without TabICL's KV cache, so a step
  costs several forward passes over the context. See the table below.
- Missing values are mean imputed (numeric) or mode imputed (categorical) by
  MedPFN's encoding before TabICL sees the table, so TabICL's own missing-value
  handling is not used and generated rows contain no missing values. Structural
  missingness, such as questionnaire skip logic, must be re-imposed on the output.

## Measured cost

One gradient step for a 128-row batch against a 1,000-row, 77-feature, 6-class
context (10% missing values plus a skip-logic block, mean imputed). The machine
was under load, so these are upper bounds. Cost scales with `n_estimators` and
context size, and barely with batch size (32 rows cost the same as 128).

| Device | `n_estimators` | Gradient step (s) | Log probability only (s) |
| --- | --- | --- | --- |
| CPU (Apple M-series) | 8 (default) | 18.5 | 5.3 |
| CPU (Apple M-series) | 2 | 5.1 | 1.5 |
| MPS | 8 (default) | 14.8 | 4.7 |
| MPS | 2 | 3.7 | 1.1 |

Agreement with central finite differences on the same table (float32, 8 rows,
20 coordinates, `n_estimators=8`): relative Frobenius error 0.25% and minimum
row cosine similarity 0.99999 at step 1e-3; 6.0% and 0.998 at step 1e-2.
