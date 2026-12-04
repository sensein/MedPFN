# Method and implementation

Given training context D and a requested class y, MedPFN uses

```text
score(x, y) = log p_scorer(y | x, D)
             - lambda / 2 * (x - mean)^T inverse_covariance (x - mean)

x_next = x + eta * gradient_x score(x, y)
         + noise_multiplier * sqrt(2 * eta) * standard_normal_noise
```

The default scorer is TabPFN v2.5; [tabicl.md](tabicl.md) describes the TabICL
scorer. TabPFN's parameters are frozen. Autograd computes gradients with respect to the
candidate features only. The adapter uses the official differentiable input
and tensor-forward API in `tabpfn==9.2.0`, explicitly selecting
`ModelVersion.V2_5`. It uses one estimator, softmax temperature one, and disables
fingerprint and polynomial feature additions. No installed source is modified.

## Preprocessing

Statistics are fitted only to rows passed to `fit`. Numerical missing values
are replaced by training means, then columns are standardized. Categorical
missing values are replaced by training modes; observed categories are one-hot
encoded. Constant columns contribute no sampled dimensions and are restored
on output. Entirely missing columns remain missing on output.

The covariance is computed over the full encoded training table. Its eigenvalues
are floored by `covariance_floor * max(mean_variance, 1e-6)`. When regularization
is positive, the effective step is capped at
`0.5 * smallest_stabilized_eigenvalue / regularization`. The effective value is
available as `effective_step_size_` after fitting.

Every frozen head also fixes a training-derived feature mask, excluding
constant and identical encoded columns. If a context has no varying predictors,
its conditional score has zero feature gradient. If the entire input schema is
constant, sampling simply restores that schema and samples labels.

## Classes and contexts

Labels are encoded in first-observed order and mapped back to their original
values and dtype. Sampling can use empirical frequencies, approximately equal
counts, or exact user-supplied counts. No target labels are inferred from test
rows. Missing targets are rejected.

The score context is a class-preserving random subset when the supplied table
exceeds `max_context_rows`; statistics and output domains still use the full
supplied training table. The CPU limit also caps the context at 1,000 rows.

TabPFN v2.5 has a ten-class head. For additional classes, labels are partitioned
into contiguous encoded groups, with at most ten groups per node. A frozen
classifier predicts the group and child classifiers predict within groups.
The resulting log score is the sum of group and conditional log probabilities.
Only the relevant branch contributes a query's gradient. Singleton branches
have zero conditional gradient. This hierarchy is an explicit extension, not a
claim that v2.5 natively supports an arbitrary number of classes.

## Initialization and output reconstruction

Gaussian initialization uses the stabilized global covariance. Class-Gaussian
initialization uses class means and class covariances with the same eigenvalue
floor. Bootstrap initialization starts near matching-class training rows and
adds `bootstrap_jitter` in encoded units.

After the final iteration, one-hot blocks are projected by argmax. Numeric
features return to original units; `enforce_bounds=True` clips them to training
ranges. Integer dtypes are rounded and restored. These schema projections,
context subsampling, hierarchy, covariance floor, step cap and alternative
initializations are explicit implementation choices. Changing the noise
multiplier changes the dynamics. The tool does not claim numerical identity
with an unspecified historical implementation.

The regularizer and guided sampling do not constitute a differential privacy
mechanism. Fitted generators retain training context; bootstrap and low-noise
settings may produce samples close to original rows.
