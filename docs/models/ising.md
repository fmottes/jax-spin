# Pairwise Ising & Independent Spin Models

## `Ising` (`jax_spin.models.ising`)

Dense pairwise Ising model over $`s \in \{-1, +1\}^N`$:

```math
H(s) = -\frac{1}{2} s^T J s - h^T s = -\sum_{i < j} J_{ij} s_i s_j - \sum_{i=1}^N h_i s_i,
```

with symmetric, zero-diagonal coupling matrix $J \in \mathbb{R}^{N \times N}$ ($J = J^T$, $J_{ii} = 0$, `symmetric_couplings = True`) and external fields $h \in \mathbb{R}^N$. Inherits `unpenalized_fields = ("h",)` from `SpinModel`, so external fields are excluded from L1/L2 penalties by default via `jxs.models.default_penalty_filter_spec`.

### Derived Quantities
- Energy: `model.energy(state)` for a single `(N,)` state and vectorized `model.batch_energy(states)` for `(M, N)` batches.
- Local field: $`h_i^{\text{loc}}(s) = h_i + (Js)_i`$ via `model.local_field(state, idx)`.
- Conditional logit: $`\operatorname{logit}_i(s) = 2\big(h_i + (Js)_i\big)`$ in $O(N)$ per site (`model.conditional_logit(state, idx)`, `model.conditional_logits(state)`).
- Single-flip energy change: $`\Delta H_i(s) = s_i\,\operatorname{logit}_i(s) = 2 s_i\big(h_i + (Js)_i\big)`$ via the inherited `EnergyModel.energy_diff(state, idx)` method.
- Negative log-pseudolikelihood: $`\sum_{i=1}^N \operatorname{softplus}\big(-s_i\,\operatorname{logit}_i(s)\big)`$ via `model.neg_log_pseudolikelihood(state)`.

`Ising(J, h)` coerces inputs via `jnp.asarray` and validates symmetry and zero diagonal on concrete arrays. Convenience constructors and helpers include:
- `Ising.zeros(n_spins, *, dtype=None)` — zero-initialized model (`dtype=None` uses JAX's active floating default: `float64` when `jax_enable_x64`, else `float32`).
- `Ising.random(n_spins, *, coupling_scale=None, field_scale=0.3, dtype=None, key)` — symmetric zero-diagonal random model (defaults to $1/\sqrt{N}$ coupling scaling).
- `Ising.from_asymmetric(J, h)` — constructs a valid model by projecting $J \leftarrow \frac{1}{2}(J + J^T)$ with zeroed diagonal; `model.symmetrize()` performs the same projection on an existing instance.
- Serialization via `jxs.save(path, model)` / `jxs.load(path)` (no template required).

```python
import jax
import jax.numpy as jnp
import jax_spin as jxs

J_raw = jnp.array([[1.0, 0.4, 0.0], [0.2, 0.0, -0.5], [0.0, -0.5, 0.0]])
model = jxs.models.Ising.from_asymmetric(J_raw, h=jnp.array([0.1, 0.0, -0.2]))
zero_model = jxs.models.Ising.zeros(3)
rand_model = jxs.models.Ising.random(3, key=jax.random.PRNGKey(0))

s = jnp.array([1.0, -1.0, 1.0])
e = model.energy(s)
logits = model.conditional_logits(s)
```

---

## `Independent` (`jax_spin.models.independent`)

Factorized model with zero couplings, exact normalization, exact i.i.d. sampling, and single-color parallel block Gibbs:

```math
H(s) = -h^T s, \qquad Z = \prod_{i=1}^N 2\cosh(h_i), \qquad \log Z = \sum_{i=1}^N \operatorname{logaddexp}(h_i, -h_i),
```

```math
\log P(s) = \sum_{i=1}^N \Big(s_i h_i - \operatorname{logaddexp}(h_i, -h_i)\Big).
```

`Independent` serves as the default base distribution for `est.AIS` and `smp.ParallelTempering`, and as the default noise distribution for `inf.NCE`. It provides `energy(state)`, vectorized `batch_energy(states)`, `local_field(state, idx)`, `conditional_logit(state, idx)`, `conditional_logits(state)`, exact i.i.d. `sample(n_samples, *, key)` (returning `jnp.int8` states of shape `(n_samples, N)`), `exact_log_partition()`, and `log_prob(state)`. `jxs.log_partition`, `jxs.log_prob`, `jxs.nll`, `est.moments`, `est.entropy`, and `est.kl_divergence` dispatch directly to exact $O(N)$ closed forms for any $N$.

Convenience constructors include `Independent.zeros(n_spins, *, dtype=None)`, `Independent.random(n_spins, *, field_scale=0.3, dtype=None, key)`, and `Independent.from_data(X, pseudocount=1.0, *, validate=True)` (also exposed as `jxs.inference.IndependentMLE(pseudocount=1.0)` / `jxs.fit(X, jxs.inference.IndependentMLE())`), which estimates smoothed marginals for any finite `pseudocount >= 0.0`:

```math
p_i(+1) = \frac{n_{i,+} + \alpha}{M + 2\alpha}, \qquad h_i = \frac{1}{2} \log \frac{p_i(+1)}{1 - p_i(+1)}.
```

(Setting `pseudocount=0.0` raises `ValueError` if any spin has saturated $\pm 1$ empirical magnetization.) Persist and reload with `jxs.save` / `jxs.load`.

```python
import jax
import jax_spin as jxs

base = jxs.models.Independent.from_data(X, pseudocount=1.0)
log_z0 = jxs.log_partition(base).log_z  # exact O(N) closed form
samples = base.sample(200, key=jax.random.PRNGKey(0))
log_p = jxs.log_prob(samples, base)  # equivalent to base.log_prob(samples)
mean_nll = jxs.nll(samples, base)
```
