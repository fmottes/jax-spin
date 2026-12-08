# Exact Enumeration (`jax_spin.estimation.exact`)

For small equilibrium binary systems ($N \le 24$), `jax_spin.estimation` computes exact Boltzmann quantities by exhaustively enumerating all $2^N$ spin configurations in fixed-size JIT-compiled chunks (`chunk_size=2**14` by default, using at most one full-chunk shape plus one optional remainder chunk per system size $N$). For `Independent`, `log_partition`, `moments`, `entropy`, `kl_divergence` (between two `Independent` models), `log_prob`, and `nll` automatically use exact closed forms for any $N$.

---

## Method Spec & Functions

- **`est.Exact(chunk_size=2**14)`:** Frozen configuration passed as `method` to `jxs.log_partition` (it is the default method).
- **`jxs.log_partition(model, method=est.Exact(chunk_size=2**14))`:** Returns an `ExactLogZResult` with the scalar `.log_z`, accumulated stably via chunked `logsumexp` (or exact $O(N)$ closed form for `Independent`):

  ```math
  \log Z = \operatorname{logsumexp}_{s \in \{-1, +1\}^N}\!\big(-H(s)\big).
  ```

- **`est.moments(model, *, chunk_size=2**14)`:** Returns exact magnetizations $`m_i = \sum_s P(s)\,s_i`$ and second moments $`\chi_{ij} = \sum_s P(s)\,s_i s_j`$ (with diagonal identically `1.0`) via an $O(N^2)$ closed form for `Independent` (any $N$) or a single chunked `lax.scan` pass with online `logaddexp` rescaling ($N \le 24$). For large-$`N`$ models where enumeration is infeasible, see `est.rao_blackwell_moments(model, X, weights=None)` in [the estimation guide](README.md#moments-and-information-measures) (and data-only `jxs.stats.moments(X)` in [`../utilities.md`](../utilities.md)).
- **`est.entropy(model, *, chunk_size=2**14)`:** Exact Shannon entropy $`H(P) = -\sum_s P(s)\log P(s) = \log Z + \mathbb{E}_P[H(s)]`$ in nats ($O(N)$ closed form for `Independent`; single-pass chunked enumeration for $N \le 24$).
- **`est.kl_divergence(p, q, *, chunk_size=2**14)`:** Exact KL divergence $`D_{\mathrm{KL}}(P \| Q) = (\log Z_Q - \log Z_P) + \mathbb{E}_P[H_Q(s) - H_P(s)]`$ in nats ($O(N)$ closed form when both `p` and `q` are `Independent`; single-pass chunked enumeration for $N \le 24$).
- **`est.all_states(n_spins)`:** Returns all $2^N$ states in $`\{-1, +1\}`$ as an array of shape `(2**n_spins, n_spins)` (`float64` when `jax_enable_x64` is enabled, else `float32`).
- `jxs.log_prob(X, model, log_z=...)` returns a scalar for a single equilibrium state or an array of log probabilities for a batch. It accepts a numeric log normalizer or any result exposing `.log_z`.
- `jxs.nll(X, model, log_z=...)` returns the mean negative equilibrium log probability per configuration. Omit `log_z` for exact evaluation.
- **`jxs.bits_per_spin(value, n_spins_or_model)`:** Converts any nat-valued per-configuration quantity (`nll`, `entropy`, `kl_divergence`) to bits per spin: `value / (N * log(2))`.

All exhaustive enumeration routines work on any `EnergyModel` subclass (leveraging each model's vectorized `batch_energy` fast path where available) and raise `ValueError` if $N > 24$.

```python
import jax_spin as jxs
from jax_spin import estimation as est

normalizer = jxs.log_partition(model)
log_z = normalizer.log_z
m_exact, corr_exact = est.moments(model)
H_nats = est.entropy(model)
states = est.all_states(model.n_spins)

lp = jxs.log_prob(X_test, model, log_z=log_z)
nll_val = jxs.nll(X_test, model, log_z=log_z)
bps = jxs.bits_per_spin(nll_val, model)
H_bps = jxs.bits_per_spin(H_nats, model)
```

## Custom tractable models

A custom `EnergyModel` may implement `exact_log_partition()` as a differentiable scalar calculation. The default returns `None`, which selects enumeration. The exact public entry point, likelihood functions, and `ExactMLE` use this capability even beyond the enumeration limit.

Select `.log_z` inside differentiated functions, for example `eqx.filter_grad(lambda m: jxs.log_partition(m).log_z)(model)`. The result object can also be returned from compiled functions.
