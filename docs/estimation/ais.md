# Annealed Importance Sampling (`jax_spin.estimation.ais`)

Pass `est.AIS(...)` to `jxs.log_partition` to estimate $\log Z$ for arbitrary large-$`N`$ `EnergyModel` instances following Neal (2001) and Salakhutdinov & Murray (2008).

---

## Formulation

Along a non-decreasing inverse-temperature schedule $0 = \beta_0 \le \beta_1 \le \dots \le \beta_T = 1$, AIS bridges a tractable `base` model $p_0(s) \propto \exp(-H_0(s))$ (`Independent`, uniform by default) to the target `model` $p_1(s) \propto \exp(-H_1(s))$ via `Interpolated`. (A 2-point schedule `[0.0, 1.0]` performs exact single-step importance sampling with no intermediate MCMC transitions.)

Starting from exact base samples $s_0^{(c)} \sim p_0$, each chain $c = 1, \dots, C$ applies `n_sweeps_per_beta` Gibbs transitions at intermediate $\beta_1, \dots, \beta_{T-1}$ (automatically using exact colored block Gibbs when `sweep_units=True` on `SparseIsing`, `LatticeIsing`, or `Independent`; `n_sweeps_per_beta` is passed as a traced `int32` scalar to avoid XLA recompilation when varied) and accumulates the telescoping log importance weight

```math
\log w_c = \sum_{t=0}^{T-1} (\beta_{t+1} - \beta_t)\,\Big(H_0\big(s_t^{(c)}\big) - H_1\big(s_t^{(c)}\big)\Big),
```

giving the log-partition estimate

```math
\log \hat{Z} = \log Z_0 + \operatorname{logsumexp}_{c=1}^C(\log w_c) - \log C.
```

---

## `AIS` Spec, `AISResult`, Bias & Precision

Field order mirrors `ParallelTempering`:

```python
est.AIS(
    n_betas=1000,
    betas=None,
    base=None,
    n_chains=100,
    n_sweeps_per_beta=1,
    sweep_units=True,
    update='auto',
)
```

When a custom `betas` sequence is supplied, it is validated and normalized to a 1D JAX array starting at `0.0` and ending at `1.0` (length $\ge 2$), and `AIS.__eq__` compares the `betas` arrays directly while ignoring `n_betas`.

`jxs.log_partition(model, est.AIS(...), key=key)` returns `AISResult(log_z, log_weights, ess, log_z_std)` (which satisfies `est.HasLogZ`, so it can be passed directly as `log_z=...` to `jxs.nll` and `jxs.log_prob`):
- **`ess`:** Absolute effective sample size in $[1, C]$,

  ```math
  \text{ESS} = \frac{1}{\sum_{c=1}^C \bar{w}_c^2} = \exp\!\big(-\operatorname{logsumexp}(2 \log \bar{w})\big), \qquad \bar{w}_c = \operatorname{softmax}(\log w)_c.
  ```

- **`log_z_std`:** Memory-bounded chunked bootstrap standard deviation computed from 1000 resamples of `log_weights`.
- **Jensen's inequality bias:** Each chain gives an unbiased estimator of the partition ratio, $\mathbb{E}[w_c] = Z / Z_0$, so $\mathbb{E}[\hat{Z}] = Z$. Because $\log$ is concave, Jensen's inequality gives $\mathbb{E}[\log \hat{Z}] \le \log Z$: AIS tends to **underestimate** $\log Z$ (and thus make AIS-estimated NLL optimistically low) when `ess` is small. Increase `n_betas`, `n_sweeps_per_beta`, or `n_chains`—or pass a data-adapted base `Independent.from_data(X_train)`—to raise `ess`.
- **64-bit precision (`x64`):** Enable `jax.config.update("jax_enable_x64", True)` to accumulate weights and `logsumexp` in `float64`; running in `float32` emits a `UserWarning`.

```python
import jax
import jax_spin as jxs
from jax_spin import estimation as est

jax.config.update('jax_enable_x64', True)

base = jxs.models.Independent.from_data(X_train)
ais = jxs.log_partition(
    model,
    est.AIS(n_betas=1000, base=base, n_chains=100, n_sweeps_per_beta=1),
    key=jax.random.PRNGKey(0),
)
print(
    f'AIS log Z = {float(ais.log_z):.3f} ± {float(ais.log_z_std):.3f} (ESS={float(ais.ess):.1f})'
)

test_nll = jxs.nll(X_test, model, log_z=ais)
print(
    f'Test NLL = {float(test_nll):.3f} nats ({float(jxs.bits_per_spin(test_nll, model)):.4f} bits/spin)'
)
```
