# MCMC Diagnostics (`jax_spin.sampling.diagnostics`)

Standard convergence and mixing diagnostics (also re-exported directly on `jax_spin.sampling`) accepting both single-chain `(n_samples, n_spins)` and multi-chain `(n_chains, n_samples, n_spins)` array-like inputs (coerced via `jnp.asarray`)—such as the direct output of `jxs.sample(model, smp.Gibbs(..., n_chains=4), return_chains=True, key=key)`.

---

## Functions & Definitions

- **`autocorrelation(trajectory, max_lag=100, per_spin=False)`:** Computes the normalized autocorrelation function

  ```math
  \rho(k) = \frac{\operatorname{Cov}(X_t, X_{t+k})}{\operatorname{Var}(X_t)}, \qquad k = 0, \dots, \min(\text{max\_lag},\; n_{\text{samples}} - 1),
  ```

  in $O(T \log T)$ time via a single-pass zero-padded real FFT (`jnp.fft.rfft` / `jnp.fft.irfft`). For 3D multi-chain inputs `(n_chains, n_samples, n_spins)` with `n_chains >= 2` (requiring `n_samples >= 2`), computes the Gelman et al. / Vehtari et al. combined multi-chain autocorrelation incorporating between-chain variance $B$. Returns shape `(lag_len,)` averaged across spins, or `(lag_len, n_spins)` when `per_spin=True`.
- **`integrated_autocorr_time(trajectory, max_lag=100, per_spin=False)`:** Estimates the integrated autocorrelation time using Geyer's initial positive sequence truncation—summing adjacent lag pairs $\Gamma_m = \rho(2m) + \rho(2m + 1)$ while $\Gamma_m > 0$—and flooring at $1.0$:

  ```math
  \tau_{\text{int}} = \max\!\left(1.0,\; -1.0 + 2 \sum_{m=0}^{M_{\text{IPS}} - 1} \Gamma_m\right).
  ```

  For 3D multi-chain inputs (`n_chains >= 2`), applies Geyer's truncation to the combined multi-chain autocorrelation. For frozen (zero-variance) chains, returns `inf` (`ess = 0.0`).
- **`ess(trajectory, max_lag=100, per_spin=False)`:** Estimates the effective number of independent samples (`n_total / tau_int`, where `n_total = n_chains * n_samples` for 3D inputs using the combined multi-chain IAT so mode-trapped chains cannot inflate ESS; returns `0.0` for frozen chains).
- **`rhat(trajectory, split_chains=True, n_splits=2)`:** Computes the Gelman–Rubin potential scale reduction factor per spin,

  ```math
  \hat{R} = \sqrt{\frac{\widehat{\operatorname{Var}}^+}{W}},
  ```

  comparing within-chain variance $W$ to the pooled between/within-chain variance estimate $\widehat{\operatorname{Var}}^+$. Accepts `(n_chains, n_samples, n_spins)` (`n_chains >= 2`, splitting each chain into `n_splits` segments by default when `split_chains=True`) or a single 2D `(n_samples, n_spins)` chain (splitting into `n_splits` segments when `split_chains=True`; `split_chains=False` on 2D input raises `ValueError`). Each resulting segment must contain at least 2 samples (`n_samples // n_splits >= 2`, i.e., `n_samples >= 4` for the default `n_splits=2`; `n_samples >= 2` when `split_chains=False` on 3D input). Values $\hat{R} \lesssim 1.05\text{--}1.1$ indicate convergence.
- **`summarize_diagnostics(trajectory, max_lag=100, verbose=False) -> DiagnosticsSummary`:** Accepts 2D or 3D trajectories, computes ACF, IAT, and ESS in a single FFT pass, optionally prints a formatted summary when `verbose=True` (silent by default), and returns a typed `DiagnosticsSummary` dataclass (`n_chains`, `n_samples`, `n_spins`, `ess`, `ess_per_spin`, `ess_per_sample`, `min_ess`, `iat`, `iat_per_spin`, `rhat`, `max_rhat`, `converged`, `acf`). Requires `n_samples >= 4` for single-chain 2D (or 3D `n_chains == 1`) inputs, and `n_samples >= 2` for multi-chain 3D (`n_chains >= 2`, using multi-chain split-$`\hat{R}`$ when `n_samples >= 4` and unsplit multi-chain $\hat{R}$ when `2 <= n_samples < 4`). Frozen (zero-variance) chains produce non-finite $\hat{R}$ (`nan` or `inf`), `ess = 0.0`, and `converged = False`.

```python
import jax
import jax_spin as jxs
from jax_spin import sampling as smp

chains = jxs.sample(
    model,
    smp.Gibbs(n_samples=2000, burn_in=100, thinning=5, n_chains=4),
    return_chains=True,
    key=jax.random.PRNGKey(0),
)

# All diagnostics accept 3D (n_chains, n_samples, n_spins) chains directly
acf = smp.autocorrelation(chains, max_lag=50)
tau = smp.integrated_autocorr_time(chains, max_lag=50)
n_eff = smp.ess(chains, max_lag=50)
r_hat = smp.rhat(chains)  # shape (n_spins,), split multi-chain R-hat by default
summary = smp.summarize_diagnostics(chains, max_lag=50)  # verbose=False by default
```
