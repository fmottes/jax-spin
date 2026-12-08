# Exact MLE, MCMC-MLE & SNIS-MLE (`jax_spin.inference.exact`, `mle`)

## Deterministic exact MLE

For small equilibrium models ($N \le 24$, or arbitrary $N$ for `Independent` via its $O(N)$ closed form), `inf.ExactMLE` minimizes the exact regularized negative log-likelihood

```math
\mathcal{L}(\theta) = \mathbb{E}_{\text{data}}[H_\theta(s)] + \log Z(\theta) + \lambda_1 \|\theta\|_1 + \frac{\lambda_2}{2}\|\theta\|_2^2
```

deterministically (no `key`) by differentiating through chunked exhaustive enumeration (`chunk_size=2**14`) with `LBFGS` (auto-selected when `penalty.l1 == 0`), `FISTA` (auto-selected when `penalty.l1 > 0` for exact `+0.0` sparsity, fused into chunked `jax.lax.scan`), or full-batch `Optax` (`batch_size=None`; minibatching is rejected):

```python
inf.ExactMLE(
    penalty=inf.Penalty(),
    solver=None,
    chunk_size=2**14,
    filter_spec=None,
    constraint=None,
    verbose=False,
    validate=True,
)
```

- **Entry points:**
  - **`jxs.fit(X, inf.ExactMLE(), init_model=...)`** supports any `EnergyModel` subclass (defaulting to `Ising.zeros(N)` when `init_model=None`) and raises `ValueError` when $N > 24$ and the model has no `exact_log_partition()` capability. For dense `Ising`, empirical moments are precomputed once so each optimization step is independent of sample count $M$.
  - **`inf.fit_moments(inf.ExactMLE(), magnetizations=m, covariance=C, init_model=...)`** fits a dense `Ising` directly from magnetizations `m` and connected covariance `C` ($N \le 24$). Custom energy functions require spin configurations through `jxs.fit`.
- **Return value:** `FitResult[ModelT]` with `metric="penalized_nll"`, `history`, `converged`, and `n_steps`.

```python
import jax_spin as jxs
from jax_spin import inference as inf

# Exact MLE on spin configurations (N <= 24)
res_exact = jxs.fit(X, jxs.inference.ExactMLE())

# Exact L1-regularized MLE from precomputed or denoised moments (m, C)
m = jxs.stats.magnetizations(X)
C = jxs.stats.covariance(X)
res_moments = jxs.inference.fit_moments(
    inf.ExactMLE(penalty=inf.Penalty(l1=0.01)), magnetizations=m, covariance=C
)
```

---

## MCMC-MLE & SNIS-MLE (`MLE`, `SNIS`)

`MLE` maximizes the regularized log-likelihood for **any differentiable `EnergyModel` subclass** (including `Ising`, `SparseIsing`, `LowRankSparseIsing`, `LatticeIsing`, `NonlinearIsing`, and `Independent`) via persistent-chain Gibbs sampling (PCD-style) or Contrastive Divergence (`persistent=False`):

```math
\nabla_\theta \mathcal{L}_{\text{reg}}(\theta) = \mathbb{E}_{\text{data}}[\nabla_\theta H_\theta(s)] - \mathbb{E}_{\text{model}}[\nabla_\theta H_\theta(s)] + \lambda_1 \operatorname{sign}(\theta) + \lambda_2 \theta,
```

computed with `eqx.filter_grad` (using the unbiased zero-at-zero $\ell_1$ subgradient $\operatorname{sign}(0) = 0$), `filter_spec` (`jxs.models.default_filter_spec` automatically freezes declared `frozen_fields` such as potential knots), optional `solver.batch_size` minibatching, and composable post-update `constraint` projections from `jxs.constraints` (see [`../utilities.md`](../utilities.md)). Passing `reweight=SNIS(...)` switches seamlessly from standard MCMC-MLE to Self-Normalized Importance Sampling MLE (SNIS-MLE).

```python
inf.MLE(
    sampler=smp.Gibbs(n_samples=500, burn_in=10, thinning=1, n_chains=1),
    solver=inf.Optax.adam(1e-3, max_steps=1000),
    penalty=inf.Penalty(),
    reweight=None,
    persistent=True,
    rao_blackwell=True,
    filter_spec=None,
    constraint=None,
    verbose=False,
    validate=True,
)
```

Call `jxs.fit(X, inf.MLE(), init_model=..., key=key)` to obtain a `FitResult`.
- `metric="penalized_gradient_norm_sq"` and `history` records the per-step squared projected gradient norm $`\|\nabla_\theta \mathcal{L}_{\text{reg}}\|_2^2`$.
- `converged=None`.
- `diagnostics` is `{}` for standard MCMC-MLE, or `{"n_resamples": int, "final_ess": float}` when `reweight=SNIS(...)`.

The `sampler` must be a `smp.Gibbs` spec with `sampler.temperature == 1.0` (and `n_samples % n_chains == 0`), and `solver` must be an `inf.Optax` config with `tol=None` (early stopping is not supported for noisy MCMC gradients). Regularization uses the shared `Penalty(l1=0.0, l2=0.0, penalize_fields=False)` convention ($`\lambda_1 \|\theta\|_1 + \frac{1}{2}\lambda_2 \|\theta\|_2^2`$ on penalized trainable parameters, leaving external fields `h` unpenalized by default unless `penalize_fields=True`).

For full-batch fits with default `filter_spec=None` (`solver.batch_size is None` or `== len(X)`), `MLE` automatically takes specialized closed-form sufficient-statistics fast paths that precompute empirical moments once (keeping integer `X` compact) and avoid re-scanning `X` during optimization:
- **Dense `Ising`:** Precomputes `(m_data, corr_data)` and uses

  ```math
  \frac{\partial \log L}{\partial J_{ij}} = \frac{1}{2}\big(\langle s_i s_j \rangle_{\text{data}} - \langle s_i s_j \rangle_{\text{model}}\big), \qquad \frac{\partial \log L}{\partial h_i} = \langle s_i \rangle_{\text{data}} - \langle s_i \rangle_{\text{model}},
  ```

  with shared-schedule multi-chain Gibbs sweeps across `n_chains`.
- **Sparse `SparseIsing`:** Precomputes `(m_data, edge_corr_data)` of shapes `(N,)` and `(N, k)` in microbatches over `X` (never materializing `(M, N, k)`), uses exact colored/blocked Gibbs (`sampler.update="auto"`), microbatches SNIS energy evaluations, and supports Rao–Blackwellized sparse model moments.

Both fast paths use sweep-calibrated MCMC defaults (`burn_in=10`, `thinning=1`, `sweep_units=True`), persistent per-chain warm starts across steps (`persistent=True`, PCD), and parallel chains (`n_chains`).

- **Contrastive Divergence (`persistent=False`):** Setting `persistent=False` re-initializes chains from random data configurations at each step (CD-$`k`$); for example, CD-1 with 64 chains uses `Gibbs(n_samples=64, n_chains=64, burn_in=0, thinning=1)`. Cannot be combined with `reweight=SNIS(...)`.

---

## Rao–Blackwellized Moment Estimation (`rao_blackwell=True` default)

On both the dense `Ising` and sparse `SparseIsing` fast paths, Rao–Blackwellization (`jxs.estimation.rao_blackwell_moments` for dense—see [moments and information measures](../estimation/README.md#moments-and-information-measures); microbatched sparse equivalent for `SparseIsing`) replaces raw spins with their exact conditional expectations from `model.conditional_logits`:

```math
\hat{m}_i = \left\langle \tanh\!\left(\frac{\operatorname{logit}_i(s)}{2}\right) \right\rangle, \qquad \widehat{\langle s_i s_j \rangle} = \frac{1}{2}\left(\left\langle s_j \tanh\!\left(\frac{\operatorname{logit}_i(s)}{2}\right)\right\rangle + \left\langle s_i \tanh\!\left(\frac{\operatorname{logit}_j(s)}{2}\right)\right\rangle\right)
```

for $i \neq j$, with diagonal fixed to $1.0$. This reduces gradient variance at negligible extra cost; pass `rao_blackwell=False` to use raw sample moments. On the model-generic autodiff path (other `EnergyModel` subclasses, custom `filter_spec`, or minibatched data), `rao_blackwell` is ignored.

---

## Self-Normalized Importance Sampling MLE (`reweight=SNIS(...)`)

To cut Gibbs-sampling cost, passing `reweight=inf.SNIS(ess_threshold=0.95, ess_type="variance", max_reuse=None)` reuses samples drawn from a reference model $P_{\text{ref}}$ by reweighting them to the current model $P_{\text{model}}$:

```math
w_k = \frac{\exp\!\big(-(H_{\text{model}}(s_k) - H_{\text{ref}}(s_k))\big)}{\sum_{k'} \exp\!\big(-(H_{\text{model}}(s_{k'}) - H_{\text{ref}}(s_{k'}))\big)},
```

and resamples whenever the effective sample size (ESS) falls below `ess_threshold * sampler.n_samples`, or after `max_reuse` consecutive reuse steps when `max_reuse` is set:
- **Variance ESS (`ess_type="variance"`, default):** $`\text{ESS}_{\text{var}} = 1 / \sum_k w_k^2`$.
- **Perplexity ESS (`ess_type="perplexity"`):** $`\text{ESS}_{\text{perp}} = \exp(-\sum_k w_k \log w_k)`$.
- **Periodic refresh (`max_reuse=None`, opt-in):** Setting e.g. `max_reuse=20` caps consecutive reuse steps between MCMC refreshes, preventing silent parameter drift into unsampled modes in strongly coupled / near-frozen regimes.

`ess_threshold` trades sampling frequency against reweighting variance, and warm-starting `model` from `Pseudolikelihood` reduces the number of MLE steps needed.

```python
import jax
import jax_spin as jxs
from jax_spin import inference as inf, sampling as smp

k_mle, k_snis = jax.random.split(jax.random.PRNGKey(0))
pl_init = jxs.fit(X, inf.Pseudolikelihood(solver=inf.LBFGS(max_steps=200))).model

sampler = smp.Gibbs(n_samples=512, burn_in=10, thinning=1, n_chains=8)

res_mle = jxs.fit(
    X,
    inf.MLE(
        sampler=sampler,
        solver=inf.Optax.adam(1e-2, max_steps=200),
    ),
    init_model=pl_init,
    key=k_mle,
)

res_snis = jxs.fit(
    X,
    inf.MLE(
        sampler=sampler,
        solver=inf.Optax.adam(1e-2, max_steps=500),
        reweight=inf.SNIS(ess_threshold=0.95, ess_type='variance'),
    ),
    init_model=pl_init,
    key=k_snis,
)

print(res_snis.diagnostics)  # {'n_resamples': ..., 'final_ess': ...}
```
