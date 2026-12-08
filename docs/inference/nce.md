# Noise-Contrastive Estimation (`jax_spin.inference.nce`)

Noise-Contrastive Estimation (Gutmann & Hyvärinen 2010) trains any binary `EnergyModel` by distinguishing empirical data from samples drawn from a tractable normalized `NoiseDistribution` $p_{\text{noise}}$ (any object implementing `sample(n_samples, *, key)` and `log_prob(state)`, defaulting to an `Independent` fit to the empirical data marginals with Laplace smoothing `pseudocount=1.0`).

---

## Objective

Introducing a learnable scalar log-normalizer $c \approx \log Z_\theta$ and noise-to-data ratio $\nu > 0$, `NCE` minimizes

```math
\mathcal{L}_{\text{NCE}}(\theta, c) = \mathbb{E}_{s \sim p_{\text{data}}}\!\big[\operatorname{softplus}(-\Delta(s))\big] + \nu\,\mathbb{E}_{s \sim p_{\text{noise}}}\!\big[\operatorname{softplus}(\Delta(s))\big] + \lambda_1 \|\theta\|_1 + \frac{1}{2}\lambda_2 \|\theta\|_2^2,
```

where the classifier log-odds are

```math
\Delta(s) = -H_\theta(s) - c - \log p_{\text{noise}}(s) - \log \nu,
```

and regularization (`penalty`) is applied to penalized trainable model parameters $\theta$ (excluding fields `h` by default unless `penalty.penalize_fields=True`, with an unbiased zero-at-zero $\ell_1$ subgradient when `penalty.l1 > 0`) while leaving $c$ (`log_z`) unregularized.

---

## `NCE` Estimator

```python
inf.NCE(
    noise=None,
    nu=1.0,
    noise_batch_size=None,
    resample_noise=True,
    solver=inf.Optax.adam(1e-3, max_steps=1000),
    penalty=inf.Penalty(),
    filter_spec=None,
    constraint=None,
    verbose=False,
    validate=True,
)
```

- Call `jxs.fit(X, inf.NCE(), init_model=..., key=key)`. When `init_model=None`, it defaults to `Ising.zeros(N)`, avoiding classifier saturation at step 0.
- **`log_z` initialization:** $c$ is initialized via an importance-sampling estimate $\operatorname{logsumexp}(-H_{\theta_0}(s_k) - \log p_{\text{noise}}(s_k)) - \log M_{\text{noise}}$ after projecting `model` onto invariants and `constraint`.
- **Return value:** `NCEResult[ModelT]` (subclass of `FitResult[ModelT]` with `model`, `history`, `metric="penalized_nce_loss"`, `converged`, `n_steps`, and learned `log_z`). Because `NCEResult` satisfies `est.HasLogZ`, it can be passed directly to `jxs.nll(X, res.model, log_z=res)` and `jxs.log_prob(X, res.model, log_z=res)`.
- **Options:** Supports `filter_spec`, composable `constraint` projections from `jxs.constraints` (see [`../utilities.md`](../utilities.md)), `penalty`, `solver` (`Optax` with optional `batch_size`, `tol`, and uniform `patience` early stopping), `noise_batch_size` (defaulting to the data batch size), and `resample_noise=True` (fresh noise each step; making custom `noise` an `eqx.Module` preserves the fused `jax.lax.scan` fast path).

```python
import jax
import jax_spin as jxs
from jax_spin import inference as inf

# Fit a zero-initialized Ising model
res = jxs.fit(
    X,
    inf.NCE(
        nu=1.0,
        penalty=inf.Penalty(l2=1e-4),
        solver=inf.Optax.adam(1e-2, max_steps=1000),
    ),
    key=jax.random.PRNGKey(0),
)

print('Learned log Z:', float(res.log_z))
print('NLL (nats):', float(jxs.nll(X, res.model, log_z=res)))
```
