# Pseudolikelihood Inference (`jax_spin.inference.pseudolikelihood`)

Pseudolikelihood (Besag 1975) replaces the intractable joint partition function with the product of exact single-site conditionals, giving a sampling-free objective over any `EnergyModel`:

```math
\mathcal{L}_{\text{PL}}(\theta) = -\frac{1}{M} \sum_{n=1}^M \sum_{i=1}^N \log P_\theta\!\big(s_i^{(n)} \mid s_{-i}^{(n)}\big) = \frac{1}{M} \sum_{n=1}^M \sum_{i=1}^N \operatorname{softplus}\!\Big(-s_i^{(n)}\,\operatorname{logit}_i\big(s^{(n)}\big)\Big).
```

For `Ising`, $`\mathcal{L}_{\text{PL}}`$ is jointly convex in $(J, h)$ and statistically consistent as $M \to \infty$.

---

## `Pseudolikelihood` Estimator

```python
inf.Pseudolikelihood(
    penalty=inf.Penalty(),
    solver=None,
    microbatch_size=None,
    filter_spec=None,
    constraint=None,
    verbose=False,
    validate=True,
)
```

Calling `jxs.fit(X, inf.Pseudolikelihood(), init_model=..., key=...)` works on `Ising` (deterministically zero-initialized via `Ising.zeros(N)` when `init_model=None`) and any other `EnergyModel` subclass (`SparseIsing`, `LowRankSparseIsing`, `LatticeIsing`, `NonlinearIsing`), returning `FitResult[ModelT]` with `metric="penalized_nlpl"`.

- **Regularization (`penalty`):** Shared `Penalty(l1=0.0, l2=0.0, penalize_fields=False)` applies $`\lambda_1 \|\theta\|_1 + \frac{1}{2}\lambda_2 \|\theta\|_2^2`$ to penalized trainable parameters. External fields `h` (declared in `unpenalized_fields`) are excluded by default in both joint and decoupled modes unless `penalize_fields=True`.
- **Filters & constraints:** Joint mode supports Equinox `filter_spec` (`jxs.models.default_filter_spec` automatically respects module-declared `frozen_fields`) and any composable `constraint` projection from `jxs.constraints` (`ApplyMask`, `ClipCouplings`, `NonnegativeCouplings`, `NormalizeRows`, `EnforceInvariants`, `Compose`) applied before step 0 and after every update. Passing `constraint=jxs.constraints.ApplyMask(mask)` works uniformly in both joint and decoupled modes (see [`../utilities.md`](../utilities.md)).
- **Exact microbatched accumulation (`microbatch_size`, joint mode):** Passing `microbatch_size` (a positive integer) accumulates the exact full-batch loss and gradient in microbatches along the sample axis $M$ via a zero-recompute custom VJP. Together with keeping integer spin inputs (`int8`) compact until each microbatch cast, this avoids materializing full `(M, N, k)` activation tensors and allows full-batch `LBFGS`/`FISTA` on large `SparseIsing` and structured models ($N \gtrsim 10^6$).
- **Solvers (`solver`):**
  - **`solver=None` (default, auto-selected):** Selects `FISTA()` when `penalty.l1 > 0` or a non-smooth box constraint (`ClipCouplings`, `NonnegativeCouplings`) is active, else `LBFGS()`.
  - **`LBFGS(max_steps=200, tol=1e-6, memory_size=10, max_linesearch_steps=20)`:** Optax L-BFGS with strong-Wolfe zoom line search in joint mode (and Armijo backtracking in decoupled mode); fast superlinear convergence on smooth (`penalty.l1 == 0`, no box constraints) full-batch problems.
  - **`FISTA(max_steps=500, tol=1e-6, init_step_size=1.0)`:** Backtracking proximal gradient (Beck & Teboulle 2009) with O'Donoghue–Candès (2015) adaptive restart and elementwise soft-thresholding

    ```math
    \operatorname{prox}_{\eta \lambda_1}(x) = \operatorname{sign}(x)\,\max(|x| - \eta \lambda_1, 0),
    ```

    producing **exact `+0.0` $\ell_1$ sparsity**. Joint FISTA is fused into a chunked `jax.lax.scan` with no per-step host–device synchronization.
  - **`Optax(optimizer, max_steps=1000, batch_size=None, tol=None, patience=5)`** (or **`Optax.adam(learning_rate=1e-3, *, max_steps=1000, batch_size=None, tol=None, patience=5)`**): First-order Optax optimization with optional `batch_size` minibatching (joint mode only), uniform `patience` early stopping when `tol` is set, and an unbiased zero-at-zero $\ell_1$ subgradient ($\operatorname{sign}(0) = 0$) when `penalty.l1 > 0`.

`key` is optional (`key=None`) and only required when minibatching (`solver` is `Optax` with `batch_size < n_samples`).

```python
import jax
import jax_spin as jxs
from jax_spin import inference as inf

# Default smooth fit (auto-selects LBFGS(); no key needed)
res_default = jxs.fit(X, inf.Pseudolikelihood())

# Smooth L2 fit with custom L-BFGS settings
res_lbfgs = jxs.fit(
    X,
    inf.Pseudolikelihood(
        penalty=inf.Penalty(l2=1e-4),
        solver=inf.LBFGS(max_steps=200),
    ),
)

# Exact L1 sparsity (auto-selects FISTA(); no key needed)
res_fista = jxs.fit(
    X,
    inf.Pseudolikelihood(
        penalty=inf.Penalty(l1=0.02),
        solver=inf.FISTA(max_steps=400),
    ),
)

# Exact full-batch L-BFGS on large SparseIsing with microbatching + int8 X
res_sparse = jxs.fit(
    X_int8,
    inf.Pseudolikelihood(
        penalty=inf.Penalty(l2=1e-3),
        solver=inf.LBFGS(max_steps=100),
        microbatch_size=64,
    ),
    init_model=sparse_init,
)

# Minibatched Adam for large M (requires key)
res_adam = jxs.fit(
    X,
    inf.Pseudolikelihood(
        solver=inf.Optax.adam(1e-2, max_steps=500, batch_size=256),
    ),
    key=jax.random.PRNGKey(0),
)
```

---

## Decoupled Per-Site Ising PL

Following Aurell & Ekeberg (2012), the pairwise Ising pseudolikelihood separates into $N$ independent convex logistic regression subproblems—one per spin $i$ solving for $(J_{i, -i}, h_i)$:

```math
\min_{J_{i,-i},\, h_i}\; \frac{1}{M} \sum_{n=1}^M \operatorname{softplus}\!\left(-2 s_i^{(n)}\Big(h_i + \sum_{j \neq i} J_{ij} s_j^{(n)}\Big)\right) + \lambda_1 \|J_{i,-i}\|_1 + \frac{1}{2}\lambda_2 \|J_{i,-i}\|_2^2.
```

`DecoupledPseudolikelihood` solves the $N$ sites in chunked `jax.vmap` batches (`chunk_size`, defaulting to all $N$ sites at once) using `LBFGS` (smooth / $\ell_2$), `FISTA` (auto-selected when `penalty.l1 > 0` and `solver=None`), or full-batch `Optax` (`batch_size=None`, honoring `patience` when `tol` is set), then symmetrizes $J \leftarrow \frac{1}{2}(W + W^T)$. Fields $h_i$ remain unpenalized unless `penalty.penalize_fields=True`.

For masked estimation on the fast decoupled path, pass `constraint=jxs.constraints.ApplyMask(mask)` with a symmetric boolean `(N, N)` mask (e.g., from `jxs.graphs.grid_lattice_mask` or `jxs.graphs.grid_knn_mask`): `DecoupledPseudolikelihood()` detects `ApplyMask` natively and zeroes disallowed couplings inside the per-site regression solver.

Use joint `Pseudolikelihood` for custom conditionals, minibatching, sample microbatching, trainable-leaf filters, and general projections.

```python
import jax_spin as jxs
from jax_spin import inference as inf

# Decoupled L1-regularized PL over chunks of 128 spins
res_dec = jxs.fit(
    X,
    jxs.inference.DecoupledPseudolikelihood(
        penalty=inf.Penalty(l1=0.02), solver=inf.FISTA(max_steps=200), chunk_size=128
    ),
)

# Fast masked decoupled PL using ApplyMask (symmetric mask required)
mask = jxs.graphs.grid_lattice_mask(height=8, width=8, radius=1)
res_masked = jxs.fit(
    X_grid,
    jxs.inference.DecoupledPseudolikelihood(
        penalty=inf.Penalty(l2=1e-4), constraint=jxs.constraints.ApplyMask(mask)
    ),
)
```
