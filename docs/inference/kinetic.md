# Kinetic Ising Exact Conditional MLE (`jax_spin.inference.kinetic`)

For a discrete-time synchronous `KineticIsing`, the transition probability factorizes exactly over target spins $i = 1, \dots, N$:

```math
P\big(s(t+1) \mid s(t)\big) = \prod_{i=1}^N \sigma\!\left(2\,s_i(t+1)\,\Big(h_i + \sum_{j=1}^N J_{ij}\,s_j(t)\Big)\right).
```

Consequently, exact conditional maximum likelihood estimation is **sampling-free**, **convex**, and decouples with zero approximation into $N$ independent regularized logistic regression problems—one per row $(J_{i,:}, h_i)$:

```math
\min_{J_{i,:},\, h_i}\; \frac{1}{T - 1} \sum_{t=0}^{T-2} \mathrm{softplus}\!\left(-2 s_i(t+1)\Big(h_i + \sum_{j=1}^N J_{ij}\,s_j(t)\Big)\right) + \lambda_1 \|J_{i,:}\|_1 + \frac{1}{2}\lambda_2 \|J_{i,:}\|_2^2,
```

where a single `(T, N)` trajectory contributes $M = T - 1$ transition pairs (and batched 3D trajectories or explicit `(states, next_states)` pairs average over all $M$ transition pairs).

Unlike equilibrium pseudolikelihood, **no symmetrization** is applied and diagonal self-couplings $J_{ii}$ are inferred freely (unless masked out via `constraint=jxs.constraints.ApplyMask(mask)`).

---

## Structured models

Choose a [structured kinetic model](../models/kinetic.md#structured-kinetic-models) with `init_model` in either fitting API.

- `SparseKineticIsing` fits each target using its incoming edges. With default filters and constraints, each objective evaluation costs $O(M N k_{\max})$ for $M$ transitions. The default chunk size targets about 32 MiB for the gathered features alone. Set `chunk_size` explicitly to control the number of simultaneous regressions. Define the topology when constructing the model. Clipping, nonnegativity and row normalization use joint fitting.
- `LowRankSparseKineticIsing` and `NonlinearKineticIsing` use joint optimization of the exact transition likelihood. The objective can be nonconvex. Penalties apply to trainable parameters, including the factors and any trainable potential values. Fields remain unpenalized by default. Use `filter_spec` to freeze selected parameters.

## `KineticMLE` Estimator

```python
inf.KineticMLE(
    penalty=inf.Penalty(),
    solver=None,
    chunk_size=None,
    filter_spec=None,
    constraint=None,
    verbose=False,
    validate=True,
)
```

- **Input entry points:**
  - **`jxs.fit(X, inf.KineticMLE(), init_model=...)`**
    - Single 2D trajectory `X` of shape `(T, N)` (uses consecutive pairs `X[:-1] -> X[1:]`).
    - Batched 3D trajectories `X` of shape `(B, T, N)` (flattens all `(t, t+1)` transitions without crossing batch boundaries).
  - **`inf.fit_transitions(states, next_states, inf.KineticMLE(), init_model=...)`** (or `inf.fit_transitions(states, next_states)`) fits explicit paired matrices of shape `(M, N)`.
- **Solvers & regularization:**
  - `solver=None` (default) auto-selects `FISTA()` when `penalty.l1 > 0` (exact `+0.0` $\ell_1$ sparsity on couplings; fields unpenalized by default unless `penalty.penalize_fields=True`) and `LBFGS()` otherwise.
  - Full-batch `Optax` (`batch_size=None`) is also supported (e.g., `inf.Optax.adam(1e-3, max_steps=1000)`), honoring `patience` when `tol` is set and using an unbiased zero-at-zero $\ell_1$ subgradient when `penalty.l1 > 0`.
  - Supports `tol` early stopping and `verbose=True`.
- **Directed masking & chunking (decoupled `KineticIsing` fast path):** Pass `constraint=jxs.constraints.ApplyMask(mask)` with a boolean `(N, N)` mask (asymmetric masks and nonzero diagonals for self-loops are supported; e.g., `jxs.graphs.grid_knn_mask(..., symmetrize=False)`). `KineticMLE` detects `ApplyMask` natively and keeps estimation on the fast decoupled `jax.vmap` per-site solver, where `chunk_size` bounds peak memory for large $N$.
- **Custom `KineticModel` subclasses, `filter_spec`, and general `constraint`:** Passing any custom `KineticModel` subclass, a custom `filter_spec`, or a general (non-`ApplyMask`) constraint from `jxs.constraints` (such as `ClipCouplings`, `NonnegativeCouplings`, `NormalizeRows`, or `Compose`; see [`../utilities.md`](../utilities.md)) automatically switches to the joint exact transition-NLL optimization path via `eqx.filter_grad`, supporting `LBFGS`, fused `FISTA`, and full-batch `Optax` with identical `Penalty` semantics. Use `jxs.fit(traj, inf.KineticMLE(), init_model=custom_kinetic)` to fit a custom kinetic model.
- **Return value:** `FitResult[ModelT]` (default `FitResult[KineticIsing]`) with `metric="penalized_transition_nll"`, `history`, `converged`, and `n_steps`. Roll out trajectories with `jxs.evolve(model, n_steps, return_trajectory=True, key=key)` (returning `traj` directly) and evaluate exact transition likelihoods via `jxs.transition_nll(traj, res.model)`, `jxs.transition_nll(states, res.model, next_states=next_states)`, `jxs.log_transition_prob(traj, res.model)`, or `jxs.log_transition_prob(states, res.model, next_states=next_states)`.

```python
import jax
import jax_spin as jxs
from jax_spin import inference as inf

# Simulate a trajectory directly with jxs.evolve
traj = jxs.evolve(
    true_kinetic, n_steps=5000, return_trajectory=True, key=jax.random.PRNGKey(0)
)

# Smooth L-BFGS fit on a 2D (T, N) or 3D (B, T, N) trajectory
res_lbfgs = jxs.fit(
    traj,
    inf.KineticMLE(
        penalty=inf.Penalty(l2=1e-4),
        solver=inf.LBFGS(max_steps=100),
    ),
)

# Sparse directed network discovery (auto-selects FISTA() when l1 > 0)
res_sparse = jxs.fit(
    traj,
    inf.KineticMLE(
        penalty=inf.Penalty(l1=0.02),
        solver=inf.FISTA(max_steps=200),
        chunk_size=128,
    ),
)

# Directed masking on the fast decoupled path via ApplyMask
directed_mask = jxs.graphs.grid_knn_mask(4, 4, k=4, periodic=False, symmetrize=False)
res_masked = jxs.fit(
    traj_grid,
    inf.KineticMLE(
        constraint=jxs.constraints.ApplyMask(directed_mask),
    ),
)

# Explicit paired transitions (states, next_states) of shape (M, N)
res_pairs = jxs.inference.fit_transitions(states, next_states)
pair_nll = jxs.transition_nll(states, res_pairs.model, next_states=next_states)

# Fit with default KineticMLE settings
res_quick = jxs.fit(traj, jxs.inference.KineticMLE())
```
