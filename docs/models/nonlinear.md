# Nonlinear Local-Field Models, Potentials, Constraints & Graphs

## `NonlinearIsing` (`jax_spin.models.nonlinear`)

Applies a differentiable scalar potential $V$ to each spin's linear local field $`(Js)_i`$:

```math
H(s) = -\sum_{i=1}^N \Big[s_i\,V\big((Js)_i\big) + h_i s_i\Big],
```

where $J \in \mathbb{R}^{N \times N}$ has zero diagonal and **may be asymmetric**, and $h \in \mathbb{R}^N$ is the external field / site bias vector.

Flipping spin $i$ perturbs the local fields $`f_j = (Js)_j`$ of every spin $j$ with $J_{ji} \neq 0$, producing an exact back-action term in the conditional logit:

```math
\operatorname{logit}_i(s) = 2\Big(V\big((Js)_i\big) + h_i\Big) + \sum_{j=1}^N s_j\,\Big[V(f_j^+) - V(f_j^-)\Big],
```

where $`f^\pm = Js + (\pm 1 - s_i)\,J_{:, i}`$. During MCMC sweeps, `NonlinearIsing` caches $f = Js$ via `init_sampler_cache` / `conditional_logit_cached` / `update_sampler_cache` so each single-site update runs in $O(N)$ instead of $O(N^2)$.

Convenience constructors include `NonlinearIsing.zeros(n_spins, potential, *, dtype=None)` and `NonlinearIsing.random(n_spins, potential, *, coupling_scale=None, field_scale=0.3, dtype=None, key)` (`dtype=None` uses JAX's active floating default). Built-in potentials (`IdentityPotential`, `PiecewiseLinearPotential`, `PerSitePotential`) support zero-template `jxs.save` / `jxs.load`. Arbitrary callable or Equinox module potentials can be persisted with `jxs.save(path, model)` and reloaded via `jxs.load(path, like=template)`.

---

## Anchored Scalar Potentials (`jax_spin.models.potentials`)

All built-in potentials inherit from **`Potential` (`eqx.Module, ABC`)**, which defines `__call__(self, x: jnp.ndarray) -> jnp.ndarray`:

- **`IdentityPotential()`:** Parameter-free linear potential $V(x) = x$.
- **`PiecewiseLinearPotential(knots, values)`:** Shared piecewise-linear potential anchored at zero:

  ```math
  V(x) = \operatorname{interp}(x; \text{knots}, \text{values}) - \operatorname{interp}(0; \text{knots}, \text{values}),
  ```

  guaranteeing $V(0) = 0$ with clamped extrapolation outside `[knots[0], knots[-1]]`. Use `PiecewiseLinearPotential.uniform(n_segments, h_max, *, dtype=None)` to create a zero-initialized grid on `[-h_max, h_max]`.
- **`PerSitePotential(knots, values)`:** Site-indexed anchored piecewise-linear potentials with arrays of shape `(N, n_knots)`. Use `PerSitePotential.uniform(n_spins, n_segments, h_max, *, dtype=None)` to create a zero-initialized per-site grid on `[-h_max, h_max]`.

Both piecewise-linear classes declare `frozen_fields = ("knots",)`, so `jxs.models.default_filter_spec` automatically freezes knot locations while optimizing `values`.

```python
import jax.numpy as jnp
import jax_spin as jxs

mask = jxs.graphs.grid_knn_mask(4, 4, k=4, periodic=True)
pot = jxs.models.PiecewiseLinearPotential.uniform(n_segments=16, h_max=2.0)

ebm_zero = jxs.models.NonlinearIsing.zeros(16, potential=pot)
ebm = jxs.models.NonlinearIsing(
    J=jnp.where(mask, 0.1, 0.0), h=jnp.zeros(16), potential=pot
)
```

---

## Topology Masks & Edge Lists (`jax_spin.graphs`)

- **`grid_knn_mask(height, width, k, *, periodic=True, symmetrize=True)`:** Constructs a deterministic `(H*W, H*W)` boolean adjacency mask on a rectangular 2D grid using torus-wrapped (default `periodic=True`) or open Euclidean distances with stable row-major tie-breaking. Returns the undirected union mask by default (`symmetrize=True`, matching `grid_knn_edges`); pass `symmetrize=False` for the directed out-degree-`k` mask.
- **`grid_lattice_mask(height, width, *, radius=1, periodic=True)`:** Constructs a symmetric zero-diagonal `(H*W, H*W)` boolean adjacency mask for a 2D lattice up to Euclidean distance shell `radius` (matching `grid_lattice_edges` and `LatticeIsing.grid_2d`).
- **`grid_lattice_edges(height, width, *, radius=1, periodic=True)`:** Constructs an $O(Nk)$ `int32` canonical undirected edge list of shape `(E, 2)` for a 2D lattice up to shell `radius` (`radius=1` gives 4-neighbor nearest couplings, `radius=2` adds diagonal next-nearest neighbors) without allocating a dense `(N, N)` matrix (ideal for `SparseIsing.from_edges`).
- **`grid_knn_edges(height, width, k, *, periodic=True)`:** Constructs an $O(Nk)$ `int32` canonical undirected edge list matching `grid_knn_mask(..., symmetrize=True)` without dense `(N, N)` allocation.
- **`edges_to_mask(n_spins, edges, *, symmetric=True)` / `mask_to_edges(mask, *, symmetric=True)`:** Convert between `(E, 2)` integer edge lists and `(N, N)` boolean adjacency masks.

See [`utilities.md`](../utilities.md) for full details on `jax_spin.graphs`.

---

## Training Constraints (`jax_spin.constraints`) & Parameter Filters (`jax_spin.models`)

Composable post-update projections that return the same concrete model type for `Pseudolikelihood`, `ExactMLE`, `MLE`, `NCE`, and `KineticMLE`:
- **`EnforceInvariants()`:** Delegates to `model.project_invariants()`, projecting `Ising` (symmetric, zero-diagonal), `NonlinearIsing` (zero-diagonal), `SparseIsing`, and `LowRankSparseIsing` onto their structural invariants.
- **`ApplyMask(mask)`:** Zeros entries of `model.J` outside boolean `mask`. Symmetric models (`Ising`) require a symmetric `mask`; asymmetric models (`NonlinearIsing`, `KineticIsing`) allow asymmetric masks. Also recognized natively by the fast decoupled paths of `DecoupledPseudolikelihood(constraint=ApplyMask(mask))` and `KineticMLE(constraint=ApplyMask(mask))`.
- **`ClipCouplings(min_val=None, max_val=None)` / `NonnegativeCouplings()`:** Clips coupling parameters to `[min_val, max_val]` (or `>= 0` for ferromagnetic constraints) on `Ising`, `NonlinearIsing`, `KineticIsing`, `SparseIsing`, and `LatticeIsing`, preserving zero-diagonal and sparse padding invariants.
- **`NormalizeRows(eps=1e-12)`:** Idempotent projection of nonzero rows of `model.J` to unit $\ell_2$ norm on asymmetric dense-`J` models (`NonlinearIsing`, `KineticIsing`), removing scale degeneracy between couplings and a learned potential $V$. Symmetric models (`Ising`, `SparseIsing`, `LatticeIsing`, `LowRankSparseIsing`) raise `TypeError`.
- **`Compose(*constraints)`:** Applies constraints sequentially left-to-right.

PyTree parameter filters live in **`jax_spin.models`**:
- **`jxs.models.default_filter_spec(model)`:** Selects trainable inexact array leaves while excluding `frozen_fields` (e.g., potential `knots`, sparse graph index arrays).
- **`jxs.models.resolve_filter_spec(model, filter_spec=None)`:** Resolves a filter spec into an explicit full-leaf boolean PyTree matching `model`.
- **`jxs.models.default_penalty_filter_spec(model, *, filter_spec=None, penalize_fields=False)`:** Starts from `filter_spec` (or `default_filter_spec`) and excludes attributes listed in each module's `unpenalized_fields` (`("h",)` by default on `SpinModel`) unless `penalize_fields=True`.
- **`jxs.models.count_parameters(model, filter_spec=None)`:** Counts trainable scalar parameters.

See [`utilities.md`](../utilities.md) for the complete `jax_spin.constraints` reference.

```python
import jax_spin as jxs
from jax_spin import constraints, inference as inf

mask = jxs.graphs.grid_knn_mask(4, 4, k=4, periodic=True)
constraint = constraints.Compose(
    constraints.ApplyMask(mask),
    constraints.NormalizeRows(),
)
res = jxs.fit(
    X,
    inf.Pseudolikelihood(
        penalty=inf.Penalty(l2=1e-3),
        solver=inf.Optax.adam(1e-2, max_steps=200),
        constraint=constraint,
    ),
    init_model=ebm,
)
print('Trainable parameters:', jxs.models.count_parameters(res.model))
```
