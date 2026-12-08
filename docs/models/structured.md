# Sparse, Structured & Interpolated Models

For large $N$, materializing a dense $N \times N$ coupling matrix is unnecessary when interactions are sparse, low-rank, or translation-invariant. Every model below implements the standard `EnergyModel` protocol (including `unpenalized_fields = ("h",)` and fast vectorized `batch_energy(states)`), supports zero-template `jxs.save` / `jxs.load`, and is re-exported directly from `jax_spin.models`.

---

## `SparseCouplings` & `SparseIsing` (`jax_spin.models.sparse`)

`SparseCouplings` stores an undirected pairwise coupling matrix in padded neighbor-list format `(neighbors, weights, mask, rev_slot)` of shape `(N, max_deg)` with no self-loops and symmetric edge weights. Its structural arrays are declared in `frozen_fields = ("neighbors", "mask", "rev_slot")` so `jxs.models.default_filter_spec` trains only `weights`.

`SparseIsing` composes `couplings: SparseCouplings` and external fields `h: jnp.ndarray`, exposing read-only `.neighbors`, `.weights`, `.mask`, `.rev_slot`, and `.max_degree` properties:

```math
H(s) = -\frac{1}{2} \sum_{i=1}^N \sum_{a : \text{mask}_{i,a}} w_{i,a}\,s_i\,s_{\text{nbr}_{i,a}} - \sum_{i=1}^N h_i s_i.
```

- **Complexity & scaling:** $O(k)$ `local_field` / `conditional_logit` / `energy_diff`, $O(Nk)$ `energy` / `conditional_logits`, and $O(MNk)$ `batch_energy` ($k = \text{max\_deg}$). Supports automatic colored block Gibbs (`Gibbs(update="auto")` and `smp.advance_chain(..., kernel=smp.GibbsKernel(update="auto"))`), microbatched exact `Pseudolikelihood(microbatch_size=...)`, and the specialized sparse sufficient-statistics `MLE`/`SNIS` fast path.
- **Constructors & serialization:** All factories default to `dtype=None` (honoring JAX's active floating default). `SparseCouplings` provides `from_edges(n_spins, edges, edge_weights=None, *, dtype=None)`, `random_from_edges(n_spins, edges, *, coupling_scale=None, dtype=None, key)`, `from_adjacency_mask(mask, weights=None, *, dtype=None)`, and `from_dense(J, *, mask=None)`; `SparseIsing` adds the optional field vector `h=None` (`from_edges`, `from_adjacency_mask`), `from_dense(J, h, *, mask=None)`, and `random_from_edges(n_spins, edges, *, coupling_scale=None, field_scale=0.3, dtype=None, key)`. Both also provide `to_dense()` and persist via `jxs.save` / `jxs.load`. For large grids without dense `(N, N)` masks, pair `from_edges` / `random_from_edges` with `jxs.graphs.grid_lattice_edges` or `jxs.graphs.grid_knn_edges`.

```python
import jax.numpy as jnp
import jax_spin as jxs

edges = jxs.graphs.grid_lattice_edges(16, 16, radius=1, periodic=True)
sparse_model = jxs.models.SparseIsing.from_edges(256, edges, h=jnp.zeros(256))
mask = jxs.graphs.grid_knn_mask(
    16, 16, k=4, periodic=True
)  # symmetrize=True by default
```

---

## `LowRankSparseIsing` (`jax_spin.models.low_rank`)

Combines a rank-$`R`$ factorized coupling matrix with an optional `SparseCouplings` residual:

```math
J_{ij} = \begin{cases} \displaystyle\sum_{r=1}^R d_r U_{ir} U_{jr} + J^{\text{sparse}}_{ij}, & i \neq j, \\ 0, & i = j, \end{cases}
```

where $U \in \mathbb{R}^{N \times R}$ and signed eigenvalues $d \in \mathbb{R}^R$ support both ferromagnetic ($d_r > 0$) and antiferromagnetic ($d_r < 0$) modes. The diagonal contribution $\sum_{r=1}^R d_r U_{ir}^2$ is subtracted analytically without materializing an $N \times N$ matrix, giving $O(NR + k)$ uncached single-site `local_field` / `conditional_logit`, $O(R + k)$ cached single-site updates during Gibbs/Metropolis sweeps (via `init_sampler_cache` / `conditional_logit_cached` / `update_sampler_cache`), $O(NR + Nk)$ `energy` / `conditional_logits`, and $O(M(NR + Nk))$ `batch_energy`.

Convenience constructors and helpers include:
- `LowRankSparseIsing.zeros(n_spins, rank, *, sparse=None, dtype=None)` — zero-initialized model.
- `LowRankSparseIsing.random(n_spins, rank, *, coupling_scale=None, field_scale=0.3, sparse=None, dtype=None, key)` — draws $U_{ir} \sim \mathcal{N}(0, 1/N)$, $d_r \sim \mathcal{N}(0, \text{coupling\_scale}^2)$ (default $1/\sqrt{\max(R, 1)}$), and $h_i \sim \mathcal{N}(0, \text{field\_scale}^2)$.
- `to_dense()` and zero-template `jxs.save` / `jxs.load`.

```python
import jax
import jax_spin as jxs

sparse_res = jxs.models.SparseCouplings.from_adjacency_mask(mask)
lr_init = jxs.models.LowRankSparseIsing.zeros(256, rank=4, sparse=sparse_res)
lr_rand = jxs.models.LowRankSparseIsing.random(
    256, rank=4, sparse=sparse_res, key=jax.random.PRNGKey(0)
)
```

---

## `LatticeIsing` (`jax_spin.models.lattice`)

1D or 2D translation-invariant Ising lattice parameterized by unique half-space neighbor offsets $\Delta_1, \dots, \Delta_K$ and shared scalar couplings $w_1, \dots, w_K$ (with scalar `()`, `(1,)`, or per-site `(N,)` external fields `h`), supporting periodic (`periodic=True`) or open (`periodic=False`) boundary conditions:

```math
H(s) = -\sum_{k=1}^K w_k \sum_{x} s_x s_{x + \Delta_k} - \sum_x h_x s_x.
```

Provides $O(K)$ `local_field(state, idx)` / `conditional_logit(state, idx)`, vectorized `batch_energy(states)`, automatic analytical colored block Gibbs (`Gibbs(update="auto")` and `smp.advance_chain(..., kernel=smp.GibbsKernel(update="auto"))`), convenience constructors `LatticeIsing.grid_1d(length, *, radius=1, periodic=True, weights=None, h=None, dtype=None)` and `LatticeIsing.grid_2d(height, width, *, radius=1, periodic=True, weights=None, h=None, dtype=None)`, `to_dense()`, and zero-template `jxs.save` / `jxs.load`:

```python
import jax.numpy as jnp
import jax_spin as jxs

ising_2d = jxs.models.LatticeIsing.grid_2d(
    32, 32, radius=1, periodic=True, weights=0.44, h=0.0
)
ising_1d = jxs.models.LatticeIsing.grid_1d(
    128, radius=2, periodic=False, weights=jnp.array([0.5, -0.1])
)
```

---

## `Interpolated` (`jax_spin.models.interpolated`)

Thermodynamic bridge between any two models `model_a` ($\beta = 0$) and `model_b` ($\beta = 1$) over the same spin space:

```math
H_\beta(s) = (1 - \beta)\,H_a(s) + \beta\,H_b(s), \qquad \operatorname{logit}_\beta(s, i) = (1 - \beta)\,\operatorname{logit}_a(s, i) + \beta\,\operatorname{logit}_b(s, i).
```

`beta` may be a traced JAX scalar inside `jax.lax.scan`, and `batch_energy`, sampler-cache hooks, and block-Gibbs graph coloring (when either endpoint is an `Independent` model) forward cleanly—powering `jxs.log_partition(..., est.AIS(...))` and `jxs.sample(..., smp.ParallelTempering(...))` without recompilation across temperatures. Also supports zero-template `jxs.save` / `jxs.load` when both endpoint models are built-in types.

```python
import jax.numpy as jnp
import jax_spin as jxs

base = jxs.models.Independent(jnp.zeros(ising_2d.n_spins))
mid = jxs.models.Interpolated(base, ising_2d, beta=0.5)
```
