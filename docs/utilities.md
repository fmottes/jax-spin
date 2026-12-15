# Utilities: `stats`, `graphs`, `constraints`, and Serialization

[Documentation Home](README.md)

This guide covers the four utility surfaces shared across `jax-spin` workflows:

- **`jxs.stats`** — Pure data-level moments, covariance denoising, validation, and `{0, 1} ↔ {-1, +1}` encoding.
- **`jxs.graphs`** — Deterministic 2D grid/lattice and $k$-NN topologies as dense boolean masks or $O(Nk)$ edge lists.
- **`jxs.constraints`** — Composable PascalCase Equinox projections applied during optimization.
- **`jxs.save` / `jxs.load`** — Self-contained, pickle-free model archives.

---

## 1. Empirical Statistics & Encoding (`jxs.stats`)

`jax_spin.stats` operates purely on spin data arrays (no model dependency). Model-dependent expectations live in [`jxs.estimation`](estimation/exact.md) (for example `jxs.estimation.moments` and `jxs.estimation.rao_blackwell_moments`).

| Function | Signature | Description |
| --- | --- | --- |
| `magnetizations` | `magnetizations(X) -> (N,)` | Mean spin magnetizations $m_i = \langle s_i \rangle$. |
| `covariance` | `covariance(X) -> (N, N)` | Population (`ddof=0`) connected covariance $C_{ij} = \langle s_i s_j \rangle - m_i m_j$, with $C_{ii} = 1 - m_i^2$. |
| `second_moments` | `second_moments(X) -> (N, N)` | Uncentered second moments $\chi_{ij} = \langle s_i s_j \rangle$, automatically promoting integer arrays (e.g. `int8`) to floating point before `X.T @ X` to prevent overflow. |
| `moments` | `moments(X) -> (m, s2)` | Convenience pair `(magnetizations(X), second_moments(X))`, mirroring `jxs.estimation.moments` and `jxs.estimation.rao_blackwell_moments`. |
| `denoise_covariance` | `denoise_covariance(C, n_samples, *, method='marchenko_pastur') -> (N, N)` | Random-matrix Marchenko–Pastur bulk eigenvalue filtering on the Pearson correlation matrix, preserving the input variances and symmetry. |
| `validate_spin_data` | `validate_spin_data(X, eps=1e-6) -> None` | Validates that `X` is a non-empty 2D real numeric array with entries in $`\{-1, +1\}`$ (JIT-safe: checks shape/dtype statically and skips host value checks on JAX tracers). |
| `binary_to_spins` | `binary_to_spins(X, *, validate=True, dtype=jnp.int8)` | Converts `{0, 1}` or boolean arrays of any shape to `{-1, +1}` spins. |
| `spins_to_binary` | `spins_to_binary(X, *, validate=True, dtype=jnp.int8)` | Converts `{-1, +1}` spin arrays of any shape to `{0, 1}` values. |

### Example

```python
import jax.numpy as jnp
import jax_spin as jxs

# Convert {0, 1} or boolean observations to compact int8 {-1, +1} spins
X_bin = jnp.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
X = jxs.stats.binary_to_spins(X_bin)  # int8 in {-1, +1}

# Empirical moments
m = jxs.stats.magnetizations(X)
C = jxs.stats.covariance(X)
m2, s2 = jxs.stats.moments(X)  # m2 == m, s2 == jxs.stats.second_moments(X)

# Explicit Marchenko–Pastur denoising before analytic inference
C_clean = jxs.stats.denoise_covariance(C, n_samples=X.shape[0])
res = jxs.inference.fit_moments(
    jxs.inference.MeanField(ridge=0.1), magnetizations=m, covariance=C_clean
)
```

---

## 2. Graphs & Topology Masks (`jxs.graphs`)

`jax_spin.graphs` constructs deterministic 2D grid topologies and converts cleanly between boolean adjacency masks `(N, N)` and canonical `int32` edge lists `(E, 2)`. All functions default to **undirected** graphs (`symmetrize=True` / `symmetric=True`), matching symmetric equilibrium models (`Ising`, `SparseIsing`, `LatticeIsing`).

| Function | Signature | Output |
| --- | --- | --- |
| `grid_lattice_edges` | `grid_lattice_edges(height, width, *, radius=1, periodic=True)` | Canonical `int32` undirected edge list `(E, 2)` ($u < v$) up to Euclidean distance shell `radius` in $O(Nk)$ memory (matching `LatticeIsing.grid_2d`). |
| `grid_lattice_mask` | `grid_lattice_mask(height, width, *, radius=1, periodic=True)` | Symmetric boolean mask `(N, N)` with zero diagonal matching `grid_lattice_edges`. |
| `grid_knn_edges` | `grid_knn_edges(height, width, k, *, periodic=True)` | Canonical `int32` undirected $k$-NN edge list `(E, 2)` constructed in $O(Nk)$ memory without allocating a dense `(N, N)` distance matrix. |
| `grid_knn_mask` | `grid_knn_mask(height, width, k, *, periodic=True, symmetrize=True)` | Boolean `(N, N)` $k$-NN adjacency mask (undirected union by default; pass `symmetrize=False` for a directed mask with $k$ entries per row). |
| `edges_to_mask` | `edges_to_mask(n_spins, edges, *, symmetric=True)` | Converts an `(E, 2)` integer edge list into a boolean `(N, N)` mask (`mask \| mask.T` when `symmetric=True`). |
| `mask_to_edges` | `mask_to_edges(mask, *, symmetric=True)` | Converts a square boolean `(N, N)` mask into sorted `int32` `(E, 2)` edges (validates symmetry and zero diagonal when `symmetric=True`; returns all directed `(u, v)` pairs when `symmetric=False`). |

### Example

```python
import jax_spin as jxs

# Large-N sparse graph in O(Nk) memory (no dense N x N matrix)
edges = jxs.graphs.grid_lattice_edges(32, 32, radius=1, periodic=True)
sparse_model = jxs.models.SparseIsing.from_edges(32 * 32, edges)

# Dense boolean masks for constrained dense inference
mask_sym = jxs.graphs.grid_knn_mask(6, 6, k=4, periodic=True)  # undirected by default
mask_dir = jxs.graphs.grid_knn_mask(
    6, 6, k=4, periodic=False, symmetrize=False
)  # directed

# Round-trip between edge lists and masks
edges_from_mask = jxs.graphs.mask_to_edges(mask_sym)
mask_roundtrip = jxs.graphs.edges_to_mask(36, edges_from_mask)
```

---

## 3. Training Constraints (`jxs.constraints`)

For [structured kinetic models](models/kinetic.md#structured-kinetic-models), specify incoming edges directly with `SparseKineticIsing.from_edges`. Each pair `(i, j)` selects the influence of spin `j` on spin `i`. `LowRankSparseKineticIsing` supports invariant projection on its optional sparse residual. Dense masking, clipping and row normalization do not apply to its factorized matrix.

A constraint is a JIT-compatible callable that accepts a model and returns the same concrete model type. Built-in constraints are stateless Equinox modules. Pass a supported `constraint=` to `Pseudolikelihood`, `ExactMLE`, `MLE`, `NCE`, or `KineticMLE` to project parameters after each update. `DecoupledPseudolikelihood` supports symmetric `ApplyMask` constraints.

| Constraint | Signature | Behavior |
| --- | --- | --- |
| `ApplyMask` | `ApplyMask(mask)` | Zeros coupling entries outside a square boolean `mask` on dense-coupling models (`Ising`, `NonlinearIsing`, `KineticIsing`, `NonlinearKineticIsing`). Only `Ising` requires a symmetric mask. The decoupled solvers recognize this constraint for `Ising` and `KineticIsing`. |
| `ClipCouplings` | `ClipCouplings(min_val=None, max_val=None)` | Clips coupling parameters to `[min_val, max_val]` on models supporting coupling bounds (`Ising`, `NonlinearIsing`, `KineticIsing`, `NonlinearKineticIsing`, `SparseIsing`, `SparseKineticIsing`, `LatticeIsing`) while preserving model invariants (such as zero diagonals and sparse padding slots). |
| `NonnegativeCouplings` | `NonnegativeCouplings()` | Ferromagnetic projection enforcing couplings $\ge 0$. |
| `NormalizeRows` | `NormalizeRows(eps=1e-12)` | Idempotent unit-$`\ell_2`$ row normalization for asymmetric coupling matrices (`NonlinearIsing`, `KineticIsing`, `NonlinearKineticIsing`, `SparseKineticIsing`). Rejected on symmetric-coupling models. Rows with norm $\le \text{eps}$ are left unchanged. |
| `EnforceInvariants` | `EnforceInvariants()` | Restores structural invariants via `model.project_invariants()`. |
| `Compose` | `Compose(*constraints)` | Applies projections sequentially from left to right. |

> **Parameter freezing & counting:** PyTree filter helpers live in `jxs.models`—specifically `jxs.models.default_filter_spec`, `jxs.models.default_penalty_filter_spec`, `jxs.models.resolve_filter_spec`, and `jxs.models.count_parameters`.

### Example

```python
import jax_spin as jxs

mask = jxs.graphs.grid_lattice_mask(4, 4, periodic=True)
proj = jxs.constraints.Compose(
    jxs.constraints.ApplyMask(mask),
    jxs.constraints.NonnegativeCouplings(),
)

# Joint Pseudolikelihood with composed projection
est_joint = jxs.inference.Pseudolikelihood(constraint=proj)

# Decoupled Pseudolikelihood & KineticMLE detect ApplyMask on their fast path
est_pl_fast = jxs.inference.DecoupledPseudolikelihood(
    constraint=jxs.constraints.ApplyMask(mask)
)
est_kin_fast = jxs.inference.KineticMLE(
    constraint=jxs.constraints.ApplyMask(
        jxs.graphs.grid_knn_mask(4, 4, k=4, periodic=False, symmetrize=False)
    ),
)
```

---

## 4. Model Serialization (`jxs.save` / `jxs.load`)

`jxs.save` and `jxs.load` store models in self-contained, **pickle-free** ZIP archives containing UTF-8 JSON metadata (`metadata.json`, recording format version, `jax-spin` version, and schema/structure) plus NumPy `.npy` array payloads (`allow_pickle=False`).

- **No silent suffixing:** Any filename or extension (e.g. `"model.jxs"`, `"checkpoint.zip"`) is used verbatim.
- **Atomic writes:** Saving to a filesystem path writes to a temporary file in the target directory and commits via `os.replace`, preventing partially written checkpoints.
- **Stream support:** Both `jxs.save` and `jxs.load` accept binary file-like objects (`io.BytesIO`, open binary handles) in addition to `str` / `os.PathLike`.
- **Built-in models reload directly:** `Ising`, `Independent`, `SparseCouplings`, `SparseIsing`, `LowRankSparseIsing`, `LatticeIsing`, `KineticIsing`, `DirectedSparseCouplings`, `SparseKineticIsing`, `LowRankSparseKineticIsing`, `Interpolated`, `NonlinearIsing` and `NonlinearKineticIsing` with built-in potentials (`IdentityPotential`, `PiecewiseLinearPotential`, `PerSitePotential`), and `DenseAssociativeMemory` with built-in interactions (`PolynomialInteraction`, `LogSumExpInteraction`) declare schemas internally and reload via `jxs.load(path)` with no extra arguments.
- **Custom models, potentials & interactions:** Any custom `SpinModel` subclass, `NonlinearIsing` or `NonlinearKineticIsing` with an arbitrary callable / Equinox module potential, or `DenseAssociativeMemory` with an arbitrary callable / Equinox module interaction is saved as a `custom_pytree` and reloaded by passing a structural template via `jxs.load(path, like=template)` (which verifies module/qualname, leaf count, and leaf shapes).
- **Save models, not results:** Pass `result.model` (not `FitResult` or `NCEResult`) to `jxs.save`.

```python
import io
import jax
import jax_spin as jxs

model = jxs.models.Ising.random(8, key=jax.random.PRNGKey(0))

# Save atomically to disk (optional compressed=True for ZIP_DEFLATED)
jxs.save('ising_model.jxs', model, compressed=True)
reloaded = jxs.load('ising_model.jxs')

# Or round-trip through an in-memory binary stream
buf = io.BytesIO()
jxs.save(buf, model)
buf.seek(0)
reloaded_mem = jxs.load(buf)

# Custom SpinModel or custom potential requires a matching template
# restored = jxs.load('custom.jxs', like=template_model)
```
