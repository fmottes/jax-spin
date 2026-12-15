# Models (`jax_spin.models`)

## Contents

- **[`ising.md`](ising.md)** — `Ising` and `Independent`
- **[`nonlinear.md`](nonlinear.md)** — `NonlinearIsing`, anchored scalar potentials (`Potential`, `IdentityPotential`, `PiecewiseLinearPotential`, `PerSitePotential`), `jax_spin.constraints`, and `jax_spin.graphs`
- **[`associative.md`](associative.md)** — `DenseAssociativeMemory` (`ModernHopfield`) and overlap interactions (`Interaction`, `PolynomialInteraction`, `LogSumExpInteraction`)
- **[`structured.md`](structured.md)** — `SparseCouplings`, `SparseIsing`, `LowRankSparseIsing`, `LatticeIsing`, and `Interpolated`
- **[`kinetic.md`](kinetic.md)** — Dense, sparse, low-rank and nonlinear synchronous kinetic models

---

## The `SpinModel` Hierarchy (`EnergyModel` & `KineticModel`)

All models in `jax_spin.models` inherit from `SpinModel` (`jax_spin.models.base`), which defines the shared spin-model contract (`n_spins`, `conditional_logits(state)`, `unpenalized_fields = ("h",)`, `symmetric_couplings = False`, `project_invariants()`, and `project_gradient(grad)`):

- **`EnergyModel(SpinModel)`** — equilibrium energy-based models defining $P(s) = Z^{-1}\exp(-H(s))$: `Ising`, `Independent`, `SparseIsing`, `LowRankSparseIsing`, `LatticeIsing`, `NonlinearIsing`, `DenseAssociativeMemory` (`ModernHopfield`), `Interpolated`.
- **`KineticModel(SpinModel)`** — pure mathematical specification for discrete-time synchronous Markov chains defining $`P(s' \mid s) = \prod_i \sigma(s'_i\,\mathrm{logit}_i(s))`$: `KineticIsing`, `SparseKineticIsing`, `LowRankSparseKineticIsing`, `NonlinearKineticIsing` (and any user-defined `KineticModel` subclass). Exposes `log_transition_prob(state_t, state_next)` and `step(state, *, temperature=1.0, clamp_spins=None, key)`; trajectory rollouts, likelihoods, and inference use `jxs.evolve`, `jxs.log_transition_prob`, `jxs.transition_nll`, and `jxs.fit` / `KineticMLE`.

### The `EnergyModel` Conditional-Logit Protocol

Every concrete `EnergyModel` subclass implements:
- `energy(state) -> scalar` — evaluates $H(s)$.
- `n_spins -> int` — number of spins $N$.

The base class derives batch and conditional calculations from `energy` and supplies identity projections. Subclasses may override these methods.
- `batch_energy(states) -> (M,)` — defaults to `eqx.filter_vmap(self.energy)(states)`; overridden with fast vectorized implementations on `Ising`, `Independent`, `SparseIsing`, `LowRankSparseIsing`, `LatticeIsing`, `DenseAssociativeMemory`, and `Interpolated`
- `conditional_logit(state, idx) -> scalar`
- `conditional_logits(state) -> (N,)`
- `energy_diff(state, idx) -> scalar` — exact single-flip energy change $`s_i\,\mathrm{logit}_i(s)`$
- `neg_log_pseudolikelihood(state) -> scalar`
- `project_invariants() -> Self` and `project_gradient(grad) -> Self`
- `exact_log_partition() -> scalar | None` returns a differentiable exact normalizer when available.

Models can opt into incremental sampling by implementing the internal sampler cache capability. The sampler falls back to ordinary `conditional_logit` when the capability is absent.

### Dtypes, Regularization & PyTree Parameter Utilities

- **Default floating dtype (`dtype=None`):** All built-in model and potential factory constructors (`zeros`, `random`, `uniform`, `from_edges`, `from_adjacency_mask`, `random_from_edges`, `grid_1d`, `grid_2d`) accept `dtype: DTypeLike | None = None`, using JAX's active default floating dtype (`float64` when `jax_enable_x64` is enabled, otherwise `float32`).
- **PyTree parameter filters (`jax_spin.models`):** `SpinModel` declares `unpenalized_fields = ("h",)`, while structural index arrays (e.g. potential `knots`, sparse neighbor lists) declare `frozen_fields`. Four PyTree utilities are exported directly from `jax_spin.models`:
  - `default_filter_spec(model)` — selects trainable inexact array leaves while excluding `frozen_fields`.
  - `resolve_filter_spec(model, filter_spec=None)` — resolves a filter spec into an explicit full-leaf boolean PyTree matching `model`.
  - `default_penalty_filter_spec(model, *, filter_spec=None, penalize_fields=False)` — starts from `filter_spec` (or `default_filter_spec`) and excludes `unpenalized_fields` from L1/L2 regularization unless `penalize_fields=True`. Used automatically by `Pseudolikelihood`, `ExactMLE`, `MLE`, `NCE`, and `KineticMLE` via `Penalty`.
  - `count_parameters(model, filter_spec=None)` — counts scalar parameters selected by the filter spec.

### Core Identities

The single-site conditional log-odds are defined as

```math
\mathrm{logit}_i(s) \equiv \log P(s_i = +1 \mid s_{-i}) - \log P(s_i = -1 \mid s_{-i}) = H(s^{i \leftarrow -1}) - H(s^{i \leftarrow +1}),
```

where $s^{i \leftarrow \pm 1}$ replaces spin $i$ with $\pm 1$ while keeping $s_{-i}$ fixed. For any binary EBM this immediately yields:

```math
P(s_i = +1 \mid s_{-i}) = \sigma\!\big(\mathrm{logit}_i(s)\big), \qquad \mathbb{E}[s_i \mid s_{-i}] = \tanh\!\left(\frac{\mathrm{logit}_i(s)}{2}\right),
```

```math
\Delta H_i(s) \equiv H(s^{\text{flip } i}) - H(s) = s_i\,\mathrm{logit}_i(s),
```

where $\sigma(x) = (1 + e^{-x})^{-1}$. Because `jax_spin.sampling` (`jxs.sample`, `smp.advance_chain`), `jax_spin.inference` (`Pseudolikelihood`, `ExactMLE`, `MLE`, `NCE`), and `jax_spin.estimation` (`jxs.log_partition`, `jxs.log_prob`, `jxs.nll`, `est.moments`, `est.rao_blackwell_moments`) all program against this protocol, any custom `EnergyModel` works seamlessly across the library.

```python
import jax.numpy as jnp
import jax_spin as jxs


class UniformFieldModel(jxs.models.EnergyModel):
    h: jnp.ndarray  # shape (N,)

    @property
    def n_spins(self) -> int:
        return int(self.h.shape[0])

    def energy(self, state: jnp.ndarray) -> jnp.ndarray:
        return -jnp.dot(self.h, state)

    def conditional_logit(
        self, state: jnp.ndarray, idx: int | jnp.ndarray
    ) -> jnp.ndarray:
        return 2.0 * self.h[idx]

    def conditional_logits(self, state: jnp.ndarray) -> jnp.ndarray:
        return 2.0 * self.h
```

---

## Model Serialization (`jxs.save` / `jxs.load`)

All models persist via declarative I/O schemas to a self-contained, pickle-free ZIP archive (UTF-8 JSON metadata + `.npy` array payloads) using `jxs.save(path, model, *, compressed=False)` and `jxs.load(path, *, like=None)`. Filesystem writes are atomic (via a temporary file and `os.replace`), and `path` also accepts binary file-like streams (`IO[bytes]`, e.g. `io.BytesIO`):

- **Built-in models:** `Ising`, `Independent`, `SparseIsing`, `SparseCouplings`, `LowRankSparseIsing`, `LatticeIsing`, `KineticIsing`, `SparseKineticIsing`, `LowRankSparseKineticIsing`, `Interpolated`, `NonlinearKineticIsing` and `NonlinearIsing` with built-in potentials (`IdentityPotential`, `PiecewiseLinearPotential`, `PerSitePotential`), and `DenseAssociativeMemory` with built-in interactions (`PolynomialInteraction`, `LogSumExpInteraction`) reconstruct automatically with `jxs.load(path)` (no template required).
- **Custom models, potentials & interactions:** User-defined `SpinModel` (`EnergyModel` / `KineticModel`) subclasses, `NonlinearIsing` instances with arbitrary callable or Equinox module potentials, and `DenseAssociativeMemory` instances with arbitrary callable or Equinox module interactions save their array leaves and reload cleanly via `jxs.load(path, like=template)`.

```python
import jax_spin as jxs

jxs.save('ising.jxs', model)
reloaded = jxs.load('ising.jxs')
```

See [`utilities.md`](../utilities.md) for full details on serialization, constraints, graphs, and spin data utilities.
