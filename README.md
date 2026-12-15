<div align="center">

# jax-spin

**JAX-accelerated inverse Ising inference and generalized binary energy-based models.**

[Installation](#installation) · [Quick Start](#quick-start) · [Capabilities](#capabilities) · [Documentation](https://github.com/fmottes/jax-spin/blob/main/docs/README.md) · [Examples](https://github.com/fmottes/jax-spin/tree/main/examples) · [Citation](#citation)

</div>

`jax-spin` fits binary spin models ($s_i \in \lbrace -1, +1 \rbrace$), draws equilibrium samples, and simulates kinetic trajectories. It supports dense Ising, sparse and structured Ising, and custom energy-based models through [JAX](https://github.com/jax-ml/jax) and [Equinox](https://github.com/patrick-kidger/equinox).

## Installation

Requires **Python ≥ 3.12**.

```bash
pip install jax-spin
# or with uv
uv add jax-spin
```

Install `jax-spin[cuda12]` for CUDA 12 support or `jax-spin[viz]` for plotting. Use `jax-spin[cuda12,viz]` for both. For development, run `uv sync --group dev` in the repository.

## Quick Start

Sample a small Ising model, fit its couplings and fields, and score the fit on the training data.

```python
import jax
import jax_spin as jxs

k_model, k_sample = jax.random.split(jax.random.key(0))
model = jxs.Ising.random(10, key=k_model)
X = jxs.sample(model, jxs.Gibbs(n_samples=1000, n_chains=4), key=k_sample)

fitted = jxs.fit(X, jxs.Pseudolikelihood()).model
training_nll = jxs.nll(X, fitted)

print(f'Training NLL: {float(jxs.bits_per_spin(training_nll, fitted)):.3f} bits/spin')
```

`X` has shape `(n_samples, n_spins)` with entries in `{-1, +1}`. For data encoded as `{0, 1}`, use `jxs.stats.binary_to_spins(X)` before fitting.

Swap `jxs.Pseudolikelihood()` for another estimator (such as `jxs.Bethe()` or `jxs.MLE(...)`) to change the fitting method. Use `init_model=` to warm-start a fit or select a model family such as `SparseIsing`. See the [inference guide](https://github.com/fmottes/jax-spin/blob/main/docs/inference/README.md) for examples.

## Capabilities

Use `jxs.sample` to collect equilibrium draws, `jxs.sampling.advance_chain` to run a fixed number of sampling steps, and `jxs.evolve` to simulate a kinetic trajectory.

| Module | Capabilities | Guide |
| --- | --- | --- |
| `jxs.models` | `SpinModel` → `EnergyModel` / `KineticModel` hierarchy: `Ising`, `Independent`, `SparseIsing`, `LowRankSparseIsing`, `LatticeIsing`, `NonlinearIsing`, `DenseAssociativeMemory` (`ModernHopfield`), `KineticIsing`, `SparseKineticIsing`, `LowRankSparseKineticIsing`, `NonlinearKineticIsing`, and `Interpolated` | [Models](https://github.com/fmottes/jax-spin/blob/main/docs/models/README.md) |
| `jxs.inference` | Analytic (Mean-Field, TAP, IP, SM, Bethe), associative-memory (`Hebb`, `Storkey`, `KanterSompolinsky`), `IndependentMLE`, `ExactMLE`, `Pseudolikelihood`, `DecoupledPseudolikelihood`, MCMC-`MLE` (+ `SNIS`), `NCE`, and `KineticMLE` with shared `Penalty` and `LBFGS` / `FISTA` / `Optax` solvers | [Inference](https://github.com/fmottes/jax-spin/blob/main/docs/inference/README.md) |
| `jxs.sampling` | JIT-compiled `Gibbs` (with automatic colored block updates for sparse/lattice models), `Metropolis`, `ParallelTempering`, `advance_chain` / `evolve`, and convergence diagnostics (`ess`, `rhat`, `autocorrelation`) | [Sampling](https://github.com/fmottes/jax-spin/blob/main/docs/sampling/README.md) |
| `jxs.estimation` | `Exact` partition functions ($N \le 24$), Annealed Importance Sampling (`AIS`), Stepping-Stone & Thermodynamic Integration from `ParallelTempering`, `log_prob`, `nll`, `log_transition_prob`, `transition_nll`, `bits_per_spin`, and `rao_blackwell_moments` | [Estimation](https://github.com/fmottes/jax-spin/blob/main/docs/estimation/README.md) |
| `jxs.stats`, `graphs`, `constraints` | Empirical moments, Marchenko–Pastur covariance denoising, lattice and $k$-NN graphs & mask/edge conversions, composable training projections, and pickle-free `save`/`load` | [Utilities](https://github.com/fmottes/jax-spin/blob/main/docs/utilities.md) |

> **Sampling scope:** `jxs.sampling` provides a compact, JIT-compiled set of samplers—including automatic colored block Gibbs for sparse and lattice models—built for inference, thermodynamic estimation, and diagnostics. For general heterogeneous/multi-body factor graphs and thermodynamic hardware prototyping, see [`thrml`](https://github.com/extropic-ai/thrml).

## Conventions

Binary configurations use $s_i \in \lbrace -1, +1 \rbrace$ with $P(s) = Z^{-1} \exp(-H(s))$. For `Ising`,

```math
H(s) = -\frac{1}{2} s^\top J s - h^\top s, \qquad J = J^\top, \quad \mathrm{diag}(J) = 0.
```

- **Stateless & uniform:** Estimators, samplers, and $\log Z$ methods are frozen dataclasses; every estimator returns a `FitResult` (or `NCEResult`), and `Penalty` leaves external fields `h` unpenalized by default.
- **Explicit randomness:** Stochastic routines take a keyword-only JAX PRNG `key`; deterministic estimators (analytic methods, full-batch `Pseudolikelihood`, `KineticMLE`) need none.
- **Float64 for $\log Z$:** Enable `jax.config.update("jax_enable_x64", True)` for high-precision `AIS` or `ParallelTempering` partition-function estimates.

## Documentation & Examples

- [`docs/`](https://github.com/fmottes/jax-spin/blob/main/docs/README.md) — Mathematical formulations, API guides, and worked examples across models, inference, sampling, estimation, and utilities.
- [`examples/`](https://github.com/fmottes/jax-spin/tree/main/examples) — Jupyter notebooks for getting started, inverse-Ising comparisons, associative memory, MCMC diagnostics, structured/sparse models, and kinetic Ising trajectories.

## Citation

If you use `jax-spin` in your research, please cite:

```bibtex
@software{jax_spin2026,
  title = {jax-spin: JAX-accelerated inference for spin models},
  author = {Mottes, Francesco},
  year = {2026},
  url = {https://github.com/fmottes/jax-spin}
}
```

## License

Apache License 2.0 — see [LICENSE](https://github.com/fmottes/jax-spin/blob/main/LICENSE).
