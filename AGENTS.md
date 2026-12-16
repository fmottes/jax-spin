# AGENTS.md

Guidance for coding agents working in `jax-spin`.

## Overview & Layout

`jax-spin` (`v0.2.0`) is a JAX/Equinox library for inverse Ising inference and generalized binary energy-based models ($s_i \in \lbrace -1, +1 \rbrace$). Standard import convention: `import jax_spin as jxs`.

- `jax_spin/` — library source:
  - `__init__.py` — top-level verbs (`fit`, `sample`, `evolve`, `log_partition`, `log_prob`, `nll`, `log_transition_prob`, `transition_nll`, `bits_per_spin`, `save`, `load`) and submodule exports
  - `models/` — `base.py` (`SpinModel`, `EnergyModel`, `KineticModel`), `_dense.py`, `_sparse.py`, `_tree.py`, `_sampler.py`, `_coloring.py`, `_validation.py`, `ising.py`, `sparse.py`, `sparse_kinetic.py` (`DirectedSparseCouplings`, `SparseKineticIsing`), `low_rank.py` (`LowRankSparseIsing`, `LowRankSparseKineticIsing`), `lattice.py`, `nonlinear.py`, `associative.py`, `independent.py`, `interpolated.py`, `kinetic.py` (`KineticIsing`, `NonlinearKineticIsing`), `potentials.py`
  - `inference/` — `_results.py`, `_solvers.py`, `_joint_solver.py`, `_site_regression.py`, `_mle_kernels.py`, `_utils.py`, `solvers.py`, `analytic.py`, `associative.py`, `independent.py`, `exact.py`, `pseudolikelihood.py`, `mle.py`, `nce.py`, `kinetic.py`, `dispatch.py`
  - `sampling/` — `specs.py`, `api.py`, `_mcmc.py`, `_utils.py`, `_coloring.py`, `gibbs.py`, `metropolis.py`, `tempering.py`, `kinetic.py`, `diagnostics.py`
  - `estimation/` — `api.py`, `exact.py`, `ais.py`, `thermodynamic.py`, `_protocols.py`, `_utils.py`
  - `constraints.py`, `graphs.py`, `stats.py`, `_io.py`, `_io_registry.py`, `_version.py`
- `tests/` — pytest suite and public API type fixtures in `tests/typing/`
- `docs/` — standalone plain-Markdown guides with formulas and examples (`models/`, `inference/`, `sampling/`, `estimation/`, `utilities.md`)

## Conventions

- **Design priorities:** Prioritize clean, simple, modular code together with performance.
- **API design:** Keep estimators, sampler specs, and log-Z method specs stateless, frozen dataclasses (`@dataclass(frozen=True)`). All inference estimators return `FitResult` (or `NCEResult`); all iterative estimators default to `verbose=False` and share `Penalty(l1=0.0, l2=0.0, penalize_fields=False)` (fields `h` unpenalized by default via `unpenalized_fields = ("h",)`).
- **JAX & Equinox:** Keep code pure/functional. Use `eqx.filter_jit`, `eqx.filter_vmap`, and `eqx.filter_grad` when operating on `SpinModel` / `eqx.Module` instances. Avoid Python control flow over traced arrays.
- **Spin convention:** All models and data matrices use spins in `{-1, +1}`.
- **Typing & style:** Complete type hints (`mypy jax_spin/` must pass). Physics variable names (`J`, `h`, `X`, `C`, `m`) are intentional and allowed by ruff.
- **Formatting:** Format everything with `ruff` before finishing.
- **Git:** Commit after every meaningful unit of work. Work on the assigned branch unless explicitly asked otherwise.

## Commands (`uv`)

```bash
uv run ruff format .
uv run ruff check jax_spin/ tests/
uv run mypy jax_spin/
uv run mypy --warn-unused-ignores tests/typing/
uv run pytest tests/ -q --no-cov
```
