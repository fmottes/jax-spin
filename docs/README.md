# `jax-spin` Documentation

Standalone Markdown guides mirroring the `jax_spin/` package layout (`v0.1.0`).

Standard import convention: `import jax_spin as jxs` (top-level verbs `jxs.fit`, `jxs.sample`, `jxs.evolve`, `jxs.log_partition`, `jxs.log_prob`, `jxs.nll`, `jxs.log_transition_prob`, `jxs.transition_nll`, `jxs.bits_per_spin`, `jxs.save`, `jxs.load`; submodules `models`, `inference`, `sampling`, `estimation`, `constraints`, `graphs`, `stats`).

## Guide Map

- **[`models/`](models/README.md)** — `SpinModel` → `EnergyModel` / `KineticModel` hierarchy, `Ising` & `Independent` ([`ising.md`](models/ising.md)), `NonlinearIsing`, anchored potentials, constraints & graphs ([`nonlinear.md`](models/nonlinear.md)), `DenseAssociativeMemory` / `ModernHopfield` ([`associative.md`](models/associative.md)), sparse/structured & interpolated models ([`structured.md`](models/structured.md)), and `KineticIsing` ([`kinetic.md`](models/kinetic.md)).
- **[`inference/`](inference/README.md)** — Analytic inverse Ising + explicit Marchenko–Pastur denoising via `inf.fit_moments` ([`analytic.md`](inference/analytic.md)), associative-memory learning rules (`Hebb`, `Storkey`, `KanterSompolinsky`; [`associative.md`](inference/associative.md)), `ExactMLE`, `MLE` & `SNIS` ([`mle.md`](inference/mle.md)), `Pseudolikelihood` solvers ([`pseudolikelihood.md`](inference/pseudolikelihood.md)), `NCE` ([`nce.md`](inference/nce.md)), and `KineticMLE` ([`kinetic.md`](inference/kinetic.md)).
- **[`sampling/`](sampling/README.md)** — `Gibbs`, `Metropolis`, `sample`, `advance_chain`, `acceptance_rate` ([`mcmc.md`](sampling/mcmc.md)), `ParallelTempering` / `PTResult` ([`tempering.md`](sampling/tempering.md)), and MCMC diagnostics ([`diagnostics.md`](sampling/diagnostics.md)).
- **[`estimation/`](estimation/README.md)** — Exact enumeration (`Exact`, `moments`, `rao_blackwell_moments`, `all_states`) for $N \le 24$ ([`exact.md`](estimation/exact.md)), Annealed Importance Sampling (`AIS`, `AISResult`) ([`ais.md`](estimation/ais.md)), [stepping-stone and thermodynamic integration](estimation/thermodynamic.md), and [likelihood scoring](estimation/README.md#equilibrium-likelihood).
- **[`utilities.md`](utilities.md)** — Empirical data statistics & spin encoding (`jxs.stats`), deterministic grid/graph masks & edge lists (`jxs.graphs`), composable training constraints (`jxs.constraints`), and pickle-free serialization (`jxs.save` / `jxs.load`).

For quickstart installation and usage see [README.md](../README.md).

---

## Core Conventions

### Spin Representation
All models, samplers, and data matrices use binary spins in $`\{-1, +1\}`$:
- A single spin configuration has shape `(N,)` with entries $`s_i \in \{-1, +1\}`$.
- A dataset `X` of $M$ observations has shape `(M, N)` with entries in $`\{-1, +1\}`$. Use `jxs.stats.binary_to_spins(X)` and `jxs.stats.spins_to_binary(X)` to convert between `{0, 1}` / boolean data and `int8` `{-1, +1}` spins.
- Generated spin configurations from samplers (`jxs.sample`, `jxs.evolve`, `ParallelTempering`, `Independent.sample`, `KineticIsing.step`) use compact `jnp.int8` storage, and `Pseudolikelihood` / `MLE` keep integer spin matrices compact without promoting `X` upfront. Use `jxs.stats.second_moments(X)` (or cast to float) rather than raw `X.T @ X` on `int8` arrays to avoid integer overflow.

### Boltzmann Distribution & Hamiltonian Sign Convention
Every equilibrium model defines an energy (Hamiltonian) $H(s)$ inducing

```math
P(s) = \frac{1}{Z} \exp\big(-H(s)\big), \qquad Z = \sum_{s \in \{-1, +1\}^N} \exp\big(-H(s)\big).
```

For the standard pairwise Ising model (`Ising`),

```math
H(s) = -\frac{1}{2} s^T J s - h^T s = -\sum_{i < j} J_{ij} s_i s_j - \sum_{i=1}^N h_i s_i,
```

where $J \in \mathbb{R}^{N \times N}$ is **symmetric** ($J = J^T$) with **zero diagonal** ($J_{ii} = 0$), and $h \in \mathbb{R}^N$ is the vector of external fields:
- Each unordered pair $`\{i, j\}`$ is counted **once** in the interaction energy ($-J_{ij} s_i s_j$).
- Ferromagnetic couplings ($J_{ij} > 0$) favor aligned spins ($s_i = s_j$); antiferromagnetic couplings ($J_{ij} < 0$) favor anti-aligned spins.
- Positive external fields ($h_i > 0$) favor $s_i = +1$.

### Empirical Moments
`jax_spin.stats` computes magnetizations $m_i = \langle s_i \rangle$, second moments $\chi_{ij} = \langle s_i s_j \rangle$, and **population** (`ddof=0`) connected correlations

```math
C_{ij} = \langle s_i s_j \rangle - m_i m_j, \qquad C_{ii} = 1 - m_i^2.
```

Because $s_i^2 = 1$ for binary $\pm 1$ spins, the `ddof=0` diagonal matches $1 - m_i^2$ identically, matching standard statistical physics formulations of inverse Ising inference.

### Regularization & Estimator Defaults
- All inference estimators are stateless frozen dataclasses returning `FitResult` (or `NCEResult` for `NCE`), and all iterative estimators default to `verbose=False`.
- All iterative estimators share `Penalty(l1=0.0, l2=0.0, penalize_fields=False)`, which leaves external fields `h` unpenalized by default (`unpenalized_fields = ("h",)`).
- Analytic inverse-Ising estimators (`MeanField`, `TAP`, `IndependentPair`, `SessakMonasson`, `Bethe`) do not hide preprocessing flags; apply `jxs.stats.denoise_covariance` explicitly and pass `magnetizations=m, covariance=C` to `inf.fit_moments`.

### JAX & Equinox Notes
- All models are pure-functional Equinox `eqx.Module` PyTrees compatible with `eqx.filter_jit`, `eqx.filter_vmap`, and `eqx.filter_grad`.
- Stochastic routines require an explicit keyword-only `key = jax.random.PRNGKey(...)` as the final keyword argument; deterministic routines (such as analytic estimators, full-batch `Pseudolikelihood`, and `KineticMLE`) need no `key`.
- Enable `jax.config.update("jax_enable_x64", True)` for high-precision partition-function estimation (`jxs.log_partition(..., est.AIS(...))`, `jxs.log_partition(..., smp.ParallelTempering(...))`).

### Transformations

Close over sampler and method specifications, clamp mappings, and shape-defining options such as step counts. Use `eqx.filter_jit` or `eqx.filter_vmap` for models with static leaves. Arrays passed to transformed calls must already meet spin-value and finiteness requirements. Shape and dtype checks still apply. For likelihood functions, use `validate=False` when data has already been checked.

| API | Supported transformations |
| --- | --- |
| `sample`, `smp.advance_chain`, `evolve` | `jit` and `vmap` with explicit keys and static collection settings. |
| `log_prob`, `nll`, `log_transition_prob`, `transition_nll` | `jit`, `vmap`, and `grad` with respect to floating-point model parameters. |
| Exact `log_partition` | `jit`, `vmap`, and `grad`. Select `.log_z` inside the differentiated function. |
| AIS and PT `log_partition`, `est.log_partition_from_pt` | `jit` and `vmap`. Close over a fixed bootstrap `block_size`. |
| `fit`, `inf.fit_moments`, `inf.fit_transitions` | Host orchestration with compiled numerical kernels. |

Sampling and normalization result objects with array fields are JAX PyTrees. Result objects compare by identity. Compare their array fields to check numerical agreement. Array-bearing fit and annealing specifications compare by value on the host and are unhashable.
