# Sampling & Diagnostics (`jax_spin.sampling`)

## Contents

- **[`mcmc.md`](mcmc.md)** — `Gibbs` (Glauber) and `Metropolis` sampler specs, `GibbsKernel` / `MetropolisKernel`, `SamplerSpec`, `jxs.sample`, `smp.advance_chain`, `smp.evolve`, and `acceptance_rate`
- **[`tempering.md`](tempering.md)** — `ParallelTempering` (replica exchange) over `Interpolated` ladders and `PTResult`
- **[`diagnostics.md`](diagnostics.md)** — Single-pass FFT autocorrelation, integrated autocorrelation time (IAT), ESS, Gelman–Rubin $\hat{R}$ / split-$`\hat{R}`$, and `DiagnosticsSummary`

---

## Unified Sampling API

Choose a sampler spec to collect equilibrium draws or a transition kernel to run an equilibrium sampling chain. Kinetic models define their own transitions for `evolve`.

| Operation | Call | Output |
| --- | --- | --- |
| Draw equilibrium states | `jxs.sample(model, smp.Gibbs(), key=key)` | `(n_samples, N)`, or retain the chain axis with `return_chains=True` |
| Run replica exchange | `jxs.sample(model, smp.ParallelTempering(), key=key)` | `PTResult`. Set `return_all_replicas=True` to retain the replica axis of `.samples`. |
| Advance equilibrium chains | `smp.advance_chain(model, n_steps=100, kernel=smp.MetropolisKernel(), key=key)` | Terminal states. Set `return_trajectory=True` to include the initial state and each update or sweep. |
| Simulate kinetic dynamics | `jxs.evolve(model, n_steps=100, key=key)` (also `smp.evolve`) | Synchronous trajectories with the initial state at index zero. Set `return_trajectory=False` for terminal states. |

Ordinary samplers and advancement accept `clamp_spins`. Parallel tempering accepts per-replica initial states and always retains all replica energy series. See the [replica exchange guide](tempering.md) and [kinetic model guide](../models/kinetic.md).

## Sampling Scope & Performance

`jax_spin.sampling` is compact, dependency-free, and model-generic: equilibrium samplers program against the `EnergyModel` conditional-logit protocol (`conditional_logit`, `batch_energy`) with optional model-provided caches, kinetic rollouts dispatch via `KineticModel.conditional_logits`, spin configurations are stored compactly in `jnp.int8`, JIT caches reuse traced shapes across calls, and the same kernels power `inf.MLE` (including `inf.SNIS` sample reuse), multimodal sampling, and partition-function estimation (`est.AIS` and `ParallelTempering` via `jxs.log_partition`).

- **Colored/blocked parallel Gibbs (`update="auto"` default):** Automatically computes an exact host-side graph coloring for `SparseIsing`, `LatticeIsing`, `Independent`, and `Interpolated` bridges from an independent base, collapsing $O(N)$ sequential sweep iterations into $O(\chi)$ vectorized block updates across `sample`, `advance_chain` (both final-state and trajectory modes), `MLE`, `ParallelTempering`, and `AIS`.
- **Shared-schedule multi-chain dense sweeps:** When `n_chains > 1` on sequential models (such as dense `Ising`), parallel chains share one random site permutation per sweep with independent per-chain uniform draws, reading each row of `J` once across all chains.

Cluster samplers (Swendsen–Wang, Wolff) and general heterogeneous/multi-body factor-graph samplers are outside core scope; for heterogeneous factor graphs and thermodynamic hardware prototyping, see [`extropic-ai/thrml`](https://github.com/extropic-ai/thrml).
