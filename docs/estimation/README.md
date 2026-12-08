# Estimation and scoring

`jxs.log_partition(model, method, key=...)` returns a result with scalar `.log_z` in nats. With the default `est.Exact()`, the result is an `ExactLogZResult` (and `key` is ignored if passed). AIS and parallel tempering retain their diagnostics in `AISResult` and `PTLogZResult`. `est.LogZMethod` is the union of `est.Exact`, `est.AIS`, and `smp.ParallelTempering`. Use a PRNG key for stochastic methods.

| Operation | Entry point |
| --- | --- |
| Exact normalization | `jxs.log_partition(model)`. Uses the model's exact capability or enumerates up to 24 spins. [Exact estimation](exact.md) |
| Annealed importance sampling | `jxs.log_partition(model, est.AIS(), key=key)`. [AIS](ais.md) |
| Parallel tempering | `jxs.log_partition(model, smp.ParallelTempering(), key=key)`. [Replica exchange normalization](thermodynamic.md) |
| Analyze a completed PT run | `est.log_partition_from_pt(pt_result)`. Supply both `block_size=` and `key=` for bootstrap standard errors. |

## Equilibrium likelihood

`jxs.log_prob(X, model, log_z=...)` returns one log probability per row or a scalar for a single configuration. `jxs.nll(X, model, log_z=...)` averages the negative log probabilities per configuration. Both accept numeric log normalizers and results exposing `.log_z`, including `NCEResult`. Omit `log_z` to use exact normalization. Convert mean NLL from nats per configuration to bits per spin with `jxs.bits_per_spin(loss, model)`.

## Kinetic transition likelihood

`jxs.log_transition_prob(trajectory, model)` yields one log probability per transition, conditional on the initial state. It preserves the batch axis of a batch of independent trajectories. `jxs.transition_nll(trajectory, model)` averages negative log probabilities over all transitions. Pass a 2D or 3D trajectory as the first argument. To score independent pairs, call `jxs.log_transition_prob(states, model, next_states=targets)` with matching 2D matrices. See [kinetic models](../models/kinetic.md).

## Moments and information measures

Use `est.moments(model)` for exact magnetizations and uncentered second moments, and `est.rao_blackwell_moments(model, X, weights=...)` for estimates from equilibrium samples. `est.entropy`, `est.kl_divergence`, and `est.all_states` provide exact small-system analysis. [Exact estimation](exact.md)
