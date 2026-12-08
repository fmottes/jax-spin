# Parallel Tempering (`jax_spin.sampling.tempering`)

Parallel Tempering (replica exchange) accelerates mixing on multimodal or strongly coupled models by simulating $K$ replicas simultaneously along an `Interpolated` ladder $0 = \beta_0 < \beta_1 < \dots < \beta_{K-1} = 1$ connecting a tractable `base` (`Independent`, uniform by default) to the target `model`:

```math
H_{\beta_k}(s) = (1 - \beta_k)\,H_0(s) + \beta_k\,H_1(s) = H_0(s) + \beta_k\,\Delta H(s), \qquad \Delta H(s) = H_1(s) - H_0(s).
```

---

## Replica-Exchange Swap Rule

Each round performs `n_sweeps_per_round` local Gibbs sweeps (or single-site steps if `sweep_units=False`) on all $K$ replicas in parallel via `eqx.filter_vmap`—automatically using exact colored block Gibbs when `sweep_units=True` and `model` is colorable (`SparseIsing`, `LatticeIsing`, `Independent`)—followed by alternating even/odd adjacent-pair swap proposals `(k, k + 1)` (`round_idx % 2`, or the single pair every round when $K = 2$). Swapping states $s_k$ and $s_{k+1}$ between $\beta_k$ and $\beta_{k+1}$ is accepted with exact Metropolis probability

```math
\alpha_{k, k+1} = \min\!\Big(1,\; \exp\!\big((\beta_{k+1} - \beta_k)\,(\Delta H(s_{k+1}) - \Delta H(s_k))\big)\Big).
```

---

## `ParallelTempering` Spec & `PTResult`

Configure replica exchange with the frozen `ParallelTempering` dataclass—exported from both `jax_spin.sampling` and `jax_spin.estimation`—and execute it via `jxs.sample(model, pt_spec, *, initial_state=None, return_all_replicas=False, key=key)` (or pass the same spec directly to `jxs.log_partition(model, pt_spec, key=key)`):

```python
smp.ParallelTempering(
    n_betas=16,
    betas=None,
    base=None,
    n_samples=500,
    burn_in=200,
    thinning=1,
    n_sweeps_per_round=1,
    sweep_units=True,
    update='auto',
)
```

When a custom `betas` schedule is provided (non-decreasing 1D sequence of length $\ge 2$ starting at `0.0` and ending at `1.0`), `__post_init__` validates and normalizes it to a JAX array, and `ParallelTempering.__eq__` ignores the unused `n_betas` field.

`jxs.sample(model, ParallelTempering(...), ...)` accepts optional `initial_state` (either a 1D `(n_spins,)` state broadcast across replicas or a 2D `(n_betas, n_spins)` per-replica array; `clamp_spins` and `return_chains` are not supported—use `return_all_replicas=True` instead) and returns `PTResult`:
- `samples`: `(n_samples, n_spins)` for the target replica $\beta = 1$ (or `(n_betas, n_samples, n_spins)` if `return_all_replicas=True`).
- `final_states`: `(n_betas, n_spins)` terminal states across all replicas.
- `swap_rates`: `(n_betas - 1,)` empirical swap acceptance rates during sampling; target roughly $0.2\text{--}0.6$ by tuning `n_betas` or providing a custom `betas` schedule.
- `betas`: `(n_betas,)` inverse-temperature ladder.
- `delta_energies`: `(n_betas, n_samples)` recorded $\Delta H(s) = H_1(s) - H_0(s)$.
- `base_log_z`: exact base log normalizer at $\beta=0$, used by `est.log_partition_from_pt(pt)`.

```python
import jax
import jax_spin as jxs
from jax_spin import estimation as est
from jax_spin import sampling as smp

jax.config.update('jax_enable_x64', True)

k_pt, k_boot = jax.random.split(jax.random.PRNGKey(0))
pt_spec = smp.ParallelTempering(
    n_betas=16,
    n_samples=500,
    burn_in=200,
    thinning=1,
    n_sweeps_per_round=1,
)

pt = jxs.sample(model, pt_spec, key=k_pt)
print('Target samples:', pt.samples.shape)
print('Adjacent swap rates:', pt.swap_rates)

# Zero re-simulation log-Z estimate (Stepping-Stone + TI) from PTResult
lz = est.log_partition_from_pt(pt, block_size=10, key=k_boot)
```
