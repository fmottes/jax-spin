# Gibbs and Metropolis sampling

Gibbs resamples a site from its conditional distribution at temperature $T \ge 0$. At $T = 0$, each site aligns with the sign of its conditional logit and breaks exact zero-field ties with probability $1/2$. Metropolis flips a site with probability $(1-p)\min(1, e^{-\Delta E/T})$ for $T > 0$ and $(1-p)\,\mathbf{1}[\Delta E \le 0]$ for $T = 0$, where $p \in [0, 1)$ is `stay_prob`. The default $p=0.1$ allows aperiodic sampling on zero-energy and bipartite models. With `stay_prob=0.0` and $T=0$, every downhill or energy-neutral proposal is accepted, and site order stays random. Nonzero `stay_prob` values must allow both moves and stays at the active JAX precision.

```python
import jax_spin as jxs
from jax_spin import sampling as smp

samples = jxs.sample(
    model,
    smp.Gibbs(n_samples=2000, n_chains=4, temperature=1.0, update='auto'),
    return_chains=True,
    key=k_sample,
)
trajectory = smp.advance_chain(
    model,
    n_steps=100,
    kernel=smp.GibbsKernel(temperature=1.0, sweep_units=True, update='auto'),
    return_trajectory=True,
    key=k_advance,
)
metro_samples = jxs.sample(
    model,
    smp.Metropolis(sweep_units=False, stay_prob=0.1),
    key=k_metro,
)
rate = smp.acceptance_rate(model, sweep_units=False, stay_prob=0.1, key=k_rate)
```

`Gibbs` and `Metropolis` expose `n_samples`, `burn_in`, `thinning`, `n_chains`, `temperature`, `sweep_units`, and `update` (for `Gibbs`) or `stay_prob` (for `Metropolis`) directly. The chain count must divide `n_samples`. When `sweep_units=True` (default), `burn_in`, `thinning`, and `n_steps` count full sweeps; `sweep_units=False` counts individual random-site updates. During a sweep, Gibbs `update='auto'` uses colored block updates on compatible models and a random sequential order on other models; `update='block'` requires a coloring. Metropolis uses random-permutation sweeps.

`sample` defaults to `Gibbs()` and returns `(n_samples, N)`. Set `return_chains=True` for `(n_chains, n_samples_per_chain, N)`. An initial state of shape `(N,)` broadcasts across chains; pass `(n_chains, N)` to initialize chains separately.

`smp.advance_chain` selects the transition dynamics via `kernel=smp.GibbsKernel(...)` or `smp.MetropolisKernel(...)` and returns terminal states of shape `(N,)` or `(B, N)`. With `return_trajectory=True`, it records the clamped initial state and the next `n_steps` snapshots, giving `(n_steps + 1, N)` or `(B, n_steps + 1, N)`. Request multiple rollouts with `n_trajectories` or with a matrix of initial states. Sample collection and advancement use their own initialization schedules for PRNG keys. Advancement with and without recording gives the same terminal state for identical inputs and key.

Use `clamp_spins={index: +1_or_minus_1}` with either operation. `smp.acceptance_rate` counts accepted flips per eligible Metropolis proposal (taking flat `temperature`, `sweep_units`, and `stay_prob`). It excludes clamped sites and deliberate stays and returns zero when there are no eligible proposals.
