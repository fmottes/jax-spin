# Kinetic Ising Model (`jax_spin.models.kinetic`)

`KineticIsing` models a non-equilibrium discrete-time synchronous Markov chain over spins $`s(t) \in \{-1, +1\}^N`$. At each step, all spins update synchronously and conditionally independently given $s(t)$:

```math
P\big(s(t+1) \mid s(t)\big) = \prod_{i=1}^N \sigma\!\left(2\,s_i(t+1)\,\Big(h_i + \sum_{j=1}^N J_{ij}\,s_j(t)\Big)\right),
```

where $\sigma(x) = (1 + e^{-x})^{-1}$.

### Differences from Equilibrium `Ising`
- **Asymmetric directed couplings:** $J_{ij}$ is the causal influence of spin $j$ at time $t$ on spin $i$ at time $t+1$ ($J_{ij} \neq J_{ji}$ in general).
- **Nonzero diagonal:** $J_{ii}$ encodes self-coupling / temporal persistence.
- **`KineticModel(SpinModel)` hierarchy:** Because a kinetic chain defines a normalized transition kernel $P(s' \mid s)$ rather than an equilibrium Boltzmann energy $H(s)$, `KineticIsing` inherits from `KineticModel` (a sibling of `EnergyModel` under the common `SpinModel` root). `KineticModel` is a pure mathematical specification: any custom subclass implementing only `n_spins` and `conditional_logits` automatically inherits `log_transition_prob` and `step`, and works uniformly with `jxs.evolve`, `jxs.log_transition_prob`, `jxs.transition_nll`, `jxs.bits_per_spin`, `jxs.fit` / `KineticMLE`, custom constraints (and `EnforceInvariants`), and `jxs.save` / `jxs.load(..., like=template)`. `KineticIsing` additionally implements the built-in coupling constraint hooks (`ApplyMask`, `ClipCouplings`, `NonnegativeCouplings`, `NormalizeRows`) and zero-template `jxs.load`.

### Constructors & Model Methods
- `KineticIsing(J, h)` — direct construction from `(N, N)` directed couplings `J` and `(N,)` fields `h`.
- `KineticIsing.zeros(n_spins, *, dtype=None)` — zero-initialized kinetic model (`dtype=None` uses JAX's active floating default).
- `KineticIsing.random(n_spins, *, coupling_scale=None, field_scale=0.3, dtype=None, key)` — random directed kinetic model with i.i.d. entries in `J` (including diagonal, default scale $1/\sqrt{N}$) and `h`.
- `effective_fields(state)` — computes $\theta(s) = J s + h$ (supports shape `(N,)` or `(..., N)`).
- `conditional_logits(state)` — computes $2\theta(s)$.
- `log_transition_prob(state_t, state_next)` — exact log transition probability $`-\sum_i \mathrm{softplus}(-s'_i\,\mathrm{logit}_i(s))`$ in nats (scalar for 1D inputs or shape `(...)` for batched inputs).
- `step(state, *, temperature=1.0, clamp_spins=None, key)` — draws a single exact synchronous next state $s(t+1)$ in `jnp.int8` given $s(t)$ (supports 1D `(N,)` or batched `(..., N)` states, `temperature >= 0.0` with exact deterministic $T = 0$ sign updates and unbiased 50/50 tie-breaking at zero field, and optional `clamp_spins={idx: -1 | +1}` holding selected spins fixed).

### Rollouts & Likelihood Evaluation via Top-Level Verbs
- `jxs.evolve(model, n_steps=100, key=key)` rolls out synchronous transitions. It returns `(n_steps + 1, N)` or `(B, n_steps + 1, N)`, including the clamped initial state at index zero. Use `return_trajectory=False` to obtain only the terminal state.
- `jxs.log_transition_prob(trajectory, model)` returns one conditional log probability per transition in nats, keeping the batch axis when present. `jxs.transition_nll(trajectory, model)` averages the negative values over all transitions. To score explicit pairs, pass the source matrix first and the matching target matrix as `next_states=`.


```python
import jax
import jax_spin as jxs

k_init, k_sim = jax.random.split(jax.random.PRNGKey(0))
model = jxs.models.KineticIsing.random(5, key=k_init)
zero_model = jxs.models.KineticIsing.zeros(5)

traj = jxs.evolve(
    model, n_steps=2000, return_trajectory=True, key=k_sim
)  # shape (2001, 5), includes s(0); final state is traj[-1]
ll = jxs.log_transition_prob(
    traj, model
)  # shape (2000,), equivalent to model.log_transition_prob(traj[:-1], traj[1:])

mean_nll = jxs.transition_nll(traj, model)
pair_nll = jxs.transition_nll(traj[:-1], model, next_states=traj[1:])
bps = jxs.bits_per_spin(mean_nll, model)
```

See [`inference/kinetic.md`](../inference/kinetic.md) for exact sampling-free conditional MLE via `jxs.inference.KineticMLE` (`jxs.fit(traj, jxs.inference.KineticMLE())` and `jxs.inference.fit_transitions(states, next_states)`).

### Structured kinetic models

All three models accept states of shape `(..., N)` and support the same rollout, scoring, fitting and serialization APIs as `KineticIsing`. Pass the model as `init_model` to select its representation for inference.

```python
import jax
import jax.numpy as jnp
import jax_spin as jxs

edges = jnp.array([[0, 0], [0, 2], [1, 0], [2, 1]])
truth = jxs.SparseKineticIsing.random_from_edges(3, edges, key=jax.random.key(0))
X = jxs.evolve(truth, 500, key=jax.random.key(1))

sparse = jxs.SparseKineticIsing.from_edges(3, edges)
low_rank = jxs.LowRankSparseKineticIsing.random(3, rank=1, key=jax.random.key(2))
nonlinear = jxs.NonlinearKineticIsing.zeros(3, potential=jnp.tanh)

for model in (sparse, low_rank, nonlinear):
    result = jxs.fit(X, jxs.KineticMLE(), init_model=model)
    print(type(result.model).__name__, result.final_data_loss)
```

#### Sparse directed couplings

Each edge `(i, j)` selects `J[i, j]`, so spin `j` influences spin `i` at the next step. Self-loops and reciprocal pairs are allowed. Supply an optional vector `edge_weights` in edge order and a field vector `h` to `from_edges`. Omitted weights and fields start at zero. All listed edges remain trainable.

`SparseKineticIsing.from_dense(J, h, mask=mask)` uses a boolean mask to specify the topology. Omitting the mask selects the nonzero entries of `J`. Use `model.to_dense()` to recover a `KineticIsing`. For large networks, construct from edges directly. The padded incoming lists take $O(N k_{\max})$ space, where $k_{\max}$ is the largest in-degree. A single high-degree hub can increase memory use substantially.

#### Low-rank couplings with optional sparse residuals

`LowRankSparseKineticIsing(U, V, h, sparse=None)` uses $J = UV^\top + S$ with two independent factors of shape `(N, rank)`. Evaluate fields in $O(Nr)$ time for rank $r$ plus the cost of applying the optional residual. Only `to_dense()` explicitly builds the full matrix. Use `random` for inference since setting both factors to zero makes both gradients vanish.

To fit a low-rank background alongside selected directed edges, pass `sparse=sparse.couplings` from the example above or construct `jxs.models.DirectedSparseCouplings.from_edges(n_spins, edges)` directly.

#### Nonlinear fields

`NonlinearKineticIsing(J, h, potential)` uses logits $2[V(Js) + h]$. The callable receives one vector of length $N$ per state and must return a vector of the same shape. `IdentityPotential()` recovers the linear model, including its diagonal. The [built-in potentials](nonlinear.md) support template-free loading. For a custom callable such as `jnp.tanh`, use `jxs.load(path, like=model)`.
