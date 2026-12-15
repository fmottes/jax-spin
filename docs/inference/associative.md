# Associative-Memory Learning Rules (`jax_spin.inference.associative`)

Associative-memory estimators store binary patterns `X` of shape `(P, N)` in $`\{-1, +1\}`$ as symmetric, zero-diagonal couplings $J$ of a pairwise `Ising` (Hopfield) model with Hamiltonian

```math
H(s) = -\frac{1}{2} s^T J s - h^T s, \qquad J = J^T, \quad J_{ii} = 0.
```

> **Associative memory vs. Boltzmann inference:** Unlike the probabilistic estimators in [`analytic.md`](analytic.md), `Pseudolikelihood`, and `MLE`, associative-memory rules construct attractor couplings for stored patterns rather than calibrating a Boltzmann density at $\beta = 1$. They leave external fields at $h = 0$ (or preserve `init_model.h` during incremental updates) and operate on pattern matrices via `jxs.fit(X, method)` rather than `inf.fit_moments`.

All three specifications are deterministic, stateless frozen dataclasses returning `FitResult[Ising]` with `history=None`, `metric=None`, `converged=None`, and `n_steps == 0`.

---

## Summary

| Method | Specification | Locality | `init_model` | Storage capacity or stability |
|---|---|---|---|---|
| Hebb | `Hebb` | Local outer product | Optional `Ising` (incremental) | $N/(2\ln N)$ for exact recovery of most random patterns, and $N/(4\ln N)$ for exact recovery of every pattern. [McEliece et al.](https://authors.library.caltech.edu/records/q92rz-95p89) |
| Storkey | `Storkey` | Local sequential update | Optional `Ising` (incremental / palimpsest) | $N/\sqrt{2\ln N}$ is a heuristic estimate for stability of all random patterns. [Storkey](https://homepages.inf.ed.ac.uk/amos/publications/Storkey1997IncreasingtheCapacityoftheHopfieldNetworkwithoutSacrificingFunctionality.pdf) |
| Kanter–Sompolinsky | `KanterSompolinsky` (alias `HopfieldPseudoinverse`) | Non-local pseudoinverse | `None` only | Strict stability requires projection diagonal entries below 1. |

---

## Method Details

### `Hebb(normalization='spins', learning_rate=1.0, center=False, validate=True)`
Computes the symmetric zero-diagonal outer-product update

```math
J = J_0 + \frac{\eta}{Z} \tilde{X}^T \tilde{X}, \qquad J_{ii} = 0,
```

where $\eta$ is `learning_rate`, $\tilde{X} = X$ (or $X - \bar{X}$ when `center=True` for covariance Hebb), and the denominator is $Z = N$ for `normalization='spins'` (standard Hopfield scaling) or $Z = P$ for `normalization='samples'` (empirical correlation scaling).

- **Incremental & anti-Hebbian updates:** Pass `init_model=` (`Ising`) to accumulate updates onto `init_model.J` while keeping `init_model.h` fixed. Passing a negative `learning_rate` performs anti-Hebbian unlearning (Hopfield, Feinstein & Palmer 1983).
- **Order invariance:** Invariant to row permutations of `X`.

### `Storkey(learning_rate=1.0, validate=True)`
Implements Storkey's (1997) local sequential learning rule via `jax.lax.scan` over patterns $\xi^\mu$ ($\mu = 1, \dots, P$):

```math
J_{ij}^{(\mu)} = J_{ij}^{(\mu-1)} + \frac{\eta}{N}\left(\xi_i^\mu \xi_j^\mu - \xi_i^\mu h_{ji}^\mu - h_{ij}^\mu \xi_j^\mu\right), \qquad i \neq j,
```

where $`h_{ij}^\mu = \sum_{k \neq i, j} J_{ik}^{(\mu-1)} \xi_k^\mu = (J^{(\mu-1)} \xi^\mu)_i - J_{ij}^{(\mu-1)} \xi_j^\mu`$. Each scan step costs $O(N^2)$ and uses one matrix-vector product $h^\mu = J^{(\mu-1)} \xi^\mu$.

- Pass an `Ising` as `init_model` to continue learning from its couplings and preserve its fields. The sequential updates can favor recent patterns under overload.
- Results depend on the row order of `X`. Repeating a pattern reapplies the update using the current couplings, which can strengthen or weaken its stability.

### `KanterSompolinsky(ridge=0.0, validate=True)` (alias `HopfieldPseudoinverse`)
Implements the Kanter–Sompolinsky (1987) / Personnaz–Guyon–Dreyfus (1985) pseudoinverse projection rule on normalized patterns $A = X / \sqrt{N}$:

```math
P_\lambda = A^T (A A^T + \lambda I_P)^{-1} A, \qquad J_{ij} = (P_\lambda)_{ij} \; (i \neq j), \quad J_{ii} = 0.
```

Computed via thin SVD of $A$ ($`P_\lambda = V \mathrm{diag}(w) V^T`$ with $`w_k = s_k^2 / (s_k^2 + \lambda)`$ for retained singular values when $\lambda > 0$). Both cases discard singular values at or below $`\max(P, N)\varepsilon s_{\max}`$.

- **Exact Moore–Penrose default (`ridge=0.0`):** Uses standard singular-value thresholding (`w_k = 1` for $`s_k > \max(P, N)\varepsilon s_{\max}`$), so linearly dependent or duplicated patterns are handled cleanly without singularity. Every stored pattern is an exact fixed point whenever $`(P_0)_{ii} < 1`$ for all $i$, even when patterns are strongly correlated. When $\mathrm{rank}(X) = N$, $P_0 = I_N$ and $J = 0$.
- **Ridge damping (`ridge > 0`):** Dimensionless Tikhonov regularization in overlap space that smoothly interpolates from exact projection ($\lambda \to 0$) toward `Hebb(normalization='spins')` ($\lambda \to \infty$, where $`\lambda J_\lambda \to J_{\text{Hebb}}`$).

---

## Example

```python
import jax
import jax.numpy as jnp
import jax_spin as jxs

# Generate P = 8 binary patterns of N = 32 spins
k_pat, k_samp = jax.random.split(jax.random.key(0))
patterns = jax.random.choice(k_pat, jnp.array([-1, 1], dtype=jnp.int8), shape=(8, 32))

# Store patterns with Hebb, Storkey, or KanterSompolinsky (alias HopfieldPseudoinverse)
m_hebb = jxs.fit(patterns, jxs.Hebb()).model
m_storkey = jxs.fit(patterns, jxs.Storkey()).model
m_ks = jxs.fit(patterns, jxs.KanterSompolinsky()).model

# Incremental storage and anti-Hebbian unlearning
res1 = jxs.fit(patterns[:4], jxs.Storkey())
res2 = jxs.fit(patterns[4:], jxs.Storkey(), init_model=res1.model)
m_unlearned = jxs.fit(
    patterns[:2], jxs.Hebb(learning_rate=-1.0), init_model=m_hebb
).model

# Cued zero-temperature recall using jax-spin's Gibbs kernel
cue = {i: int(patterns[0, i]) for i in range(6)}
corrupted = patterns[0].at[jnp.array([8, 12, 20])].multiply(-1)
recalled = jxs.sampling.advance_chain(
    m_storkey,
    n_steps=20,
    kernel=jxs.sampling.GibbsKernel(temperature=0.0),
    initial_state=corrupted,
    clamp_spins=cue,
    key=k_samp,
)
```
