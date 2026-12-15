# Dense Associative Memory / Modern Hopfield (`jax_spin.models.associative`)

`DenseAssociativeMemory` (alias `ModernHopfield`) is a binary energy-based model with polynomial or log-sum-exp pattern interactions. Its Gibbs and Metropolis samplers update one spin at a time. The authors' implementation of the continuous modern Hopfield network retrieves a weighted combination of memories using softmax. [Ramsauer et al.](https://arxiv.org/abs/2008.02217) · [Authors' PyTorch implementation](https://github.com/ml-jku/hopfield-layers)

```math
H(s) = -\Phi(\Xi s) - h^T s,
```

Here $\Xi \in \mathbb{R}^{P \times N}$ stores $P$ memory patterns (binary patterns or continuous trainable prototypes), $h \in \mathbb{R}^N$ holds the external fields, and $\Phi$ maps the pattern overlaps $q = \Xi s \in \mathbb{R}^P$ to a scalar.

## Built-in Interactions (`jax_spin.models`)

- **`PolynomialInteraction(power=3, rectified=True, scale=None)`** (Krotov–Hopfield):

  $`\displaystyle \Phi(q) = \frac{1}{p \, \alpha} \sum_{\mu=1}^P f(\alpha \, q_\mu)^p,`$

  with $f(x) = \max(x, 0)$ when `rectified=True` and $f(x) = x$ for integer `power >= 1` when `rectified=False`. When a built-in polynomial interaction is passed with `scale=None`, the model sets its scale to $\alpha = 1 / N$. Each pattern with an order-$N$ overlap then gives an order-$N$ energy contribution. A standalone interaction with `scale=None` uses $\alpha = 1$. For binary patterns, zero fields, and the default model scale, `power=2, rectified=False` gives the Hebb energy plus the constant $-P/2$.
- **`LogSumExpInteraction(sharpness=1.0)`** uses the log-sum-exp term of the modern Hopfield energy.

  $`\displaystyle \Phi(q) = \frac{1}{\gamma} \log \sum_{\mu=1}^P \exp(\gamma \, q_\mu).`$

  A positive `sharpness` $\gamma$ controls how strongly the interaction favors the largest overlaps. At very small sharpness, the common term $\log(P)/\gamma$ can cause floating-point rounding in energy differences. Equation (2) of the continuous-state formulation adds $\log(P)/\gamma$ to the energy, an offset that cancels in probabilities. [Ramsauer et al.](https://arxiv.org/abs/2008.02217)

  With zero external fields, log-sum-exp and the exponential sum order spin-flip proposals the same way. The ordering determines which flips lower energy at zero temperature. [Demircigil et al.](https://arxiv.org/abs/1702.01929)
- **Custom interactions** accept a 1D overlap vector `(P,)` and return a scalar. Use a JAX-compatible callable, an `eqx.Module`, or an `Interaction` subclass. Built-in interactions load directly with `jxs.load(path)`. Custom interactions require `jxs.load(path, like=...)`.

## Constructors & Operations

- **Direct constructor:** `DenseAssociativeMemory(patterns, h=None, interaction=None)` accepts integer or floating `patterns` of shape `(P, N)`, optional scalar/1D `h` (defaults to zeros), and `interaction` (defaults to `LogSumExpInteraction(sharpness=1.0)`).
- **Convenience factories:**
  - `DenseAssociativeMemory.polynomial(patterns, *, power=3, rectified=True, scale=None, h=None, dtype=None)`
  - `DenseAssociativeMemory.logsumexp(patterns, *, sharpness=1.0, h=None, dtype=None)`
  - `DenseAssociativeMemory.zeros(n_spins, n_patterns, interaction=None, *, dtype=None)`
  - `DenseAssociativeMemory.random(n_spins, n_patterns, interaction=None, *, pattern_scale=1.0, field_scale=0.3, dtype=None, key=...)`
- Gibbs and Metropolis cache $q = \Xi s$ at float32 precision or higher. With a built-in interaction, each single-site update costs $O(P)$ and computing all conditional logits costs $O(PN)$.

## Example

```python
import jax
import jax.numpy as jnp
import jax_spin as jxs
from jax_spin import sampling as smp

k_pat, k_ret, k_init = jax.random.split(jax.random.key(77), 3)
patterns = jax.random.choice(k_pat, jnp.array([-1, 1], dtype=jnp.int8), shape=(48, 24))

# Recover a stored pattern from three flipped spins.
memory = jxs.ModernHopfield.logsumexp(patterns, sharpness=2.0)
target = patterns[0]
corrupted = target.at[jnp.array([1, 7, 15])].multiply(-1)
recalled = smp.advance_chain(
    memory,
    n_steps=10,
    kernel=smp.GibbsKernel(temperature=0.0),
    initial_state=corrupted,
    key=k_ret,
)
assert jnp.array_equal(recalled, target)

# Fit continuous prototypes to the same configurations.
init = jxs.ModernHopfield.random(24, 8, key=k_init)
fit_res = jxs.fit(
    patterns,
    jxs.Pseudolikelihood(penalty=jxs.inference.Penalty(l2=1e-2)),
    init_model=init,
)
```
