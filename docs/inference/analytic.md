# Analytic & Closed-Form Inference (`jax_spin.inference.analytic`)

Given spin configurations `X` of shape `(M, N)` in $`\{-1, +1\}`$, the five analytic inverse Ising estimators compute empirical magnetizations $m_i = \langle s_i \rangle$ (clipped away from $\pm 1$ before $\operatorname{arctanh}$) and **population** (`ddof=0`) connected correlations

```math
C_{ij} = \langle s_i s_j \rangle - m_i m_j, \qquad C_{ii} = 1 - m_i^2,
```

together with the ridge-regularized covariance (`ridge=1e-8` default on all covariance-inverting estimators) and precision

```math
C_{\text{reg}} = C + \lambda I, \qquad K = C_{\text{reg}}^{-1}.
```

Every analytic estimator exposes both:
- **`jxs.fit(X, method)`** computes empirical moments and fits from them.
- **`inf.fit_moments(method, magnetizations=m, covariance=C)`** fits from precomputed moments. Supply `second_moments=` instead for uncentered second moments.

All closed-form estimators return a `FitResult` with `history=None`, `metric=None`, `converged=None`, and `n_steps == 0`. The five inverse Ising estimators produce an `Ising` with symmetrized, zero-diagonal couplings $J$.

---

## Summary of Closed Forms ($i \neq j$)

| Method | Specification | Couplings $J_{ij}$ | Fields $h_i$ |
|---|---|---|---|
| Mean Field | `MeanField` | $-K_{ij}$ | $\operatorname{arctanh}(m_i) - \sum_j J_{ij} m_j$ |
| TAP | `TAP` | $\frac{-2 K_{ij}}{1 + \sqrt{1 - 8 m_i m_j K_{ij}}}$ | $\operatorname{arctanh}(m_i) - \sum_j J_{ij} m_j + m_i \sum_j J_{ij}^2 (1 - m_j^2)$ |
| Independent Pair | `IndependentPair` | $`J_{ij}^{\text{IP}} = \frac{1}{4}\ln\!\frac{p_{++}p_{--}}{p_{+-}p_{-+}}`$ | $\operatorname{arctanh}(m_i) - \sum_j J_{ij} m_j$ |
| Sessak–Monasson | `SessakMonasson` | $-K_{ij} + J_{ij}^{\text{IP}} - \frac{C_{ij}}{C_{ii}^{\text{reg}} C_{jj}^{\text{reg}} - C_{ij}^2}$ | $\operatorname{arctanh}(m_i) - \sum_j J_{ij} m_j$ |
| Bethe | `Bethe` | Closed-form inversion below | Closed-form cavity field below |

For a non-interacting baseline, `IndependentMLE(pseudocount=1.0, validate=True)` returns `FitResult[Independent]` with exact Laplace-smoothed fields $p_i = (n_i^+ + \alpha) / (M + 2\alpha)$ and $h_i = \frac{1}{2}\ln\frac{p_i}{1 - p_i}$.

---

## Method Details

### `MeanField` & `TAP`
- **Naive Mean Field (`MeanField(ridge=1e-8, validate=True)`):** Linear-response inversion of $m_i = \tanh(h_i + \sum_j J_{ij} m_j)$. Fast high-temperature baseline.
- **Inverse TAP (`TAP(ridge=1e-8, validate=True)`):** (Thouless, Anderson & Palmer 1977; Kappen & Rodríguez 1998; Tanaka 1998; Aurell & Ekeberg 2012.) Linear-response inversion of the TAP equations yields the coupling quadratic $`-(C^{-1})_{ij} = J_{ij} + 2 m_i m_j J_{ij}^2`$, whose physical branch is evaluated in cancellation-free closed form as $J_{ij} = \frac{-2 K_{ij}}{1 + \sqrt{1 - 8 m_i m_j K_{ij}}}$ (matching $-K_{ij}$ as $m_i m_j \to 0$). If the discriminant $1 - 8 m_i m_j K_{ij} < 0$ for any spin pair (no real TAP solution), `TAP` raises `ValueError`. Fields follow with the Onsager reaction term $+m_i \sum_j J_{ij}^2 (1 - m_j^2)$ in a single non-iterative pass.

### `IndependentPair` & `SessakMonasson`
- **Independent Pair (`IndependentPair(validate=True)`):** (Cocco & Monasson 2012.) Treats each pair $(i, j)$ as isolated. With second moment $\chi_{ij} = \langle s_i s_j \rangle = C_{ij} + m_i m_j$, the joint probabilities

  ```math
  p(s_i, s_j) = \frac{1 + m_i s_i + m_j s_j + \chi_{ij} s_i s_j}{4} = \frac{(1 + m_i s_i)(1 + m_j s_j) + s_i s_j C_{ij}}{4}
  ```

  yield $J_{ij}^{\text{IP}} = \frac{1}{4}\ln\frac{p_{++}p_{--}}{p_{+-}p_{-+}}$. Fields use mean-field consistency (standard literature convention).
- **Sessak–Monasson (`SessakMonasson(ridge=1e-8, validate=True)`):** (Sessak & Monasson 2009; Ricci-Tersenghi 2012 eq. 35; Nguyen et al. 2017 eq. 102.) Combines naive MF and IP while subtracting their shared two-spin loop overlap. Using the regularized empirical diagonal $C_{ii}^{\text{reg}} C_{jj}^{\text{reg}}$ ensures $-K$ and the loop term cancel identically for an isolated pair ($N = 2$). Fields use mean-field consistency.

### Bethe / Bethe–Peierls (`Bethe(ridge=1e-8, validate=True)`)
Exact on trees; implements the closed-form inversion of Ricci-Tersenghi (2012, eqs. 16–17, 34, A2). With $L_i = 1 - m_i^2$, $`\mathrm{inner}_{ij} = \sqrt{1 + 4 L_i L_j K_{ij}^2}`$, and discriminant

```math
\Delta_{ij} = \big(\mathrm{inner}_{ij} - 2 m_i m_j K_{ij}\big)^2 - 4 K_{ij}^2,
```

the couplings and Bethe self-consistent fields are

```math
\tanh(J_{ij}^{\text{BA}}) = m_i m_j - \frac{\mathrm{inner}_{ij} - \sqrt{\Delta_{ij}}}{2 K_{ij}}, \qquad h_i^{\text{BA}} = \operatorname{arctanh}(m_i) - \sum_{j \neq i} \operatorname{arctanh}\!\big(t_{ij}\,f(m_j, m_i, t_{ij})\big),
```

where $t_{ij} = \tanh(J_{ij}^{\text{BA}})$ and the cavity magnetization is

```math
f(m_1, m_2, t) = \frac{1 - t^2 - \sqrt{(1 - t^2)^2 - 4t(m_1 - m_2 t)(m_2 - m_1 t)}}{2t(m_2 - m_1 t)} \xrightarrow{t(m_2 - m_1 t) \to 0} \frac{m_1 - m_2 t}{1 - t^2}.
```

- **Normalization note:** Ricci-Tersenghi (2012, eq. 4 onward) uses the edge-counted-once convention matching `Ising` (no factor-of-2 rescaling); Nguyen & Berg (2012) instead define $t_{ij} = \tanh(2 J_{ij})$.
- **Zero-magnetization limit:** At $m = 0$, $\Delta_{ij} \equiv 1$ and $J_{ij}^{\text{BA}} = -\frac{1}{2}\operatorname{arcsinh}(2 K_{ij})$ (Nguyen & Berg 2012, eq. 13).
- **Numerical stability (`float32`):** Both $\tanh(J_{ij}^{\text{BA}})$ and $f(m_1, m_2, t)$ are evaluated using algebraically rationalized forms that cancel small denominators ($K_{ij} \to 0$ and $t(m_2 - m_1 t) \to 0$) analytically, avoiding catastrophic cancellation in `float32`.
- **Domain breakdown:** At strong coupling with nonzero magnetizations, $\Delta_{ij} < 0$ signals a genuine breakdown of the closed-form branch; `Bethe` raises `ValueError` rather than clipping—increase `ridge`, denoise `C`, or fall back to `MeanField`, `SessakMonasson`, or `Pseudolikelihood`.

---

## Marchenko–Pastur Covariance Denoising

When $M \sim N$ and the empirical covariance is noisy, pass the output of `jxs.stats.denoise_covariance` to `inf.fit_moments`. Use `validate=False` if this changes the spin diagonal identity (see [`../utilities.md`](../utilities.md) for all `jxs.stats` helpers).

In correlation space with aspect ratio $q = N / M$, `jxs.stats.denoise_covariance(C, n_samples=M)` replaces eigenvalues inside the Marchenko–Pastur noise bulk

```math
\lambda_\pm = \big(1 \pm \sqrt{q}\big)^2
```

by their mean (trace-preserving, keeping $C$ invertible when $q < 1$), while preserving signal eigenvalues outside $[\lambda_-, \lambda_+]$ before rescaling back to the empirical variances.

```python
import jax_spin as jxs
from jax_spin import inference as inf

# Direct fits on raw spin configurations
res_mf = jxs.fit(X, inf.MeanField(ridge=1e-6))
res_ip = jxs.fit(X, jxs.inference.IndependentPair())
res_ind = jxs.fit(X, jxs.inference.IndependentMLE())  # Independent baseline

# Explicit Marchenko-Pastur denoising workflow with inf.fit_moments
m = jxs.stats.magnetizations(X)
C = jxs.stats.covariance(X)
C_clean = jxs.stats.denoise_covariance(C, n_samples=X.shape[0])

res_tap = jxs.inference.fit_moments(
    inf.TAP(validate=False), magnetizations=m, covariance=C_clean
)
res_sm = jxs.inference.fit_moments(
    inf.SessakMonasson(validate=False), magnetizations=m, covariance=C_clean
)
res_bethe = jxs.inference.fit_moments(
    inf.Bethe(validate=False), magnetizations=m, covariance=C_clean
)

model_bethe = res_bethe.model
```
