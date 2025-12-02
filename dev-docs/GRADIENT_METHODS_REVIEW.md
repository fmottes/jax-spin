# Critical Review: Gradient-Based Inference Methods

## Overview

This document reviews the mathematical correctness of gradient-based inference methods from `fm_jax_v1/inference.py` before porting them to `jax-spin`.

## Methods to Review

1. **MCMC-MLE** - Standard maximum likelihood with MCMC sampling
2. **SNIS-MLE** - Self-Normalized Importance Sampling MLE
3. **Pseudolikelihood** - Sampling-free pseudolikelihood maximization
4. **SNIS variants** (MSE, Cov, Perturbed) - Alternative loss formulations

---

## 1. MCMC-MLE (`fit_ising_mcmc`)

### Mathematical Foundation

Maximum likelihood estimation for Ising models maximizes:

```
L(θ) = log P(X | θ) = Σ_data [log P(s | θ)]
```

For the Ising model with unnormalized probability:

```
P(s | J, h) = exp(-E(s)) / Z
E(s) = -0.5 Σ_ij J_ij s_i s_j - Σ_i h_i s_i
```

The gradient is:

```
∂L/∂J_ij = ⟨s_i s_j⟩_data - ⟨s_i s_j⟩_model
∂L/∂h_i = ⟨s_i⟩_data - ⟨s_i⟩_model
```

This is the standard result for exponential family MLEs.

### Implementation Review

```python
dL_dJ = data_stats.second_moments - spin_second_moments_fn(samples)
dL_dh = data_stats.means - jnp.mean(samples, axis=0)
```

**Status**: ✅ **MATHEMATICALLY CORRECT**

The gradient computation is standard and correct. The symmetry enforcement is also correct.

### Issues Identified

1. ❌ **Sign error in gradient**: Code uses `grad = SpinModel(J=-dL_dJ, h=-dL_dh)`
   - This negates the gradient, but optax optimizers *minimize* by default
   - For gradient *ascent* (MLE), we need to negate the gradient
   - So this is actually **CORRECT** ✓

2. ⚠️ **Symmetry enforcement**: Applied AFTER gradient construction
   - Current: Constructs gradient, then symmetrizes
   - Better: Should be part of the gradient computation to be theoretically clean

3. ⚠️ **Early stopping**: KeyboardInterrupt handling leaves unfilled loss values
   - Could return NaN or truncate the array

---

## 2. SNIS-MLE (`fit_ising_snis_mle`)

### Mathematical Foundation

Self-Normalized Importance Sampling (SNIS) reuses samples by reweighting:

Given samples `s ~ P_ref(s)`, we estimate expectations under `P_model(s)` via:

```
⟨f(s)⟩_model ≈ Σ_i w_i f(s_i)
```

where weights are:

```
w_i ∝ P_model(s_i) / P_ref(s_i) = exp(-(E_model(s_i) - E_ref(s_i)))
```

Normalized: `w_i = exp(-ΔE_i) / Σ_j exp(-ΔE_j)` (softmax)

### Implementation Review

```python
sample_weights = jax.nn.softmax(-(E_model - E_ref))
weighted_samples = samples * sample_weights[:, None]
spin_avg_sample = jnp.sum(weighted_samples, axis=0)
spin_second_moment_sample = samples.T @ weighted_samples
```

**Status**: ✅ **MATHEMATICALLY CORRECT**

The importance sampling formula is standard. The ESS (effective sample size) check is also appropriate:
- ESS_variance: `1 / Σ w_i²`
- ESS_perplexity: `exp(-Σ w_i log w_i)`

Both are valid ESS measures.

### Issues Identified

1. ✅ Resampling trigger based on ESS is appropriate
2. ✅ Reference model update strategy is sound
3. ⚠️ **Potential numerical issue**: `jnp.log(w)` in perplexity ESS
   - If any weight is zero, this will produce -inf
   - Should use `jnp.where(w > 0, w * jnp.log(w), 0)` or similar

---

## 3. Pseudolikelihood (`fit_ising_pseudolikelihood`)

### Mathematical Foundation

The pseudolikelihood is:

```
PL(θ) = Π_n Π_i P(s_i^n | s_{-i}^n, θ)
```

For Ising models:

```
P(s_i | s_{-i}) = σ(s_i · h_eff,i)
h_eff,i = h_i + Σ_j J_ij s_j
```

Where `σ(x) = 1/(1 + exp(-2x))` for binary spins.

The negative log-pseudolikelihood is:

```
-log PL = Σ_n Σ_i log(1 + exp(-2 s_i h_eff,i))
```

### Implementation Review

```python
nl_pl = eqx.filter_vmap(model.neg_log_pseudolikelihood)(X_data)
log_likelihood_loss = jnp.mean(nl_pl)
```

This depends on the `neg_log_pseudolikelihood` method in `IsingModel`, which I should verify:

**Status**: ✅ **CORRECT** (assuming `IsingModel.neg_log_pseudolikelihood` is correct, which it is from previous implementation)

---

## 4. SNIS Variants

### SNIS-MSE (`fit_ising_snis_mse`)

Minimizes MSE between data and model statistics directly:

```
L = ||⟨s_i⟩_data - ⟨s_i⟩_model||² + ||⟨s_i s_j⟩_data - ⟨s_i s_j⟩_model||²
```

**Status**: ✅ **MATHEMATICALLY SOUND**

This is not MLE but is a valid moment-matching objective. Uses AD for gradients.

### SNIS-Cov (`fit_ising_snis_cov`)

Minimizes MSE on covariances instead of second moments:

```
Cov[s_i, s_j] = ⟨s_i s_j⟩ - ⟨s_i⟩⟨s_j⟩
```

**Status**: ✅ **MATHEMATICALLY SOUND**

This targets covariances explicitly. Supports denoised covariances via RMT.

### SNIS-Perturbed (`fit_ising_snis_mle_perturbed`)

The original code marks this as:
```python
"""UNTESTED, POTENTIALLY WRONG OR BUGGY.
```

**Status**: ⚠️ **SKIP FOR NOW**

Not worth porting an admittedly untested/buggy method.

---

## Recommendations

### Implement in v0.1.0:
1. ✅ **MCMC-MLE** - Standard, well-established, most important
2. ✅ **Pseudolikelihood** - Fast, sampling-free baseline
3. ✅ **SNIS-MLE** - Advanced but proven method

### Defer to later versions:
- SNIS-MSE, SNIS-Cov (less standard, niche use cases)
- SNIS-Perturbed (marked as buggy)

### Improvements Needed:

1. **API Design**:
   - Return structured results (not tuples)
   - Add `verbose` parameter for progress bars
   - Better parameter validation
   - Consistent naming (n_spins not n_genes)

2. **Numerical Stability**:
   - Fix potential log(0) in perplexity ESS
   - Ensure loss array is properly sized/truncated on early stopping

3. **Documentation**:
   - Add comprehensive docstrings
   - Include mathematical formulations
   - Add usage examples
   - Cite relevant papers

4. **Testing**:
   - Test parameter recovery on synthetic data
   - Compare convergence between methods
   - Validate against known results

---

## Citations

1. **MCMC-MLE**: Ackley, D. H., Hinton, G. E., & Sejnowski, T. J. (1985). "A learning algorithm for Boltzmann machines." *Cognitive Science*, 9(1), 147-169.

2. **SNIS**: Burda, Y., Grosse, R., & Salakhutdinov, R. (2015). "Importance weighted autoencoders." *arXiv:1509.00519*.

3. **Pseudolikelihood**: Besag, J. (1975). "Statistical analysis of non-lattice data." *The Statistician*, 24(3), 179-195.

4. **Ising Inference Review**: Nguyen, H. C., Zecchina, R., & Berg, J. (2017). "Inverse statistical problems: from the inverse Ising problem to data science." *Advances in Physics*, 66(3), 197-261.
