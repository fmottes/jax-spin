# Critical Review of Analytic Inference Methods

## Overview

This document provides a critical mathematical analysis of the 6 analytic methods in `fm_jax_v1/analytic.py` before porting to the new library.

---

## 1. Mean Field (MF) Approximation

### Current Implementation
```python
J = -jnp.linalg.inv(regularized_covs)
J = J.at[jnp.diag_indices(J.shape[0])].set(0)
h = jnp.arctanh(data_stats.means) - J @ data_stats.means
```

### Mathematical Derivation
In naive mean field, we assume factorized distribution and get:
```
m_i = tanh(h_i + Σ_j J_ij m_j)
```

Inverting:
```
arctanh(m_i) = h_i + Σ_j J_ij m_j
h_i = arctanh(m_i) - Σ_j J_ij m_j
```

For J: The connected correlation in MF is approximately:
```
C_ij^connected ≈ (∂m_i/∂J_ij)
```

The approximation `J ≈ -C_inv` comes from the TAP equations linearized around the solution.

### Issues Identified

1. ✅ **Formula is correct** for naive MF
2. ⚠️ **Potential NaN**: `arctanh(m)` fails if `|m| >= 1`
   - **Fix**: Clip magnetizations before arctanh
3. ⚠️ **J symmetrization**: After inversion, J may not be symmetric
   - **Fix**: Symmetrize: `J = (J + J.T) / 2`
4. ✅ **Diagonal zeroing** is correct

### Recommendation
**KEEP** with fixes:
- Add `m = jnp.clip(m, -1+eps, 1-eps)` before arctanh
- Symmetrize J after inversion

---

## 2. TAP (Thouless-Anderson-Palmer) Approximation

### Current Implementation
```python
J = -jnp.linalg.inv(regularized_covs)
J = J.at[jnp.diag_indices(J.shape[0])].set(0)

tap_correction = m * (J**2 @ (1 - m**2))
h_new = jnp.arctanh(m) - J @ m + tap_correction
```

### Mathematical Derivation
TAP equations include Onsager reaction term:
```
m_i = tanh(h_i + Σ_j J_ij m_j - m_i Σ_j J_ij^2 (1 - m_j^2))
```

Inverting:
```
arctanh(m_i) = h_i + Σ_j J_ij m_j - m_i Σ_j J_ij^2 (1 - m_j^2)
h_i = arctanh(m_i) - Σ_j J_ij m_j + m_i Σ_j J_ij^2 (1 - m_j^2)
```

### Issues Identified

1. ✅ **TAP correction formula is correct**
2. ⚠️ **Same arctanh issue** as MF
3. ⚠️ **J from MF may not be optimal** for TAP
   - TAP has its own consistency equations for J
   - Using MF's J is an approximation
4. ⚠️ **Iterative update with damping**:
   - Current: `h_updated = alpha * h_new + (1 - alpha) * h`
   - This is mixing, not necessarily convergent
   - No convergence check

### Recommendation
**KEEP** with fixes:
- Add magnetization clipping
- Add convergence tolerance check
- Consider whether to iterate J as well (literature check needed)

---

## 3. Bethe Approximation

### Current Implementation
Complex formula from Ricci-Tersenghi (2012) - see lines 165-193.

### Issues Identified

1. ⚠️ **VERY COMPLEX FORMULA** - difficult to verify without paper
2. 🔴 **Uses `nan_to_num`** - red flag for numerical stability
3. ⚠️ **Multiple nested square roots** - potential for numerical errors
4. ❓ **Citation**: Ricci-Tersenghi (2012) - need to verify exact formula
5. ⚠️ **No domain checks** on square root arguments before `maximum(0, ...)`

### Concerns
The formula attempts to solve:
```
t_ij = tanh(J_ij)
```
from the inverse Bethe problem, but the specific algebraic form is unclear.

**Key Question**: Is this the exact formula from Ricci-Tersenghi (2012)?

### Recommendation
**REVIEW CAREFULLY** before porting:
- Find and read Ricci-Tersenghi (2012) paper
- Verify formula step-by-step
- Add domain validation
- Consider alternative implementations (e.g., iterative Bethe-Peierls)
- Remove `nan_to_num` and handle edge cases properly

---

## 4. Independent Pair (IP) Approximation

### Current Implementation
```python
C = covs + jnp.outer(m, m)  # Second moments <s_i s_j>
p_ij_11 = (1 + m_i + m_j + C) / 4
p_ij_10 = (1 + m_i - m_j - C) / 4
p_ij_01 = (1 - m_i + m_j - C) / 4
p_ij_00 = (1 - m_i - m_j + C) / 4
J = 0.25 * jnp.log((p_ij_11 * p_ij_00) / (p_ij_10 * p_ij_01 + eps))
```

### Mathematical Derivation
For isolated pair (i, j) with spins s ∈ {-1, +1}:
```
P(s_i, s_j) ∝ exp(J_ij s_i s_j + h_i s_i + h_j s_j)
```

Marginalizing to get magnetizations and correlations:
```
<s_i> = m_i
<s_j> = m_j
<s_i s_j> = C_ij
```

The joint probabilities are:
```
p(+1, +1) = (1 + m_i + m_j + C_ij) / 4
p(+1, -1) = (1 + m_i - m_j - C_ij) / 4
p(-1, +1) = (1 - m_i + m_j - C_ij) / 4
p(-1, -1) = (1 - m_i - m_j + C_ij) / 4
```

From the Ising model:
```
J_ij = (1/4) log(p_++ p_-- / p_+- p_-+)
```

### Issues Identified

1. ✅ **Formula is mathematically correct**
2. ✅ **Uses C = cov + m⊗m correctly** to get second moments
3. ⚠️ **Clipping of C and m** - hardcoded to `1-eps`
   - Should be `1` for binary spins, but good numerical practice
4. ⚠️ **Field calculation**: `h = arctanh(m) - J @ m`
   - Assumes mean-field consistency, not IP consistency
   - In true IP, each pair should be independent
   - This is an approximation
5. 🔴 **Uses `nan_to_num`** - should handle invalid domains explicitly

### Recommendation
**KEEP** with improvements:
- Replace `nan_to_num` with proper error handling
- Document that h uses MF approximation, not IP
- Add validation that probabilities sum to 1

---

## 5. Sessak-Monasson (SM) Approximation

### Current Implementation
```python
C_inv = jnp.linalg.inv(covs + lambda_l2 * jnp.identity(...))
ip_model = fit_ising_ip(X, denoised_covs=denoised_covs)
J_ip = ip_model.J

correction = covs / ((1 - m_i_sq) * (1 - m_j_sq) - covs**2 + eps)
J = -C_inv + J_ip - correction
```

### Mathematical Background
Sessak & Monasson (2009) derived a small-correlation expansion:
```
J_ij = -C^{-1}_ij + [correction terms based on IP and susceptibility]
```

### Issues Identified

1. ❓ **Formula source unclear** - need to verify against SM (2009) paper
2. 🔴 **Uses `nan_to_num`** - numerical instability indicator
3. ⚠️ **Correction formula**:
   ```
   correction = cov / ((1-m_i^2)(1-m_j^2) - cov^2 + eps)
   ```
   - Denominator can be very small → large correction
   - Need to verify this is the correct SM formula
4. ⚠️ **Calls `fit_ising_ip` internally** - adds computational cost
5. ⚠️ **Field from MF** again, not SM-specific

### Recommendation
**VERIFY CAREFULLY** before porting:
- Read Sessak & Monasson (2009) paper
- Check if correction formula is correct
- Determine if SM has its own h calculation
- Add numerical safeguards

---

## Common Issues Across All Methods

### 1. Magnetization Clipping
**Problem**: `arctanh(m)` is undefined for `|m| = 1`

**Solution**:
```python
eps = 1e-10
m = jnp.clip(m, -1 + eps, 1 - eps)
```

### 2. Use of `nan_to_num`
**Problem**: Masks errors instead of handling them

**Solution**:
- Validate inputs before operations
- Use `jnp.where` for conditional operations
- Raise warnings for invalid domains

### 3. J Symmetrization
**Problem**: Matrix inversion may not produce symmetric J

**Solution**:
```python
J = (J + J.T) / 2
```

### 4. Missing Citations
**Problem**: No references to source papers

**Solution**: Add proper citations:
- Mean Field: Standard textbook (e.g., Mezard & Montanari)
- TAP: Thouless, Anderson, Palmer (1977)
- Bethe: Ricci-Tersenghi (2012) or Mezard & Montanari (2009)
- IP: Cocco & Monasson (2012)
- SM: Sessak & Monasson (2009)

### 5. No Input Validation
**Problem**: No checks on data quality

**Solution**:
- Check `X ∈ {-1, +1}`
- Check for sufficient samples
- Check for non-singular covariance

---

## Recommendations Summary

| Method | Status | Action |
|--------|--------|--------|
| Mean Field | ✅ Keep | Add clipping, symmetrization |
| TAP | ✅ Keep | Add clipping, convergence check |
| Bethe | ⚠️ Review | Verify formula against paper |
| IP | ✅ Keep | Remove nan_to_num, add validation |
| SM | ⚠️ Review | Verify formula against paper |

---

## Priority Actions

### High Priority (Before Implementation)
1. **Read papers**:
   - Ricci-Tersenghi (2012) for Bethe
   - Sessak & Monasson (2009) for SM
2. **Verify complex formulas** mathematically
3. **Add citations** to all methods

### Medium Priority (During Implementation)
1. **Add magnetization clipping** to all methods
2. **Symmetrize J** after computation
3. **Replace nan_to_num** with proper error handling
4. **Add input validation**

### Low Priority (Post-Implementation)
1. **Add convergence checks** for iterative methods (TAP)
2. **Benchmark against known solutions** (e.g., fully connected models)
3. **Compare methods** on synthetic data

---

## References to Obtain

1. Thouless, D. J., Anderson, P. W., & Palmer, R. G. (1977). "Solution of 'solvable model of a spin glass'". Phil. Mag. 35(3), 593-601.

2. Sessak, V., & Monasson, R. (2009). "Small-correlation expansions for the inverse Ising problem". J. Phys. A: Math. Theor. 42, 055001.

3. Ricci-Tersenghi, F. (2012). "The Bethe approximation for solving the inverse Ising problem: a comparison with other inference methods". J. Stat. Mech. P08015.

4. Cocco, S., & Monasson, R. (2012). "Adaptive cluster expansion for inferring Boltzmann machines with noisy data". Phys. Rev. Lett. 106, 090601.

5. Mézard, M., & Montanari, A. (2009). "Information, Physics, and Computation". Oxford University Press.

---

## Next Steps

1. ✅ Create this review document
2. ⏳ Obtain and read key papers (Ricci-Tersenghi 2012, Sessak-Monasson 2009)
3. ⏳ Verify Bethe and SM formulas
4. ⏳ Implement with fixes and proper error handling
5. ⏳ Add comprehensive tests with known solutions
6. ⏳ Add proper citations in docstrings
