# Current Codebase Analysis

## Code Inventory

### `fm_jax_v1/` - Mature Implementation (Feature-Complete)

#### **analytic.py** (~310 lines)
Implements 6 analytic inference methods:

1. **Mean Field (MF)** - `fit_ising_mf()`
   - Fastest, least accurate
   - Assumes weak correlations
   - J = -C_inv with diagonal zeroed
   - Lines: 7-59

2. **Thouless-Anderson-Palmer (TAP)** - `fit_ising_tap()`
   - Iterative improvement over MF
   - Includes reaction term
   - Better for moderate correlations
   - Lines: 62-122

3. **Bethe Approximation** - `fit_ising_bethe()`
   - Based on cavity method
   - Exact on trees
   - Complex analytical formulas
   - Lines: 125-196

4. **Independent Pair (IP)** - `fit_ising_ip()`
   - Pairwise independent inference
   - Uses joint probability of pairs
   - Lines: 199-253

5. **Sessak-Monasson (SM)** - `fit_ising_sm()`
   - Small-correlation expansion
   - Combines MF + IP + corrections
   - Good at high temperature
   - Lines: 256-309

**Features**:
- L2 regularization support
- Denoised covariance option (RMT-based)
- Numerical stability (epsilon handling, nan_to_num)
- Comprehensive docstrings

#### **inference.py** (~1018 lines)
Implements 6 gradient-based inference methods:

1. **MCMC-MLE** - `fit_ising_mcmc()` (Lines 13-147)
   - Standard maximum likelihood with MCMC sampling
   - Analytic gradient computation
   - Supports custom optimizers (Optax)
   - L1/L2 regularization
   - Multiple loss reporting (MSE, NLPL)

2. **SNIS-MLE** - `fit_ising_snis_mle()` (Lines 150-319)
   - Self-Normalized Importance Sampling
   - Adaptive resampling based on ESS
   - More efficient than standard MCMC
   - Tracks sampling trigger rate

3. **SNIS-MLE-Perturbed** - `fit_ising_snis_mle_perturbed()` (Lines 322-562)
   - SNIS with perturbation experiments
   - Supports clamped spins
   - Multiple perturbed datasets
   - Gradient averaging
   - **Status**: UNTESTED

4. **SNIS-MSE** - `fit_ising_snis_mse()` (Lines 565-735)
   - MSE loss with automatic differentiation
   - No analytic gradient
   - SNIS for efficient sampling

5. **Pseudolikelihood** - `fit_ising_pseudolikelihood()` (Lines 738-836)
   - No sampling required
   - Fast training
   - Less accurate than MLE
   - Fully differentiable

6. **SNIS-COV** - `fit_ising_snis_cov()` (Lines 839-1017)
   - Covariance matching loss
   - AD-based gradient
   - Denoised covariance option

**Common Features**:
- Progress bars (tqdm)
- Customizable optimizers
- Burn-in and thinning support
- Initial state/model configuration
- Training history tracking
- Keyboard interrupt handling
- L1/L2 regularization
- Multiple ESS types (variance, perplexity)

#### **samplers.py** (~134 lines)

**Functions**:
1. `gibbs_chain()` - Single Gibbs chain (Lines 10-81)
   - Glauber dynamics
   - Callback support for observables
   - Spin clamping for perturbations
   - Returns final state + logged callbacks
   - Unrolling optimization

2. `sample_gibbs_ensemble()` - Ensemble sampler (Lines 84-133)
   - Multiple independent samples
   - Burn-in phase
   - Thinning between samples
   - Vectorized with vmap
   - Spin clamping support

#### **states.py** (~131 lines)

**Classes**:

1. **SpinModel** (Lines 8-34)
   - Equinox Module
   - Properties: `J`, `h`, `n_spins`
   - Methods:
     - `energy(state)` - Hamiltonian
     - `local_field(state, idx)` - Local field
     - `neg_log_pseudolikelihood(state)` - For PL inference

2. **SpinStatsFromDataset** (Lines 36-131)
   - Compute statistics from spin data
   - Properties: means, covs, second_moments, n_samples, n_genes
   - **Key Feature**: `denoised_covs` property
     - Random Matrix Theory (Marchenko-Pastur)
     - Eigenvalue filtering
     - Correlation → Covariance transformation
     - Verbose logging of filtering
   - **Issue**: Uses `n_genes` instead of `n_spins`

### `ising_lib/` - New Architecture (Incomplete)

#### **models/base.py** (~13 lines)
- Abstract `Model` class with ABC
- Single abstract method: `energy(state)`
- Equinox Module base

#### **models/ising.py** (~28 lines)
- Concrete `IsingModel` implementation
- Properties: `J`, `h`, `n_spins`
- Methods:
  - `energy(state)` - Same as fm_jax_v1
  - `local_field(state, idx)` - Same as fm_jax_v1
- **Missing**: pseudolikelihood method

#### **inference/mle.py** (~62 lines)
- Single method: `fit_mle()`
- Simplified MCMC-MLE implementation
- Missing features vs fm_jax_v1:
  - No burn-in parameter
  - No thinning
  - No initial state configuration
  - No regularization
  - No loss type selection
  - No history tracking
  - Re-initializes chain each epoch (inefficient)
  - No early stopping

#### **samplers/gibbs.py** (~77 lines)
- Single function: `gibbs_chain()`
- Returns full trajectory (not final state)
- Supports spin clamping
- **Missing** vs fm_jax_v1:
  - No callback support
  - No ensemble sampler
  - Different return signature

#### **stats.py** (~27 lines)
- Minimal statistics computation
- `SpinStatsFromDataset` class (simplified)
- **Missing**:
  - No denoised covariance
  - No gene names support
  - Uses `n_spins` correctly (unlike fm_jax_v1)

### **tests/** - Minimal Coverage

#### **test_models.py** (~33 lines)
- Tests for IsingModel only
- 3 tests:
  - Model creation
  - Energy computation
  - Local field computation
- Basic fixture usage

#### **test_samplers.py** (~21 lines)
- Single test: trajectory shape
- No convergence tests
- No statistical tests

### **examples/** - Limited Examples

- Single notebook: `getting_started.ipynb`
- No comprehensive tutorials
- No method comparison examples
- No real data examples

---

## Key Inconsistencies

### Naming
| Concept | fm_jax_v1 | ising_lib | Should Be |
|---------|-----------|-----------|-----------|
| Model class | `SpinModel` | `IsingModel` | `IsingModel` ✓ |
| Spin count | `n_genes` | `n_spins` | `n_spins` ✓ |
| Spin names | `gene_names` | N/A | `spin_names` |
| Chain function | `gibbs_chain` (returns state) | `gibbs_chain` (returns trajectory) | Needs unification |

### Function Signatures
```python
# fm_jax_v1
gibbs_chain(..., callbacks, *, key, clamp_spins) → (final_state, logged)

# ising_lib
gibbs_chain(..., *, key, clamp_spins) → trajectory
```

### Statistics Classes
```python
# fm_jax_v1.states
SpinStatsFromDataset(X, gene_names, discretization_type)
  .n_genes, .gene_names, .denoised_covs

# ising_lib.stats
SpinStatsFromDataset(X)
  .n_spins  # No denoising, no names
```

---

## Feature Comparison Matrix

| Feature | fm_jax_v1 | ising_lib | Priority |
|---------|-----------|-----------|----------|
| **Analytic Methods** ||||
| Mean Field | ✓ | ✗ | HIGH |
| TAP | ✓ | ✗ | HIGH |
| Bethe | ✓ | ✗ | MEDIUM |
| Independent Pair | ✓ | ✗ | MEDIUM |
| Sessak-Monasson | ✓ | ✗ | LOW |
| **Gradient Methods** ||||
| MCMC-MLE | ✓ | ✓ (basic) | HIGH |
| SNIS-MLE | ✓ | ✗ | HIGH |
| SNIS-MSE | ✓ | ✗ | MEDIUM |
| SNIS-COV | ✓ | ✗ | MEDIUM |
| Pseudolikelihood | ✓ | ✗ | MEDIUM |
| Perturbation support | ✓ | ✗ | LOW |
| **Samplers** ||||
| Gibbs (basic) | ✓ | ✓ | HIGH |
| Gibbs (ensemble) | ✓ | ✗ | HIGH |
| Gibbs callbacks | ✓ | ✗ | LOW |
| Spin clamping | ✓ | ✓ | MEDIUM |
| Metropolis-Hastings | ✗ | ✗ | MEDIUM |
| Cluster (Wolff, SW) | ✗ | ✗ | LOW |
| **Statistics** ||||
| Basic stats | ✓ | ✓ | HIGH |
| Denoised covariance | ✓ | ✗ | MEDIUM |
| RMT filtering | ✓ | ✗ | MEDIUM |
| **Regularization** ||||
| L1 | ✓ | ✗ | MEDIUM |
| L2 | ✓ | ✗ | HIGH |
| **Model Features** ||||
| Energy | ✓ | ✓ | HIGH |
| Local field | ✓ | ✓ | HIGH |
| Pseudolikelihood | ✓ | ✗ | MEDIUM |
| Serialization | ✗ | ✗ | MEDIUM |
| **Optimization** ||||
| Custom optimizers | ✓ | Partial | HIGH |
| Learning rate | ✓ | ✓ | HIGH |
| Early stopping | ✗ | ✗ | MEDIUM |
| Gradient clipping | ✗ | ✗ | LOW |
| **Utilities** ||||
| Graph generation | ✗ | ✗ | MEDIUM |
| Visualization | ✗ | ✗ | MEDIUM |
| Metrics/evaluation | ✗ | ✗ | HIGH |
| **Testing** ||||
| Unit tests | ✗ | ✓ (minimal) | HIGH |
| Integration tests | ✗ | ✗ | HIGH |
| Benchmarks | ✗ | ✗ | MEDIUM |
| **Documentation** ||||
| Docstrings | Partial | Minimal | HIGH |
| API docs | ✗ | ✗ | HIGH |
| Tutorials | ✗ | ✗ | HIGH |
| Theory docs | ✗ | ✗ | MEDIUM |

---

## Code Quality Assessment

### Strengths
1. ✅ JAX-native implementation (JIT, vmap, scan)
2. ✅ Functional programming style
3. ✅ Uses Equinox for PyTree models
4. ✅ Efficient implementations (einsum, vectorization)
5. ✅ Good numerical stability (epsilon handling)

### Issues
1. ❌ **Very low test coverage** (~2 basic tests)
2. ❌ **No type hints** in most of fm_jax_v1
3. ❌ **Inconsistent naming** between modules
4. ❌ **Code duplication** between fm_jax_v1 and ising_lib
5. ❌ **Minimal documentation** beyond docstrings
6. ❌ **No CI/CD** setup
7. ❌ **Not a proper package** (no setup.py, not on PyPI)
8. ❌ **Untested code** (SNIS-perturbed marked UNTESTED)
9. ❌ **Print statements** in library code (denoised_covs)
10. ❌ **No input validation** for many functions

---

## Dependencies Analysis

### Core Dependencies
```toml
equinox = ">=0.13.0"     # PyTree models
jax = ">=0.6.2"          # Core framework
optax = ">=0.2.5"        # Optimizers
```

### Heavy Dependencies (May Not Be Needed)
```toml
scanpy = ">=1.11.3"      # Single-cell analysis - REMOVE?
anndata = ">=0.11.4"     # Annotated data - REMOVE?
networkx = ">=3.4.2"     # Could be optional
matplotlib = ">=3.10.3"  # Could be optional
scikit-learn = ">=1.7.1" # Used for what? Audit needed
```

### Missing Dependencies
- `pytest` - For testing
- `mypy` - For type checking
- `black` / `ruff` - For formatting
- `sphinx` - For documentation

---

## Technical Debt

### High Priority
1. **Consolidate duplicate code** (SpinModel vs IsingModel)
2. **Standardize naming** (n_genes → n_spins)
3. **Add comprehensive tests** (current: ~2 tests)
4. **Add type hints** throughout
5. **Remove print statements** from library code

### Medium Priority
6. **Unify sampler interfaces** (trajectory vs state return)
7. **Add input validation** to public APIs
8. **Extract configuration** into dataclasses
9. **Add proper logging** instead of prints
10. **Document all public APIs**

### Low Priority
11. **Add serialization** (save/load models)
12. **Add visualization** utilities
13. **Add graph utilities**
14. **Optimize memory usage**
15. **Add benchmarking suite**

---

## Migration Complexity Estimate

| Component | Complexity | Effort | Risk |
|-----------|------------|--------|------|
| Models unification | Low | 1 day | Low |
| Statistics consolidation | Medium | 2 days | Low |
| Gibbs sampler merge | Medium | 2 days | Medium |
| Analytic methods port | Low | 2 days | Low |
| Gradient methods port | High | 5 days | Medium |
| New samplers | Medium | 3 days | Medium |
| Testing suite | High | 5 days | Low |
| Documentation | High | 7 days | Low |
| Package setup | Medium | 3 days | Low |

**Total Estimated Effort**: ~30 working days (6 weeks)

---

## Recommendations

### Immediate Actions (Week 1)
1. ✅ Create detailed refactoring plan (DONE)
2. Decide on final library name (`jaxising` recommended)
3. Set up new package structure
4. Merge and standardize model classes
5. Fix naming inconsistencies (n_genes → n_spins)

### Short Term (Weeks 2-3)
6. Port all analytic methods with tests
7. Port and unify gradient-based methods
8. Consolidate samplers
9. Add comprehensive test suite
10. Add type hints throughout

### Medium Term (Weeks 4-5)
11. Add new samplers (Metropolis, cluster algorithms)
12. Add utilities (graphs, metrics, visualization)
13. Write comprehensive documentation
14. Create tutorial notebooks
15. Set up CI/CD

### Long Term (Week 6+)
16. Publish to PyPI
17. Create documentation website
18. Gather user feedback
19. Plan v1.1 features
20. Build community

---

## Success Criteria

A successful refactoring will deliver:

✓ **Unified codebase** with no duplication
✓ **>80% test coverage** with comprehensive tests
✓ **Full type hints** and modern Python practices
✓ **Complete documentation** (API + tutorials + theory)
✓ **Installable package** via pip from PyPI
✓ **CI/CD pipeline** for quality assurance
✓ **5+ example notebooks** demonstrating features
✓ **Benchmark suite** for performance validation
✓ **Clean API** that is intuitive and consistent
✓ **Production-ready** code quality

This will position the library as the go-to JAX solution for inverse Ising problems.
