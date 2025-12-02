# Ising Library Refactoring Plan
## Comprehensive Plan for Standalone JAX-based Inverse Ising Library

---

## Executive Summary

Transform the current `inv-ising-tests` repository into **`jaxising`** (or similar name), a standalone, production-ready library for inverse Ising problems accelerated with JAX. This involves consolidating duplicate code, extending functionality, improving API design, and adding comprehensive documentation and testing.

---

## Current State Analysis

### Repository Structure
```
inv-ising-tests/
├── fm_jax_v1/          # Older, feature-rich implementation
│   ├── analytic.py     # 6 analytic methods (MF, TAP, Bethe, IP, SM)
│   ├── inference.py    # 6 inference methods (MCMC, SNIS variants, PL)
│   ├── samplers.py     # Gibbs sampler with callbacks & clamping
│   └── states.py       # SpinModel + SpinStatsFromDataset
├── ising_lib/          # Newer, cleaner structure (incomplete)
│   ├── models/         # IsingModel (basic)
│   ├── inference/      # MLE only
│   └── samplers/       # Basic Gibbs
├── tests/              # Minimal test coverage
└── examples/           # Single notebook
```

### Key Findings

#### Strengths
1. **Rich functionality** in `fm_jax_v1`:
   - 6 analytic inference methods (Mean Field, TAP, Bethe, Independent Pair, Sessak-Monasson)
   - 6 gradient-based methods (MCMC-MLE, SNIS variants, Pseudolikelihood)
   - Advanced features: L1/L2 regularization, denoised covariances, perturbation support
   - Sophisticated Gibbs sampler with clamping and callbacks

2. **Clean architecture** in `ising_lib`:
   - Modular structure with separate models/inference/samplers
   - Uses Equinox for pytree-based models
   - Better separation of concerns

3. **JAX-native implementation**:
   - Full JIT compilation support
   - Efficient vectorization with vmap
   - Functional programming style

#### Critical Issues

1. **Code Duplication**:
   - Two parallel implementations (SpinModel vs IsingModel)
   - Duplicate Gibbs samplers with different features
   - Inconsistent naming conventions

2. **Incomplete Migration**:
   - `ising_lib` missing most features from `fm_jax_v1`
   - No clear migration path
   - Functionality fragmentation

3. **Naming Inconsistencies**:
   - `n_genes` vs `n_spins` (should be `n_spins`)
   - `SpinModel` vs `IsingModel` (should be `IsingModel`)
   - Inconsistent parameter ordering

4. **Missing Features**:
   - No Metropolis-Hastings sampler
   - No cluster algorithms (Wolff, Swendsen-Wang)
   - No Hamiltonian Monte Carlo
   - No graph utilities or structure learning
   - No visualization tools
   - No model comparison/evaluation metrics

5. **Documentation & Testing**:
   - Minimal docstrings
   - Very limited test coverage (~2 tests)
   - No usage examples beyond one notebook
   - No API documentation

6. **Package Infrastructure**:
   - Not installable as standalone package
   - No versioning strategy
   - No CI/CD
   - Not published to PyPI

---

## Proposed Library Architecture

### New Name: `jaxising`

A JAX-accelerated library for inverse Ising model inference.

### Module Structure

```
jaxising/
├── __init__.py                 # Public API
├── models/
│   ├── __init__.py
│   ├── base.py                 # Abstract Model class
│   ├── ising.py                # Standard Ising model
│   ├── kinetic_ising.py        # Time-dependent variants
│   └── constrained.py          # Models with constraints
├── inference/
│   ├── __init__.py
│   ├── analytic.py             # MF, TAP, Bethe, IP, SM
│   ├── gradient_based.py       # MLE, MSE, COV variants
│   ├── pseudolikelihood.py     # PL-based methods
│   └── base.py                 # Common inference interface
├── sampling/
│   ├── __init__.py
│   ├── gibbs.py                # Gibbs/Glauber dynamics
│   ├── metropolis.py           # Metropolis-Hastings
│   ├── cluster.py              # Wolff, Swendsen-Wang
│   └── hmc.py                  # Hamiltonian Monte Carlo (optional)
├── stats/
│   ├── __init__.py
│   ├── statistics.py           # Data statistics computation
│   └── denoising.py            # RMT-based denoising
├── utils/
│   ├── __init__.py
│   ├── graphs.py               # Graph generation utilities
│   ├── validation.py           # Input validation
│   └── types.py                # Type definitions
├── metrics/
│   ├── __init__.py
│   ├── evaluation.py           # Model evaluation metrics
│   └── comparison.py           # Model comparison tools
└── visualization/
    ├── __init__.py
    ├── plotting.py             # Plotting utilities
    └── networks.py             # Network visualization
```

### API Design Principles

1. **Consistent Interface**: All inference methods return `InferenceResult` dataclass
2. **Functional Style**: Pure functions, no hidden state
3. **Type Safety**: Full type hints with runtime validation
4. **Composability**: Methods can be chained and combined
5. **Flexibility**: Support for custom samplers, optimizers, metrics

---

## Detailed Refactoring Steps

### Phase 1: Foundation & Consolidation (Week 1)

#### 1.1 Set Up New Package Structure
- [ ] Create `jaxising/` directory structure
- [ ] Set up `pyproject.toml` with proper metadata
- [ ] Add `setup.py` for backwards compatibility
- [ ] Configure development dependencies (pytest, black, mypy, ruff)
- [ ] Add `.gitignore`, `LICENSE`, `CONTRIBUTING.md`

#### 1.2 Standardize Models Module
- [ ] Create abstract `Model` base class with:
  - `energy(state)` method
  - `local_field(state, idx)` method
  - Standard properties (`n_spins`, `parameter_count`)
- [ ] Implement `IsingModel` (consolidate SpinModel)
  - Rename all `n_genes` → `n_spins`
  - Add `from_data()` constructor
  - Add serialization methods (`to_dict()`, `from_dict()`)
- [ ] Add comprehensive docstrings with equations
- [ ] Add input validation

#### 1.3 Standardize Statistics Module
- [ ] Move `SpinStatsFromDataset` to `stats/statistics.py`
- [ ] Rename to `DataStatistics`
- [ ] Rename `n_genes` → `n_spins`
- [ ] Rename `gene_names` → `spin_names` (make optional)
- [ ] Extract `denoised_covs` to separate `stats/denoising.py`
- [ ] Add configuration for denoising (verbosity, method variants)
- [ ] Add other denoising methods (spectral, shrinkage)

### Phase 2: Sampling Algorithms (Week 2)

#### 2.1 Consolidate Gibbs Sampler
- [ ] Merge functionality from both implementations
- [ ] Support both trajectory return and final state return
- [ ] Keep callback support
- [ ] Keep spin clamping support
- [ ] Add burnin/thinning to single-chain sampler
- [ ] Add comprehensive docstrings
- [ ] Add tests for edge cases

#### 2.2 Implement Additional Samplers
- [ ] Metropolis-Hastings sampler
  - Single-spin flip dynamics
  - Block update variants
- [ ] Wolff cluster algorithm
  - Efficient for low-temperature sampling
  - Add bond probability calculation
- [ ] Swendsen-Wang algorithm
  - Global cluster updates
- [ ] (Optional) Hamiltonian Monte Carlo
  - For continuous-time Ising models

#### 2.3 Unified Sampling Interface
- [ ] Create `Sampler` protocol/base class
- [ ] Consistent API: `sample(model, n_samples, **kwargs)`
- [ ] Support for initial state specification
- [ ] Support for different observables
- [ ] Parallel chain support

### Phase 3: Inference Methods (Week 3)

#### 3.1 Analytic Methods
- [ ] Port all 6 methods from `fm_jax_v1/analytic.py`
- [ ] Standardize function signatures
- [ ] Add `InferenceConfig` dataclass for parameters
- [ ] Add method comparison utilities
- [ ] Add theory documentation for each method
- [ ] Comprehensive unit tests with known solutions

#### 3.2 Gradient-Based Methods
- [ ] Port all MCMC/SNIS methods
- [ ] Unify SNIS implementations (reduce code duplication)
- [ ] Create `MCMCConfig` and `SNISConfig` dataclasses
- [ ] Add learning rate scheduling
- [ ] Add early stopping support
- [ ] Add gradient clipping options
- [ ] Return training history in results

#### 3.3 Pseudolikelihood Methods
- [ ] Port pseudolikelihood method
- [ ] Add variants (composite, centered)
- [ ] Add batch training support
- [ ] Integration with optax optimizers

#### 3.4 Unified Interface
- [ ] Create `InferenceResult` dataclass:
  ```python
  @dataclass
  class InferenceResult:
      model: IsingModel
      history: Dict[str, Array]  # loss, metrics over time
      metadata: Dict[str, Any]   # method, config, runtime
      converged: bool
  ```
- [ ] Add `fit()` function dispatcher
- [ ] Add method selection utilities

### Phase 4: Utilities & Extensions (Week 4)

#### 4.1 Graph Utilities
- [ ] Random graph generators (Erdős–Rényi, Barabási–Albert, etc.)
- [ ] Lattice generators (1D, 2D, 3D, with/without PBC)
- [ ] Graph conversion utilities (networkx integration)
- [ ] Coupling matrix from graph structure

#### 4.2 Metrics & Evaluation
- [ ] Parameter recovery metrics (MSE, correlation)
- [ ] Statistical tests (chi-squared, KS test)
- [ ] Model selection (AIC, BIC, cross-validation)
- [ ] Effective sample size calculation
- [ ] Autocorrelation analysis

#### 4.3 Visualization
- [ ] Coupling matrix heatmaps
- [ ] Network visualization (circular, force-directed)
- [ ] Training curve plotting
- [ ] Sample trajectory visualization
- [ ] Energy landscape visualization

#### 4.4 Data Processing
- [ ] Discretization utilities (mean, median, quantile)
- [ ] Missing data handling
- [ ] Batch processing utilities
- [ ] Data validation and preprocessing

### Phase 5: Testing & Validation (Week 5)

#### 5.1 Unit Tests
- [ ] Tests for all model methods
- [ ] Tests for all samplers
- [ ] Tests for all inference methods
- [ ] Tests for utilities and metrics
- [ ] Property-based tests (hypothesis)
- [ ] Target: >80% code coverage

#### 5.2 Integration Tests
- [ ] End-to-end inference pipelines
- [ ] Method comparison tests
- [ ] Regression tests on standard datasets

#### 5.3 Benchmarks
- [ ] Runtime benchmarks for samplers
- [ ] Convergence benchmarks for inference
- [ ] Accuracy benchmarks vs known solutions
- [ ] Scalability tests (N=10, 100, 1000 spins)

#### 5.4 Validation
- [ ] Reproduce published results
- [ ] Compare with existing libraries (PyIsingModel, etc.)
- [ ] Validate on real datasets

### Phase 6: Documentation (Week 6)

#### 6.1 Code Documentation
- [ ] Comprehensive docstrings (NumPy style)
- [ ] Type hints throughout
- [ ] Inline comments for complex algorithms
- [ ] Code examples in docstrings

#### 6.2 User Documentation
- [ ] README with quick start
- [ ] Installation guide
- [ ] API reference (auto-generated with Sphinx)
- [ ] Conceptual guides:
  - What are Ising models?
  - Overview of inference methods
  - When to use which method
  - Performance considerations

#### 6.3 Tutorials
- [ ] Basic usage tutorial
- [ ] Analytic methods comparison
- [ ] MCMC inference tutorial
- [ ] Working with real data
- [ ] Custom samplers and extensions
- [ ] Advanced: perturbation experiments

#### 6.4 Theory Documentation
- [ ] Mathematical background
- [ ] Method derivations
- [ ] Complexity analysis
- [ ] References and citations

### Phase 7: Package Infrastructure (Week 7)

#### 7.1 Build System
- [ ] Configure `pyproject.toml` with dependencies
- [ ] Add optional dependencies (visualization, dev tools)
- [ ] Version management strategy
- [ ] Build scripts

#### 7.2 CI/CD
- [ ] GitHub Actions workflows:
  - Run tests on push/PR
  - Check code formatting (black, ruff)
  - Type checking (mypy)
  - Documentation build
  - Coverage reporting
- [ ] Pre-commit hooks
- [ ] Automated versioning and changelog

#### 7.3 Distribution
- [ ] PyPI package setup
- [ ] Documentation hosting (Read the Docs)
- [ ] GitHub releases
- [ ] Conda package (optional)

#### 7.4 Community
- [ ] Contributing guidelines
- [ ] Code of conduct
- [ ] Issue templates
- [ ] PR templates

---

## Key Technical Decisions

### 1. Naming Conventions
- **Library name**: `jaxising` (or `jax-ising`, `ising-jax`)
- **Model class**: `IsingModel` (not `SpinModel`)
- **Spin count**: `n_spins` (not `n_genes`)
- **Coupling matrix**: `J` (standard notation)
- **External field**: `h` (standard notation)

### 2. API Consistency
```python
# Inference methods return InferenceResult
result = jaxising.inference.fit_mle(data, model, config)

# Samplers return samples array
samples = jaxising.sampling.gibbs(model, n_samples=1000, key=key)

# Models are immutable pytrees
model = IsingModel(J=J, h=h)
new_model = model.with_coupling(new_J)
```

### 3. Configuration Management
```python
# Use dataclasses for configuration
config = MCMCConfig(
    n_epochs=100,
    samples_per_gradient=500,
    learning_rate=1e-3,
    optimizer=optax.adam,
    burn_in=1000,
    thinning=10,
)
```

### 4. Error Handling
- Validate inputs at API boundaries
- Raise informative errors with suggestions
- Use warnings for non-critical issues
- Fail fast with clear error messages

### 5. Performance
- JIT-compile hot paths
- Use vmap for parallelization
- Provide batch processing utilities
- Profile and optimize critical paths
- Document computational complexity

---

## Migration Strategy

### For Existing Users

1. **Deprecation Path**: Keep `fm_jax_v1` for one version with deprecation warnings
2. **Migration Guide**: Document how to update code
3. **Compatibility Layer**: Provide aliases for common patterns
4. **Examples**: Show old vs new code side-by-side

### Example Migration
```python
# Old (fm_jax_v1)
from fm_jax_v1.analytic import fit_ising_mf
from fm_jax_v1.states import SpinModel

model = fit_ising_mf(X, denoised_covs=True, lambda_l2=0.01)

# New (jaxising)
from jaxising.inference.analytic import fit_mean_field
from jaxising import IsingModel

config = MeanFieldConfig(denoise_covariance=True, l2_regularization=0.01)
result = fit_mean_field(X, config=config)
model = result.model
```

---

## Success Metrics

### Technical Metrics
- [ ] Test coverage >80%
- [ ] All public functions have docstrings
- [ ] Type hints coverage 100%
- [ ] No critical code smells (SonarCloud)
- [ ] Documentation coverage 100%

### Performance Metrics
- [ ] Faster or comparable to existing implementations
- [ ] Scales to N>100 spins efficiently
- [ ] Memory efficient (no unnecessary copies)

### Community Metrics
- [ ] Published to PyPI
- [ ] Documentation online
- [ ] At least 5 example notebooks
- [ ] README with badges and quick start
- [ ] Contributing guide available

---

## Timeline Summary

| Phase | Duration | Key Deliverables |
|-------|----------|------------------|
| 1: Foundation | 1 week | Package structure, core models |
| 2: Sampling | 1 week | All samplers implemented |
| 3: Inference | 1 week | All inference methods ported |
| 4: Utilities | 1 week | Graphs, metrics, visualization |
| 5: Testing | 1 week | >80% coverage, benchmarks |
| 6: Documentation | 1 week | Docs, tutorials, examples |
| 7: Infrastructure | 1 week | CI/CD, PyPI, release |
| **Total** | **7 weeks** | Production-ready library |

---

## Risk Mitigation

### Technical Risks
1. **JAX version compatibility**: Pin JAX version, test on multiple versions
2. **Performance regressions**: Benchmark suite in CI
3. **API design errors**: Early user feedback, beta release

### Process Risks
1. **Scope creep**: Stick to planned features for v1.0
2. **Testing gaps**: Mandatory coverage checks in CI
3. **Documentation drift**: Auto-generate API docs

---

## Future Extensions (Post v1.0)

1. **Model variants**:
   - Continuous Ising models
   - Potts models
   - Mixed discrete-continuous models

2. **Inference methods**:
   - Variational inference
   - Neural network-based inference
   - Adaptive sampling strategies

3. **Advanced features**:
   - GPU multi-node support
   - Streaming data inference
   - Online learning

4. **Applications**:
   - Specific domains (genomics, neuroscience, social networks)
   - Pre-trained models
   - Model zoo

---

## Conclusion

This refactoring will transform the current experimental codebase into a professional, production-ready library that:

1. **Consolidates** existing functionality with a clean API
2. **Extends** capabilities with new samplers and utilities
3. **Standardizes** code quality, testing, and documentation
4. **Enables** the community to use, contribute, and extend the library

The resulting `jaxising` library will be the go-to JAX-accelerated solution for inverse Ising problems, combining performance, flexibility, and ease of use.
