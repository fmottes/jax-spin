# AI Agents Development Guide

This document provides guidance for AI coding agents (like Claude Code, Cursor, Copilot) working on the jax-spin project.

## Project Overview

**jax-spin** is a JAX-based library for inference and sampling in Ising spin models. It focuses on:

- **High performance**: GPU/TPU acceleration via JAX
- **Multiple inference methods**: Analytic (Mean Field, TAP, Independent Pair) and gradient-based (MCMC-MLE, SNIS-MLE, Pseudolikelihood)
- **Flexible sampling**: Gibbs and Metropolis-Hastings samplers
- **Type safety**: Complete type annotations throughout

## Architecture

### Package Structure

```
jax-spin/
├── src/jax_spin/
│   ├── __init__.py          # Main package exports
│   ├── models.py            # IsingModel class
│   ├── stats.py             # Statistical utilities
│   ├── inference/
│   │   ├── __init__.py      # Inference method exports
│   │   ├── analytic.py      # Analytic approximations
│   │   └── gradient.py      # Gradient-based methods
│   └── sampling/
│       ├── __init__.py      # Sampler exports
│       ├── gibbs.py         # Gibbs sampling
│       └── metropolis.py    # Metropolis-Hastings
├── tests/                   # Comprehensive test suite
├── docs/                    # MkDocs documentation
├── dev-docs/                # Development documentation
└── examples/                # Jupyter notebook examples
```

### Core Components

#### 1. IsingModel (`models.py`)

The central data structure using Equinox:

```python
class IsingModel(eqx.Module):
    J: jnp.ndarray  # Coupling matrix (n_spins, n_spins)
    h: jnp.ndarray  # External fields (n_spins,)
```

Key properties:
- Immutable (functional style)
- JIT-compatible
- Enforces J symmetry and zero diagonal

#### 2. Inference Methods (`inference/`)

**Analytic methods** (`analytic.py`):
- `fit_mean_field()`: Fast approximate inference
- `fit_tap()`: Improved TAP approximation with self-consistency
- `fit_independent_pair()`: Pairwise correlations

**Gradient-based methods** (`gradient.py`):
- `fit_pseudolikelihood()`: Fast, sampling-free (but approximate)
- `fit_mcmc_mle()`: Accurate but slow, uses MCMC
- `fit_snis_mle()`: Self-normalized importance sampling

All return `IsingModel` or `InferenceResult`.

#### 3. Samplers (`sampling/`)

**Gibbs sampler** (`gibbs.py`):
- `gibbs_chain()`: Single chain with optional trajectory
- `sample_ensemble()`: Multiple independent samples

**Metropolis sampler** (`metropolis.py`):
- `metropolis_chain()`: Temperature-controlled sampling
- `sample_ensemble()`: Multiple samples with burn-in

#### 4. Statistical Utilities (`stats.py`)

Core functions:
- `compute_magnetizations()`, `compute_correlations()`, `compute_covariances()`
- Matrix utilities: `symmetrize_matrix()`, `zero_diagonal()`
- Clipping: `clip_magnetizations()` (for numerical stability)
- Validation: `validate_spin_data()`

## Development Conventions

### 1. JAX Best Practices

**Use functional style:**
```python
# Good: Pure function
def update_model(model: IsingModel, delta_J: jnp.ndarray) -> IsingModel:
    return IsingModel(J=model.J + delta_J, h=model.h)

# Bad: Mutation
def update_model(model: IsingModel, delta_J: jnp.ndarray) -> None:
    model.J += delta_J  # Won't work with Equinox!
```

**JIT compilation:**
- Use `@eqx.filter_jit` for methods with Equinox modules
- Use `@jax.jit` for pure JAX functions
- Be aware of tracer restrictions (no Python control flow)

**Vectorization:**
- Use `eqx.filter_vmap` for vmapping over Equinox modules
- Use `jax.vmap` for pure JAX functions

**IMPORTANT: Prefer Equinox transformations:**
Always use Equinox transformations when working with Equinox modules for safety and consistency:
- `eqx.filter_jit` instead of `jax.jit` (handles PyTree filtering automatically)
- `eqx.filter_vmap` instead of `jax.vmap` (handles PyTree filtering automatically)
- `eqx.filter_grad` instead of `jax.grad` (when computing gradients of modules)
- `eqx.filter_value_and_grad` instead of `jax.value_and_grad` (when computing value and gradient)

Only use raw JAX transformations for pure functions that don't involve Equinox modules.

### 2. Physics Notation

Standard physics/ML notation is allowed and encouraged:

```python
# Allowed variable names (override PEP8)
J: jnp.ndarray  # Coupling matrix
h: jnp.ndarray  # External fields
X: jnp.ndarray  # Data matrix (n_samples, n_spins)
C: jnp.ndarray  # Covariance matrix
m: jnp.ndarray  # Magnetizations (means)
```

These are conventional in statistical physics and should NOT be changed to lowercase.

### 3. Type Annotations

All public functions must have complete type hints:

```python
def fit_mean_field(
    X: jnp.ndarray,
    *,
    l2_regularization: float = 1e-8,
    validate: bool = True,
) -> IsingModel:
    """Fit Ising model using Mean Field approximation."""
    ...
```

Use `jnp.ndarray` for JAX arrays, not `np.ndarray`.

### 4. Testing Standards

**Test structure:**
```python
class TestFeatureName:
    """Tests for feature X."""

    @pytest.fixture
    def sample_data(self):
        """Generate test data."""
        return data

    def test_basic_functionality(self, sample_data):
        """Test normal operation."""
        ...

    def test_edge_cases(self):
        """Test boundary conditions."""
        ...

    def test_error_handling(self):
        """Test error cases."""
        with pytest.raises(ValueError):
            ...
```

**Numerical testing:**
```python
# Use appropriate tolerances
assert jnp.allclose(result, expected, atol=1e-6, rtol=1e-5)

# For energies and probabilities, relative errors are important
assert jnp.abs((result - expected) / expected) < 0.01
```

### 5. Documentation Requirements

**Docstring format** (Google style):

```python
def function_name(
    X: jnp.ndarray,
    param: float = 1.0,
    *,
    key: jnp.ndarray,
) -> IsingModel:
    """One-line summary.

    Longer description with implementation details,
    algorithmic notes, and usage guidance.

    Args:
        X (jnp.ndarray): Data matrix of shape (n_samples, n_spins) with values in {-1, +1}.
        param (float, optional): Parameter description. Default is 1.0.
        key (jnp.ndarray): JAX random key (keyword-only argument).

    Returns:
        IsingModel: Fitted Ising model.

    Examples:
        >>> import jax
        >>> key = jax.random.PRNGKey(0)
        >>> result = function_name(data, key=key)

    Notes:
        Implementation details, complexity analysis, or theoretical background.

    References:
        .. [1] Author et al. (Year) - Paper title
    """
```

## Common Tasks for Agents

### Adding a New Inference Method

1. **Implementation** (`src/jax_spin/inference/analytic.py` or `gradient.py`):
   - Follow signature pattern: `def fit_method(X: jnp.ndarray, ...) -> IsingModel:`
   - Add comprehensive docstring with algorithm description
   - Handle edge cases (empty data, numerical instability)
   - Use JAX-compatible code (no NumPy imports)

2. **Export** (`src/jax_spin/inference/__init__.py`):
   ```python
   from jax_spin.inference.analytic import fit_new_method

   __all__ = [
       ...
       "fit_new_method",
   ]
   ```

3. **Tests** (`tests/test_inference_*.py`):
   - Add `TestNewMethod` class
   - Test basic functionality
   - Test convergence properties
   - Test edge cases and errors
   - Compare with known results when possible

4. **Documentation** (`docs/api/inference_*.md`):
   - Add API reference
   - Include usage examples
   - Link to theoretical background

### Adding a New Sampler

Similar pattern to inference methods, in `src/jax_spin/sampling/`.

Key considerations:
- Provide both `*_chain()` (single trajectory) and `sample_ensemble()` (multiple samples)
- Include burn-in and thinning options
- Test that samples match expected statistics
- Compare with other samplers on known models

### Fixing Bugs

1. **Reproduce**: Write a minimal test that fails
2. **Fix**: Update the code
3. **Verify**: Ensure the test passes
4. **Regression test**: Add the test to the suite

### Refactoring

When refactoring:
- Run full test suite before and after
- Update docstrings if signatures change
- Check for impacts on public API
- Update examples if needed

## Tooling

### Package Management: uv

```bash
# Install dependencies
uv sync

# Add dependency
uv add jax>=0.4.20

# Add dev dependency
uv add --dev pytest-benchmark

# Run commands in venv
uv run pytest
uv run ruff check src/
```

### Linting and Formatting: ruff

```bash
# Check and auto-fix
uv run ruff check --fix src/ tests/

# Format
uv run ruff format src/ tests/
```

Ruff configuration in `pyproject.toml`:
- Line length: 100
- Ignores: E501 (line length), N803/N806 (physics notation)

### Testing: pytest

```bash
# Run all tests
uv run pytest

# Run with coverage
uv run pytest --cov=jax_spin

# Run specific test
uv run pytest tests/test_models.py::TestIsingModel::test_energy
```

### Type Checking: mypy

```bash
uv run mypy src/
```

Configuration in `pyproject.toml` enforces strict type checking.

## Debugging Tips

### JAX Tracer Errors

If you see "Abstract tracer value encountered":
- Don't use Python control flow inside JIT
- Use `jax.lax.cond`, `jax.lax.select`, or `jax.lax.switch` instead of `if/else`
- Use `jax.lax.scan` or `jax.lax.fori_loop` instead of `for` loops

### Numerical Issues

- Add small regularization (1e-8) to matrix inversions
- Clip probabilities/magnetizations away from 0 and 1
- Use log-sum-exp tricks for numerical stability
- Check for NaN/Inf with `jnp.isnan()`, `jnp.isinf()`

### Performance

- Profile with `jax.profiler`
- Check if JIT is actually compiling (look for recompilations)
- Use `jax.block_until_ready()` for accurate timing
- Consider batching operations with `vmap`

## Project Roadmap

Current version: **v0.1.0** (Ising models only)

Future versions:
- **v0.2.0**: Potts models (discrete states beyond {-1, +1})
- **v0.3.0**: Higher-order interactions (beyond pairwise)
- **v0.4.0**: Custom node potentials

When adding features, consider extensibility to these future versions.

## Testing Philosophy

Tests should be:

1. **Fast**: Most tests should complete in <1 second
2. **Deterministic**: Use fixed random seeds
3. **Meaningful**: Test actual behavior, not implementation details
4. **Documented**: Clear docstrings explaining what is tested

Acceptable test patterns:
- Smoke tests (does it run?)
- Known results (does it match analytical solutions?)
- Property tests (does it satisfy constraints?)
- Comparison tests (do different methods agree?)
- Regression tests (does the bug stay fixed?)

## Questions?

For implementation questions:
1. Check existing code for similar patterns
2. Review dev-docs/ for context
3. Look at tests for usage examples
4. Consult JAX documentation for JAX-specific issues

## Summary Checklist

When implementing features:

- [ ] Write type hints for all public functions
- [ ] Add Google-style docstrings with examples
- [ ] Use JAX-compatible functional code
- [ ] Use Equinox transformations (eqx.filter_jit, eqx.filter_vmap, etc.) for modules
- [ ] Handle edge cases and validate inputs
- [ ] Write comprehensive tests (>80% coverage target)
- [ ] Run `ruff check` and `ruff format`
- [ ] Run `mypy` for type checking
- [ ] Verify all tests pass
- [ ] Update documentation if needed
- [ ] Add examples for user-facing features

Good luck and happy coding!
