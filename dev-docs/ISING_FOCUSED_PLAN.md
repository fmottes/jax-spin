# Focused Implementation Plan: Classic Ising Models

## Library Name Options (Descriptive & Clear)

Ranked by clarity and descriptiveness:

### Top Recommendations

1. **`jax-spin`** ⭐
   - Clear, simple, follows JAX ecosystem conventions
   - Package: `jax-spin`, import: `import jax_spin` or `import spin_jax`
   - Similar to: `jax-md`, `jax-cfd`, `jax-cosmo`

2. **`spin-systems`**
   - Very descriptive of domain
   - Package: `spin-systems`, import: `import spin_systems`
   - Clear what the library does

3. **`inverse-ising`**
   - Extremely clear about purpose
   - Package: `inverse-ising`, import: `import inverse_ising`
   - No ambiguity

4. **`spin-inference`**
   - Describes both domain and purpose
   - Package: `spin-inference`, import: `import spin_inference`
   - Balanced clarity

### Alternative Options

5. `jax-ising` - Clear but limited to Ising (future Potts support?)
6. `statistical-spin` - Academic/formal
7. `spin-models-jax` - Very explicit but verbose

**Recommendation**: **`jax-spin`** or **`inverse-ising`**

For this plan, I'll use **`jax-spin`** as placeholder. Easy to change later.

---

## Scope: Classic Ising Models Only (v0.1.0)

Focus on getting **one model type done right** before extending.

### What's Included
- ✅ Standard pairwise Ising model: $H = -\sum_{ij} J_{ij} s_i s_j - \sum_i h_i s_i$
- ✅ All 6 analytic inference methods
- ✅ All gradient-based inference methods (MCMC, SNIS, PL)
- ✅ Gibbs and Metropolis samplers
- ✅ Gauge fixing for Ising models
- ✅ Statistics with RMT denoising
- ✅ Comprehensive tests and documentation

### What's Deferred (v0.2.0+)
- ⏸️ Potts models
- ⏸️ Higher-order interactions
- ⏸️ Custom potentials
- ⏸️ Cluster algorithms (Wolff, SW)
- ⏸️ HMC sampling
- ⏸️ Kinetic/time-dependent models

---

## Package Structure (Simplified)

```
jax-spin/
├── pyproject.toml
├── README.md
├── LICENSE
├── .gitignore
├── docs/
│   ├── mkdocs.yml
│   ├── index.md
│   ├── installation.md
│   ├── quickstart.md
│   ├── api/
│   │   ├── models.md
│   │   ├── inference.md
│   │   └── sampling.md
│   └── tutorials/
│       ├── analytic_inference.ipynb
│       ├── mcmc_inference.ipynb
│       └── method_comparison.ipynb
├── src/
│   └── jax_spin/              # or spin_inference/, inverse_ising/, etc.
│       ├── __init__.py
│       ├── models.py          # IsingModel only for now
│       ├── inference/
│       │   ├── __init__.py
│       │   ├── analytic.py    # MF, TAP, Bethe, IP, SM
│       │   ├── gradient.py    # MCMC-MLE, SNIS variants
│       │   └── pseudolikelihood.py
│       ├── sampling/
│       │   ├── __init__.py
│       │   ├── gibbs.py
│       │   └── metropolis.py
│       ├── stats.py           # DataStatistics, denoising
│       ├── gauge.py           # Gauge transformations
│       ├── utils.py           # Validation, helpers
│       └── types.py           # Type definitions
├── tests/
│   ├── test_models.py
│   ├── test_inference_analytic.py
│   ├── test_inference_gradient.py
│   ├── test_sampling.py
│   ├── test_stats.py
│   └── test_gauge.py
└── examples/
    ├── basic_usage.ipynb
    ├── analytic_methods.ipynb
    ├── mcmc_inference.ipynb
    └── real_data_example.ipynb
```

---

## Implementation Phases

### Phase 1: Package Setup (Days 1-2)

#### Deliverables
- [ ] Repository structure
- [ ] `pyproject.toml` with dependencies
- [ ] Ruff configuration
- [ ] MkDocs setup
- [ ] GitHub repo + CI/CD skeleton

#### Tasks

**1.1 Create Package Structure**
```bash
mkdir -p jax-spin/src/jax_spin/{inference,sampling}
mkdir -p jax-spin/{tests,docs,examples}
touch jax-spin/pyproject.toml
touch jax-spin/README.md
```

**1.2 Configure `pyproject.toml`**
```toml
[project]
name = "jax-spin"
version = "0.1.0"
description = "JAX-accelerated inference for Ising spin models"
readme = "README.md"
requires-python = ">=3.10"
license = {text = "MIT"}
authors = [
    {name = "Your Name", email = "your.email@example.com"}
]
keywords = ["jax", "ising", "spin-models", "statistical-physics", "inference"]
classifiers = [
    "Development Status :: 3 - Alpha",
    "Intended Audience :: Science/Research",
    "License :: OSI Approved :: MIT License",
    "Programming Language :: Python :: 3.10",
    "Programming Language :: Python :: 3.11",
    "Topic :: Scientific/Engineering :: Physics",
]

dependencies = [
    "jax>=0.4.20",
    "jaxlib>=0.4.20",
    "equinox>=0.11.0",
    "optax>=0.1.7",
    "numpy>=1.24.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=7.0",
    "pytest-cov>=4.0",
    "ruff>=0.1.0",
    "mypy>=1.0",
]
docs = [
    "mkdocs>=1.5.0",
    "mkdocs-material>=9.0",
    "mkdocstrings[python]>=0.24",
    "mkdocs-jupyter>=0.24",
]
viz = [
    "matplotlib>=3.7.0",
    "networkx>=3.0",
]

[project.urls]
Homepage = "https://github.com/yourusername/jax-spin"
Documentation = "https://jax-spin.readthedocs.io"
Repository = "https://github.com/yourusername/jax-spin"
Issues = "https://github.com/yourusername/jax-spin/issues"

[build-system]
requires = ["setuptools>=61.0", "wheel"]
build-backend = "setuptools.build_meta"

[tool.setuptools.packages.find]
where = ["src"]

[tool.ruff]
line-length = 100
target-version = "py310"
src = ["src"]

[tool.ruff.lint]
select = [
    "E",   # pycodestyle errors
    "W",   # pycodestyle warnings
    "F",   # pyflakes
    "I",   # isort
    "N",   # pep8-naming
    "UP",  # pyupgrade
    "B",   # flake8-bugbear
    "C4",  # flake8-comprehensions
    "SIM", # flake8-simplify
]
ignore = ["E501"]

[tool.ruff.format]
quote-style = "double"
indent-style = "space"

[tool.pytest.ini_options]
testpaths = ["tests"]
python_files = ["test_*.py"]
python_classes = ["Test*"]
python_functions = ["test_*"]
addopts = "--cov=jax_spin --cov-report=html --cov-report=term"

[tool.mypy]
python_version = "3.10"
warn_return_any = true
warn_unused_configs = true
disallow_untyped_defs = true
```

**1.3 Configure Ruff**
```toml
# Already in pyproject.toml above
```

**1.4 Set up MkDocs**
```yaml
# docs/mkdocs.yml
site_name: JAX-Spin Documentation
site_description: JAX-accelerated inference for Ising spin models
site_url: https://jax-spin.readthedocs.io

theme:
  name: material
  palette:
    primary: indigo
    accent: blue
  features:
    - navigation.tabs
    - navigation.sections
    - toc.integrate
    - search.suggest

plugins:
  - search
  - mkdocstrings:
      handlers:
        python:
          options:
            show_source: true
            docstring_style: numpy
  - mkdocs-jupyter:
      include_source: true

markdown_extensions:
  - pymdownx.highlight
  - pymdownx.superfences
  - pymdownx.arithmatex:
      generic: true
  - admonition
  - toc:
      permalink: true

nav:
  - Home: index.md
  - Installation: installation.md
  - Quick Start: quickstart.md
  - API Reference:
      - Models: api/models.md
      - Inference: api/inference.md
      - Sampling: api/sampling.md
  - Tutorials:
      - Analytic Methods: tutorials/analytic_inference.ipynb
      - MCMC Inference: tutorials/mcmc_inference.ipynb
      - Method Comparison: tutorials/method_comparison.ipynb

extra_javascript:
  - https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js
```

---

### Phase 2: Core Model (Days 3-4)

#### Deliverables
- [ ] `Model` base class (ABC)
- [ ] `IsingModel` implementation
- [ ] Gauge transformations
- [ ] Unit tests

#### Implementation

**2.1 Base Model Class** (`src/jax_spin/models.py`)

```python
"""Spin model implementations."""

from abc import ABC, abstractmethod
from typing import Any

import equinox as eqx
import jax.numpy as jnp


class Model(eqx.Module, ABC):
    """Abstract base class for spin models."""

    @abstractmethod
    def energy(self, state: jnp.ndarray) -> float:
        """Compute the energy (Hamiltonian) of a state.

        Parameters
        ----------
        state : jnp.ndarray
            Spin configuration.

        Returns
        -------
        float
            Energy of the state.
        """
        pass

    @abstractmethod
    def local_field(self, state: jnp.ndarray, idx: int) -> float:
        """Compute the local field at a spin site.

        Parameters
        ----------
        state : jnp.ndarray
            Spin configuration.
        idx : int
            Index of the spin site.

        Returns
        -------
        float
            Local field at site idx.
        """
        pass

    @property
    @abstractmethod
    def n_spins(self) -> int:
        """Number of spins in the model."""
        pass


class IsingModel(Model):
    """Standard Ising model with pairwise interactions.

    The Hamiltonian is:
        H = -0.5 * ∑ᵢⱼ Jᵢⱼ sᵢ sⱼ - ∑ᵢ hᵢ sᵢ

    where sᵢ ∈ {-1, +1}.

    Parameters
    ----------
    J : jnp.ndarray
        Coupling matrix of shape (n_spins, n_spins).
        Should be symmetric with zero diagonal for physical models.
    h : jnp.ndarray
        External field vector of shape (n_spins,).

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from jax_spin.models import IsingModel
    >>> J = jnp.array([[0.0, -1.0], [-1.0, 0.0]])
    >>> h = jnp.array([0.5, -0.5])
    >>> model = IsingModel(J=J, h=h)
    >>> state = jnp.array([1, -1])
    >>> model.energy(state)
    -2.0
    """

    J: jnp.ndarray
    h: jnp.ndarray

    def __init__(self, J: jnp.ndarray, h: jnp.ndarray):
        """Initialize Ising model.

        Parameters
        ----------
        J : jnp.ndarray
            Coupling matrix (n_spins, n_spins).
        h : jnp.ndarray
            External fields (n_spins,).
        """
        self.J = J
        self.h = h

    @property
    def n_spins(self) -> int:
        """Number of spins."""
        return self.h.shape[0]

    def energy(self, state: jnp.ndarray) -> float:
        """Compute energy of a state.

        Parameters
        ----------
        state : jnp.ndarray
            Spin configuration of shape (n_spins,) with values in {-1, +1}.

        Returns
        -------
        float
            Energy H(state).
        """
        interact = jnp.einsum("ij,i,j->", self.J, state, state)
        field = jnp.dot(self.h, state)
        return -0.5 * interact - field

    def local_field(self, state: jnp.ndarray, idx: int) -> float:
        """Compute local field at spin idx.

        The local field is: hᵢ + ∑ⱼ Jᵢⱼ sⱼ

        Parameters
        ----------
        state : jnp.ndarray
            Spin configuration.
        idx : int
            Spin index.

        Returns
        -------
        float
            Local field at site idx.
        """
        return self.h[idx] + jnp.dot(self.J[idx], state)

    def neg_log_pseudolikelihood(self, state: jnp.ndarray) -> float:
        """Compute negative log-pseudolikelihood for a state.

        The pseudolikelihood is: PL = ∏ᵢ P(sᵢ | s₋ᵢ)

        Parameters
        ----------
        state : jnp.ndarray
            Spin configuration.

        Returns
        -------
        float
            Negative log-pseudolikelihood.
        """
        # Local fields (assumes J has zero diagonal)
        local_fields = state @ self.J + self.h
        log_cond_prob = jax.nn.log_sigmoid(2 * state * local_fields)
        return -jnp.sum(log_cond_prob)

    def gauge_transform(self, gauge: str) -> "IsingModel":
        """Apply gauge transformation to model parameters.

        Parameters
        ----------
        gauge : str
            Type of gauge transformation:
            - "symmetric": Enforce Jᵢⱼ = Jⱼᵢ
            - "diagonal_zero": Set Jᵢᵢ = 0
            - "row_normalize": Normalize each row to unit norm
            - "standard": Apply symmetric + diagonal_zero

        Returns
        -------
        IsingModel
            Transformed model.

        Raises
        ------
        ValueError
            If gauge type is unknown.
        """
        if gauge == "symmetric":
            J_new = (self.J + self.J.T) / 2
            return IsingModel(J=J_new, h=self.h)

        elif gauge == "diagonal_zero":
            J_new = self.J.at[jnp.diag_indices_from(self.J)].set(0)
            return IsingModel(J=J_new, h=self.h)

        elif gauge == "row_normalize":
            norms = jnp.linalg.norm(self.J, axis=1, keepdims=True)
            J_new = self.J / (norms + 1e-10)
            return IsingModel(J=J_new, h=self.h)

        elif gauge == "standard":
            # Apply symmetric + diagonal zero
            J_new = (self.J + self.J.T) / 2
            J_new = J_new.at[jnp.diag_indices_from(J_new)].set(0)
            return IsingModel(J=J_new, h=self.h)

        else:
            raise ValueError(f"Unknown gauge type: {gauge}")

    def to_dict(self) -> dict[str, Any]:
        """Serialize model to dictionary.

        Returns
        -------
        dict
            Model parameters.
        """
        return {"J": self.J, "h": self.h}

    @classmethod
    def from_dict(cls, params: dict[str, Any]) -> "IsingModel":
        """Load model from dictionary.

        Parameters
        ----------
        params : dict
            Model parameters.

        Returns
        -------
        IsingModel
            Reconstructed model.
        """
        return cls(J=params["J"], h=params["h"])
```

**2.2 Tests** (`tests/test_models.py`)

```python
import jax
import jax.numpy as jnp
import pytest

from jax_spin.models import IsingModel


@pytest.fixture
def simple_model():
    """Simple 2-spin Ising model."""
    J = jnp.array([[0.0, -1.0], [-1.0, 0.0]])
    h = jnp.array([0.5, -0.5])
    return IsingModel(J=J, h=h)


def test_model_creation(simple_model):
    """Test model instantiation."""
    assert isinstance(simple_model, IsingModel)
    assert simple_model.n_spins == 2
    assert simple_model.J.shape == (2, 2)
    assert simple_model.h.shape == (2,)


def test_energy_computation(simple_model):
    """Test energy calculation."""
    state = jnp.array([1, -1])
    # H = -0.5 * (J[0,1]*1*(-1) + J[1,0]*(-1)*1) - (h[0]*1 + h[1]*(-1))
    # H = -0.5 * ((-1) + (-1)) - (0.5 - 0.5)
    # H = -0.5 * (-2) = 1.0 - 0 = 1.0
    # Wait, let me recalculate
    # interact = J[0,1]*s[0]*s[1] + J[1,0]*s[1]*s[0] = -1*1*(-1) + (-1)*(-1)*1 = 1 + 1 = 2
    # No wait, einsum sums over all i,j
    # interact = sum_ij J[i,j] * s[i] * s[j]
    # = J[0,0]*1*1 + J[0,1]*1*(-1) + J[1,0]*(-1)*1 + J[1,1]*(-1)*(-1)
    # = 0 + (-1) + (-1) + 0 = -2
    # field = h[0]*1 + h[1]*(-1) = 0.5 - 0.5 = 0
    # E = -0.5 * (-2) - 0 = 1.0
    expected_energy = 1.0
    assert jnp.isclose(simple_model.energy(state), expected_energy)


def test_local_field(simple_model):
    """Test local field computation."""
    state = jnp.array([1, -1])
    # local_field[0] = h[0] + J[0,1]*state[1] = 0.5 + (-1)*(-1) = 1.5
    assert jnp.isclose(simple_model.local_field(state, 0), 1.5)
    # local_field[1] = h[1] + J[1,0]*state[0] = -0.5 + (-1)*1 = -1.5
    assert jnp.isclose(simple_model.local_field(state, 1), -1.5)


def test_gauge_symmetric():
    """Test symmetric gauge transformation."""
    J = jnp.array([[0.0, 1.0], [2.0, 0.0]])
    h = jnp.array([0.0, 0.0])
    model = IsingModel(J=J, h=h)

    model_sym = model.gauge_transform("symmetric")
    expected_J = jnp.array([[0.0, 1.5], [1.5, 0.0]])
    assert jnp.allclose(model_sym.J, expected_J)


def test_gauge_diagonal_zero():
    """Test diagonal zero gauge."""
    J = jnp.array([[1.0, 2.0], [3.0, 4.0]])
    h = jnp.array([0.0, 0.0])
    model = IsingModel(J=J, h=h)

    model_dz = model.gauge_transform("diagonal_zero")
    assert jnp.allclose(jnp.diag(model_dz.J), 0.0)


def test_gauge_standard():
    """Test standard gauge (symmetric + diagonal zero)."""
    J = jnp.array([[1.0, 2.0], [3.0, 4.0]])
    h = jnp.array([0.0, 0.0])
    model = IsingModel(J=J, h=h)

    model_std = model.gauge_transform("standard")
    # Should be symmetric
    assert jnp.allclose(model_std.J, model_std.J.T)
    # Should have zero diagonal
    assert jnp.allclose(jnp.diag(model_std.J), 0.0)


def test_serialization(simple_model):
    """Test model serialization and deserialization."""
    params = simple_model.to_dict()
    model_reloaded = IsingModel.from_dict(params)

    assert jnp.allclose(model_reloaded.J, simple_model.J)
    assert jnp.allclose(model_reloaded.h, simple_model.h)


def test_jit_compatibility(simple_model):
    """Test that model methods are JIT-compatible."""

    @jax.jit
    def compute_energy(model, state):
        return model.energy(state)

    state = jnp.array([1, -1])
    energy = compute_energy(simple_model, state)
    assert isinstance(energy, jax.Array)
```

---

### Phase 3: Statistics Module (Day 5)

Consolidate statistics computation with denoising.

**File**: `src/jax_spin/stats.py`

```python
"""Statistical utilities for spin data."""

import equinox as eqx
import jax.numpy as jnp


def compute_second_moments(X: jnp.ndarray) -> jnp.ndarray:
    """Compute second moments matrix from data.

    Parameters
    ----------
    X : jnp.ndarray
        Data matrix of shape (n_samples, n_spins).

    Returns
    -------
    jnp.ndarray
        Second moments matrix (n_spins, n_spins).
    """
    return X.T @ X / X.shape[0]


class DataStatistics(eqx.Module):
    """Compute and store statistics from spin data.

    Parameters
    ----------
    X : jnp.ndarray
        Spin configuration data of shape (n_samples, n_spins).
        Values should be in {-1, +1}.

    Attributes
    ----------
    means : jnp.ndarray
        Mean magnetization per spin (n_spins,).
    covs : jnp.ndarray
        Covariance matrix (n_spins, n_spins).
    second_moments : jnp.ndarray
        Second moment matrix <sᵢ sⱼ> (n_spins, n_spins).
    n_samples : int
        Number of samples.
    n_spins : int
        Number of spins.
    """

    means: jnp.ndarray
    covs: jnp.ndarray
    second_moments: jnp.ndarray
    n_samples: int
    n_spins: int

    def __init__(self, X: jnp.ndarray):
        """Initialize from data.

        Parameters
        ----------
        X : jnp.ndarray
            Data matrix (n_samples, n_spins) with values in {-1, +1}.
        """
        self.means = X.mean(axis=0)
        self.covs = jnp.cov(X.T)
        self.second_moments = compute_second_moments(X)
        self.n_samples = X.shape[0]
        self.n_spins = X.shape[1]

    def denoise_covariance(
        self, method: str = "marchenko_pastur", verbose: bool = False
    ) -> jnp.ndarray:
        """Denoise covariance matrix using RMT.

        Uses the Marchenko-Pastur distribution to filter eigenvalues.

        Parameters
        ----------
        method : str
            Denoising method. Currently only "marchenko_pastur" supported.
        verbose : bool
            Print denoising statistics.

        Returns
        -------
        jnp.ndarray
            Denoised covariance matrix.
        """
        if method != "marchenko_pastur":
            raise ValueError(f"Unknown denoising method: {method}")

        eps = jnp.finfo(jnp.float32).eps

        # Convert to correlation matrix
        variances = jnp.diag(self.covs)
        std_devs = jnp.sqrt(jnp.where(variances > eps, variances, 1.0))
        outer_std = jnp.outer(std_devs, std_devs)
        corr_matrix = jnp.where(
            outer_std > eps, self.covs / outer_std, jnp.eye(self.n_spins)
        )

        # Marchenko-Pastur filtering
        T, N = self.n_spins, self.n_samples
        q = T / N

        e_vals, e_vecs = jnp.linalg.eigh(corr_matrix)

        lambda_min = (1 - jnp.sqrt(q)) ** 2 if q < 1 else 0
        lambda_max = (1 + jnp.sqrt(q)) ** 2

        is_signal = (e_vals < lambda_min) | (e_vals > lambda_max)
        e_vals_cleaned = e_vals * is_signal

        cleaned_corr_matrix = e_vecs @ jnp.diag(e_vals_cleaned) @ e_vecs.T

        # Convert back to covariance
        denoised_cov = cleaned_corr_matrix * outer_std

        if verbose:
            print("-" * 50)
            print("Marchenko-Pastur Denoising")
            print("-" * 50)
            print(f"Lower bound: {lambda_min:.5f}")
            print(f"Upper bound: {lambda_max:.5f}")
            print(f"Retained: {is_signal.sum()}/{T} eigenvalues")
            print("-" * 50)

        return denoised_cov
```

---

### Phase 4: Samplers (Days 6-7)

**4.1 Gibbs Sampler** (`src/jax_spin/sampling/gibbs.py`)

Merge both implementations, keep best features.

```python
"""Gibbs sampling for Ising models."""

from typing import Dict

import equinox as eqx
import jax
import jax.numpy as jnp

from jax_spin.models import IsingModel


@eqx.filter_jit
def gibbs_chain(
    model: IsingModel,
    n_steps: int = 1000,
    initial_state: jnp.ndarray | None = None,
    *,
    key: jnp.ndarray,
    clamp_spins: Dict[int, int] | None = None,
    return_trajectory: bool = False,
) -> jnp.ndarray | tuple[jnp.ndarray, jnp.ndarray]:
    """Run Gibbs sampling chain.

    Performs n_steps of Glauber dynamics (sequential single-spin flips).

    Parameters
    ----------
    model : IsingModel
        The Ising model to sample from.
    n_steps : int
        Number of Gibbs steps.
    initial_state : jnp.ndarray, optional
        Initial configuration. If None, random initialization.
    key : jnp.ndarray
        JAX random key (required).
    clamp_spins : Dict[int, int], optional
        Dictionary mapping spin indices to clamped values {idx: ±1}.
    return_trajectory : bool
        If True, return full trajectory. If False, return final state.

    Returns
    -------
    jnp.ndarray or tuple
        If return_trajectory=False: final state (n_spins,)
        If return_trajectory=True: (final_state, trajectory) where
            trajectory has shape (n_steps, n_spins)
    """
    if initial_state is None:
        key, subkey = jax.random.split(key)
        initial_state = 2 * jax.random.bernoulli(subkey, p=0.5, shape=(model.n_spins,)) - 1

    def cond_prob_plus_one(state: jnp.ndarray, i: int) -> float:
        """P(s_i = +1 | s_{-i})."""
        h_loc = model.local_field(state, i)
        return jax.nn.sigmoid(2 * h_loc)

    def step(state, args):
        spin_idx, u_flip = args

        p_plus = cond_prob_plus_one(state, spin_idx)
        new_spin = jax.lax.select(u_flip < p_plus, 1, -1)
        state = state.at[spin_idx].set(new_spin)

        return state, state

    # Pre-generate random choices
    key_idx, key_uniform = jax.random.split(key)

    if clamp_spins:
        all_spins = jnp.arange(model.n_spins)
        clamped_indices = jnp.array(list(clamp_spins.keys()))
        unclamped_spins = jnp.setdiff1d(all_spins, clamped_indices)
        spin_idxs = jax.random.choice(key_idx, unclamped_spins, shape=(n_steps,), replace=True)
    else:
        spin_idxs = jax.random.choice(key_idx, model.n_spins, shape=(n_steps,), replace=True)

    u_random = jax.random.uniform(key_uniform, shape=(n_steps,))

    final_state, trajectory = jax.lax.scan(step, initial_state, (spin_idxs, u_random))

    if return_trajectory:
        return final_state, trajectory
    else:
        return final_state


@eqx.filter_jit
def sample_ensemble(
    model: IsingModel,
    n_samples: int,
    burn_in: int = 1000,
    thinning: int = 10,
    initial_state: jnp.ndarray | None = None,
    *,
    key: jnp.ndarray,
    clamp_spins: Dict[int, int] | None = None,
) -> jnp.ndarray:
    """Sample an ensemble of states using Gibbs sampling.

    Parameters
    ----------
    model : IsingModel
        Model to sample from.
    n_samples : int
        Number of independent samples.
    burn_in : int
        Number of burn-in steps.
    thinning : int
        Number of steps between samples.
    initial_state : jnp.ndarray, optional
        Initial state.
    key : jnp.ndarray
        JAX random key.
    clamp_spins : Dict[int, int], optional
        Clamped spins.

    Returns
    -------
    jnp.ndarray
        Samples of shape (n_samples, n_spins).
    """
    if initial_state is None:
        key, subkey = jax.random.split(key)
        initial_state = 2 * jax.random.bernoulli(subkey, p=0.5, shape=(model.n_spins,)) - 1

    if clamp_spins:
        for idx, val in clamp_spins.items():
            initial_state = initial_state.at[idx].set(val)

    # Burn-in
    key, key_burn = jax.random.split(key)
    initial_state = gibbs_chain(
        model, n_steps=burn_in, initial_state=initial_state, key=key_burn, clamp_spins=clamp_spins
    )

    # Sample with thinning
    def sample_one(key):
        return gibbs_chain(
            model, n_steps=thinning, initial_state=initial_state, key=key, clamp_spins=clamp_spins
        )

    keys = jax.random.split(key, n_samples)
    samples = eqx.filter_vmap(sample_one)(keys)

    return samples
```

**4.2 Metropolis Sampler** (`src/jax_spin/sampling/metropolis.py`)

```python
"""Metropolis-Hastings sampling."""

import equinox as eqx
import jax
import jax.numpy as jnp

from jax_spin.models import IsingModel


@eqx.filter_jit
def metropolis_chain(
    model: IsingModel,
    n_steps: int = 1000,
    initial_state: jnp.ndarray | None = None,
    temperature: float = 1.0,
    *,
    key: jnp.ndarray,
    return_trajectory: bool = False,
) -> jnp.ndarray | tuple[jnp.ndarray, jnp.ndarray]:
    """Run Metropolis-Hastings sampling.

    Parameters
    ----------
    model : IsingModel
        Model to sample from.
    n_steps : int
        Number of MH steps.
    initial_state : jnp.ndarray, optional
        Initial configuration.
    temperature : float
        Temperature (beta = 1/T).
    key : jnp.ndarray
        JAX random key.
    return_trajectory : bool
        Whether to return full trajectory.

    Returns
    -------
    jnp.ndarray or tuple
        Final state or (final_state, trajectory).
    """
    if initial_state is None:
        key, subkey = jax.random.split(key)
        initial_state = 2 * jax.random.bernoulli(subkey, p=0.5, shape=(model.n_spins,)) - 1

    beta = 1.0 / temperature
    current_energy = model.energy(initial_state)

    def step(carry, args):
        state, energy = carry
        spin_idx, u_accept = args

        # Propose flip
        proposed_state = state.at[spin_idx].set(-state[spin_idx])
        proposed_energy = model.energy(proposed_state)

        # Metropolis acceptance
        delta_E = proposed_energy - energy
        accept_prob = jnp.minimum(1.0, jnp.exp(-beta * delta_E))

        accepted = u_accept < accept_prob
        new_state = jax.lax.select(accepted, proposed_state, state)
        new_energy = jax.lax.select(accepted, proposed_energy, energy)

        return (new_state, new_energy), new_state

    # Pre-generate random choices
    key_idx, key_accept = jax.random.split(key)
    spin_idxs = jax.random.choice(key_idx, model.n_spins, shape=(n_steps,), replace=True)
    u_accepts = jax.random.uniform(key_accept, shape=(n_steps,))

    (final_state, _), trajectory = jax.lax.scan(
        step, (initial_state, current_energy), (spin_idxs, u_accepts)
    )

    if return_trajectory:
        return final_state, trajectory
    else:
        return final_state
```

---

### Phase 5: Analytic Inference (Days 8-10)

Port all 6 methods from `fm_jax_v1/analytic.py`.

**File**: `src/jax_spin/inference/analytic.py`

(Code is 300+ lines, same as existing but with updated class names and docstrings)

---

### Phase 6: Gradient-Based Inference (Days 11-14)

Port MCMC-MLE, SNIS, PL methods from `fm_jax_v1/inference.py`.

**Files**:
- `src/jax_spin/inference/gradient.py`
- `src/jax_spin/inference/pseudolikelihood.py`

---

### Phase 7: Testing & Documentation (Days 15-18)

- Comprehensive unit tests
- Integration tests
- Docstrings for all public functions
- MkDocs tutorials
- Example notebooks

---

## Success Criteria (v0.1.0)

- [ ] All 6 analytic methods working
- [ ] All gradient methods working
- [ ] Gibbs + Metropolis samplers
- [ ] Test coverage >80%
- [ ] Full type hints
- [ ] Complete API documentation
- [ ] 3+ tutorial notebooks
- [ ] Installable via pip
- [ ] CI/CD passing

---

## Timeline

| Days | Phase | Deliverable |
|------|-------|-------------|
| 1-2 | Setup | Package structure, configs |
| 3-4 | Models | IsingModel + tests |
| 5 | Stats | DataStatistics + denoising |
| 6-7 | Sampling | Gibbs + Metropolis |
| 8-10 | Analytic | All 6 methods |
| 11-14 | Gradient | MCMC, SNIS, PL |
| 15-18 | Polish | Tests, docs, examples |

**Total: ~3-4 weeks** for production-ready Ising library.

Then extend to Potts/higher-order in v0.2.0+.
