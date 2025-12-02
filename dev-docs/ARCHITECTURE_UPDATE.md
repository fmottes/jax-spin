# Architecture Update: Broader Scope & Key Features

## Updated Requirements (2025-11-26)

Based on feedback, the library needs significant scope expansion beyond just Ising models.

---

## 1. Library Name Change

**Old**: `jaxising` (too narrow)
**New**: **`spinax`** or **`jax-spin`**

**Reasoning**:
- The library should support Ising, Potts, higher-order interactions, and custom spin models
- Name should reflect "spin systems" broadly, not just Ising
- "spinax" = spin + JAX (compact, memorable)
- Alternative: "jax-spin" (more explicit, follows JAX ecosystem naming)

**Recommendation**: **`spinax`** for brevity and brandability

---

## 2. Extended Model Hierarchy

### Current Limitation
The existing code only supports standard Ising models: $H = -\sum_{ij} J_{ij} s_i s_j - \sum_i h_i s_i$

### Required Support

#### A. **Potts Models**
```python
# q-state Potts model
H = -∑_{ij} J_{ij} δ(σ_i, σ_j) - ∑_i h_i σ_i
# where σ_i ∈ {1, 2, ..., q}
```

#### B. **Higher-Order Interactions**
```python
# p-spin interactions
H = -∑_{i1,...,ip} J_{i1...ip} s_{i1}...s_{ip}
# Example: 3-spin: H = -∑_{ijk} J_{ijk} s_i s_j s_k
```

#### C. **Custom Node Potentials** (User's Example)
```python
# Non-polynomial local potentials
H = -∑_i s_i V_i(h_i)
# where h_i = ∑_{j∈N(i)} J_{ij} s_j
# V_i can be arbitrary piecewise functions (M-segment knots)
```

#### D. **Generalized Models**
- Dense Associative Memories (Krotov-Hopfield style)
- Restricted Boltzmann Machines (visible/hidden structure)
- Kinetic Ising models (time-dependent)
- Constrained models (symmetries, conservation laws)

### Proposed Model Class Hierarchy

```python
from abc import ABC, abstractmethod
import equinox as eqx
import jax.numpy as jnp

class SpinModel(eqx.Module, ABC):
    """Abstract base class for all spin models."""

    @abstractmethod
    def energy(self, state: jnp.ndarray) -> float:
        """Compute total energy/Hamiltonian."""
        pass

    @abstractmethod
    def local_field(self, state: jnp.ndarray, idx: int) -> jnp.ndarray:
        """Compute local field at site idx.

        For single-component spins, returns float.
        For multi-component (Potts, vector spins), returns array.
        """
        pass

    @property
    @abstractmethod
    def n_spins(self) -> int:
        """Number of spin sites."""
        pass

    @property
    def state_space(self) -> str:
        """Type of state space: 'binary', 'discrete', 'continuous'."""
        return "binary"

    def gauge_transform(self, gauge: str = "row_normalize") -> "SpinModel":
        """Apply gauge transformation to parameters.

        Args:
            gauge: Type of gauge fixing
                - "row_normalize": Normalize coupling rows to unit norm
                - "zero_sum": Make rows sum to zero
                - "symmetric": Enforce J_ij = J_ji
                - "diagonal_zero": Set J_ii = 0
        """
        raise NotImplementedError("Subclasses should implement gauge fixing")


class IsingModel(SpinModel):
    """Standard Ising model with pairwise interactions."""

    J: jnp.ndarray  # Coupling matrix (n_spins, n_spins)
    h: jnp.ndarray  # External fields (n_spins,)

    def energy(self, state: jnp.ndarray) -> float:
        interact = jnp.einsum("ij,i,j->", self.J, state, state)
        field = jnp.dot(self.h, state)
        return -0.5 * interact - field

    def local_field(self, state: jnp.ndarray, idx: int) -> float:
        return self.h[idx] + jnp.dot(self.J[idx], state)

    def gauge_transform(self, gauge: str = "row_normalize") -> "IsingModel":
        """Apply gauge transformation."""
        if gauge == "row_normalize":
            norms = jnp.linalg.norm(self.J, axis=1, keepdims=True)
            J_new = self.J / (norms + 1e-10)
            return IsingModel(J=J_new, h=self.h)
        elif gauge == "symmetric":
            J_new = (self.J + self.J.T) / 2
            return IsingModel(J=J_new, h=self.h)
        elif gauge == "diagonal_zero":
            J_new = self.J.at[jnp.diag_indices_from(self.J)].set(0)
            return IsingModel(J=J_new, h=self.h)
        else:
            raise ValueError(f"Unknown gauge: {gauge}")

    @property
    def n_spins(self) -> int:
        return self.h.shape[0]


class PottsModel(SpinModel):
    """q-state Potts model."""

    J: jnp.ndarray  # Coupling matrix (n_spins, n_spins)
    h: jnp.ndarray  # External fields (n_spins, q_states)
    q_states: int   # Number of states per spin

    def energy(self, state: jnp.ndarray) -> float:
        # state[i] ∈ {0, 1, ..., q-1}
        # Convert to one-hot for efficient computation
        state_onehot = jax.nn.one_hot(state, self.q_states)

        # Interaction: sum over i<j of J_ij δ(σ_i, σ_j)
        interact = 0.0
        for i in range(self.n_spins):
            for j in range(i+1, self.n_spins):
                interact += self.J[i,j] * (state[i] == state[j])

        # External field
        field = jnp.sum(state_onehot * self.h)

        return -interact - field

    def local_field(self, state: jnp.ndarray, idx: int) -> jnp.ndarray:
        """Return field for each possible state value."""
        fields = jnp.zeros(self.q_states)
        for q in range(self.q_states):
            # Interaction contribution
            interact = jnp.sum(self.J[idx] * (state == q))
            fields = fields.at[q].set(interact + self.h[idx, q])
        return fields

    @property
    def n_spins(self) -> int:
        return self.h.shape[0]

    @property
    def state_space(self) -> str:
        return "discrete"


class HigherOrderIsingModel(SpinModel):
    """Ising model with p-way interactions."""

    J2: jnp.ndarray | None  # Pairwise (n, n)
    J3: jnp.ndarray | None  # 3-way (n, n, n) or sparse representation
    Jp: dict | None         # Higher-order interactions
    h: jnp.ndarray          # External fields (n,)

    def energy(self, state: jnp.ndarray) -> float:
        energy = -jnp.dot(self.h, state)

        if self.J2 is not None:
            energy -= 0.5 * jnp.einsum("ij,i,j->", self.J2, state, state)

        if self.J3 is not None:
            energy -= (1/6) * jnp.einsum("ijk,i,j,k->", self.J3, state, state, state)

        # Additional orders...
        return energy

    def local_field(self, state: jnp.ndarray, idx: int) -> float:
        field = self.h[idx]

        if self.J2 is not None:
            field += jnp.dot(self.J2[idx], state)

        if self.J3 is not None:
            # ∂H/∂s_i includes terms like J_ijk s_j s_k
            field += jnp.einsum("jk,j,k->", self.J3[idx], state, state)

        return field

    @property
    def n_spins(self) -> int:
        return self.h.shape[0]


class CustomPotentialModel(SpinModel):
    """Model with custom node potentials V_i(h_i).

    Hamiltonian: H = -∑_i s_i V_i(h_i)
    where h_i = ∑_{j∈N(i)} J_{ij} s_j (local field)

    This supports the user's example with M-segment piecewise potentials.
    """

    J: jnp.ndarray              # Coupling matrix (n_spins, n_spins)
    potentials: list[callable]  # List of V_i functions (one per spin)

    def energy(self, state: jnp.ndarray) -> float:
        total = 0.0
        for i in range(self.n_spins):
            h_i = jnp.dot(self.J[i], state)
            total -= state[i] * self.potentials[i](h_i)
        return total

    def local_field(self, state: jnp.ndarray, idx: int) -> float:
        """Effective field including back-action.

        From user's derivation:
        Δ H_eff = V(h_i) + ∑_{j∈N(i)} s_j [V_j(h_j^+) - V_j(h_j^-)]

        where h_j^± = h_j ± J_ji (field at j if i flips)
        """
        h_i = jnp.dot(self.J[idx], state)
        direct_term = self.potentials[idx](h_i)

        # Back-action / feedback term
        feedback = 0.0
        for j in range(self.n_spins):
            if j == idx:
                continue
            h_j = jnp.dot(self.J[j], state)
            h_j_plus = h_j + self.J[j, idx]   # If s_i flips to +1
            h_j_minus = h_j - self.J[j, idx]  # If s_i flips to -1
            feedback += state[j] * (
                self.potentials[j](h_j_plus) -
                self.potentials[j](h_j_minus)
            )

        return direct_term + feedback

    @property
    def n_spins(self) -> int:
        return self.J.shape[0]
```

---

## 3. Gauge Fixing Architecture

### Why Gauge Fixing Matters

Spin models have inherent symmetries/redundancies. For example:
- **Scale redundancy**: Multiplying all $J_{ij}$ by constant and adjusting temperature is equivalent
- **Row normalization**: $J$ can have arbitrary row norms
- **Symmetry**: In undirected graphs, $J_{ij} = J_{ji}$ should hold

Gauge fixing ensures:
1. **Identifiability** during inference
2. **Numerical stability** in optimization
3. **Interpretability** of learned parameters

### Design Decision: Hybrid Approach

**Option 1: In Model Class**
```python
model = IsingModel(J, h)
model_normalized = model.gauge_transform("row_normalize")
```
✅ Pros: Model always knows its gauge, easy serialization
❌ Cons: Models become stateful, less pure

**Option 2: In Inference**
```python
config = MLEConfig(gauge="row_normalize")
result = fit_mle(data, config=config)
# Gauge applied during/after inference
```
✅ Pros: Keeps models pure, gauge is an inference choice
❌ Cons: Must remember to apply gauge consistently

**Recommended: Hybrid**
- Model classes provide `gauge_transform()` method
- Inference methods accept optional `gauge` parameter
- Gauge is applied as a post-processing step in inference
- Store gauge info in InferenceResult metadata

```python
@dataclass
class InferenceResult:
    model: SpinModel
    history: Dict[str, Array]
    metadata: Dict[str, Any]
    gauge_applied: str | None = None

def fit_mle(data, config: MLEConfig) -> InferenceResult:
    # ... inference ...
    if config.gauge is not None:
        model = model.gauge_transform(config.gauge)

    return InferenceResult(
        model=model,
        history=history,
        metadata=metadata,
        gauge_applied=config.gauge
    )
```

### Supported Gauge Transformations

```python
class GaugeTransform(str, Enum):
    """Available gauge transformations."""
    ROW_NORMALIZE = "row_normalize"     # ||J[i,:]|| = 1
    ZERO_SUM = "zero_sum"               # ∑_j J[i,j] = 0
    SYMMETRIC = "symmetric"             # J[i,j] = J[j,i]
    DIAGONAL_ZERO = "diagonal_zero"     # J[i,i] = 0
    UNIT_DIAGONAL = "unit_diagonal"     # J[i,i] = 1
    SPECTRAL = "spectral"               # Eigenvalue normalization
```

---

## 4. Tooling Updates

### Code Quality: Ruff (not Black)

**Replace**:
```toml
[tool.black]
line-length = 100
```

**With**:
```toml
[tool.ruff]
line-length = 100
target-version = "py310"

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
ignore = ["E501"]  # Line too long (handled by formatter)

[tool.ruff.format]
quote-style = "double"
indent-style = "space"
```

**Why Ruff?**
- 10-100x faster than Black + flake8 + isort combined
- Single tool for linting + formatting
- Written in Rust, better error messages
- Active development, JAX ecosystem adoption

### Documentation: MkDocs (not Sphinx)

**Structure**:
```
docs/
├── mkdocs.yml
├── index.md
├── installation.md
├── quickstart.md
├── api/
│   ├── models.md
│   ├── inference.md
│   ├── samplers.md
│   └── utilities.md
├── tutorials/
│   ├── basic_inference.md
│   ├── custom_models.md
│   ├── higher_order.md
│   └── gauge_fixing.md
├── theory/
│   ├── ising_models.md
│   ├── potts_models.md
│   ├── inference_methods.md
│   └── sampling_algorithms.md
└── examples/
    └── notebooks/
```

**`mkdocs.yml`**:
```yaml
site_name: Spinax Documentation
site_description: JAX-accelerated inference for spin models
site_url: https://spinax.readthedocs.io

theme:
  name: material
  palette:
    primary: deep purple
    accent: amber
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

extra_javascript:
  - https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js
```

**Why MkDocs?**
- Markdown-native (easier to write than RST)
- Material theme is beautiful and modern
- `mkdocstrings` auto-generates API docs from docstrings
- Native Jupyter notebook support
- Faster builds than Sphinx
- Better suited for modern ML libraries

---

## 5. Inference Method Compatibility

### Key Design Principle
**Inference methods should work with ANY model that implements the SpinModel interface.**

```python
# This should work for ALL model types:
ising_result = fit_mean_field(ising_data, model_type=IsingModel)
potts_result = fit_mean_field(potts_data, model_type=PottsModel)
custom_result = fit_mle(custom_data, model_type=CustomPotentialModel, config=...)
```

### Compatibility Matrix

| Inference Method | Ising | Potts | Higher-Order | Custom Potential |
|------------------|-------|-------|--------------|------------------|
| Mean Field       | ✓     | ✓¹    | ✗²           | ✗²               |
| TAP              | ✓     | ✓¹    | ✗²           | ✗²               |
| Bethe            | ✓     | ✓¹    | ✗²           | ✗²               |
| MCMC-MLE         | ✓     | ✓     | ✓            | ✓                |
| SNIS-MLE         | ✓     | ✓     | ✓            | ✓                |
| Pseudolikelihood | ✓     | ✓     | ✓            | ✓³               |

¹ Potts-specific derivations exist
² Analytic methods not applicable to higher-order/custom
³ Requires efficient local conditional computation

### Implementation Strategy

```python
# Base inference interface
class InferenceMethod(ABC):
    @abstractmethod
    def fit(self, data: jnp.ndarray, model_class: Type[SpinModel],
            **kwargs) -> InferenceResult:
        pass

    @property
    @abstractmethod
    def supported_models(self) -> List[Type[SpinModel]]:
        """List of compatible model classes."""
        pass

# Example implementation
class MeanFieldInference(InferenceMethod):
    @property
    def supported_models(self):
        return [IsingModel, PottsModel]

    def fit(self, data, model_class, **kwargs):
        if model_class not in self.supported_models:
            raise ValueError(
                f"{self.__class__.__name__} does not support {model_class.__name__}. "
                f"Supported: {[m.__name__ for m in self.supported_models]}"
            )
        # ... method-specific logic
```

---

## 6. Sampler Compatibility

### Universal Samplers (Work for All Models)

1. **Gibbs/Glauber Dynamics**
   - Requires only: `local_field()` method
   - Works for binary, discrete, continuous spins

2. **Metropolis-Hastings**
   - Requires only: `energy()` method
   - Universal, but may be slow

### Specialized Samplers

3. **Wolff/Swendsen-Wang** (Cluster algorithms)
   - Only for Ising/Potts with pairwise interactions
   - Requires: Graph structure, ferromagnetic couplings

4. **Hamiltonian Monte Carlo**
   - Only for continuous spin models
   - Requires: Gradient of energy

### Design Pattern

```python
class Sampler(ABC):
    @abstractmethod
    def sample(self, model: SpinModel, n_samples: int,
               key: jnp.ndarray, **kwargs) -> jnp.ndarray:
        pass

    def check_compatibility(self, model: SpinModel):
        """Raise error if model is incompatible."""
        pass

class GibbsSampler(Sampler):
    def check_compatibility(self, model: SpinModel):
        if not hasattr(model, 'local_field'):
            raise ValueError("Model must implement local_field() for Gibbs sampling")

    def sample(self, model, n_samples, key, **kwargs):
        self.check_compatibility(model)
        # ... sampling logic uses model.local_field() ...
```

---

## 7. Example: User's Custom Potential Model

### Defining the Model

```python
import jax.numpy as jnp
from spinax.models import CustomPotentialModel

def piecewise_linear_potential(knots, values):
    """Create a piecewise linear potential V(h).

    Args:
        knots: Array of knot points (M+1 values)
        values: Array of function values at knots (M+1 values)

    Returns:
        Callable V(h) that interpolates linearly between knots
    """
    def V(h):
        return jnp.interp(h, knots, values)
    return V

# Example: 3-segment potential for each spin
n_spins = 100
M = 3  # segments per node

# Create diverse potentials for each node
potentials = []
for i in range(n_spins):
    knots = jnp.linspace(-5, 5, M + 1)
    # Random values at knots (can be learned)
    values = jax.random.normal(jax.random.PRNGKey(i), (M + 1,))
    potentials.append(piecewise_linear_potential(knots, values))

# Sparse coupling matrix (k nearest neighbors)
k = 5
J = create_sparse_coupling(n_spins, k)  # from spinax.utils.graphs

# Create model
model = CustomPotentialModel(J=J, potentials=potentials)

# Test energy computation
state = 2 * jax.random.bernoulli(key, p=0.5, shape=(n_spins,)) - 1
energy = model.energy(state)
```

### Inference with MCMC-MLE

```python
from spinax.inference import fit_mle, MLEConfig
from spinax.samplers import GibbsSampler

# Configuration
config = MLEConfig(
    n_epochs=1000,
    samples_per_gradient=500,
    learning_rate=1e-3,
    burn_in=1000,
    thinning=10,
    gauge="row_normalize",  # Apply gauge fixing
    optimizer=optax.adam,
)

# Fit model to data
result = fit_mle(
    data=observed_spins,  # Shape: (n_samples, n_spins)
    model_class=CustomPotentialModel,
    config=config,
    key=jax.random.PRNGKey(42),
    # Model-specific kwargs:
    potential_parameterization="piecewise_linear",
    n_segments=M,
)

# Access results
learned_model = result.model
training_loss = result.history['loss']
print(f"Final loss: {training_loss[-1]:.4f}")
print(f"Gauge applied: {result.gauge_applied}")
```

### Studying the Pareto Frontier (User's Research Goal)

```python
from spinax.utils import vary_complexity

# Sweep over (k, M) space at constant parameter budget
k_values = [2, 5, 10, 20, 50]
M_values = [1, 2, 5, 10, 20]

results = []
for k in k_values:
    for M in M_values:
        # Ensure constant parametric budget
        budget = n_spins * (k + M)  # Example constraint

        # Create model
        model = create_custom_model(n_spins, k, M)

        # Infer from data
        result = fit_mle(data, model_class=type(model), config=config)

        # Evaluate performance
        metrics = evaluate_model(result.model, test_data)

        results.append({
            'k': k,
            'M': M,
            'budget': budget,
            'test_ll': metrics['log_likelihood'],
            'reconstruction_error': metrics['mse'],
        })

# Plot Pareto frontier
plot_pareto_frontier(results, x='k', y='M', color='test_ll')
```

---

## 8. Updated Package Structure

```
spinax/
├── __init__.py                 # Public API
├── models/
│   ├── __init__.py
│   ├── base.py                 # SpinModel ABC
│   ├── ising.py                # Standard Ising
│   ├── potts.py                # q-state Potts
│   ├── higher_order.py         # p-spin interactions
│   ├── custom.py               # Custom potentials (user's case)
│   ├── rbm.py                  # Restricted Boltzmann Machines
│   └── kinetic.py              # Time-dependent models
├── inference/
│   ├── __init__.py
│   ├── base.py                 # InferenceMethod ABC
│   ├── analytic.py             # MF, TAP, Bethe, IP, SM
│   ├── gradient.py             # MLE, MSE, COV variants
│   ├── pseudolikelihood.py     # PL-based methods
│   └── configs.py              # Config dataclasses
├── sampling/
│   ├── __init__.py
│   ├── base.py                 # Sampler ABC
│   ├── gibbs.py                # Gibbs/Glauber
│   ├── metropolis.py           # Metropolis-Hastings
│   ├── cluster.py              # Wolff, Swendsen-Wang
│   └── hmc.py                  # Hamiltonian MC
├── stats/
│   ├── __init__.py
│   ├── statistics.py           # Data statistics
│   └── denoising.py            # RMT, shrinkage
├── utils/
│   ├── __init__.py
│   ├── graphs.py               # Graph generation
│   ├── gauge.py                # Gauge transformations
│   ├── validation.py           # Input validation
│   └── types.py                # Type definitions
├── metrics/
│   ├── __init__.py
│   ├── evaluation.py           # Model metrics
│   └── comparison.py           # Model comparison
└── visualization/
    ├── __init__.py
    ├── plotting.py             # General plotting
    └── networks.py             # Network visualization
```

---

## 9. Updated Timeline & Priorities

### Phase 1: Foundation (Week 1) - UPDATED
- [x] Choose final name: **`spinax`**
- [ ] Set up package with ruff + mkdocs
- [ ] Implement `SpinModel` ABC with gauge support
- [ ] Implement `IsingModel` (migrate from existing)
- [ ] Implement `PottsModel`
- [ ] Implement `CustomPotentialModel` (for user's research)
- [ ] Basic gauge transformations
- [ ] Update tests for new hierarchy

### Phase 2: Sampling (Week 2)
- [ ] Universal `GibbsSampler` (works for all models)
- [ ] Universal `MetropolisSampler`
- [ ] Model compatibility checks
- [ ] Tests for each sampler × model combination

### Phase 3: Inference (Week 3)
- [ ] Port analytic methods with model type checks
- [ ] Port gradient methods with generic implementation
- [ ] Gauge fixing integration in inference
- [ ] Pseudolikelihood for custom models

### Phase 4: Extensions (Week 4)
- [ ] Higher-order model support
- [ ] Graph utilities (sparse structures)
- [ ] Complexity parameterization helpers (for Pareto frontier studies)
- [ ] Advanced gauge transformations

### Remaining phases stay the same (Weeks 5-7)

---

## 10. Key Design Principles (Updated)

1. **Model Agnostic**: Inference and sampling should work for any `SpinModel` subclass
2. **Type Safety**: Full type hints, runtime validation at API boundaries
3. **Gauge Awareness**: All inference methods support gauge fixing
4. **Extensibility**: Easy to add new model types without modifying existing code
5. **Performance**: JIT-compile compatible, efficient for large systems (N > 1000)
6. **Documentation**: Every model type has theory docs + usage examples

---

## Summary of Changes

| Aspect | Old Plan | New Plan |
|--------|----------|----------|
| **Name** | `jaxising` | **`spinax`** |
| **Scope** | Ising only | Ising, Potts, Higher-order, Custom |
| **Models** | Single class | Abstract hierarchy |
| **Gauge** | Not addressed | Integrated in models + inference |
| **Formatting** | Black | **Ruff** |
| **Docs** | Sphinx | **MkDocs** |
| **Extensibility** | Limited | High (ABC-based) |

This updated architecture supports the user's research goals while maintaining backward compatibility with the existing Ising-focused code.
