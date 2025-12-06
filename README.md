# jax-spin

**JAX-accelerated inference for Ising spin models**

`jax-spin` is a high-performance Python library for inferring parameters of Ising models from data, built on [JAX](https://github.com/google/jax) for GPU/TPU acceleration and automatic differentiation.

## Features

- **Multiple inference methods**:
  - Analytic approximations: Mean Field, TAP, Bethe, Independent Pair, Sessak-Monasson
  - Gradient-based: MCMC-MLE, SNIS variants, Pseudolikelihood
- **Efficient samplers**: Gibbs (Glauber dynamics), Metropolis-Hastings
- **MCMC diagnostics**: Autocorrelation, ESS, R-hat convergence, integrated autocorrelation time
- **Gauge transformations**: Row normalization, symmetrization, and more
- **RMT denoising**: Marchenko-Pastur filtering for covariance matrices
- **Full JAX integration**: JIT compilation, GPU acceleration, automatic differentiation
- **Type-safe**: Complete type hints throughout

## Installation

```bash
# From source (for now)
git clone https://github.com/fmottes/jax-spin.git
cd jax-spin
pip install -e .

# With development dependencies
pip install -e ".[dev]"

# With all optional dependencies
pip install -e ".[all]"
```

## Quick Start

```python
import jax
import jax.numpy as jnp
from jax_spin.models import IsingModel
from jax_spin.inference.analytic import fit_mean_field
from jax_spin.sampling.gibbs import sample_ensemble

# Create a simple Ising model
J = jnp.array([[0.0, -1.0], [-1.0, 0.0]])
h = jnp.array([0.5, -0.5])
model = IsingModel(J=J, h=h)

# Generate synthetic data
key = jax.random.PRNGKey(42)
data = sample_ensemble(model, n_samples=1000, key=key)

# Infer parameters using Mean Field
result = fit_mean_field(data)
inferred_model = result.model

print(f"True J:\n{model.J}")
print(f"Inferred J:\n{inferred_model.J}")
```

## Documentation

- [Installation Guide](docs/installation.md)
- [Quick Start Tutorial](docs/quickstart.md)
- [API Reference](docs/api/)
- [Examples](examples/)

## Development Status

**v0.1.0 (in progress)**: Classic Ising models with pairwise interactions

Future versions will support:
- Potts models (v0.2.0)
- Higher-order interactions (v0.3.0)
- Custom node potentials (v0.4.0)

## Citation

If you use `jax-spin` in your research, please cite:

```bibtex
@software{jax_spin2024,
  title = {jax-spin: JAX-accelerated inference for Ising spin models},
  author = {Mottes, Francesco},
  year = {2024},
  url = {https://github.com/fmottes/jax-spin}
}
```

## License

Apache License 2.0 - see [LICENSE](LICENSE) for details.

## Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## Acknowledgments

This library builds on concepts from statistical physics and machine learning, with implementations inspired by:
- Ricci-Tersenghi (2012) - Bethe approximation
- Sessak & Monasson (2009) - SM approximation
- Kappen & Rodríguez (1998) - Mean field methods
