"""jax-spin: JAX-accelerated inference for Ising spin models.

This library provides efficient implementations of various inference methods
for Ising models, built on JAX for GPU/TPU acceleration.

Example
-------
>>> import jax
>>> import jax.numpy as jnp
>>> from jax_spin.models import IsingModel
>>> from jax_spin.inference.analytic import fit_mean_field
>>>
>>> # Create synthetic data
>>> J = jnp.array([[0.0, -1.0], [-1.0, 0.0]])
>>> h = jnp.array([0.5, -0.5])
>>> model = IsingModel(J=J, h=h)
>>>
>>> # Infer parameters
>>> result = fit_mean_field(data)
"""

__version__ = "0.1.0"

from jax_spin import inference, models, sampling

__all__ = [
    "__version__",
    "models",
    "inference",
    "sampling",
]
