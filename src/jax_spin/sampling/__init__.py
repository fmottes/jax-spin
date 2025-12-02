"""Sampling algorithms for Ising models.

This module provides efficient samplers for generating configurations
from Ising models:
- Gibbs sampling (Glauber dynamics)
- Metropolis-Hastings
"""

from jax_spin.sampling.gibbs import gibbs_chain as gibbs_chain
from jax_spin.sampling.gibbs import sample_ensemble as gibbs_ensemble
from jax_spin.sampling.metropolis import compute_acceptance_rate
from jax_spin.sampling.metropolis import metropolis_chain
from jax_spin.sampling.metropolis import sample_ensemble as metropolis_ensemble

__all__ = [
    "gibbs_chain",
    "gibbs_ensemble",
    "metropolis_chain",
    "metropolis_ensemble",
    "compute_acceptance_rate",
]
