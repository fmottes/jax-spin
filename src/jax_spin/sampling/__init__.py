"""Sampling algorithms for Ising models.

This module provides efficient samplers for generating configurations
from Ising models:
- Gibbs sampling (Glauber dynamics)
- Metropolis-Hastings
"""

from jax_spin.sampling.gibbs import gibbs_chain as gibbs_chain
from jax_spin.sampling.gibbs import sample_chain_thinned as gibbs_sample_chain_thinned
from jax_spin.sampling.metropolis import compute_acceptance_rate, metropolis_chain
from jax_spin.sampling.metropolis import (
    sample_chain_thinned as metropolis_sample_chain_thinned,
)

# Backward compatibility aliases (deprecated)
gibbs_ensemble = gibbs_sample_chain_thinned
metropolis_ensemble = metropolis_sample_chain_thinned

__all__ = [
    "gibbs_chain",
    "gibbs_sample_chain_thinned",
    "metropolis_chain",
    "metropolis_sample_chain_thinned",
    "compute_acceptance_rate",
    # Deprecated aliases
    "gibbs_ensemble",
    "metropolis_ensemble",
]
