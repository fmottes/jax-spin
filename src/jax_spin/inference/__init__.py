"""Inference methods for Ising models.

This module provides various methods for inferring Ising model parameters from data:
- Analytic approximations (Mean Field, TAP, Independent Pair)
- Gradient-based methods (MCMC-MLE, SNIS-MLE, Pseudolikelihood)
"""

from jax_spin.inference.analytic import (
    fit_independent_pair,
    fit_mean_field,
    fit_tap,
)
from jax_spin.inference.gradient import (
    InferenceResult,
    fit_mcmc_mle,
    fit_pseudolikelihood,
    fit_snis_mle,
)

__all__ = [
    # Analytic methods
    "fit_mean_field",
    "fit_tap",
    "fit_independent_pair",
    # Gradient-based methods
    "fit_mcmc_mle",
    "fit_snis_mle",
    "fit_pseudolikelihood",
    # Result type
    "InferenceResult",
]
