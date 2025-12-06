"""Sampling algorithms for Ising models.

This module provides efficient samplers for generating configurations
from Ising models:
- Gibbs sampling (Glauber dynamics)
- Metropolis-Hastings

And diagnostic tools for assessing MCMC convergence and mixing:
- Autocorrelation analysis
- Effective sample size (ESS)
- Integrated autocorrelation time (IAT)
- Gelman-Rubin R-hat convergence diagnostic
"""

from jax_spin.sampling.gibbs import gibbs_chain, gibbs_ensemble
from jax_spin.sampling.metropolis import (
    compute_acceptance_rate,
    metropolis_chain,
    metropolis_ensemble,
)
from jax_spin.sampling.diagnostics import (
    compute_autocorrelation,
    compute_ess,
    compute_integrated_autocorr_time,
    compute_rhat,
    compute_split_rhat,
    summarize_diagnostics,
)

__all__ = [
    "gibbs_chain",
    "gibbs_ensemble",
    "metropolis_chain",
    "metropolis_ensemble",
    "compute_acceptance_rate",
    "compute_autocorrelation",
    "compute_ess",
    "compute_integrated_autocorr_time",
    "compute_rhat",
    "compute_split_rhat",
    "summarize_diagnostics",
]
