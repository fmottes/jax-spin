"""Sampling algorithms and MCMC diagnostics for binary energy-based models.

Provides composable sampler specifications (:class:`Gibbs`, :class:`Metropolis`,
:class:`ParallelTempering`), transition kernels (:class:`GibbsKernel`,
:class:`MetropolisKernel`), unified sampling verbs (:func:`sample`,
:func:`advance_chain`, :func:`evolve`, :func:`acceptance_rate`), and MCMC convergence
diagnostics (:func:`autocorrelation`, :func:`integrated_autocorr_time`,
:func:`ess`, :func:`rhat`, :func:`summarize_diagnostics`).
"""

from jax_spin.sampling.api import SamplerSpec, advance_chain, evolve, sample
from jax_spin.sampling.diagnostics import (
    DiagnosticsSummary,
    autocorrelation,
    ess,
    integrated_autocorr_time,
    rhat,
    summarize_diagnostics,
)
from jax_spin.sampling.metropolis import acceptance_rate
from jax_spin.sampling.specs import (
    Gibbs,
    GibbsKernel,
    Metropolis,
    MetropolisKernel,
    ParallelTempering,
)
from jax_spin.sampling.tempering import PTResult

__all__ = [
    'DiagnosticsSummary',
    'Gibbs',
    'GibbsKernel',
    'Metropolis',
    'MetropolisKernel',
    'PTResult',
    'ParallelTempering',
    'SamplerSpec',
    'acceptance_rate',
    'advance_chain',
    'autocorrelation',
    'ess',
    'evolve',
    'integrated_autocorr_time',
    'rhat',
    'sample',
    'summarize_diagnostics',
]
