"""jax-spin: JAX-accelerated inference for Ising and binary energy-based models.

This library provides efficient implementations of inference, sampling, and
partition-function estimation methods for binary spin models ($s_i \\in \\{-1, +1\\}$),
built on JAX and Equinox for CPU/GPU/TPU acceleration.

Examples:
    >>> import jax
    >>> import jax_spin as jxs
    >>>
    >>> # Create a toy Ising model and sample synthetic data
    >>> key = jax.random.PRNGKey(0)
    >>> k_model, k_sample = jax.random.split(key)
    >>> true_model = jxs.Ising.random(6, key=k_model)
    >>> X = jxs.sample(
    ...     true_model,
    ...     jxs.Gibbs(n_samples=1000, burn_in=100),
    ...     key=k_sample,
    ... )
    >>>
    >>> # Fit with Bethe approximation or Pseudolikelihood (L-BFGS)
    >>> res_bethe = jxs.fit(X, jxs.Bethe())
    >>> res_pl = jxs.fit(X, jxs.Pseudolikelihood())
    >>> nll_val = jxs.nll(X, res_pl.model)
"""

from jax_spin import constraints, estimation, graphs, inference, models, sampling, stats
from jax_spin._io import load, save
from jax_spin._version import __version__
from jax_spin.estimation import (
    AIS,
    Exact,
    bits_per_spin,
    log_partition,
    log_prob,
    log_transition_prob,
    nll,
    transition_nll,
)
from jax_spin.inference import (
    MLE,
    NCE,
    TAP,
    Bethe,
    DecoupledPseudolikelihood,
    ExactMLE,
    FitAdapter,
    Hebb,
    HopfieldPseudoinverse,
    IndependentMLE,
    IndependentPair,
    KanterSompolinsky,
    KineticMLE,
    MeanField,
    Pseudolikelihood,
    SessakMonasson,
    Storkey,
    fit,
)
from jax_spin.models import (
    DenseAssociativeMemory,
    EnergyModel,
    Independent,
    Interpolated,
    Ising,
    KineticIsing,
    KineticModel,
    LatticeIsing,
    LowRankSparseIsing,
    LowRankSparseKineticIsing,
    ModernHopfield,
    NonlinearIsing,
    NonlinearKineticIsing,
    SparseIsing,
    SparseKineticIsing,
    SpinModel,
)
from jax_spin.sampling import Gibbs, Metropolis, ParallelTempering, evolve, sample

__all__ = [
    'AIS',
    'Bethe',
    'DecoupledPseudolikelihood',
    'DenseAssociativeMemory',
    'EnergyModel',
    'Exact',
    'ExactMLE',
    'FitAdapter',
    'Gibbs',
    'Hebb',
    'HopfieldPseudoinverse',
    'Independent',
    'IndependentMLE',
    'IndependentPair',
    'Interpolated',
    'Ising',
    'KanterSompolinsky',
    'KineticIsing',
    'KineticMLE',
    'KineticModel',
    'LatticeIsing',
    'LowRankSparseIsing',
    'LowRankSparseKineticIsing',
    'MLE',
    'MeanField',
    'Metropolis',
    'ModernHopfield',
    'NCE',
    'NonlinearIsing',
    'NonlinearKineticIsing',
    'ParallelTempering',
    'Pseudolikelihood',
    'SessakMonasson',
    'SparseIsing',
    'SparseKineticIsing',
    'SpinModel',
    'Storkey',
    'TAP',
    '__version__',
    'bits_per_spin',
    'constraints',
    'estimation',
    'evolve',
    'fit',
    'graphs',
    'inference',
    'load',
    'log_partition',
    'log_prob',
    'log_transition_prob',
    'models',
    'nll',
    'sample',
    'sampling',
    'save',
    'stats',
    'transition_nll',
]
