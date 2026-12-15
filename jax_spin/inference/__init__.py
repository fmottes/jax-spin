"""Inference estimators, solvers, and results for Ising and binary energy-based models.

Provides stateless, composable estimators returning :class:`FitResult`:
- Analytic / closed-form: :class:`MeanField`, :class:`TAP`,
  :class:`IndependentPair`, :class:`SessakMonasson`, :class:`Bethe`,
  :class:`IndependentMLE`.
- Associative-memory learning rules: :class:`Hebb`, :class:`Storkey`,
  :class:`KanterSompolinsky` (alias :data:`HopfieldPseudoinverse`).
- Sampling-free iterative: :class:`Pseudolikelihood`, :class:`DecoupledPseudolikelihood`,
  :class:`NCE`, :class:`KineticMLE`.
- Exact & MCMC-based: :class:`ExactMLE` (deterministic exact enumeration for
  small ``N <= 24``), :class:`MLE` (with optional :class:`SNIS` sample reuse).
- Solvers & regularization: :class:`LBFGS`, :class:`FISTA`, :class:`Optax`,
  :class:`Solver`, :class:`Penalty`.
- Fitting entry points: :func:`fit`, :func:`fit_moments`, :func:`fit_transitions`.
"""

from jax_spin.inference._results import FitResult, NCEResult
from jax_spin.inference.analytic import (
    TAP,
    Bethe,
    IndependentPair,
    MeanField,
    SessakMonasson,
)
from jax_spin.inference.associative import (
    Hebb,
    HopfieldPseudoinverse,
    KanterSompolinsky,
    Storkey,
)
from jax_spin.inference.dispatch import FitAdapter, fit, fit_moments, fit_transitions
from jax_spin.inference.exact import ExactMLE
from jax_spin.inference.independent import IndependentMLE
from jax_spin.inference.kinetic import KineticMLE
from jax_spin.inference.mle import MLE, SNIS
from jax_spin.inference.nce import NCE, NoiseDistribution
from jax_spin.inference.pseudolikelihood import (
    DecoupledPseudolikelihood,
    Pseudolikelihood,
)
from jax_spin.inference.solvers import FISTA, LBFGS, Optax, Penalty, Solver

__all__ = [
    'FISTA',
    'LBFGS',
    'MLE',
    'NCE',
    'SNIS',
    'TAP',
    'Bethe',
    'DecoupledPseudolikelihood',
    'ExactMLE',
    'FitAdapter',
    'FitResult',
    'Hebb',
    'HopfieldPseudoinverse',
    'IndependentMLE',
    'IndependentPair',
    'KanterSompolinsky',
    'KineticMLE',
    'MeanField',
    'NCEResult',
    'NoiseDistribution',
    'Optax',
    'Penalty',
    'Pseudolikelihood',
    'SessakMonasson',
    'Solver',
    'Storkey',
    'fit',
    'fit_moments',
    'fit_transitions',
]
