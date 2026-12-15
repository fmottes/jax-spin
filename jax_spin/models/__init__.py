"""Spin-model interfaces, implementations, and PyTree parameter utilities."""

from jax_spin.models._tree import (
    count_parameters,
    default_filter_spec,
    default_penalty_filter_spec,
    resolve_filter_spec,
)
from jax_spin.models.associative import (
    DenseAssociativeMemory,
    Interaction,
    LogSumExpInteraction,
    ModernHopfield,
    PolynomialInteraction,
)
from jax_spin.models.base import EnergyModel, KineticModel, SpinModel
from jax_spin.models.independent import Independent
from jax_spin.models.interpolated import Interpolated
from jax_spin.models.ising import Ising
from jax_spin.models.kinetic import KineticIsing, NonlinearKineticIsing
from jax_spin.models.lattice import LatticeIsing
from jax_spin.models.low_rank import LowRankSparseIsing, LowRankSparseKineticIsing
from jax_spin.models.nonlinear import NonlinearIsing
from jax_spin.models.potentials import (
    IdentityPotential,
    PerSitePotential,
    PiecewiseLinearPotential,
    Potential,
)
from jax_spin.models.sparse import SparseCouplings, SparseIsing
from jax_spin.models.sparse_kinetic import DirectedSparseCouplings, SparseKineticIsing

__all__ = [
    'DenseAssociativeMemory',
    'DirectedSparseCouplings',
    'EnergyModel',
    'IdentityPotential',
    'Independent',
    'Interaction',
    'Interpolated',
    'Ising',
    'KineticIsing',
    'KineticModel',
    'LatticeIsing',
    'LogSumExpInteraction',
    'LowRankSparseIsing',
    'LowRankSparseKineticIsing',
    'ModernHopfield',
    'NonlinearIsing',
    'NonlinearKineticIsing',
    'PerSitePotential',
    'PiecewiseLinearPotential',
    'PolynomialInteraction',
    'Potential',
    'SparseCouplings',
    'SparseIsing',
    'SparseKineticIsing',
    'SpinModel',
    'count_parameters',
    'default_filter_spec',
    'default_penalty_filter_spec',
    'resolve_filter_spec',
]
