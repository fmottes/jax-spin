"""Immutable sampler configuration specifications."""

import math
from dataclasses import dataclass
from typing import Literal

import jax.numpy as jnp

from jax_spin.models import Independent
from jax_spin.models._validation import (
    _is_bool_like,
    validate_nonneg_finite,
    validate_nonneg_int,
    validate_positive_int,
)
from jax_spin.sampling._utils import validate_betas_spec, validate_update_mode

GibbsUpdateMode = Literal['auto', 'sequential', 'block']


def _validate_mcmc_counts(
    n_samples: int, burn_in: int, thinning: int, n_chains: int
) -> None:
    validate_positive_int(n_chains, 'n_chains')
    validate_positive_int(n_samples, 'n_samples')
    if n_samples % n_chains != 0:
        raise ValueError(
            f'n_samples ({n_samples}) must be divisible by n_chains ({n_chains}); '
            'each chain contributes n_samples // n_chains samples.'
        )
    validate_nonneg_int(burn_in, 'burn_in')
    validate_positive_int(thinning, 'thinning')


def _validate_mcmc_kernel(temperature: float, sweep_units: bool) -> float:
    temp = validate_nonneg_finite(temperature, 'temperature')
    if not isinstance(sweep_units, bool):
        raise TypeError(f'sweep_units must be a bool, got {type(sweep_units).__name__}')
    return temp


def _validate_stay_prob(stay_prob: float) -> float:
    if _is_bool_like(stay_prob):
        raise TypeError(f'stay_prob must be a float, got {type(stay_prob).__name__}')
    val = float(stay_prob)
    if not math.isfinite(val) or not 0.0 <= val < 1.0:
        raise ValueError('stay_prob must be finite and in [0, 1)')
    return val


@dataclass(frozen=True)
class GibbsKernel:
    """Gibbs transition kernel settings for :func:`~jax_spin.sampling.advance_chain`.

    A step is a sweep when ``sweep_units=True`` and a single-site update
    otherwise. With ``update='auto'``, sweeps use colored block updates when
    the model provides a coloring. ``update='sequential'`` uses random site
    order and ``update='block'`` requires a colorable model.
    """

    temperature: float = 1.0
    sweep_units: bool = True
    update: GibbsUpdateMode = 'auto'

    def __post_init__(self) -> None:
        temp = _validate_mcmc_kernel(self.temperature, self.sweep_units)
        object.__setattr__(self, 'temperature', temp)
        validate_update_mode(
            self.update, sweep_units=self.sweep_units, owner='GibbsKernel'
        )


@dataclass(frozen=True)
class MetropolisKernel:
    """Single-spin-flip Metropolis transition kernel for :func:`~jax_spin.sampling.advance_chain`.

    Each site stays put with probability ``stay_prob`` (default ``0.1`` for
    aperiodicity on bipartite or zero-energy chains; set ``stay_prob=0.0`` for
    standard Metropolis-Hastings). The remaining updates use the Metropolis
    acceptance probability at ``temperature``. Non-zero values too close to zero
    or one for the active floating-point precision are rejected when the kernel
    runs.
    """

    temperature: float = 1.0
    sweep_units: bool = True
    stay_prob: float = 0.1

    def __post_init__(self) -> None:
        temp = _validate_mcmc_kernel(self.temperature, self.sweep_units)
        object.__setattr__(self, 'temperature', temp)
        object.__setattr__(self, 'stay_prob', _validate_stay_prob(self.stay_prob))


@dataclass(frozen=True)
class Gibbs:
    """Collect ``n_samples`` Gibbs draws evenly across ``n_chains`` chains.

    A step is a full sweep when ``sweep_units=True`` and a single-site update
    otherwise, setting the units of ``burn_in`` and ``thinning``. Each chain
    burns in before advancing by ``thinning`` steps per draw. With
    ``update='auto'``, sweeps use colored block updates when the model provides
    a coloring; ``update='sequential'`` uses random site order and
    ``update='block'`` requires a colorable model.
    """

    n_samples: int = 1000
    burn_in: int = 100
    thinning: int = 2
    n_chains: int = 1
    temperature: float = 1.0
    sweep_units: bool = True
    update: GibbsUpdateMode = 'auto'

    def __post_init__(self) -> None:
        _validate_mcmc_counts(
            self.n_samples, self.burn_in, self.thinning, self.n_chains
        )
        temp = _validate_mcmc_kernel(self.temperature, self.sweep_units)
        object.__setattr__(self, 'temperature', temp)
        validate_update_mode(self.update, sweep_units=self.sweep_units, owner='Gibbs')

    @property
    def n_samples_per_chain(self) -> int:
        """Number of samples collected by each chain."""
        return self.n_samples // self.n_chains


@dataclass(frozen=True)
class Metropolis:
    """Collect single-spin-flip Metropolis samples evenly across ``n_chains`` chains.

    Each chain contributes ``n_samples // n_chains`` samples. ``sweep_units``
    determines the units of ``burn_in`` and ``thinning``. Each site stays put
    with probability ``stay_prob`` (default ``0.1`` for aperiodicity on
    bipartite or zero-energy chains; set ``stay_prob=0.0`` for standard
    Metropolis-Hastings).
    """

    n_samples: int = 1000
    burn_in: int = 100
    thinning: int = 2
    n_chains: int = 1
    temperature: float = 1.0
    sweep_units: bool = True
    stay_prob: float = 0.1

    def __post_init__(self) -> None:
        _validate_mcmc_counts(
            self.n_samples, self.burn_in, self.thinning, self.n_chains
        )
        temp = _validate_mcmc_kernel(self.temperature, self.sweep_units)
        object.__setattr__(self, 'temperature', temp)
        object.__setattr__(self, 'stay_prob', _validate_stay_prob(self.stay_prob))

    @property
    def n_samples_per_chain(self) -> int:
        """Number of samples collected by each chain."""
        return self.n_samples // self.n_chains


@dataclass(frozen=True, eq=False)
class ParallelTempering:
    """Configuration for Parallel Tempering (Replica Exchange) sampling and log-Z estimation.

    Can be passed to both :func:`jax_spin.sampling.sample` (returning a
    :class:`~jax_spin.sampling.PTResult`) and
    :func:`jax_spin.estimation.log_partition` (returning a
    :class:`~jax_spin.estimation.PTLogZResult`).

    Attributes:
        n_betas: Number of linearly spaced inverse temperatures when ``betas`` is ``None``.
        betas: Optional custom 1D non-decreasing inverse-temperature ladder starting at
            ``0.0`` and ending at ``1.0``.
        base: Optional tractable :class:`~jax_spin.models.Independent` at
            ``beta = 0``. Defaults to uniform independent spins.
        n_samples: Number of post-burn-in samples to collect.
        burn_in: Number of burn-in PT rounds before collecting samples.
        thinning: Number of PT rounds between retained samples.
        n_sweeps_per_round: Number of local Gibbs sweeps (or single-site updates)
            per replica in each PT round.
        sweep_units: If ``True``, ``n_sweeps_per_round`` counts full random-permutation
            sweeps over all spins; otherwise single-site updates.
        update: Site update schedule for local Gibbs sweeps: ``"auto"`` (default)
            uses exact colored block updates for colorable models when
            ``sweep_units=True``; ``"sequential"`` forces single-site updates;
            ``"block"`` requires parallel colored updates.
    """

    n_betas: int = 16
    betas: jnp.ndarray | None = None
    base: Independent | None = None
    n_samples: int = 500
    burn_in: int = 200
    thinning: int = 1
    n_sweeps_per_round: int = 1
    sweep_units: bool = True
    update: GibbsUpdateMode = 'auto'

    def __post_init__(self) -> None:
        normalized_betas = validate_betas_spec(self.betas, self.n_betas)
        if normalized_betas is not None:
            object.__setattr__(self, 'betas', normalized_betas)
        if self.base is not None and not isinstance(self.base, Independent):
            raise TypeError(
                f'base must be an Independent or None, got {type(self.base).__name__}'
            )
        validate_positive_int(self.n_samples, 'n_samples')
        validate_nonneg_int(self.burn_in, 'burn_in')
        validate_positive_int(self.thinning, 'thinning')
        validate_positive_int(self.n_sweeps_per_round, 'n_sweeps_per_round')
        if not isinstance(self.sweep_units, bool):
            raise TypeError(
                f'sweep_units must be a bool, got {type(self.sweep_units).__name__}'
            )
        validate_update_mode(
            self.update, sweep_units=self.sweep_units, owner='ParallelTempering'
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ParallelTempering):
            return NotImplemented
        if self.betas is None and other.betas is None:
            schedule_eq = self.n_betas == other.n_betas
        elif self.betas is not None and other.betas is not None:
            schedule_eq = bool(jnp.array_equal(self.betas, other.betas))
        else:
            schedule_eq = False
        base_eq = (self.base is None and other.base is None) or (
            self.base is not None
            and other.base is not None
            and bool(jnp.array_equal(self.base.h, other.base.h))
        )
        return (
            schedule_eq
            and base_eq
            and self.n_samples == other.n_samples
            and self.burn_in == other.burn_in
            and self.thinning == other.thinning
            and self.n_sweeps_per_round == other.n_sweeps_per_round
            and self.sweep_units == other.sweep_units
            and self.update == other.update
        )
