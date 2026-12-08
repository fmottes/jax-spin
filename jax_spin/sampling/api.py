"""Public entry points for equilibrium sampling and kinetic simulation."""

from typing import overload

import jax.numpy as jnp

from jax_spin.models import EnergyModel, KineticModel
from jax_spin.sampling.gibbs import _gibbs_chain, _gibbs_ensemble
from jax_spin.sampling.kinetic import _kinetic_evolve
from jax_spin.sampling.metropolis import _metropolis_chain, _metropolis_ensemble
from jax_spin.sampling.specs import (
    Gibbs,
    GibbsKernel,
    Metropolis,
    MetropolisKernel,
    ParallelTempering,
)
from jax_spin.sampling.tempering import PTResult, _parallel_tempering

SamplerSpec = Gibbs | Metropolis | ParallelTempering
_DEFAULT_GIBBS = Gibbs()

_DEFAULT_KERNEL = GibbsKernel()


@overload
def sample(
    model: EnergyModel,
    sampler: Gibbs | Metropolis = ...,
    *,
    initial_state: jnp.ndarray | None = ...,
    clamp_spins: dict[int, int] | None = ...,
    return_chains: bool = ...,
    key: jnp.ndarray,
) -> jnp.ndarray: ...


@overload
def sample(
    model: EnergyModel,
    sampler: ParallelTempering,
    *,
    initial_state: jnp.ndarray | None = ...,
    return_all_replicas: bool = ...,
    key: jnp.ndarray,
) -> PTResult: ...


@overload
def sample(
    model: EnergyModel,
    sampler: SamplerSpec,
    *,
    initial_state: jnp.ndarray | None = ...,
    key: jnp.ndarray,
) -> jnp.ndarray | PTResult: ...


def sample(
    model: EnergyModel,
    sampler: SamplerSpec = _DEFAULT_GIBBS,
    *,
    initial_state: jnp.ndarray | None = None,
    clamp_spins: dict[int, int] | None = None,
    return_chains: bool | None = None,
    return_all_replicas: bool | None = None,
    key: jnp.ndarray,
) -> jnp.ndarray | PTResult:
    """Draw an ensemble of spin configurations from an :class:`~jax_spin.models.EnergyModel`.

    Args:
        model: Target equilibrium binary energy-based model.
        sampler: Sampler specification (:class:`Gibbs`, :class:`Metropolis`, or
            :class:`ParallelTempering`). Defaults to ``Gibbs()``.
        initial_state: Optional starting spin configuration(s) in ``{-1, +1}``.
            For ``Gibbs`` / ``Metropolis``, may be ``None``, 1D ``(N,)``, or 2D
            ``(n_chains, N)``. For ``ParallelTempering``, may be ``None``, 1D
            ``(N,)``, or 2D ``(n_betas, N)``.
        clamp_spins: Optional mapping ``{spin_idx: -1 | +1}`` holding selected
            spins fixed (supported for ``Gibbs`` and ``Metropolis``).
        return_chains: For ``Gibbs`` / ``Metropolis``, return shape
            ``(n_chains, n_samples_per_chain, N)`` instead of flattened
            ``(n_samples, N)``.
        return_all_replicas: For ``ParallelTempering``, include all replicas in
            ``PTResult.samples`` with shape ``(n_betas, n_samples, N)`` instead
            of only the target replica ``(n_samples, N)``.
        key: JAX PRNG key (required, keyword-only).

    Returns:
        ``jnp.ndarray`` of shape ``(n_samples, N)`` (or
        ``(n_chains, n_samples_per_chain, N)`` when ``return_chains=True``) for
        ``Gibbs`` / ``Metropolis``; :class:`PTResult` for ``ParallelTempering``.
    """
    if isinstance(model, KineticModel):
        raise TypeError(
            'sample() draws equilibrium configurations from an EnergyModel; '
            'use evolve() to simulate trajectories from a KineticModel.'
        )
    if not isinstance(model, EnergyModel):
        raise TypeError(
            f'model must be an EnergyModel instance, got {type(model).__name__}'
        )
    if return_chains is not None and not isinstance(return_chains, bool):
        raise TypeError('return_chains must be a bool')
    if return_all_replicas is not None and not isinstance(return_all_replicas, bool):
        raise TypeError('return_all_replicas must be a bool')
    if isinstance(sampler, Gibbs):
        if return_all_replicas is not None:
            raise ValueError(
                'return_all_replicas is only supported for ParallelTempering'
            )
        return _gibbs_ensemble(
            model,
            n_samples_per_chain=sampler.n_samples_per_chain,
            burn_in=sampler.burn_in,
            thinning=sampler.thinning,
            initial_state=initial_state,
            temperature=sampler.temperature,
            clamp_spins=clamp_spins,
            n_chains=sampler.n_chains,
            return_chains=False if return_chains is None else return_chains,
            sweep_units=sampler.sweep_units,
            update=sampler.update,
            key=key,
        )

    if isinstance(sampler, Metropolis):
        if return_all_replicas is not None:
            raise ValueError(
                'return_all_replicas is only supported for ParallelTempering'
            )
        return _metropolis_ensemble(
            model,
            n_samples_per_chain=sampler.n_samples_per_chain,
            burn_in=sampler.burn_in,
            thinning=sampler.thinning,
            initial_state=initial_state,
            temperature=sampler.temperature,
            clamp_spins=clamp_spins,
            n_chains=sampler.n_chains,
            return_chains=False if return_chains is None else return_chains,
            sweep_units=sampler.sweep_units,
            stay_prob=sampler.stay_prob,
            key=key,
        )

    if isinstance(sampler, ParallelTempering):
        if clamp_spins is not None:
            raise ValueError('clamp_spins is not supported for ParallelTempering')
        if return_chains is not None:
            raise ValueError(
                'return_chains is not supported for ParallelTempering; '
                'use return_all_replicas=True instead'
            )
        return _parallel_tempering(
            model,
            base=sampler.base,
            betas=sampler.betas,
            n_betas=sampler.n_betas,
            n_samples=sampler.n_samples,
            burn_in=sampler.burn_in,
            thinning=sampler.thinning,
            n_sweeps_per_round=sampler.n_sweeps_per_round,
            initial_state=initial_state,
            return_all_replicas=False
            if return_all_replicas is None
            else return_all_replicas,
            sweep_units=sampler.sweep_units,
            update=sampler.update,
            key=key,
        )

    raise TypeError(
        f'sampler must be Gibbs, Metropolis, or ParallelTempering, got {type(sampler).__name__}'
    )


def advance_chain(
    model: EnergyModel,
    n_steps: int = 100,
    *,
    kernel: GibbsKernel | MetropolisKernel = _DEFAULT_KERNEL,
    initial_state: jnp.ndarray | None = None,
    n_trajectories: int = 1,
    clamp_spins: dict[int, int] | None = None,
    return_trajectory: bool = False,
    key: jnp.ndarray,
) -> jnp.ndarray:
    """Run a Gibbs or Metropolis sampling chain by sweeps or individual updates.

    Return the terminal state ``(N,)`` or ``(B, N)``. With
    ``return_trajectory=True``, include the initial state followed by
    ``n_steps`` states, with shape ``(n_steps + 1, N)`` or
    ``(B, n_steps + 1, N)``.
    """
    if not isinstance(model, EnergyModel):
        raise TypeError(
            'advance_chain requires an EnergyModel. Use evolve for KineticModel trajectories.'
        )
    if not isinstance(return_trajectory, bool):
        raise TypeError('return_trajectory must be a bool')
    if isinstance(kernel, GibbsKernel):
        return _gibbs_chain(
            model,
            n_steps=n_steps,
            initial_state=initial_state,
            n_trajectories=n_trajectories,
            temperature=kernel.temperature,
            clamp_spins=clamp_spins,
            return_trajectory=return_trajectory,
            sweep_units=kernel.sweep_units,
            update=kernel.update,
            key=key,
        )
    if isinstance(kernel, MetropolisKernel):
        return _metropolis_chain(
            model,
            n_steps=n_steps,
            initial_state=initial_state,
            n_trajectories=n_trajectories,
            temperature=kernel.temperature,
            clamp_spins=clamp_spins,
            return_trajectory=return_trajectory,
            sweep_units=kernel.sweep_units,
            stay_prob=kernel.stay_prob,
            key=key,
        )
    raise TypeError('kernel must be a GibbsKernel or MetropolisKernel')


def evolve(
    model: KineticModel,
    n_steps: int = 100,
    *,
    initial_state: jnp.ndarray | None = None,
    n_trajectories: int = 1,
    temperature: float = 1.0,
    clamp_spins: dict[int, int] | None = None,
    return_trajectory: bool = True,
    key: jnp.ndarray,
) -> jnp.ndarray:
    """Simulate synchronous kinetic steps, returning the trajectory by default.

    The first recorded state is the initial configuration, after clamping.
    Shapes are ``(n_steps + 1, N)`` for one trajectory and
    ``(B, n_steps + 1, N)`` for batched trajectories. Set
    ``return_trajectory=False`` to return only the terminal states.
    """
    if not isinstance(model, KineticModel):
        raise TypeError(
            'evolve requires a KineticModel. Use sampling.advance_chain for an EnergyModel.'
        )
    if not isinstance(return_trajectory, bool):
        raise TypeError('return_trajectory must be a bool')
    return _kinetic_evolve(
        model,
        n_steps,
        initial_state=initial_state,
        n_trajectories=n_trajectories,
        temperature=temperature,
        clamp_spins=clamp_spins,
        return_trajectory=return_trajectory,
        key=key,
    )
