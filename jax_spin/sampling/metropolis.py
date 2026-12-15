"""Metropolis-Hastings sampling kernels and acceptance-rate diagnostic."""

from typing import Any, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from jax_spin.models import EnergyModel
from jax_spin.models._sampler import (
    conditional_logit_cached,
    init_sampler_cache,
    update_sampler_cache,
)
from jax_spin.sampling._mcmc import (
    _mcmc_advance,
    _run_mcmc_chain,
    _run_mcmc_ensemble,
)
from jax_spin.sampling._utils import (
    acc_float_dtype,
    prepare_trajectory_initial_state,
    validate_nonneg_int,
    validate_positive_int,
    validate_temperature,
)
from jax_spin.sampling.specs import _validate_stay_prob


def _validated_stay_probability(stay_prob: float) -> jnp.ndarray:
    stay_prob = _validate_stay_prob(stay_prob)
    dtype = acc_float_dtype()
    if stay_prob == 0.0:
        return jnp.asarray(0.0, dtype=dtype)
    probability = np.asarray(stay_prob, dtype=dtype)
    proposal = np.asarray(1.0, dtype=dtype) - probability
    # The default JAX uniform draws are on a grid with spacing finfo.eps.
    # For non-zero stay_prob, the largest draw must fall outside the proposal interval.
    if not 0.0 < proposal <= 1.0 - np.finfo(dtype).eps:
        raise ValueError(
            f'stay_prob={stay_prob!r} cannot realize both moves and stays in {dtype}'
        )
    return jnp.asarray(probability)


def _metropolis_decision(
    delta_E: jnp.ndarray,
    beta: jnp.ndarray,
    uniform: jnp.ndarray,
    is_clamped: jnp.ndarray,
    stay_prob: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    # Conditional on being in the proposal interval, the scaled draw is uniform.
    proposal_prob = 1.0 - stay_prob
    eligible = ~is_clamped & (uniform < proposal_prob)
    is_zero_temp = jnp.isposinf(beta)
    safe_beta = jnp.where(is_zero_temp, jnp.asarray(1.0, dtype=beta.dtype), beta)
    finite_factor = jnp.exp(jnp.minimum(-safe_beta * delta_E, 0.0))
    accepted = jnp.where(
        is_zero_temp, delta_E <= 0.0, uniform < proposal_prob * finite_factor
    )
    return eligible & accepted, eligible


def _single_site_metropolis_with_accept(
    model: EnergyModel,
    state: jnp.ndarray,
    cache: Any,
    is_clamped: jnp.ndarray,
    beta: jnp.ndarray,
    spin_idx: jnp.ndarray,
    u_accept: jnp.ndarray,
    *,
    stay_prob: jnp.ndarray,
) -> tuple[jnp.ndarray, Any, jnp.ndarray, jnp.ndarray]:
    """Apply one single-spin-flip Metropolis proposal at ``spin_idx`` with cache update."""
    old_spin = state[spin_idx]
    delta_E = old_spin * conditional_logit_cached(model, state, cache, spin_idx)
    accepted, eligible = _metropolis_decision(
        delta_E, beta, u_accept, is_clamped[spin_idx], stay_prob
    )
    new_spin = jax.lax.select(accepted, -old_spin, old_spin)
    delta_spin = new_spin - old_spin
    proposed_state = state.at[spin_idx].set(-old_spin)
    new_state = jax.lax.select(accepted, proposed_state, state)
    next_cache = update_sampler_cache(model, cache, spin_idx, delta_spin)
    return new_state, next_cache, accepted, eligible


def _single_site_metropolis_update_cached(
    model: EnergyModel,
    state: jnp.ndarray,
    cache: Any,
    is_clamped: jnp.ndarray,
    beta: jnp.ndarray,
    spin_idx: jnp.ndarray,
    u_accept: jnp.ndarray,
    *,
    stay_prob: jnp.ndarray,
) -> tuple[jnp.ndarray, Any]:
    """Single-site Metropolis update matching :data:`~jax_spin.sampling._mcmc.SingleSiteStepFn`."""
    new_state, next_cache, _, _ = _single_site_metropolis_with_accept(
        model, state, cache, is_clamped, beta, spin_idx, u_accept, stay_prob=stay_prob
    )
    return new_state, next_cache


def _batched_metropolis_site_update(
    model: EnergyModel,
    states: jnp.ndarray,
    caches: Any,
    is_clamped: jnp.ndarray,
    beta: jnp.ndarray,
    spin_idx: jnp.ndarray,
    u_row: jnp.ndarray,
    v_logit_cached: Any,
    v_update_cache: Any,
    *,
    stay_prob: jnp.ndarray,
) -> tuple[jnp.ndarray, Any]:
    """Apply one Metropolis site proposal at ``spin_idx`` across all parallel chains."""
    del model
    old_spins = states[:, spin_idx]
    delta_E = old_spins * v_logit_cached(states, caches, spin_idx)
    accepted, _ = _metropolis_decision(
        delta_E, beta, u_row, is_clamped[spin_idx], stay_prob
    )
    new_spins = jax.lax.select(accepted, -old_spins, old_spins)
    delta_spins = new_spins - old_spins
    next_states = states.at[:, spin_idx].set(new_spins)
    next_caches = v_update_cache(caches, spin_idx, delta_spins)
    return next_states, next_caches


def _metropolis_chain(
    model: EnergyModel,
    n_steps: int = 100,
    initial_state: jnp.ndarray | None = None,
    temperature: float = 1.0,
    *,
    n_trajectories: int = 1,
    clamp_spins: dict[int, int] | None = None,
    return_trajectory: bool = False,
    sweep_units: bool = True,
    stay_prob: float,
    key: jnp.ndarray,
) -> jnp.ndarray:
    """Run one or more Metropolis-Hastings chains for ``n_steps`` sweeps or proposals."""
    probability = _validated_stay_probability(stay_prob)
    return _run_mcmc_chain(
        model,
        n_steps=n_steps,
        initial_state=initial_state,
        n_trajectories=n_trajectories,
        temperature=temperature,
        clamp_spins=clamp_spins,
        return_trajectory=return_trajectory,
        sweep_units=sweep_units,
        coloring=None,
        key=key,
        site_step_fn=eqx.Partial(
            _single_site_metropolis_update_cached, stay_prob=probability
        ),
        block_sweep_fn=None,
    )


def _metropolis_ensemble(
    model: EnergyModel,
    n_samples_per_chain: int = 1000,
    burn_in: int = 100,
    thinning: int = 2,
    initial_state: jnp.ndarray | None = None,
    temperature: float = 1.0,
    *,
    clamp_spins: dict[int, int] | None = None,
    n_chains: int = 1,
    return_chains: bool = False,
    sweep_units: bool = True,
    stay_prob: float,
    key: jnp.ndarray,
) -> jnp.ndarray:
    """Sample an ensemble of states from one or more Metropolis Markov chains."""
    probability = _validated_stay_probability(stay_prob)
    return _run_mcmc_ensemble(
        model,
        n_samples_per_chain=n_samples_per_chain,
        burn_in=burn_in,
        thinning=thinning,
        initial_state=initial_state,
        temperature=temperature,
        clamp_spins=clamp_spins,
        n_chains=n_chains,
        return_chains=return_chains,
        sweep_units=sweep_units,
        coloring=None,
        key=key,
        site_step_fn=eqx.Partial(
            _single_site_metropolis_update_cached, stay_prob=probability
        ),
        batched_site_step_fn=eqx.Partial(
            _batched_metropolis_site_update, stay_prob=probability
        ),
        block_sweep_fn=None,
    )


@eqx.filter_jit
def _acceptance_rate_core(
    model: EnergyModel,
    initial_state: jnp.ndarray,
    is_clamped: jnp.ndarray,
    beta: jnp.ndarray,
    burn_in: jnp.ndarray,
    n_steps: jnp.ndarray,
    stay_prob: jnp.ndarray,
    key: jnp.ndarray,
    *,
    sweep_units: bool,
) -> jnp.ndarray:
    """JIT-compiled Metropolis acceptance-rate loop with optional burn-in and clamping."""
    n_spins = model.n_spins
    state, key = _mcmc_advance(
        model,
        initial_state,
        is_clamped,
        beta,
        burn_in,
        key,
        sweep_units=sweep_units,
        site_step_fn=eqx.Partial(
            _single_site_metropolis_update_cached, stay_prob=stay_prob
        ),
    )
    zero = jnp.asarray(0, dtype=jnp.int32)

    if sweep_units:

        def sweep_body(
            _sweep_idx: jnp.ndarray,
            carry: tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray],
        ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
            cur_s, n_acc, n_prop, cur_key = carry
            next_key, k_perm, k_u = jax.random.split(cur_key, 3)
            perm = jax.random.permutation(k_perm, n_spins)
            u_vals = jax.random.uniform(k_u, shape=(n_spins,))

            def site_body(
                pos: jnp.ndarray,
                inner: tuple[jnp.ndarray, Any, jnp.ndarray, jnp.ndarray],
            ) -> tuple[jnp.ndarray, Any, jnp.ndarray, jnp.ndarray]:
                s, cache, acc, prop = inner
                new_s, next_cache, accepted, proposed = (
                    _single_site_metropolis_with_accept(
                        model,
                        s,
                        cache,
                        is_clamped,
                        beta,
                        perm[pos],
                        u_vals[pos],
                        stay_prob=stay_prob,
                    )
                )
                return (
                    new_s,
                    next_cache,
                    acc + accepted.astype(jnp.int32),
                    prop + proposed.astype(jnp.int32),
                )

            init_cache = init_sampler_cache(model, cur_s)
            next_state, _, next_acc, next_prop = jax.lax.fori_loop(
                0, n_spins, site_body, (cur_s, init_cache, n_acc, n_prop)
            )
            return next_state, next_acc, next_prop, next_key

        _, n_accepted, n_proposed, _ = jax.lax.fori_loop(
            0, n_steps, sweep_body, (state, zero, zero, key)
        )
    else:
        n_chunks = (n_steps + n_spins - 1) // n_spins

        def chunk_body(
            chunk_idx: jnp.ndarray,
            carry: tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray],
        ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
            cur_s, n_acc, n_prop, cur_key = carry
            init_cache = init_sampler_cache(model, cur_s)
            remaining = n_steps - chunk_idx * n_spins
            chunk_len = jnp.minimum(
                jnp.asarray(n_spins, dtype=n_steps.dtype), remaining
            )

            def step_body(
                _i: jnp.ndarray,
                inner: tuple[jnp.ndarray, Any, jnp.ndarray, jnp.ndarray, jnp.ndarray],
            ) -> tuple[jnp.ndarray, Any, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
                s, cache, acc, prop, k = inner
                next_k, k_idx, k_u = jax.random.split(k, 3)
                spin_idx = jax.random.randint(k_idx, (), 0, n_spins)
                u_accept = jax.random.uniform(k_u, ())
                new_s, next_cache, accepted, proposed = (
                    _single_site_metropolis_with_accept(
                        model,
                        s,
                        cache,
                        is_clamped,
                        beta,
                        spin_idx,
                        u_accept,
                        stay_prob=stay_prob,
                    )
                )
                return (
                    new_s,
                    next_cache,
                    acc + accepted.astype(jnp.int32),
                    prop + proposed.astype(jnp.int32),
                    next_k,
                )

            next_state, _, next_acc, next_prop, next_key = jax.lax.fori_loop(
                0, chunk_len, step_body, (cur_s, init_cache, n_acc, n_prop, cur_key)
            )
            return next_state, next_acc, next_prop, next_key

        _, n_accepted, n_proposed, _ = jax.lax.fori_loop(
            0, n_chunks, chunk_body, (state, zero, zero, key)
        )

    return jnp.where(
        n_proposed > 0,
        n_accepted / jnp.maximum(n_proposed, 1),
        jnp.asarray(0.0, dtype=beta.dtype),
    )


def acceptance_rate(
    model: EnergyModel,
    n_steps: int = 1000,
    *,
    burn_in: int = 0,
    initial_state: jnp.ndarray | None = None,
    clamp_spins: dict[int, int] | None = None,
    temperature: float = 1.0,
    sweep_units: bool = True,
    stay_prob: float = 0.1,
    key: jnp.ndarray,
) -> jnp.ndarray:
    """Measure the fraction of eligible Metropolis proposals accepted.

    ``sweep_units`` sets the units of ``n_steps`` and ``burn_in``. Deliberate
    stays (controlled by ``stay_prob``) and clamped sites are excluded. Returns
    zero if there are no eligible proposals.
    """
    if not isinstance(model, EnergyModel):
        raise TypeError(
            f'model must be an EnergyModel instance, got {type(model).__name__}'
        )
    n_steps_int = validate_positive_int(n_steps, 'n_steps')
    burn_in_int = validate_nonneg_int(burn_in, 'burn_in')
    if not isinstance(sweep_units, bool):
        raise TypeError(f'sweep_units must be a bool, got {type(sweep_units).__name__}')
    probability = _validated_stay_probability(stay_prob)
    beta = validate_temperature(temperature)
    if initial_state is not None and jnp.asarray(initial_state).ndim != 1:
        raise ValueError(
            f'initial_state must be a 1D array of shape ({model.n_spins},), '
            f'got shape {jnp.asarray(initial_state).shape}'
        )

    key, init_key = jax.random.split(key)
    s0, is_clamped, _, _ = prepare_trajectory_initial_state(
        model.n_spins,
        initial_state,
        n_trajectories=1,
        clamp_spins=clamp_spins,
        init_key=init_key,
    )
    return cast(
        jnp.ndarray,
        _acceptance_rate_core(
            model,
            s0,
            is_clamped,
            beta,
            jnp.asarray(burn_in_int, dtype=jnp.int32),
            jnp.asarray(n_steps_int, dtype=jnp.int32),
            probability,
            key,
            sweep_units=sweep_units,
        ),
    )
