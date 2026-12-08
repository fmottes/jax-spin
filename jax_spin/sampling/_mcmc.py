"""Shared JIT-compiled MCMC execution engine for Gibbs and Metropolis samplers."""

import functools
from collections.abc import Callable
from typing import Any, cast

import equinox as eqx
import jax
import jax.numpy as jnp

from jax_spin.models import EnergyModel
from jax_spin.models._sampler import (
    conditional_logit_cached,
    init_sampler_cache,
    update_sampler_cache,
)
from jax_spin.sampling._coloring import Coloring
from jax_spin.sampling._utils import (
    prepare_ensemble_initial_states,
    prepare_trajectory_initial_state,
    validate_nonneg_int,
    validate_positive_int,
    validate_temperature,
)

SingleSiteStepFn = Callable[
    [
        EnergyModel,
        jnp.ndarray,
        Any,
        jnp.ndarray,
        jnp.ndarray,
        jnp.ndarray,
        jnp.ndarray,
    ],
    tuple[jnp.ndarray, Any],
]

BatchedSiteStepFn = Callable[
    [
        EnergyModel,
        jnp.ndarray,
        Any,
        jnp.ndarray,
        jnp.ndarray,
        jnp.ndarray,
        jnp.ndarray,
        Any,
        Any,
    ],
    tuple[jnp.ndarray, Any],
]

BlockSweepFn = Callable[
    [EnergyModel, jnp.ndarray, Coloring, jnp.ndarray, jnp.ndarray, jnp.ndarray],
    tuple[jnp.ndarray, jnp.ndarray],
]


def _sequential_sweep(
    model: EnergyModel,
    state: jnp.ndarray,
    is_clamped: jnp.ndarray,
    beta: jnp.ndarray,
    key: jnp.ndarray,
    *,
    site_step_fn: SingleSiteStepFn,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Perform one random-permutation sequential sweep over all ``n_spins`` sites."""
    n_spins = model.n_spins
    next_key, k_perm, k_u = jax.random.split(key, 3)
    perm = jax.random.permutation(k_perm, n_spins)
    u_vals = jax.random.uniform(k_u, shape=(n_spins,))
    init_cache = init_sampler_cache(model, state)

    def site_body(
        pos: jnp.ndarray,
        inner: tuple[jnp.ndarray, Any],
    ) -> tuple[jnp.ndarray, Any]:
        s, cache = inner
        return site_step_fn(model, s, cache, is_clamped, beta, perm[pos], u_vals[pos])

    next_state, _ = jax.lax.fori_loop(0, n_spins, site_body, (state, init_cache))
    return next_state, next_key


def _shared_sweep_step(
    model: EnergyModel,
    states: jnp.ndarray,
    is_clamped: jnp.ndarray,
    beta: jnp.ndarray,
    key: jnp.ndarray,
    *,
    batched_site_step_fn: BatchedSiteStepFn,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Perform one shared-permutation sweep across ``n_chains`` chains simultaneously."""
    n_chains, n_spins = states.shape
    v_init_cache = jax.vmap(functools.partial(init_sampler_cache, model))
    v_logit_cached = jax.vmap(
        functools.partial(conditional_logit_cached, model), in_axes=(0, 0, None)
    )
    v_update_cache = jax.vmap(
        functools.partial(update_sampler_cache, model), in_axes=(0, None, 0)
    )

    next_key, k_perm, k_u = jax.random.split(key, 3)
    perm = jax.random.permutation(k_perm, n_spins)
    u_vals = jax.random.uniform(k_u, shape=(n_spins, n_chains))
    init_caches = v_init_cache(states)

    def site_body(
        pos: jnp.ndarray,
        inner: tuple[jnp.ndarray, Any],
    ) -> tuple[jnp.ndarray, Any]:
        s, caches = inner
        return batched_site_step_fn(
            model,
            s,
            caches,
            is_clamped,
            beta,
            perm[pos],
            u_vals[pos],
            v_logit_cached,
            v_update_cache,
        )

    next_states, _ = jax.lax.fori_loop(0, n_spins, site_body, (states, init_caches))
    return next_states, next_key


def _shared_sweep_advance(
    model: EnergyModel,
    states: jnp.ndarray,
    is_clamped: jnp.ndarray,
    beta: jnp.ndarray,
    n_steps: jnp.ndarray,
    key: jnp.ndarray,
    *,
    batched_site_step_fn: BatchedSiteStepFn,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Advance ``n_chains`` chains by ``n_steps`` shared-permutation sweeps."""

    def sweep_body(
        _sweep_idx: jnp.ndarray,
        carry: tuple[jnp.ndarray, jnp.ndarray],
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        cur_states, cur_key = carry
        return _shared_sweep_step(
            model,
            cur_states,
            is_clamped,
            beta,
            cur_key,
            batched_site_step_fn=batched_site_step_fn,
        )

    return cast(
        tuple[jnp.ndarray, jnp.ndarray],
        jax.lax.fori_loop(0, n_steps, sweep_body, (states, key)),
    )


def _mcmc_advance(
    model: EnergyModel,
    state: jnp.ndarray,
    is_clamped: jnp.ndarray,
    beta: jnp.ndarray,
    n_steps: jnp.ndarray,
    key: jnp.ndarray,
    *,
    sweep_units: bool,
    site_step_fn: SingleSiteStepFn,
    coloring: Coloring | None = None,
    block_sweep_fn: BlockSweepFn | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Advance a single MCMC chain by a traced ``n_steps`` in ``O(1)`` memory."""
    if sweep_units and coloring is not None:
        assert block_sweep_fn is not None

        def block_body(
            _sweep_idx: jnp.ndarray,
            carry: tuple[jnp.ndarray, jnp.ndarray],
        ) -> tuple[jnp.ndarray, jnp.ndarray]:
            cur_state, cur_key = carry
            return block_sweep_fn(model, cur_state, coloring, is_clamped, beta, cur_key)

        return cast(
            tuple[jnp.ndarray, jnp.ndarray],
            jax.lax.fori_loop(0, n_steps, block_body, (state, key)),
        )

    n_spins = model.n_spins

    if sweep_units:

        def sweep_body(
            _sweep_idx: jnp.ndarray,
            carry: tuple[jnp.ndarray, jnp.ndarray],
        ) -> tuple[jnp.ndarray, jnp.ndarray]:
            cur_state, cur_key = carry
            return _sequential_sweep(
                model, cur_state, is_clamped, beta, cur_key, site_step_fn=site_step_fn
            )

        return cast(
            tuple[jnp.ndarray, jnp.ndarray],
            jax.lax.fori_loop(0, n_steps, sweep_body, (state, key)),
        )

    n_chunks = (n_steps + n_spins - 1) // n_spins

    def chunk_body(
        chunk_idx: jnp.ndarray,
        carry: tuple[jnp.ndarray, jnp.ndarray],
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        cur_state, cur_key = carry
        init_cache = init_sampler_cache(model, cur_state)
        remaining = n_steps - chunk_idx * n_spins
        chunk_len = jnp.minimum(jnp.asarray(n_spins, dtype=n_steps.dtype), remaining)

        def step_body(
            _step_idx: jnp.ndarray,
            inner: tuple[jnp.ndarray, Any, jnp.ndarray],
        ) -> tuple[jnp.ndarray, Any, jnp.ndarray]:
            s, cache, k = inner
            next_k, k_idx, k_u = jax.random.split(k, 3)
            spin_idx = jax.random.randint(k_idx, (), 0, n_spins)
            u_val = jax.random.uniform(k_u, ())
            next_s, next_cache = site_step_fn(
                model, s, cache, is_clamped, beta, spin_idx, u_val
            )
            return next_s, next_cache, next_k

        next_state, _, next_key = jax.lax.fori_loop(
            0, chunk_len, step_body, (cur_state, init_cache, cur_key)
        )
        return next_state, next_key

    return cast(
        tuple[jnp.ndarray, jnp.ndarray],
        jax.lax.fori_loop(0, n_chunks, chunk_body, (state, key)),
    )


@eqx.filter_jit
def _mcmc_chain_final(
    model: EnergyModel,
    initial_state: jnp.ndarray,
    is_clamped: jnp.ndarray,
    beta: jnp.ndarray,
    n_steps: jnp.ndarray,
    key: jnp.ndarray,
    coloring: Coloring | None,
    *,
    sweep_units: bool,
    batched: bool,
    site_step_fn: SingleSiteStepFn,
    block_sweep_fn: BlockSweepFn | None,
) -> jnp.ndarray:
    """Advance one or more chains by ``n_steps`` and return only the final state(s)."""
    if batched:
        n_traj = initial_state.shape[0]
        traj_keys = jax.random.split(key, n_traj)
        return cast(
            jnp.ndarray,
            jax.vmap(
                lambda s, k: _mcmc_advance(
                    model,
                    s,
                    is_clamped,
                    beta,
                    n_steps,
                    k,
                    sweep_units=sweep_units,
                    site_step_fn=site_step_fn,
                    coloring=coloring,
                    block_sweep_fn=block_sweep_fn,
                )[0]
            )(initial_state, traj_keys),
        )

    final_state, _ = _mcmc_advance(
        model,
        initial_state,
        is_clamped,
        beta,
        n_steps,
        key,
        sweep_units=sweep_units,
        site_step_fn=site_step_fn,
        coloring=coloring,
        block_sweep_fn=block_sweep_fn,
    )
    return final_state


@eqx.filter_jit
def _mcmc_chain_trajectory(
    model: EnergyModel,
    initial_state: jnp.ndarray,
    is_clamped: jnp.ndarray,
    beta: jnp.ndarray,
    key: jnp.ndarray,
    coloring: Coloring | None,
    *,
    n_steps: int,
    sweep_units: bool,
    batched: bool,
    site_step_fn: SingleSiteStepFn,
    block_sweep_fn: BlockSweepFn | None,
) -> jnp.ndarray:
    """Record 1 snapshot per sweep/step including ``s(0)`` at index 0."""
    n_spins = model.n_spins

    def _single_trajectory(init_s: jnp.ndarray, init_k: jnp.ndarray) -> jnp.ndarray:
        if sweep_units:
            if coloring is not None:
                assert block_sweep_fn is not None

                def block_scan_step(
                    carry: tuple[jnp.ndarray, jnp.ndarray],
                    _unused: None,
                ) -> tuple[tuple[jnp.ndarray, jnp.ndarray], jnp.ndarray]:
                    cur_s, cur_k = carry
                    next_s, next_k = block_sweep_fn(
                        model, cur_s, coloring, is_clamped, beta, cur_k
                    )
                    return (next_s, next_k), next_s

                _, states = jax.lax.scan(
                    block_scan_step, (init_s, init_k), xs=None, length=n_steps
                )
            else:

                def sweep_scan_step(
                    carry: tuple[jnp.ndarray, jnp.ndarray],
                    _unused: None,
                ) -> tuple[tuple[jnp.ndarray, jnp.ndarray], jnp.ndarray]:
                    cur_s, cur_k = carry
                    next_s, next_k = _sequential_sweep(
                        model, cur_s, is_clamped, beta, cur_k, site_step_fn=site_step_fn
                    )
                    return (next_s, next_k), next_s

                _, states = jax.lax.scan(
                    sweep_scan_step, (init_s, init_k), xs=None, length=n_steps
                )
            return jnp.concatenate([init_s[None, :], states], axis=0)

        init_cache = init_sampler_cache(model, init_s)

        def site_scan_step(
            carry: tuple[jnp.ndarray, Any, jnp.ndarray],
            step_idx: jnp.ndarray,
        ) -> tuple[tuple[jnp.ndarray, Any, jnp.ndarray], jnp.ndarray]:
            cur_s, cur_cache, cur_k = carry
            should_refresh = (step_idx > 0) & ((step_idx % n_spins) == 0)
            refreshed_cache = jax.lax.cond(
                should_refresh,
                lambda s: init_sampler_cache(model, s),
                lambda _: cur_cache,
                cur_s,
            )
            next_k, k_idx, k_u = jax.random.split(cur_k, 3)
            spin_idx = jax.random.randint(k_idx, (), 0, n_spins)
            u_val = jax.random.uniform(k_u, ())
            next_s, next_cache = site_step_fn(
                model, cur_s, refreshed_cache, is_clamped, beta, spin_idx, u_val
            )
            return (next_s, next_cache, next_k), next_s

        _, states = jax.lax.scan(
            site_scan_step,
            (init_s, init_cache, init_k),
            jnp.arange(n_steps, dtype=jnp.int32),
        )
        return jnp.concatenate([init_s[None, :], states], axis=0)

    if batched:
        traj_keys = jax.random.split(key, initial_state.shape[0])
        return cast(jnp.ndarray, jax.vmap(_single_trajectory)(initial_state, traj_keys))
    return _single_trajectory(initial_state, key)


@eqx.filter_jit
def _mcmc_ensemble_core(
    model: EnergyModel,
    init_states: jnp.ndarray,
    chain_keys: jnp.ndarray,
    is_clamped: jnp.ndarray,
    beta: jnp.ndarray,
    burn_in: jnp.ndarray,
    thinning: jnp.ndarray,
    coloring: Coloring | None,
    *,
    n_samples_per_chain: int,
    sweep_units: bool,
    site_step_fn: SingleSiteStepFn,
    batched_site_step_fn: BatchedSiteStepFn,
    block_sweep_fn: BlockSweepFn | None,
) -> jnp.ndarray:
    """JIT-compiled multi-chain MCMC ensemble returning ``(n_chains, n_samples_per_chain, N)``."""
    if sweep_units and coloring is None and init_states.shape[0] > 1:
        ensemble_key = chain_keys[0]
        states, ensemble_key = _shared_sweep_advance(
            model,
            init_states,
            is_clamped,
            beta,
            burn_in,
            ensemble_key,
            batched_site_step_fn=batched_site_step_fn,
        )

        def collect_shared(
            carry: tuple[jnp.ndarray, jnp.ndarray],
            _unused: None,
        ) -> tuple[tuple[jnp.ndarray, jnp.ndarray], jnp.ndarray]:
            cur_states, cur_key = carry
            next_states, next_key = _shared_sweep_advance(
                model,
                cur_states,
                is_clamped,
                beta,
                thinning,
                cur_key,
                batched_site_step_fn=batched_site_step_fn,
            )
            return (next_states, next_key), next_states

        _, samples_tc = jax.lax.scan(
            collect_shared,
            (states, ensemble_key),
            xs=None,
            length=n_samples_per_chain,
        )
        return cast(jnp.ndarray, jnp.swapaxes(samples_tc, 0, 1))

    def _single_chain(chain_init: jnp.ndarray, chain_key: jnp.ndarray) -> jnp.ndarray:
        state, chain_key = _mcmc_advance(
            model,
            chain_init,
            is_clamped,
            beta,
            burn_in,
            chain_key,
            sweep_units=sweep_units,
            site_step_fn=site_step_fn,
            coloring=coloring,
            block_sweep_fn=block_sweep_fn,
        )

        def collect_step(
            carry: tuple[jnp.ndarray, jnp.ndarray],
            _unused: None,
        ) -> tuple[tuple[jnp.ndarray, jnp.ndarray], jnp.ndarray]:
            cur_state, cur_key = carry
            next_state, next_key = _mcmc_advance(
                model,
                cur_state,
                is_clamped,
                beta,
                thinning,
                cur_key,
                sweep_units=sweep_units,
                site_step_fn=site_step_fn,
                coloring=coloring,
                block_sweep_fn=block_sweep_fn,
            )
            return (next_state, next_key), next_state

        _, samples = jax.lax.scan(
            collect_step, (state, chain_key), xs=None, length=n_samples_per_chain
        )
        return cast(jnp.ndarray, samples)

    return cast(jnp.ndarray, jax.vmap(_single_chain)(init_states, chain_keys))


def _run_mcmc_chain(
    model: EnergyModel,
    *,
    n_steps: int,
    initial_state: jnp.ndarray | None,
    n_trajectories: int,
    temperature: float,
    clamp_spins: dict[int, int] | None,
    return_trajectory: bool,
    sweep_units: bool,
    coloring: Coloring | None,
    key: jnp.ndarray,
    site_step_fn: SingleSiteStepFn,
    block_sweep_fn: BlockSweepFn | None,
) -> jnp.ndarray:
    """Validate arguments and run single or batched MCMC chain rollout."""
    n_steps_int = validate_nonneg_int(n_steps, 'n_steps')
    n_traj_int = validate_positive_int(n_trajectories, 'n_trajectories')
    beta = validate_temperature(temperature)

    key, init_key = jax.random.split(key)
    s0, is_clamped, _, batched = prepare_trajectory_initial_state(
        model.n_spins,
        initial_state,
        n_trajectories=n_traj_int,
        clamp_spins=clamp_spins,
        init_key=init_key,
    )

    if n_steps_int == 0:
        if return_trajectory:
            return s0[:, None, :] if batched else s0[None, :]
        return s0

    if return_trajectory:
        return cast(
            jnp.ndarray,
            _mcmc_chain_trajectory(
                model,
                s0,
                is_clamped,
                beta,
                key,
                coloring,
                n_steps=n_steps_int,
                sweep_units=sweep_units,
                batched=batched,
                site_step_fn=site_step_fn,
                block_sweep_fn=block_sweep_fn,
            ),
        )
    return cast(
        jnp.ndarray,
        _mcmc_chain_final(
            model,
            s0,
            is_clamped,
            beta,
            jnp.asarray(n_steps_int, dtype=jnp.int32),
            key,
            coloring,
            sweep_units=sweep_units,
            batched=batched,
            site_step_fn=site_step_fn,
            block_sweep_fn=block_sweep_fn,
        ),
    )


def _run_mcmc_ensemble(
    model: EnergyModel,
    *,
    n_samples_per_chain: int,
    burn_in: int,
    thinning: int,
    initial_state: jnp.ndarray | None,
    temperature: float,
    clamp_spins: dict[int, int] | None,
    n_chains: int,
    return_chains: bool,
    sweep_units: bool,
    coloring: Coloring | None,
    key: jnp.ndarray,
    site_step_fn: SingleSiteStepFn,
    batched_site_step_fn: BatchedSiteStepFn,
    block_sweep_fn: BlockSweepFn | None,
) -> jnp.ndarray:
    """Validate arguments and sample a multi-chain MCMC ensemble."""
    n_chains_int = validate_positive_int(n_chains, 'n_chains')
    n_spc_int = validate_positive_int(n_samples_per_chain, 'n_samples_per_chain')
    burn_in_int = validate_nonneg_int(burn_in, 'burn_in')
    thinning_int = validate_positive_int(thinning, 'thinning')
    beta = validate_temperature(temperature)

    init_states, chain_keys, is_clamped = prepare_ensemble_initial_states(
        model.n_spins,
        initial_state,
        n_chains=n_chains_int,
        clamp_spins=clamp_spins,
        key=key,
    )
    samples = cast(
        jnp.ndarray,
        _mcmc_ensemble_core(
            model,
            init_states,
            chain_keys,
            is_clamped,
            beta,
            jnp.asarray(burn_in_int, dtype=jnp.int32),
            jnp.asarray(thinning_int, dtype=jnp.int32),
            coloring,
            n_samples_per_chain=n_spc_int,
            sweep_units=sweep_units,
            site_step_fn=site_step_fn,
            batched_site_step_fn=batched_site_step_fn,
            block_sweep_fn=block_sweep_fn,
        ),
    )
    if return_chains:
        return samples
    return samples.reshape(n_chains_int * n_spc_int, model.n_spins)
