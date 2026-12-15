"""Gibbs (Glauber) sampling kernels for binary energy models."""

from typing import Any

import jax
import jax.numpy as jnp

from jax_spin.models import EnergyModel
from jax_spin.models._sampler import (
    conditional_logit_cached,
    update_sampler_cache,
)
from jax_spin.models._validation import gibbs_plus_prob
from jax_spin.sampling._coloring import Coloring, resolve_coloring
from jax_spin.sampling._mcmc import (
    _mcmc_advance,
    _mcmc_ensemble_core,
    _run_mcmc_chain,
    _run_mcmc_ensemble,
)
from jax_spin.sampling._utils import validate_update_mode
from jax_spin.sampling.specs import GibbsUpdateMode


def _resolve_gibbs_coloring(
    model: EnergyModel,
    *,
    update: GibbsUpdateMode,
    sweep_units: bool,
) -> Coloring | None:
    """Validate ``update`` mode and resolve host-side block coloring when applicable."""
    validate_update_mode(update, sweep_units=sweep_units)
    if update == 'sequential' or not sweep_units:
        return None
    coloring = resolve_coloring(model)
    if update == 'block' and coloring is None:
        raise ValueError(
            f'{type(model).__name__} does not support parallel block Gibbs updates; '
            "use update='sequential' or update='auto'."
        )
    return coloring


def _gibbs_block_sweep(
    model: EnergyModel,
    state: jnp.ndarray,
    coloring: Coloring,
    is_clamped: jnp.ndarray,
    beta: jnp.ndarray,
    key: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Perform one exact colored parallel block Gibbs sweep."""
    n_spins = model.n_spins
    n_colors, max_block = coloring.block_indices.shape
    ones = jnp.ones((max_block,), dtype=state.dtype)
    neg_ones = -ones

    next_key, k_perm, k_u = jax.random.split(key, 3)
    color_order = jax.random.permutation(k_perm, n_colors)
    u_all = jax.random.uniform(k_u, shape=(n_colors, max_block))

    def color_body(pos: jnp.ndarray, s: jnp.ndarray) -> jnp.ndarray:
        c = color_order[pos]
        raw_idxs = coloring.block_indices[c]
        mask = coloring.block_mask[c]
        safe_idxs = jnp.where(mask, raw_idxs, 0)
        valid = mask & (~is_clamped[safe_idxs])
        logits = jax.vmap(lambda idx: model.conditional_logit(s, idx))(safe_idxs)
        p_plus = gibbs_plus_prob(logits, beta)
        proposed = jax.lax.select(u_all[pos] < p_plus, ones, neg_ones)
        write_idxs = jnp.where(valid, raw_idxs, n_spins)
        return s.at[write_idxs].set(proposed, mode='drop')

    next_state = jax.lax.fori_loop(0, n_colors, color_body, state)
    return next_state, next_key


def _single_site_gibbs_update_cached(
    model: EnergyModel,
    state: jnp.ndarray,
    cache: Any,
    is_clamped: jnp.ndarray,
    beta: jnp.ndarray,
    spin_idx: jnp.ndarray,
    u_flip: jnp.ndarray,
) -> tuple[jnp.ndarray, Any]:
    """Apply one Glauber single-site update at ``spin_idx`` with incremental cache update."""
    should_update = ~is_clamped[spin_idx]
    old_spin = state[spin_idx]
    p_plus = gibbs_plus_prob(
        conditional_logit_cached(model, state, cache, spin_idx), beta
    )
    proposed_spin = jax.lax.select(
        u_flip < p_plus, jnp.asarray(1, state.dtype), jnp.asarray(-1, state.dtype)
    )
    new_spin = jax.lax.select(should_update, proposed_spin, old_spin)
    delta_spin = new_spin - old_spin
    next_state = jax.lax.select(should_update, state.at[spin_idx].set(new_spin), state)
    next_cache = update_sampler_cache(model, cache, spin_idx, delta_spin)
    return next_state, next_cache


def _batched_gibbs_site_update(
    model: EnergyModel,
    states: jnp.ndarray,
    caches: Any,
    is_clamped: jnp.ndarray,
    beta: jnp.ndarray,
    spin_idx: jnp.ndarray,
    u_row: jnp.ndarray,
    v_logit_cached: Any,
    v_update_cache: Any,
) -> tuple[jnp.ndarray, Any]:
    """Apply one Glauber site update at ``spin_idx`` across all parallel chains."""
    del model
    n_chains = states.shape[0]
    ones = jnp.ones((n_chains,), dtype=states.dtype)
    neg_ones = -ones
    should_update = ~is_clamped[spin_idx]
    old_spins = states[:, spin_idx]
    logits = v_logit_cached(states, caches, spin_idx)
    p_plus = gibbs_plus_prob(logits, beta)
    proposed = jax.lax.select(u_row < p_plus, ones, neg_ones)
    new_spins = jax.lax.select(
        jnp.broadcast_to(should_update, (n_chains,)), proposed, old_spins
    )
    delta_spins = new_spins - old_spins
    next_states = jax.lax.select(
        should_update, states.at[:, spin_idx].set(new_spins), states
    )
    next_caches = v_update_cache(caches, spin_idx, delta_spins)
    return next_states, next_caches


def _gibbs_advance(
    model: EnergyModel,
    state: jnp.ndarray,
    is_clamped: jnp.ndarray,
    beta: jnp.ndarray,
    n_steps: jnp.ndarray,
    key: jnp.ndarray,
    *,
    sweep_units: bool,
    coloring: Coloring | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Advance a single Gibbs chain by a traced ``n_steps`` without storing a trajectory."""
    return _mcmc_advance(
        model,
        state,
        is_clamped,
        beta,
        n_steps,
        key,
        sweep_units=sweep_units,
        site_step_fn=_single_site_gibbs_update_cached,
        coloring=coloring,
        block_sweep_fn=_gibbs_block_sweep,
    )


def _gibbs_ensemble_core(
    model: EnergyModel,
    init_states: jnp.ndarray,
    chain_keys: jnp.ndarray,
    is_clamped: jnp.ndarray,
    beta: jnp.ndarray,
    burn_in: jnp.ndarray,
    thinning: jnp.ndarray,
    coloring: Coloring | None = None,
    *,
    n_samples_per_chain: int,
    sweep_units: bool,
) -> jnp.ndarray:
    """JIT-compiled multi-chain Gibbs ensemble returning ``(n_chains, n_samples_per_chain, N)``."""
    return _mcmc_ensemble_core(
        model,
        init_states,
        chain_keys,
        is_clamped,
        beta,
        burn_in,
        thinning,
        coloring,
        n_samples_per_chain=n_samples_per_chain,
        sweep_units=sweep_units,
        site_step_fn=_single_site_gibbs_update_cached,
        batched_site_step_fn=_batched_gibbs_site_update,
        block_sweep_fn=_gibbs_block_sweep,
    )


def _gibbs_chain(
    model: EnergyModel,
    n_steps: int = 100,
    initial_state: jnp.ndarray | None = None,
    temperature: float = 1.0,
    *,
    n_trajectories: int = 1,
    clamp_spins: dict[int, int] | None = None,
    return_trajectory: bool = False,
    sweep_units: bool = True,
    update: GibbsUpdateMode = 'auto',
    key: jnp.ndarray,
) -> jnp.ndarray:
    """Run one or more Gibbs chains for ``n_steps`` sweeps or single-site updates."""
    coloring = _resolve_gibbs_coloring(model, update=update, sweep_units=sweep_units)
    return _run_mcmc_chain(
        model,
        n_steps=n_steps,
        initial_state=initial_state,
        n_trajectories=n_trajectories,
        temperature=temperature,
        clamp_spins=clamp_spins,
        return_trajectory=return_trajectory,
        sweep_units=sweep_units,
        coloring=coloring,
        key=key,
        site_step_fn=_single_site_gibbs_update_cached,
        block_sweep_fn=_gibbs_block_sweep,
    )


def _gibbs_ensemble(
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
    update: GibbsUpdateMode = 'auto',
    key: jnp.ndarray,
) -> jnp.ndarray:
    """Sample an ensemble of states from one or more Gibbs Markov chains with thinning."""
    coloring = _resolve_gibbs_coloring(model, update=update, sweep_units=sweep_units)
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
        coloring=coloring,
        key=key,
        site_step_fn=_single_site_gibbs_update_cached,
        batched_site_step_fn=_batched_gibbs_site_update,
        block_sweep_fn=_gibbs_block_sweep,
    )
