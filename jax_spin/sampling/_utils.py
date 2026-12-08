"""Shared validation and preparation utilities for sampling and thermodynamic schedules."""

import numbers

import jax
import jax.numpy as jnp
from jax.typing import DTypeLike

from jax_spin.models import Independent
from jax_spin.models._validation import (
    acc_float_dtype,
    is_traced,
    pack_clamp_spins,
    validate_nonneg_int,
    validate_positive_int,
    validate_temperature,
)
from jax_spin.stats import _validate_binary_spins

__all__ = [
    'acc_float_dtype',
    'base_log_partition',
    'pack_clamp_spins',
    'prepare_ensemble_initial_states',
    'prepare_trajectory_initial_state',
    'resolve_betas',
    'validate_betas_array',
    'validate_betas_spec',
    'validate_initial_state_batch',
    'validate_nonneg_int',
    'validate_positive_int',
    'validate_spin_state',
    'validate_temperature',
    'validate_update_mode',
]


def base_log_partition(base: Independent, acc_dtype: DTypeLike) -> jnp.ndarray:
    """Compute ``base.exact_log_partition()`` directly in ``acc_dtype`` to avoid float32 rounding."""
    h_base = base.h.astype(acc_dtype)
    return jnp.sum(jnp.logaddexp(h_base, -h_base))


def validate_spin_state(
    state: jnp.ndarray,
    *,
    name: str = 'initial_state',
) -> jnp.ndarray:
    """Validate that a spin configuration contains ``{-1, +1}`` values and cast to ``int8``."""
    arr = jnp.asarray(state)
    _validate_binary_spins(arr, eps=1e-6, name=name)
    if jnp.issubdtype(arr.dtype, jnp.floating):
        return jnp.rint(arr).astype(jnp.int8)
    return arr.astype(jnp.int8)


def validate_update_mode(
    update: str,
    *,
    sweep_units: bool,
    owner: str = '',
) -> None:
    """Validate Gibbs update mode and its compatibility with ``sweep_units``."""
    if update not in ('auto', 'sequential', 'block'):
        raise ValueError(
            f"update must be 'auto', 'sequential', or 'block', got {update!r}"
        )
    if update == 'block' and not sweep_units:
        prefix = f"{owner}(update='block')" if owner else "update='block'"
        raise ValueError(f'{prefix} requires sweep_units=True')


def validate_betas_array(
    betas: jnp.ndarray,
    *,
    acc_dtype: DTypeLike | None = None,
) -> jnp.ndarray:
    """Validate a 1D non-decreasing inverse-temperature ladder from ``0.0`` to ``1.0``."""
    raw = jnp.asarray(betas)
    if jnp.issubdtype(raw.dtype, jnp.bool_) or jnp.issubdtype(
        raw.dtype, jnp.complexfloating
    ):
        raise ValueError(f'betas must have a real numeric dtype, got {raw.dtype}')
    betas_arr = raw if acc_dtype is None else raw.astype(acc_dtype)
    if betas_arr.ndim != 1:
        raise ValueError(f'betas must be a 1D array, got shape {betas_arr.shape}')
    if betas_arr.shape[0] < 2:
        raise ValueError(f'betas must have length >= 2, got {betas_arr.shape[0]}')
    if not is_traced(betas_arr):
        with jax.ensure_compile_time_eval():
            if not bool(jnp.all(jnp.isfinite(betas_arr))):
                raise ValueError('betas must contain only finite values')
            if float(betas_arr[0]) != 0.0 or float(betas_arr[-1]) != 1.0:
                raise ValueError(
                    'betas must start at 0.0 and end at 1.0, '
                    f'got betas[0]={float(betas_arr[0])} and betas[-1]={float(betas_arr[-1])}'
                )
            if not bool(jnp.all(jnp.diff(betas_arr) >= 0)):
                raise ValueError('betas must be non-decreasing')
    return betas_arr


def validate_betas_spec(
    betas: jnp.ndarray | None,
    n_betas: int,
) -> jnp.ndarray | None:
    """Validate ``(betas, n_betas)`` on spec construction, normalizing ``betas`` to an array."""
    if betas is None:
        if (
            isinstance(n_betas, bool)
            or not isinstance(n_betas, numbers.Integral)
            or n_betas < 2
        ):
            raise ValueError(f'n_betas must be >= 2, got {n_betas!r}')
        return None
    return validate_betas_array(betas)


def resolve_betas(
    betas: jnp.ndarray | None,
    n_betas: int,
    acc_dtype: DTypeLike,
) -> jnp.ndarray:
    """Validate or construct a 1D inverse-temperature schedule in ``acc_dtype``."""
    if betas is None:
        validate_betas_spec(None, n_betas)
        return jnp.linspace(0.0, 1.0, int(n_betas), dtype=acc_dtype)
    return validate_betas_array(betas, acc_dtype=acc_dtype)


def validate_initial_state_batch(
    initial_state: jnp.ndarray,
    *,
    n_batch: int,
    n_spins: int,
    batch_name: str = 'n_chains',
) -> jnp.ndarray:
    """Validate a 1D ``(N,)`` or 2D ``(n_batch, N)`` initial state and return ``(n_batch, N)`` int8."""
    arr = jnp.asarray(initial_state)
    if arr.ndim == 1:
        if arr.shape != (n_spins,):
            raise ValueError(
                f'1D initial_state must have shape ({n_spins},), got {arr.shape}'
            )
        return jnp.broadcast_to(validate_spin_state(arr), (n_batch, n_spins))
    if arr.ndim == 2:
        if arr.shape != (n_batch, n_spins):
            raise ValueError(
                f'2D initial_state must have shape ({n_batch}, {n_spins}), got {arr.shape}'
            )
        return validate_spin_state(arr)
    raise ValueError(
        f'initial_state must be None, 1D (n_spins,), or 2D ({batch_name}, n_spins); '
        f'got shape {arr.shape}'
    )


def prepare_ensemble_initial_states(
    n_spins: int,
    initial_state: jnp.ndarray | None,
    *,
    n_chains: int,
    clamp_spins: dict[int, int] | None,
    key: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Validate and prepare ``(init_states, chain_keys, is_clamped)`` for multi-chain MCMC."""
    is_clamped, clamped_values = pack_clamp_spins(n_spins, clamp_spins)
    chain_keys = jax.random.split(key, n_chains)
    if initial_state is None:
        split_keys = jax.vmap(lambda k: jax.random.split(k, 2))(chain_keys)
        chain_keys = split_keys[:, 0]
        init_keys = split_keys[:, 1]
        init_states = jax.vmap(
            lambda k: (2 * jax.random.bernoulli(k, p=0.5, shape=(n_spins,)) - 1).astype(
                jnp.int8
            )
        )(init_keys)
    else:
        init_states = validate_initial_state_batch(
            initial_state, n_batch=n_chains, n_spins=n_spins, batch_name='n_chains'
        )
    if clamp_spins is not None:
        init_states = jnp.where(is_clamped, clamped_values, init_states)
    return init_states, chain_keys, is_clamped


def prepare_trajectory_initial_state(
    n_spins: int,
    initial_state: jnp.ndarray | None,
    *,
    n_trajectories: int,
    clamp_spins: dict[int, int] | None,
    init_key: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, bool]:
    """Validate and prepare ``(s0, is_clamped, clamped_values, batched)`` for chain rollouts."""
    is_clamped, clamped_values = pack_clamp_spins(n_spins, clamp_spins)
    if initial_state is None:
        batched = n_trajectories > 1
        init_shape = (n_trajectories, n_spins) if batched else (n_spins,)
        draws = jax.random.bernoulli(init_key, 0.5, shape=init_shape)
        s0 = jnp.where(draws, jnp.int8(1), jnp.int8(-1))
    else:
        raw_init = jnp.asarray(initial_state)
        if raw_init.ndim == 1:
            if raw_init.shape[0] != n_spins:
                raise ValueError(
                    f'1D initial_state must have length {n_spins}, got {raw_init.shape}'
                )
            batched = n_trajectories > 1
            s_init = validate_spin_state(raw_init, name='initial_state')
            s0 = (
                jnp.broadcast_to(s_init, (n_trajectories, n_spins))
                if batched
                else s_init
            )
        elif raw_init.ndim == 2:
            if raw_init.shape[0] < 1 or raw_init.shape[1] != n_spins:
                raise ValueError(
                    f'2D initial_state must have shape (B >= 1, {n_spins}), got {raw_init.shape}'
                )
            if n_trajectories != 1 and n_trajectories != raw_init.shape[0]:
                raise ValueError(
                    f'initial_state has {raw_init.shape[0]} trajectories, '
                    f'but n_trajectories={n_trajectories}'
                )
            batched = True
            s0 = validate_spin_state(raw_init, name='initial_state')
        else:
            raise ValueError(
                f'initial_state must be 1D (N,) or 2D (B, N), got shape {raw_init.shape}'
            )
    if clamp_spins is not None:
        s0 = jnp.where(is_clamped, clamped_values, s0)
    return s0, is_clamped, clamped_values, batched
