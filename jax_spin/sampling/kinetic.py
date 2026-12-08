"""JIT-compiled synchronous rollout kernels for :class:`~jax_spin.models.KineticModel`."""

from typing import cast

import equinox as eqx
import jax
import jax.numpy as jnp

from jax_spin.models._validation import (
    validate_nonneg_int,
    validate_positive_int,
)
from jax_spin.models.base import KineticModel, _kinetic_draw_next
from jax_spin.sampling._utils import (
    prepare_trajectory_initial_state,
    validate_temperature,
)


@eqx.filter_jit
def _kinetic_trajectory_scan(
    model: KineticModel,
    s0: jnp.ndarray,
    key: jnp.ndarray,
    beta: jnp.ndarray,
    is_clamped: jnp.ndarray,
    clamped_values: jnp.ndarray,
    n_steps: int,
) -> jnp.ndarray:
    """JIT-compiled synchronous Markov rollout over any :class:`KineticModel`."""

    def scan_step(
        carry: tuple[jnp.ndarray, jnp.ndarray],
        _unused: None,
    ) -> tuple[tuple[jnp.ndarray, jnp.ndarray], jnp.ndarray]:
        state, cur_key = carry
        next_key, step_key = jax.random.split(cur_key)
        next_state = _kinetic_draw_next(
            model, state, beta, is_clamped, clamped_values, step_key
        )
        return (next_state, next_key), next_state

    _, states = jax.lax.scan(scan_step, (s0, key), xs=None, length=n_steps)
    return states


@eqx.filter_jit
def _kinetic_advance_loop(
    model: KineticModel,
    s0: jnp.ndarray,
    key: jnp.ndarray,
    beta: jnp.ndarray,
    is_clamped: jnp.ndarray,
    clamped_values: jnp.ndarray,
    n_steps: jnp.ndarray,
) -> jnp.ndarray:
    """Advance any :class:`KineticModel` by ``n_steps`` in ``O(1)`` memory."""

    def body(
        _step: jnp.ndarray,
        carry: tuple[jnp.ndarray, jnp.ndarray],
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        state, cur_key = carry
        next_key, step_key = jax.random.split(cur_key)
        next_state = _kinetic_draw_next(
            model, state, beta, is_clamped, clamped_values, step_key
        )
        return next_state, next_key

    final_state, _ = jax.lax.fori_loop(0, n_steps, body, (s0, key))
    return cast(jnp.ndarray, final_state)


def _kinetic_evolve(
    model: KineticModel,
    n_steps: int,
    initial_state: jnp.ndarray | None = None,
    *,
    n_trajectories: int = 1,
    temperature: float = 1.0,
    clamp_spins: dict[int, int] | None = None,
    return_trajectory: bool = False,
    key: jnp.ndarray,
) -> jnp.ndarray:
    """Advance or record exact synchronous Markov trajectory(ies) for ``KineticModel``."""
    n_steps_int = validate_nonneg_int(n_steps, 'n_steps')
    n_traj_int = validate_positive_int(n_trajectories, 'n_trajectories')
    beta = validate_temperature(temperature)

    key, init_key = jax.random.split(key)
    s0, is_clamped, clamped_values, batched = prepare_trajectory_initial_state(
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

    if not return_trajectory:
        return cast(
            jnp.ndarray,
            _kinetic_advance_loop(
                model,
                s0,
                key,
                beta,
                is_clamped,
                clamped_values,
                jnp.asarray(n_steps_int, dtype=jnp.int32),
            ),
        )

    states = cast(
        jnp.ndarray,
        _kinetic_trajectory_scan(
            model, s0, key, beta, is_clamped, clamped_values, n_steps_int
        ),
    )
    if batched:
        return jnp.concatenate([s0[:, None, :], jnp.swapaxes(states, 0, 1)], axis=1)
    return jnp.concatenate([s0[None, :], states], axis=0)
