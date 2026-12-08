"""Unified partition-function and likelihood evaluation verbs."""

import numbers
from typing import overload

import equinox as eqx
import jax
import jax.numpy as jnp

from jax_spin.estimation._protocols import HasLogZ
from jax_spin.estimation.ais import AIS, AISResult, _ais_log_partition
from jax_spin.estimation.exact import (
    Exact,
    ExactLogZResult,
    _exact_log_mass,
    _exact_log_partition,
    _validate_chunk_size,
)
from jax_spin.estimation.thermodynamic import PTLogZResult, log_partition_from_pt
from jax_spin.models import EnergyModel, Independent, KineticModel, SpinModel
from jax_spin.models._validation import is_traced
from jax_spin.sampling.api import sample
from jax_spin.sampling.specs import ParallelTempering
from jax_spin.stats import (
    _extract_trajectory_transitions,
    _validate_transition_pairs,
    validate_spin_data,
)

LogZMethod = Exact | AIS | ParallelTempering
_DEFAULT_EXACT = Exact()


@overload
def log_partition(
    model: EnergyModel,
    method: Exact = ...,
    *,
    key: jnp.ndarray | None = ...,
) -> ExactLogZResult: ...


@overload
def log_partition(
    model: EnergyModel, method: AIS, *, key: jnp.ndarray
) -> AISResult: ...


@overload
def log_partition(
    model: EnergyModel, method: ParallelTempering, *, key: jnp.ndarray
) -> PTLogZResult: ...


def log_partition(
    model: EnergyModel,
    method: LogZMethod = _DEFAULT_EXACT,
    *,
    key: jnp.ndarray | None = None,
) -> ExactLogZResult | AISResult | PTLogZResult:
    """Compute or estimate the equilibrium log-partition function in nats.

    All results expose a scalar ``.log_z``. Exact evaluation uses the model's
    exact capability or enumerates up to 24 spins (ignoring ``key`` if passed).
    AIS and replica exchange require a PRNG key and return method-specific
    diagnostics.
    """
    if not isinstance(model, EnergyModel):
        raise TypeError('log_partition requires an EnergyModel')
    if isinstance(method, Exact):
        return ExactLogZResult(
            _exact_log_partition(model, chunk_size=method.chunk_size)
        )
    if isinstance(method, AIS):
        if key is None:
            raise ValueError('key is required when method is AIS')
        return _ais_log_partition(
            model,
            base=method.base,
            betas=method.betas,
            n_betas=method.n_betas,
            n_chains=method.n_chains,
            n_sweeps_per_beta=method.n_sweeps_per_beta,
            sweep_units=method.sweep_units,
            update=method.update,
            key=key,
        )
    if isinstance(method, ParallelTempering):
        if key is None:
            raise ValueError('key is required when method is ParallelTempering')
        return log_partition_from_pt(sample(model, method, key=key))
    raise TypeError(
        f'method must be Exact, AIS, or ParallelTempering, got {type(method).__name__}'
    )


def _validate_log_z(log_z: float | jnp.ndarray | HasLogZ) -> jnp.ndarray:
    raw_log_z = log_z.log_z if isinstance(log_z, HasLogZ) else log_z
    log_z_arr = jnp.asarray(raw_log_z)
    if log_z_arr.ndim != 0:
        raise ValueError(f'log_z must be a scalar, got shape {log_z_arr.shape}')
    if jnp.issubdtype(log_z_arr.dtype, jnp.bool_) or jnp.issubdtype(
        log_z_arr.dtype, jnp.complexfloating
    ):
        raise ValueError(f'log_z must have a real numeric dtype, got {log_z_arr.dtype}')
    if not is_traced(log_z_arr):
        with jax.ensure_compile_time_eval():
            if not bool(jnp.isfinite(log_z_arr)):
                raise ValueError(f'log_z must be finite, got {float(log_z_arr)!r}')
    return log_z_arr


def log_prob(
    X: jnp.ndarray,
    model: EnergyModel,
    *,
    log_z: float | jnp.ndarray | HasLogZ | None = None,
    chunk_size: int = 2**14,
    validate: bool = True,
) -> jnp.ndarray:
    """Evaluate one equilibrium state or every row of a configuration matrix.

    Returns a scalar for shape ``(N,)`` and one value per row for ``(M, N)``,
    in nats. A supplied ``log_z`` can be numeric or expose ``.log_z``.
    """
    if not isinstance(model, EnergyModel):
        raise TypeError('log_prob requires an EnergyModel')
    _validate_chunk_size(chunk_size)
    X_arr = jnp.asarray(X)
    if X_arr.ndim == 1:
        if X_arr.shape[0] != model.n_spins:
            raise ValueError(
                f'1D X must have length {model.n_spins}, got {X_arr.shape}'
            )
        if validate:
            validate_spin_data(X_arr[None, :])
    elif X_arr.ndim == 2:
        if X_arr.shape[1] != model.n_spins:
            raise ValueError(
                f'X must have shape (n_samples, {model.n_spins}), got {X_arr.shape}'
            )
        if X_arr.shape[0] == 0:
            raise ValueError('X must contain at least one sample')
        if validate:
            validate_spin_data(X_arr)
    else:
        raise ValueError(
            f'X must be a 1D (N,) state or 2D (M, N) batch, got shape {X_arr.shape}'
        )

    if type(model) is Independent and log_z is None:
        return model.log_prob(X_arr)
    logits = -model.energy(X_arr) if X_arr.ndim == 1 else -model.batch_energy(X_arr)
    if log_z is not None:
        return logits - _validate_log_z(log_z)
    offset, log_mass = _exact_log_mass(model, chunk_size=chunk_size)
    return (logits - offset) - log_mass


def nll(
    X: jnp.ndarray,
    model: EnergyModel,
    *,
    log_z: float | jnp.ndarray | HasLogZ | None = None,
    chunk_size: int = 2**14,
    validate: bool = True,
) -> jnp.ndarray:
    """Average equilibrium negative log probability per configuration, in nats."""
    if not isinstance(model, EnergyModel):
        raise TypeError('nll requires an EnergyModel')
    X_arr = jnp.asarray(X)
    if X_arr.ndim != 2 or X_arr.shape[1] != model.n_spins:
        raise ValueError(
            f'X must have shape (n_samples, {model.n_spins}), got {X_arr.shape}'
        )
    return -jnp.mean(
        log_prob(X_arr, model, log_z=log_z, chunk_size=chunk_size, validate=validate)
    )


def log_transition_prob(
    states: jnp.ndarray,
    model: KineticModel,
    *,
    next_states: jnp.ndarray | None = None,
    validate: bool = True,
) -> jnp.ndarray:
    """Evaluate one log probability per kinetic transition, in nats.

    With no ``next_states``, score adjacent states in a ``(T, N)`` trajectory or a
    ``(B, T, N)`` batch of trajectories. The result has shape ``(T - 1,)`` or
    ``(B, T - 1)``. Supply ``next_states`` to score corresponding rows of two
    ``(M, N)`` matrices.
    """
    if not isinstance(model, KineticModel):
        raise TypeError('transition scoring requires a KineticModel')
    if next_states is None:
        source, target = _extract_trajectory_transitions(
            states,
            n_spins=model.n_spins,
            validate=validate,
            preserve_batch_dim=True,
        )
    else:
        source, target = _validate_transition_pairs(
            states, next_states, n_spins=model.n_spins, validate=validate
        )
    return model.log_transition_prob(source, target)


def transition_nll(
    states: jnp.ndarray,
    model: KineticModel,
    *,
    next_states: jnp.ndarray | None = None,
    validate: bool = True,
) -> jnp.ndarray:
    """Average negative log probability over a trajectory, batch, or paired states."""
    return -jnp.mean(
        log_transition_prob(states, model, next_states=next_states, validate=validate)
    )


def bits_per_spin(
    value: float | jnp.ndarray,
    n_spins_or_model: int | SpinModel,
) -> jnp.ndarray:
    """Convert a nat-valued per-configuration quantity (NLL, entropy, KL) to bits per spin.

    Args:
        value: Quantity in nats (e.g., mean NLL, Shannon entropy, or KL divergence).
        n_spins_or_model: Number of spins (``>= 1``) or any :class:`~jax_spin.models.SpinModel`
            exposing ``.n_spins``.

    Returns:
        ``value / (n_spins * log(2))`` in bits per spin.
    """
    count = (
        n_spins_or_model.n_spins
        if isinstance(n_spins_or_model, SpinModel)
        else n_spins_or_model
    )
    if isinstance(count, bool) or not isinstance(count, numbers.Integral) or count < 1:
        raise ValueError(f'n_spins must be a positive integer (>= 1), got {count!r}')
    value_arr = jnp.asarray(value)
    if jnp.issubdtype(value_arr.dtype, jnp.bool_) or jnp.issubdtype(
        value_arr.dtype, jnp.complexfloating
    ):
        raise TypeError('value must have a real numeric dtype')
    return value_arr / (int(count) * jnp.log(2.0))


def rao_blackwell_moments(
    model: EnergyModel,
    X: jnp.ndarray,
    weights: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    r"""Estimate model moments with Rao-Blackwellized conditional-expectation estimators.

    Replaces each spin in ``X`` with its exact conditional expectation given all
    other spins, :math:`\mathbb{E}[s_i \mid s_{-i}] = \tanh(\operatorname{logit}_i(s) / 2)`,
    using :meth:`~jax_spin.models.EnergyModel.conditional_logits`:

    .. math::
        \hat{m}_i = \langle \tanh(\operatorname{logit}_i(s) / 2) \rangle,
        \qquad
        \widehat{\langle s_i s_j \rangle} = \tfrac{1}{2}\big(
            \langle s_j \tanh(\operatorname{logit}_i(s) / 2) \rangle
            + \langle s_i \tanh(\operatorname{logit}_j(s) / 2) \rangle
        \big) \quad (i \neq j).

    Args:
        model: Equilibrium :class:`~jax_spin.models.EnergyModel` providing exact
            per-site conditional logits.
        X: Spin configurations of shape ``(n_samples, n_spins)`` in ``{-1, +1}``.
        weights: Optional normalized importance weights of shape ``(n_samples,)``
            summing to 1. If ``None``, uniform weights ``1 / n_samples`` are used.

    Returns:
        Tuple ``(m, corr)`` where ``m`` has shape ``(n_spins,)`` and ``corr``
        has shape ``(n_spins, n_spins)`` with diagonal exactly ``1.0``.
    """
    if not isinstance(model, EnergyModel):
        raise TypeError(
            f'rao_blackwell_moments requires an EnergyModel, got {type(model).__name__}'
        )
    X_arr = jnp.asarray(X)
    if X_arr.ndim != 2 or X_arr.shape[0] < 1 or X_arr.shape[1] != model.n_spins:
        raise ValueError(
            f'X must have shape (n_samples >= 1, {model.n_spins}), got {X_arr.shape}'
        )
    n_samples = X_arr.shape[0]
    logits = eqx.filter_vmap(model.conditional_logits)(X_arr)
    cond_mean = jnp.tanh(logits / 2)

    if weights is None:
        w = jnp.full(n_samples, 1.0 / n_samples, dtype=cond_mean.dtype)
    else:
        w = jnp.asarray(weights, dtype=cond_mean.dtype)
        if w.shape != (n_samples,):
            raise ValueError(f'weights must have shape ({n_samples},), got {w.shape}')

    m = w @ cond_mean
    weighted_samples = X_arr.astype(cond_mean.dtype) * w[:, None]
    cross = weighted_samples.T @ cond_mean
    corr = (cross + cross.T) / 2
    corr = corr.at[jnp.diag_indices_from(corr)].set(1.0)
    return m, corr
