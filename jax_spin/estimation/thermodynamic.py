"""Stepping-stone and thermodynamic integration from replica exchange runs."""

import functools
from dataclasses import dataclass, field
from typing import Literal, overload

import jax
import jax.numpy as jnp

from jax_spin.estimation._utils import _N_BOOTSTRAP, _warn_if_float32
from jax_spin.models._validation import is_traced, validate_positive_int
from jax_spin.sampling._utils import acc_float_dtype, validate_betas_array
from jax_spin.sampling.tempering import PTResult


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class PTLogZResult:
    """Parallel tempering normalizer estimates and optional Monte Carlo errors.

    ``log_z`` is the stepping-stone estimate and ``log_z_ti`` is trapezoidal
    thermodynamic integration. Each has an optional bootstrap standard error.
    The inverse-temperature ladder and swap rates are retained from the run.
    """

    log_z: jnp.ndarray
    log_z_ti: jnp.ndarray
    swap_rates: jnp.ndarray
    betas: jnp.ndarray
    log_z_std: jnp.ndarray | None = None
    log_z_ti_std: jnp.ndarray | None = None
    uncertainty_method: Literal['block_bootstrap'] | None = field(
        default=None, metadata={'static': True}
    )
    block_size: int | None = field(default=None, metadata={'static': True})

    def __repr__(self) -> str:
        n_betas = self.betas.shape[-1]
        if self.log_z.ndim:
            return (
                f'PTLogZResult(batch_shape={self.log_z.shape}, n_betas={n_betas}, '
                f'block_size={self.block_size})'
            )
        if is_traced(self.log_z):
            return f'PTLogZResult(n_betas={n_betas}, log_z=<traced>)'
        ss_se = 'None' if self.log_z_std is None else f'{float(self.log_z_std):.4f}'
        ti_se = (
            'None' if self.log_z_ti_std is None else f'{float(self.log_z_ti_std):.4f}'
        )
        return (
            f'PTLogZResult(log_z={float(self.log_z):.4f}, log_z_std={ss_se}, '
            f'log_z_ti={float(self.log_z_ti):.4f}, log_z_ti_std={ti_se}, '
            f'n_betas={n_betas}, block_size={self.block_size})'
        )


def _validate_thermo_inputs(
    betas: jnp.ndarray,
    delta_energies: jnp.ndarray,
    base_log_z: float | jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Validate and cast inputs for TI and Stepping-Stone estimators."""
    acc_dtype = acc_float_dtype()
    betas_arr = validate_betas_array(betas, acc_dtype=acc_dtype)

    delta_raw = jnp.asarray(delta_energies)
    if jnp.issubdtype(delta_raw.dtype, jnp.bool_) or jnp.issubdtype(
        delta_raw.dtype, jnp.complexfloating
    ):
        raise ValueError(
            f'delta_energies must have a real numeric dtype, got {delta_raw.dtype}'
        )
    delta_arr = delta_raw.astype(acc_dtype)
    if delta_arr.ndim != 2:
        raise ValueError(
            f'delta_energies must be a 2D array of shape (n_betas, n_samples), '
            f'got shape {delta_arr.shape}'
        )
    if delta_arr.shape[0] != betas_arr.shape[0]:
        raise ValueError(
            f'delta_energies first dimension ({delta_arr.shape[0]}) must match '
            f'len(betas) ({betas_arr.shape[0]})'
        )
    if delta_arr.shape[1] < 1:
        raise ValueError('delta_energies must contain at least one sample')
    if not is_traced(delta_arr):
        with jax.ensure_compile_time_eval():
            if not bool(jnp.all(jnp.isfinite(delta_arr))):
                raise ValueError('delta_energies must contain only finite values')

    if isinstance(base_log_z, bool):
        raise ValueError(f'base_log_z must be a real scalar, got {base_log_z!r}')
    base_raw = jnp.asarray(base_log_z)
    if jnp.issubdtype(base_raw.dtype, jnp.bool_) or jnp.issubdtype(
        base_raw.dtype, jnp.complexfloating
    ):
        raise ValueError(
            f'base_log_z must have a real numeric dtype, got {base_raw.dtype}'
        )
    base_log_z_arr = base_raw.astype(acc_dtype)
    if base_log_z_arr.ndim != 0:
        raise ValueError(
            f'base_log_z must be a scalar, got shape {base_log_z_arr.shape}'
        )
    if not is_traced(base_log_z_arr):
        with jax.ensure_compile_time_eval():
            if not bool(jnp.isfinite(base_log_z_arr)):
                raise ValueError('base_log_z must be finite')

    return betas_arr, delta_arr, base_log_z_arr


def _thermodynamic_series(
    betas: jnp.ndarray, energies: jnp.ndarray
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Compute per-step log weights and per-time trapezoidal integrands."""
    widths = jnp.diff(betas)
    log_weights = -widths[:, None] * energies[:-1]
    trapezoids = widths[:, None] * (energies[:-1] + energies[1:]) * 0.5
    return log_weights, jnp.sum(trapezoids, axis=0)


def _stepping_stone(log_weights: jnp.ndarray) -> jnp.ndarray:
    n_samples = jnp.asarray(log_weights.shape[1], dtype=log_weights.dtype)
    return jnp.sum(
        jax.scipy.special.logsumexp(log_weights, axis=1) - jnp.log(n_samples)
    )


@functools.partial(jax.jit, static_argnames=('block_size',))
def _block_bootstrap(
    log_weights: jnp.ndarray,
    integrand: jnp.ndarray,
    key: jnp.ndarray,
    *,
    block_size: int,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Resample complete time blocks using common indices for all replica rows."""
    n_blocks = integrand.shape[0] // block_size
    length = n_blocks * block_size
    blocks = log_weights[:, :length].reshape(log_weights.shape[0], n_blocks, block_size)
    block_log_sums = jax.scipy.special.logsumexp(blocks, axis=-1)
    block_means = integrand[:length].reshape(n_blocks, block_size).mean(axis=1)
    log_length = jnp.log(jnp.asarray(length, dtype=log_weights.dtype))

    def replicate(
        carry: None, subkey: jnp.ndarray
    ) -> tuple[None, tuple[jnp.ndarray, jnp.ndarray]]:
        idx = jax.random.randint(subkey, (n_blocks,), 0, n_blocks, dtype=jnp.int32)
        ss = jnp.sum(
            jax.scipy.special.logsumexp(block_log_sums[:, idx], axis=1) - log_length
        )
        ti = -jnp.mean(block_means[idx])
        return carry, (ss, ti)

    _, (ss, ti) = jax.lax.scan(replicate, None, jax.random.split(key, _N_BOOTSTRAP))
    return jnp.std(ss - ss[0]), jnp.std(ti - ti[0])


@overload
def log_partition_from_pt(pt_result: PTResult) -> PTLogZResult: ...


@overload
def log_partition_from_pt(
    pt_result: PTResult, *, block_size: int, key: jnp.ndarray
) -> PTLogZResult: ...


def log_partition_from_pt(
    pt_result: PTResult,
    *,
    block_size: int | None = None,
    key: jnp.ndarray | None = None,
) -> PTLogZResult:
    """Estimate log Z from an existing parallel tempering run.

    Supply both ``block_size`` and ``key`` to resample contiguous, nonoverlapping
    blocks synchronously across replica rows. A block size of one gives an IID
    bootstrap. Incomplete trailing blocks are omitted only from resampling.
    With fewer than two full blocks or without resampling, standard errors
    are unavailable. TI standard errors quantify Monte Carlo noise and exclude
    quadrature error.
    """
    if not isinstance(pt_result, PTResult):
        raise TypeError('log_partition_from_pt requires a PTResult')
    if (block_size is None) != (key is None):
        raise ValueError('provide both block_size and key for PT uncertainty')
    if block_size is not None:
        block_size = validate_positive_int(block_size, 'block_size')
    if key is not None and jax.random.key_data(key).ndim != 1:
        raise TypeError('key must be a single JAX PRNG key')
    betas, energies, base_log_z = _validate_thermo_inputs(
        pt_result.betas, pt_result.delta_energies, pt_result.base_log_z
    )
    _warn_if_float32('parallel-tempering')
    log_weights, integrand = _thermodynamic_series(betas, energies)
    ss_se, ti_se = None, None
    if key is not None and block_size is not None and integrand.size // block_size >= 2:
        # Row-wise offsets add the same constant to every bootstrap replicate.
        # Subtract them before weighting and reducing in the accumulation dtype.
        centered_weights, centered_integrand = _thermodynamic_series(
            betas, energies - energies[:, :1]
        )
        ss_se, ti_se = _block_bootstrap(
            centered_weights, centered_integrand, key, block_size=block_size
        )
    return PTLogZResult(
        log_z=base_log_z + _stepping_stone(log_weights),
        log_z_ti=base_log_z - integrand.mean(),
        swap_rates=pt_result.swap_rates.astype(betas.dtype),
        betas=betas,
        log_z_std=ss_se,
        log_z_ti_std=ti_se,
        uncertainty_method=None if ss_se is None else 'block_bootstrap',
        block_size=block_size,
    )
