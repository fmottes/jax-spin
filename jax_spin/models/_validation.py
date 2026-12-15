"""Shared validation and dtype-resolution helpers for spin models and potentials."""

import math
import numbers

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import DTypeLike


def is_traced(value: object) -> bool:
    """Return ``True`` when ``value`` is a JAX tracer."""
    return isinstance(value, jax.core.Tracer)


def resolve_float_dtype(dtype: DTypeLike | None = None) -> jnp.dtype:
    """Resolve ``dtype`` to a JAX floating dtype, honoring ``jax_enable_x64`` when ``None``."""
    resolved = jnp.zeros(()).dtype if dtype is None else jnp.dtype(dtype)
    if not jnp.issubdtype(resolved, jnp.floating):
        raise ValueError(f'dtype must be a floating dtype, got {resolved}')
    return resolved


def validate_positive_int(value: int, name: str) -> int:
    """Validate that ``value`` is a positive integer (rejecting ``bool`` and floats)."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 1:
        raise ValueError(f'{name} must be a positive integer, got {value!r}')
    return int(value)


def validate_nonneg_int(value: int, name: str) -> int:
    """Validate that ``value`` is a non-negative integer (rejecting ``bool`` and floats)."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 0:
        raise ValueError(f'{name} must be a non-negative integer, got {value!r}')
    return int(value)


def _is_bool_like(value: object) -> bool:
    """Return ``True`` for Python/NumPy bools and boolean-dtype arrays."""
    return isinstance(value, (bool, np.bool_)) or getattr(
        value, 'dtype', None
    ) == np.dtype(bool)


def validate_finite_real(value: float, name: str) -> float:
    """Validate that ``value`` is a finite real number (rejecting booleans)."""
    if _is_bool_like(value) or not math.isfinite(value):
        raise ValueError(f'{name} must be finite, got {value!r}')
    return float(value)


def validate_pos_finite(value: float, name: str) -> float:
    """Validate that ``value`` is a positive finite real number (rejecting booleans)."""
    if _is_bool_like(value) or not (math.isfinite(value) and value > 0.0):
        raise ValueError(f'{name} must be positive and finite, got {value!r}')
    return float(value)


def acc_float_dtype() -> jnp.dtype:
    """Return the configured JAX accumulation dtype."""
    return jnp.dtype(jnp.float64 if jax.config.jax_enable_x64 else jnp.float32)


def validate_temperature(temperature: float) -> jnp.ndarray:
    """Validate a non-negative finite temperature and return inverse temperature ``beta``.

    ``temperature == 0.0`` maps to ``beta = +inf`` (zero-temperature dynamics).
    Positive temperatures too small for ``1 / T`` to remain finite in the active
    floating-point dtype still raise ``ValueError``.
    """
    temp = validate_nonneg_finite(temperature, 'temperature')
    dtype = acc_float_dtype()
    if temp == 0.0:
        return jnp.asarray(jnp.inf, dtype=dtype)
    inverse = 1.0 / temp
    if inverse > float(np.finfo(dtype).max):
        raise ValueError(
            f'temperature={temperature!r} makes inverse temperature beta = 1 / T '
            f'non-finite in {dtype}'
        )
    return jnp.asarray(inverse, dtype=dtype)


def gibbs_plus_prob(logits: jnp.ndarray, beta: jnp.ndarray) -> jnp.ndarray:
    """Compute ``sigmoid(beta * logits)`` with exact ``T -> 0+`` limit at ``beta = +inf``.

    At ``beta = +inf``, returns ``1.0`` for ``logits > 0``, ``0.0`` for
    ``logits < 0``, and ``0.5`` for ``logits == 0`` (unbiased tie-breaking),
    while preserving ``NaN`` inputs.
    """
    is_zero_temp = jnp.isposinf(beta)
    safe_beta = jnp.where(is_zero_temp, jnp.asarray(1.0, dtype=beta.dtype), beta)
    finite_prob = jax.nn.sigmoid(logits * safe_beta)
    zero_temp_prob = 0.5 * (1.0 + jnp.sign(logits).astype(finite_prob.dtype))
    return jnp.where(is_zero_temp, zero_temp_prob, finite_prob)


def validate_nonneg_finite(value: float, name: str) -> float:
    """Validate that ``value`` is a non-negative finite real number (rejecting booleans)."""
    if _is_bool_like(value) or not (math.isfinite(value) and value >= 0.0):
        raise ValueError(f'{name} must be non-negative and finite, got {value!r}')
    return float(value)


def resolve_scalar_or_array(
    value: jnp.ndarray | float | None,
    shape: tuple[int, ...],
    default_dtype: jnp.dtype,
    *,
    name: str,
) -> jnp.ndarray:
    """Normalize ``None``, scalar, or array ``value`` to an array of ``shape``."""
    if value is None:
        return jnp.zeros(shape, dtype=default_dtype)
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f'{name} must be a real number or array, got {value!r}')
    if isinstance(value, (int, float)):
        return jnp.full(shape, value, dtype=default_dtype)
    arr = jnp.asarray(value)
    if jnp.issubdtype(arr.dtype, jnp.bool_) or jnp.issubdtype(
        arr.dtype, jnp.complexfloating
    ):
        raise ValueError(f'{name} must have a real numeric dtype, got {arr.dtype}')
    if not jnp.issubdtype(arr.dtype, jnp.floating):
        arr = arr.astype(default_dtype)
    if arr.ndim == 0:
        return jnp.full(shape, arr, dtype=arr.dtype)
    if arr.shape != shape:
        raise ValueError(
            f'{name} must be a scalar or have shape {shape}, got {arr.shape}'
        )
    return arr


def pack_clamp_spins(
    n_spins: int,
    clamp_spins: dict[int, int] | None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Validate ``clamp_spins`` and return ``(is_clamped, clamped_values)`` arrays."""
    is_clamped_np = np.zeros((n_spins,), dtype=bool)
    clamped_values_np = np.zeros((n_spins,), dtype=np.int8)
    if clamp_spins is None:
        return jnp.asarray(is_clamped_np), jnp.asarray(clamped_values_np)
    if not isinstance(clamp_spins, dict):
        raise TypeError(
            f'clamp_spins must be a dict mapping spin index to -1 or +1, '
            f'got {type(clamp_spins).__name__}'
        )
    for idx, val in clamp_spins.items():
        if isinstance(idx, (bool, np.bool_)) or not isinstance(idx, numbers.Integral):
            raise ValueError(
                f'clamp_spins keys must be integers in [0, {n_spins - 1}], got {idx!r}'
            )
        idx_int = int(idx)
        if not (0 <= idx_int < n_spins):
            raise ValueError(
                f'clamp_spins index {idx_int} out of range [0, {n_spins - 1}]'
            )
        if (
            isinstance(val, (bool, np.bool_))
            or not isinstance(val, numbers.Integral)
            or int(val) not in (-1, 1)
        ):
            raise ValueError(
                f'clamp_spins value for spin {idx_int} must be -1 or +1, got {val!r}'
            )
        is_clamped_np[idx_int] = True
        clamped_values_np[idx_int] = int(val)
    return jnp.asarray(is_clamped_np), jnp.asarray(clamped_values_np)


def resolve_lattice_field(
    h: jnp.ndarray | float | None,
    default_dtype: jnp.dtype,
) -> jnp.ndarray:
    """Normalize optional scalar or per-site field ``h`` for :class:`LatticeIsing`."""
    if h is None:
        return jnp.asarray(0.0, dtype=default_dtype)
    if isinstance(h, (bool, np.bool_)):
        raise ValueError(f'h must be a real number or array, got {h!r}')
    if isinstance(h, (int, float)):
        return jnp.asarray(h, dtype=default_dtype)
    h_arr = jnp.asarray(h)
    if jnp.issubdtype(h_arr.dtype, jnp.bool_) or jnp.issubdtype(
        h_arr.dtype, jnp.complexfloating
    ):
        raise ValueError(f'h must have a real numeric dtype, got {h_arr.dtype}')
    if not jnp.issubdtype(h_arr.dtype, jnp.floating):
        h_arr = h_arr.astype(default_dtype)
    return h_arr
