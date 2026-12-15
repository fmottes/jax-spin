"""Internal validation, construction, and projection helpers for dense ``(J, h)`` models."""

import math
from typing import Protocol, cast

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.typing import DTypeLike

from jax_spin.models._validation import (
    is_traced,
    resolve_float_dtype,
    validate_nonneg_finite,
    validate_positive_int,
)


class _HasDenseJ(Protocol):
    J: jnp.ndarray


def validate_dense_params(
    J: jnp.ndarray,
    h: jnp.ndarray,
    *,
    symmetric: bool = False,
    zero_diag: bool = False,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Validate shapes and optional structural invariants of dense ``(J, h)`` arrays."""
    J_arr = jnp.asarray(J)
    h_arr = jnp.asarray(h)
    if J_arr.ndim != 2 or J_arr.shape[0] != J_arr.shape[1]:
        raise ValueError(f'J must be a square matrix, got shape {J_arr.shape}')
    if not jnp.issubdtype(J_arr.dtype, jnp.floating):
        raise ValueError(f'J must have floating dtype, got {J_arr.dtype}')
    if h_arr.ndim != 1:
        raise ValueError(f'h must be a 1D array, got shape {h_arr.shape}')
    if not jnp.issubdtype(h_arr.dtype, jnp.floating):
        raise ValueError(f'h must have floating dtype, got {h_arr.dtype}')
    if h_arr.shape[0] < 1:
        raise ValueError(f'n_spins must be positive, got {h_arr.shape[0]}')
    if J_arr.shape[0] != h_arr.shape[0]:
        raise ValueError(
            f'J and h dimensions incompatible: J is {J_arr.shape[0]}x{J_arr.shape[0]}, '
            f'h has length {h_arr.shape[0]}'
        )
    if not is_traced(J_arr):
        with jax.ensure_compile_time_eval():
            if symmetric and not bool(jnp.array_equal(J_arr, J_arr.T)):
                raise ValueError('J must be symmetric')
            if zero_diag and not bool(jnp.all(jnp.diag(J_arr) == 0)):
                raise ValueError('J must have a zero diagonal')
    return J_arr, h_arr


def zeros_dense_params(
    n_spins: int,
    *,
    dtype: DTypeLike | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Allocate zero-initialized ``(J, h)`` arrays for ``n_spins`` spins."""
    n = validate_positive_int(n_spins, 'n_spins')
    resolved_dtype = resolve_float_dtype(dtype)
    return (
        jnp.zeros((n, n), dtype=resolved_dtype),
        jnp.zeros((n,), dtype=resolved_dtype),
    )


def random_dense_params(
    n_spins: int,
    *,
    coupling_scale: float | None = None,
    field_scale: float = 0.3,
    symmetric: bool = False,
    zero_diag: bool = False,
    dtype: DTypeLike | None = None,
    key: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Sample random dense ``(J, h)`` arrays with optional symmetry and zero diagonal."""
    n = validate_positive_int(n_spins, 'n_spins')
    scale = (
        1.0 / math.sqrt(n)
        if coupling_scale is None
        else validate_nonneg_finite(coupling_scale, 'coupling_scale')
    )
    f_scale = validate_nonneg_finite(field_scale, 'field_scale')
    resolved_dtype = resolve_float_dtype(dtype)
    key_J, key_h = jax.random.split(key)
    raw_J = jax.random.normal(key_J, (n, n), dtype=resolved_dtype)
    if symmetric:
        upper = jnp.triu(raw_J, k=1 if zero_diag else 0)
        J_base = upper + jnp.triu(raw_J, k=1).T
    else:
        J_base = raw_J.at[jnp.diag_indices(n)].set(0) if zero_diag else raw_J
    J = jnp.asarray(scale, dtype=resolved_dtype) * J_base
    h = jnp.asarray(f_scale, dtype=resolved_dtype) * jax.random.normal(
        key_h, (n,), dtype=resolved_dtype
    )
    return J, h


def apply_dense_mask[ModelT: _HasDenseJ](
    model: ModelT,
    mask: jnp.ndarray,
    *,
    symmetric: bool,
    is_symmetric: bool | None = None,
) -> ModelT:
    """Zero entries of dense coupling matrix ``model.J`` outside ``mask``."""
    J = model.J
    if J.shape != mask.shape:
        raise ValueError(f'mask shape {mask.shape} does not match J shape {J.shape}')
    if symmetric:
        sym = is_symmetric
        if sym is None and not is_traced(mask):
            with jax.ensure_compile_time_eval():
                sym = bool(jnp.array_equal(mask, mask.T))
        if sym is False:
            raise ValueError(
                f'ApplyMask requires a symmetric mask for {type(model).__name__}: '
                'an asymmetric mask violates coupling symmetry.'
            )
    masked_J = jnp.where(mask, J, jnp.asarray(0.0, dtype=J.dtype))
    return cast(ModelT, eqx.tree_at(lambda m: m.J, model, masked_J))


def clip_dense_couplings[ModelT: _HasDenseJ](
    model: ModelT,
    min_val: float | None,
    max_val: float | None,
    *,
    zero_diag: bool,
) -> ModelT:
    """Clip dense coupling matrix ``model.J`` to ``[min_val, max_val]``."""
    J = model.J
    clipped = jnp.clip(J, min=min_val, max=max_val)
    if zero_diag:
        clipped = clipped.at[jnp.diag_indices_from(clipped)].set(0)
    return cast(ModelT, eqx.tree_at(lambda m: m.J, model, clipped))


def normalize_dense_rows[ModelT: _HasDenseJ](model: ModelT, eps: float) -> ModelT:
    """Normalize nonzero rows of an asymmetric dense coupling matrix ``model.J``."""
    return cast(ModelT, eqx.tree_at(lambda m: m.J, model, normalize_rows(model.J, eps)))


def normalize_rows(J: jnp.ndarray, eps: float) -> jnp.ndarray:
    """Normalize rows of dense or padded coupling weights."""
    row_max = jnp.max(jnp.abs(J), axis=1, keepdims=True, initial=0)
    has_max = row_max > 0
    safe_max = jnp.where(has_max, row_max, jnp.ones_like(row_max))
    scaled = J / safe_max
    sq_scaled = jnp.sum(scaled**2, axis=1, keepdims=True)
    safe_sq = jnp.where(has_max, sq_scaled, jnp.ones_like(sq_scaled))
    scaled_norm = jnp.sqrt(safe_sq)
    has_norm = row_max > eps / scaled_norm
    return jnp.where(has_norm, scaled / scaled_norm, J)
