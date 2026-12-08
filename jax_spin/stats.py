"""Pure data-level statistical, validation, and encoding utilities for binary spins."""

import numbers
from typing import Literal

import jax
import jax.numpy as jnp
from jax.typing import DTypeLike

__all__ = [
    'binary_to_spins',
    'covariance',
    'denoise_covariance',
    'magnetizations',
    'moments',
    'second_moments',
    'spins_to_binary',
    'validate_spin_data',
]


def _validate_binary_spins(
    arr: jnp.ndarray,
    *,
    eps: float = 1e-6,
    name: str = 'Data',
) -> None:
    """Validate that ``arr`` has real numeric values in ``{-1, +1}`` (JIT-safe)."""
    if (
        jnp.issubdtype(arr.dtype, jnp.bool_)
        or jnp.issubdtype(arr.dtype, jnp.complexfloating)
        or jnp.issubdtype(arr.dtype, jnp.unsignedinteger)
    ):
        raise ValueError(
            f'{name} must contain real numeric binary spins in {{-1, +1}}, '
            f'got dtype {arr.dtype}'
        )
    if isinstance(arr, jax.core.Tracer):
        return
    with jax.ensure_compile_time_eval():
        if jnp.issubdtype(arr.dtype, jnp.integer):
            is_binary = bool(jnp.all((arr == 1) | (arr == -1)))
        else:
            is_binary = bool(jnp.all(jnp.abs(jnp.abs(arr) - 1.0) < eps))
        if not is_binary:
            raise ValueError(
                f'{name} must contain binary spins (values in {{-1, +1}}). '
                f'Found values in range [{float(jnp.min(arr)):.3f}, {float(jnp.max(arr)):.3f}]'
            )


def _as_moment_data(X: jnp.ndarray) -> jnp.ndarray:
    array = jnp.asarray(X)
    dtype = (
        jnp.result_type(array.dtype, jnp.float32)
        if jnp.issubdtype(array.dtype, jnp.floating)
        else jnp.result_type(array, 0.0)
    )
    return array.astype(dtype)


def magnetizations(X: jnp.ndarray) -> jnp.ndarray:
    """Compute mean magnetizations ``<s_i>`` from spin data.

    Args:
        X: Spin configuration data of shape ``(n_samples, n_spins)`` in ``{-1, +1}``.

    Returns:
        Mean magnetization per spin of shape ``(n_spins,)``.
    """
    return jnp.mean(_as_moment_data(X), axis=0)


def covariance(X: jnp.ndarray) -> jnp.ndarray:
    """Compute the population (connected correlation) covariance matrix from spin data.

    Uses the population convention (``1/n`` normalization, ``ddof=0``) so that
    for binary spins in ``{-1, +1}`` the diagonal satisfies ``C_ii = 1 - m_i**2``
    identically, matching statistical physics inverse-Ising formulations.

    Args:
        X: Spin configuration data of shape ``(n_samples, n_spins)``.

    Returns:
        Population covariance matrix of shape ``(n_spins, n_spins)``.
    """
    m, second = moments(X)
    return second - jnp.outer(m, m)


def second_moments(X: jnp.ndarray) -> jnp.ndarray:
    """Compute empirical uncentered second moments ``<s_i s_j>`` from spin data.

    Integer spins use the active default floating dtype. Half-precision
    spin arrays accumulate in float32.

    Args:
        X: Spin configuration data of shape ``(n_samples, n_spins)``.

    Returns:
        Second-moment matrix of shape ``(n_spins, n_spins)``.
    """
    X_arr = _as_moment_data(X)
    return X_arr.T @ X_arr / X_arr.shape[0]


def moments(X: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Compute empirical first and uncentered second moments ``(m, s2)``.

    Mirrors :func:`jax_spin.estimation.moments` and
    :func:`jax_spin.estimation.rao_blackwell_moments`.

    Args:
        X: Spin configuration data of shape ``(n_samples, n_spins)``.

    Returns:
        Tuple ``(m, s2)`` where ``m`` has shape ``(n_spins,)`` and ``s2`` has
        shape ``(n_spins, n_spins)`` with ``s2[i, j] = <s_i s_j>``.
    """
    X_arr = _as_moment_data(X)
    return jnp.mean(X_arr, axis=0), second_moments(X_arr)


def validate_spin_data(X: jnp.ndarray, eps: float = 1e-6) -> None:
    """Validate that ``X`` is a non-empty 2D array of binary spins in ``{-1, +1}``.

    Args:
        X: Data matrix to validate, expected shape ``(n_samples, n_spins)``.
        eps: Tolerance for floating-point binary check. Default is ``1e-6``.

    Raises:
        ValueError: If ``X`` is not a non-empty 2D real numeric array with
            values in ``{-1, +1}``.
    """
    X_arr = jnp.asarray(X)
    if X_arr.ndim != 2:
        raise ValueError(f'Expected 2D array, got shape {X_arr.shape}')
    if X_arr.shape[0] < 1 or X_arr.shape[1] < 1:
        raise ValueError(f'Data must be non-empty, got shape {X_arr.shape}')
    _validate_binary_spins(X_arr, eps=eps, name='Data')


def _extract_trajectory_transitions(
    X: jnp.ndarray,
    *,
    n_spins: int | None = None,
    validate: bool = True,
    preserve_batch_dim: bool = False,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Slice a 2D ``(T, N)`` or 3D ``(B, T, N)`` trajectory into ``(X_t, X_next)``."""
    if isinstance(X, tuple):
        raise TypeError('a trajectory must be a single 2D or 3D array, got a tuple')
    X_arr = jnp.asarray(X)
    if X_arr.ndim == 2:
        if X_arr.shape[0] < 2 or X_arr.shape[1] < 1:
            raise ValueError(
                f'2D trajectory X must have shape (T >= 2, N >= 1), got {X_arr.shape}'
            )
        if n_spins is not None and X_arr.shape[1] != n_spins:
            raise ValueError(
                f'2D trajectory X must have shape (T >= 2, {n_spins}), got {X_arr.shape}'
            )
        if validate:
            validate_spin_data(X_arr)
        return X_arr[:-1], X_arr[1:]

    if X_arr.ndim == 3:
        if X_arr.shape[0] < 1 or X_arr.shape[1] < 2 or X_arr.shape[2] < 1:
            raise ValueError(
                f'3D trajectory X must have shape (B >= 1, T >= 2, N >= 1), got {X_arr.shape}'
            )
        if n_spins is not None and X_arr.shape[2] != n_spins:
            raise ValueError(
                f'3D trajectory X must have shape (B >= 1, T >= 2, {n_spins}), '
                f'got {X_arr.shape}'
            )
        n_s = int(X_arr.shape[2])
        if validate:
            validate_spin_data(X_arr.reshape(-1, n_s))
        if preserve_batch_dim:
            return X_arr[:, :-1, :], X_arr[:, 1:, :]
        return (
            X_arr[:, :-1, :].reshape(-1, n_s),
            X_arr[:, 1:, :].reshape(-1, n_s),
        )

    raise ValueError(
        f'X must be a 2D (T, N) or 3D (B, T, N) trajectory, got shape {X_arr.shape}'
    )


def _validate_transition_pairs(
    states: jnp.ndarray,
    next_states: jnp.ndarray,
    *,
    n_spins: int | None = None,
    validate: bool = True,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Validate explicit 2D ``(states, next_states)`` transition pairs."""
    s_arr = jnp.asarray(states)
    n_arr = jnp.asarray(next_states)
    if s_arr.ndim != 2 or n_arr.ndim != 2:
        raise ValueError(
            'states and next_states must both be 2D arrays, '
            f'got shapes {s_arr.shape} and {n_arr.shape}'
        )
    if s_arr.shape != n_arr.shape:
        raise ValueError(
            f'states and next_states must have identical shapes, '
            f'got {s_arr.shape} and {n_arr.shape}'
        )
    if s_arr.shape[0] < 1 or s_arr.shape[1] < 1:
        raise ValueError(
            f'states and next_states must be non-empty, got shape {s_arr.shape}'
        )
    if n_spins is not None and s_arr.shape[1] != n_spins:
        raise ValueError(
            f'states must have shape (M >= 1, {n_spins}), got {s_arr.shape}'
        )
    if validate:
        validate_spin_data(s_arr)
        validate_spin_data(n_arr)
    return s_arr, n_arr


def binary_to_spins(
    X: jnp.ndarray,
    *,
    validate: bool = True,
    dtype: DTypeLike = jnp.int8,
) -> jnp.ndarray:
    """Convert ``{0, 1}`` (or boolean) binary data to ``{-1, +1}`` spins.

    Args:
        X: Array of any shape with values in ``{0, 1}`` or boolean dtype.
        validate: If ``True`` (default), verify values are in ``{0, 1}``
            (within ``1e-6`` for floating arrays).
        dtype: Output array dtype. Defaults to ``jnp.int8``.

    Returns:
        Array of the same shape as ``X`` with values in ``{-1, +1}``.
    """
    arr = jnp.asarray(X)
    if jnp.issubdtype(arr.dtype, jnp.complexfloating):
        raise ValueError(
            f'Data must contain binary values in {{0, 1}}, got dtype {arr.dtype}'
        )
    if jnp.issubdtype(arr.dtype, jnp.bool_):
        return jnp.where(arr, jnp.asarray(1, dtype=dtype), jnp.asarray(-1, dtype=dtype))
    if validate and not isinstance(arr, jax.core.Tracer):
        with jax.ensure_compile_time_eval():
            if jnp.issubdtype(arr.dtype, jnp.integer):
                is_valid = bool(jnp.all((arr == 0) | (arr == 1)))
            else:
                is_valid = bool(
                    jnp.all((jnp.abs(arr) < 1e-6) | (jnp.abs(arr - 1.0) < 1e-6))
                )
            if not is_valid:
                raise ValueError(
                    'Data must contain binary values in {0, 1}. '
                    f'Found values in range [{float(jnp.min(arr)):.3f}, {float(jnp.max(arr)):.3f}]'
                )
    bits = jnp.rint(arr) > 0 if jnp.issubdtype(arr.dtype, jnp.floating) else arr > 0
    return jnp.where(bits, jnp.asarray(1, dtype=dtype), jnp.asarray(-1, dtype=dtype))


def spins_to_binary(
    X: jnp.ndarray,
    *,
    validate: bool = True,
    dtype: DTypeLike = jnp.int8,
) -> jnp.ndarray:
    """Convert ``{-1, +1}`` spin data to ``{0, 1}`` binary values.

    Args:
        X: Array of any shape with values in ``{-1, +1}``.
        validate: If ``True`` (default), verify values are in ``{-1, +1}``
            (within ``1e-6`` for floating arrays).
        dtype: Output array dtype. Defaults to ``jnp.int8``.

    Returns:
        Array of the same shape as ``X`` with values in ``{0, 1}``.
    """
    arr = jnp.asarray(X)
    if validate:
        _validate_binary_spins(arr, eps=1e-6, name='Data')
    elif jnp.issubdtype(arr.dtype, jnp.bool_) or jnp.issubdtype(
        arr.dtype, jnp.complexfloating
    ):
        raise ValueError(
            f'Data must contain binary spins in {{-1, +1}}, got dtype {arr.dtype}'
        )
    return jnp.where(arr > 0, jnp.asarray(1, dtype=dtype), jnp.asarray(0, dtype=dtype))


def denoise_covariance(
    C: jnp.ndarray,
    n_samples: int,
    *,
    method: Literal['marchenko_pastur'] = 'marchenko_pastur',
) -> jnp.ndarray:
    """Denoise a covariance matrix using Random Matrix Theory filtering.

    Converts ``C`` to a Pearson correlation matrix, clips eigenvalues falling
    within the Marchenko-Pastur noise bulk ``[(1 - sqrt(q))^2, (1 + sqrt(q))^2]``
    (``q = n_active / n_samples``, excluding zero-variance frozen spins) to their
    trace-preserving mean, and rescales back to the original input variances.

    Args:
        C: Covariance matrix of shape ``(n_spins, n_spins)``.
        n_samples: Positive integer number of samples used to estimate ``C``.
        method: Denoising method. Currently only ``"marchenko_pastur"``.

    Returns:
        Symmetric denoised covariance matrix with the same shape and diagonal
        as ``C``.

    Raises:
        ValueError: If ``method`` is unknown, ``n_samples`` is not positive, or
            ``C`` is not a non-empty square real matrix.
    """
    if method != 'marchenko_pastur':
        raise ValueError(
            f"Unknown denoising method: {method}. Valid options: 'marchenko_pastur'"
        )
    if (
        isinstance(n_samples, bool)
        or not isinstance(n_samples, numbers.Integral)
        or n_samples < 1
    ):
        raise ValueError(f'n_samples must be a positive integer, got {n_samples!r}')

    C = jnp.asarray(C)
    if jnp.issubdtype(C.dtype, jnp.bool_) or jnp.issubdtype(
        C.dtype, jnp.complexfloating
    ):
        raise ValueError(f'C must have a real numeric dtype, got {C.dtype}')
    if C.ndim != 2 or C.shape[0] < 1 or C.shape[0] != C.shape[1]:
        raise ValueError(f'C must be a non-empty square 2D matrix, got shape {C.shape}')
    C = _as_moment_data(C)

    n_spins = C.shape[0]
    eps = jnp.finfo(C.dtype).eps

    variances = jnp.diag(C)
    zero_var = variances <= eps
    zero_mask = zero_var[:, None] | zero_var[None, :]
    std = jnp.sqrt(jnp.where(zero_var, 1.0, variances))
    outer_std = jnp.outer(std, std)
    corr = jnp.where(zero_mask, 0.0, C / outer_std)

    n_frozen = jnp.sum(zero_var)
    n_active = n_spins - n_frozen
    q = n_active * (1.0 / int(n_samples))
    sqrt_q = jnp.sqrt(q)
    lambda_max = (1.0 + sqrt_q) ** 2
    lambda_min = (sqrt_q - 1.0) ** 2

    evals, evecs = jnp.linalg.eigh(corr)

    k_null = n_frozen + jnp.maximum(0, n_active - min(n_samples, n_spins + 1) + 1)
    is_null = jnp.arange(n_spins) < k_null

    is_noise = (~is_null) & (evals >= lambda_min) & (evals <= lambda_max)
    n_noise = jnp.sum(is_noise)
    noise_mean = jnp.where(
        n_noise > 0,
        jnp.sum(jnp.where(is_noise, evals, 0.0)) / jnp.maximum(n_noise, 1),
        0.0,
    )
    evals_clean = jnp.where(is_null, 0.0, jnp.where(is_noise, noise_mean, evals))
    evals_clean = jnp.maximum(evals_clean, 0.0)
    corr_clean = (evecs * evals_clean) @ evecs.T

    d = jnp.diag(corr_clean)
    d_safe = jnp.sqrt(jnp.where(d > eps, d, 1.0))
    corr_clean = corr_clean / jnp.outer(d_safe, d_safe)

    C_den = corr_clean * outer_std
    C_den = jnp.where(zero_mask, 0.0, C_den)
    C_den = C_den.at[jnp.diag_indices(n_spins)].set(variances)
    return C_den
