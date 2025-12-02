"""Statistical utilities for spin data.

This module provides tools for computing statistics from spin configuration data,
which are used by inference algorithms.
"""

import jax.numpy as jnp


def compute_magnetizations(X: jnp.ndarray) -> jnp.ndarray:
    """Compute mean magnetizations from spin data.

    Parameters
    ----------
    X : jnp.ndarray
        Spin configuration data of shape (n_samples, n_spins) with values in {-1, +1}.

    Returns
    -------
    jnp.ndarray
        Mean magnetization per spin, shape (n_spins,).
    """
    return jnp.mean(X, axis=0)


def compute_covariances(X: jnp.ndarray) -> jnp.ndarray:
    """Compute covariance matrix from spin data.

    Parameters
    ----------
    X : jnp.ndarray
        Spin configuration data of shape (n_samples, n_spins).

    Returns
    -------
    jnp.ndarray
        Covariance matrix of shape (n_spins, n_spins).
    """
    return jnp.cov(X.T)


def compute_correlations(X: jnp.ndarray) -> jnp.ndarray:
    """Compute correlation matrix (second moments) from spin data.

    For binary spins, this is <s_i s_j>.

    Parameters
    ----------
    X : jnp.ndarray
        Spin configuration data of shape (n_samples, n_spins).

    Returns
    -------
    jnp.ndarray
        Correlation matrix of shape (n_spins, n_spins).
    """
    return X.T @ X / X.shape[0]


def validate_spin_data(X: jnp.ndarray, eps: float = 1e-6) -> None:
    """Validate that data consists of binary spins.

    Parameters
    ----------
    X : jnp.ndarray
        Data to validate.
    eps : float, optional
        Tolerance for binary check.

    Raises
    ------
    ValueError
        If data is not approximately binary (values in {-1, +1}).
    """
    if X.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {X.shape}")

    # Check if values are approximately +1 or -1
    is_binary = jnp.all(jnp.abs(jnp.abs(X) - 1) < eps)
    if not is_binary:
        raise ValueError(
            "Data must contain binary spins (values in {-1, +1}). "
            f"Found values in range [{jnp.min(X):.3f}, {jnp.max(X):.3f}]"
        )


def clip_magnetizations(m: jnp.ndarray, eps: float = 1e-7) -> jnp.ndarray:
    """Clip magnetizations to avoid arctanh singularities.

    Parameters
    ----------
    m : jnp.ndarray
        Magnetizations.
    eps : float, optional
        Clipping threshold. Default is 1e-7 (safe for float32).

    Returns
    -------
    jnp.ndarray
        Clipped magnetizations in (-1+eps, 1-eps).

    Notes
    -----
    This is necessary because arctanh(±1) = ±∞. The default epsilon is chosen
    to be larger than float32 machine epsilon (~1.2e-7) to ensure actual clipping.
    """
    return jnp.clip(m, -1 + eps, 1 - eps)


def symmetrize_matrix(A: jnp.ndarray) -> jnp.ndarray:
    """Symmetrize a matrix.

    Parameters
    ----------
    A : jnp.ndarray
        Square matrix.

    Returns
    -------
    jnp.ndarray
        Symmetrized matrix (A + A.T) / 2.
    """
    return (A + A.T) / 2


def zero_diagonal(A: jnp.ndarray) -> jnp.ndarray:
    """Set diagonal elements to zero.

    Parameters
    ----------
    A : jnp.ndarray
        Square matrix.

    Returns
    -------
    jnp.ndarray
        Matrix with zero diagonal.
    """
    return A.at[jnp.diag_indices_from(A)].set(0)
