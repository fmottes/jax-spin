"""Associative-memory learning rules for pairwise Ising / Hopfield models.

Provides stateless, pure estimators returning :class:`~jax_spin.inference.FitResult`:
- :class:`Hebb`: Hebbian (and centered covariance / anti-Hebbian) outer-product rule.
- :class:`Storkey`: Storkey (1997) local sequential learning rule.
- :class:`KanterSompolinsky` (alias :data:`HopfieldPseudoinverse`):
  Kanter-Sompolinsky / Personnaz-Guyon-Dreyfus pseudoinverse projection rule
  with optional dimensionless ridge damping.

Use ``jax_spin.fit(X, method)`` to store patterns ``X`` of shape ``(P, N)`` in
``{-1, +1}``. :class:`Hebb` and :class:`Storkey` also accept an optional
``init_model`` (:class:`~jax_spin.models.Ising`) for incremental updates.
"""

from dataclasses import dataclass
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp

from jax_spin.inference._results import FitResult
from jax_spin.inference._utils import (
    _symmetrize_matrix as symmetrize_matrix,
)
from jax_spin.inference._utils import (
    _zero_diagonal as zero_diagonal,
)
from jax_spin.inference._utils import validate_training_data
from jax_spin.models import Ising
from jax_spin.models._validation import (
    is_traced,
    validate_finite_real,
    validate_nonneg_finite,
    validate_pos_finite,
)

HebbNormalization = Literal['spins', 'samples']


def _validate_bool(value: object, name: str) -> None:
    if not isinstance(value, bool):
        raise TypeError(f'{name} must be a bool, got {type(value).__name__}')


def _resolve_dtypes(
    X_arr: jnp.ndarray,
    initial_model: Ising | None,
) -> tuple[jnp.dtype, jnp.dtype]:
    """Return ``(out_dtype, work_dtype)`` avoiding float16/bfloat16 accumulation."""
    default_float = jnp.asarray(0.0).dtype
    low_precision = (jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16))
    if initial_model is not None:
        out_dtype = initial_model.J.dtype
        work_dtype = default_float if out_dtype in low_precision else out_dtype
        return out_dtype, work_dtype
    if jnp.issubdtype(X_arr.dtype, jnp.floating) and X_arr.dtype not in low_precision:
        return X_arr.dtype, X_arr.dtype
    return default_float, default_float


def _finalize_model(
    J: jnp.ndarray,
    initial_model: Ising | None,
    *,
    out_dtype: jnp.dtype,
    estimator_name: str,
) -> FitResult[Ising]:
    J_out = J.astype(out_dtype) if J.dtype != out_dtype else J
    if not is_traced(J_out) and not bool(jnp.all(jnp.isfinite(J_out))):
        raise ValueError(
            f'{estimator_name} produced non-finite couplings (NaN or Inf).'
        )
    if initial_model is not None:
        return FitResult(model=eqx.tree_at(lambda m: m.J, initial_model, J_out))
    h = jnp.zeros((J_out.shape[0],), dtype=out_dtype)
    return FitResult(model=Ising(J=J_out, h=h))


@eqx.filter_jit
def _fit_hebb_core(
    X_f: jnp.ndarray,
    J_init: jnp.ndarray | None,
    scale: jnp.ndarray,
    *,
    center: bool,
) -> jnp.ndarray:
    """Core Hebbian coupling update."""
    X_eff = X_f - jnp.mean(X_f, axis=0, keepdims=True) if center else X_f
    delta_J = scale * (X_eff.T @ X_eff)
    J = delta_J if J_init is None else J_init + delta_J
    return zero_diagonal(symmetrize_matrix(J))


@eqx.filter_jit
def _fit_storkey_core(
    X_f: jnp.ndarray,
    J_init: jnp.ndarray,
    step_scale: jnp.ndarray,
) -> jnp.ndarray:
    """Core Storkey (1997) sequential learning scan over rows of ``X_f``."""

    def _step(J: jnp.ndarray, xi: jnp.ndarray) -> tuple[jnp.ndarray, None]:
        h = J @ xi
        outer_xx = jnp.outer(xi, xi)
        outer_xh = jnp.outer(xi, h)
        xi_sq = xi * xi
        delta_J = step_scale * (
            outer_xx - outer_xh - outer_xh.T + J * (xi_sq[:, None] + xi_sq[None, :])
        )
        J_next = zero_diagonal(symmetrize_matrix(J + delta_J))
        return J_next, None

    J_final, _ = jax.lax.scan(_step, J_init, X_f)
    return J_final


@eqx.filter_jit
def _fit_kanter_sompolinsky_core(
    X_f: jnp.ndarray,
    ridge: jnp.ndarray,
) -> jnp.ndarray:
    """Core Kanter-Sompolinsky / pseudoinverse projection rule via thin SVD."""
    n_patterns, n_spins = X_f.shape
    A = X_f / jnp.sqrt(jnp.asarray(n_spins, dtype=X_f.dtype))
    _, s, Vt = jnp.linalg.svd(A, full_matrices=False)
    s2 = s * s
    eps = jnp.asarray(jnp.finfo(X_f.dtype).eps, dtype=X_f.dtype)
    tol = jnp.asarray(max(n_patterns, n_spins), dtype=X_f.dtype) * eps * jnp.max(s)
    retained = s > tol
    use_ridge = ridge > 0.0
    safe_denom = jnp.where(use_ridge, s2 + ridge, jnp.ones_like(s2))
    w = jnp.where(retained, jnp.where(use_ridge, s2 / safe_denom, 1.0), 0.0)
    P_mat = (Vt.T * w) @ Vt
    J = zero_diagonal(symmetrize_matrix(P_mat))
    # A projection with unit diagonal at a site decouples that spin. Require
    # the off-diagonal entries to be at roundoff scale before zeroing them.
    roundoff = 8.0 * eps
    decoupled = (jnp.abs(jnp.diag(P_mat) - 1.0) <= roundoff) & (
        jnp.max(jnp.abs(J), axis=1) <= roundoff
    )
    # Full column rank projects onto the entire space.
    decoupled = (~use_ridge) & (decoupled | (jnp.count_nonzero(retained) == n_spins))
    return jnp.where(decoupled[:, None] | decoupled[None, :], 0.0, J)


@dataclass(frozen=True)
class Hebb:
    """Hebbian associative-memory learning rule for :class:`~jax_spin.models.Ising`.

    Computes the symmetric, zero-diagonal outer-product update

    .. math::
        J = J_0 + \\frac{\\eta}{Z} \\tilde{X}^T \\tilde{X}, \\qquad J_{ii} = 0,

    where :math:`\\tilde{X} = X` (or :math:`X - \\bar{X}` when ``center=True``),
    :math:`\\eta` is ``learning_rate``, and :math:`Z` is ``n_spins``
    (``normalization='spins'``, standard Hopfield scaling) or ``n_patterns``
    (``normalization='samples'``, empirical correlation scaling). Negative
    ``learning_rate`` performs anti-Hebbian unlearning.

    When ``init_model=None``, returns an :class:`~jax_spin.models.Ising` with
    zero external fields ``h``. When ``init_model`` is provided, adds the update
    to ``init_model.J`` while preserving ``init_model.h``.

    Attributes:
        normalization: Denominator convention: ``'spins'`` (``1 / N``, default)
            or ``'samples'`` (``1 / P``).
        learning_rate: Finite real multiplier :math:`\\eta` (default ``1.0``;
            negative values perform anti-Hebbian unlearning).
        center: If ``True``, subtract per-spin column means of ``X`` before
            forming the outer product (covariance Hebb).
        validate: If ``True`` (default), validate that ``X`` contains binary
            spins in ``{-1, +1}``.
    """

    normalization: HebbNormalization = 'spins'
    learning_rate: float = 1.0
    center: bool = False
    validate: bool = True

    def __post_init__(self) -> None:
        if self.normalization not in ('spins', 'samples'):
            raise ValueError(
                f"normalization must be 'spins' or 'samples', got {self.normalization!r}"
            )
        lr = validate_finite_real(self.learning_rate, 'learning_rate')
        object.__setattr__(self, 'learning_rate', lr)
        _validate_bool(self.center, 'center')
        _validate_bool(self.validate, 'validate')

    def _fit(
        self,
        initial_model: Ising | None,
        X: jnp.ndarray,
    ) -> FitResult[Ising]:
        n_patterns, n_spins = validate_training_data(
            X, validate=self.validate, model=initial_model
        )
        X_arr = jnp.asarray(X)
        out_dtype, work_dtype = _resolve_dtypes(X_arr, initial_model)
        X_f = X_arr.astype(work_dtype)
        J_init = None if initial_model is None else initial_model.J.astype(work_dtype)
        denom = n_spins if self.normalization == 'spins' else n_patterns
        scale = jnp.asarray(self.learning_rate / denom, dtype=work_dtype)
        J = _fit_hebb_core(X_f, J_init, scale, center=self.center)
        return _finalize_model(
            J, initial_model, out_dtype=out_dtype, estimator_name='Hebb'
        )


@dataclass(frozen=True)
class Storkey:
    """Storkey (1997) local sequential learning rule for :class:`~jax_spin.models.Ising`.

    Applies one symmetric, zero-diagonal update per row :math:`\\xi^\\mu`
    of ``X`` in order:

    .. math::
        J_{ij}^{(\\mu)} = J_{ij}^{(\\mu-1)} + \\frac{\\eta}{N}
        \\left(\\xi_i^\\mu \\xi_j^\\mu - \\xi_i^\\mu h_{ji}^\\mu
        - h_{ij}^\\mu \\xi_j^\\mu\\right), \\qquad i \\neq j,

    where :math:`h_{ij}^\\mu = \\sum_{k \\neq i, j} J_{ik}^{(\\mu-1)} \\xi_k^\\mu`.

    Results depend on the row order of ``X``. Repeating a pattern reapplies the
    update using the current couplings. Its effect on stability depends on
    those couplings and the learning rate.

    When ``init_model`` is provided, updates start from ``init_model.J`` while
    preserving ``init_model.h``, supporting incremental and palimpsest learning.

    Attributes:
        learning_rate: Positive finite step multiplier :math:`\\eta` (default
            ``1.0``, exact Storkey rule).
        validate: If ``True`` (default), validate that ``X`` contains binary
            spins in ``{-1, +1}``.
    """

    learning_rate: float = 1.0
    validate: bool = True

    def __post_init__(self) -> None:
        lr = validate_pos_finite(self.learning_rate, 'learning_rate')
        object.__setattr__(self, 'learning_rate', lr)
        _validate_bool(self.validate, 'validate')

    def _fit(
        self,
        initial_model: Ising | None,
        X: jnp.ndarray,
    ) -> FitResult[Ising]:
        _, n_spins = validate_training_data(
            X, validate=self.validate, model=initial_model
        )
        X_arr = jnp.asarray(X)
        out_dtype, work_dtype = _resolve_dtypes(X_arr, initial_model)
        X_f = X_arr.astype(work_dtype)
        J_init = (
            jnp.zeros((n_spins, n_spins), dtype=work_dtype)
            if initial_model is None
            else initial_model.J.astype(work_dtype)
        )
        step_scale = jnp.asarray(self.learning_rate / n_spins, dtype=work_dtype)
        J = _fit_storkey_core(X_f, J_init, step_scale)
        return _finalize_model(
            J, initial_model, out_dtype=out_dtype, estimator_name='Storkey'
        )


@dataclass(frozen=True)
class KanterSompolinsky:
    """Kanter-Sompolinsky / pseudoinverse projection rule for :class:`~jax_spin.models.Ising`.

    Computes the orthogonal (or ridge-damped) projection matrix onto the row
    space of normalized patterns :math:`A = X / \\sqrt{N}` with zeroed diagonal
    and zero external fields ``h``:

    .. math::
        P_\\lambda = A^T (A A^T + \\lambda I_P)^{-1} A, \\qquad
        J_{ij} = (P_\\lambda)_{ij} \\; (i \\neq j), \\quad J_{ii} = 0.

    When ``ridge == 0.0`` (default), computes the exact Moore-Penrose projection
    :math:`X^T (X X^T)^+ X` via thin SVD, handling linearly dependent or repeated
    patterns without singularity. Positive ``ridge`` applies dimensionless
    Tikhonov damping that smoothly interpolates toward :class:`Hebb` as
    ``ridge`` grows.

    Attributes:
        ridge: Non-negative dimensionless damping :math:`\\lambda` in overlap
            space (default ``0.0``).
        validate: If ``True`` (default), validate that ``X`` contains binary
            spins in ``{-1, +1}``.
    """

    ridge: float = 0.0
    validate: bool = True

    def __post_init__(self) -> None:
        ridge = validate_nonneg_finite(self.ridge, 'ridge')
        object.__setattr__(self, 'ridge', ridge)
        _validate_bool(self.validate, 'validate')

    def _fit(self, X: jnp.ndarray) -> FitResult[Ising]:
        validate_training_data(X, validate=self.validate)
        X_arr = jnp.asarray(X)
        out_dtype, work_dtype = _resolve_dtypes(X_arr, None)
        X_f = X_arr.astype(work_dtype)
        J = _fit_kanter_sompolinsky_core(X_f, jnp.asarray(self.ridge, dtype=work_dtype))
        return _finalize_model(
            J, None, out_dtype=out_dtype, estimator_name='KanterSompolinsky'
        )


HopfieldPseudoinverse = KanterSompolinsky
