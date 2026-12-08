"""Closed-form analytic inference estimators for pairwise Ising models.

Provides stateless, pure estimators returning :class:`~jax_spin.inference.FitResult`:
- :class:`MeanField`: naive Mean Field (nMF) approximation.
- :class:`TAP`: Thouless-Anderson-Palmer approximation with Onsager reaction term.
- :class:`IndependentPair`: Independent Pair (IP) pairwise approximation.
- :class:`SessakMonasson`: small-correlation expansion (nMF + IP - two-spin loop).
- :class:`Bethe`: closed-form Bethe (Bethe-Peierls / Ricci-Tersenghi) inversion;
  exact on trees.

Use ``jax_spin.fit(X, method)`` for raw configurations, or
``jax_spin.inference.fit_moments`` for explicit empirical or exact moments.
"""

from dataclasses import dataclass

import equinox as eqx
import jax.numpy as jnp

from jax_spin.inference._results import FitResult
from jax_spin.inference._utils import (
    _clip_magnetizations as clip_magnetizations,
)
from jax_spin.inference._utils import (
    _symmetrize_matrix as symmetrize_matrix,
)
from jax_spin.inference._utils import (
    _zero_diagonal as zero_diagonal,
)
from jax_spin.inference._utils import validate_training_data
from jax_spin.models import Ising
from jax_spin.models._validation import validate_nonneg_finite
from jax_spin.stats import moments


def _ensure_finite_model(model: Ising, message: str) -> FitResult[Ising]:
    if not bool(jnp.all(jnp.isfinite(model.J)) and jnp.all(jnp.isfinite(model.h))):
        raise ValueError(message)
    return FitResult(model=model)


@eqx.filter_jit
def _fit_mean_field_core(m: jnp.ndarray, C: jnp.ndarray, ridge: jnp.ndarray) -> Ising:
    """Core implementation of Mean Field inference from moments."""
    n_spins = C.shape[0]
    C_reg = C + ridge * jnp.eye(n_spins, dtype=C.dtype)
    J = -jnp.linalg.inv(C_reg)
    J = zero_diagonal(symmetrize_matrix(J))
    m_safe = clip_magnetizations(m)
    h = jnp.arctanh(m_safe) - J @ m
    return Ising(J=J, h=h)


@eqx.filter_jit
def _fit_tap_core(
    m: jnp.ndarray, C: jnp.ndarray, ridge: jnp.ndarray
) -> tuple[Ising, jnp.ndarray]:
    """Core implementation of TAP inference from moments."""
    n_spins = C.shape[0]
    C_reg = C + ridge * jnp.eye(n_spins, dtype=C.dtype)
    K = zero_diagonal(symmetrize_matrix(jnp.linalg.inv(C_reg)))

    mm = jnp.outer(m, m)
    disc = 1.0 - 8.0 * mm * K
    disc = disc.at[jnp.diag_indices(n_spins)].set(1.0)
    has_neg_disc = jnp.any(disc < 0.0)

    J = -2.0 * K / (1.0 + jnp.sqrt(jnp.maximum(disc, 0.0)))
    J = symmetrize_matrix(zero_diagonal(J))

    m_safe = clip_magnetizations(m)
    reaction_term = m * (J**2 @ (1.0 - m**2))
    h = jnp.arctanh(m_safe) - J @ m + reaction_term
    return Ising(J=J, h=h), has_neg_disc


@eqx.filter_jit
def _fit_independent_pair_core(m: jnp.ndarray, C: jnp.ndarray) -> Ising:
    """Core implementation of Independent Pair inference from moments."""
    m_safe = clip_magnetizations(m)
    m_i = m_safe[:, None]
    m_j = m_safe[None, :]

    prob_floor = jnp.asarray(1e-30, dtype=C.dtype)
    pp = jnp.maximum((1 + m_i) * (1 + m_j) + C, prob_floor)
    mm_ = jnp.maximum((1 - m_i) * (1 - m_j) + C, prob_floor)
    pm = jnp.maximum((1 + m_i) * (1 - m_j) - C, prob_floor)
    mp = jnp.maximum((1 - m_i) * (1 + m_j) - C, prob_floor)
    J = 0.25 * (jnp.log(pp) + jnp.log(mm_) - jnp.log(pm) - jnp.log(mp))

    J = zero_diagonal(symmetrize_matrix(J))
    h = jnp.arctanh(m_safe) - J @ m
    return Ising(J=J, h=h)


@eqx.filter_jit
def _fit_sessak_monasson_core(
    m: jnp.ndarray, C: jnp.ndarray, ridge: jnp.ndarray
) -> Ising:
    """Core implementation of Sessak-Monasson inference from moments."""
    n_spins = C.shape[0]
    C_reg = C + ridge * jnp.eye(n_spins, dtype=C.dtype)
    K = jnp.linalg.inv(C_reg)

    m_safe = clip_magnetizations(m)
    m_i = m_safe[:, None]
    m_j = m_safe[None, :]

    prob_floor = jnp.asarray(1e-30, dtype=C.dtype)
    pp = jnp.maximum((1 + m_i) * (1 + m_j) + C, prob_floor)
    mm_ = jnp.maximum((1 - m_i) * (1 - m_j) + C, prob_floor)
    pm = jnp.maximum((1 + m_i) * (1 - m_j) - C, prob_floor)
    mp = jnp.maximum((1 - m_i) * (1 + m_j) - C, prob_floor)
    J_ip = 0.25 * (jnp.log(pp) + jnp.log(mm_) - jnp.log(pm) - jnp.log(mp))

    var = jnp.diag(C_reg)
    pair_det = jnp.maximum(jnp.outer(var, var) - C**2, prob_floor)
    J_loop = C / pair_det

    J = zero_diagonal(symmetrize_matrix(-K + J_ip - J_loop))
    h = jnp.arctanh(m_safe) - J @ m
    return Ising(J=J, h=h)


@eqx.filter_jit
def _fit_bethe_core(m: jnp.ndarray, C: jnp.ndarray, ridge: jnp.ndarray) -> Ising:
    """Core implementation of Bethe approximation inference from moments."""
    n_spins = C.shape[0]
    C_reg = C + ridge * jnp.eye(n_spins, dtype=C.dtype)
    K = zero_diagonal(symmetrize_matrix(jnp.linalg.inv(C_reg)))

    m_safe = clip_magnetizations(m)
    L = 1.0 - m_safe**2
    mm = jnp.outer(m_safe, m_safe)

    inner = jnp.sqrt(1.0 + 4.0 * jnp.outer(L, L) * K**2)
    disc = (inner - 2.0 * mm * K) ** 2 - 4.0 * K**2
    sqrt_disc = jnp.sqrt(disc)
    denom_J = inner + sqrt_disc
    denom_J_zero = denom_J == 0.0
    denom_J_safe = jnp.where(denom_J_zero, 1.0, denom_J)
    tanh_J = jnp.where(
        denom_J_zero,
        0.0,
        -2.0
        * K
        * ((1.0 - mm**2) + 2.0 * mm * (mm * inner + (1.0 - mm**2) * K) / denom_J_safe)
        / denom_J_safe,
    )

    J = zero_diagonal(symmetrize_matrix(jnp.arctanh(tanh_J)))

    t = jnp.tanh(J)
    m_i = m_safe[:, None]
    m_j = m_safe[None, :]
    sqrt_arg = (1.0 - t**2) ** 2 - 4.0 * t * (m_j - m_i * t) * (m_i - m_j * t)
    sqrt_arg_safe = jnp.where(sqrt_arg < 0.0, 0.0, sqrt_arg)
    denom_f = 1.0 - t**2 + jnp.sqrt(sqrt_arg_safe)
    denom_f_zero = denom_f == 0.0
    denom_f_safe = jnp.where(denom_f_zero, 1.0, denom_f)
    f_cav = jnp.where(denom_f_zero, 0.0, 2.0 * (m_j - m_i * t) / denom_f_safe)
    h = jnp.arctanh(m_safe) - jnp.sum(jnp.arctanh(t * f_cav), axis=1)

    return Ising(J=J, h=h)


class _AnalyticMixin:
    """Shared validation and ``fit(X)`` dispatch for closed-form analytic estimators."""

    validate: bool

    def _validate_analytic_fields(self, ridge: float | None = None) -> None:
        if ridge is not None:
            validate_nonneg_finite(ridge, 'ridge')
        if not isinstance(self.validate, bool):
            raise TypeError(
                f'validate must be a bool, got {type(self.validate).__name__}'
            )

    def _fit_moments(self, m_f: jnp.ndarray, C_f: jnp.ndarray) -> FitResult[Ising]:
        raise NotImplementedError

    def _fit(self, X: jnp.ndarray) -> FitResult[Ising]:
        """Infer an :class:`Ising` from raw spin configurations ``X``."""
        validate_training_data(X, validate=self.validate)
        X_arr = jnp.asarray(X)
        if X_arr.dtype in (jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16)):
            X_arr = X_arr.astype(jnp.asarray(0.0).dtype)
        m, second = moments(X_arr)
        return self._fit_moments(m, second - jnp.outer(m, m))


@dataclass(frozen=True)
class MeanField(_AnalyticMixin):
    """Naive Mean Field (nMF) closed-form Ising estimator.

    Computes :math:`J = -(C + \\text{ridge}\\, I)^{-1}` (symmetrized, zero
    diagonal) and :math:`h = \\operatorname{arctanh}(m) - J m`.

    Attributes:
        ridge: Non-negative diagonal damping added to ``C`` before inversion.
        validate: If ``True`` (default), validate spin data / moment finiteness.
    """

    ridge: float = 1e-8
    validate: bool = True

    def __post_init__(self) -> None:
        self._validate_analytic_fields(self.ridge)

    def _fit_moments(self, m_f: jnp.ndarray, C_f: jnp.ndarray) -> FitResult[Ising]:
        """Infer an :class:`Ising` directly from magnetizations ``m`` and covariance ``C``."""
        model = _fit_mean_field_core(m_f, C_f, jnp.asarray(self.ridge, dtype=C_f.dtype))
        return _ensure_finite_model(
            model,
            'Mean Field produced non-finite couplings or fields (NaN or Inf), '
            'likely because the covariance matrix is singular or ill-conditioned. '
            'Consider increasing ridge or denoising C with stats.denoise_covariance.',
        )


@dataclass(frozen=True)
class TAP(_AnalyticMixin):
    """Thouless-Anderson-Palmer (TAP) closed-form Ising estimator with Onsager reaction term.

    Attributes:
        ridge: Non-negative diagonal damping added to ``C`` before inversion.
        validate: If ``True`` (default), validate spin data / moment finiteness.
    """

    ridge: float = 1e-8
    validate: bool = True

    def __post_init__(self) -> None:
        self._validate_analytic_fields(self.ridge)

    def _fit_moments(self, m_f: jnp.ndarray, C_f: jnp.ndarray) -> FitResult[Ising]:
        """Infer an :class:`Ising` directly from magnetizations ``m`` and covariance ``C``."""
        model, has_neg_disc = _fit_tap_core(
            m_f, C_f, jnp.asarray(self.ridge, dtype=C_f.dtype)
        )
        if bool(has_neg_disc):
            raise ValueError(
                'TAP coupling quadratic has no real solution for these moments '
                '(negative discriminant 1 - 8 * m_i * m_j * (C^-1)_ij < 0). '
                'Consider increasing ridge, denoising C with stats.denoise_covariance, '
                'or using MeanField or Pseudolikelihood instead.'
            )
        return _ensure_finite_model(
            model,
            'TAP inversion produced non-finite parameters (likely a singular or '
            'ill-conditioned covariance matrix). Consider increasing ridge, '
            'denoising C with stats.denoise_covariance, or using Pseudolikelihood.',
        )


@dataclass(frozen=True)
class IndependentPair(_AnalyticMixin):
    """Independent Pair (IP) closed-form Ising estimator.

    Estimates each coupling :math:`J_{ij}` from pairwise marginals only and
    recovers fields via mean-field consistency.

    Attributes:
        validate: If ``True`` (default), validate spin data / moment finiteness.
    """

    validate: bool = True

    def __post_init__(self) -> None:
        self._validate_analytic_fields()

    def _fit_moments(self, m_f: jnp.ndarray, C_f: jnp.ndarray) -> FitResult[Ising]:
        """Infer an :class:`Ising` directly from magnetizations ``m`` and covariance ``C``."""
        model = _fit_independent_pair_core(m_f, C_f)
        return _ensure_finite_model(
            model,
            'Independent Pair produced invalid couplings or fields (NaN or Inf). '
            'This may indicate insufficient data or extreme correlations.',
        )


@dataclass(frozen=True)
class SessakMonasson(_AnalyticMixin):
    """Sessak-Monasson small-correlation expansion Ising estimator.

    Combines naive Mean Field, Independent Pair, and a two-spin-loop
    subtraction so the result is exact for isolated spin pairs.

    Attributes:
        ridge: Non-negative diagonal damping added to ``C`` before inversion.
        validate: If ``True`` (default), validate spin data / moment finiteness.
    """

    ridge: float = 1e-8
    validate: bool = True

    def __post_init__(self) -> None:
        self._validate_analytic_fields(self.ridge)

    def _fit_moments(self, m_f: jnp.ndarray, C_f: jnp.ndarray) -> FitResult[Ising]:
        """Infer an :class:`Ising` directly from magnetizations ``m`` and covariance ``C``."""
        model = _fit_sessak_monasson_core(
            m_f, C_f, jnp.asarray(self.ridge, dtype=C_f.dtype)
        )
        return _ensure_finite_model(
            model,
            'Sessak-Monasson produced invalid parameters (NaN or Inf). '
            'This may indicate insufficient data or extreme correlations.',
        )


@dataclass(frozen=True)
class Bethe(_AnalyticMixin):
    """Bethe (Bethe-Peierls / Ricci-Tersenghi) closed-form Ising estimator.

    Exact on tree-structured graphs and an all-orders resummation of the
    high-temperature expansion.

    Attributes:
        ridge: Non-negative diagonal damping added to ``C`` before inversion.
        validate: If ``True`` (default), validate spin data / moment finiteness.
    """

    ridge: float = 1e-8
    validate: bool = True

    def __post_init__(self) -> None:
        self._validate_analytic_fields(self.ridge)

    def _fit_moments(self, m_f: jnp.ndarray, C_f: jnp.ndarray) -> FitResult[Ising]:
        """Infer an :class:`Ising` directly from magnetizations ``m`` and covariance ``C``."""
        model = _fit_bethe_core(m_f, C_f, jnp.asarray(self.ridge, dtype=C_f.dtype))
        return _ensure_finite_model(
            model,
            'Bethe approximation produced non-finite parameters (either a negative '
            'discriminant in the closed-form inversion or a singular covariance '
            'matrix). Consider increasing ridge, denoising C with '
            'stats.denoise_covariance, or using TAP / SessakMonasson / Pseudolikelihood.',
        )
