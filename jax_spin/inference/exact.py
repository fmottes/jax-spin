"""Exact maximum likelihood inference for small binary energy-based models.

Provides :class:`ExactMLE`, a deterministic estimator minimizing the exact
negative log-likelihood ``E_data[H(s)] + log Z`` using chunked exhaustive
enumeration (``N <= 24``) or the closed-form :class:`~jax_spin.models.Independent`
partition function (arbitrary ``N``), backed by :func:`solve_joint`
(:class:`LBFGS`, :class:`FISTA`, or full-batch :class:`Optax`).
"""

import functools
from dataclasses import dataclass, field
from typing import Any

import jax.numpy as jnp

from jax_spin.constraints import Constraint
from jax_spin.estimation.exact import _MAX_ENUM_SPINS, _exact_log_mass
from jax_spin.inference._joint_solver import BatchSumLossFn, solve_joint
from jax_spin.inference._results import FitResult
from jax_spin.inference._utils import (
    _ArrayBearingSpec,
    resolve_solver,
    validate_estimator_common,
    validate_training_data,
)
from jax_spin.inference.solvers import Penalty, Solver
from jax_spin.models import EnergyModel, Ising
from jax_spin.models._validation import validate_positive_int
from jax_spin.stats import moments


def _validate_exact_mle_model(model: EnergyModel) -> None:
    n_spins = model.n_spins
    if n_spins > _MAX_ENUM_SPINS and model.exact_log_partition() is None:
        raise ValueError(
            f'ExactMLE refuses to enumerate 2^{n_spins} states for {n_spins} spins '
            f'(limit is {_MAX_ENUM_SPINS}). Use MLE(...) or Pseudolikelihood(...) instead.'
        )


@functools.lru_cache(maxsize=32)
def _make_exact_ising_loss(chunk_size: int) -> BatchSumLossFn:
    """Cached exact Ising NLL loss from precomputed sufficient statistics ``(m, corr)``."""

    def _loss(
        model: Ising,
        moments_batch: tuple[jnp.ndarray, jnp.ndarray],
        dtype: jnp.dtype,
    ) -> jnp.ndarray:
        m_data = moments_batch[0][0]
        corr_data = moments_batch[1][0]
        mean_energy = -0.5 * jnp.sum(model.J * corr_data) - jnp.dot(model.h, m_data)
        offset, log_mass = _exact_log_mass(model, chunk_size=chunk_size)
        return (mean_energy.astype(dtype) + offset.astype(dtype)) + log_mass.astype(
            dtype
        )

    return _loss


@functools.lru_cache(maxsize=32)
def _make_exact_generic_loss(chunk_size: int) -> BatchSumLossFn:
    """Cached exact NLL sum loss for any :class:`EnergyModel`."""

    def _loss(
        model: EnergyModel,
        X_batch: jnp.ndarray,
        dtype: jnp.dtype,
    ) -> jnp.ndarray:
        X_f = X_batch.astype(dtype) if X_batch.dtype != dtype else X_batch
        offset, log_mass = _exact_log_mass(model, chunk_size=chunk_size)
        centered_energy = model.batch_energy(X_f).astype(dtype) + offset.astype(dtype)
        return jnp.sum(centered_energy + log_mass.astype(dtype))

    return _loss


@dataclass(frozen=True, eq=False)
class ExactMLE(_ArrayBearingSpec):
    """Deterministic exact maximum likelihood estimator for small ``EnergyModel`` systems.

    Minimizes the exact regularized negative log-likelihood

    .. math::
        \\mathcal{L}(\\theta) = \\mathbb{E}_{\\text{data}}[H_\\theta(s)]
        + \\log Z(\\theta) + \\lambda_1 \\|\\theta\\|_1 + \\frac{\\lambda_2}{2} \\|\\theta\\|_2^2

    by differentiating through chunked exhaustive enumeration (``N <= 24``) or
    the :math:`O(N)` closed form for :class:`~jax_spin.models.Independent`.
    For dense :class:`~jax_spin.models.Ising`, empirical moments are precomputed
    once so each optimization step is independent of sample count ``M``;
    :func:`jax_spin.inference.fit_moments` accepts precomputed moments directly.

    Attributes:
        penalty: :class:`~jax_spin.inference.Penalty` regularization config
            (fields ``h`` unpenalized by default).
        solver: Optimization solver (:class:`LBFGS`, :class:`FISTA`, full-batch
            :class:`Optax`, or ``None`` to auto-select ``FISTA()`` when
            ``penalty.l1 > 0`` else ``LBFGS()``).
        chunk_size: Number of configurations per ``lax.scan`` enumeration chunk.
            Default is ``2**14``.
        filter_spec: Optional Equinox filter selecting trainable parameters.
        constraint: Optional model projection applied before step 0 and after
            each update.
        verbose: If ``True``, display a tqdm progress bar. Default is ``False``.
        validate: If ``True`` (default), verify spin data / moment validity.
    """

    penalty: Penalty = field(default_factory=Penalty)
    solver: Solver | None = None
    chunk_size: int = 2**14
    filter_spec: Any = None
    constraint: Constraint | None = None
    verbose: bool = False
    validate: bool = True

    def __post_init__(self) -> None:
        validate_estimator_common(
            penalty=self.penalty,
            solver=self.solver,
            verbose=self.verbose,
            validate=self.validate,
            constraint=self.constraint,
            allow_minibatch=False,
            estimator_name='ExactMLE',
        )
        validate_positive_int(self.chunk_size, 'chunk_size')

    def _fit(
        self,
        model: EnergyModel | None,
        X: jnp.ndarray,
    ) -> FitResult[Any]:
        """Fit ``model`` (default ``Ising.zeros(N)``) by exact maximum likelihood."""
        _, n_spins = validate_training_data(X, validate=self.validate, model=model)
        init_model: EnergyModel = Ising.zeros(n_spins) if model is None else model
        _validate_exact_mle_model(init_model)

        X_arr = jnp.asarray(X)
        if type(init_model) is Ising:
            dtype = jnp.result_type(init_model.J.dtype, init_model.h.dtype, jnp.float32)
            m_data, corr_data = moments(X_arr.astype(dtype))
            return self._fit_moments(init_model, m_data, corr_data)

        return solve_joint(
            init_model,
            X_arr,
            _make_exact_generic_loss(int(self.chunk_size)),
            solver=resolve_solver(self.solver, self.penalty, self.constraint),
            penalty=self.penalty,
            filter_spec=self.filter_spec,
            constraint=self.constraint,
            metric='penalized_nll',
            desc='ExactMLE',
            verbose=self.verbose,
        )

    def _fit_moments(
        self,
        model: Ising | None,
        m_f: jnp.ndarray,
        corr: jnp.ndarray,
    ) -> FitResult[Ising]:
        """Fit a dense Ising model from magnetizations and uncentered moments."""
        n_spins = int(m_f.shape[0])

        if model is not None:
            if not isinstance(model, Ising):
                raise TypeError(
                    f'fit_moments requires an Ising model or None, got {type(model).__name__}'
                )
            model_type = type(model)
            if (
                model_type.energy is not Ising.energy
                or model_type.batch_energy is not Ising.batch_energy
            ):
                raise TypeError(
                    'fit_moments requires the pairwise Ising energy; use fit with spin configurations'
                )
            if model.n_spins != n_spins:
                raise ValueError(
                    f'model has {model.n_spins} spins but moments have {n_spins}'
                )
            init_model = model
        else:
            init_model = Ising.zeros(n_spins, dtype=m_f.dtype)
        _validate_exact_mle_model(init_model)

        return solve_joint(
            init_model,
            (m_f[None, :], corr[None, :, :]),
            _make_exact_ising_loss(int(self.chunk_size)),
            solver=resolve_solver(self.solver, self.penalty, self.constraint),
            penalty=self.penalty,
            filter_spec=self.filter_spec,
            constraint=self.constraint,
            metric='penalized_nll',
            desc='ExactMLE',
            verbose=self.verbose,
        )
