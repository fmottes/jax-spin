"""Exact conditional maximum likelihood inference for kinetic spin models."""

from dataclasses import dataclass, field
from typing import Any

import equinox as eqx
import jax.numpy as jnp

from jax_spin.constraints import ApplyMask, Constraint
from jax_spin.inference._joint_solver import _evaluate_data_loss, solve_joint
from jax_spin.inference._results import FitResult
from jax_spin.inference._site_regression import solve_site_regressions
from jax_spin.inference._utils import (
    _ArrayBearingSpec,
    resolve_solver,
    validate_estimator_common,
)
from jax_spin.inference.solvers import Penalty, Solver
from jax_spin.models import (
    DirectedSparseCouplings,
    KineticIsing,
    KineticModel,
    SparseKineticIsing,
)
from jax_spin.models._sparse import _SPARSE_BATCH_TARGET_BYTES
from jax_spin.models._validation import validate_positive_int
from jax_spin.stats import _extract_trajectory_transitions


def _kinetic_batch_sum_loss(
    model: KineticModel,
    batch: tuple[jnp.ndarray, jnp.ndarray],
    dtype: jnp.dtype,
) -> jnp.ndarray:
    """Summed negative log transition probability over paired ``(X_t, X_tp1)``."""
    X_t, X_tp1 = batch
    X_t_f = X_t.astype(dtype) if X_t.dtype != dtype else X_t
    X_tp1_f = X_tp1.astype(dtype) if X_tp1.dtype != dtype else X_tp1
    return -jnp.sum(model.log_transition_prob(X_t_f, X_tp1_f), dtype=dtype)


@dataclass(frozen=True, eq=False)
class KineticMLE(_ArrayBearingSpec):
    """Exact conditional maximum likelihood estimator for :class:`~jax_spin.models.KineticModel`.

    For :class:`~jax_spin.models.KineticIsing` fits with ``filter_spec=None``
    and ``constraint`` either ``None`` or :class:`~jax_spin.constraints.ApplyMask`,
    decouples into ``N`` independent convex logistic regressions solved in
    chunks of ``chunk_size`` spins via ``jax.vmap``. SparseKineticIsing uses
    only incoming neighbors per site and bounds the default chunk size. For custom
    :class:`~jax_spin.models.KineticModel` subclasses or general
    ``filter_spec`` / ``constraint`` settings, optimizes the exact transition
    negative log-likelihood jointly via ``eqx.filter_grad``.

    Attributes:
        penalty: :class:`~jax_spin.inference.Penalty` regularization config
            (bias fields ``h`` unpenalized by default).
        solver: Optimizer (:class:`LBFGS`, :class:`FISTA`, :class:`Optax`,
            or ``None`` to auto-select ``FISTA()`` when ``penalty.l1 > 0`` else
            ``LBFGS()``).
        chunk_size: Number of target spins solved simultaneously per ``vmap``
            chunk on the decoupled paths. With ``None``, dense models solve all
            spins together and sparse models target 32 MiB of gathered features.
        filter_spec: Optional Equinox filter selecting trainable parameters
            (uses the joint :class:`KineticModel` path when specified).
        constraint: Optional model projection applied before step 0 and after
            each update. ``ApplyMask(mask)`` runs directly on the fast decoupled
            :class:`KineticIsing` path; general constraints use the joint path.
        verbose: If ``True``, show a tqdm progress bar. Default is ``False``.
        validate: If ``True`` (default), verify spin data contains ``{-1, +1}``.
    """

    penalty: Penalty = field(default_factory=Penalty)
    solver: Solver | None = None
    chunk_size: int | None = None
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
            estimator_name='KineticMLE',
        )
        if self.chunk_size is not None:
            validate_positive_int(self.chunk_size, 'chunk_size')

    def _fit_pairs(
        self,
        X_t_raw: jnp.ndarray,
        X_next_raw: jnp.ndarray,
        model: KineticModel | None,
    ) -> FitResult[Any]:
        n_spins = int(X_t_raw.shape[1])

        if model is not None:
            if not isinstance(model, KineticModel):
                raise TypeError(
                    f'model must be a KineticModel, got {type(model).__name__}'
                )
            if model.n_spins != n_spins:
                raise ValueError(
                    f'model has {model.n_spins} spins but data has {n_spins}'
                )

        W: jnp.ndarray | None
        neighbors = None
        mask = None
        if (
            type(model) is SparseKineticIsing
            and type(model.couplings) is DirectedSparseCouplings
            and self.filter_spec is None
            and self.constraint is None
        ):
            c = model.couplings
            W, neighbors, mask = c.weights, c.neighbors, c.mask
        elif (
            (model is None or type(model) is KineticIsing)
            and self.filter_spec is None
            and (self.constraint is None or isinstance(self.constraint, ApplyMask))
        ):
            W = None if model is None else model.J
            if isinstance(self.constraint, ApplyMask):
                mask = self.constraint.mask
                if mask.shape != (n_spins, n_spins):
                    raise ValueError(
                        f'mask must have shape ({n_spins}, {n_spins}), got {mask.shape}'
                    )
        else:
            init_model: KineticModel = (
                KineticIsing.zeros(n_spins) if model is None else model
            )
            return solve_joint(
                init_model,
                (X_t_raw, X_next_raw),
                _kinetic_batch_sum_loss,
                solver=resolve_solver(self.solver, self.penalty, self.constraint),
                penalty=self.penalty,
                filter_spec=self.filter_spec,
                constraint=self.constraint,
                metric='penalized_transition_nll',
                desc='KineticMLE',
                verbose=self.verbose,
            )

        h = None if model is None else model.h
        dtype = jnp.asarray(0.0).dtype if model is None else jnp.result_type(W, h)
        chunk_size = self.chunk_size
        if neighbors is not None and chunk_size is None:
            # Bound the gathered per-site design, allowing for loss promotion.
            itemsize = max(dtype.itemsize, 4)
            bytes_per_site = X_t_raw.shape[0] * neighbors.shape[1] * itemsize
            chunk_size = max(1, _SPARSE_BATCH_TARGET_BYTES // max(1, bytes_per_site))
        X_t = X_t_raw.astype(dtype)
        X_tp1 = X_next_raw.astype(dtype)

        J_fit, h_fit, history, converged = solve_site_regressions(
            X_t,
            X_tp1,
            W_init=W,
            h_init=h,
            penalty=self.penalty,
            solver=resolve_solver(self.solver, self.penalty, self.constraint),
            chunk_size=chunk_size,
            mask=mask,
            neighbors=neighbors,
            exclude_self=False,
            verbose=self.verbose,
            desc='KineticMLE',
        )
        fitted: KineticModel
        if isinstance(model, SparseKineticIsing):
            fitted = eqx.tree_at(
                lambda m: (m.couplings.weights, m.h), model, (J_fit, h_fit)
            )
        else:
            fitted = KineticIsing(J=J_fit, h=h_fit)
        return FitResult(
            model=fitted,
            final_data_loss=_evaluate_data_loss(
                fitted, (X_t, X_tp1), _kinetic_batch_sum_loss
            ),
            history=history,
            metric='penalized_transition_nll',
            converged=converged,
        )

    def _fit(
        self,
        model: KineticModel | None,
        X: jnp.ndarray,
    ) -> FitResult[Any]:
        """Fit a :class:`KineticModel` (default :class:`KineticIsing`) on 2D ``(T, N)`` or 3D ``(B, T, N)`` trajectories."""
        X_t_raw, X_next_raw = _extract_trajectory_transitions(X, validate=self.validate)
        return self._fit_pairs(X_t_raw, X_next_raw, model)
