"""Joint and site-wise pseudolikelihood inference for binary energy models."""

from dataclasses import dataclass, field
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp

from jax_spin.constraints import ApplyMask, Constraint
from jax_spin.inference._joint_solver import (
    _evaluate_data_loss,
    _joint_optax_scan,
    solve_joint,
)
from jax_spin.inference._results import FitResult
from jax_spin.inference._site_regression import solve_site_regressions
from jax_spin.inference._utils import (
    _ArrayBearingSpec,
    l2_penalty_term,
    narrowest_float_dtype,
    resolve_solver,
    validate_estimator_common,
    validate_training_data,
)
from jax_spin.inference.solvers import Penalty, Solver
from jax_spin.models import EnergyModel, Ising
from jax_spin.models._validation import validate_positive_int

# Alias for JIT cache inspection in tests.
_pseudolikelihood_optax_scan = _joint_optax_scan


def _pl_batch_sum_loss(
    model: EnergyModel,
    X_batch: jnp.ndarray,
    dtype: jnp.dtype,
) -> jnp.ndarray:
    """Summed negative log-pseudolikelihood over a batch of spin configurations."""
    X_f = X_batch.astype(dtype) if X_batch.dtype != dtype else X_batch
    logits = eqx.filter_vmap(model.conditional_logits)(X_f)
    return jnp.sum(jax.nn.softplus(-X_f * logits))


def _smooth_pseudolikelihood_loss(
    model: EnergyModel,
    penalty_spec: Any,
    X_batch: jnp.ndarray,
    l2_reg: float | jnp.ndarray,
) -> jnp.ndarray:
    """Negative mean log-pseudolikelihood with smooth L2 regularization on penalized leaves."""
    dtype = narrowest_float_dtype(model)
    loss = _pl_batch_sum_loss(model, X_batch, dtype) / jnp.asarray(
        X_batch.shape[0], dtype=dtype
    )
    return loss + l2_penalty_term(model, penalty_spec, l2_reg, loss.dtype)


@dataclass(frozen=True, eq=False)
class Pseudolikelihood(_ArrayBearingSpec):
    """Joint negative log-pseudolikelihood for any equilibrium energy model.

    Losses sum the conditional losses over sites and average over configurations.
    Set ``microbatch_size`` to accumulate exact gradients over sample chunks.
    ``filter_spec`` selects trainable leaves and ``constraint`` projects the model.
    An Optax solver with a smaller batch than the data requires a PRNG key.
    """

    penalty: Penalty = field(default_factory=Penalty)
    solver: Solver | None = None
    microbatch_size: int | None = None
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
        )
        if self.microbatch_size is not None:
            validate_positive_int(self.microbatch_size, 'microbatch_size')

    def _fit(
        self,
        model: EnergyModel | None,
        X: jnp.ndarray,
        *,
        key: jnp.ndarray | None,
    ) -> FitResult[EnergyModel]:
        _, n_spins = validate_training_data(X, validate=self.validate, model=model)
        X_arr = jnp.asarray(X)
        init_model: EnergyModel = Ising.zeros(n_spins) if model is None else model
        return solve_joint(
            init_model,
            X_arr,
            _pl_batch_sum_loss,
            solver=resolve_solver(self.solver, self.penalty, self.constraint),
            penalty=self.penalty,
            filter_spec=self.filter_spec,
            constraint=self.constraint,
            microbatch_size=self.microbatch_size,
            metric='penalized_nlpl',
            desc='Pseudolikelihood',
            verbose=self.verbose,
            key=key,
        )


@dataclass(frozen=True, eq=False)
class DecoupledPseudolikelihood(_ArrayBearingSpec):
    """Independent Ising site regressions followed by coupling symmetrization.

    ``chunk_size`` sets the number of sites solved concurrently. Use a symmetric
    ``ApplyMask`` to constrain couplings in each regression. A supplied Ising
    model initializes the regressions with its couplings and fields.
    """

    penalty: Penalty = field(default_factory=Penalty)
    solver: Solver | None = None
    chunk_size: int | None = None
    constraint: ApplyMask | None = None
    verbose: bool = False
    validate: bool = True

    def __post_init__(self) -> None:
        if self.constraint is not None:
            if not callable(self.constraint):
                raise TypeError('constraint must be a callable ApplyMask or None')
            if not isinstance(self.constraint, ApplyMask):
                raise ValueError(
                    'DecoupledPseudolikelihood only supports an ApplyMask constraint'
                )
            if self.constraint.is_symmetric is False:
                raise ValueError('DecoupledPseudolikelihood requires a symmetric mask')
        validate_estimator_common(
            penalty=self.penalty,
            solver=self.solver,
            verbose=self.verbose,
            validate=self.validate,
            constraint=self.constraint,
            allow_minibatch=False,
            estimator_name='DecoupledPseudolikelihood',
        )
        if self.chunk_size is not None:
            validate_positive_int(self.chunk_size, 'chunk_size')

    def _fit(
        self,
        initial_model: Ising | None,
        X: jnp.ndarray,
    ) -> FitResult[Ising]:
        if initial_model is not None:
            model_type = type(initial_model)
            if (
                model_type.conditional_logit is not Ising.conditional_logit
                or model_type.conditional_logits is not Ising.conditional_logits
                or model_type.neg_log_pseudolikelihood
                is not Ising.neg_log_pseudolikelihood
            ):
                raise TypeError(
                    'DecoupledPseudolikelihood requires the standard Ising conditionals'
                )
        _, n_spins = validate_training_data(
            X, validate=self.validate, model=initial_model
        )
        mask_bool: jnp.ndarray | None = None
        if isinstance(self.constraint, ApplyMask):
            mask_arr = self.constraint.mask
            if mask_arr.shape != (n_spins, n_spins):
                raise ValueError(
                    f'mask must have shape ({n_spins}, {n_spins}), got {mask_arr.shape}'
                )
            if self.constraint.is_symmetric is None and not bool(
                jnp.array_equal(mask_arr, mask_arr.T)
            ):
                raise ValueError('DecoupledPseudolikelihood requires a symmetric mask')
            mask_bool = mask_arr
        solver = resolve_solver(self.solver, self.penalty, self.constraint)
        dtype = (
            jnp.result_type(initial_model.J.dtype, initial_model.h.dtype)
            if initial_model is not None
            else jnp.zeros(()).dtype
        )
        X_f = jnp.asarray(X, dtype=dtype)
        W, h, total_losses, converged = solve_site_regressions(
            X_f,
            X_f,
            W_init=None if initial_model is None else initial_model.J.astype(dtype),
            h_init=None if initial_model is None else initial_model.h.astype(dtype),
            penalty=self.penalty,
            solver=solver,
            chunk_size=self.chunk_size,
            mask=mask_bool,
            exclude_self=True,
            verbose=self.verbose,
            desc='Decoupled PL',
        )
        fitted = Ising.from_asymmetric(J=W, h=h)
        if initial_model is not None:
            fitted = eqx.tree_at(
                lambda model: (model.J, model.h), initial_model, (fitted.J, fitted.h)
            )
        return FitResult(
            model=fitted,
            final_data_loss=_evaluate_data_loss(fitted, X_f, _pl_batch_sum_loss),
            history=total_losses,
            metric='penalized_site_nlpl',
            converged=converged,
        )
