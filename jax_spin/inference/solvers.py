"""Public immutable solver and regularization configurations for inference."""

import functools
from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import optax

from jax_spin.models._validation import (
    validate_nonneg_finite,
    validate_nonneg_int,
    validate_pos_finite,
    validate_positive_int,
)


def _validate_optional_tol(tol: float | None) -> None:
    if tol is not None:
        validate_pos_finite(tol, 'tol')


@functools.lru_cache(maxsize=16)
def _cached_injectable_adam() -> optax.GradientTransformation:
    """Cached ``optax.inject_hyperparams(optax.adam)`` preserving JIT identity across LRs."""
    adam = optax.inject_hyperparams(optax.adam)(learning_rate=0.0)

    def working_tree(tree: Any) -> Any:
        return jax.tree.map(
            lambda x: x.astype(jnp.float32) if x.dtype.itemsize < 4 else x, tree
        )

    def init(params: optax.Params) -> optax.OptState:
        return adam.init(working_tree(params))

    def update(
        updates: optax.Updates, state: optax.OptState, params: optax.Params = None
    ) -> tuple[optax.Updates, optax.OptState]:
        scaled, next_state = adam.update(
            working_tree(updates), state, working_tree(params)
        )
        return optax.tree.cast_like(scaled, updates), optax.tree.cast_like(
            next_state, state
        )

    return optax.GradientTransformation(init, update)


@dataclass(frozen=True)
class Penalty:
    """Regularization penalty specification shared across iterative estimators.

    Applies :math:`\\lambda_1 \\|\\theta\\|_1 + \\frac{\\lambda_2}{2} \\|\\theta\\|_2^2`
    to penalized trainable parameters. External fields (attributes listed in a
    model's ``unpenalized_fields``, by default ``("h",)``) are excluded unless
    ``penalize_fields=True``.

    Attributes:
        l1: L1 sparsity regularization strength (``>= 0``).
        l2: L2 ridge regularization strength (``>= 0``).
        penalize_fields: If ``False`` (default), exclude bias fields ``h`` from
            L1/L2 penalties across all fitters. Set ``True`` to penalize fields too.
    """

    l1: float = 0.0
    l2: float = 0.0
    penalize_fields: bool = False

    def __post_init__(self) -> None:
        validate_nonneg_finite(self.l1, 'l1')
        validate_nonneg_finite(self.l2, 'l2')
        if not isinstance(self.penalize_fields, bool):
            raise TypeError(
                f'penalize_fields must be a bool, got {type(self.penalize_fields).__name__}'
            )


@dataclass(frozen=True)
class LBFGS:
    """Quasi-Newton L-BFGS solver configuration.

    Uses a strong-Wolfe zoom line search in joint optimization mode and an
    Armijo backtracking line search in batched per-site (decoupled) mode.
    Requires smooth objectives (``penalty.l1 == 0.0``) and full-batch data.

    Attributes:
        max_steps: Maximum number of L-BFGS iterations.
        tol: Optional convergence tolerance on gradient norm. ``None`` disables
            early stopping and runs all ``max_steps`` iterations.
        memory_size: Number of past curvature pairs retained by L-BFGS.
        max_linesearch_steps: Maximum line-search evaluations per step.
    """

    max_steps: int = 200
    tol: float | None = 1e-6
    memory_size: int = 10
    max_linesearch_steps: int = 20

    def __post_init__(self) -> None:
        validate_nonneg_int(self.max_steps, 'max_steps')
        _validate_optional_tol(self.tol)
        validate_positive_int(self.memory_size, 'memory_size')
        validate_positive_int(self.max_linesearch_steps, 'max_linesearch_steps')


@dataclass(frozen=True)
class FISTA:
    """Proximal accelerated gradient (FISTA) solver configuration with adaptive restart.

    Supports both smooth and non-smooth L1 objectives, producing exact zeros on
    soft-thresholded penalized parameters. Requires full-batch data.

    Attributes:
        max_steps: Maximum number of FISTA iterations.
        tol: Optional convergence tolerance on proximal gradient mapping norm.
            ``None`` disables early stopping.
        init_step_size: Positive initial backtracking step size in the solver's
            normal floating-point range.
    """

    max_steps: int = 500
    tol: float | None = 1e-6
    init_step_size: float = 1.0

    def __post_init__(self) -> None:
        validate_nonneg_int(self.max_steps, 'max_steps')
        _validate_optional_tol(self.tol)
        step_size = validate_pos_finite(self.init_step_size, 'init_step_size')
        object.__setattr__(self, 'init_step_size', step_size)


@dataclass(frozen=True)
class Optax:
    """First-order Optax optimizer configuration.

    Accepts any :class:`optax.GradientTransformation` (such as ``optax.adam``,
    ``optax.sgd``, learning-rate schedules, or ``optax.chain(...)``). Use the
    convenience constructor :meth:`Optax.adam` for cached zero-recompilation
    Adam updates across learning rates.

    Attributes:
        optimizer: Optax ``GradientTransformation`` instance.
        max_steps: Maximum number of optimizer update steps.
        batch_size: Data minibatch size. Smaller batches are sampled uniformly
            with replacement at each step. ``None`` or the dataset size uses
            the entire dataset.
        tol: Optional convergence tolerance for early stopping.
        patience: Consecutive steps meeting ``tol`` required for early stopping.
    """

    optimizer: optax.GradientTransformation
    max_steps: int = 1000
    batch_size: int | None = None
    tol: float | None = None
    patience: int = 5
    _injected_lr: float | None = field(default=None, kw_only=True, repr=False)

    def __repr__(self) -> str:
        if self._injected_lr is not None:
            parts = [
                f'learning_rate={self._injected_lr!r}',
                f'max_steps={self.max_steps!r}',
            ]
            if self.batch_size is not None:
                parts.append(f'batch_size={self.batch_size!r}')
            if self.tol is not None:
                parts.append(f'tol={self.tol!r}')
            if self.patience != 5:
                parts.append(f'patience={self.patience!r}')
            return f'Optax.adam({", ".join(parts)})'
        return (
            f'Optax(optimizer={self.optimizer!r}, max_steps={self.max_steps!r}, '
            f'batch_size={self.batch_size!r}, tol={self.tol!r}, patience={self.patience!r})'
        )

    def __post_init__(self) -> None:
        if not (
            callable(getattr(self.optimizer, 'init', None))
            and callable(getattr(self.optimizer, 'update', None))
        ):
            raise TypeError(
                'optimizer must be an optax.GradientTransformation with callable init and update'
            )
        validate_nonneg_int(self.max_steps, 'max_steps')
        if self.batch_size is not None:
            validate_positive_int(self.batch_size, 'batch_size')
        _validate_optional_tol(self.tol)
        validate_positive_int(self.patience, 'patience')
        is_cached_adam = (
            bool(_cached_injectable_adam.cache_info().currsize)
            and self.optimizer is _cached_injectable_adam()
        )
        if is_cached_adam:
            if self._injected_lr is None:
                raise ValueError(
                    'Internal injectable Adam optimizer requires Optax.adam(learning_rate=...); '
                    'construct a new Optax.adam(...) instead of copying its optimizer.'
                )
            validate_pos_finite(self._injected_lr, 'learning_rate')
        elif self._injected_lr is not None:
            object.__setattr__(self, '_injected_lr', None)

    @classmethod
    def adam(
        cls,
        learning_rate: float = 1e-3,
        *,
        max_steps: int = 1000,
        batch_size: int | None = None,
        tol: float | None = None,
        patience: int = 5,
    ) -> 'Optax':
        """Create an Adam :class:`Optax` config backed by cached hyperparameter injection.

        Repeated calls with different ``learning_rate`` values share the same
        underlying static ``GradientTransformation`` identity, avoiding XLA
        recompilation inside ``@eqx.filter_jit`` training loops.
        """
        validate_pos_finite(learning_rate, 'learning_rate')
        return cls(
            optimizer=_cached_injectable_adam(),
            max_steps=max_steps,
            batch_size=batch_size,
            tol=tol,
            patience=patience,
            _injected_lr=float(learning_rate),
        )

    def init_state(self, params: Any) -> tuple[optax.GradientTransformation, Any]:
        """Initialize the Optax transformation and state for ``params``."""
        opt = self.optimizer
        opt_state: Any = opt.init(params)
        if self._injected_lr is not None and hasattr(opt_state, 'hyperparams'):
            hparams = dict(opt_state.hyperparams)
            hparams['learning_rate'] = jnp.asarray(
                self._injected_lr, dtype=hparams['learning_rate'].dtype
            )
            opt_state = opt_state._replace(hyperparams=hparams)
        return opt, opt_state


Solver = LBFGS | FISTA | Optax
