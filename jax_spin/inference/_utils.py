"""Shared internal helpers for gradient-based and analytic inference routines."""

from collections.abc import Callable
from dataclasses import fields
from typing import Any, cast

import equinox as eqx
import jax
import jax.numpy as jnp
from tqdm import tqdm

from jax_spin.constraints import (
    Constraint,
    _apply_mask_to_gradient,
    _contains_box_constraint,
)
from jax_spin.inference.solvers import FISTA, LBFGS, Optax, Penalty, Solver
from jax_spin.models import EnergyModel, SpinModel
from jax_spin.stats import validate_spin_data


class _ArrayBearingSpec:
    """Compare frozen specs by value on the host without hashing arrays."""

    def __eq__(self, other: object) -> bool:
        if type(self) is not type(other):
            return NotImplemented
        names = tuple(f.name for f in fields(cast(Any, self)))
        return bool(
            eqx.tree_equal(
                tuple(getattr(self, name) for name in names),
                tuple(getattr(other, name) for name in names),
            )
        )


def _clip_magnetizations(m: jnp.ndarray, eps: float = 1e-7) -> jnp.ndarray:
    """Clip magnetizations to ``(-1 + eps, 1 - eps)`` to avoid ``arctanh`` singularities."""
    return jnp.clip(m, -1 + eps, 1 - eps)


def _symmetrize_matrix(A: jnp.ndarray) -> jnp.ndarray:
    """Return ``(A + A.T) / 2``."""
    return (A + A.T) / 2


def _zero_diagonal(A: jnp.ndarray) -> jnp.ndarray:
    """Return a copy of square matrix ``A`` with zero diagonal."""
    return A.at[jnp.diag_indices_from(A)].set(0)


def spins_to_int8(X: jnp.ndarray) -> jnp.ndarray:
    """Convert validated binary spin values in ``{-1, +1}`` to ``int8`` without float truncation."""
    arr = jnp.asarray(X)
    if jnp.issubdtype(arr.dtype, jnp.floating):
        return jnp.rint(arr).astype(jnp.int8)
    return arr.astype(jnp.int8)


def narrowest_float_dtype(*trees: Any) -> jnp.dtype:
    """Return the narrowest inexact floating leaf dtype across ``trees`` (or JAX default)."""
    for tree in trees:
        leaves = [
            leaf
            for leaf in jax.tree_util.tree_leaves(tree)
            if eqx.is_inexact_array(leaf)
        ]
        if leaves:
            return min((leaf.dtype for leaf in leaves), key=lambda d: d.itemsize)
    return jnp.zeros(()).dtype


def widest_float_dtype(*trees: Any) -> jnp.dtype:
    """Return the widest inexact floating leaf dtype across ``trees`` (or JAX default)."""
    leaves = [
        leaf
        for tree in trees
        for leaf in jax.tree_util.tree_leaves(tree)
        if eqx.is_inexact_array(leaf)
    ]
    if leaves:
        return max((leaf.dtype for leaf in leaves), key=lambda d: d.itemsize)
    return jnp.zeros(()).dtype


@jax.custom_vjp
def l1_sum_zero_subgrad(x: jnp.ndarray) -> jnp.ndarray:
    """Compute ``sum(|x|)`` with unbiased symmetric subgradient ``sign(x)`` (0 at 0)."""
    return jnp.sum(jnp.abs(x))


def _l1_sum_fwd(x: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    return jnp.sum(jnp.abs(x)), x


def _l1_sum_bwd(x: jnp.ndarray, g: jnp.ndarray) -> tuple[jnp.ndarray]:
    return (g.astype(x.dtype) * jnp.sign(x),)


l1_sum_zero_subgrad.defvjp(_l1_sum_fwd, _l1_sum_bwd)


def _penalized_leaves(
    tree: Any, penalty_spec: Any, dtype: jnp.dtype
) -> list[jnp.ndarray]:
    """Widen before squaring or summing to avoid overflow even for zero penalties."""
    penalized, _ = eqx.partition(tree, penalty_spec)
    return [
        leaf.astype(jnp.result_type(leaf, dtype))
        for leaf in jax.tree_util.tree_leaves(penalized)
        if eqx.is_inexact_array(leaf)
    ]


def l2_penalty_term(
    tree: Any,
    penalty_spec: Any,
    l2_reg: float | jnp.ndarray,
    dtype: jnp.dtype,
) -> jnp.ndarray:
    """Compute ``0.5 * l2_reg * ||theta_pen||_2^2`` over penalized inexact array leaves."""
    dtype = jnp.result_type(dtype, jnp.float32)
    leaves = _penalized_leaves(tree, penalty_spec, dtype)
    if not leaves:
        return jnp.asarray(0.0, dtype=dtype)
    l2_term = sum(
        (jnp.sum(leaf**2) for leaf in leaves),
        start=jnp.asarray(0.0, dtype=dtype),
    )
    return jnp.asarray(0.5, dtype=dtype) * jnp.asarray(l2_reg, dtype=dtype) * l2_term


def l1_l2_penalty_term(
    tree: Any,
    penalty_spec: Any,
    l1_reg: float | jnp.ndarray,
    l2_reg: float | jnp.ndarray,
    dtype: jnp.dtype,
) -> jnp.ndarray:
    """Compute ``l1_reg * ||theta_pen||_1 + 0.5 * l2_reg * ||theta_pen||_2^2`` with zero subgrad at 0."""
    dtype = jnp.result_type(dtype, jnp.float32)
    leaves = _penalized_leaves(tree, penalty_spec, dtype)
    if not leaves:
        return jnp.asarray(0.0, dtype=dtype)
    l1_term = sum(
        (l1_sum_zero_subgrad(leaf) for leaf in leaves),
        start=jnp.asarray(0.0, dtype=dtype),
    )
    l2_term = sum(
        (jnp.sum(leaf**2) for leaf in leaves),
        start=jnp.asarray(0.0, dtype=dtype),
    )
    return (
        jnp.asarray(l1_reg, dtype=dtype) * l1_term
        + jnp.asarray(0.5, dtype=dtype) * jnp.asarray(l2_reg, dtype=dtype) * l2_term
    )


def resolve_solver(
    solver: Solver | None, penalty: Penalty, constraint: Constraint | None
) -> Solver:
    """Select the default solver for deterministic iterative fits."""
    if solver is not None:
        return solver
    return (
        FISTA() if penalty.l1 > 0.0 or _contains_box_constraint(constraint) else LBFGS()
    )


def validate_estimator_common(
    *,
    penalty: Any,
    solver: Any,
    verbose: Any,
    validate: Any,
    constraint: Any = None,
    allow_minibatch: bool = True,
    estimator_name: str = '',
) -> Solver:
    """Validate common iterative estimator fields and return the resolved :data:`Solver`."""
    if not isinstance(penalty, Penalty):
        raise TypeError(f'penalty must be a Penalty, got {type(penalty).__name__}')
    if solver is not None and not isinstance(solver, (LBFGS, FISTA, Optax)):
        raise TypeError(
            f'solver must be LBFGS, FISTA, Optax, or None, got {type(solver).__name__}'
        )
    if not isinstance(verbose, bool):
        raise TypeError(f'verbose must be a bool, got {type(verbose).__name__}')
    if not isinstance(validate, bool):
        raise TypeError(f'validate must be a bool, got {type(validate).__name__}')
    if constraint is not None and not callable(constraint):
        raise TypeError(
            f'constraint must be a callable Constraint or None, got {type(constraint).__name__}'
        )
    resolved = resolve_solver(solver, penalty, constraint)
    if isinstance(resolved, LBFGS) and penalty.l1 > 0.0:
        raise ValueError(
            'LBFGS does not support penalty.l1 > 0 because L1 regularization is '
            'non-smooth; use FISTA() or leave solver=None.'
        )
    if isinstance(resolved, LBFGS) and _contains_box_constraint(constraint):
        raise ValueError(
            'LBFGS does not support non-smooth box constraints '
            '(ClipCouplings, NonnegativeCouplings); use FISTA(), Optax, or leave solver=None.'
        )
    if (
        not allow_minibatch
        and isinstance(resolved, Optax)
        and resolved.batch_size is not None
    ):
        prefix = estimator_name or 'This estimator'
        raise ValueError(
            f'{prefix} does not support minibatching (Optax.batch_size must be None).'
        )
    return resolved


def project_model_gradient[ModelT: SpinModel](
    model: ModelT, grad: ModelT, constraint: Constraint | None = None
) -> ModelT:
    """Project a gradient onto structural invariants and any coupling mask."""
    return _apply_mask_to_gradient(model.project_gradient(grad), constraint)


def project_model[ModelT: SpinModel](
    model: ModelT,
    constraint: Callable[[Any], Any] | None,
) -> ModelT:
    """Apply optional user constraint and enforce structural model invariants."""
    model = model.project_invariants()
    if constraint is not None:
        model = cast(ModelT, constraint(model))
        model = model.project_invariants()
    return model


def project_fit_update[ModelT: SpinModel](
    trainable: ModelT,
    frozen: ModelT,
    filter_spec: Any,
    constraint: Constraint | None,
) -> ModelT:
    """Project a fit update and retain the initially projected frozen leaves."""
    candidate = project_model(eqx.combine(trainable, frozen), constraint)
    return cast(ModelT, eqx.combine(eqx.filter(candidate, filter_spec), frozen))


def validate_training_data(
    X: jnp.ndarray,
    *,
    validate: bool = True,
    model: EnergyModel | None = None,
) -> tuple[int, int]:
    """Validate training spin matrix ``X`` and optional model spin dimension.

    Returns ``(n_data, n_spins)``.
    """
    X_arr = jnp.asarray(X)
    if X_arr.ndim != 2 or X_arr.shape[0] < 1 or X_arr.shape[1] < 1:
        raise ValueError(f'X must be a non-empty 2D array, got shape {X_arr.shape}')
    if validate:
        validate_spin_data(X_arr)
    n_data, n_spins = int(X_arr.shape[0]), int(X_arr.shape[1])
    if model is not None:
        if not isinstance(model, EnergyModel):
            raise TypeError(
                f'model must be an EnergyModel instance (or None), got {type(model).__name__}'
            )
        if model.n_spins != n_spins:
            raise ValueError(f'model has {model.n_spins} spins but X has {n_spins}')
    return n_data, n_spins


def validate_batch_size(batch_size: int | None, n_data: int) -> int:
    """Resolve ``None`` to ``n_data`` and validate ``1 <= batch_size <= n_data``."""
    resolved = n_data if batch_size is None else batch_size
    if resolved < 1 or resolved > n_data:
        raise ValueError(f'batch_size must be in [1, {n_data}], got {resolved}')
    return resolved


def sample_minibatch[DataT](data: DataT, batch_size: int, key: jnp.ndarray) -> DataT:
    """Return full ``data`` when ``batch_size == N``, else an ``O(B)`` i.i.d. minibatch."""
    n_data = int(jax.tree_util.tree_leaves(data)[0].shape[0])
    if batch_size == n_data:
        return data
    indices = jax.random.randint(key, (batch_size,), 0, n_data, dtype=jnp.int32)
    return cast(DataT, jax.tree_util.tree_map(lambda arr: arr[indices], data))


def verbose_scan_chunks(n_steps: int, *, max_updates: int = 10) -> list[int]:
    """Split ``n_steps`` into up to ``max_updates`` chunks for tqdm progress updates."""
    if n_steps <= 0:
        return []
    chunk_size = max(1, (n_steps + max_updates - 1) // max_updates)
    chunks: list[int] = []
    remaining = n_steps
    while remaining > 0:
        step = min(chunk_size, remaining)
        chunks.append(step)
        remaining -= step
    return chunks


def run_chunked_scan[StateT](
    n_steps: int,
    init_state: StateT,
    chunk_fn: Callable[
        [StateT, int],
        tuple[StateT, jnp.ndarray, int, bool, dict[str, Any]],
    ],
    *,
    dtype: jnp.dtype,
    desc: str,
    verbose: bool,
) -> tuple[StateT, jnp.ndarray]:
    """Run a single fused scan when quiet, or chunked tqdm scans with Ctrl-C safety when verbose."""
    if n_steps <= 0:
        return init_state, jnp.asarray([], dtype=dtype)
    if not verbose:
        final_state, hist, n_done, _, _ = chunk_fn(init_state, n_steps)
        return final_state, hist[:n_done]

    state = init_state
    chunks: list[jnp.ndarray] = []
    steps_done = 0
    with tqdm(total=n_steps, desc=desc) as pbar:
        for chunk_len in verbose_scan_chunks(n_steps):
            try:
                next_state, chunk_hist, n_done, stopped, postfix = chunk_fn(
                    state, chunk_len
                )
                chunk_slice = chunk_hist[:n_done]
                state = next_state
                if n_done > 0:
                    chunks.append(chunk_slice)
                steps_done += n_done
                pbar.update(n_done)
                if postfix:
                    pbar.set_postfix(postfix)
                if stopped:
                    break
            except KeyboardInterrupt:
                print(f'\nStopped early at step {steps_done}')
                break

    history = (
        jnp.concatenate(chunks, axis=0) if chunks else jnp.asarray([], dtype=dtype)
    )
    return state, history
