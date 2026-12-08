"""Shared joint L-BFGS / FISTA / Optax optimization engine for spin models.

Powers joint :class:`~jax_spin.inference.Pseudolikelihood` (on any
:class:`~jax_spin.models.EnergyModel`), :class:`~jax_spin.inference.ExactMLE`
(deterministic exact MLE), and generic :class:`~jax_spin.inference.KineticMLE`
(on any :class:`~jax_spin.models.KineticModel`), avoiding duplicating JIT-compiled
solver loops, microbatched gradient accumulation, regularization, and progress
reporting across estimators.
"""

from collections.abc import Callable
from typing import Any, NamedTuple, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import optax

from jax_spin.constraints import Constraint, _contains_box_constraint
from jax_spin.inference._results import FitResult, HistoryMetric
from jax_spin.inference._solvers import (
    FISTAState,
    _lbfgs_step_core,
    fista_step,
    init_fista_state,
    make_lbfgs_optimizer,
    optax_patience_update,
    tree_inexact_leaves,
    tree_l1_norm,
    tree_l2_norm,
    tree_soft_threshold,
)
from jax_spin.inference._utils import (
    l1_l2_penalty_term,
    l2_penalty_term,
    project_fit_update,
    project_model,
    project_model_gradient,
    run_chunked_scan,
    sample_minibatch,
    validate_batch_size,
    widest_float_dtype,
)
from jax_spin.inference.solvers import FISTA, LBFGS, Optax, Penalty, Solver
from jax_spin.models import (
    SpinModel,
    default_penalty_filter_spec,
    resolve_filter_spec,
)

BatchSumLossFn = Callable[[Any, Any, jnp.dtype], jnp.ndarray]


def _data_n_samples(data: Any) -> int:
    return int(jax.tree_util.tree_leaves(data)[0].shape[0])


def _slice_data_dynamic(data: Any, start: jnp.ndarray, length: int) -> Any:
    return jax.tree_util.tree_map(
        lambda arr: jax.lax.dynamic_slice_in_dim(arr, start, length, axis=0),
        data,
    )


def _slice_data_tail(data: Any, start: int) -> Any:
    return jax.tree_util.tree_map(lambda arr: arr[start:], data)


def _prepare_data_pytree(data: Any, dtype: jnp.dtype) -> Any:
    """Keep integer spin matrices compact (e.g. ``int8``); cast floating arrays to ``dtype``."""

    def _cast_leaf(leaf: jnp.ndarray) -> jnp.ndarray:
        arr = jnp.asarray(leaf)
        return arr if jnp.issubdtype(arr.dtype, jnp.integer) else arr.astype(dtype)

    return jax.tree_util.tree_map(_cast_leaf, data)


def _make_microbatched_mean_loss_fn(
    model_static: Any,
    data: Any,
    batch_sum_loss_fn: BatchSumLossFn,
    *,
    dtype: jnp.dtype,
    microbatch_size: int,
) -> Callable[[Any], jnp.ndarray]:
    """Return an exact microbatched mean data-loss over inexact model arrays with custom VJP.

    Expects pre-projected model arrays (projection is hoisted outside the
    microbatch loop so ``project_model`` runs once per step rather than once
    per microbatch).
    """
    n_data = _data_n_samples(data)
    n_full, rem = divmod(n_data, microbatch_size)
    inv_n = jnp.asarray(1.0 / n_data, dtype=dtype)

    def _mb_sum(arrs: Any, batch: Any) -> jnp.ndarray:
        cand = eqx.combine(arrs, model_static)
        return batch_sum_loss_fn(cand, batch, dtype).astype(dtype)

    @jax.custom_vjp
    def _mean_loss(arrs: Any) -> jnp.ndarray:
        total = jnp.asarray(0.0, dtype=dtype)
        if n_full > 0:

            def _val_body(i: jnp.ndarray, acc: jnp.ndarray) -> jnp.ndarray:
                batch = _slice_data_dynamic(data, i * microbatch_size, microbatch_size)
                return acc + _mb_sum(arrs, batch)

            total = jax.lax.fori_loop(0, n_full, _val_body, total)
        if rem > 0:
            total = total + _mb_sum(
                arrs, _slice_data_tail(data, n_full * microbatch_size)
            )
        return total * inv_n

    def _mb_objective(arrs: Any, batch: Any) -> tuple[jnp.ndarray, jnp.ndarray]:
        value = _mb_sum(arrs, batch)
        # Scale before autodiff narrows each gradient to the parameter dtype.
        return value * inv_n, value

    def _fwd(arrs: Any) -> tuple[jnp.ndarray, Any]:
        mb_vg = jax.value_and_grad(_mb_objective, has_aux=True)
        total = jnp.asarray(0.0, dtype=dtype)
        grad_acc = jax.tree_util.tree_map(
            lambda arr: jnp.zeros_like(
                arr, dtype=jnp.result_type(arr.dtype, jnp.float32)
            ),
            arrs,
        )
        if n_full > 0:

            def _vg_body(
                i: jnp.ndarray,
                carry: tuple[jnp.ndarray, Any],
            ) -> tuple[jnp.ndarray, Any]:
                acc_v, acc_g = carry
                batch = _slice_data_dynamic(data, i * microbatch_size, microbatch_size)
                (_, v), g = mb_vg(arrs, batch)
                return acc_v + v, jax.tree_util.tree_map(jnp.add, acc_g, g)

            total, grad_acc = jax.lax.fori_loop(0, n_full, _vg_body, (total, grad_acc))
        if rem > 0:
            (_, v_rem), g_rem = mb_vg(
                arrs, _slice_data_tail(data, n_full * microbatch_size)
            )
            total = total + v_rem
            grad_acc = jax.tree_util.tree_map(jnp.add, grad_acc, g_rem)
        mean_grad = jax.tree_util.tree_map(
            lambda g, arr: g.astype(arr.dtype), grad_acc, arrs
        )
        return total * inv_n, mean_grad

    def _bwd(res: Any, g_out: jnp.ndarray) -> tuple[Any]:
        return (jax.tree_util.tree_map(lambda g: g * g_out.astype(g.dtype), res),)

    _mean_loss.defvjp(_fwd, _bwd)
    return _mean_loss


def _make_mean_data_loss_fn(
    model_template: SpinModel,
    data: Any,
    batch_sum_loss_fn: BatchSumLossFn,
    *,
    dtype: jnp.dtype,
    microbatch_size: int | None,
) -> Callable[[SpinModel], jnp.ndarray]:
    """Build exact mean data loss over ``data`` with optional microbatch accumulation."""
    n_data = _data_n_samples(data)
    if microbatch_size is not None and microbatch_size < n_data:
        _, model_static = eqx.partition(model_template, eqx.is_inexact_array)
        mean_mb_fn = _make_microbatched_mean_loss_fn(
            model_static,
            data,
            batch_sum_loss_fn,
            dtype=dtype,
            microbatch_size=microbatch_size,
        )

        def _eval_mb(candidate: SpinModel) -> jnp.ndarray:
            cand_arrs, _ = eqx.partition(candidate, eqx.is_inexact_array)
            return mean_mb_fn(cand_arrs)

        return _eval_mb

    def _eval_full(candidate: SpinModel) -> jnp.ndarray:
        return batch_sum_loss_fn(candidate, data, dtype) / jnp.asarray(
            n_data, dtype=dtype
        )

    return _eval_full


def _make_smooth_loss_fn(
    trainable_template: SpinModel,
    static: SpinModel,
    filter_spec: Any,
    data: Any,
    l2_reg: float | jnp.ndarray,
    penalty_spec: Any,
    constraint: Callable[[Any], Any] | None,
    batch_sum_loss_fn: BatchSumLossFn,
    *,
    dtype: jnp.dtype,
    microbatch_size: int | None,
) -> Callable[[SpinModel], jnp.ndarray]:
    """Build smooth data + L2 loss with hoisted model projection and optional microbatching."""
    mean_data_loss = _make_mean_data_loss_fn(
        eqx.combine(trainable_template, static),
        data,
        batch_sum_loss_fn,
        dtype=dtype,
        microbatch_size=microbatch_size,
    )

    def _smooth_loss(tr: SpinModel) -> jnp.ndarray:
        candidate = project_fit_update(tr, static, filter_spec, constraint)
        loss = mean_data_loss(candidate)
        return loss + l2_penalty_term(candidate, penalty_spec, l2_reg, loss.dtype)

    return _smooth_loss


class _OptaxCarry(NamedTuple):
    model: SpinModel
    opt_state: Any
    key: jnp.ndarray
    has_prev: jnp.ndarray
    prev_loss: jnp.ndarray
    patience_count: jnp.ndarray
    stopped: jnp.ndarray


class _LBFGSCarry(NamedTuple):
    trainable: SpinModel
    opt_state: Any
    has_prev: jnp.ndarray
    prev_loss: jnp.ndarray
    stopped: jnp.ndarray
    converged: jnp.ndarray


class _FISTACarry(NamedTuple):
    trainable: SpinModel
    fista_state: FISTAState
    has_prev: jnp.ndarray
    prev_loss: jnp.ndarray
    stopped: jnp.ndarray
    converged: jnp.ndarray


@eqx.filter_jit
def _joint_optax_scan(
    state: _OptaxCarry,
    data: Any,
    l1_reg: jnp.ndarray,
    l2_reg: jnp.ndarray,
    tol_val: jnp.ndarray,
    opt: optax.GradientTransformation,
    filter_spec: Any,
    penalty_spec: Any,
    constraint: Callable[[Any], Any] | None,
    batch_sum_loss_fn: BatchSumLossFn,
    *,
    n_steps_chunk: int,
    batch_size: int,
    use_minibatch: bool,
    use_tol: bool,
    required_patience: int,
    microbatch_size: int | None = None,
) -> tuple[_OptaxCarry, jnp.ndarray, jnp.ndarray]:
    """Fused JIT-compiled ``jax.lax.scan`` over first-order joint steps."""
    dtype = l2_reg.dtype

    def _one_step(
        cur_model: SpinModel,
        cur_opt_state: Any,
        cur_key: jnp.ndarray,
    ) -> tuple[SpinModel, Any, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        if use_minibatch:
            next_key, batch_key = jax.random.split(cur_key)
            batch = sample_minibatch(data, batch_size, batch_key)
        else:
            next_key = cur_key
            batch = data
        trainable, static = eqx.partition(cur_model, filter_spec)
        mean_data_loss = _make_mean_data_loss_fn(
            cur_model,
            batch,
            batch_sum_loss_fn,
            dtype=dtype,
            microbatch_size=microbatch_size,
        )

        def _total_loss(tr: Any) -> jnp.ndarray:
            mean_loss = mean_data_loss(eqx.combine(tr, static))
            return mean_loss + l1_l2_penalty_term(
                tr, penalty_spec, l1_reg, l2_reg, mean_loss.dtype
            )

        loss, grad = eqx.filter_value_and_grad(_total_loss)(trainable)
        grad = project_model_gradient(cur_model, grad, constraint)
        grad_norm = tree_l2_norm(grad) if use_tol else jnp.asarray(0.0, dtype=dtype)
        updates, next_opt_state = opt.update(grad, cur_opt_state, trainable)
        trainable = eqx.apply_updates(trainable, updates)
        next_model = project_fit_update(trainable, static, filter_spec, constraint)
        return next_model, next_opt_state, next_key, loss, grad_norm

    if not use_tol:

        def body_notol(
            carry: tuple[SpinModel, Any, jnp.ndarray],
            _unused: None,
        ) -> tuple[tuple[SpinModel, Any, jnp.ndarray], jnp.ndarray]:
            cur_m, cur_st, cur_k = carry
            next_m, next_st, next_k, loss, _ = _one_step(cur_m, cur_st, cur_k)
            return (next_m, next_st, next_k), loss

        (final_m, final_st, final_k), losses = jax.lax.scan(
            body_notol,
            (state.model, state.opt_state, state.key),
            xs=None,
            length=n_steps_chunk,
        )
        next_state = _OptaxCarry(
            model=final_m,
            opt_state=final_st,
            key=final_k,
            has_prev=jnp.asarray(True),
            prev_loss=losses[-1],
            patience_count=state.patience_count,
            stopped=state.stopped,
        )
        return next_state, jnp.asarray(n_steps_chunk, dtype=jnp.int32), losses

    def body_tol(
        carry: tuple[_OptaxCarry, jnp.ndarray],
        _: None,
    ) -> tuple[tuple[_OptaxCarry, jnp.ndarray], jnp.ndarray]:
        cur_state, cur_n = carry

        def _do(
            args: tuple[_OptaxCarry, jnp.ndarray],
        ) -> tuple[_OptaxCarry, jnp.ndarray, jnp.ndarray]:
            st, n_done = args
            next_m, next_opt_st, next_k, loss, gnorm = _one_step(
                st.model, st.opt_state, st.key
            )
            next_pat, now_stop = optax_patience_update(
                st.has_prev,
                st.prev_loss,
                loss,
                gnorm,
                st.patience_count,
                tol_val,
                required_patience,
            )
            out_state = _OptaxCarry(
                model=next_m,
                opt_state=next_opt_st,
                key=next_k,
                has_prev=jnp.asarray(True),
                prev_loss=loss,
                patience_count=next_pat,
                stopped=now_stop,
            )
            return out_state, n_done + jnp.asarray(1, dtype=jnp.int32), loss

        def _skip(
            args: tuple[_OptaxCarry, jnp.ndarray],
        ) -> tuple[_OptaxCarry, jnp.ndarray, jnp.ndarray]:
            st, n_done = args
            return st._replace(stopped=jnp.asarray(True)), n_done, st.prev_loss

        next_st, next_n, step_loss = jax.lax.cond(
            cur_state.stopped, _skip, _do, (cur_state, cur_n)
        )
        return (next_st, next_n), step_loss

    (final_state, n_completed), losses = jax.lax.scan(
        body_tol,
        (state, jnp.asarray(0, dtype=jnp.int32)),
        xs=None,
        length=n_steps_chunk,
    )
    return final_state, n_completed, losses


def _restore_leaf_dtypes(params: SpinModel, template: SpinModel) -> SpinModel:
    return cast(
        SpinModel,
        jax.tree.map(
            lambda leaf, original: leaf.astype(original.dtype), params, template
        ),
    )


@eqx.filter_jit
def _joint_lbfgs_scan(
    state: _LBFGSCarry,
    static: SpinModel,
    parameter_template: SpinModel | None,
    data: Any,
    l2_reg: jnp.ndarray,
    tol_val: jnp.ndarray,
    opt: optax.GradientTransformationExtraArgs,
    filter_spec: Any,
    penalty_spec: Any,
    constraint: Callable[[Any], Any] | None,
    batch_sum_loss_fn: BatchSumLossFn,
    *,
    n_steps_chunk: int,
    use_tol: bool,
    microbatch_size: int | None = None,
) -> tuple[_LBFGSCarry, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Fused JIT-compiled ``jax.lax.scan`` for joint L-BFGS optimization."""
    dtype = state.prev_loss.dtype

    def restore(tr: SpinModel) -> SpinModel:
        return (
            tr
            if parameter_template is None
            else _restore_leaf_dtypes(tr, parameter_template)
        )

    smooth_loss_fn = _make_smooth_loss_fn(
        restore(state.trainable),
        static,
        filter_spec,
        data,
        l2_reg,
        penalty_spec,
        constraint,
        batch_sum_loss_fn,
        dtype=dtype,
        microbatch_size=microbatch_size,
    )

    def value_fn(tr: SpinModel) -> jnp.ndarray:
        return smooth_loss_fn(restore(tr)).astype(dtype)

    def project_trainable(tr: SpinModel) -> SpinModel:
        projected = project_fit_update(restore(tr), static, filter_spec, constraint)
        tr_proj, _ = eqx.partition(projected, filter_spec)
        if parameter_template is not None:
            tr_proj = jax.tree.map(lambda leaf: leaf.astype(dtype), tr_proj)
        return cast(SpinModel, tr_proj)

    zero = jnp.asarray(0.0, dtype=dtype)
    use_cached = constraint is None and parameter_template is None

    def body(
        carry: tuple[_LBFGSCarry, jnp.ndarray],
        _: None,
    ) -> tuple[tuple[_LBFGSCarry, jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray]]:
        cur_state, cur_n = carry

        def _do(
            args: tuple[_LBFGSCarry, jnp.ndarray],
        ) -> tuple[_LBFGSCarry, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
            st, n_done = args
            next_tr, next_opt_st, loss, gnorm, stalled = _lbfgs_step_core(
                st.trainable,
                st.opt_state,
                value_fn,
                opt,
                project_fn=project_trainable,
                use_cached_value_and_grad=use_cached,
            )
            if use_tol:
                finite_step = jnp.isfinite(loss) & jnp.isfinite(gnorm)
                met_tol = finite_step & (gnorm <= tol_val)
                now_stop = stalled | met_tol
                now_conv = st.converged | met_tol
            else:
                now_stop = stalled
                now_conv = st.converged
            out_st = _LBFGSCarry(
                trainable=next_tr,
                opt_state=next_opt_st,
                has_prev=jnp.asarray(True),
                prev_loss=loss,
                stopped=now_stop,
                converged=now_conv,
            )
            return out_st, n_done + jnp.asarray(1, dtype=jnp.int32), loss, gnorm

        def _skip(
            args: tuple[_LBFGSCarry, jnp.ndarray],
        ) -> tuple[_LBFGSCarry, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
            st, n_done = args
            next_n = n_done if use_tol else n_done + jnp.asarray(1, dtype=jnp.int32)
            return st._replace(stopped=jnp.asarray(True)), next_n, st.prev_loss, zero

        next_st, next_n, step_loss, step_gnorm = jax.lax.cond(
            cur_state.stopped, _skip, _do, (cur_state, cur_n)
        )
        return (next_st, next_n), (step_loss, step_gnorm)

    (final_state, n_completed), (losses, gnorms) = jax.lax.scan(
        body,
        (state, jnp.asarray(0, dtype=jnp.int32)),
        xs=None,
        length=n_steps_chunk,
    )
    return final_state, n_completed, losses, gnorms


@eqx.filter_jit
def _init_joint_fista_state(
    trainable: SpinModel,
    static: SpinModel,
    filter_spec: Any,
    data: Any,
    l1_reg: jnp.ndarray,
    l2_reg: jnp.ndarray,
    penalty_spec: Any,
    batch_sum_loss_fn: BatchSumLossFn,
    *,
    init_step_size: float,
    microbatch_size: int | None = None,
) -> FISTAState:
    dtype = l2_reg.dtype
    smooth_loss_fn = _make_smooth_loss_fn(
        trainable,
        static,
        filter_spec,
        data,
        l2_reg,
        penalty_spec,
        None,
        batch_sum_loss_fn,
        dtype=dtype,
        microbatch_size=microbatch_size,
    )

    def init_total_loss(tr: SpinModel) -> jnp.ndarray:
        pen_part, _ = eqx.partition(tr, penalty_spec)
        return smooth_loss_fn(tr) + l1_reg * tree_l1_norm(pen_part)

    return init_fista_state(trainable, init_total_loss, init_step_size=init_step_size)


@eqx.filter_jit
def _joint_fista_scan(
    state: _FISTACarry,
    static: SpinModel,
    data: Any,
    l1_reg: jnp.ndarray,
    l2_reg: jnp.ndarray,
    tol_val: jnp.ndarray,
    filter_spec: Any,
    penalty_spec: Any,
    constraint: Callable[[Any], Any] | None,
    batch_sum_loss_fn: BatchSumLossFn,
    *,
    n_steps_chunk: int,
    use_tol: bool,
    microbatch_size: int | None = None,
) -> tuple[_FISTACarry, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Fused JIT-compiled ``jax.lax.scan`` for joint proximal FISTA optimization."""
    dtype = l2_reg.dtype
    smooth_loss_fn = _make_smooth_loss_fn(
        state.trainable,
        static,
        filter_spec,
        data,
        l2_reg,
        penalty_spec,
        None,
        batch_sum_loss_fn,
        dtype=dtype,
        microbatch_size=microbatch_size,
    )

    def nonsmooth_loss_fn(tr: SpinModel) -> jnp.ndarray:
        pen_part, _ = eqx.partition(tr, penalty_spec)
        return l1_reg * tree_l1_norm(pen_part)

    def prox_fn(u: SpinModel, step_size: jnp.ndarray) -> SpinModel:
        pen_part, unpen_part = eqx.partition(u, penalty_spec)
        u_thresh = eqx.combine(
            tree_soft_threshold(pen_part, step_size * l1_reg), unpen_part
        )
        projected = project_fit_update(u_thresh, static, filter_spec, constraint)
        tr_proj, _ = eqx.partition(projected, filter_spec)
        return cast(SpinModel, tr_proj)

    zero = jnp.asarray(0.0, dtype=dtype)

    if not use_tol:

        def body_notol(
            carry: tuple[SpinModel, FISTAState],
            _unused: None,
        ) -> tuple[tuple[SpinModel, FISTAState], tuple[jnp.ndarray, jnp.ndarray]]:
            tr, fst = carry
            next_tr, next_fst, loss, gmap, _ = fista_step(
                tr, fst, smooth_loss_fn, nonsmooth_loss_fn, prox_fn
            )
            return (next_tr, next_fst), (loss, gmap)

        (final_tr, final_fst), (losses, gmaps) = jax.lax.scan(
            body_notol,
            (state.trainable, state.fista_state),
            xs=None,
            length=n_steps_chunk,
        )
        next_st = _FISTACarry(
            trainable=final_tr,
            fista_state=final_fst,
            has_prev=jnp.asarray(True),
            prev_loss=losses[-1],
            stopped=state.stopped,
            converged=state.converged,
        )
        return next_st, jnp.asarray(n_steps_chunk, dtype=jnp.int32), losses, gmaps

    def body_tol(
        carry: tuple[_FISTACarry, jnp.ndarray],
        _: None,
    ) -> tuple[tuple[_FISTACarry, jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray]]:
        cur_state, cur_n = carry

        def _do(
            args: tuple[_FISTACarry, jnp.ndarray],
        ) -> tuple[_FISTACarry, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
            st, n_done = args
            next_tr, next_fst, loss, gmap_norm, accepted = fista_step(
                st.trainable, st.fista_state, smooth_loss_fn, nonsmooth_loss_fn, prox_fn
            )
            finite_step = jnp.isfinite(loss) & jnp.isfinite(gmap_norm)
            met_tol = accepted & finite_step & (gmap_norm <= tol_val)
            out_st = _FISTACarry(
                trainable=next_tr,
                fista_state=next_fst,
                has_prev=st.has_prev | accepted,
                prev_loss=jnp.where(accepted, loss, st.prev_loss),
                stopped=met_tol,
                converged=st.converged | met_tol,
            )
            return out_st, n_done + jnp.asarray(1, dtype=jnp.int32), loss, gmap_norm

        def _skip(
            args: tuple[_FISTACarry, jnp.ndarray],
        ) -> tuple[_FISTACarry, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
            st, n_done = args
            return st._replace(stopped=jnp.asarray(True)), n_done, st.prev_loss, zero

        next_st, next_n, step_loss, step_gmap = jax.lax.cond(
            cur_state.stopped, _skip, _do, (cur_state, cur_n)
        )
        return (next_st, next_n), (step_loss, step_gmap)

    (final_state, n_completed), (losses, gmaps) = jax.lax.scan(
        body_tol,
        (state, jnp.asarray(0, dtype=jnp.int32)),
        xs=None,
        length=n_steps_chunk,
    )
    return final_state, n_completed, losses, gmaps


@eqx.filter_jit
def _evaluate_data_loss(
    model: SpinModel,
    data: Any,
    batch_sum_loss_fn: BatchSumLossFn,
    microbatch_size: int | None = None,
) -> jnp.ndarray:
    dtype = jnp.result_type(widest_float_dtype(model), jnp.float32)
    return _make_mean_data_loss_fn(
        model, data, batch_sum_loss_fn, dtype=dtype, microbatch_size=microbatch_size
    )(model)


def solve_joint[ModelT: SpinModel](
    model: ModelT,
    data: Any,
    batch_sum_loss_fn: BatchSumLossFn,
    *,
    solver: Solver,
    penalty: Penalty,
    filter_spec: Any = None,
    constraint: Constraint | None = None,
    microbatch_size: int | None = None,
    metric: HistoryMetric,
    desc: str,
    verbose: bool = False,
    key: jnp.ndarray | None = None,
) -> FitResult[ModelT]:
    """Minimize ``mean(batch_sum_loss_fn) + Penalty`` jointly over ``model``."""
    if isinstance(solver, LBFGS) and _contains_box_constraint(constraint):
        raise ValueError(
            'LBFGS does not support non-smooth box constraints '
            '(ClipCouplings, NonnegativeCouplings); use FISTA or Optax instead.'
        )
    cur_model = project_model(model, constraint)
    resolved_filter_spec = resolve_filter_spec(cur_model, filter_spec)
    penalty_spec = default_penalty_filter_spec(
        cur_model,
        filter_spec=resolved_filter_spec,
        penalize_fields=penalty.penalize_fields,
    )
    trainable, static = eqx.partition(cur_model, resolved_filter_spec)
    leaves = tree_inexact_leaves(trainable)
    dtype = jnp.result_type(widest_float_dtype(cur_model), jnp.float32)
    data_prep = _prepare_data_pytree(data, dtype)
    n_data = _data_n_samples(data_prep)

    if isinstance(solver, Optax):
        resolved_batch_size = validate_batch_size(solver.batch_size, n_data)
        use_minibatch = resolved_batch_size < n_data
        if use_minibatch and key is None:
            raise ValueError(
                'key is required when minibatching (batch_size < n_samples)'
            )

    if solver.max_steps == 0:
        return FitResult(
            model=cur_model,
            final_data_loss=_evaluate_data_loss(
                cur_model, data_prep, batch_sum_loss_fn, microbatch_size
            ),
            history=jnp.asarray([], dtype=dtype),
            metric=metric,
            converged=False if solver.tol is not None else None,
        )

    if not leaves:
        const_loss = _evaluate_data_loss(
            cur_model, data_prep, batch_sum_loss_fn, microbatch_size
        )
        n_recorded = 1 if solver.tol is not None else solver.max_steps
        return FitResult(
            model=cur_model,
            final_data_loss=const_loss,
            history=jnp.full((n_recorded,), const_loss, dtype=const_loss.dtype),
            metric=metric,
            converged=True if solver.tol is not None else None,
        )

    use_tol = solver.tol is not None
    tol_arr = jnp.asarray(0.0 if solver.tol is None else solver.tol, dtype=dtype)
    l2_arr = jnp.asarray(penalty.l2, dtype=dtype)

    def _format_chunk_step(
        next_st: Any,
        n_comp: jnp.ndarray,
        ch_losses: jnp.ndarray,
        chunk_len: int,
        extra_label: str | None = None,
        extra_vals: jnp.ndarray | None = None,
    ) -> tuple[Any, jnp.ndarray, int, bool, dict[str, Any]]:
        n_done = int(n_comp) if use_tol else chunk_len
        postfix: dict[str, Any] = {}
        if verbose:
            loss_v = (
                float(ch_losses[n_done - 1]) if n_done > 0 else float(next_st.prev_loss)
            )
            postfix = {'loss': f'{loss_v:.4f}'}
            if extra_label is not None and extra_vals is not None:
                extra_v = float(extra_vals[n_done - 1]) if n_done > 0 else 0.0
                postfix[extra_label] = f'{extra_v:.2e}'
        return next_st, ch_losses, n_done, use_tol and bool(next_st.stopped), postfix

    if isinstance(solver, LBFGS):
        opt = make_lbfgs_optimizer(
            memory_size=solver.memory_size,
            max_linesearch_steps=solver.max_linesearch_steps,
        )
        # Optax's line search initializes scalars from its first parameter leaf.
        # Use one solver dtype even when the first or only trainable leaf is narrower.
        parameter_template = (
            trainable if any(leaf.dtype != dtype for leaf in leaves) else None
        )
        working_params = (
            trainable
            if parameter_template is None
            else jax.tree.map(lambda leaf: leaf.astype(dtype), trainable)
        )
        init_lbfgs = _LBFGSCarry(
            trainable=working_params,
            opt_state=opt.init(working_params),
            has_prev=jnp.asarray(False),
            prev_loss=jnp.asarray(0.0, dtype=dtype),
            stopped=jnp.asarray(False),
            converged=jnp.asarray(False),
        )

        def _lbfgs_chunk(
            st: _LBFGSCarry, chunk_len: int
        ) -> tuple[_LBFGSCarry, jnp.ndarray, int, bool, dict[str, Any]]:
            next_st, n_comp, ch_losses, ch_gnorms = _joint_lbfgs_scan(
                st,
                static,
                parameter_template,
                data_prep,
                l2_arr,
                tol_arr,
                opt,
                resolved_filter_spec,
                penalty_spec,
                constraint,
                batch_sum_loss_fn,
                n_steps_chunk=chunk_len,
                use_tol=use_tol,
                microbatch_size=microbatch_size,
            )
            return _format_chunk_step(
                next_st, n_comp, ch_losses, chunk_len, 'gnorm', ch_gnorms
            )

        final_lbfgs, losses_out = run_chunked_scan(
            solver.max_steps,
            init_lbfgs,
            _lbfgs_chunk,
            dtype=dtype,
            desc=f'{desc} (L-BFGS)',
            verbose=verbose,
        )
        fitted_params = final_lbfgs.trainable
        if parameter_template is not None:
            fitted_params = _restore_leaf_dtypes(fitted_params, parameter_template)
        final_model = cast(ModelT, eqx.combine(fitted_params, static))
        converged = bool(final_lbfgs.converged) if use_tol else None

    elif isinstance(solver, FISTA):
        l1_arr = jnp.asarray(penalty.l1, dtype=dtype)
        fista_state = _init_joint_fista_state(
            trainable,
            static,
            resolved_filter_spec,
            data_prep,
            l1_arr,
            l2_arr,
            penalty_spec,
            batch_sum_loss_fn,
            init_step_size=solver.init_step_size,
            microbatch_size=microbatch_size,
        )
        init_fista = _FISTACarry(
            trainable=trainable,
            fista_state=fista_state,
            has_prev=jnp.asarray(False),
            prev_loss=jnp.asarray(0.0, dtype=dtype),
            stopped=jnp.asarray(False),
            converged=jnp.asarray(False),
        )

        def _fista_chunk(
            st: _FISTACarry, chunk_len: int
        ) -> tuple[_FISTACarry, jnp.ndarray, int, bool, dict[str, Any]]:
            next_st, n_comp, ch_losses, ch_gmaps = _joint_fista_scan(
                st,
                static,
                data_prep,
                l1_arr,
                l2_arr,
                tol_arr,
                resolved_filter_spec,
                penalty_spec,
                constraint,
                batch_sum_loss_fn,
                n_steps_chunk=chunk_len,
                use_tol=use_tol,
                microbatch_size=microbatch_size,
            )
            return _format_chunk_step(
                next_st, n_comp, ch_losses, chunk_len, 'res', ch_gmaps
            )

        final_fista, losses_out = run_chunked_scan(
            solver.max_steps,
            init_fista,
            _fista_chunk,
            dtype=dtype,
            desc=f'{desc} (FISTA)',
            verbose=verbose,
        )
        final_model = cast(ModelT, eqx.combine(final_fista.trainable, static))
        converged = bool(final_fista.converged) if use_tol else None

    else:
        opt_tx, opt_state = solver.init_state(trainable)
        l1_arr = jnp.asarray(penalty.l1, dtype=dtype)
        required_patience = solver.patience
        init_optax = _OptaxCarry(
            model=cur_model,
            opt_state=opt_state,
            key=jax.random.PRNGKey(0) if key is None else key,
            has_prev=jnp.asarray(False),
            prev_loss=jnp.asarray(0.0, dtype=dtype),
            patience_count=jnp.asarray(0, dtype=jnp.int32),
            stopped=jnp.asarray(False),
        )

        def _optax_chunk(
            st: _OptaxCarry, chunk_len: int
        ) -> tuple[_OptaxCarry, jnp.ndarray, int, bool, dict[str, Any]]:
            next_st, n_comp, ch_losses = _joint_optax_scan(
                st,
                data_prep,
                l1_arr,
                l2_arr,
                tol_arr,
                opt_tx,
                resolved_filter_spec,
                penalty_spec,
                constraint,
                batch_sum_loss_fn,
                n_steps_chunk=chunk_len,
                batch_size=resolved_batch_size,
                use_minibatch=use_minibatch,
                use_tol=use_tol,
                required_patience=required_patience,
                microbatch_size=microbatch_size,
            )
            return _format_chunk_step(next_st, n_comp, ch_losses, chunk_len)

        final_optax, losses_out = run_chunked_scan(
            solver.max_steps,
            init_optax,
            _optax_chunk,
            dtype=dtype,
            desc=desc,
            verbose=verbose,
        )
        final_model = cast(ModelT, final_optax.model)
        converged = bool(final_optax.stopped) if use_tol else None

    return FitResult(
        model=final_model,
        final_data_loss=_evaluate_data_loss(
            final_model, data_prep, batch_sum_loss_fn, microbatch_size
        ),
        history=losses_out,
        metric=metric,
        converged=converged,
    )
