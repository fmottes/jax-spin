"""Reusable JAX/Equinox L-BFGS, FISTA, and batched Optax optimization helpers."""

import functools
from collections.abc import Callable
from typing import Any, NamedTuple, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import optax


def tree_inexact_leaves(tree: Any) -> list[jnp.ndarray]:
    """Return all inexact JAX array leaves of a PyTree."""
    return [
        leaf for leaf in jax.tree_util.tree_leaves(tree) if eqx.is_inexact_array(leaf)
    ]


def tree_l2_norm(tree: Any) -> jnp.ndarray:
    """Compute the Euclidean (L2) norm across all array leaves of a PyTree."""
    leaves = tree_inexact_leaves(tree)
    if not leaves:
        return jnp.asarray(0.0)
    sq_sum = sum(
        (jnp.sum(leaf**2) for leaf in leaves),
        start=jnp.asarray(0.0, dtype=leaves[0].dtype),
    )
    return jnp.sqrt(sq_sum)


def tree_l1_norm(tree: Any) -> jnp.ndarray:
    """Compute the L1 norm across all array leaves of a PyTree."""
    leaves = tree_inexact_leaves(tree)
    if not leaves:
        return jnp.asarray(0.0)
    return sum(
        (jnp.sum(jnp.abs(leaf)) for leaf in leaves),
        start=jnp.asarray(0.0, dtype=leaves[0].dtype),
    )


def tree_dot(a: Any, b: Any) -> jnp.ndarray:
    """Compute the inner product ``<a, b>`` across all matching array leaves."""
    leaves_a = tree_inexact_leaves(a)
    leaves_b = tree_inexact_leaves(b)
    if not leaves_a:
        return jnp.asarray(0.0)
    dtype = jnp.result_type(
        jnp.float32, *(leaf.dtype for leaf in (*leaves_a, *leaves_b))
    )
    return sum(
        (
            jnp.sum(la.astype(dtype) * lb.astype(dtype))
            for la, lb in zip(leaves_a, leaves_b, strict=True)
        ),
        start=jnp.asarray(0.0, dtype=dtype),
    )


def tree_all_finite(tree: Any) -> jnp.ndarray:
    """Return a scalar boolean array indicating whether all array leaves are finite."""
    leaves = tree_inexact_leaves(tree)
    if not leaves:
        return jnp.asarray(True)
    result = jnp.asarray(True)
    for leaf in leaves:
        result = result & jnp.all(jnp.isfinite(leaf))
    return result


def tree_add_scaled[PyTreeT](
    a: PyTreeT, b: PyTreeT, scale: jnp.ndarray | float
) -> PyTreeT:
    """Compute ``a + scale * b`` over all array leaves, preserving ``a``'s leaf dtypes."""

    def add(leaf: jnp.ndarray, direction: jnp.ndarray) -> jnp.ndarray:
        dtype = jnp.result_type(leaf.dtype, jnp.float32)
        scaled = jnp.asarray(scale, dtype=dtype) * direction.astype(dtype)
        return (leaf.astype(dtype) + scaled).astype(leaf.dtype)

    return cast(PyTreeT, jax.tree_util.tree_map(add, a, b))


def tree_sub[PyTreeT](a: PyTreeT, b: PyTreeT) -> PyTreeT:
    """Compute ``a - b`` over all array leaves."""
    return cast(PyTreeT, jax.tree_util.tree_map(lambda la, lb: la - lb, a, b))


def soft_threshold(x: jnp.ndarray, threshold: jnp.ndarray | float) -> jnp.ndarray:
    """Elementwise soft-thresholding producing exact ``+0.0`` when ``|x| <= threshold``."""
    thr = jnp.asarray(threshold, dtype=x.dtype)
    return jnp.where(jnp.abs(x) > thr, x - jnp.sign(x) * thr, jnp.zeros_like(x))


def tree_soft_threshold[PyTreeT](
    tree: PyTreeT, threshold: jnp.ndarray | float
) -> PyTreeT:
    """Apply exact soft-thresholding to every array leaf of a PyTree."""
    return cast(
        PyTreeT, jax.tree_util.tree_map(lambda x: soft_threshold(x, threshold), tree)
    )


@functools.lru_cache(maxsize=32)
def make_lbfgs_optimizer(
    *,
    memory_size: int = 10,
    max_linesearch_steps: int = 20,
) -> optax.GradientTransformationExtraArgs:
    """Create a cached Optax L-BFGS optimizer configured with a strong-Wolfe zoom linesearch."""
    return optax.lbfgs(
        memory_size=memory_size,
        linesearch=optax.scale_by_zoom_linesearch(
            max_linesearch_steps=max_linesearch_steps,
            initial_guess_strategy='one',
        ),
    )


def _lbfgs_step_core[PyTreeT](
    params: PyTreeT,
    opt_state: Any,
    value_fn: Callable[[PyTreeT], jnp.ndarray],
    opt: optax.GradientTransformationExtraArgs,
    *,
    project_fn: Callable[[PyTreeT], PyTreeT] | None = None,
    use_cached_value_and_grad: bool = False,
) -> tuple[PyTreeT, Any, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Perform one L-BFGS update step and report whether it stalled at machine precision."""
    if use_cached_value_and_grad:
        value_and_grad_fn = optax.value_and_grad_from_state(value_fn)
        loss, grad = value_and_grad_fn(params, state=opt_state)
    else:
        loss, grad = eqx.filter_value_and_grad(value_fn)(params)

    grad_norm = tree_l2_norm(grad)
    dtype = grad_norm.dtype
    zero_scalar = jnp.asarray(0.0, dtype=dtype)
    can_step = jnp.isfinite(loss) & tree_all_finite(grad) & (grad_norm > zero_scalar)

    def _take_step(
        args: tuple[PyTreeT, Any, jnp.ndarray, PyTreeT],
    ) -> tuple[PyTreeT, Any, jnp.ndarray]:
        p, st, val, g = args
        updates, cand_state = opt.update(
            g,
            st,
            p,
            value=val,
            grad=g,
            value_fn=value_fn,
        )
        updates = jax.tree_util.tree_map(
            lambda u, lp: u.astype(lp.dtype) if eqx.is_array(u) else u,
            updates,
            p,
        )
        cand_params = eqx.apply_updates(p, updates)
        if project_fn is not None:
            cand_params = project_fn(cand_params)
        valid = tree_all_finite(cand_params)
        next_p = jax.tree_util.tree_map(
            lambda new, old: jnp.where(valid, new.astype(old.dtype), old),
            cand_params,
            p,
        )
        next_st = jax.tree_util.tree_map(
            lambda new, old: (
                jnp.where(valid, new.astype(old.dtype), old)
                if eqx.is_array(new)
                else new
            ),
            cand_state,
            st,
        )
        moved = tree_l2_norm(tree_sub(next_p, p)) > zero_scalar
        stalled = (~valid) | (~moved)
        return next_p, next_st, stalled

    def _no_step(
        args: tuple[PyTreeT, Any, jnp.ndarray, PyTreeT],
    ) -> tuple[PyTreeT, Any, jnp.ndarray]:
        p, st, _, _ = args
        return p, st, jnp.asarray(True)

    next_params, next_opt_state, stalled = jax.lax.cond(
        can_step,
        _take_step,
        _no_step,
        (params, opt_state, loss, grad),
    )
    return next_params, next_opt_state, loss, grad_norm, stalled


def _broadcast_lane_mask(mask: jnp.ndarray, leaf: jnp.ndarray) -> jnp.ndarray:
    """Reshape a 1D ``(B,)`` boolean/scalar mask to broadcast over a batched leaf ``(B, ...)``."""
    return mask.reshape((mask.shape[0],) + (1,) * (leaf.ndim - 1))


def _tree_select_batched[PyTreeT](mask: jnp.ndarray, a: PyTreeT, b: PyTreeT) -> PyTreeT:
    """Select per-lane leaves from ``a`` where ``mask`` is True, else ``b``."""
    return cast(
        PyTreeT,
        jax.tree_util.tree_map(
            lambda la, lb: (
                jnp.where(_broadcast_lane_mask(mask, la), la, lb)
                if eqx.is_array(la)
                else la
            ),
            a,
            b,
        ),
    )


def _tree_add_batched_step[PyTreeT](
    params: PyTreeT,
    direction: PyTreeT,
    alphas: jnp.ndarray,
) -> PyTreeT:
    """Compute ``params + alphas[:, ...] * direction`` across a batched PyTree."""
    return cast(
        PyTreeT,
        jax.tree_util.tree_map(
            lambda p, d: p + _broadcast_lane_mask(alphas.astype(p.dtype), p) * d,
            params,
            direction,
        ),
    )


class _BatchedLBFGSCarry(NamedTuple):
    params: Any
    opt_state: Any
    losses: jnp.ndarray
    grads: Any
    stopped: jnp.ndarray
    converged: jnp.ndarray
    n_active: jnp.ndarray


def solve_lbfgs_batched_with_status[PyTreeT, DataT](
    init_params: PyTreeT,
    batch_data: DataT,
    value_fn: Callable[[PyTreeT, DataT], jnp.ndarray],
    *,
    max_steps: int,
    memory_size: int = 10,
    max_linesearch_steps: int = 20,
    tol: float | jnp.ndarray | None = None,
    project_fn: Callable[[PyTreeT, DataT], PyTreeT] | None = None,
    use_cached_value_and_grad: bool = True,
) -> tuple[PyTreeT, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Solve a batch of independent smooth problems with outer ``lax.scan`` and Armijo backtracking.

    Returns:
        Tuple ``(final_params, losses, converged, n_steps_used)`` where
        ``final_params`` has leading axis ``B``, ``losses`` has shape
        ``(B, max_steps)``, ``converged`` has shape ``(B,)``, and
        ``n_steps_used`` is a scalar ``int32`` count of active scan steps.
    """
    lbfgs_dir = optax.scale_by_lbfgs(memory_size=memory_size)
    vmapped_val = jax.vmap(value_fn)
    vmapped_vg = jax.vmap(eqx.filter_value_and_grad(value_fn))
    vmapped_proj = jax.vmap(project_fn) if project_fn is not None else None
    vmapped_dir_update = jax.vmap(lbfgs_dir.update)
    vmapped_l2 = jax.vmap(tree_l2_norm)
    vmapped_dot = jax.vmap(tree_dot)
    vmapped_finite = jax.vmap(tree_all_finite)

    init_states = jax.vmap(lbfgs_dir.init)(init_params)
    init_losses, init_grads = vmapped_vg(init_params, batch_data)
    batch_size = init_losses.shape[0]
    dtype = init_losses.dtype
    eps = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    eps_stop = eps
    zero_scalar = jnp.asarray(0.0, dtype=dtype)
    one_scalar = jnp.asarray(1.0, dtype=dtype)
    c1 = jnp.asarray(1e-4, dtype=dtype)
    ls_beta = jnp.asarray(0.5, dtype=dtype)
    tol_val = jnp.asarray(tol, dtype=dtype) if tol is not None else None

    def _project_batch(p_b: PyTreeT) -> PyTreeT:
        if vmapped_proj is None:
            return p_b
        return cast(PyTreeT, vmapped_proj(p_b, batch_data))

    def body(
        carry: _BatchedLBFGSCarry,
        _: None,
    ) -> tuple[_BatchedLBFGSCarry, jnp.ndarray]:
        def _skip_all(c: _BatchedLBFGSCarry) -> tuple[_BatchedLBFGSCarry, jnp.ndarray]:
            return c, c.losses

        def _step_chunk(
            c: _BatchedLBFGSCarry,
        ) -> tuple[_BatchedLBFGSCarry, jnp.ndarray]:
            p = cast(PyTreeT, c.params)
            if use_cached_value_and_grad:
                ls, gr = c.losses, cast(PyTreeT, c.grads)
            else:
                ls, gr = vmapped_vg(p, batch_data)

            grad_norms = vmapped_l2(gr)
            finite_step = jnp.isfinite(ls) & vmapped_finite(gr)
            lane_active = (~c.stopped) & finite_step & (grad_norms > eps_stop)
            zero_grads = jax.tree_util.tree_map(jnp.zeros_like, gr)
            gr_eff = _tree_select_batched(lane_active, gr, zero_grads)

            precond_b, cand_lbfgs_st = vmapped_dir_update(gr_eff, c.opt_state, p)
            dirs_b = jax.tree_util.tree_map(lambda d: -d, precond_b)
            slopes_b = vmapped_dot(gr_eff, dirs_b)

            bad_dir = lane_active & (
                (~jnp.isfinite(slopes_b)) | (slopes_b >= zero_scalar)
            )
            neg_gr = jax.tree_util.tree_map(lambda g: -g, gr_eff)
            dirs_b = _tree_select_batched(bad_dir, neg_gr, dirs_b)
            slopes_b = jnp.where(bad_dir, -(grad_norms**2), slopes_b)

            eps_tol = jnp.asarray(10.0, dtype=dtype) * eps * (one_scalar + jnp.abs(ls))
            alphas0 = jnp.where(lane_active, one_scalar, zero_scalar)
            cand_p0 = _project_batch(_tree_add_batched_step(p, dirs_b, alphas0))
            loss0, grad0 = vmapped_vg(cand_p0, batch_data)
            ok0 = (~lane_active) | (
                jnp.isfinite(loss0) & (loss0 <= ls + c1 * alphas0 * slopes_b + eps_tol)
            )

            def _accept_unit(
                bt_args: tuple[PyTreeT, jnp.ndarray, PyTreeT, jnp.ndarray],
            ) -> tuple[PyTreeT, jnp.ndarray, PyTreeT, jnp.ndarray]:
                return bt_args

            def _backtrack_and_regrad(
                bt_args: tuple[PyTreeT, jnp.ndarray, PyTreeT, jnp.ndarray],
            ) -> tuple[PyTreeT, jnp.ndarray, PyTreeT, jnp.ndarray]:
                p0, l0, g0, init_ok = bt_args

                def _bt_cond(
                    bt_carry: tuple[
                        jnp.ndarray, PyTreeT, jnp.ndarray, jnp.ndarray, jnp.ndarray
                    ],
                ) -> jnp.ndarray:
                    _, _, _, cur_ok, count = bt_carry
                    return (~jnp.all(cur_ok)) & (count < (max_linesearch_steps - 1))

                def _bt_body(
                    bt_carry: tuple[
                        jnp.ndarray, PyTreeT, jnp.ndarray, jnp.ndarray, jnp.ndarray
                    ],
                ) -> tuple[jnp.ndarray, PyTreeT, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
                    cur_alpha, cur_p, cur_l, cur_ok, count = bt_carry
                    next_alpha = jnp.where(cur_ok, cur_alpha, cur_alpha * ls_beta)
                    trial_p = _project_batch(
                        _tree_add_batched_step(p, dirs_b, next_alpha)
                    )
                    trial_l = vmapped_val(trial_p, batch_data)
                    trial_ok = cur_ok | (
                        jnp.isfinite(trial_l)
                        & (trial_l <= ls + c1 * next_alpha * slopes_b + eps_tol)
                    )
                    upd = (~cur_ok) & trial_ok
                    out_p = _tree_select_batched(upd, trial_p, cur_p)
                    out_l = jnp.where(upd, trial_l, cur_l)
                    return (
                        next_alpha,
                        out_p,
                        out_l,
                        trial_ok,
                        count + jnp.asarray(1, dtype=jnp.int32),
                    )

                _, bt_p, bt_l, bt_ok, _ = jax.lax.while_loop(
                    _bt_cond,
                    _bt_body,
                    (alphas0, p0, l0, init_ok, jnp.asarray(0, dtype=jnp.int32)),
                )
                re_l, re_g = vmapped_vg(bt_p, batch_data)
                merged_l = jnp.where(init_ok, l0, re_l)
                merged_g = _tree_select_batched(init_ok, g0, re_g)
                return bt_p, merged_l, merged_g, bt_ok

            cand_p, cand_l, cand_g, ls_ok = jax.lax.cond(
                jnp.all(ok0),
                _accept_unit,
                _backtrack_and_regrad,
                (cand_p0, loss0, grad0, ok0),
            )

            valid = lane_active & ls_ok & vmapped_finite(cand_p) & jnp.isfinite(cand_l)
            next_p = _tree_select_batched(valid, cand_p, p)
            next_st = _tree_select_batched(valid, cand_lbfgs_st, c.opt_state)
            next_l = jnp.where(valid, cand_l, ls)
            next_g = _tree_select_batched(valid, cand_g, gr)
            moved = vmapped_l2(tree_sub(next_p, p)) > zero_scalar
            stalled = (~valid) | (~moved)

            if tol_val is None:
                now_sp = c.stopped | stalled
                now_cv = c.converged | (finite_step & (grad_norms <= eps_stop))
            else:
                met_tol = finite_step & (grad_norms <= tol_val)
                now_sp = c.stopped | stalled | met_tol
                now_cv = c.converged | met_tol

            next_carry = _BatchedLBFGSCarry(
                params=next_p,
                opt_state=next_st,
                losses=next_l,
                grads=next_g,
                stopped=now_sp,
                converged=now_cv,
                n_active=c.n_active + jnp.asarray(1, dtype=jnp.int32),
            )
            return next_carry, ls

        return cast(
            tuple[_BatchedLBFGSCarry, jnp.ndarray],
            jax.lax.cond(jnp.all(carry.stopped), _skip_all, _step_chunk, carry),
        )

    init_carry = _BatchedLBFGSCarry(
        params=init_params,
        opt_state=init_states,
        losses=init_losses,
        grads=init_grads,
        stopped=jnp.zeros((batch_size,), dtype=jnp.bool_),
        converged=jnp.zeros((batch_size,), dtype=jnp.bool_),
        n_active=jnp.asarray(0, dtype=jnp.int32),
    )
    final_carry, losses_tb = jax.lax.scan(
        body,
        init_carry,
        xs=None,
        length=max_steps,
    )
    steps_used = (
        final_carry.n_active
        if tol_val is not None
        else jnp.asarray(max_steps, dtype=jnp.int32)
    )
    return (
        cast(PyTreeT, final_carry.params),
        jnp.swapaxes(losses_tb, 0, 1),
        final_carry.converged,
        steps_used,
    )


class FISTAState(NamedTuple):
    """State for FISTA proximal gradient optimization with adaptive restart."""

    y: Any
    t: jnp.ndarray
    step_size: jnp.ndarray
    prev_total_loss: jnp.ndarray


def init_fista_state[PyTreeT](
    init_params: PyTreeT,
    total_loss_fn: Callable[[PyTreeT], jnp.ndarray],
    *,
    init_step_size: float = 1.0,
) -> FISTAState:
    """Initialize :class:`FISTAState` at ``init_params``."""
    init_loss = total_loss_fn(init_params)
    dtype = jnp.result_type(init_loss.dtype, jnp.float32)
    info = jnp.finfo(dtype)
    if not float(info.tiny) <= init_step_size <= float(info.max):
        raise ValueError(
            f'init_step_size={init_step_size!r} is outside the normal range of {dtype}'
        )
    init_loss = init_loss.astype(dtype)
    return FISTAState(
        y=init_params,
        t=jnp.asarray(1.0, dtype=dtype),
        step_size=jnp.asarray(init_step_size, dtype=dtype),
        prev_total_loss=init_loss,
    )


def fista_step[PyTreeT](
    params: PyTreeT,
    state: FISTAState,
    smooth_loss_fn: Callable[[PyTreeT], jnp.ndarray],
    nonsmooth_loss_fn: Callable[[PyTreeT], jnp.ndarray],
    prox_fn: Callable[[PyTreeT, jnp.ndarray], PyTreeT],
    *,
    backtrack_beta: float = 0.5,
    step_grow: float = 1.2,
    max_step_size: float = 100.0,
    min_step_size: float = 1e-12,
    max_backtrack: int = 40,
    active: jnp.ndarray | None = None,
) -> tuple[PyTreeT, FISTAState, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Perform one FISTA step with backtracking and O'Donoghue-Candes adaptive restart."""
    y = state.y
    t = state.t
    f_y, grad_y = eqx.filter_value_and_grad(smooth_loss_fn)(y)
    dtype = state.step_size.dtype
    f_y = f_y.astype(dtype)

    eta_init = state.step_size
    beta = jnp.asarray(backtrack_beta, dtype=dtype)
    min_eta = jnp.minimum(eta_init, jnp.asarray(min_step_size, dtype=dtype))
    eps = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    eps_tol = (
        jnp.asarray(10.0, dtype=dtype)
        * eps
        * (jnp.asarray(1.0, dtype=dtype) + jnp.abs(f_y))
    )

    def _eval_candidate(eta: jnp.ndarray) -> tuple[PyTreeT, jnp.ndarray, jnp.ndarray]:
        u = tree_add_scaled(y, grad_y, -eta)
        x_cand = prox_fn(u, eta)
        f_cand = smooth_loss_fn(x_cand).astype(dtype)
        diff = tree_sub(x_cand, y)
        quad_bound = (
            f_y + tree_dot(grad_y, diff) + 0.5 * (tree_dot(diff, diff) / eta) + eps_tol
        )
        ok = jnp.isfinite(f_cand) & (f_cand <= quad_bound)
        if active is not None:
            ok = (~active) | ok
        return x_cand, f_cand, ok

    x_init, f_init, ok_init = _eval_candidate(eta_init)

    def _bt_cond(
        carry: tuple[jnp.ndarray, PyTreeT, jnp.ndarray, jnp.ndarray, jnp.ndarray],
    ) -> jnp.ndarray:
        eta, _, _, ok, count = carry
        return (~ok) & (count < max_backtrack) & (eta > min_eta)

    def _bt_body(
        carry: tuple[jnp.ndarray, PyTreeT, jnp.ndarray, jnp.ndarray, jnp.ndarray],
    ) -> tuple[jnp.ndarray, PyTreeT, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        eta, _, _, _, count = carry
        new_eta = jnp.maximum(eta * beta, min_eta)
        x_new, f_new, ok_new = _eval_candidate(new_eta)
        return new_eta, x_new, f_new, ok_new, count + 1

    eta, x_cand, f_cand, line_search_ok, _ = jax.lax.while_loop(
        _bt_cond,
        _bt_body,
        (eta_init, x_init, f_init, ok_init, jnp.asarray(0, dtype=jnp.int32)),
    )

    g_cand = nonsmooth_loss_fn(x_cand)
    total_cand = f_cand + g_cand

    y_minus_xcand = tree_sub(y, x_cand)
    diff_sq = tree_dot(y_minus_xcand, y_minus_xcand)
    quad_term = 0.5 * (diff_sq / eta)
    # A rounded-away update provides no evidence of stationarity. Probe at a
    # step size based on parameter precision, even with wider solver scalars.
    parameter_eps = max(
        (float(jnp.finfo(leaf.dtype).eps) for leaf in tree_inexact_leaves(y)),
        default=float(jnp.finfo(dtype).eps),
    )
    min_probe = jnp.sqrt(jnp.asarray(parameter_eps, dtype=dtype))
    needs_probe = (diff_sq == 0.0) & (eta < min_probe) & line_search_ok

    def probe(_: None) -> jnp.ndarray:
        candidate = prox_fn(tree_add_scaled(y, grad_y, -min_probe), min_probe)
        diff = tree_sub(y, candidate)
        return jnp.sqrt(tree_dot(diff, diff)) / min_probe

    grad_map_norm = jax.lax.cond(
        needs_probe, probe, lambda _: jnp.sqrt(diff_sq) / eta, None
    )

    overshot = (
        (~line_search_ok)
        | (~jnp.isfinite(total_cand))
        | (total_cand > state.prev_total_loss + eps_tol)
    )
    accepted = ~overshot

    step_diff = tree_sub(x_cand, params)
    grad_restart = tree_dot(y_minus_xcand, step_diff) > 0.0
    do_restart = overshot | grad_restart

    next_params = jax.tree_util.tree_map(
        lambda new, old: jnp.where(overshot, old, new), x_cand, params
    )
    next_total_loss = jnp.where(overshot, state.prev_total_loss, total_cand)

    t_next_accel = jnp.asarray(0.5, dtype=dtype) * (
        jnp.asarray(1.0, dtype=dtype)
        + jnp.sqrt(jnp.asarray(1.0, dtype=dtype) + 4.0 * t * t)
    )
    momentum = (t - jnp.asarray(1.0, dtype=dtype)) / t_next_accel
    y_accel = tree_add_scaled(x_cand, step_diff, momentum)

    next_t = jnp.where(do_restart, jnp.asarray(1.0, dtype=dtype), t_next_accel)
    next_y = jax.tree_util.tree_map(
        lambda x_cur, y_acc: jnp.where(do_restart, x_cur, y_acc),
        next_params,
        y_accel,
    )
    eta_grown = jnp.minimum(
        eta * jnp.asarray(step_grow, dtype=dtype),
        jnp.maximum(jnp.asarray(max_step_size, dtype=dtype), eta),
    )
    can_grow = (quad_term > eps_tol) | (eta < min_probe)
    next_eta = jnp.where(
        overshot,
        jnp.maximum(eta * beta, min_eta),
        jnp.where(needs_probe, min_probe, jnp.where(can_grow, eta_grown, eta)),
    )

    next_state = FISTAState(
        y=next_y,
        t=next_t,
        step_size=next_eta,
        prev_total_loss=next_total_loss,
    )
    if active is not None:
        next_params = jax.tree_util.tree_map(
            lambda new, old: jnp.where(active, new, old), next_params, params
        )
        next_state = jax.tree_util.tree_map(
            lambda new, old: jnp.where(active, new, old) if eqx.is_array(new) else new,
            next_state,
            state,
        )
        next_total_loss = jnp.where(active, next_total_loss, state.prev_total_loss)
    return next_params, next_state, next_total_loss, grad_map_norm, accepted


def solve_fista_batched_with_status[PyTreeT, DataT](
    init_params: PyTreeT,
    batch_data: DataT,
    smooth_loss_fn: Callable[[PyTreeT, DataT], jnp.ndarray],
    nonsmooth_loss_fn: Callable[[PyTreeT, DataT], jnp.ndarray],
    prox_fn: Callable[[PyTreeT, jnp.ndarray, DataT], PyTreeT],
    *,
    max_steps: int,
    tol: float | jnp.ndarray | None = None,
    init_step_size: float = 1.0,
) -> tuple[PyTreeT, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Solve a batch of composite problems with outer ``lax.scan`` and inner ``vmap`` FISTA.

    Returns:
        Tuple ``(final_params, losses, converged, n_steps_used)`` where
        ``final_params`` has leading axis ``B``, ``losses`` has shape
        ``(B, max_steps)``, ``converged`` has shape ``(B,)``, and
        ``n_steps_used`` is a scalar ``int32`` count of active scan steps.
    """

    def _init_lane(p0: PyTreeT, data_i: DataT) -> FISTAState:
        return init_fista_state(
            p0,
            lambda p: smooth_loss_fn(p, data_i) + nonsmooth_loss_fn(p, data_i),
            init_step_size=init_step_size,
        )

    init_states = jax.vmap(_init_lane, in_axes=(0, 0))(init_params, batch_data)
    batch_size = init_states.prev_total_loss.shape[0]
    dtype = init_states.prev_total_loss.dtype

    if tol is None:

        def _lane_step_notol(
            params_i: PyTreeT,
            state_i: FISTAState,
            data_i: DataT,
        ) -> tuple[PyTreeT, FISTAState, jnp.ndarray]:
            next_p, next_st, loss, _, _ = fista_step(
                params_i,
                state_i,
                lambda p: smooth_loss_fn(p, data_i),
                lambda p: nonsmooth_loss_fn(p, data_i),
                lambda u, eta: prox_fn(u, eta, data_i),
            )
            return next_p, next_st, loss

        vmapped_notol = jax.vmap(_lane_step_notol, in_axes=(0, 0, 0))

        def body_notol(
            carry: tuple[PyTreeT, FISTAState],
            _: None,
        ) -> tuple[tuple[PyTreeT, FISTAState], jnp.ndarray]:
            params_b, states_b = carry
            next_p, next_st, step_losses = vmapped_notol(params_b, states_b, batch_data)
            return (next_p, next_st), step_losses

        (final_params, _), losses_tb = jax.lax.scan(
            body_notol,
            (init_params, init_states),
            xs=None,
            length=max_steps,
        )
        return (
            final_params,
            jnp.swapaxes(losses_tb, 0, 1),
            jnp.zeros((batch_size,), dtype=jnp.bool_),
            jnp.asarray(max_steps, dtype=jnp.int32),
        )

    tol_val = jnp.asarray(tol, dtype=dtype)

    def _lane_step_tol(
        params_i: PyTreeT,
        state_i: FISTAState,
        lane_converged: jnp.ndarray,
        data_i: DataT,
    ) -> tuple[PyTreeT, FISTAState, jnp.ndarray, jnp.ndarray]:
        lane_active = ~lane_converged
        next_p, next_st, loss, gmap_norm, accepted = fista_step(
            params_i,
            state_i,
            lambda p: smooth_loss_fn(p, data_i),
            lambda p: nonsmooth_loss_fn(p, data_i),
            lambda u, eta: prox_fn(u, eta, data_i),
            active=lane_active,
        )
        finite_step = jnp.isfinite(loss) & jnp.isfinite(gmap_norm)
        met_tol = lane_active & accepted & finite_step & (gmap_norm <= tol_val)
        now_conv = lane_converged | met_tol
        return next_p, next_st, now_conv, loss

    vmapped_tol = jax.vmap(_lane_step_tol, in_axes=(0, 0, 0, 0))

    def body_tol(
        carry: tuple[PyTreeT, FISTAState, jnp.ndarray, jnp.ndarray],
        _: None,
    ) -> tuple[
        tuple[PyTreeT, FISTAState, jnp.ndarray, jnp.ndarray],
        jnp.ndarray,
    ]:
        params_b, states_b, conv_b, n_active = carry

        def _skip_all(
            args: tuple[PyTreeT, FISTAState, jnp.ndarray, jnp.ndarray],
        ) -> tuple[PyTreeT, FISTAState, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
            p, st, cv, na = args
            return p, st, cv, na, st.prev_total_loss

        def _step_chunk(
            args: tuple[PyTreeT, FISTAState, jnp.ndarray, jnp.ndarray],
        ) -> tuple[PyTreeT, FISTAState, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
            p, st, cv, na = args
            np_, nst, ncv, ls = vmapped_tol(p, st, cv, batch_data)
            return np_, nst, ncv, na + jnp.asarray(1, dtype=jnp.int32), ls

        next_p, next_st, next_cv, next_na, step_losses = jax.lax.cond(
            jnp.all(conv_b),
            _skip_all,
            _step_chunk,
            (params_b, states_b, conv_b, n_active),
        )
        return (next_p, next_st, next_cv, next_na), step_losses

    init_converged = jnp.zeros((batch_size,), dtype=jnp.bool_)
    init_n_active = jnp.asarray(0, dtype=jnp.int32)
    (final_params, _, final_conv, n_active), losses_tb = jax.lax.scan(
        body_tol,
        (init_params, init_states, init_converged, init_n_active),
        xs=None,
        length=max_steps,
    )
    return final_params, jnp.swapaxes(losses_tb, 0, 1), final_conv, n_active


def optax_patience_update(
    has_prev: jnp.ndarray,
    prev_loss: jnp.ndarray,
    loss: jnp.ndarray,
    grad_norm: jnp.ndarray,
    patience: jnp.ndarray,
    tol: jnp.ndarray,
    required_patience: int | jnp.ndarray,
    *,
    active: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Advance Optax early-stopping patience counter and return ``(next_patience, reached)``."""
    one = jnp.asarray(1.0, dtype=loss.dtype)
    inf = jnp.asarray(jnp.inf, dtype=loss.dtype)
    rel_change = jnp.where(
        has_prev,
        jnp.abs(prev_loss - loss) / jnp.maximum(one, jnp.abs(prev_loss)),
        inf,
    )
    hit = (
        jnp.isfinite(loss)
        & jnp.isfinite(grad_norm)
        & ((grad_norm <= tol) | (rel_change <= tol))
    )
    if active is not None:
        hit = active & hit
    inc = jnp.where(
        hit,
        patience + jnp.asarray(1, dtype=jnp.int32),
        jnp.asarray(0, dtype=jnp.int32),
    )
    next_patience = inc if active is None else jnp.where(active, inc, patience)
    return next_patience, next_patience >= required_patience


class _BatchedOptaxCarry(NamedTuple):
    params: Any
    opt_state: Any
    has_prev: jnp.ndarray
    prev_loss: jnp.ndarray
    patience: jnp.ndarray
    converged: jnp.ndarray
    n_active: jnp.ndarray


def solve_optax_batched_with_status[PyTreeT, DataT](
    init_params: PyTreeT,
    batch_data: DataT,
    value_fn: Callable[[PyTreeT, DataT], jnp.ndarray],
    *,
    opt: optax.GradientTransformation,
    init_states: Any,
    max_steps: int,
    tol: float | jnp.ndarray | None = None,
    patience: int = 5,
) -> tuple[PyTreeT, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Solve a batch of independent problems with outer ``lax.scan`` and inner ``vmap`` Optax.

    When ``tol`` is provided, individual lanes freeze after ``patience`` consecutive
    steps satisfying ``(grad_norm <= tol) | (rel_change <= tol)`` and the chunk skips
    remaining iterations once every lane has converged.

    Returns:
        Tuple ``(final_params, losses, converged, n_steps_used)``.
    """
    init_losses = jax.vmap(value_fn)(init_params, batch_data)
    batch_size = init_losses.shape[0]
    dtype = init_losses.dtype

    if tol is None:

        def _lane_step_notol(
            params_i: PyTreeT,
            state_i: optax.OptState,
            data_i: DataT,
        ) -> tuple[PyTreeT, optax.OptState, jnp.ndarray]:
            val, grad = eqx.filter_value_and_grad(lambda p: value_fn(p, data_i))(
                params_i
            )
            updates, next_st = opt.update(grad, state_i, params_i)
            next_p = eqx.apply_updates(params_i, updates)
            return next_p, next_st, val

        vmapped_notol = jax.vmap(_lane_step_notol, in_axes=(0, 0, 0))

        def body_notol(
            carry: tuple[PyTreeT, optax.OptState],
            _: None,
        ) -> tuple[tuple[PyTreeT, optax.OptState], jnp.ndarray]:
            params_b, states_b = carry
            next_p, next_st, step_losses = vmapped_notol(params_b, states_b, batch_data)
            return (next_p, next_st), step_losses

        (final_params, _), losses_tb = jax.lax.scan(
            body_notol,
            (init_params, init_states),
            xs=None,
            length=max_steps,
        )
        return (
            final_params,
            jnp.swapaxes(losses_tb, 0, 1),
            jnp.zeros((batch_size,), dtype=jnp.bool_),
            jnp.asarray(max_steps, dtype=jnp.int32),
        )

    tol_val = jnp.asarray(tol, dtype=dtype)
    req_patience = jnp.asarray(patience, dtype=jnp.int32)

    def _lane_step_tol(
        params_i: PyTreeT,
        state_i: optax.OptState,
        has_prev_i: jnp.ndarray,
        last_loss_i: jnp.ndarray,
        pat_i: jnp.ndarray,
        lane_converged: jnp.ndarray,
        data_i: DataT,
    ) -> tuple[
        PyTreeT,
        optax.OptState,
        jnp.ndarray,
        jnp.ndarray,
        jnp.ndarray,
        jnp.ndarray,
        jnp.ndarray,
    ]:
        val, grad = eqx.filter_value_and_grad(lambda p: value_fn(p, data_i))(params_i)
        gnorm = tree_l2_norm(grad)
        updates, cand_st = opt.update(grad, state_i, params_i)
        cand_p = eqx.apply_updates(params_i, updates)
        lane_active = ~lane_converged
        next_p = jax.tree_util.tree_map(
            lambda new, old: jnp.where(lane_active, new, old), cand_p, params_i
        )
        next_st = jax.tree_util.tree_map(
            lambda new, old: (
                jnp.where(lane_active, new, old) if eqx.is_array(new) else new
            ),
            cand_st,
            state_i,
        )
        next_pat, reached = optax_patience_update(
            has_prev_i,
            last_loss_i,
            val,
            gnorm,
            pat_i,
            tol_val,
            req_patience,
            active=lane_active,
        )
        now_conv = lane_converged | reached
        step_loss = jnp.where(lane_converged, last_loss_i, val)
        next_has_prev = has_prev_i | lane_active
        return next_p, next_st, next_has_prev, step_loss, next_pat, now_conv, step_loss

    vmapped_tol = jax.vmap(_lane_step_tol, in_axes=(0, 0, 0, 0, 0, 0, 0))

    def body_tol(
        carry: _BatchedOptaxCarry,
        _: None,
    ) -> tuple[_BatchedOptaxCarry, jnp.ndarray]:
        def _skip_all(
            c: _BatchedOptaxCarry,
        ) -> tuple[_BatchedOptaxCarry, jnp.ndarray]:
            return c, c.prev_loss

        def _step_chunk(
            c: _BatchedOptaxCarry,
        ) -> tuple[_BatchedOptaxCarry, jnp.ndarray]:
            np_, nst, nhp, nll, npat, ncv, ls = vmapped_tol(
                c.params,
                c.opt_state,
                c.has_prev,
                c.prev_loss,
                c.patience,
                c.converged,
                batch_data,
            )
            next_carry = _BatchedOptaxCarry(
                params=np_,
                opt_state=nst,
                has_prev=nhp,
                prev_loss=nll,
                patience=npat,
                converged=ncv,
                n_active=c.n_active + jnp.asarray(1, jnp.int32),
            )
            return next_carry, ls

        return cast(
            tuple[_BatchedOptaxCarry, jnp.ndarray],
            jax.lax.cond(jnp.all(carry.converged), _skip_all, _step_chunk, carry),
        )

    init_carry = _BatchedOptaxCarry(
        params=init_params,
        opt_state=init_states,
        has_prev=jnp.zeros((batch_size,), dtype=jnp.bool_),
        prev_loss=init_losses,
        patience=jnp.zeros((batch_size,), dtype=jnp.int32),
        converged=jnp.zeros((batch_size,), dtype=jnp.bool_),
        n_active=jnp.asarray(0, dtype=jnp.int32),
    )
    final_carry, losses_tb = jax.lax.scan(
        body_tol,
        init_carry,
        xs=None,
        length=max_steps,
    )
    return (
        cast(PyTreeT, final_carry.params),
        jnp.swapaxes(losses_tb, 0, 1),
        final_carry.converged,
        final_carry.n_active,
    )
