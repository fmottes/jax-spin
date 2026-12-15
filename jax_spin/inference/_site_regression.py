"""Shared chunked per-site logistic regression solver for decoupled PL and Kinetic MLE.

Solves ``N`` independent binary logistic regressions predicting target spins
``Y[:, i]`` from feature spins ``X`` under per-site coupling masks:

.. math::
    \\min_{w_i, h_i} \\frac{1}{M} \\sum_{m=1}^M
        \\operatorname{softplus}\\!\\big(-2\\, y_{m,i} (x_m^\\top (w_i \\odot m_i) + h_i)\\big)
        + \\lambda_1 \\|w_i \\odot m_i\\|_1
        + \\frac{\\lambda_2}{2} \\|w_i \\odot m_i\\|_2^2
        + \\lambda_{1,h} |h_i| + \\frac{\\lambda_{2,h}}{2} h_i^2.

Both decoupled pairwise pseudolikelihood (``Y = X``, diagonal masked out) and
exact kinetic Ising conditional MLE (``X = s(t)``, ``Y = s(t+1)``, optional
directed mask) share this exact batched engine without duplicating solver code.
"""

from functools import partial
from typing import Any, Literal

import jax
import jax.numpy as jnp
import optax
from tqdm import tqdm

from jax_spin.inference._solvers import (
    soft_threshold,
    solve_fista_batched_with_status,
    solve_lbfgs_batched_with_status,
    solve_optax_batched_with_status,
)
from jax_spin.inference._utils import l1_sum_zero_subgrad
from jax_spin.inference.solvers import FISTA, LBFGS, Optax, Penalty, Solver

SiteData = tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray | None]
SolverKind = Literal['lbfgs', 'fista', 'optax']


@partial(
    jax.jit,
    static_argnames=(
        'max_steps',
        'solver_kind',
        'use_tol',
        'memory_size',
        'max_linesearch_steps',
        'init_step_size',
        'patience',
        'opt',
    ),
)
def _solve_site_regression_chunk(
    X_in: jnp.ndarray,
    y_chunk: jnp.ndarray,
    w_init_chunk: jnp.ndarray,
    h_init_chunk: jnp.ndarray,
    mask_chunk: jnp.ndarray,
    opt_states_chunk: Any,
    l1_reg: jnp.ndarray,
    l2_reg: jnp.ndarray,
    l1_h: jnp.ndarray,
    l2_h: jnp.ndarray,
    tol_val: jnp.ndarray,
    *,
    neighbors_chunk: jnp.ndarray | None = None,
    max_steps: int,
    solver_kind: SolverKind,
    use_tol: bool,
    memory_size: int,
    max_linesearch_steps: int,
    init_step_size: float,
    patience: int = 5,
    opt: optax.GradientTransformation | None,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Module-level JIT-compiled outer-scan batched per-site logistic solver over one chunk.

    ``X_in`` is intentionally closed over rather than placed in ``batch_data``
    so XLA lowers ``X_in @ w`` across the chunk into a single 2D GEMM instead
    of replicating ``X_in`` to shape ``(chunk_size, M, N)``.
    """
    tol_arg: jnp.ndarray | None = tol_val if use_tol else None
    w0_chunk = jnp.where(mask_chunk, w_init_chunk, jnp.zeros_like(w_init_chunk))
    # Gather once per chunk, outside the optimization loop. Dense sites share X_in.
    features = (
        None if neighbors_chunk is None else X_in[:, neighbors_chunk].swapaxes(0, 1)
    )
    batch_data = (y_chunk, mask_chunk, features)
    loss_dtype = jnp.result_type(X_in, jnp.float32)

    def smooth_loss(
        params: tuple[jnp.ndarray, jnp.ndarray],
        data: SiteData,
    ) -> jnp.ndarray:
        w, h = params
        y_i, mask_i, X_i = data
        w_eff = jnp.where(mask_i, w, jnp.zeros_like(w))
        # Promote before squaring, including when the penalty coefficient is zero.
        w_eff, h = w_eff.astype(loss_dtype), h.astype(loss_dtype)
        fields = (X_in if X_i is None else X_i) @ w_eff + h
        reg = 0.5 * l2_reg * jnp.sum(w_eff * w_eff) + 0.5 * l2_h * (h * h)
        return jnp.mean(jax.nn.softplus(-2.0 * y_i * fields)) + reg

    if solver_kind == 'lbfgs':

        def project_site(
            params: tuple[jnp.ndarray, jnp.ndarray],
            data: SiteData,
        ) -> tuple[jnp.ndarray, jnp.ndarray]:
            w, h = params
            _, mask_i, _ = data
            return jnp.where(mask_i, w, jnp.zeros_like(w)), h

        (w_opt, h_opt), site_losses, site_conv, n_used = (
            solve_lbfgs_batched_with_status(
                (w0_chunk, h_init_chunk),
                batch_data,
                smooth_loss,
                max_steps=max_steps,
                memory_size=memory_size,
                max_linesearch_steps=max_linesearch_steps,
                tol=tol_arg,
                project_fn=project_site,
                use_cached_value_and_grad=True,
            )
        )
        return (
            jnp.where(mask_chunk, w_opt, jnp.zeros_like(w_opt)),
            h_opt,
            site_losses,
            site_conv,
            n_used,
        )

    if solver_kind == 'fista':

        def nonsmooth_loss(
            params: tuple[jnp.ndarray, jnp.ndarray],
            data: SiteData,
        ) -> jnp.ndarray:
            w, h = params
            _, mask_i, _ = data
            w_eff = jnp.where(mask_i, w, jnp.zeros_like(w))
            return l1_reg * jnp.sum(jnp.abs(w_eff), dtype=loss_dtype) + l1_h * jnp.abs(
                h
            )

        def prox_site(
            params: tuple[jnp.ndarray, jnp.ndarray],
            step_size: jnp.ndarray,
            data: SiteData,
        ) -> tuple[jnp.ndarray, jnp.ndarray]:
            w, h = params
            _, mask_i, _ = data
            w_new = soft_threshold(w, step_size * l1_reg)
            w_new = jnp.where(mask_i, w_new, jnp.zeros_like(w_new))
            h_new = soft_threshold(h, step_size * l1_h)
            return w_new, h_new

        (w_opt, h_opt), site_losses, site_conv, n_used = (
            solve_fista_batched_with_status(
                (w0_chunk, h_init_chunk),
                batch_data,
                smooth_loss,
                nonsmooth_loss,
                prox_site,
                max_steps=max_steps,
                tol=tol_arg,
                init_step_size=init_step_size,
            )
        )
        return (
            jnp.where(mask_chunk, w_opt, jnp.zeros_like(w_opt)),
            h_opt,
            site_losses,
            site_conv,
            n_used,
        )

    assert opt is not None

    def optax_loss(
        params: tuple[jnp.ndarray, jnp.ndarray],
        data: SiteData,
    ) -> jnp.ndarray:
        w, h = params
        w_eff = jnp.where(data[1], w, jnp.zeros_like(w))
        return (
            smooth_loss(params, data)
            + l1_reg * l1_sum_zero_subgrad(w_eff.astype(loss_dtype))
            + l1_h * l1_sum_zero_subgrad(h)
        )

    (w_opt, h_opt), site_losses, site_conv, n_used = solve_optax_batched_with_status(
        (w0_chunk, h_init_chunk),
        batch_data,
        optax_loss,
        opt=opt,
        init_states=opt_states_chunk,
        max_steps=max_steps,
        tol=tol_arg,
        patience=patience,
    )
    return (
        jnp.where(mask_chunk, w_opt, jnp.zeros_like(w_opt)),
        h_opt,
        site_losses,
        site_conv,
        n_used,
    )


def solve_site_regressions(
    X_in: jnp.ndarray,
    Y_out: jnp.ndarray,
    *,
    W_init: jnp.ndarray | None,
    h_init: jnp.ndarray | None,
    penalty: Penalty,
    solver: Solver,
    chunk_size: int | None,
    mask: jnp.ndarray | None = None,
    neighbors: jnp.ndarray | None = None,
    exclude_self: bool = False,
    verbose: bool = False,
    desc: str = 'SiteRegression',
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, bool | None]:
    """Solve ``N`` independent per-site logistic regressions in ``vmap`` chunks.

    Returns:
        ``(W, h, history, converged)`` where ``W`` has shape ``(N, N)`` or the
        shape of ``neighbors`` for sparse designs. ``h`` has shape ``(N,)``.
        ``history`` is truncated to the maximum active steps taken across
        chunks (or ``max_steps`` when ``tol is None``), and
        ``converged`` is ``bool`` if ``solver.tol is not None`` else ``None``.
    """
    n_spins = int(X_in.shape[1])
    dtype = X_in.dtype
    loss_dtype = jnp.result_type(dtype, jnp.float32)
    if neighbors is not None and (W_init is None or mask is None or exclude_self):
        raise ValueError(
            'Sparse regression requires initialized weights, a slot mask and exclude_self=False'
        )

    if isinstance(solver, LBFGS):
        solver_kind: SolverKind = 'lbfgs'
        max_steps = solver.max_steps
        tol = solver.tol
        memory_size = solver.memory_size
        max_linesearch_steps = solver.max_linesearch_steps
        init_step_size = 1.0
        patience = 1
        opt_tx: optax.GradientTransformation | None = None
    elif isinstance(solver, FISTA):
        solver_kind = 'fista'
        max_steps = solver.max_steps
        tol = solver.tol
        memory_size = 10
        max_linesearch_steps = 20
        init_step_size = solver.init_step_size
        patience = 1
        opt_tx = None
    else:
        solver_kind = 'optax'
        max_steps = solver.max_steps
        tol = solver.tol
        memory_size = 10
        max_linesearch_steps = 20
        init_step_size = 1.0
        patience = solver.patience
        opt_tx = solver.optimizer

    if max_steps == 0:
        W_out = (
            jnp.zeros((n_spins, n_spins), dtype=dtype)
            if W_init is None
            else W_init.astype(dtype)
        )
        if mask is not None:
            W_out = jnp.where(mask, W_out, jnp.zeros_like(W_out))
        if exclude_self:
            W_out = W_out.at[jnp.diag_indices(n_spins)].set(0)
        h_out = (
            jnp.zeros((n_spins,), dtype=dtype)
            if h_init is None
            else h_init.astype(dtype)
        )
        return (
            W_out,
            h_out,
            jnp.empty((0,), dtype=loss_dtype),
            False if tol is not None else None,
        )

    step_chunk = n_spins if chunk_size is None else min(chunk_size, n_spins)
    zero_w_chunk = (
        jnp.zeros((step_chunk, n_spins), dtype=dtype) if W_init is None else None
    )
    zero_h_chunk = jnp.zeros((step_chunk,), dtype=dtype) if h_init is None else None
    ones_mask_chunk = (
        jnp.ones((step_chunk, n_spins), dtype=jnp.bool_)
        if (mask is None and not exclude_self)
        else None
    )
    col_indices = (
        jnp.arange(n_spins, dtype=jnp.int32)[None, :] if exclude_self else None
    )

    l1_arr = jnp.asarray(penalty.l1, dtype=loss_dtype)
    l2_arr = jnp.asarray(penalty.l2, dtype=loss_dtype)
    l1_h_arr = l1_arr if penalty.penalize_fields else jnp.asarray(0.0, dtype=loss_dtype)
    l2_h_arr = l2_arr if penalty.penalize_fields else jnp.asarray(0.0, dtype=loss_dtype)
    tol_arr = jnp.asarray(0.0 if tol is None else tol, dtype=loss_dtype)

    W_chunks: list[jnp.ndarray] = []
    h_chunks: list[jnp.ndarray] = []
    total_losses = jnp.zeros((max_steps,), dtype=loss_dtype)
    all_converged = True
    max_steps_used = 0 if tol is not None else max_steps
    starts = list(range(0, n_spins, step_chunk))

    def _pad_axis0(arr: jnp.ndarray, pad: int) -> jnp.ndarray:
        if pad <= 0:
            return arr
        return jnp.concatenate(
            [arr, jnp.zeros((pad, *arr.shape[1:]), dtype=arr.dtype)], axis=0
        )

    with tqdm(starts, disable=not verbose, desc=f'{desc} ({solver_kind})') as pbar:
        for start in pbar:
            end = min(start + step_chunk, n_spins)
            actual = end - start
            pad = step_chunk - actual

            y_chunk = _pad_axis0(Y_out[:, start:end].T, pad)
            if W_init is None:
                assert zero_w_chunk is not None
                w_sub = zero_w_chunk
            else:
                w_sub = _pad_axis0(jnp.asarray(W_init[start:end], dtype=dtype), pad)

            if h_init is None:
                assert zero_h_chunk is not None
                h_sub = zero_h_chunk
            else:
                h_sub = _pad_axis0(jnp.asarray(h_init[start:end], dtype=dtype), pad)

            if ones_mask_chunk is not None:
                m_chunk = ones_mask_chunk
            else:
                if mask is not None:
                    m_chunk = _pad_axis0(
                        jnp.asarray(mask[start:end], dtype=jnp.bool_), pad
                    )
                else:
                    m_chunk = jnp.ones((step_chunk, n_spins), dtype=jnp.bool_)
                if exclude_self:
                    assert col_indices is not None
                    idx = _pad_axis0(jnp.arange(start, end, dtype=jnp.int32), pad)
                    m_chunk = m_chunk & (col_indices != idx[:, None])

            if isinstance(solver, Optax):
                opt_states_chunk = jax.vmap(
                    lambda w_i, h_i: solver.init_state((w_i, h_i))[1]
                )(w_sub, h_sub)
            else:
                opt_states_chunk = None

            w_out, h_out, loss_chunk, conv_chunk, n_used = _solve_site_regression_chunk(
                X_in,
                y_chunk,
                w_sub,
                h_sub,
                m_chunk,
                opt_states_chunk,
                l1_arr,
                l2_arr,
                l1_h_arr,
                l2_h_arr,
                tol_arr,
                neighbors_chunk=None
                if neighbors is None
                else _pad_axis0(neighbors[start:end], pad),
                max_steps=max_steps,
                solver_kind=solver_kind,
                use_tol=(tol is not None),
                memory_size=memory_size,
                max_linesearch_steps=max_linesearch_steps,
                init_step_size=init_step_size,
                patience=patience,
                opt=opt_tx,
            )
            W_chunks.append(w_out[:actual])
            h_chunks.append(h_out[:actual])
            total_losses = total_losses + jnp.sum(loss_chunk[:actual], axis=0)
            if tol is not None:
                all_converged = all_converged and bool(jnp.all(conv_chunk[:actual]))
                max_steps_used = max(max_steps_used, int(n_used))

    W = W_chunks.pop() if len(W_chunks) == 1 else jnp.concatenate(W_chunks, axis=0)
    W_chunks.clear()
    h = h_chunks.pop() if len(h_chunks) == 1 else jnp.concatenate(h_chunks, axis=0)
    h_chunks.clear()
    if mask is not None:
        W = jnp.where(mask, W, jnp.zeros_like(W))
    history = total_losses[:max_steps_used] if tol is not None else total_losses
    return W, h, history, (all_converged if tol is not None else None)
