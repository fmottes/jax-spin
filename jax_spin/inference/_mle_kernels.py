"""JIT-compiled MCMC-MLE and SNIS-MLE optimization kernels."""

from collections.abc import Callable
from typing import Any, Literal, NamedTuple, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import optax

from jax_spin.constraints import _apply_mask_to_gradient
from jax_spin.estimation import rao_blackwell_moments
from jax_spin.inference._solvers import tree_inexact_leaves
from jax_spin.inference._utils import (
    _symmetrize_matrix as symmetrize_matrix,
)
from jax_spin.inference._utils import (
    _zero_diagonal as zero_diagonal,
)
from jax_spin.inference._utils import (
    project_fit_update,
    project_model,
    project_model_gradient,
    sample_minibatch,
    spins_to_int8,
)
from jax_spin.models import EnergyModel, Ising, SparseIsing
from jax_spin.sampling._coloring import Coloring
from jax_spin.sampling.gibbs import _gibbs_ensemble_core
from jax_spin.stats import magnetizations, second_moments

MLEBackendMode = Literal['dense', 'sparse', 'generic']


class MCMCState(NamedTuple):
    """Carry state for fused MCMC-MLE scans."""

    model: Any
    opt_state: Any
    states: jnp.ndarray
    key: jnp.ndarray


class SNISState(NamedTuple):
    """Carry state for fused SNIS-MLE scans."""

    model: Any
    opt_state: Any
    key: jnp.ndarray
    states: jnp.ndarray
    samples: jnp.ndarray
    E_ref: jnp.ndarray
    weights: jnp.ndarray
    has_samples: jnp.ndarray
    n_resamples: jnp.ndarray
    reuse_count: jnp.ndarray


class _SNISSampleStep(NamedTuple):
    """Outputs of one SNIS reweighting / conditional-resampling step."""

    samples: jnp.ndarray
    states: jnp.ndarray
    E_ref: jnp.ndarray
    weights: jnp.ndarray
    key: jnp.ndarray
    n_resamples: jnp.ndarray
    reuse_count: jnp.ndarray


class _DensePayload(NamedTuple):
    """Precomputed data statistics and penalties for dense ``Ising`` MLE."""

    m_data: jnp.ndarray
    corr_data: jnp.ndarray
    l1_couplings: jnp.ndarray
    l2_couplings: jnp.ndarray
    l1_h: jnp.ndarray
    l2_h: jnp.ndarray


class _SparsePayload(NamedTuple):
    """Precomputed data statistics and penalties for ``SparseIsing`` MLE."""

    m_data: jnp.ndarray
    edge_corr_data: jnp.ndarray
    l1_w: jnp.ndarray
    l2_w: jnp.ndarray
    l1_h: jnp.ndarray
    l2_h: jnp.ndarray


class _GenericPayload(NamedTuple):
    """Raw data and penalties for generic ``EnergyModel`` MLE."""

    X: jnp.ndarray
    l1_reg: jnp.ndarray
    l2_reg: jnp.ndarray


MLEPayload = _DensePayload | _SparsePayload | _GenericPayload


def _sparse_moment_microbatch_size(
    n_samples: int, n_spins: int, max_degree: int
) -> int:
    """Choose a microbatch size capping the ``(mb, N, k)`` working tensor to ~32 MiB."""
    elem_budget = 8 * 1024 * 1024
    denom = max(1, n_spins * max(1, max_degree))
    return min(n_samples, max(1, elem_budget // denom))


def _sparse_moments_microbatched(
    model: SparseIsing,
    samples: jnp.ndarray,
    *,
    weights: jnp.ndarray | None = None,
    rao_blackwell: bool = False,
    dtype: jnp.dtype,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Compute ``(m, edge_corr)`` for ``SparseIsing`` in microbatches over samples."""
    dtype = jnp.result_type(dtype, jnp.float32)
    n_samples, n_spins = samples.shape
    max_deg = model.max_degree
    neighbors = model.neighbors
    mask = model.mask
    rev_slot = model.rev_slot
    mb = _sparse_moment_microbatch_size(n_samples, n_spins, max_deg)
    n_full, rem = divmod(n_samples, mb)

    def _mb_stats(
        S_mb: jnp.ndarray, w_mb: jnp.ndarray | None
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        S_f = S_mb.astype(dtype) if S_mb.dtype != dtype else S_mb
        src = (
            jnp.tanh(0.5 * eqx.filter_vmap(model.conditional_logits)(S_f)).astype(dtype)
            if rao_blackwell
            else S_f
        )
        weighted = src if w_mb is None else src * w_mb[:, None].astype(dtype)
        m_part = jnp.sum(weighted, axis=0)
        if max_deg == 0:
            edge_part = jnp.zeros((n_spins, 0), dtype=dtype)
        else:
            edge_part = jnp.einsum('bi,bik->ik', weighted, S_f[:, neighbors])
        return m_part, edge_part

    m_acc = jnp.zeros((n_spins,), dtype=dtype)
    edge_acc = jnp.zeros((n_spins, max_deg), dtype=dtype)

    if n_full > 0:

        def _body(
            i: jnp.ndarray, carry: tuple[jnp.ndarray, jnp.ndarray]
        ) -> tuple[jnp.ndarray, jnp.ndarray]:
            cur_m, cur_e = carry
            S_mb = jax.lax.dynamic_slice_in_dim(samples, i * mb, mb, axis=0)
            w_mb = (
                None
                if weights is None
                else jax.lax.dynamic_slice_in_dim(weights, i * mb, mb, axis=0)
            )
            dm, de = _mb_stats(S_mb, w_mb)
            return cur_m + dm, cur_e + de

        m_acc, edge_acc = jax.lax.fori_loop(0, n_full, _body, (m_acc, edge_acc))

    if rem > 0:
        S_rem = samples[n_full * mb :]
        w_rem = None if weights is None else weights[n_full * mb :]
        dm, de = _mb_stats(S_rem, w_rem)
        m_acc = m_acc + dm
        edge_acc = edge_acc + de

    if weights is None:
        inv_n = jnp.asarray(1.0 / n_samples, dtype=dtype)
        m_acc = m_acc * inv_n
        edge_acc = edge_acc * inv_n

    if max_deg > 0:
        if rao_blackwell:
            edge_acc = jnp.asarray(0.5, dtype=dtype) * (
                edge_acc + edge_acc[neighbors, rev_slot]
            )
        edge_acc = jnp.where(mask, edge_acc, jnp.asarray(0.0, dtype=dtype))
    return m_acc, edge_acc


@eqx.filter_jit
def _compute_sparse_data_moments(
    model: SparseIsing,
    X: jnp.ndarray,
    *,
    dtype: jnp.dtype,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """JIT-compiled microbatched data moments ``(m_data, edge_corr_data)`` for ``SparseIsing``."""
    return _sparse_moments_microbatched(
        model, X, weights=None, rao_blackwell=False, dtype=dtype
    )


def _apply_sparse_mle_gradient(
    model: SparseIsing,
    opt_state: Any,
    m_data: jnp.ndarray,
    edge_corr_data: jnp.ndarray,
    m_model: jnp.ndarray,
    edge_corr_model: jnp.ndarray,
    l1_w: jnp.ndarray,
    l2_w: jnp.ndarray,
    l1_h: jnp.ndarray,
    l2_h: jnp.ndarray,
    opt: optax.GradientTransformation,
    filter_spec: Any,
    constraint: Callable[[Any], Any] | None = None,
) -> tuple[SparseIsing, Any, jnp.ndarray]:
    """Apply a regularized log-likelihood gradient update to a ``SparseIsing``."""
    trainable, static = eqx.partition(model, filter_spec)
    w_dtype = model.weights.dtype
    h_dtype = model.h.dtype
    g_w = (
        -jnp.asarray(0.5, dtype=w_dtype)
        * (edge_corr_data - edge_corr_model).astype(w_dtype)
        + l1_w.astype(w_dtype) * jnp.sign(model.weights)
        + l2_w.astype(w_dtype) * model.weights
    )
    g_h = (
        -(m_data - m_model).astype(h_dtype)
        + l1_h.astype(h_dtype) * jnp.sign(model.h)
        + l2_h.astype(h_dtype) * model.h
    )
    grad = trainable._replace_params(g_w, g_h)
    grad = project_model_gradient(model, grad, constraint)
    grad_norm_sq = jnp.sum(grad.weights**2) + jnp.sum(grad.h**2)
    updates, opt_state = opt.update(grad, opt_state, trainable)
    trainable = eqx.apply_updates(trainable, updates)
    next_model = project_fit_update(trainable, static, filter_spec, constraint)
    return next_model, opt_state, grad_norm_sq


def _apply_mle_gradient(
    model: Ising,
    opt_state: Any,
    m_data: jnp.ndarray,
    corr_data: jnp.ndarray,
    m_model: jnp.ndarray,
    corr_model: jnp.ndarray,
    l1_J: jnp.ndarray,
    l2_J: jnp.ndarray,
    l1_h: jnp.ndarray,
    l2_h: jnp.ndarray,
    opt: optax.GradientTransformation,
    constraint: Callable[[Any], Any] | None = None,
) -> tuple[Ising, Any, jnp.ndarray]:
    """Apply a regularized log-likelihood gradient ascent update to an ``Ising``."""
    j_dtype = model.J.dtype
    h_dtype = model.h.dtype
    dL_dJ = (
        jnp.asarray(0.5, dtype=j_dtype)
        * (corr_data.astype(j_dtype) - corr_model.astype(j_dtype))
        - l1_J.astype(j_dtype) * jnp.sign(model.J)
        - l2_J.astype(j_dtype) * model.J
    )
    dL_dJ = zero_diagonal(symmetrize_matrix(dL_dJ))
    dL_dh = (
        m_data.astype(h_dtype)
        - m_model.astype(h_dtype)
        - l1_h.astype(h_dtype) * jnp.sign(model.h)
        - l2_h.astype(h_dtype) * model.h
    )

    grad = cast(
        Ising,
        eqx.tree_at(lambda m: (m.J, m.h), model, (-dL_dJ, -dL_dh)),
    )
    grad = _apply_mask_to_gradient(grad, constraint)
    updates, opt_state = opt.update(grad, opt_state, model)
    model = project_model(eqx.apply_updates(model, updates), constraint)
    grad_norm_sq = jnp.sum(grad.J**2) + jnp.sum(grad.h**2)
    return model, opt_state, grad_norm_sq


def _apply_generic_mle_gradient[ModelT: EnergyModel](
    model: ModelT,
    opt_state: Any,
    X_batch: jnp.ndarray,
    samples: jnp.ndarray,
    weights: jnp.ndarray | None,
    l1_reg: jnp.ndarray,
    l2_reg: jnp.ndarray,
    opt: optax.GradientTransformation,
    filter_spec: Any,
    penalty_spec: Any,
    constraint: Callable[[Any], Any] | None,
) -> tuple[ModelT, Any, jnp.ndarray]:
    """Apply a regularized contrastive-energy gradient update to any differentiable ``EnergyModel``."""
    trainable, static = eqx.partition(model, filter_spec)
    pen_trainable, _ = eqx.partition(trainable, penalty_spec)
    samples_sg = jax.lax.stop_gradient(samples)
    weights_sg = None if weights is None else jax.lax.stop_gradient(weights)

    def contrastive_energy(tr: ModelT) -> jnp.ndarray:
        cand = eqx.combine(tr, static)
        X_f = X_batch.astype(l1_reg.dtype) if X_batch.dtype != l1_reg.dtype else X_batch
        e_data = jnp.mean(cand.batch_energy(X_f))
        e_samples = cand.batch_energy(samples_sg)
        e_model = (
            jnp.mean(e_samples)
            if weights_sg is None
            else jnp.sum(weights_sg * e_samples)
        )
        return e_data - e_model

    grad = eqx.filter_grad(contrastive_energy)(trainable)

    def _add_reg_grad(g: Any, p: Any) -> Any:
        if g is None or p is None or not eqx.is_inexact_array(p):
            return g
        return g + l1_reg.astype(p.dtype) * jnp.sign(p) + l2_reg.astype(p.dtype) * p

    grad = jax.tree_util.tree_map(
        _add_reg_grad,
        grad,
        pen_trainable,
        is_leaf=lambda x: x is None or eqx.is_array(x),
    )
    grad = project_model_gradient(model, grad, constraint)
    grad_leaves = tree_inexact_leaves(grad)
    grad_norm_sq = sum(
        (jnp.sum(leaf**2) for leaf in grad_leaves),
        start=jnp.asarray(0.0, dtype=l1_reg.dtype),
    )
    updates, opt_state = opt.update(grad, opt_state, trainable)
    trainable = eqx.apply_updates(trainable, updates)
    next_model = project_fit_update(trainable, static, filter_spec, constraint)
    return next_model, opt_state, grad_norm_sq


def _apply_backend_update(
    model: Any,
    opt_state: Any,
    payload: MLEPayload,
    samples: jnp.ndarray,
    weights: jnp.ndarray | None,
    X_batch: jnp.ndarray | None,
    opt: optax.GradientTransformation,
    filter_spec: Any,
    penalty_spec: Any,
    constraint: Callable[[Any], Any] | None,
    *,
    mode: MLEBackendMode,
    rao_blackwell: bool,
) -> tuple[Any, Any, jnp.ndarray]:
    """Dispatch one regularized MLE gradient update for dense, sparse, or generic backends."""
    if mode == 'dense':
        dense_p = cast(_DensePayload, payload)
        if rao_blackwell:
            m_model, corr_model = rao_blackwell_moments(model, samples, weights=weights)
        elif weights is None:
            samples_f = samples.astype(model.J.dtype)
            m_model = magnetizations(samples_f)
            corr_model = second_moments(samples_f)
        else:
            samples_f = samples.astype(model.J.dtype)
            weighted_samples = samples_f * weights[:, None]
            m_model = jnp.sum(weighted_samples, axis=0)
            corr_model = samples_f.T @ weighted_samples
        return _apply_mle_gradient(
            model,
            opt_state,
            dense_p.m_data,
            dense_p.corr_data,
            m_model,
            corr_model,
            dense_p.l1_couplings,
            dense_p.l2_couplings,
            dense_p.l1_h,
            dense_p.l2_h,
            opt,
            constraint,
        )
    if mode == 'sparse':
        sparse_p = cast(_SparsePayload, payload)
        m_model, edge_corr_model = _sparse_moments_microbatched(
            model,
            samples,
            weights=weights,
            rao_blackwell=rao_blackwell,
            dtype=sparse_p.m_data.dtype,
        )
        return _apply_sparse_mle_gradient(
            model,
            opt_state,
            sparse_p.m_data,
            sparse_p.edge_corr_data,
            m_model,
            edge_corr_model,
            sparse_p.l1_w,
            sparse_p.l2_w,
            sparse_p.l1_h,
            sparse_p.l2_h,
            opt,
            filter_spec,
            constraint,
        )
    gen_p = cast(_GenericPayload, payload)
    assert X_batch is not None
    return _apply_generic_mle_gradient(
        model,
        opt_state,
        X_batch,
        samples,
        weights,
        gen_p.l1_reg,
        gen_p.l2_reg,
        opt,
        filter_spec,
        penalty_spec,
        constraint,
    )


def _sample_pooled_chains(
    model: EnergyModel,
    states: jnp.ndarray,
    *,
    beta: jnp.ndarray,
    n_samples: int,
    n_chains: int,
    burn_in: int | jnp.ndarray,
    thinning: int | jnp.ndarray,
    sweep_units: bool,
    coloring: Coloring | None = None,
    key: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Draw ``n_samples`` pooled across ``n_chains`` Gibbs chains."""
    n_spins = model.n_spins
    chain_keys = jax.random.split(key, n_chains)
    is_clamped = jnp.zeros(n_spins, dtype=jnp.bool_)
    samples_3d = _gibbs_ensemble_core(
        model,
        states.astype(jnp.int8),
        chain_keys,
        is_clamped,
        beta,
        jnp.asarray(burn_in, dtype=jnp.int32),
        jnp.asarray(thinning, dtype=jnp.int32),
        coloring,
        n_samples_per_chain=n_samples // n_chains,
        sweep_units=sweep_units,
    )
    return samples_3d.reshape(n_samples, n_spins), samples_3d[:, -1, :]


def _compute_ess(weights: jnp.ndarray, *, ess_type: str) -> jnp.ndarray:
    """Compute effective sample size from normalized importance weights."""
    if ess_type == 'variance':
        sum_sq = jnp.sum(weights**2)
        return jnp.where(sum_sq > 0, 1.0 / sum_sq, 0.0)
    log_w = jnp.where(weights > 0, jnp.log(weights), 0.0)
    ess = jnp.exp(-jnp.sum(weights * log_w))
    return jnp.where(jnp.isfinite(ess), ess, jnp.asarray(0.0, dtype=ess.dtype))


def _snis_step_samples(
    state: SNISState,
    *,
    beta: jnp.ndarray,
    burn_in: jnp.ndarray,
    thinning: jnp.ndarray,
    ess_cutoff: jnp.ndarray,
    max_reuse: jnp.ndarray,
    uniform_weights: jnp.ndarray,
    n_samples: int,
    n_chains: int,
    sweep_units: bool,
    ess_type: str,
    coloring: Coloring | None = None,
) -> _SNISSampleStep:
    """Reweight existing SNIS samples or draw a fresh pooled batch when needed."""

    def _reweight(
        args: tuple[EnergyModel, jnp.ndarray, jnp.ndarray],
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        m, smp, e_ref = args
        E_model = m.batch_energy(smp).astype(e_ref.dtype)
        w = jax.nn.softmax(-(E_model - e_ref)).astype(uniform_weights.dtype)
        ess = _compute_ess(w, ess_type=ess_type)
        return w, (~jnp.isfinite(ess)) | (ess < ess_cutoff)

    def _force_resample(
        _args: tuple[EnergyModel, jnp.ndarray, jnp.ndarray],
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        return uniform_weights, jnp.asarray(True)

    can_reuse = state.has_samples & ((max_reuse < 0) | (state.reuse_count < max_reuse))
    cand_weights, need_resample = jax.lax.cond(
        can_reuse,
        _reweight,
        _force_resample,
        (state.model, state.samples, state.E_ref),
    )

    def _do_resample(
        args: tuple[
            EnergyModel, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray
        ],
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        m, st, k, _, _, _ = args
        next_k, sample_k = jax.random.split(k)
        new_samples, new_st = _sample_pooled_chains(
            m,
            st,
            beta=beta,
            n_samples=n_samples,
            n_chains=n_chains,
            burn_in=burn_in,
            thinning=thinning,
            sweep_units=sweep_units,
            coloring=coloring,
            key=sample_k,
        )
        new_E_ref = m.batch_energy(new_samples).astype(state.E_ref.dtype)
        return new_samples, new_st, new_E_ref, uniform_weights, next_k

    def _keep_samples(
        args: tuple[
            EnergyModel, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray
        ],
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        _, st, k, smp, e_ref, w = args
        return smp, st, e_ref, w, k

    eff_samples, next_states, next_E_ref, eff_weights, next_key = jax.lax.cond(
        need_resample,
        _do_resample,
        _keep_samples,
        (
            state.model,
            state.states,
            state.key,
            state.samples,
            state.E_ref,
            cand_weights,
        ),
    )
    next_n_resamples = state.n_resamples + need_resample.astype(jnp.int32)
    next_reuse_count = jnp.where(
        need_resample, jnp.int32(0), state.reuse_count + jnp.int32(1)
    )
    return _SNISSampleStep(
        samples=eff_samples,
        states=next_states,
        E_ref=next_E_ref,
        weights=eff_weights,
        key=next_key,
        n_resamples=next_n_resamples,
        reuse_count=next_reuse_count,
    )


@eqx.filter_jit
def _mcmc_mle_scan(
    state: MCMCState,
    payload: MLEPayload,
    X_init: jnp.ndarray,
    burn_in: jnp.ndarray,
    thinning: jnp.ndarray,
    beta: jnp.ndarray,
    opt: optax.GradientTransformation,
    filter_spec: Any,
    penalty_spec: Any,
    constraint: Callable[[Any], Any] | None,
    coloring: Coloring | None,
    *,
    mode: MLEBackendMode,
    n_steps_chunk: int,
    n_samples: int,
    n_chains: int,
    sweep_units: bool,
    rao_blackwell: bool,
    batch_size: int | None,
    persistent: bool = True,
) -> tuple[MCMCState, jnp.ndarray]:
    """Fused JIT-compiled ``jax.lax.scan`` over dense, sparse, or generic MCMC-MLE steps."""

    def body(cur: MCMCState, _: None) -> tuple[MCMCState, jnp.ndarray]:
        next_key, sample_key = jax.random.split(cur.key)
        X_batch: jnp.ndarray | None = None
        if mode == 'generic':
            gen_p = cast(_GenericPayload, payload)
            if batch_size is not None:
                next_key, data_key = jax.random.split(next_key)
                X_batch = sample_minibatch(gen_p.X, batch_size, data_key)
            else:
                X_batch = gen_p.X

        if persistent:
            start_states = cur.states
        else:
            next_key, init_key = jax.random.split(next_key)
            if mode == 'generic':
                assert X_batch is not None
                idx = jax.random.randint(init_key, (n_chains,), 0, X_batch.shape[0])
                start_states = spins_to_int8(X_batch[idx])
            else:
                idx = jax.random.randint(init_key, (n_chains,), 0, X_init.shape[0])
                start_states = X_init[idx]

        samples, next_states = _sample_pooled_chains(
            cur.model,
            start_states,
            beta=beta,
            n_samples=n_samples,
            n_chains=n_chains,
            burn_in=burn_in,
            thinning=thinning,
            sweep_units=sweep_units,
            coloring=coloring,
            key=sample_key,
        )
        next_model, next_opt_state, gnorm_sq = _apply_backend_update(
            cur.model,
            cur.opt_state,
            payload,
            samples,
            None,
            X_batch,
            opt,
            filter_spec,
            penalty_spec,
            constraint,
            mode=mode,
            rao_blackwell=rao_blackwell,
        )
        return MCMCState(next_model, next_opt_state, next_states, next_key), gnorm_sq

    return cast(
        tuple[MCMCState, jnp.ndarray],
        jax.lax.scan(body, state, xs=None, length=n_steps_chunk),
    )


@eqx.filter_jit
def _snis_mle_scan(
    state: SNISState,
    payload: MLEPayload,
    burn_in: jnp.ndarray,
    thinning: jnp.ndarray,
    ess_threshold: jnp.ndarray,
    max_reuse: jnp.ndarray,
    beta: jnp.ndarray,
    opt: optax.GradientTransformation,
    filter_spec: Any,
    penalty_spec: Any,
    constraint: Callable[[Any], Any] | None,
    coloring: Coloring | None,
    *,
    mode: MLEBackendMode,
    n_steps_chunk: int,
    n_samples: int,
    n_chains: int,
    sweep_units: bool,
    ess_type: str,
    rao_blackwell: bool,
    batch_size: int | None,
) -> tuple[SNISState, jnp.ndarray]:
    """Fused JIT-compiled ``jax.lax.scan`` over dense, sparse, or generic SNIS-MLE steps."""
    dtype = state.E_ref.dtype
    uniform_weights = jnp.full((n_samples,), 1.0 / n_samples, dtype=state.weights.dtype)
    ess_cutoff = ess_threshold.astype(dtype) * jnp.asarray(n_samples, dtype=dtype)

    def body(cur: SNISState, _: None) -> tuple[SNISState, jnp.ndarray]:
        step = _snis_step_samples(
            cur,
            beta=beta,
            burn_in=burn_in,
            thinning=thinning,
            ess_cutoff=ess_cutoff,
            max_reuse=max_reuse,
            uniform_weights=uniform_weights,
            n_samples=n_samples,
            n_chains=n_chains,
            sweep_units=sweep_units,
            ess_type=ess_type,
            coloring=coloring,
        )
        next_key = step.key
        X_batch: jnp.ndarray | None = None
        if mode == 'generic':
            gen_p = cast(_GenericPayload, payload)
            if batch_size is not None:
                next_key, data_key = jax.random.split(next_key)
                X_batch = sample_minibatch(gen_p.X, batch_size, data_key)
            else:
                X_batch = gen_p.X

        next_model, next_opt_state, gnorm_sq = _apply_backend_update(
            cur.model,
            cur.opt_state,
            payload,
            step.samples,
            step.weights,
            X_batch,
            opt,
            filter_spec,
            penalty_spec,
            constraint,
            mode=mode,
            rao_blackwell=rao_blackwell,
        )
        next_state = SNISState(
            model=next_model,
            opt_state=next_opt_state,
            key=next_key,
            states=step.states,
            samples=step.samples,
            E_ref=step.E_ref,
            weights=step.weights,
            has_samples=jnp.asarray(True),
            n_resamples=step.n_resamples,
            reuse_count=step.reuse_count,
        )
        return next_state, gnorm_sq

    return cast(
        tuple[SNISState, jnp.ndarray],
        jax.lax.scan(body, state, xs=None, length=n_steps_chunk),
    )
