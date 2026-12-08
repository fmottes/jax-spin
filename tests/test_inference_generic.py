"""Tests for model-generic pseudolikelihood and MLE training."""

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
import pytest

import jax_spin as jxs
import jax_spin.inference._mle_kernels as mle_kernels
import jax_spin.inference.mle as mle_mod
from jax_spin.constraints import (
    ApplyMask,
    Compose,
    NormalizeRows,
)
from jax_spin.estimation import all_states, nll
from jax_spin.inference import (
    FISTA,
    LBFGS,
    MLE,
    SNIS,
    FitResult,
    Optax,
    Penalty,
    Pseudolikelihood,
)
from jax_spin.inference._solvers import tree_inexact_leaves
from jax_spin.inference._utils import project_model_gradient
from jax_spin.models import (
    IdentityPotential,
    Independent,
    Ising,
    LatticeIsing,
    LowRankSparseIsing,
    NonlinearIsing,
    PiecewiseLinearPotential,
    SparseCouplings,
    SparseIsing,
    default_filter_spec,
    default_penalty_filter_spec,
)
from jax_spin.sampling import Gibbs


def _reference_ising_fit(model, X, n_steps, learning_rate):
    opt = optax.adam(learning_rate)
    opt_state = opt.init(model)

    @eqx.filter_jit
    def step(current, state):
        def loss(candidate):
            return jnp.mean(eqx.filter_vmap(candidate.neg_log_pseudolikelihood)(X))

        value, grad = eqx.filter_value_and_grad(loss)(current)
        J = 0.5 * (grad.J + grad.J.T)
        J = J.at[jnp.diag_indices_from(J)].set(0)
        grad = eqx.tree_at(lambda tree: tree.J, grad, J)
        updates, state = opt.update(grad, state, current)
        return eqx.apply_updates(current, updates), state, value

    losses = []
    for _ in range(n_steps):
        model, opt_state, loss = step(model, opt_state)
        losses.append(loss)
    return model, jnp.stack(losses)


def test_provided_ising_model_matches_reference_trajectory():
    J = jnp.array([[0.0, 0.1, -0.2], [0.1, 0.0, 0.3], [-0.2, 0.3, 0.0]])
    initial = Ising(J, jnp.array([0.1, -0.1, 0.05]))
    X = jnp.array([[1, 1, -1], [1, -1, 1], [-1, 1, 1], [-1, -1, -1]])
    expected_model, expected_losses = _reference_ising_fit(initial, X, 8, 0.01)
    result = jxs.fit(
        X,
        Pseudolikelihood(
            solver=Optax.adam(0.01, max_steps=8),
            verbose=False,
        ),
        init_model=initial,
    )
    assert result.history is not None
    assert result.metric == 'penalized_nlpl'
    assert jnp.allclose(result.history, expected_losses, atol=1e-6, rtol=1e-6)
    assert jnp.allclose(result.model.J, expected_model.J, atol=1e-6, rtol=1e-6)
    assert jnp.allclose(result.model.h, expected_model.h, atol=1e-6, rtol=1e-6)


def test_custom_model_training_preserves_constraints_and_improves_nll():
    n_spins = 4
    mask = jnp.array(
        [[0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0]],
        dtype=bool,
    )
    J_true = jnp.array(
        [[0, 0.8, 0, -0.6], [0.5, 0, 0.7, 0], [0, -0.8, 0, 0.6], [-0.5, 0, -0.7, 0]]
    )
    J_true = J_true / jnp.linalg.norm(J_true, axis=1, keepdims=True)
    knots = jnp.array([-2.0, -0.5, 0.5, 2.0])
    target = NonlinearIsing(
        J_true,
        jnp.array([0.2, -0.1, 0.15, -0.2]),
        PiecewiseLinearPotential(knots, jnp.array([-0.3, 0.6, -0.2, 0.4])),
    )
    states = all_states(n_spins)
    probabilities = jax.nn.softmax(-jax.vmap(target.energy)(states))
    indices = jax.random.choice(
        jax.random.PRNGKey(1), states.shape[0], (200,), p=probabilities
    )
    X = states[indices]

    raw_J = jax.random.normal(jax.random.PRNGKey(2), (n_spins, n_spins)) * mask
    raw_J = raw_J.at[jnp.diag_indices(n_spins)].set(0)
    raw_J = raw_J / jnp.linalg.norm(raw_J, axis=1, keepdims=True)
    initial = NonlinearIsing(
        raw_J,
        jnp.zeros(n_spins),
        PiecewiseLinearPotential(knots, jnp.array([-0.1, 0.1, 0.1, -0.1])),
    )
    nll_before = nll(X, initial)
    result = jxs.fit(
        X,
        Pseudolikelihood(
            solver=Optax.adam(0.02, max_steps=40),
            constraint=Compose(ApplyMask(mask), NormalizeRows()),
            verbose=False,
        ),
        init_model=initial,
    )
    assert isinstance(result.model, NonlinearIsing)
    assert nll(X, result.model) < nll_before
    assert result.history is not None
    assert result.history[-1] < result.history[0]
    assert jnp.array_equal(result.model.potential.knots, knots)
    assert jnp.all(result.model.J[~mask] == 0)
    assert jnp.allclose(jnp.linalg.norm(result.model.J, axis=1), 1.0, atol=1e-6)
    assert jnp.array_equal(jnp.diag(result.model.J), jnp.zeros(n_spins))


def test_ising_pseudolikelihood_with_frozen_couplings():
    """Pseudolikelihood works when filter_spec freezes J and trains only h."""
    J_init = jnp.array([[0.0, 0.25, -0.15], [0.25, 0.0, 0.1], [-0.15, 0.1, 0.0]])
    initial = Ising(J=J_init, h=jnp.zeros(3))
    X = jnp.array([[1, 1, 1], [1, 1, -1], [1, -1, 1], [1, 1, 1]], dtype=jnp.float32)

    filter_spec = eqx.tree_at(
        lambda m: (m.J, m.h),
        jax.tree_util.tree_map(lambda _: False, initial),
        (False, True),
    )
    result = jxs.fit(
        X,
        Pseudolikelihood(
            solver=LBFGS(max_steps=20),
            filter_spec=filter_spec,
            verbose=False,
        ),
        init_model=initial,
    )
    assert isinstance(result.model, Ising)
    assert jnp.array_equal(result.model.J, J_init)
    assert not jnp.allclose(result.model.h, initial.h)


def test_dense_custom_model_pseudolikelihood_normalize_rows_preserves_unit_norms():
    """Dense NonlinearIsing with NormalizeRows keeps exact unit row norms and zero diag."""
    n_spins = 4
    X = jnp.array(
        [[1, 1, -1, 1], [1, -1, 1, -1], [-1, 1, 1, 1], [-1, -1, 1, -1], [1, -1, -1, 1]],
        dtype=jnp.float32,
    )
    raw_J = jax.random.normal(jax.random.PRNGKey(7), (n_spins, n_spins))
    raw_J = raw_J.at[jnp.diag_indices(n_spins)].set(0.0)
    raw_J = raw_J / jnp.linalg.norm(raw_J, axis=1, keepdims=True)
    initial = NonlinearIsing(raw_J, jnp.zeros(n_spins), IdentityPotential())
    result = jxs.fit(
        X,
        Pseudolikelihood(
            solver=Optax.adam(0.1, max_steps=3),
            constraint=NormalizeRows(),
            verbose=False,
        ),
        init_model=initial,
    )
    assert isinstance(result.model, NonlinearIsing)
    assert jnp.array_equal(jnp.diag(result.model.J), jnp.zeros(n_spins))
    assert jnp.allclose(jnp.linalg.norm(result.model.J, axis=1), 1.0, atol=1e-6)


def test_epoch_zero_projection_consistent_across_pl_solvers():
    """Pseudolikelihood projects initial model before step 0 for Adam, L-BFGS, and FISTA."""
    X = jnp.array(
        [[1, 1, -1, 1], [1, -1, 1, -1], [-1, 1, 1, 1], [-1, -1, 1, -1]],
        dtype=jnp.float32,
    )
    # Deliberately unnormalized rows (norm != 1)
    raw_J = jnp.array(
        [
            [0.0, 2.0, 0.0, 0.0],
            [3.0, 0.0, 4.0, 0.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 5.0, 0.0],
        ],
        dtype=jnp.float32,
    )
    initial = NonlinearIsing(raw_J, jnp.zeros(4), IdentityPotential())
    for solver in (Optax.adam(max_steps=0), LBFGS(max_steps=0), FISTA(max_steps=0)):
        res = jxs.fit(
            X,
            Pseudolikelihood(
                solver=solver,
                constraint=NormalizeRows(),
                verbose=False,
            ),
            init_model=initial,
        )
        assert isinstance(res, FitResult)
        assert isinstance(res.model, NonlinearIsing)
        assert res.n_steps == 0
        assert jnp.allclose(jnp.linalg.norm(res.model.J, axis=1), 1.0, atol=1e-6)


def test_polymorphic_project_model_gradient_sparse_ising():
    """project_model_gradient delegates polymorphically to SparseIsing.project_gradient."""
    mask = jnp.array(
        [[0, 1, 0], [1, 0, 1], [0, 1, 0]],
        dtype=bool,
    )
    model = SparseIsing.from_adjacency_mask(mask)
    asym_w = jnp.array([[1.0, 9.0], [2.0, 3.0], [4.0, 8.0]], dtype=jnp.float32)
    grad = eqx.tree_at(lambda m: m.couplings.weights, model, asym_w)
    projected = project_model_gradient(model, grad)
    assert isinstance(projected, SparseIsing)
    # Padding slots where mask is False must be zeroed and paired edges symmetrized
    assert jnp.all(projected.weights[~model.mask] == 0.0)
    dense_grad = projected.to_dense().J
    assert jnp.array_equal(dense_grad, dense_grad.T)


def _sample_exact_boltzmann(model, n_samples: int, key: jnp.ndarray) -> jnp.ndarray:
    states = all_states(model.n_spins)
    probs = jax.nn.softmax(-eqx.filter_vmap(model.energy)(states))
    indices = jax.random.choice(key, states.shape[0], (n_samples,), p=probs)
    return states[indices]


def test_generic_mle_gradient_exact_parity_across_models():
    """Generic contrastive-energy gradient matches exact.nll + reg autodiff on all model types."""
    n_spins = 4
    states = all_states(n_spins)
    X = jnp.array(
        [
            [1, 1, -1, 1],
            [1, -1, 1, -1],
            [-1, 1, 1, 1],
            [-1, -1, -1, 1],
            [1, 1, 1, -1],
            [-1, 1, -1, -1],
        ],
        dtype=jnp.float32,
    )
    mask = jnp.array(
        [[0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0]],
        dtype=bool,
    )
    knots = jnp.array([-2.0, -0.5, 0.5, 2.0], dtype=jnp.float32)

    ising_J = jnp.array(
        [
            [0.0, 0.3, -0.2, 0.1],
            [0.3, 0.0, 0.25, -0.15],
            [-0.2, 0.25, 0.0, 0.35],
            [0.1, -0.15, 0.35, 0.0],
        ],
        dtype=jnp.float32,
    )
    ising_h = jnp.array([0.1, -0.2, 0.15, -0.05], dtype=jnp.float32)
    sparse_J = jnp.where(mask, ising_J, 0.0)
    lr_U = jnp.array(
        [[0.4, -0.2], [-0.3, 0.5], [0.2, 0.3], [-0.1, -0.4]],
        dtype=jnp.float32,
    )
    lr_d = jnp.array([0.5, -0.3], dtype=jnp.float32)

    models = [
        Ising(J=ising_J, h=ising_h),
        SparseIsing.from_dense(sparse_J, ising_h, mask=mask),
        LowRankSparseIsing(
            U=lr_U,
            d=lr_d,
            h=ising_h,
            sparse=SparseCouplings.from_dense(sparse_J, mask=mask),
        ),
        LatticeIsing.grid_2d(2, 2, weights=jnp.array([0.3, -0.2]), h=ising_h),
        NonlinearIsing(
            J=jnp.array(
                [
                    [0.0, 0.6, 0.0, -0.4],
                    [0.5, 0.0, 0.3, 0.0],
                    [0.0, -0.2, 0.0, 0.7],
                    [-0.3, 0.0, 0.4, 0.0],
                ],
                dtype=jnp.float32,
            ),
            h=ising_h,
            potential=PiecewiseLinearPotential(
                knots, jnp.array([-0.2, 0.3, -0.1, 0.4])
            ),
        ),
        Independent(h=ising_h),
    ]

    l1_reg = 0.05
    l2_reg = 0.2
    sgd1 = optax.sgd(learning_rate=1.0)

    for model in models:
        filter_spec = default_filter_spec(model)
        trainable, static = eqx.partition(model, filter_spec)
        probs = jax.nn.softmax(-eqx.filter_vmap(model.energy)(states))
        next_h_by_flag: dict[bool, jnp.ndarray] = {}
        flags = (
            (False, True) if isinstance(model, (Ising, NonlinearIsing)) else (False,)
        )

        for penalize_fields in flags:
            penalty_spec = default_penalty_filter_spec(
                model,
                filter_spec=filter_spec,
                penalize_fields=penalize_fields,
            )

            def reg_nll(tr, *, _static=static, _penalty_spec=penalty_spec):
                cand = eqx.combine(tr, _static)
                pen_tr, _ = eqx.partition(tr, _penalty_spec)
                leaves = tree_inexact_leaves(pen_tr)
                l1_term = sum(
                    (jnp.sum(jnp.abs(leaf)) for leaf in leaves), start=jnp.asarray(0.0)
                )
                l2_term = sum(
                    (jnp.sum(leaf**2) for leaf in leaves), start=jnp.asarray(0.0)
                )
                return nll(X, cand) + l1_reg * l1_term + 0.5 * l2_reg * l2_term

            grad_exact = eqx.filter_grad(reg_nll)(trainable)
            # Note: JAX's grad(abs)(0) is 1.0 while sign(0) is 0.0; adjust only penalized
            # trainable entries that are identically 0.0.
            pen_trainable, _ = eqx.partition(trainable, penalty_spec)
            grad_exact = jax.tree_util.tree_map(
                lambda g, p: (
                    g
                    if (g is None or p is None)
                    else jnp.where(p == 0.0, g - l1_reg, g)
                ),
                grad_exact,
                pen_trainable,
                is_leaf=lambda x: x is None or eqx.is_array(x),
            )
            grad_exact = project_model_gradient(model, grad_exact)

            next_model, _, gnorm_sq = mle_kernels._apply_generic_mle_gradient(
                model,
                sgd1.init(trainable),
                X,
                states,
                probs,
                jnp.asarray(l1_reg, dtype=jnp.float32),
                jnp.asarray(l2_reg, dtype=jnp.float32),
                sgd1,
                filter_spec,
                penalty_spec,
                None,
            )

            next_trainable, _ = eqx.partition(next_model, filter_spec)
            expected_sq_norm = sum(
                (jnp.sum(leaf**2) for leaf in tree_inexact_leaves(grad_exact)),
                start=jnp.asarray(0.0),
            )
            assert jnp.allclose(gnorm_sq, expected_sq_norm, atol=1e-5, rtol=1e-5)
            for p_old, p_new, g_exp in zip(
                tree_inexact_leaves(trainable),
                tree_inexact_leaves(next_trainable),
                tree_inexact_leaves(grad_exact),
                strict=True,
            ):
                assert jnp.allclose(p_old - p_new, g_exp, atol=1e-5, rtol=1e-5)
            if isinstance(model, NonlinearIsing):
                assert isinstance(next_model, NonlinearIsing)
                assert jnp.array_equal(next_model.potential.knots, knots)
            next_h_by_flag[penalize_fields] = next_model.h

        # With nonzero h, penalize_fields=True must produce a different h update than False
        if len(flags) == 2:
            assert not jnp.allclose(next_h_by_flag[False], next_h_by_flag[True])


@pytest.mark.parametrize('reweight', [None, SNIS()])
def test_mle_generic_sparse_and_structured_models(reweight):
    """MLE (MCMC and SNIS) trains Sparse, LowRankSparse, ConvLattice, and Independent."""
    n_spins = 4
    mask = jnp.array(
        [[0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0]],
        dtype=bool,
    )
    J_true = jnp.array(
        [
            [0.0, 0.6, 0.0, -0.5],
            [0.6, 0.0, 0.5, 0.0],
            [0.0, 0.5, 0.0, 0.6],
            [-0.5, 0.0, 0.6, 0.0],
        ],
        dtype=jnp.float32,
    )
    h_true = jnp.array([0.2, -0.15, 0.1, -0.2], dtype=jnp.float32)
    target = SparseIsing.from_dense(J_true, h_true, mask=mask)
    X = _sample_exact_boltzmann(target, 200, jax.random.PRNGKey(11))

    # 1. SparseIsing: improves NLL and preserves sparsity + symmetry (tested for both MCMC & SNIS)
    sparse_init = SparseIsing.from_adjacency_mask(mask)
    nll_before = nll(X, sparse_init)
    res_sparse = jxs.fit(
        X,
        MLE(
            sampler=Gibbs(n_samples=32, n_chains=4, burn_in=3, thinning=1),
            solver=Optax.adam(0.05, max_steps=20),
            penalty=Penalty(l2=0.01),
            reweight=reweight,
            verbose=False,
        ),
        init_model=sparse_init,
        key=jax.random.PRNGKey(12),
    )
    assert isinstance(res_sparse, FitResult)
    assert isinstance(res_sparse.model, SparseIsing)
    assert res_sparse.n_steps == 20
    assert res_sparse.metric == 'penalized_gradient_norm_sq'
    assert nll(X, res_sparse.model) < nll_before
    assert jnp.all(res_sparse.model.weights[~res_sparse.model.mask] == 0.0)
    dense_sparse = res_sparse.model.to_dense().J
    assert jnp.array_equal(dense_sparse, dense_sparse.T)
    if reweight is not None:
        assert isinstance(res_sparse.diagnostics['n_resamples'], int)
        assert isinstance(res_sparse.diagnostics['final_ess'], float)
        return

    # 2. LowRankSparseIsing, LatticeIsing, Independent (MCMC generic path)
    smoke_sampler = Gibbs(n_samples=16, n_chains=2, burn_in=2, thinning=1)
    smoke_solver = Optax.adam(0.05, max_steps=6)

    lr_init = LowRankSparseIsing(
        U=jnp.array([[0.2], [-0.1], [0.15], [-0.2]], dtype=jnp.float32),
        d=jnp.array([0.3], dtype=jnp.float32),
        h=jnp.zeros(n_spins, dtype=jnp.float32),
        sparse=SparseCouplings.from_adjacency_mask(mask),
    )
    res_lr = jxs.fit(
        X,
        MLE(
            sampler=smoke_sampler,
            solver=smoke_solver,
            verbose=False,
        ),
        init_model=lr_init,
        key=jax.random.PRNGKey(13),
    )
    assert isinstance(res_lr.model, LowRankSparseIsing)
    assert jnp.all(jnp.isfinite(res_lr.model.U))
    assert jnp.all(jnp.isfinite(res_lr.model.d))
    assert jnp.all(jnp.isfinite(res_lr.model.h))
    assert res_lr.model.sparse is not None
    assert jnp.all(jnp.isfinite(res_lr.model.sparse.weights))

    conv_init = LatticeIsing.grid_2d(2, 2, weights=jnp.zeros(2), h=0.0)
    res_conv = jxs.fit(
        X,
        MLE(
            sampler=smoke_sampler,
            solver=smoke_solver,
            verbose=False,
        ),
        init_model=conv_init,
        key=jax.random.PRNGKey(14),
    )
    assert isinstance(res_conv.model, LatticeIsing)
    assert jnp.all(jnp.isfinite(res_conv.model.weights))
    assert jnp.all(jnp.isfinite(res_conv.model.h))

    ind_init = Independent(h=jnp.zeros(n_spins, dtype=jnp.float32))
    res_ind = jxs.fit(
        X,
        MLE(
            sampler=smoke_sampler,
            solver=smoke_solver,
            verbose=False,
        ),
        init_model=ind_init,
        key=jax.random.PRNGKey(15),
    )
    assert isinstance(res_ind.model, Independent)
    assert jnp.all(jnp.isfinite(res_ind.model.h))
    assert not jnp.allclose(res_ind.model.h, ind_init.h)


@pytest.mark.parametrize('reweight', [None, SNIS()])
def test_mle_generic_custom_potential_preserves_constraints_and_improves_nll(reweight):
    """MLE (MCMC and SNIS) trains NonlinearIsing with constraints and frozen knots."""
    n_spins = 4
    mask = jnp.array(
        [[0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0]],
        dtype=bool,
    )
    J_true = jnp.array(
        [[0, 0.8, 0, -0.6], [0.5, 0, 0.7, 0], [0, -0.8, 0, 0.6], [-0.5, 0, -0.7, 0]],
        dtype=jnp.float32,
    )
    J_true = J_true / jnp.linalg.norm(J_true, axis=1, keepdims=True)
    knots = jnp.array([-2.0, -0.5, 0.5, 2.0], dtype=jnp.float32)
    target = NonlinearIsing(
        J_true,
        jnp.array([0.2, -0.1, 0.15, -0.2], dtype=jnp.float32),
        PiecewiseLinearPotential(
            knots, jnp.array([-0.3, 0.6, -0.2, 0.4], dtype=jnp.float32)
        ),
    )
    X = _sample_exact_boltzmann(target, 200, jax.random.PRNGKey(21))

    raw_J = jax.random.normal(jax.random.PRNGKey(22), (n_spins, n_spins)) * mask
    raw_J = raw_J.at[jnp.diag_indices(n_spins)].set(0)
    raw_J = raw_J / jnp.linalg.norm(raw_J, axis=1, keepdims=True)
    initial = NonlinearIsing(
        raw_J,
        jnp.zeros(n_spins, dtype=jnp.float32),
        PiecewiseLinearPotential(
            knots, jnp.array([-0.1, 0.1, 0.1, -0.1], dtype=jnp.float32)
        ),
    )
    nll_before = nll(X, initial)
    result = jxs.fit(
        X,
        MLE(
            sampler=Gibbs(n_samples=32, n_chains=4, burn_in=3, thinning=1),
            solver=Optax.adam(0.04, max_steps=25),
            reweight=reweight,
            constraint=Compose(ApplyMask(mask), NormalizeRows()),
            verbose=False,
        ),
        init_model=initial,
        key=jax.random.PRNGKey(23),
    )
    assert isinstance(result.model, NonlinearIsing)
    assert nll(X, result.model) < nll_before
    assert jnp.array_equal(result.model.potential.knots, knots)
    assert jnp.all(result.model.J[~mask] == 0)
    assert jnp.allclose(jnp.linalg.norm(result.model.J, axis=1), 1.0, atol=1e-6)
    assert jnp.array_equal(jnp.diag(result.model.J), jnp.zeros(n_spins))


@pytest.mark.parametrize('reweight', [None, SNIS()])
def test_mle_fitters_filter_spec_constraint_minibatch_and_epoch_zero(reweight, capsys):
    """Test filter_spec freezing, fast-path Ising mask constraint, minibatching, and max_steps=0."""
    J_init = jnp.array(
        [[0.0, 0.25, -0.15], [0.25, 0.0, 0.1], [-0.15, 0.1, 0.0]], dtype=jnp.float32
    )
    initial = Ising(J=J_init, h=jnp.zeros(3, dtype=jnp.float32))
    X = jnp.array(
        [[1, 1, 1], [1, 1, -1], [1, -1, 1], [1, 1, 1], [-1, 1, 1], [1, -1, -1]],
        dtype=jnp.float32,
    )

    # 1. filter_spec freezing J (routes to generic path)
    shared_sampler = Gibbs(n_samples=16, burn_in=2, thinning=1)
    filter_spec = eqx.tree_at(
        lambda m: (m.J, m.h),
        jax.tree_util.tree_map(lambda _: False, initial),
        (False, True),
    )
    res_frozen = jxs.fit(
        X,
        MLE(
            sampler=shared_sampler,
            solver=Optax.adam(0.05, max_steps=4),
            reweight=reweight,
            filter_spec=filter_spec,
            verbose=False,
        ),
        init_model=initial,
        key=jax.random.PRNGKey(31),
    )
    assert isinstance(res_frozen.model, Ising)
    assert jnp.array_equal(res_frozen.model.J, J_init)
    assert not jnp.allclose(res_frozen.model.h, initial.h)

    # 2. Ising with symmetric ApplyMask constraint (stays on fast path)
    sym_mask = jnp.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=bool)
    res_masked = jxs.fit(
        X,
        MLE(
            sampler=shared_sampler,
            solver=Optax.adam(0.05, max_steps=4),
            reweight=reweight,
            constraint=ApplyMask(sym_mask),
            verbose=False,
        ),
        init_model=Ising.zeros(3),
        key=jax.random.PRNGKey(32),
    )
    assert isinstance(res_masked.model, Ising)
    assert jnp.all(res_masked.model.J[~sym_mask] == 0.0)
    assert jnp.array_equal(res_masked.model.J, res_masked.model.J.T)
    assert jnp.array_equal(jnp.diag(res_masked.model.J), jnp.zeros(3))

    # 3. Minibatching + verbose=True on generic path (tested on MCMC path; shares generic loop)
    if reweight is None:
        sparse_init = SparseIsing.from_adjacency_mask(sym_mask)
        res_mb = jxs.fit(
            X,
            MLE(
                sampler=shared_sampler,
                solver=Optax.adam(0.05, max_steps=2, batch_size=4),
                verbose=True,
            ),
            init_model=sparse_init,
            key=jax.random.PRNGKey(33),
        )
        assert isinstance(res_mb.model, SparseIsing)
        assert res_mb.n_steps == 2
        assert res_mb.history is not None
        assert jnp.all(jnp.isfinite(res_mb.history))
        _ = capsys.readouterr()

    # 4. Step-0 projection on unnormalized NonlinearIsing
    raw_J = jnp.array(
        [[0.0, 2.0, 0.0], [3.0, 0.0, 4.0], [0.0, 5.0, 0.0]],
        dtype=jnp.float32,
    )
    cp_init = NonlinearIsing(
        raw_J, jnp.zeros(3, dtype=jnp.float32), IdentityPotential()
    )
    res_zero = jxs.fit(
        X,
        MLE(
            solver=Optax.adam(max_steps=0),
            reweight=reweight,
            constraint=NormalizeRows(),
            verbose=False,
        ),
        init_model=cp_init,
        key=jax.random.PRNGKey(34),
    )
    assert isinstance(res_zero.model, NonlinearIsing)
    assert res_zero.n_steps == 0
    assert jnp.allclose(jnp.linalg.norm(res_zero.model.J, axis=1), 1.0, atol=1e-6)
    expected_diags = (
        {'n_resamples': 0, 'final_ess': 0.0} if reweight is not None else {}
    )
    assert res_zero.diagnostics == expected_diags


def test_mle_generic_xla_cache_reuse_across_learning_rates():
    """Generic and sparse MCMC-MLE / SNIS-MLE scans reuse XLA caches across learning rates."""
    X = jnp.array([[1, 1, -1], [1, -1, 1], [-1, 1, 1], [-1, -1, -1]], dtype=jnp.float32)
    key = jax.random.PRNGKey(41)
    sampler = Gibbs(n_samples=16, burn_in=2, thinning=1)

    # 1. Generic scan path (LatticeIsing does not use the dense/sparse fast paths)
    lattice_init = LatticeIsing.grid_1d(3)
    jxs.fit(
        X,
        MLE(
            sampler=sampler,
            solver=Optax.adam(1e-3, max_steps=2),
            verbose=False,
        ),
        init_model=lattice_init,
        key=key,
    )
    mcmc_cache = mle_mod._mcmc_mle_scan._cached._cache_size()
    assert mcmc_cache >= 1
    for lr in (1e-3, 5e-3):
        jxs.fit(
            X,
            MLE(
                sampler=sampler,
                solver=Optax.adam(lr, max_steps=2),
                verbose=False,
            ),
            init_model=lattice_init,
            key=key,
        )
    assert mle_mod._mcmc_mle_scan._cached._cache_size() == mcmc_cache

    jxs.fit(
        X,
        MLE(
            sampler=sampler,
            solver=Optax.adam(1e-3, max_steps=2),
            reweight=SNIS(),
            verbose=False,
        ),
        init_model=lattice_init,
        key=key,
    )
    snis_cache = mle_mod._snis_mle_scan._cached._cache_size()
    assert snis_cache >= 1
    for lr in (1e-3, 5e-3):
        jxs.fit(
            X,
            MLE(
                sampler=sampler,
                solver=Optax.adam(lr, max_steps=2),
                reweight=SNIS(),
                verbose=False,
            ),
            init_model=lattice_init,
            key=key,
        )
    assert mle_mod._snis_mle_scan._cached._cache_size() == snis_cache

    # 2. Sparse fast-path scan cache reuse
    mask = jnp.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=bool)
    sparse_init = SparseIsing.from_adjacency_mask(mask)
    jxs.fit(
        X,
        MLE(
            sampler=sampler,
            solver=Optax.adam(1e-3, max_steps=2),
            verbose=False,
        ),
        init_model=sparse_init,
        key=key,
    )
    sparse_mcmc_cache = mle_mod._mcmc_mle_scan._cached._cache_size()
    assert sparse_mcmc_cache >= 1
    for lr in (1e-3, 5e-3):
        jxs.fit(
            X,
            MLE(
                sampler=sampler,
                solver=Optax.adam(lr, max_steps=2),
                verbose=False,
            ),
            init_model=sparse_init,
            key=key,
        )
    assert mle_mod._mcmc_mle_scan._cached._cache_size() == sparse_mcmc_cache

    jxs.fit(
        X,
        MLE(
            sampler=sampler,
            solver=Optax.adam(1e-3, max_steps=2),
            reweight=SNIS(),
            verbose=False,
        ),
        init_model=sparse_init,
        key=key,
    )
    sparse_snis_cache = mle_mod._snis_mle_scan._cached._cache_size()
    assert sparse_snis_cache >= 1
    for lr in (1e-3, 5e-3):
        jxs.fit(
            X,
            MLE(
                sampler=sampler,
                solver=Optax.adam(lr, max_steps=2),
                reweight=SNIS(),
                verbose=False,
            ),
            init_model=sparse_init,
            key=key,
        )
    assert mle_mod._snis_mle_scan._cached._cache_size() == sparse_snis_cache
