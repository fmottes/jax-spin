"""Parity and training checks for structured kinetic models."""

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jax_spin as jxs
from jax_spin.constraints import NonnegativeCouplings, NormalizeRows


def test_directed_sparse_fields() -> None:
    edges = np.array([[2, 1], [0, 0], [0, 2]])
    model = jxs.SparseKineticIsing.from_edges(3, edges, np.array([0.5, -0.3, 0.4]))
    with pytest.raises(ValueError, match='state must have shape'):
        model.couplings.matvec(jnp.ones(2))
    dense = model.to_dense()
    np.testing.assert_allclose(dense.J, [[-0.3, 0, 0.4], [0, 0, 0], [0, 0.5, 0]])
    X = jxs.evolve(
        model, 5, n_trajectories=2, return_trajectory=True, key=jax.random.key(0)
    )
    np.testing.assert_allclose(
        model.log_transition_prob(X[:, :-1], X[:, 1:]),
        dense.log_transition_prob(X[:, :-1], X[:, 1:]),
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        NormalizeRows()(model).to_dense().J, NormalizeRows()(dense).J
    )
    np.testing.assert_allclose(
        NonnegativeCouplings()(model).to_dense().J, jnp.maximum(dense.J, 0)
    )
    with pytest.raises(ValueError, match='Duplicate'):
        jxs.SparseKineticIsing.from_edges(3, np.array([[2, 1], [2, 1]]))


def test_sparse_fit_matches_dense_mask() -> None:
    mask = jnp.array([[True, False, True], [False, False, False], [True, False, False]])
    init = jxs.SparseKineticIsing.from_dense(jnp.zeros((3, 3)), jnp.zeros(3), mask=mask)
    X = jax.random.rademacher(jax.random.key(2), (60, 3))
    solver = jxs.inference.LBFGS(max_steps=8, tol=None)
    sparse = jxs.fit(X, jxs.KineticMLE(solver=solver, chunk_size=2), init_model=init)
    dense = jxs.fit(
        X, jxs.KineticMLE(solver=solver, constraint=jxs.constraints.ApplyMask(mask))
    )
    np.testing.assert_allclose(sparse.model.to_dense().J, dense.model.J, atol=1e-5)
    np.testing.assert_allclose(sparse.model.h, dense.model.h, atol=1e-5)
    np.testing.assert_allclose(sparse.final_data_loss, dense.final_data_loss, rtol=1e-6)


def test_low_rank_with_directed_residual() -> None:
    residual = jxs.models.DirectedSparseCouplings.from_edges(
        3, np.array([[2, 1], [0, 0]]), np.array([0.2, 0.5])
    )
    model = jxs.LowRankSparseKineticIsing.random(
        3, 2, sparse=residual, key=jax.random.key(1)
    )
    X = jxs.evolve(model, 30, key=jax.random.key(2))
    np.testing.assert_allclose(
        model.conditional_logits(X), model.to_dense().conditional_logits(X), atol=1e-6
    )
    result = jxs.fit(
        X, jxs.KineticMLE(solver=jxs.inference.LBFGS(max_steps=3)), init_model=model
    )
    assert result.final_data_loss < jxs.transition_nll(X, model)
    assert not np.array_equal(result.model.sparse.weights, residual.weights)


def test_nonlinear_batched_fields_and_fit() -> None:
    dense = jxs.KineticIsing.random(3, key=jax.random.key(4))
    X = jxs.evolve(dense, 12, n_trajectories=2, key=jax.random.key(5))
    identity = jxs.NonlinearKineticIsing(
        dense.J, dense.h, jxs.models.IdentityPotential()
    )
    np.testing.assert_allclose(
        identity.conditional_logits(X), dense.conditional_logits(X)
    )
    invalid = jxs.NonlinearKineticIsing(dense.J, dense.h, lambda x: x[:, None])
    for state in (X[0, 0], X):
        with pytest.raises(ValueError, match='potential must return shape'):
            invalid.conditional_logits(state)
    knots = jnp.tile(jnp.array([-10.0, 0.0, 10.0]), (3, 1))
    scales = jnp.array([1.0, 2.0, -1.0])
    potential = jxs.models.PerSitePotential(knots, knots * scales[:, None])
    model = jxs.NonlinearKineticIsing(dense.J, dense.h, potential)
    np.testing.assert_allclose(
        model.effective_fields(X), (X @ dense.J.T) * scales + dense.h, atol=2e-6
    )
    result = jxs.fit(
        X, jxs.KineticMLE(solver=jxs.inference.LBFGS(max_steps=3)), init_model=model
    )
    assert result.final_data_loss < jxs.transition_nll(X, model)
    np.testing.assert_array_equal(result.model.potential.knots, knots)


def test_structured_kinetic_io(tmp_path: Path) -> None:
    sparse = jxs.SparseKineticIsing.random_from_edges(
        3, np.array([[1, 2], [0, 0]]), key=jax.random.key(0)
    )
    low = jxs.LowRankSparseKineticIsing.random(
        3, 2, sparse=sparse.couplings, key=jax.random.key(1)
    )
    nonlinear = jxs.NonlinearKineticIsing.random(
        3, jxs.models.IdentityPotential(), key=jax.random.key(2)
    )
    for obj in (sparse.couplings, sparse, low, nonlinear):
        assert '\n' not in repr(obj)
        assert 'n_spins=3' in repr(obj)

    # Simulate a custom projection writing all slots. Nonzero padding breaks reload.
    sparse = eqx.tree_at(
        lambda m: m.couplings.weights, sparse, replace_fn=jnp.ones_like
    ).project_invariants()
    low = eqx.tree_at(
        lambda m: m.sparse.weights, low, replace_fn=jnp.ones_like
    ).project_invariants()
    for c in (sparse.couplings, low.sparse):
        np.testing.assert_array_equal(c.weights, c.mask)

    for model in (sparse, low, nonlinear):
        path = tmp_path / 'model.jxs'
        jxs.save(path, model)
        assert eqx.tree_equal(jxs.load(path), model)


def test_sparse_field_dtypes() -> None:
    edges = np.array([[0, 1]])
    fields = jnp.array([1, -1])
    model = jxs.SparseKineticIsing.from_edges(2, edges, h=fields)
    dense_init = jxs.SparseKineticIsing.from_dense(jnp.eye(2), fields)
    for m in (model, dense_init):
        assert m.h.dtype == m.couplings.weights.dtype
        np.testing.assert_array_equal(m.h, fields)
    inferred = jxs.SparseKineticIsing.from_edges(2, edges, h=fields.astype(jnp.float16))
    assert inferred.couplings.weights.dtype == jnp.float16
    with pytest.raises(ValueError, match='real numeric'):
        jxs.SparseKineticIsing.from_edges(2, edges, h=fields * 1j, dtype=jnp.float32)


def test_half_precision_sparse_loss_uses_wide_accumulation() -> None:
    fields = jnp.full(128, 300, dtype=jnp.float16)
    model = jxs.SparseKineticIsing.from_edges(
        128, np.empty((0, 2), dtype=int), h=fields
    )
    X = -jnp.ones((3, 128), dtype=jnp.int8)
    np.testing.assert_allclose(jxs.transition_nll(X, model), 76800)
    fit = jxs.fit(
        X, jxs.KineticMLE(solver=jxs.inference.LBFGS(max_steps=1)), init_model=model
    )
    assert fit.model.h.dtype == fields.dtype
    assert np.isfinite(fit.history).all()
    np.testing.assert_allclose(fit.final_data_loss, jxs.transition_nll(X, fit.model))


def test_sparse_fit_respects_custom_coupling_matvec() -> None:
    class ScaledCouplings(jxs.models.DirectedSparseCouplings):
        def matvec(self, state: jnp.ndarray) -> jnp.ndarray:
            return 3 * super().matvec(state)

    couplings = ScaledCouplings.from_edges(1, np.array([[0, 0]]))
    model = jxs.SparseKineticIsing(couplings, jnp.zeros(1))
    # Each sign flips four times and persists once, so the optimal field is -log(4)/2.
    X = jnp.array([1, -1, 1, -1, -1, 1, 1, -1, 1, -1, 1])[:, None]
    fit = jxs.fit(X, jxs.KineticMLE(), init_model=model)
    np.testing.assert_allclose(fit.model.couplings.weights, -np.log(4) / 6, atol=1e-5)


def test_kinetic_logits_promote_before_doubling_half_precision_fields() -> None:
    h = jnp.array([40000.0], dtype=jnp.float16)
    zeros = jnp.zeros((1, 1), dtype=h.dtype)
    X = -jnp.ones((2, 1), dtype=jnp.int8)
    for model in (
        jxs.KineticIsing(zeros, h),
        jxs.SparseKineticIsing.from_dense(zeros, h),
        jxs.LowRankSparseKineticIsing(zeros, zeros, h),
        jxs.NonlinearKineticIsing(zeros, h, jxs.models.IdentityPotential()),
    ):
        np.testing.assert_allclose(model.conditional_logits(X[0]), 80000)
        np.testing.assert_allclose(jxs.transition_nll(X, model), 80000)


def test_half_precision_joint_penalties_and_norms() -> None:
    from jax_spin.inference._solvers import tree_l1_norm, tree_l2_norm
    from jax_spin.inference._utils import l1_l2_penalty_term

    weights = jnp.full(256, 300.0, dtype=jnp.float16)
    np.testing.assert_allclose(tree_l1_norm(weights), 76800)
    np.testing.assert_allclose(tree_l2_norm(weights), 4800)
    penalty = l1_l2_penalty_term(weights, True, 0.5, 0.25, jnp.dtype(jnp.float32))
    np.testing.assert_allclose(penalty, 0.5 * 76800 + 0.125 * 4800**2)

    model = jxs.NonlinearKineticIsing(
        jnp.diag(weights[:2]),
        jnp.zeros(2, dtype=weights.dtype),
        jxs.models.IdentityPotential(),
    )
    X = -jnp.ones((3, 2), dtype=jnp.int8)
    fit = jxs.fit(
        X, jxs.KineticMLE(solver=jxs.inference.LBFGS(max_steps=1)), init_model=model
    )
    np.testing.assert_allclose(fit.history, 0)
    assert fit.model.J.dtype == weights.dtype


def test_small_site_penalty_survives_half_precision() -> None:
    model = jxs.SparseKineticIsing.from_edges(
        1, np.array([[0, 0]]), np.array([300.0], np.float16)
    )
    method = jxs.KineticMLE(
        solver=jxs.inference.LBFGS(max_steps=1, tol=1e-8),
        penalty=jxs.inference.Penalty(l2=1e-8),
    )
    fit = jxs.fit(jnp.ones((3, 1), jnp.int8), method, init_model=model)
    np.testing.assert_allclose(fit.history, 0.5 * 1e-8 * 300**2, rtol=1e-5)


def test_directed_sparse_gradient_and_normalization_ignore_padding() -> None:
    model = jxs.SparseKineticIsing.from_edges(3, np.array([[1, 0], [1, 1], [2, 0]]))
    low = jxs.LowRankSparseKineticIsing.random(
        3, 1, sparse=model.couplings, key=jax.random.key(1)
    )
    dirty = eqx.tree_at(lambda m: m.couplings.weights, model, replace_fn=jnp.ones_like)
    normalized = NormalizeRows()(dirty)
    np.testing.assert_allclose(
        normalized.couplings.weights, [[0, 0], [2**-0.5, 2**-0.5], [1, 0]], rtol=1e-6
    )
    for m in (model, low):
        grad = jax.tree.map(jnp.ones_like, eqx.filter(m, eqx.is_inexact_array))
        projected = m.project_gradient(grad)
        c = (
            projected.couplings
            if isinstance(m, jxs.SparseKineticIsing)
            else projected.sparse
        )
        assert c.mask is None
        np.testing.assert_array_equal(c.weights, model.couplings.mask)
        np.testing.assert_array_equal(projected.h, grad.h)
