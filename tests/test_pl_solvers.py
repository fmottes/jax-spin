"""Tests for second-order (L-BFGS), proximal (FISTA), minibatched, and decoupled PL solvers."""

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
import pytest

import jax_spin as jxs
import jax_spin.inference.pseudolikelihood as pl_mod
from jax_spin.constraints import (
    ApplyMask,
    Compose,
    NormalizeRows,
)
from jax_spin.estimation import all_states
from jax_spin.graphs import grid_lattice_edges
from jax_spin.inference import FISTA, LBFGS, FitResult, Optax, Penalty, Pseudolikelihood
from jax_spin.inference._site_regression import _solve_site_regression_chunk
from jax_spin.inference._solvers import (
    _lbfgs_step_core,
    fista_step,
    init_fista_state,
    make_lbfgs_optimizer,
    soft_threshold,
    solve_fista_batched_with_status,
    solve_lbfgs_batched_with_status,
    solve_optax_batched_with_status,
)
from jax_spin.inference._utils import l1_sum_zero_subgrad
from jax_spin.inference.pseudolikelihood import (
    _pseudolikelihood_optax_scan,
    _smooth_pseudolikelihood_loss,
)
from jax_spin.models import (
    Ising,
    LatticeIsing,
    NonlinearIsing,
    PiecewiseLinearPotential,
    SparseIsing,
    default_penalty_filter_spec,
)


@pytest.fixture(scope='module')
def chain_ising_data() -> tuple[Ising, jnp.ndarray]:
    """Exact iid samples from a sparse 6-spin 1D chain Ising model (fast, zero MCMC JIT)."""
    n_spins = 6
    J = jnp.zeros((n_spins, n_spins), dtype=jnp.float32)
    for i in range(n_spins - 1):
        J = J.at[i, i + 1].set(0.5).at[i + 1, i].set(0.5)
    h = jnp.linspace(-0.2, 0.2, n_spins, dtype=jnp.float32)
    true_model = Ising(J=J, h=h)
    states = all_states(n_spins).astype(jnp.float32)
    probs = jax.nn.softmax(-jax.vmap(true_model.energy)(states))
    idx = jax.random.choice(jax.random.PRNGKey(0), states.shape[0], (600,), p=probs)
    return true_model, states[idx]


@pytest.fixture(scope='module')
def custom_potential_data() -> tuple[
    jnp.ndarray, NonlinearIsing, jnp.ndarray, jnp.ndarray, object
]:
    """Exact iid samples and initial model for a constrained 4-spin NonlinearIsing."""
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
    states = all_states(n_spins).astype(jnp.float32)
    probs = jax.nn.softmax(-jax.vmap(target.energy)(states))
    idx = jax.random.choice(jax.random.PRNGKey(1), states.shape[0], (200,), p=probs)
    X = states[idx]

    raw_J = jax.random.normal(jax.random.PRNGKey(2), (n_spins, n_spins)) * mask
    raw_J = raw_J.at[jnp.diag_indices(n_spins)].set(0.0)
    raw_J = raw_J / jnp.linalg.norm(raw_J, axis=1, keepdims=True)
    initial = NonlinearIsing(
        raw_J,
        jnp.zeros(n_spins, dtype=jnp.float32),
        PiecewiseLinearPotential(
            knots, jnp.array([-0.1, 0.1, 0.1, -0.1], dtype=jnp.float32)
        ),
    )
    constraint = Compose(ApplyMask(mask), NormalizeRows())
    return X, initial, mask, knots, constraint


class TestLBFGSSolver:
    """Tests for solver=LBFGS(...) in Pseudolikelihood."""

    def test_lbfgs_converges_faster_than_adam_on_ising(self, chain_ising_data):
        """L-BFGS reaches a strictly lower PL loss than Adam in fewer steps on Ising."""
        _, X = chain_ising_data
        initial = Ising(J=jnp.zeros((6, 6)), h=jnp.zeros(6))

        # Reuse max_steps=50 LBFGS and max_steps=30 Adam caches across chain_ising_data tests
        res_adam = jxs.fit(
            X,
            Pseudolikelihood(solver=Optax.adam(1e-2, max_steps=30)),
            init_model=initial,
        )
        res_lbfgs = jxs.fit(
            X,
            Pseudolikelihood(solver=LBFGS(max_steps=50, tol=None)),
            init_model=initial,
        )

        assert isinstance(res_lbfgs, FitResult)
        assert isinstance(res_lbfgs.model, Ising)
        assert res_lbfgs.metric == 'penalized_nlpl'
        assert res_lbfgs.converged is None
        assert res_lbfgs.history is not None
        assert res_adam.history is not None
        assert jnp.allclose(res_lbfgs.model.J, res_lbfgs.model.J.T, atol=1e-6)
        assert jnp.array_equal(jnp.diag(res_lbfgs.model.J), jnp.zeros(6))
        assert float(res_lbfgs.history[-1]) < float(res_adam.history[-1])
        assert float(res_lbfgs.history[14]) < float(res_adam.history[-1])

    def test_lbfgs_respects_custom_filter_spec_and_l2_reg(self, chain_ising_data):
        """L-BFGS honors filter_spec freezing J and Penalty(penalize_fields=...) for h."""
        true_model, X = chain_ising_data
        initial = Ising(J=true_model.J, h=jnp.zeros(6))
        filter_spec = eqx.tree_at(
            lambda m: (m.J, m.h),
            jax.tree_util.tree_map(lambda _: False, initial),
            (False, True),
        )
        res_unreg = jxs.fit(
            X,
            Pseudolikelihood(
                penalty=Penalty(l2=0.0),
                solver=LBFGS(max_steps=20, tol=None),
                filter_spec=filter_spec,
            ),
            init_model=initial,
        )
        # Default penalize_fields=False leaves h unpenalized
        res_l2_default = jxs.fit(
            X,
            Pseudolikelihood(
                penalty=Penalty(l2=0.05),
                solver=LBFGS(max_steps=20, tol=None),
                filter_spec=filter_spec,
            ),
            init_model=initial,
        )
        # penalize_fields=True shrinks h under L2
        res_l2_fields = jxs.fit(
            X,
            Pseudolikelihood(
                penalty=Penalty(l2=0.05, penalize_fields=True),
                solver=LBFGS(max_steps=20, tol=None),
                filter_spec=filter_spec,
            ),
            init_model=initial,
        )

        assert isinstance(res_l2_default.model, Ising)
        assert isinstance(res_l2_fields.model, Ising)
        assert jnp.array_equal(res_l2_default.model.J, true_model.J)
        assert jnp.array_equal(res_l2_fields.model.J, true_model.J)
        assert not jnp.allclose(res_l2_default.model.h, initial.h)
        assert jnp.allclose(res_l2_default.model.h, res_unreg.model.h, atol=1e-6)
        assert float(jnp.linalg.norm(res_l2_fields.model.h)) < float(
            jnp.linalg.norm(res_unreg.model.h)
        )

    def test_lbfgs_tol_early_stopping_and_zero_steps(self, chain_ising_data):
        """tol stops L-BFGS early once converged, and max_steps=0 returns initial model."""
        _, X = chain_ising_data
        initial = Ising(J=jnp.zeros((6, 6)), h=jnp.zeros(6))

        # Reuses default LBFGS(max_steps=100, tol=...) cache with test_auto_solver_selection
        res_stop = jxs.fit(
            X,
            Pseudolikelihood(solver=LBFGS(max_steps=100, tol=1e-4)),
            init_model=initial,
        )
        assert res_stop.n_steps < 100
        assert res_stop.converged is True
        assert res_stop.metric == 'penalized_nlpl'
        assert res_stop.history is not None
        assert res_stop.history.shape == (res_stop.n_steps,)

        res_zero = jxs.fit(
            X, Pseudolikelihood(solver=LBFGS(max_steps=0, tol=None)), init_model=initial
        )
        assert res_zero.n_steps == 0
        assert res_zero.converged is None
        assert res_zero.history is not None
        assert res_zero.history.shape == (0,)
        assert jnp.array_equal(res_zero.model.J, initial.J)

        res_zero_tol = jxs.fit(
            X, Pseudolikelihood(solver=LBFGS(max_steps=0, tol=1e-6)), init_model=initial
        )
        assert res_zero_tol.n_steps == 0
        assert res_zero_tol.converged is False

    @pytest.mark.parametrize(
        'solver_no_tol,solver_tol,penalty',
        [
            (LBFGS(max_steps=5, tol=None), LBFGS(max_steps=5, tol=1e-4), Penalty()),
            (
                FISTA(max_steps=5, tol=None),
                FISTA(max_steps=5, tol=1e-4),
                Penalty(l1=0.1),
            ),
            (
                Optax.adam(1e-2, max_steps=5, tol=None),
                Optax.adam(1e-2, max_steps=5, tol=1e-4),
                Penalty(l1=0.1),
            ),
        ],
    )
    def test_all_frozen_filter_spec(
        self, chain_ising_data, solver_no_tol, solver_tol, penalty
    ):
        """LBFGS, FISTA, and Optax handle an all-frozen filter_spec (0 trainable leaves) cleanly."""
        _, X = chain_ising_data
        initial = Ising.zeros(6)
        all_frozen = jax.tree_util.tree_map(lambda _: False, initial)

        res = jxs.fit(
            X,
            Pseudolikelihood(
                penalty=penalty,
                solver=solver_no_tol,
                filter_spec=all_frozen,
            ),
            init_model=initial,
        )
        assert res.n_steps == 5
        assert res.converged is None
        assert res.history is not None
        assert jnp.array_equal(res.model.J, initial.J)
        assert jnp.array_equal(res.model.h, initial.h)
        assert jnp.all(jnp.isfinite(res.history))
        assert jnp.allclose(res.history, res.history[0])

        res_tol = jxs.fit(
            X,
            Pseudolikelihood(
                penalty=penalty,
                solver=solver_tol,
                filter_spec=all_frozen,
            ),
            init_model=initial,
        )
        assert res_tol.n_steps == 1
        assert res_tol.converged is True
        assert res_tol.history is not None
        assert jnp.allclose(res_tol.history, res.history[0])

    def test_lbfgs_batched_skipped_step_and_step_core(self):
        """When tol triggers on step 0, solve_lbfgs_batched_with_status truncates and _lbfgs_step_core steps/stalls."""
        target = jnp.array([1.0, -2.0], dtype=jnp.float32)

        def value_fn(x: jnp.ndarray, t: jnp.ndarray) -> jnp.ndarray:
            return 0.5 * jnp.sum((x - t) ** 2)

        # At x0, grad_norm = sqrt(0.5^2 + 0.5^2) ~ 0.707 <= tol=1.0 triggers on step 0,
        # which steps from x0 to next_p == target (loss 0.0) and skips steps 1..4.
        x0 = target + jnp.array([0.5, -0.5], dtype=jnp.float32)
        final_p, losses, conv, n_used = solve_lbfgs_batched_with_status(
            x0[None, :], target[None, :], value_fn, max_steps=5, tol=1.0
        )
        final_val = value_fn(final_p[0], target)
        assert bool(jnp.all(conv))
        assert int(n_used) == 1
        assert float(losses[0, 0]) > float(final_val) + 0.1
        assert jnp.allclose(losses[0, 1:], final_val, atol=1e-6)

        # Direct _lbfgs_step_core test: takes a full step to target, then stalls at zero gradient
        opt = make_lbfgs_optimizer()
        st = opt.init(x0)
        p1, st1, l0, g0, stalled0 = _lbfgs_step_core(
            x0, st, lambda x: value_fn(x, target), opt
        )
        assert not bool(stalled0)
        assert float(l0) > 0.2
        assert float(g0) > 0.5
        assert jnp.allclose(p1, target, atol=1e-5)

        p2, _, l1, g1, stalled1 = _lbfgs_step_core(
            p1, st1, lambda x: value_fn(x, target), opt
        )
        assert bool(stalled1)
        assert float(l1) < 1e-10
        assert float(g1) < 1e-5
        assert jnp.array_equal(p2, p1)


class TestFISTASolver:
    """Tests for proximal gradient solver=FISTA(...) in Pseudolikelihood."""

    @pytest.mark.parametrize('penalize_fields', [False, True])
    def test_fista_exact_zeros_sparse_support_and_kkt_optimality(
        self, chain_ising_data, penalize_fields
    ):
        """FISTA yields exact zeros, recovers sparse graph support, and satisfies convex KKT."""
        true_model, X = chain_ising_data
        l1_reg = 0.05
        l2_reg = 0.02
        initial = Ising(J=jnp.zeros((6, 6)), h=jnp.zeros(6))

        res = jxs.fit(
            X,
            Pseudolikelihood(
                penalty=Penalty(l1=l1_reg, l2=l2_reg, penalize_fields=penalize_fields),
                solver=FISTA(max_steps=160, tol=None),
            ),
            init_model=initial,
        )
        model = res.model
        assert isinstance(model, Ising)
        assert res.metric == 'penalized_nlpl'
        assert res.history is not None
        J_est = model.J
        assert jnp.allclose(J_est, J_est.T, atol=1e-7)
        assert jnp.array_equal(jnp.diag(J_est), jnp.zeros(6))
        assert float(res.history[-1]) <= float(res.history[0])

        off_diag = ~jnp.eye(6, dtype=bool)
        assert bool(jnp.any(J_est[off_diag] == 0.0))

        # Sparse graph support recovery on the 6-spin chain
        true_edges = (jnp.abs(true_model.J) > 0) & off_diag
        est_edges = (jnp.abs(J_est) > 0.05) & off_diag
        assert bool(jnp.all(est_edges[true_edges]))
        assert float(jnp.mean(est_edges[~true_edges & off_diag])) <= 0.2

        # Exact KKT subgradient optimality conditions for convex L1 + 0.5*L2 PL
        pspec = default_penalty_filter_spec(model, penalize_fields=penalize_fields)
        loss_unreg = _smooth_pseudolikelihood_loss(model, pspec, X, 0.0)
        loss_reg = _smooth_pseudolikelihood_loss(model, pspec, X, l2_reg)
        expected_l2 = 0.5 * l2_reg * jnp.sum(model.J**2)
        if penalize_fields:
            expected_l2 = expected_l2 + 0.5 * l2_reg * jnp.sum(model.h**2)
        assert jnp.isclose(loss_reg - loss_unreg, expected_l2, atol=1e-6)

        def smooth_obj(m: Ising) -> jnp.ndarray:
            J_sym = 0.5 * (m.J + m.J.T)
            J_sym = J_sym.at[jnp.diag_indices_from(J_sym)].set(0.0)
            return _smooth_pseudolikelihood_loss(
                Ising(J=J_sym, h=m.h), pspec, X, l2_reg
            )

        grad = eqx.filter_grad(smooth_obj)(model)
        J_vals = J_est[off_diag]
        gJ_vals = grad.J[off_diag]
        nz = J_vals != 0.0
        z = J_vals == 0.0
        assert bool(jnp.any(z)) and bool(jnp.any(nz))
        assert (
            float(jnp.max(jnp.abs(gJ_vals[nz] + l1_reg * jnp.sign(J_vals[nz])))) < 1e-3
        )
        assert float(jnp.max(jnp.abs(gJ_vals[z]))) <= l1_reg + 1e-3

        if penalize_fields:
            nz_h = model.h != 0.0
            z_h = model.h == 0.0
            if bool(jnp.any(nz_h)):
                assert (
                    float(
                        jnp.max(
                            jnp.abs(grad.h[nz_h] + l1_reg * jnp.sign(model.h[nz_h]))
                        )
                    )
                    < 1e-3
                )
            if bool(jnp.any(z_h)):
                assert float(jnp.max(jnp.abs(grad.h[z_h]))) <= l1_reg + 1e-3
        else:
            # Unpenalized h satisfies smooth optimality grad.h == 0
            assert float(jnp.max(jnp.abs(grad.h))) < 1e-3

    def test_fista_huge_l1_field_penalty_toggle(self, chain_ising_data):
        """Huge L1 zeroes J only when penalize_fields=False, and zeroes both J and h when True."""
        _, X = chain_ising_data
        initial = Ising.zeros(6)

        res_unpen = jxs.fit(
            X,
            Pseudolikelihood(
                penalty=Penalty(l1=10.0, penalize_fields=False),
                solver=FISTA(max_steps=60, tol=None),
            ),
            init_model=initial,
        )
        res_pen = jxs.fit(
            X,
            Pseudolikelihood(
                penalty=Penalty(l1=10.0, penalize_fields=True),
                solver=FISTA(max_steps=60, tol=None),
            ),
            init_model=initial,
        )

        assert jnp.array_equal(res_unpen.model.J, jnp.zeros((6, 6)))
        assert float(jnp.linalg.norm(res_unpen.model.h)) > 0.05
        assert jnp.array_equal(res_pen.model.J, jnp.zeros((6, 6)))
        assert jnp.array_equal(res_pen.model.h, jnp.zeros(6))

    def test_fista_on_custom_potential_with_constraints_and_tol(
        self, custom_potential_data
    ):
        """FISTA respects NonlinearIsing constraints, frozen knots, and early stopping."""
        X, initial, mask, knots, constraint = custom_potential_data

        res = jxs.fit(
            X,
            Pseudolikelihood(
                penalty=Penalty(l1=0.01),
                solver=FISTA(max_steps=25, tol=1e-4),
                constraint=constraint,
            ),
            init_model=initial,
        )
        assert isinstance(res.model, NonlinearIsing)
        assert res.history is not None
        assert float(res.history[-1]) < float(res.history[0])
        assert jnp.array_equal(res.model.potential.knots, knots)
        assert jnp.all(res.model.J[~mask] == 0.0)
        assert jnp.array_equal(jnp.diag(res.model.J), jnp.zeros(4))
        assert jnp.allclose(jnp.linalg.norm(res.model.J, axis=1), 1.0, atol=1e-6)

    def test_joint_fista_fused_scan_tol_and_verbose(self, chain_ising_data):
        """Joint FISTA fused scan stops early with tol, honors tol=None, and matches across verbose."""
        _, X = chain_ising_data
        initial = Ising.zeros(6)
        penalty = Penalty(l1=0.05, l2=0.01)

        res_quiet_tol = jxs.fit(
            X,
            Pseudolikelihood(
                penalty=penalty,
                solver=FISTA(max_steps=200, tol=1e-5),
                verbose=False,
            ),
            init_model=initial,
        )
        res_verbose_tol = jxs.fit(
            X,
            Pseudolikelihood(
                penalty=penalty,
                solver=FISTA(max_steps=200, tol=1e-5),
                verbose=True,
            ),
            init_model=initial,
        )

        off_diag = ~jnp.eye(6, dtype=bool)
        assert res_quiet_tol.converged is True
        assert 0 < res_quiet_tol.n_steps < 200
        assert res_quiet_tol.history is not None
        assert res_quiet_tol.history.shape == (res_quiet_tol.n_steps,)
        assert bool(jnp.any(res_quiet_tol.model.J[off_diag] == 0.0))
        assert res_verbose_tol.converged is True
        assert res_verbose_tol.n_steps == res_quiet_tol.n_steps
        assert res_verbose_tol.history is not None
        assert jnp.allclose(res_verbose_tol.history, res_quiet_tol.history, atol=1e-6)
        assert jnp.allclose(res_verbose_tol.model.J, res_quiet_tol.model.J, atol=1e-6)
        assert jnp.allclose(res_verbose_tol.model.h, res_quiet_tol.model.h, atol=1e-6)

        res_quiet_fixed = jxs.fit(
            X,
            Pseudolikelihood(
                penalty=penalty,
                solver=FISTA(max_steps=30, tol=None),
                verbose=False,
            ),
            init_model=initial,
        )
        res_verbose_fixed = jxs.fit(
            X,
            Pseudolikelihood(
                penalty=penalty,
                solver=FISTA(max_steps=30, tol=None),
                verbose=True,
            ),
            init_model=initial,
        )
        assert res_quiet_fixed.converged is None
        assert res_quiet_fixed.n_steps == 30
        assert res_quiet_fixed.history is not None
        assert res_quiet_fixed.history.shape == (30,)
        assert res_verbose_fixed.converged is None
        assert res_verbose_fixed.n_steps == 30
        assert res_verbose_fixed.history is not None
        assert jnp.allclose(
            res_verbose_fixed.history, res_quiet_fixed.history, atol=1e-6
        )
        assert jnp.allclose(
            res_verbose_fixed.model.J, res_quiet_fixed.model.J, atol=1e-6
        )
        assert jnp.allclose(
            res_verbose_fixed.model.h, res_quiet_fixed.model.h, atol=1e-6
        )


class TestMinibatchPseudolikelihood:
    """Tests for Optax minibatching and auto-solver selection in Pseudolikelihood."""

    def test_minibatch_runs_and_decreases_loss(self, chain_ising_data):
        """Minibatched Adam decreases loss and preserves Ising invariants."""
        _, X = chain_ising_data
        initial = Ising(J=jnp.zeros((6, 6)), h=jnp.zeros(6))

        res = jxs.fit(
            X,
            Pseudolikelihood(
                solver=Optax.adam(0.02, max_steps=60, batch_size=64),
            ),
            init_model=initial,
            key=jax.random.PRNGKey(7),
        )
        assert res.n_steps == 60
        assert res.metric == 'penalized_nlpl'
        assert res.converged is None
        assert res.history is not None
        assert res.history.shape == (60,)
        assert float(jnp.mean(res.history[-10:])) < float(jnp.mean(res.history[:10]))
        assert jnp.allclose(res.model.J, res.model.J.T, atol=1e-6)
        assert jnp.array_equal(jnp.diag(res.model.J), jnp.zeros(6))

    def test_full_batch_size_matches_none_exactly(self, chain_ising_data):
        """batch_size=n_samples produces identical trajectory to batch_size=None under Adam."""
        _, X = chain_ising_data
        initial = Ising(J=jnp.zeros((6, 6)), h=jnp.zeros(6))

        # Reuses max_steps=30 full-batch Adam cache from test_lbfgs_converges_faster_than_adam_on_ising
        res_none = jxs.fit(
            X,
            Pseudolikelihood(
                solver=Optax.adam(max_steps=30, batch_size=None),
            ),
            init_model=initial,
        )
        res_full = jxs.fit(
            X,
            Pseudolikelihood(
                solver=Optax.adam(max_steps=30, batch_size=X.shape[0]),
            ),
            init_model=initial,
        )
        assert res_none.history is not None and res_full.history is not None
        assert jnp.array_equal(res_none.history, res_full.history)
        assert jnp.array_equal(res_none.model.J, res_full.model.J)
        assert jnp.array_equal(res_none.model.h, res_full.model.h)

    def test_auto_solver_selection_and_optional_key(self, chain_ising_data):
        """solver=None auto-selects LBFGS/FISTA, defaults to zero init, and omits key unless minibatching."""
        _, X = chain_ising_data

        # 1. Zero-init without key when max_steps=0
        res_zero = jxs.fit(X, Pseudolikelihood(solver=LBFGS(max_steps=0)))
        assert jnp.array_equal(res_zero.model.J, jnp.zeros((6, 6)))
        assert jnp.array_equal(res_zero.model.h, jnp.zeros(6))

        # 2. solver=None + l1=0 -> matches explicit LBFGS()
        res_auto_lbfgs = jxs.fit(X, Pseudolikelihood())
        res_lbfgs = jxs.fit(X, Pseudolikelihood(solver=LBFGS()))
        assert res_auto_lbfgs.history is not None and res_lbfgs.history is not None
        assert jnp.array_equal(res_auto_lbfgs.model.J, res_lbfgs.model.J)
        assert jnp.array_equal(res_auto_lbfgs.history, res_lbfgs.history)

        # 3. solver=None + l1 > 0 -> matches explicit FISTA() with exact zeros
        res_auto_fista = jxs.fit(X, Pseudolikelihood(penalty=Penalty(l1=0.1)))
        res_fista = jxs.fit(
            X, Pseudolikelihood(penalty=Penalty(l1=0.1), solver=FISTA())
        )
        assert jnp.array_equal(res_auto_fista.model.J, res_fista.model.J)

        # 4. Custom Optax transform works without requiring key on full batch
        sgd_solver = Optax(optax.sgd(0.05), max_steps=5)
        assert sgd_solver.max_steps == 5
        assert 'max_steps=5' in repr(sgd_solver)
        assert 'max_steps=20' in repr(Optax.adam(1e-2, max_steps=20))
        res_sgd = jxs.fit(X, Pseudolikelihood(solver=sgd_solver))
        assert res_sgd.n_steps == 5

        # 5. Minibatching without key raises ValueError
        with pytest.raises(ValueError, match='key is required'):
            jxs.fit(X, Pseudolikelihood(solver=Optax.adam(max_steps=5, batch_size=64)))

    def test_stochastic_tol_patience_and_traced_reg(self, chain_ising_data):
        """Optax honors `patience` consecutive tol hits uniformly across full-batch and minibatch."""
        _, X = chain_ising_data
        initial = Ising.zeros(6)

        # tol=1e3 is satisfied on every step: patience=1 stops at 1, default patience=5 stops at 5
        res_pat1 = jxs.fit(
            X,
            Pseudolikelihood(
                solver=Optax.adam(max_steps=20, tol=1e3, patience=1),
            ),
            init_model=initial,
        )
        res_det = jxs.fit(
            X,
            Pseudolikelihood(
                solver=Optax.adam(max_steps=20, tol=1e3),
            ),
            init_model=initial,
        )
        res_stoch = jxs.fit(
            X,
            Pseudolikelihood(
                solver=Optax.adam(max_steps=20, batch_size=64, tol=1e3),
            ),
            init_model=initial,
            key=jax.random.PRNGKey(11),
        )
        assert res_pat1.n_steps == 1
        assert res_pat1.converged is True
        assert res_det.n_steps == 5
        assert res_det.converged is True
        assert res_stoch.n_steps == 5
        assert res_stoch.converged is True

        # Varying l1/l2 on Adam uses traced scalars (reuses max_steps=30 full-batch Adam cache)
        res_reg1 = jxs.fit(
            X,
            Pseudolikelihood(
                penalty=Penalty(l1=0.0, l2=0.0),
                solver=Optax.adam(0.05, max_steps=30),
            ),
            init_model=initial,
        )
        res_reg2 = jxs.fit(
            X,
            Pseudolikelihood(
                penalty=Penalty(l1=0.05, l2=0.2),
                solver=Optax.adam(0.05, max_steps=30),
            ),
            init_model=initial,
        )
        assert float(jnp.linalg.norm(res_reg2.model.J)) < float(
            jnp.linalg.norm(res_reg1.model.J)
        )

    def test_optax_l1_zero_subgrad_no_bias_at_zero(self):
        """Optax + L1 uses unbiased zero-at-zero subgradient without negative drift at theta=0."""
        assert float(eqx.filter_grad(l1_sum_zero_subgrad)(jnp.asarray(0.0))) == 0.0
        g_vec = jax.grad(l1_sum_zero_subgrad)(jnp.array([-2.0, 0.0, 3.0]))
        assert jnp.array_equal(g_vec, jnp.array([-1.0, 0.0, 1.0]))

        # Uniform distribution over all 2^4 states has identically zero means and correlations
        X_sym = all_states(4).astype(jnp.float32)
        initial = Ising.zeros(4)
        for method_cls in (Pseudolikelihood, jxs.inference.DecoupledPseudolikelihood):
            res = jxs.fit(
                X_sym,
                method_cls(
                    penalty=Penalty(l1=1.0, penalize_fields=True),
                    solver=Optax.adam(0.01, max_steps=5),
                ),
                init_model=initial,
            )
            assert jnp.array_equal(res.model.J, jnp.zeros((4, 4)))
            assert jnp.array_equal(res.model.h, jnp.zeros(4))


class TestDecoupledPseudolikelihood:
    """Tests for DecoupledPseudolikelihood."""

    def test_decoupled_matches_full_pl_and_chunk_invariance_lbfgs(
        self, chain_ising_data
    ):
        """Decoupled L-BFGS with non-divisible chunk_size matches full PL and ground truth."""
        true_model, X = chain_ising_data
        initial = Ising(J=jnp.zeros((6, 6)), h=jnp.zeros(6))

        res_full = jxs.fit(
            X,
            Pseudolikelihood(solver=LBFGS(max_steps=50, tol=None)),
            init_model=initial,
        )
        # 6 % 4 == 2 exercises tail padding while matching coupled PL
        res_dec = jxs.fit(
            X,
            jxs.inference.DecoupledPseudolikelihood(
                solver=LBFGS(max_steps=50, tol=None), chunk_size=4
            ),
        )

        assert isinstance(res_dec, FitResult)
        assert isinstance(res_dec.model, Ising)
        assert res_dec.n_steps == 50
        assert res_dec.metric == 'penalized_site_nlpl'
        assert res_dec.converged is None
        assert res_dec.history is not None
        assert res_dec.history.shape == (50,)
        assert jnp.array_equal(res_dec.model.J, res_dec.model.J.T)
        assert jnp.array_equal(jnp.diag(res_dec.model.J), jnp.zeros(6))

        # Matches coupled full PL and ground truth
        assert jnp.allclose(res_dec.model.J, res_full.model.J, atol=0.06)
        assert jnp.allclose(res_dec.model.h, res_full.model.h, atol=0.06)
        assert float(jnp.max(jnp.abs(res_dec.model.J - true_model.J))) < 0.2

    def test_decoupled_fista_exact_sparsity_and_field_penalty(self, chain_ising_data):
        """Decoupled FISTA auto-selects on l1 > 0, yields exact zeros, and honors penalize_fields."""
        true_model, X = chain_ising_data

        res_all = jxs.fit(
            X,
            jxs.inference.DecoupledPseudolikelihood(
                penalty=Penalty(l1=0.05),
                solver=FISTA(max_steps=60, tol=None),
                chunk_size=None,
            ),
        )
        # Auto-selects FISTA when solver=None and l1 > 0
        res_auto = jxs.fit(
            X, jxs.inference.DecoupledPseudolikelihood(penalty=Penalty(l1=0.05))
        )
        # Sweeping l1 reuses exact same XLA cache (l1 is traced)
        res_huge_l1 = jxs.fit(
            X,
            jxs.inference.DecoupledPseudolikelihood(
                penalty=Penalty(l1=10.0),
                solver=FISTA(max_steps=60, tol=None),
                chunk_size=None,
            ),
        )
        res_huge_l1_fields = jxs.fit(
            X,
            jxs.inference.DecoupledPseudolikelihood(
                penalty=Penalty(l1=10.0, penalize_fields=True),
                solver=FISTA(max_steps=60, tol=None),
                chunk_size=None,
            ),
        )

        J_est = res_all.model.J
        off_diag = ~jnp.eye(6, dtype=bool)
        assert jnp.array_equal(J_est, J_est.T)
        assert jnp.array_equal(jnp.diag(J_est), jnp.zeros(6))
        assert bool(jnp.any(J_est[off_diag] == 0.0))
        assert bool(jnp.any(res_auto.model.J[off_diag] == 0.0))

        # True edges recovered
        true_edges = (jnp.abs(true_model.J) > 0) & off_diag
        assert bool(jnp.all(jnp.abs(J_est[true_edges]) > 0.05))

        # Default penalize_fields=False: huge l1 zeroes couplings while preserving non-zero h
        assert jnp.array_equal(res_huge_l1.model.J, jnp.zeros((6, 6)))
        assert float(jnp.linalg.norm(res_huge_l1.model.h)) > 0.05

        # penalize_fields=True: huge l1 zeroes both J and h
        assert jnp.array_equal(res_huge_l1_fields.model.J, jnp.zeros((6, 6)))
        assert jnp.array_equal(res_huge_l1_fields.model.h, jnp.zeros(6))

    def test_decoupled_scales_to_large_n_quickly(self):
        """Decoupled PL handles N=24 cleanly with chunking, tol, L1, and L2."""
        n_spins = 24
        key = jax.random.PRNGKey(99)
        X = (
            2
            * jax.random.bernoulli(key, p=0.55, shape=(80, n_spins)).astype(jnp.float32)
            - 1
        )

        res_fista = jxs.fit(
            X,
            jxs.inference.DecoupledPseudolikelihood(
                penalty=Penalty(l1=0.1, l2=0.05),
                solver=FISTA(max_steps=12, tol=1e-4),
                chunk_size=12,
            ),
        )
        off_diag = ~jnp.eye(n_spins, dtype=bool)
        assert res_fista.model.J.shape == (n_spins, n_spins)
        assert res_fista.model.h.shape == (n_spins,)
        assert res_fista.history is not None
        assert res_fista.converged is not None
        assert jnp.all(jnp.isfinite(res_fista.model.J))
        assert jnp.all(jnp.isfinite(res_fista.model.h))
        assert jnp.array_equal(res_fista.model.J, res_fista.model.J.T)
        assert jnp.array_equal(jnp.diag(res_fista.model.J), jnp.zeros(n_spins))
        assert float(res_fista.history[-1]) < float(res_fista.history[0])
        assert bool(jnp.any(res_fista.model.J[off_diag] == 0.0))

    def test_decoupled_warm_start_and_zero_steps(self, chain_ising_data):
        """Decoupled PL supports warm-starting from model and max_steps=0."""
        true_model, X = chain_ising_data
        res0 = jxs.fit(
            X,
            jxs.inference.DecoupledPseudolikelihood(
                solver=LBFGS(max_steps=0, tol=None)
            ),
            init_model=true_model,
        )
        assert res0.n_steps == 0
        assert res0.converged is None
        assert res0.history is not None
        assert res0.history.shape == (0,)
        assert jnp.array_equal(res0.model.J, true_model.J)
        assert jnp.array_equal(res0.model.h, true_model.h)

    @pytest.mark.parametrize('penalize_fields', [False, True])
    def test_regularization_parity_with_coupled_pl(
        self, chain_ising_data, penalize_fields
    ):
        """Coupled and decoupled PL share identical L2/L1 regularization semantics for J and h."""
        _, X = chain_ising_data
        l2_reg = 0.1
        l1_reg = 0.05

        # Reuse max_steps=50 (L-BFGS) and max_steps=60 (FISTA) caches from earlier decoupled tests
        res_coupled_l2 = jxs.fit(
            X,
            Pseudolikelihood(
                penalty=Penalty(l2=l2_reg, penalize_fields=penalize_fields),
                solver=LBFGS(max_steps=50, tol=None),
            ),
        )
        res_dec_l2 = jxs.fit(
            X,
            jxs.inference.DecoupledPseudolikelihood(
                penalty=Penalty(l2=l2_reg, penalize_fields=penalize_fields),
                solver=LBFGS(max_steps=50, tol=None),
            ),
        )
        assert jnp.allclose(res_coupled_l2.model.J, res_dec_l2.model.J, atol=0.06)
        assert jnp.allclose(res_coupled_l2.model.h, res_dec_l2.model.h, atol=0.06)

        res_coupled_l1 = jxs.fit(
            X,
            Pseudolikelihood(
                penalty=Penalty(l1=l1_reg, l2=0.02, penalize_fields=penalize_fields),
                solver=FISTA(max_steps=60, tol=None),
            ),
        )
        res_dec_l1 = jxs.fit(
            X,
            jxs.inference.DecoupledPseudolikelihood(
                penalty=Penalty(l1=l1_reg, l2=0.02, penalize_fields=penalize_fields),
                solver=FISTA(max_steps=60, tol=None),
            ),
        )
        assert jnp.allclose(res_coupled_l1.model.J, res_dec_l1.model.J, atol=0.06)
        assert jnp.allclose(res_coupled_l1.model.h, res_dec_l1.model.h, atol=0.06)

    def test_decoupled_apply_mask_fast_path_matches_joint_and_truncates_history(
        self, chain_ising_data, monkeypatch
    ):
        """Decoupled PL with constraint=ApplyMask(sym_mask) runs fast per-site path, matches joint PL, and truncates history."""
        true_model, X = chain_ising_data
        mask = true_model.J != 0.0
        assert bool(jnp.array_equal(mask, mask.T))

        fast_calls = 0
        orig_solve_sites = pl_mod.solve_site_regressions

        def spy_solve_sites(*args, **kwargs):
            nonlocal fast_calls
            fast_calls += 1
            return orig_solve_sites(*args, **kwargs)

        monkeypatch.setattr(pl_mod, 'solve_site_regressions', spy_solve_sites)

        est_dec = jxs.inference.DecoupledPseudolikelihood(
            solver=LBFGS(max_steps=50, tol=1e-5), constraint=ApplyMask(mask)
        )
        assert est_dec == jxs.inference.DecoupledPseudolikelihood(
            solver=LBFGS(max_steps=50, tol=1e-5), constraint=ApplyMask(jnp.array(mask))
        )
        res_dec = jxs.fit(X, est_dec)
        assert fast_calls == 1
        assert res_dec.converged is True
        assert res_dec.history is not None
        assert res_dec.history.shape == (res_dec.n_steps,)
        assert res_dec.n_steps < 50
        assert jnp.all(res_dec.model.J[~mask] == 0.0)
        assert jnp.array_equal(res_dec.model.J, res_dec.model.J.T)
        assert jnp.array_equal(jnp.diag(res_dec.model.J), jnp.zeros(6))

        res_joint = jxs.fit(
            X,
            Pseudolikelihood(
                solver=LBFGS(max_steps=50, tol=1e-5),
                constraint=ApplyMask(mask),
            ),
        )
        assert fast_calls == 1
        assert jnp.all(res_joint.model.J[~mask] == 0.0)
        assert jnp.allclose(res_dec.model.J, res_joint.model.J, atol=0.06)
        assert jnp.allclose(res_dec.model.h, res_joint.model.h, atol=0.06)

        # Decoupled FISTA and Optax also work with ApplyMask and truncate history when tol is set
        res_fista = jxs.fit(
            X,
            jxs.inference.DecoupledPseudolikelihood(
                penalty=Penalty(l1=0.02),
                solver=FISTA(max_steps=80, tol=1e-4),
                constraint=ApplyMask(mask),
            ),
        )
        assert fast_calls == 2
        assert res_fista.converged is True
        assert res_fista.history is not None
        assert res_fista.history.shape == (res_fista.n_steps,)
        assert res_fista.n_steps < 80
        assert jnp.all(res_fista.model.J[~mask] == 0.0)

        res_optax = jxs.fit(
            X,
            jxs.inference.DecoupledPseudolikelihood(
                solver=Optax.adam(0.08, max_steps=150, tol=1e-4),
                constraint=ApplyMask(mask),
            ),
        )
        assert fast_calls == 3
        assert res_optax.converged is True
        assert res_optax.history is not None
        assert res_optax.history.shape == (res_optax.n_steps,)
        assert res_optax.n_steps < 150
        assert jnp.all(res_optax.model.J[~mask] == 0.0)


class TestValidationAndErrors:
    """Validation and error-handling tests for Pseudolikelihood and solver configs."""

    def _data(self) -> jnp.ndarray:
        return jnp.array(
            [[1, 1, -1], [1, -1, 1], [-1, 1, 1], [-1, -1, -1]], dtype=jnp.float32
        )

    def test_invalid_solver_raises(self):
        with pytest.raises(TypeError, match='solver'):
            Pseudolikelihood(solver='newton')  # type: ignore[arg-type]
        with pytest.raises(ValueError, match='minibatching'):
            jxs.inference.DecoupledPseudolikelihood(solver=Optax.adam(batch_size=2))

    def test_lbfgs_rejects_l1_reg(self):
        with pytest.raises(ValueError, match='FISTA'):
            Pseudolikelihood(penalty=Penalty(l1=0.01), solver=LBFGS(max_steps=5))
        with pytest.raises(ValueError, match='FISTA'):
            jxs.inference.DecoupledPseudolikelihood(
                penalty=Penalty(l1=0.01), solver=LBFGS(max_steps=5)
            )

    @pytest.mark.parametrize('bad_bs', [0, -1])
    def test_invalid_batch_size_config_raises(self, bad_bs):
        with pytest.raises(ValueError, match='batch_size'):
            Optax.adam(max_steps=5, batch_size=bad_bs)

    def test_batch_size_exceeding_dataset_raises(self):
        X = self._data()
        with pytest.raises(ValueError, match='batch_size'):
            jxs.fit(
                X,
                Pseudolikelihood(solver=Optax.adam(max_steps=5, batch_size=5)),
                key=jax.random.PRNGKey(0),
            )

    @pytest.mark.parametrize('bad_tol', [0.0, -1e-4, float('nan'), float('inf')])
    def test_invalid_tol_raises(self, bad_tol):
        with pytest.raises(ValueError, match='tol'):
            LBFGS(max_steps=5, tol=bad_tol)
        with pytest.raises(ValueError, match='tol'):
            FISTA(max_steps=5, tol=bad_tol)
        with pytest.raises(ValueError, match='tol'):
            Optax.adam(max_steps=5, tol=bad_tol)

    def test_decoupled_validation_errors(self):
        X = self._data()
        with pytest.raises(ValueError, match='chunk_size'):
            jxs.inference.DecoupledPseudolikelihood(
                solver=LBFGS(max_steps=5), chunk_size=0
            )
        with pytest.raises(TypeError, match='filter_spec'):
            jxs.inference.DecoupledPseudolikelihood(filter_spec=lambda _: True)
        with pytest.raises(ValueError, match='constraint'):
            jxs.inference.DecoupledPseudolikelihood(constraint=NormalizeRows())

        # Removed mask= kwarg raises TypeError
        with pytest.raises(TypeError):
            jxs.inference.DecoupledPseudolikelihood(mask=jnp.ones((3, 3), dtype=bool))  # type: ignore[call-arg]

        # Asymmetric ApplyMask rejected on decoupled PL; mismatched shape rejected on fit
        asym_mask = jnp.array(
            [[False, True, False], [False, False, True], [False, False, False]]
        )
        with pytest.raises(ValueError, match='symmetric'):
            jxs.inference.DecoupledPseudolikelihood(constraint=ApplyMask(asym_mask))

        small_sym_mask = jnp.array([[False, True], [True, False]])
        with pytest.raises(ValueError, match='mask must have shape'):
            jxs.fit(
                X,
                jxs.inference.DecoupledPseudolikelihood(
                    constraint=ApplyMask(small_sym_mask)
                ),
            )

        custom_model = NonlinearIsing(
            jnp.zeros((3, 3)),
            jnp.zeros(3),
            PiecewiseLinearPotential(jnp.array([-1.0, 1.0]), jnp.array([0.0, 0.0])),
        )
        with pytest.raises(TypeError, match='Ising'):
            jxs.fit(
                X,
                jxs.inference.DecoupledPseudolikelihood(solver=LBFGS(max_steps=5)),
                init_model=custom_model,
            )

    def test_nan_inputs_rejected(self):
        X_nan = jnp.array(
            [[1.0, float('nan'), -1.0], [1.0, -1.0, 1.0]], dtype=jnp.float32
        )
        with pytest.raises(ValueError, match='binary spins'):
            jxs.fit(X_nan, Pseudolikelihood(solver=LBFGS(max_steps=5)))
        with pytest.raises(ValueError, match='binary spins'):
            jxs.fit(
                X_nan,
                jxs.inference.DecoupledPseudolikelihood(solver=LBFGS(max_steps=5)),
            )

    def test_adam_optax_jit_cache_reuse_and_custom_transform(self):
        """Repeated Optax.adam calls reuse XLA cache across learning rates, and custom Optax works."""
        X = self._data()
        initial = Ising.zeros(3)

        jxs.fit(
            X,
            Pseudolikelihood(solver=Optax.adam(1e-3, max_steps=2)),
            init_model=initial,
        )
        size_after_first = _pseudolikelihood_optax_scan._cached._cache_size()
        assert size_after_first >= 1

        jxs.fit(
            X,
            Pseudolikelihood(solver=Optax.adam(1e-3, max_steps=2)),
            init_model=initial,
        )
        jxs.fit(
            X,
            Pseudolikelihood(solver=Optax.adam(5e-3, max_steps=2)),
            init_model=initial,
        )
        assert _pseudolikelihood_optax_scan._cached._cache_size() == size_after_first

        res_custom = jxs.fit(
            X,
            Pseudolikelihood(solver=Optax(optax.sgd(1e-2), max_steps=2)),
            init_model=initial,
        )
        assert res_custom.n_steps == 2
        assert res_custom.history is not None
        assert jnp.all(jnp.isfinite(res_custom.history))

    def test_batched_solvers_with_status_truncation_and_patience(self):
        """Batched L-BFGS, FISTA, and Optax solvers match per-lane steps, truncate n_steps_used, and honor patience."""
        targets = jnp.array(
            [[1.0, -2.0, 0.5], [-0.5, 0.2, 1.5], [0.0, 0.0, 0.0], [0.8, -0.3, -0.4]],
            dtype=jnp.float32,
        )
        scales = jnp.array([1.0, 2.5, 0.5, 1.5], dtype=jnp.float32)
        x0 = jnp.zeros_like(targets)

        def smooth_loss(
            x: jnp.ndarray, data: tuple[jnp.ndarray, jnp.ndarray]
        ) -> jnp.ndarray:
            t, s = data
            return 0.5 * s * jnp.sum((x - t) ** 2)

        tol = 1e-5

        # 1. Batched L-BFGS with status: converges early, truncates n_steps_used, matches exact target
        p_lb, l_lb, conv_lb, n_lb = solve_lbfgs_batched_with_status(
            x0, (targets, scales), smooth_loss, max_steps=30, tol=tol
        )
        assert bool(jnp.all(conv_lb))
        assert 0 < int(n_lb) < 30
        assert l_lb.shape == (4, 30)
        assert jnp.allclose(p_lb, targets, atol=1e-5)

        # Matches sequential _lbfgs_step_core on lane 0
        opt_lb = make_lbfgs_optimizer()
        p_lane = x0[0]
        st_lane = opt_lb.init(p_lane)
        for _ in range(10):
            p_lane, st_lane, _, _, stalled = _lbfgs_step_core(
                p_lane,
                st_lane,
                lambda x: smooth_loss(x, (targets[0], scales[0])),
                opt_lb,
            )
            if bool(stalled):
                break
        assert jnp.allclose(p_lb[0], p_lane, atol=1e-5)

        # 2. Batched FISTA with status vs direct fista_step scan & exact proximal solution
        l1 = jnp.asarray(0.4, dtype=jnp.float32)

        def nonsmooth_loss(
            x: jnp.ndarray, _data: tuple[jnp.ndarray, jnp.ndarray]
        ) -> jnp.ndarray:
            return l1 * jnp.sum(jnp.abs(x))

        def prox_fn(
            x: jnp.ndarray, eta: jnp.ndarray, _data: tuple[jnp.ndarray, jnp.ndarray]
        ) -> jnp.ndarray:
            return soft_threshold(x, eta * l1)

        # tol=None matches vmapped scan of fista_step bit-for-bit
        p_fb_notol, l_fb_notol, conv_fb_notol, n_fb_notol = (
            solve_fista_batched_with_status(
                x0,
                (targets, scales),
                smooth_loss,
                nonsmooth_loss,
                prox_fn,
                max_steps=40,
                tol=None,
            )
        )
        assert int(n_fb_notol) == 40
        assert not bool(jnp.any(conv_fb_notol))

        def _fista_lane_scan(init_x, t, s):
            st0 = init_fista_state(
                init_x, lambda x: smooth_loss(x, (t, s)) + nonsmooth_loss(x, (t, s))
            )

            def _body(carry, _):
                p, st = carry
                np_, nst, loss, _, _ = fista_step(
                    p,
                    st,
                    lambda x: smooth_loss(x, (t, s)),
                    lambda x: nonsmooth_loss(x, (t, s)),
                    lambda u, eta: prox_fn(u, eta, (t, s)),
                )
                return (np_, nst), loss

            (pf, _), ls = jax.lax.scan(_body, (init_x, st0), xs=None, length=40)
            return pf, ls

        p_fv, l_fv = jax.vmap(_fista_lane_scan)(x0, targets, scales)
        assert jnp.max(jnp.abs(p_fb_notol - p_fv)) <= 1e-6
        assert jnp.allclose(l_fb_notol, l_fv, atol=1e-6)
        assert jnp.array_equal(p_fb_notol == 0.0, p_fv == 0.0)

        # fista_step with active=False leaves params and state unchanged
        st_inactive = init_fista_state(
            x0[0],
            lambda x: (
                smooth_loss(x, (targets[0], scales[0]))
                + nonsmooth_loss(x, (targets[0], scales[0]))
            ),
        )
        p_frozen, st_frozen, _, _, _ = fista_step(
            x0[0],
            st_inactive,
            lambda x: smooth_loss(x, (targets[0], scales[0])),
            lambda x: nonsmooth_loss(x, (targets[0], scales[0])),
            lambda u, eta: prox_fn(u, eta, (targets[0], scales[0])),
            active=jnp.asarray(False),
        )
        assert jnp.array_equal(p_frozen, x0[0])
        assert jnp.array_equal(st_frozen.y, st_inactive.y)

        # With tol enabled, FISTA stops early and approaches the closed-form soft-threshold optimum
        # (rel_change <= tol stops when loss is O(tol) from optimum, so ||x - x*|| is O(sqrt(tol)))
        p_fb, l_fb, conv_fb, n_fb = solve_fista_batched_with_status(
            x0,
            (targets, scales),
            smooth_loss,
            nonsmooth_loss,
            prox_fn,
            max_steps=60,
            tol=tol,
        )
        expected_prox = soft_threshold(targets, l1 / scales[:, None])
        opt_losses = jax.vmap(
            lambda x, t, s: smooth_loss(x, (t, s)) + nonsmooth_loss(x, (t, s))
        )(expected_prox, targets, scales)
        assert bool(jnp.all(conv_fb))
        assert 0 < int(n_fb) < 60
        assert l_fb.shape == (4, 60)
        assert jnp.allclose(l_fb[:, int(n_fb) - 1], opt_losses, atol=1e-4)
        assert jnp.allclose(p_fb, expected_prox, atol=5e-3)
        assert jnp.array_equal(p_fb == 0.0, expected_prox == 0.0)

        # 3. Batched Optax with status: tol=None, tol convergence, and patience counting
        adam = optax.adam(0.2)
        init_opt_states = jax.vmap(adam.init)(x0)

        _, l_opt_notol, conv_opt_notol, n_opt_notol = solve_optax_batched_with_status(
            x0,
            (targets, scales),
            smooth_loss,
            opt=adam,
            init_states=init_opt_states,
            max_steps=15,
            tol=None,
        )
        assert int(n_opt_notol) == 15
        assert not bool(jnp.any(conv_opt_notol))
        assert l_opt_notol.shape == (4, 15)

        p_opt, _, conv_opt, n_opt = solve_optax_batched_with_status(
            x0,
            (targets, scales),
            smooth_loss,
            opt=adam,
            init_states=init_opt_states,
            max_steps=200,
            tol=1e-4,
            patience=5,
        )
        assert bool(jnp.all(conv_opt))
        assert 0 < int(n_opt) < 200
        assert jnp.allclose(p_opt, targets, atol=2e-2)

        # Huge tol triggers every step; patience controls exact n_steps_used
        _, _, conv_p1, n_p1 = solve_optax_batched_with_status(
            x0,
            (targets, scales),
            smooth_loss,
            opt=adam,
            init_states=init_opt_states,
            max_steps=10,
            tol=1e3,
            patience=1,
        )
        _, _, conv_p3, n_p3 = solve_optax_batched_with_status(
            x0,
            (targets, scales),
            smooth_loss,
            opt=adam,
            init_states=init_opt_states,
            max_steps=10,
            tol=1e3,
            patience=3,
        )
        assert bool(jnp.all(conv_p1)) and int(n_p1) == 1
        assert bool(jnp.all(conv_p3)) and int(n_p3) == 3


class TestMicrobatchedPL:
    """Tests for exact microbatched gradient accumulation and int8 data handling in PL."""

    @pytest.mark.parametrize(
        ('solver', 'penalty', 'mb_size', 'parameter_atol'),
        [
            (LBFGS(max_steps=25, tol=1e-6), Penalty(l2=0.01), 137, 1e-5),
            (FISTA(max_steps=80, tol=1e-5), Penalty(l1=0.03, l2=0.01), 137, 2e-4),
            (Optax.adam(1e-2, max_steps=15), Penalty(l1=0.01, l2=0.01), 100, 1e-5),
        ],
        ids=['lbfgs-tail', 'fista-tail', 'optax-divisible'],
    )
    def test_sparse_int8_microbatch_matches_full_batch(
        self, chain_ising_data, solver, penalty, mb_size, parameter_atol
    ):
        """Check all three solvers and both divisible and partial microbatches."""
        _, X = chain_ising_data
        edges = jnp.array([[i, i + 1] for i in range(5)], dtype=jnp.int32)
        initial = SparseIsing.from_edges(6, edges)
        full = jxs.fit(
            X, Pseudolikelihood(penalty=penalty, solver=solver), init_model=initial
        )
        microbatched = jxs.fit(
            X.astype(jnp.int8),
            Pseudolikelihood(penalty=penalty, solver=solver, microbatch_size=mb_size),
            init_model=initial,
        )
        assert microbatched.converged == full.converged
        assert jnp.allclose(
            microbatched.model.weights, full.model.weights, atol=parameter_atol
        )
        assert jnp.allclose(microbatched.model.h, full.model.h, atol=parameter_atol)
        assert microbatched.history is not None and full.history is not None
        assert jnp.allclose(microbatched.history[-1], full.history[-1], atol=1e-5)

    def test_microbatch_with_conv_lattice_and_all_frozen_filter_spec(self):
        """Microbatching works on LatticeIsing and all-frozen L-BFGS."""
        X_i8 = (
            2 * jax.random.bernoulli(jax.random.PRNGKey(9), 0.5, (53, 9)) - 1
        ).astype(jnp.int8)
        conv = LatticeIsing.grid_2d(3, 3, weights=0.0, h=0.0)
        res_full = jxs.fit(
            X_i8,
            Pseudolikelihood(solver=LBFGS(max_steps=15, tol=None)),
            init_model=conv,
        )
        res_mb = jxs.fit(
            X_i8,
            Pseudolikelihood(solver=LBFGS(max_steps=15, tol=None), microbatch_size=16),
            init_model=conv,
        )
        assert jnp.allclose(res_mb.model.weights, res_full.model.weights, atol=1e-5)
        assert jnp.allclose(res_mb.model.h, res_full.model.h, atol=1e-5)

        # All-frozen filter_spec with microbatch_size
        edges = grid_lattice_edges(3, 3)
        sparse = SparseIsing.from_edges(9, edges)
        all_frozen = jax.tree_util.tree_map(lambda _: False, sparse)
        res_frozen_full = jxs.fit(
            X_i8,
            Pseudolikelihood(
                solver=LBFGS(max_steps=3, tol=None), filter_spec=all_frozen
            ),
            init_model=sparse,
        )
        res_frozen_mb = jxs.fit(
            X_i8,
            Pseudolikelihood(
                solver=LBFGS(max_steps=3, tol=None),
                filter_spec=all_frozen,
                microbatch_size=16,
            ),
            init_model=sparse,
        )
        assert res_frozen_full.history is not None and res_frozen_mb.history is not None
        assert jnp.allclose(res_frozen_mb.history, res_frozen_full.history, atol=1e-5)

    def test_microbatch_validation(self):
        """Only joint pseudolikelihood accepts microbatching."""
        for bad in (0, -4, True, 1.5):
            with pytest.raises(ValueError, match='microbatch_size'):
                Pseudolikelihood(microbatch_size=bad)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match='microbatch_size'):
            jxs.inference.DecoupledPseudolikelihood(microbatch_size=32)

    @pytest.mark.parametrize('use_warm_start', [False, True])
    def test_decoupled_chunked_matches_unchunked_with_and_without_warm_start(
        self, chain_ising_data, use_warm_start
    ):
        """Chunked decoupled PL (with remainder) matches unchunked for model=None and warm-start."""
        _, X_f32 = chain_ising_data
        X_i8 = X_f32.astype(jnp.int8)
        init = (
            Ising.random(6, coupling_scale=0.05, key=jax.random.PRNGKey(3))
            if use_warm_start
            else None
        )

        res_single = jxs.fit(
            X_i8,
            jxs.inference.DecoupledPseudolikelihood(
                penalty=Penalty(l2=0.01),
                solver=LBFGS(max_steps=30, tol=1e-5),
                chunk_size=None,
            ),
            init_model=init,
        )
        res_chunked = jxs.fit(
            X_i8,
            jxs.inference.DecoupledPseudolikelihood(
                penalty=Penalty(l2=0.01),
                solver=LBFGS(max_steps=30, tol=1e-5),
                chunk_size=4,
            ),
            init_model=init,
        )
        assert jnp.allclose(res_chunked.model.J, res_single.model.J, atol=1e-5)
        assert jnp.allclose(res_chunked.model.h, res_single.model.h, atol=1e-5)
        assert res_chunked.converged == res_single.converged

    @pytest.mark.parametrize('solver', ['lbfgs', 'fista'])
    def test_decoupled_chunk_hlo_does_not_replicate_data_matrix(self, solver):
        """Regression: batched site-regression must lower to 2D GEMMs without (B, M, N) X copies."""
        X = jnp.ones((20, 30), dtype=jnp.float32)
        y_chunk = jnp.ones((8, 20), dtype=jnp.float32)
        w0 = jnp.zeros((8, 30), dtype=jnp.float32)
        h0 = jnp.zeros((8,), dtype=jnp.float32)
        mask_chunk = jnp.arange(30)[None, :] != jnp.arange(8)[:, None]
        z = jnp.asarray(0.0, dtype=jnp.float32)
        reg = jnp.asarray(1e-2, dtype=jnp.float32)
        lowered = _solve_site_regression_chunk.lower(
            X,
            y_chunk,
            w0,
            h0,
            mask_chunk,
            None,
            reg if solver == 'fista' else z,
            z if solver == 'fista' else reg,
            z,
            z,
            z,
            max_steps=3,
            solver_kind=solver,
            use_tol=False,
            memory_size=5,
            max_linesearch_steps=5,
            init_step_size=1.0,
            opt=None,
        )
        hlo = lowered.as_text()
        assert '8x20x30' not in hlo
        assert '20x30x8' not in hlo
        assert '8x30x20' not in hlo
