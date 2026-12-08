"""Tests for KineticIsing and KineticMLE exact conditional MLE inference."""

import time

import jax
import jax.numpy as jnp
import optax
import pytest

import jax_spin as jxs
import jax_spin.inference.kinetic as kinetic_mod
from jax_spin import sampling as smp
from jax_spin.constraints import ApplyMask, EnforceInvariants
from jax_spin.estimation import all_states
from jax_spin.inference import FISTA, LBFGS, FitResult, KineticMLE, Optax, Penalty
from jax_spin.models import (
    EnergyModel,
    Ising,
    KineticIsing,
    KineticModel,
    SpinModel,
    default_filter_spec,
)


@pytest.fixture(scope='module')
def asym_model() -> KineticIsing:
    """6-spin asymmetric kinetic Ising model with nonzero diagonal and fields."""
    J = jnp.array(
        [
            [0.45, 0.35, -0.25, 0.0, 0.15, -0.10],
            [-0.40, 0.30, 0.40, -0.20, 0.0, 0.25],
            [0.20, -0.35, -0.30, 0.45, -0.15, 0.0],
            [0.0, 0.30, -0.25, 0.50, 0.35, -0.20],
            [-0.25, 0.0, 0.30, -0.30, 0.25, 0.40],
            [0.35, -0.15, 0.0, 0.20, -0.35, -0.25],
        ],
        dtype=jnp.float32,
    )
    h = jnp.array([0.30, -0.25, 0.15, -0.35, 0.20, -0.10], dtype=jnp.float32)
    return KineticIsing(J=J, h=h)


@pytest.fixture(scope='module')
def sparse_model() -> KineticIsing:
    """6-spin sparse directed kinetic Ising model (including diagonal self-couplings)."""
    J = jnp.array(
        [
            [0.60, 0.55, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -0.60, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.50, 0.65, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, -0.55, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.55, 0.60],
            [-0.55, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=jnp.float32,
    )
    h = jnp.array([0.35, -0.40, 0.25, -0.30, 0.20, -0.15], dtype=jnp.float32)
    return KineticIsing(J=J, h=h)


@pytest.fixture(scope='module')
def asym_trajectory(asym_model: KineticIsing) -> jnp.ndarray:
    """Single trajectory of 1200 transitions (shape (1201, 6))."""
    return jxs.evolve(asym_model, 1200, return_trajectory=True, key=jax.random.key(0))


@pytest.fixture(scope='module')
def asym_batched_trajectories(asym_model: KineticIsing) -> jnp.ndarray:
    """Batched trajectories totaling 1200 transitions (shape (6, 201, 6))."""
    return jxs.evolve(
        asym_model, 200, n_trajectories=6, return_trajectory=True, key=jax.random.key(1)
    )


@pytest.fixture(scope='module')
def sparse_trajectory(sparse_model: KineticIsing) -> jnp.ndarray:
    """Single trajectory from sparse_model with 1200 transitions (shape (1201, 6))."""
    return jxs.evolve(sparse_model, 1200, return_trajectory=True, key=jax.random.key(2))


class TestKineticIsingModel:
    """Unit tests for KineticIsing."""

    def test_construction_and_serialization(
        self, asym_model: KineticIsing, tmp_path
    ) -> None:
        assert asym_model.n_spins == 6
        # Verify asymmetric J and nonzero diagonal are preserved
        assert not jnp.allclose(asym_model.J, asym_model.J.T)
        assert jnp.all(jnp.diag(asym_model.J) != 0.0)

        archive = tmp_path / 'kinetic.jxs'
        jxs.save(archive, asym_model)
        reconstructed = jxs.load(archive)
        assert isinstance(reconstructed, KineticIsing)
        assert jnp.array_equal(reconstructed.J, asym_model.J)
        assert jnp.array_equal(reconstructed.h, asym_model.h)
        assert 'KineticIsing(n_spins=6' in repr(asym_model)

    def test_exact_transition_normalization(self) -> None:
        """Sum_{s'} P(s' | s) == 1 identically over all 2^N states."""
        J = jnp.array(
            [
                [0.5, -0.7, 0.2, 0.3],
                [0.4, -0.3, 0.6, -0.1],
                [-0.2, 0.5, 0.4, -0.8],
                [0.1, -0.4, 0.3, 0.2],
            ],
            dtype=jnp.float32,
        )
        h = jnp.array([0.3, -0.5, 0.1, 0.4], dtype=jnp.float32)
        model = KineticIsing(J=J, h=h)

        states = all_states(4)  # (16, 4)
        # Evaluate all 16 x 16 transitions in one vectorized call
        src = jnp.broadcast_to(states[:, None, :], (16, 16, 4))
        dst = jnp.broadcast_to(states[None, :, :], (16, 16, 4))
        log_probs = model.log_transition_prob(src, dst)
        assert log_probs.shape == (16, 16)
        probs = jnp.exp(log_probs)
        assert jnp.allclose(jnp.sum(probs, axis=1), 1.0, atol=1e-5)

        # Single-pair log_transition_prob matches batched
        assert jnp.isclose(
            model.log_transition_prob(states[0], states[1]), log_probs[0, 1], atol=1e-6
        )

        # Exact conditional mean equals tanh(J @ s + h) for every source state
        exact_means = probs @ states
        expected_means = jnp.tanh(model.effective_fields(states))
        assert jnp.allclose(exact_means, expected_means, atol=1e-5)

    def test_effective_fields_and_logits_shapes(self, asym_model: KineticIsing) -> None:
        s_1d = jnp.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
        fields_1d = asym_model.effective_fields(s_1d)
        assert fields_1d.shape == (6,)
        assert jnp.allclose(fields_1d, asym_model.J @ s_1d + asym_model.h, atol=1e-6)
        assert jnp.allclose(
            asym_model.conditional_logits(s_1d), 2.0 * fields_1d, atol=1e-6
        )

        s_2d = jnp.stack([s_1d, -s_1d])
        fields_2d = asym_model.effective_fields(s_2d)
        assert fields_2d.shape == (2, 6)
        assert jnp.allclose(fields_2d[0], fields_1d, atol=1e-6)

    def test_nll_unified_consistency(
        self,
        asym_model: KineticIsing,
        asym_trajectory: jnp.ndarray,
        asym_batched_trajectories: jnp.ndarray,
    ) -> None:
        # KineticModel is a pure mathematical interface (rollout/NLL live on jxs.*)
        assert not hasattr(asym_model, 'sample_trajectory')
        assert not hasattr(asym_model, '_advance')
        assert not hasattr(asym_model, 'nll')
        assert not hasattr(asym_model, 'nll_transitions')

        lp_pairs = jxs.log_transition_prob(
            asym_trajectory[:-1], asym_model, next_states=asym_trajectory[1:]
        )
        lp_traj = jxs.log_transition_prob(asym_trajectory, asym_model)
        assert lp_traj.shape == (asym_trajectory.shape[0] - 1,)
        assert jnp.allclose(lp_pairs, lp_traj, atol=1e-6)

        nll_pairs = jxs.transition_nll(
            asym_trajectory[:-1], asym_model, next_states=asym_trajectory[1:]
        )
        nll_traj = jxs.transition_nll(asym_trajectory, asym_model)
        assert jnp.isclose(nll_pairs, nll_traj, atol=1e-6)
        assert jnp.isclose(nll_traj, -jnp.mean(lp_traj), atol=1e-6)
        assert float(nll_traj) > 0.0

        # Batched trajectory log_prob and NLL equal flattened pair values
        X_t = asym_batched_trajectories[:, :-1, :].reshape(-1, 6)
        X_next = asym_batched_trajectories[:, 1:, :].reshape(-1, 6)
        lp_batched = jxs.log_transition_prob(asym_batched_trajectories, asym_model)
        assert lp_batched.shape == (6, 200)
        assert jnp.allclose(
            lp_batched.reshape(-1),
            jxs.log_transition_prob(X_t, asym_model, next_states=X_next),
            atol=1e-6,
        )
        nll_batched = jxs.transition_nll(asym_batched_trajectories, asym_model)
        assert jnp.isclose(
            nll_batched,
            jxs.transition_nll(X_t, asym_model, next_states=X_next),
            atol=1e-6,
        )

    def test_evolve_trajectory_shapes_and_empirical_mean(
        self, asym_model: KineticIsing
    ) -> None:
        key = jax.random.key(42)
        s0_1d = jnp.array([1.0, -1.0, 1.0, 1.0, -1.0, -1.0])
        s0_2d = jnp.broadcast_to(s0_1d, (6, 6)).at[1].set(-s0_1d)

        # Reuse (n_steps=1200, unbatched) and (n_steps=200, B=6) scan JIT caches
        # initial_state=None, n_trajectories=1 -> (T+1, N)
        tr1 = jxs.evolve(asym_model, 1200, return_trajectory=True, key=key)
        assert tr1.shape == (1201, 6)
        assert jnp.all(jnp.abs(tr1) == 1.0)

        # initial_state=1D, n_trajectories=1 -> (T+1, N)
        tr2 = jxs.evolve(
            asym_model, 1200, initial_state=s0_1d, return_trajectory=True, key=key
        )
        assert tr2.shape == (1201, 6)
        assert jnp.array_equal(tr2[0], s0_1d)

        # initial_state=None, n_trajectories=6 -> (6, T+1, N)
        tr3 = jxs.evolve(
            asym_model, 200, n_trajectories=6, return_trajectory=True, key=key
        )
        assert tr3.shape == (6, 201, 6)

        # initial_state=1D, n_trajectories=6 -> (6, T+1, N)
        tr4 = jxs.evolve(
            asym_model,
            200,
            initial_state=s0_1d,
            n_trajectories=6,
            return_trajectory=True,
            key=key,
        )
        assert tr4.shape == (6, 201, 6)
        assert jnp.all(tr4[:, 0, :] == s0_1d)

        # initial_state=2D (B, N) -> (B, T+1, N)
        tr5 = jxs.evolve(
            asym_model, 200, initial_state=s0_2d, return_trajectory=True, key=key
        )
        assert tr5.shape == (6, 201, 6)
        assert jnp.array_equal(tr5[:, 0, :], s0_2d)

        # initial_state=2D (1, N) with n_steps=0 still returns 3D (1, 1, N)
        tr6 = jxs.evolve(
            asym_model, 0, initial_state=s0_1d[None, :], return_trajectory=True, key=key
        )
        assert tr6.shape == (1, 1, 6)

        # n_steps=0 returns length-1 trajectory
        tr0 = jxs.evolve(
            asym_model, 0, initial_state=s0_1d, return_trajectory=True, key=key
        )
        assert tr0.shape == (1, 6)
        assert jnp.array_equal(tr0[0], s0_1d)

        # Empirical one-step transition mean from fixed s0 matches tanh(J @ s0 + h)
        n_draws = 10000
        draws = asym_model.step(
            jnp.broadcast_to(s0_1d, (n_draws, 6)),
            key=jax.random.key(99),
        )
        emp_mean = jnp.mean(draws, axis=0)
        expected_mean = jnp.tanh(asym_model.effective_fields(s0_1d))
        assert jnp.allclose(emp_mean, expected_mean, atol=0.04)

    def test_model_validation_errors(self, asym_model: KineticIsing) -> None:
        with pytest.raises(ValueError, match='square'):
            KineticIsing(J=jnp.zeros((2, 3)), h=jnp.zeros(2))
        with pytest.raises(ValueError, match='positive'):
            KineticIsing(J=jnp.zeros((0, 0)), h=jnp.zeros(0))
        with pytest.raises(ValueError, match='1D'):
            KineticIsing(J=jnp.zeros((2, 2)), h=jnp.zeros((2, 1)))
        with pytest.raises(ValueError, match='incompatible'):
            KineticIsing(J=jnp.zeros((3, 3)), h=jnp.zeros(2))

        with pytest.raises(ValueError, match='n_steps'):
            jxs.evolve(asym_model, -1, return_trajectory=True, key=jax.random.key(0))
        with pytest.raises(ValueError, match='n_trajectories'):
            jxs.evolve(
                asym_model,
                5,
                n_trajectories=0,
                return_trajectory=True,
                key=jax.random.key(0),
            )
        with pytest.raises(ValueError, match='trajectories'):
            jxs.evolve(
                asym_model,
                5,
                initial_state=jnp.ones((2, 6)),
                n_trajectories=3,
                return_trajectory=True,
                key=jax.random.key(0),
            )
        with pytest.raises(ValueError, match='binary spins'):
            jxs.evolve(
                asym_model,
                5,
                initial_state=jnp.array([0.0, 5.0, 1.0, -1.0, 1.0, -1.0]),
                return_trajectory=True,
                key=jax.random.key(0),
            )
        with pytest.raises(ValueError, match='binary spins'):
            jxs.evolve(
                asym_model,
                5,
                initial_state=jnp.ones(6, dtype=jnp.bool_),
                return_trajectory=True,
                key=jax.random.key(0),
            )
        with pytest.raises(ValueError, match='binary spins'):
            jxs.evolve(
                asym_model,
                5,
                initial_state=jnp.full(6, 1j, dtype=jnp.complex64),
                return_trajectory=True,
                key=jax.random.key(0),
            )
        with pytest.raises(ValueError, match='T >= 2'):
            jxs.transition_nll(jnp.ones((1, 6)), asym_model)
        with pytest.raises(ValueError, match='binary spins'):
            jxs.transition_nll(
                jnp.zeros((4, 6)), asym_model, next_states=jnp.ones((4, 6))
            )


class TestKineticMLE:
    """Tests for KineticMLE exact conditional MLE inference."""

    def test_lbfgs_recovery_single_batched_and_pairs(
        self,
        asym_model: KineticIsing,
        asym_trajectory: jnp.ndarray,
        asym_batched_trajectories: jnp.ndarray,
    ) -> None:
        # 1. Single trajectory (T, N) with fixed steps (tol=None)
        est_fixed = KineticMLE(solver=LBFGS(max_steps=50, tol=None))
        res_single = jxs.fit(asym_trajectory, est_fixed)
        assert isinstance(res_single, FitResult)
        assert isinstance(res_single.model, KineticIsing)
        assert res_single.metric == 'penalized_transition_nll'
        assert res_single.converged is None
        assert res_single.n_steps == 50
        assert res_single.history is not None
        assert res_single.history.shape == (50,)
        assert float(res_single.history[-1]) < float(res_single.history[0])
        assert jnp.allclose(res_single.model.J, asym_model.J, atol=0.16)
        assert jnp.allclose(res_single.model.h, asym_model.h, atol=0.16)
        # Specifically verify asymmetry and nonzero diagonal are recovered
        assert jnp.allclose(
            res_single.model.J - res_single.model.J.T,
            asym_model.J - asym_model.J.T,
            atol=0.22,
        )
        assert jnp.allclose(
            jnp.diag(res_single.model.J), jnp.diag(asym_model.J), atol=0.16
        )

        # 2. Default KineticMLE() auto-selects LBFGS(tol=1e-6) and converges
        res_default = jxs.fit(asym_trajectory, KineticMLE())
        assert res_default.metric == 'penalized_transition_nll'
        assert res_default.converged is True
        assert jnp.allclose(res_default.model.J, res_single.model.J, atol=1e-4)
        assert jnp.allclose(res_default.model.h, res_single.model.h, atol=1e-4)

        # 3. Explicit (states, next_states) pairs via fit_transitions match fit(trajectory)
        res_pairs = jxs.inference.fit_transitions(
            asym_trajectory[:-1], asym_trajectory[1:], est_fixed
        )
        assert jnp.allclose(res_pairs.model.J, res_single.model.J, atol=1e-6)
        assert jnp.allclose(res_pairs.model.h, res_single.model.h, atol=1e-6)

        # 4. Batched trajectories (B, T, N) recover true model accurately (reuses default LBFGS cache)
        res_batched = jxs.fit(asym_batched_trajectories, KineticMLE())
        assert res_batched.converged is True
        assert jnp.allclose(res_batched.model.J, asym_model.J, atol=0.16)
        assert jnp.allclose(res_batched.model.h, asym_model.h, atol=0.16)

        # 5. Top-level fit(X_traj, "kinetic") dispatcher
        res_disp = jxs.fit(asym_trajectory, jxs.inference.KineticMLE())
        assert isinstance(res_disp, FitResult)
        assert isinstance(res_disp.model, KineticIsing)
        assert res_disp.metric == 'penalized_transition_nll'
        assert res_disp.converged is True
        assert jnp.allclose(res_disp.model.J, res_default.model.J, atol=1e-6)
        assert jnp.allclose(res_disp.model.h, res_default.model.h, atol=1e-6)

        # Warm-start via dispatcher works, and unused key is accepted & ignored
        res_disp_warm = jxs.fit(
            asym_trajectory, jxs.inference.KineticMLE(), init_model=asym_model
        )
        assert jnp.allclose(res_disp_warm.model.J, res_default.model.J, atol=1e-4)
        res_disp_key = jxs.fit(
            asym_trajectory, jxs.inference.KineticMLE(), key=jax.random.key(0)
        )
        assert jnp.array_equal(res_disp_key.model.J, res_default.model.J)
        assert jnp.array_equal(res_disp_key.model.h, res_default.model.h)

    def test_fista_and_optax_recovery_and_solver_agreement(
        self,
        asym_model: KineticIsing,
        asym_trajectory: jnp.ndarray,
    ) -> None:
        res_lbfgs = jxs.fit(
            asym_trajectory, KineticMLE(solver=LBFGS(max_steps=50, tol=None))
        )
        res_fista = jxs.fit(
            asym_trajectory, KineticMLE(solver=FISTA(max_steps=50, tol=None))
        )
        res_adam = jxs.fit(
            asym_trajectory, KineticMLE(solver=Optax.adam(0.08, max_steps=100))
        )
        res_sgd = jxs.fit(
            asym_trajectory,
            KineticMLE(
                solver=Optax(optax.sgd(learning_rate=0.5, momentum=0.9), max_steps=150)
            ),
        )

        # All solvers converge to the same convex optimum
        assert jnp.allclose(res_fista.model.J, res_lbfgs.model.J, atol=5e-3)
        assert jnp.allclose(res_fista.model.h, res_lbfgs.model.h, atol=5e-3)
        assert jnp.allclose(res_adam.model.J, res_lbfgs.model.J, atol=2e-2)
        assert jnp.allclose(res_adam.model.h, res_lbfgs.model.h, atol=2e-2)
        assert jnp.allclose(res_sgd.model.J, res_lbfgs.model.J, atol=2e-2)
        assert jnp.allclose(res_sgd.model.h, res_lbfgs.model.h, atol=2e-2)

        assert jnp.allclose(res_fista.model.J, asym_model.J, atol=0.16)
        assert jnp.allclose(res_adam.model.J, asym_model.J, atol=0.16)
        assert jnp.allclose(res_sgd.model.J, asym_model.J, atol=0.16)

        # L2 regularization agrees between L-BFGS and FISTA
        penalty_l2 = Penalty(l2=0.05)
        res_l2_lbfgs = jxs.fit(
            asym_trajectory,
            KineticMLE(penalty=penalty_l2, solver=LBFGS(max_steps=50, tol=None)),
        )
        res_l2_fista = jxs.fit(
            asym_trajectory,
            KineticMLE(penalty=penalty_l2, solver=FISTA(max_steps=50, tol=None)),
        )
        assert jnp.allclose(res_l2_fista.model.J, res_l2_lbfgs.model.J, atol=5e-3)
        assert jnp.allclose(res_l2_fista.model.h, res_l2_lbfgs.model.h, atol=5e-3)
        assert float(jnp.linalg.norm(res_l2_lbfgs.model.J)) < float(
            jnp.linalg.norm(res_lbfgs.model.J)
        )

    def test_fista_l1_exact_zeros_sparse_support_and_penalize_fields(
        self,
        sparse_model: KineticIsing,
        sparse_trajectory: jnp.ndarray,
    ) -> None:
        # Default solver=None auto-selects FISTA when penalty.l1 > 0
        res = jxs.fit(sparse_trajectory, KineticMLE(penalty=Penalty(l1=0.10)))
        assert res.converged is True
        J_hat = res.model.J
        true_support = sparse_model.J != 0.0

        # Exact floating-point zeros on suppressed entries
        assert int(jnp.sum(J_hat == 0.0)) > 0
        # Exact recovery of directed sparse support (including nonzero diagonal)
        assert jnp.array_equal(J_hat != 0.0, true_support)
        # Signs of recovered nonzero couplings match ground truth
        assert jnp.array_equal(
            jnp.sign(J_hat[true_support]), jnp.sign(sparse_model.J[true_support])
        )

        # Default penalize_fields=False: strong L1 zeros J while h stays -> arctanh(mean(X_next))
        res_strong = jxs.fit(
            sparse_trajectory,
            KineticMLE(
                penalty=Penalty(l1=10.0),
                solver=FISTA(max_steps=50, tol=None),
            ),
        )
        assert jnp.all(res_strong.model.J == 0.0)
        expected_h = jnp.arctanh(jnp.mean(sparse_trajectory[1:], axis=0))
        assert jnp.allclose(res_strong.model.h, expected_h, atol=2e-3)

        # penalize_fields=True with strong L1 zeros both J and h identically
        res_strong_pen_h = jxs.fit(
            sparse_trajectory,
            KineticMLE(
                penalty=Penalty(l1=10.0, penalize_fields=True),
                solver=FISTA(max_steps=50, tol=None),
            ),
        )
        assert jnp.all(res_strong_pen_h.model.J == 0.0)
        assert jnp.all(res_strong_pen_h.model.h == 0.0)

        # penalize_fields=True with L2 shrinks ||h|| for both L-BFGS and Optax (reuses LBFGS cache)
        res_l2_unpen_h = jxs.fit(
            sparse_trajectory,
            KineticMLE(
                penalty=Penalty(l2=0.5, penalize_fields=False),
                solver=LBFGS(max_steps=50, tol=None),
            ),
        )
        res_l2_pen_h = jxs.fit(
            sparse_trajectory,
            KineticMLE(
                penalty=Penalty(l2=0.5, penalize_fields=True),
                solver=LBFGS(max_steps=50, tol=None),
            ),
        )
        assert float(jnp.linalg.norm(res_l2_pen_h.model.h)) < float(
            jnp.linalg.norm(res_l2_unpen_h.model.h)
        )

        res_optax_unpen_h = jxs.fit(
            sparse_trajectory,
            KineticMLE(
                penalty=Penalty(l2=0.5, penalize_fields=False),
                solver=Optax.adam(0.08, max_steps=100),
            ),
        )
        res_optax_pen_h = jxs.fit(
            sparse_trajectory,
            KineticMLE(
                penalty=Penalty(l2=0.5, penalize_fields=True),
                solver=Optax.adam(0.08, max_steps=100),
            ),
        )
        assert float(jnp.linalg.norm(res_optax_pen_h.model.h)) < float(
            jnp.linalg.norm(res_optax_unpen_h.model.h)
        )

    def test_mask_enforces_exact_zeros(
        self,
        sparse_model: KineticIsing,
        sparse_trajectory: jnp.ndarray,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        mask = sparse_model.J != 0.0
        # Confirm directed (asymmetric) mask with nonzero diagonal
        assert not bool(jnp.array_equal(mask, mask.T))

        # Spy on solve_site_regressions to verify fast per-site dispatch for ApplyMask
        fast_path_calls = 0
        orig_solve_sites = kinetic_mod.solve_site_regressions

        def spy_solve_sites(*args, **kwargs):
            nonlocal fast_path_calls
            fast_path_calls += 1
            return orig_solve_sites(*args, **kwargs)

        monkeypatch.setattr(kinetic_mod, 'solve_site_regressions', spy_solve_sites)

        solvers = (
            LBFGS(max_steps=50, tol=None),
            FISTA(max_steps=50, tol=None),
            Optax.adam(0.08, max_steps=100),
        )
        fast_results = []
        for solver in solvers:
            est = KineticMLE(solver=solver, constraint=ApplyMask(mask))
            assert est == KineticMLE(
                solver=solver, constraint=ApplyMask(jnp.array(mask))
            )
            res = jxs.fit(sparse_trajectory, est)
            fast_results.append(res)
            assert jnp.all(res.model.J[~mask] == 0.0)
            assert jnp.allclose(res.model.J, sparse_model.J, atol=0.16)
            assert jnp.allclose(res.model.h, sparse_model.h, atol=0.16)

        assert fast_path_calls == len(solvers)

        # Compare fast decoupled ApplyMask path against joint path (triggered via filter_spec)
        joint_res = jxs.fit(
            sparse_trajectory,
            KineticMLE(
                solver=LBFGS(max_steps=50, tol=None),
                constraint=ApplyMask(mask),
                filter_spec=default_filter_spec(KineticIsing.zeros(6)),
            ),
        )
        assert fast_path_calls == len(solvers)
        assert jnp.all(joint_res.model.J[~mask] == 0.0)
        assert jnp.allclose(fast_results[0].model.J, joint_res.model.J, atol=1e-4)
        assert jnp.allclose(fast_results[0].model.h, joint_res.model.h, atol=1e-4)

    def test_chunk_size_equivalence_and_warm_start(
        self,
        asym_model: KineticIsing,
        asym_trajectory: jnp.ndarray,
    ) -> None:
        solver = FISTA(max_steps=50, tol=None)
        res_full = jxs.fit(asym_trajectory, KineticMLE(solver=solver, chunk_size=None))
        res_chunked = jxs.fit(asym_trajectory, KineticMLE(solver=solver, chunk_size=4))
        assert res_full.history is not None and res_chunked.history is not None
        assert jnp.allclose(res_chunked.model.J, res_full.model.J, atol=5e-4)
        assert jnp.allclose(res_chunked.model.h, res_full.model.h, atol=5e-4)
        assert jnp.allclose(res_chunked.history, res_full.history, atol=1e-4)

        # Warm start with max_steps=0 returns masked model unchanged
        mask = asym_model.J != 0.0
        res_zero = jxs.fit(
            asym_trajectory,
            KineticMLE(solver=LBFGS(max_steps=0, tol=None), constraint=ApplyMask(mask)),
            init_model=asym_model,
        )
        assert res_zero.n_steps == 0
        assert res_zero.history is not None
        assert res_zero.history.shape == (0,)
        assert res_zero.metric == 'penalized_transition_nll'
        assert res_zero.converged is None
        assert jnp.array_equal(res_zero.model.J, jnp.where(mask, asym_model.J, 0.0))
        assert jnp.array_equal(res_zero.model.h, asym_model.h)

        # With tol enabled and max_steps=0, converged is False
        res_zero_tol = jxs.fit(
            asym_trajectory,
            KineticMLE(solver=LBFGS(max_steps=0, tol=1e-6), constraint=ApplyMask(mask)),
            init_model=asym_model,
        )
        assert res_zero_tol.converged is False

    def test_defaults_tol_and_verbose(
        self,
        asym_model: KineticIsing,
        asym_trajectory: jnp.ndarray,
    ) -> None:
        import jax_spin.inference as inf

        assert not hasattr(inf, 'KineticInferenceResult')
        assert not hasattr(inf, 'InferenceResult')

        default_est = KineticMLE()
        assert default_est.penalty == Penalty(l1=0.0, l2=0.0, penalize_fields=False)
        assert default_est.solver is None
        assert default_est.chunk_size is None
        assert not hasattr(default_est, 'mask')
        assert default_est.constraint is None
        assert default_est.filter_spec is None
        assert default_est.verbose is False
        assert default_est.validate is True
        assert LBFGS().tol == 1e-6
        assert FISTA().tol == 1e-6
        assert Optax.adam().tol is None
        assert Optax.adam().max_steps == 1000
        assert 'max_steps=50' in repr(Optax.adam(0.01, max_steps=50))

        # tol works across all three solvers and truncates history to active steps
        solvers = (
            LBFGS(max_steps=100, tol=1e-3),
            FISTA(max_steps=500, tol=1e-3),
            Optax.adam(0.08, max_steps=200, tol=1e-3),
        )
        for idx, solver in enumerate(solvers):
            res = jxs.fit(
                asym_trajectory, KineticMLE(solver=solver, verbose=(idx == 0))
            )
            assert isinstance(res, FitResult)
            assert res.metric == 'penalized_transition_nll'
            assert res.converged is True
            assert res.history is not None
            assert res.history.shape == (res.n_steps,)
            assert res.n_steps < solver.max_steps
            assert jnp.all(jnp.isfinite(res.model.J))
            assert jnp.all(jnp.isfinite(res.model.h))
            assert jnp.allclose(res.model.J, asym_model.J, atol=0.2)

    def test_large_n_smoke(self) -> None:
        """Smoke test for N=24, T=250 verifying chunked solve is fast and accurate."""
        n_spins = 24
        k_val, k_mask, k_h, k_sim = jax.random.split(jax.random.key(123), 4)

        # Sparse directed random couplings + diagonal self-persistence
        J_raw = 0.45 * jax.random.choice(
            k_val, jnp.array([-1.0, 1.0]), shape=(n_spins, n_spins)
        )
        keep = jax.random.bernoulli(k_mask, 0.08, shape=(n_spins, n_spins))
        J_true = jnp.where(keep, J_raw, 0.0).at[jnp.diag_indices(n_spins)].set(0.45)
        h_true = 0.2 * jax.random.normal(k_h, (n_spins,))
        model_true = KineticIsing(J=J_true, h=h_true)

        traj = jxs.evolve(model_true, 250, return_trajectory=True, key=k_sim)
        assert traj.shape == (251, n_spins)

        t0 = time.perf_counter()
        res = jxs.fit(
            traj,
            KineticMLE(
                penalty=Penalty(l1=0.08, l2=0.01),
                solver=FISTA(max_steps=30, tol=None),
                chunk_size=12,
                verbose=False,
            ),
        )
        elapsed = time.perf_counter() - t0

        assert res.model.J.shape == (n_spins, n_spins)
        assert res.model.h.shape == (n_spins,)
        assert res.history is not None
        assert jnp.all(jnp.isfinite(res.model.J))
        assert jnp.all(jnp.isfinite(res.model.h))
        assert float(res.history[-1]) < float(res.history[0])
        assert int(jnp.sum(res.model.J == 0.0)) > 350
        corr = jnp.corrcoef(res.model.J.ravel(), J_true.ravel())[0, 1]
        assert float(corr) > 0.85
        assert elapsed < 15.0

    def test_validation_and_error_handling(self, asym_trajectory: jnp.ndarray) -> None:
        # penalty.l1 > 0 with LBFGS
        with pytest.raises(ValueError, match='FISTA'):
            KineticMLE(penalty=Penalty(l1=0.01), solver=LBFGS())

        # Invalid solver / penalty / verbose / validate types
        with pytest.raises(TypeError, match='solver'):
            KineticMLE(solver='lbfgs')  # type: ignore[arg-type]
        with pytest.raises(TypeError, match='penalty'):
            KineticMLE(penalty='l2')  # type: ignore[arg-type]
        with pytest.raises(TypeError, match='verbose'):
            KineticMLE(verbose=1)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match='validate'):
            KineticMLE(validate=0)  # type: ignore[arg-type]

        # Optax minibatching unsupported in KineticMLE
        with pytest.raises(ValueError, match='batch_size'):
            KineticMLE(solver=Optax.adam(0.01, batch_size=32))

        est = KineticMLE()

        # T < 2 for 2D and 3D
        with pytest.raises(ValueError, match='T >= 2'):
            jxs.fit(jnp.ones((1, 6)), est)
        with pytest.raises(ValueError, match='T >= 2'):
            jxs.fit(jnp.ones((3, 1, 6)), est)

        # Invalid ndim (1D or 4D)
        with pytest.raises(ValueError, match='2D'):
            jxs.fit(jnp.ones((6,)), est)
        with pytest.raises(ValueError, match='2D'):
            jxs.fit(jnp.ones((2, 2, 3, 6)), est)

        # Mismatched / non-2D / empty fit_transitions inputs
        with pytest.raises(ValueError, match='identical shapes'):
            jxs.inference.fit_transitions(jnp.ones((10, 6)), jnp.ones((9, 6)), est)
        with pytest.raises(ValueError, match='both be 2D'):
            jxs.inference.fit_transitions(jnp.ones((2, 10, 6)), jnp.ones((10, 6)), est)
        with pytest.raises(ValueError, match='non-empty'):
            jxs.inference.fit_transitions(jnp.ones((0, 6)), jnp.ones((0, 6)), est)

        # Non-spin data
        bad_X = asym_trajectory.astype(jnp.float32).at[0, 0].set(0.5)
        with pytest.raises(ValueError, match='binary spins'):
            jxs.fit(bad_X, est)

        # NaN / inf / negative hyperparams on Penalty & Solvers
        for bad_val in (float('nan'), float('inf'), -0.1):
            with pytest.raises(ValueError, match='learning_rate'):
                Optax.adam(learning_rate=bad_val)
            with pytest.raises(ValueError, match='l1'):
                Penalty(l1=bad_val)
            with pytest.raises(ValueError, match='l2'):
                Penalty(l2=bad_val)
        with pytest.raises(ValueError, match='max_steps'):
            LBFGS(max_steps=-1)
        with pytest.raises(ValueError, match='max_steps'):
            FISTA(max_steps=-1)
        with pytest.raises(ValueError, match='max_steps'):
            Optax.adam(max_steps=-1)
        for bad_tol in (0.0, -1e-4, float('nan'), float('inf')):
            with pytest.raises(ValueError, match='tol'):
                LBFGS(tol=bad_tol)
            with pytest.raises(ValueError, match='tol'):
                FISTA(tol=bad_tol)
            with pytest.raises(ValueError, match='tol'):
                Optax.adam(tol=bad_tol)

        # Invalid chunk_size
        with pytest.raises(ValueError, match='chunk_size'):
            KineticMLE(chunk_size=0)
        with pytest.raises(ValueError, match='chunk_size'):
            KineticMLE(chunk_size=True)

        # Removed mask= kwarg and invalid ApplyMask shape / dtype
        with pytest.raises(TypeError):
            KineticMLE(mask=jnp.ones((6, 6), dtype=bool))  # type: ignore[call-arg]
        with pytest.raises(ValueError, match='square'):
            ApplyMask(jnp.ones((4, 5), dtype=bool))
        with pytest.raises(ValueError, match='boolean dtype'):
            ApplyMask(jnp.ones((6, 6), dtype=jnp.float32))
        with pytest.raises(ValueError, match='mask must have shape'):
            jxs.fit(
                asym_trajectory,
                KineticMLE(constraint=ApplyMask(jnp.ones((4, 4), dtype=bool))),
            )

        # Invalid model type and spin count
        with pytest.raises(TypeError, match='KineticModel'):
            jxs.fit(asym_trajectory, est, init_model=Ising.zeros(6))  # type: ignore[arg-type]
        wrong_model = KineticIsing(J=jnp.zeros((4, 4)), h=jnp.zeros(4))
        with pytest.raises(ValueError, match='spins'):
            jxs.fit(asym_trajectory, est, init_model=wrong_model)


class _TanhKinetic(KineticModel):
    """Minimal custom KineticModel subclass to verify base-class protocol."""

    J: jnp.ndarray
    h: jnp.ndarray

    @property
    def n_spins(self) -> int:
        return int(self.h.shape[0])

    def conditional_logits(self, state: jnp.ndarray) -> jnp.ndarray:
        return 2.0 * (jnp.tanh(state.astype(self.J.dtype) @ self.J.T) + self.h)


class TestSpinModelHierarchyAndEvolve:
    """Tests for SpinModel / EnergyModel / KineticModel hierarchy and unified verbs."""

    def test_hierarchy_and_constraints(self, asym_model: KineticIsing) -> None:
        ising = Ising.zeros(6)
        assert isinstance(ising, SpinModel)
        assert isinstance(ising, EnergyModel)
        assert not isinstance(ising, KineticModel)

        assert isinstance(asym_model, SpinModel)
        assert isinstance(asym_model, KineticModel)
        assert not isinstance(asym_model, EnergyModel)

        # EnforceInvariants works uniformly across all SpinModels
        projected = EnforceInvariants()(asym_model)
        assert jnp.array_equal(projected.J, asym_model.J)
        assert jnp.array_equal(projected.h, asym_model.h)

    def test_evolve_kinetic_single_and_batched(self, asym_model: KineticIsing) -> None:
        key = jax.random.key(123)
        s0 = jnp.array([1, -1, 1, -1, 1, -1], dtype=jnp.int8)

        final_only = jxs.evolve(
            asym_model, 10, initial_state=s0, key=key, return_trajectory=False
        )
        traj = jxs.evolve(
            asym_model, 10, initial_state=s0, return_trajectory=True, key=key
        )
        assert final_only.shape == (6,)
        assert traj.shape == (11, 6)
        assert jnp.array_equal(traj[0], s0)
        assert jnp.array_equal(final_only, traj[-1])

        # Batched trajectories via evolve (return_trajectory=False matches True bit-for-bit)
        b_final_only = jxs.evolve(
            asym_model,
            10,
            initial_state=s0,
            n_trajectories=4,
            key=key,
            return_trajectory=False,
        )
        b_traj = jxs.evolve(
            asym_model,
            10,
            initial_state=s0,
            n_trajectories=4,
            return_trajectory=True,
            key=key,
        )
        assert b_final_only.shape == (4, 6)
        assert b_traj.shape == (4, 11, 6)
        assert jnp.array_equal(b_final_only, b_traj[:, -1, :])

        # n_steps=0 returns initial state cleanly
        assert jnp.array_equal(
            jxs.evolve(
                asym_model, 0, initial_state=s0, key=key, return_trajectory=False
            ),
            s0,
        )

        # sample() rejects KineticModel with guidance to evolve()
        with pytest.raises(TypeError, match='evolve'):
            jxs.sample(asym_model, key=key)  # type: ignore[arg-type]

        # Equilibrium-only and invalid evolve args rejected
        with pytest.raises(TypeError, match='kernel'):
            jxs.evolve(asym_model, 5, kernel='gibbs', key=key, return_trajectory=False)
        with pytest.raises(ValueError, match='clamp_spins'):
            jxs.evolve(
                asym_model, 5, clamp_spins={99: 1}, key=key, return_trajectory=False
            )
        with pytest.raises(TypeError, match='sweep_units'):
            jxs.evolve(
                asym_model, 5, sweep_units=False, key=key, return_trajectory=False
            )
        with pytest.raises(TypeError, match='sweep_units'):
            jxs.evolve(
                asym_model, 5, sweep_units='yes', key=key, return_trajectory=False
            )  # type: ignore[arg-type]
        with pytest.raises(TypeError, match='update'):
            jxs.evolve(
                asym_model, 5, update='sequential', key=key, return_trajectory=False
            )
        with pytest.raises(ValueError, match='temperature'):
            jxs.evolve(
                asym_model, 5, temperature=True, key=key, return_trajectory=False
            )  # type: ignore[arg-type]
        with pytest.raises(ValueError, match='n_trajectories'):
            smp.advance_chain(Ising.zeros(6), 5, n_trajectories=True, key=key)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match='n_steps'):
            jxs.evolve(asym_model, 2.5, return_trajectory=True, key=key)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match='temperature'):
            asym_model.step(s0, temperature=True, key=key)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match='n_spins'):
            Ising.zeros(2.5)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match='coupling_scale'):
            Ising.random(4, coupling_scale=True, key=key)  # type: ignore[arg-type]

    def test_fit_auto_dispatches_for_kinetic_model(
        self, asym_model: KineticIsing, asym_trajectory: jnp.ndarray
    ) -> None:
        init = KineticIsing.zeros(6)
        res = jxs.fit(asym_trajectory, jxs.inference.KineticMLE(), init_model=init)
        assert isinstance(res.model, KineticIsing)
        assert res.metric == 'penalized_transition_nll'
        assert float(jxs.transition_nll(asym_trajectory, res.model)) < float(
            jxs.transition_nll(asym_trajectory, init)
        )

    def test_custom_kinetic_model_subclass(self, tmp_path) -> None:
        J = jnp.array([[0.3, -0.4, 0.2], [0.5, 0.1, -0.3], [-0.2, 0.4, 0.3]])
        h = jnp.array([0.1, -0.2, 0.15])
        custom = _TanhKinetic(J=J, h=h)
        assert isinstance(custom, (SpinModel, KineticModel))

        key = jax.random.key(7)
        traj = jxs.evolve(custom, 50, return_trajectory=True, key=key)
        assert traj.shape == (51, 3)
        assert traj[-1].shape == (3,)

        val_nll = jxs.transition_nll(traj, custom)
        assert jnp.isfinite(val_nll)
        assert float(jxs.bits_per_spin(val_nll, custom)) > 0.0

        # Serialization with like= template
        archive = tmp_path / 'custom_kinetic.jxs'
        jxs.save(archive, custom)
        reloaded = jxs.load(
            archive, like=_TanhKinetic(J=jnp.zeros_like(J), h=jnp.zeros_like(h))
        )
        assert jnp.array_equal(reloaded.J, custom.J)
        assert jnp.array_equal(reloaded.h, custom.h)
