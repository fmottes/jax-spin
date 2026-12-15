"""Tests for associative-memory learning rules (Hebb, Storkey, KanterSompolinsky)."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jax_spin as jxs
from jax_spin import inference as inf
from jax_spin import models


class _IsingSubclass(models.Ising):
    pass


def _assert_closed_form_result(
    res: inf.FitResult[models.Ising], expected_type: type = models.Ising
) -> None:
    assert isinstance(res, inf.FitResult)
    assert type(res.model) is expected_type
    assert res.history is None
    assert res.metric is None
    assert res.converged is None
    assert res.final_data_loss is None
    assert res.n_steps == 0
    J = np.asarray(res.model.J)
    np.testing.assert_allclose(J, J.T, atol=1e-6, rtol=1e-5)
    assert np.all(J.diagonal() == 0.0)


def _naive_storkey(
    X: np.ndarray,
    *,
    J_init: np.ndarray | None = None,
    learning_rate: float = 1.0,
) -> np.ndarray:
    """Explicit O(P N^3) textbook Storkey (1997) reference implementation."""
    X_np = np.asarray(X, dtype=np.float64)
    _, n = X_np.shape
    J = (
        np.zeros((n, n), dtype=np.float64)
        if J_init is None
        else np.array(J_init, dtype=np.float64, copy=True)
    )
    for xi in X_np:
        J_prev = J.copy()
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                h_ij = sum(J_prev[i, k] * xi[k] for k in range(n) if k != i and k != j)
                h_ji = sum(J_prev[j, k] * xi[k] for k in range(n) if k != i and k != j)
                J[i, j] = J_prev[i, j] + (learning_rate / n) * (
                    xi[i] * xi[j] - xi[i] * h_ji - h_ij * xi[j]
                )
    np.fill_diagonal(J, 0.0)
    return 0.5 * (J + J.T)


def _hadamard(k: int) -> jnp.ndarray:
    """Construct a 2^k x 2^k Sylvester-Hadamard matrix in {-1, +1}."""
    H = jnp.array([[1]], dtype=jnp.int8)
    for _ in range(k):
        H = jnp.block([[H, H], [H, -H]])
    return H


class TestAssociativeAPIContract:
    """Shared API, export, immutability, and validation tests."""

    def test_exports_and_frozen_specs(self):
        assert jxs.Hebb is inf.Hebb
        assert jxs.Storkey is inf.Storkey
        assert jxs.KanterSompolinsky is inf.KanterSompolinsky
        assert jxs.HopfieldPseudoinverse is jxs.KanterSompolinsky
        assert inf.HopfieldPseudoinverse is inf.KanterSompolinsky
        for spec in (jxs.Hebb(), jxs.Storkey(), jxs.KanterSompolinsky()):
            assert not hasattr(spec, 'fit')
            with pytest.raises(dataclasses.FrozenInstanceError):
                spec.validate = False  # type: ignore[misc]

    @pytest.mark.parametrize(
        'method',
        [jxs.Hebb(), jxs.Storkey(), jxs.KanterSompolinsky()],
    )
    def test_deterministic_ignores_key_and_rejects_fit_moments(self, method):
        X = jnp.array([[1, -1, 1, -1], [1, 1, -1, -1]], dtype=jnp.int8)
        res_no_key = jxs.fit(X, method)
        res_with_key = jxs.fit(X, method, key=jax.random.key(0))
        _assert_closed_form_result(res_no_key)
        assert jnp.array_equal(res_no_key.model.J, res_with_key.model.J)
        assert jnp.array_equal(res_no_key.model.h, res_with_key.model.h)
        assert jnp.all(res_no_key.model.h == 0.0)

        m, s2 = jxs.stats.moments(X)
        with pytest.raises(TypeError, match='analytic'):
            inf.fit_moments(method, magnetizations=m, second_moments=s2)  # type: ignore[call-overload]

    def test_spec_argument_validation(self):
        with pytest.raises(ValueError, match='normalization'):
            jxs.Hebb(normalization='invalid')  # type: ignore[arg-type]
        for bad_lr in (
            float('nan'),
            float('inf'),
            -float('inf'),
            True,
            jnp.array(True),
            np.array(False),
        ):
            with pytest.raises(ValueError, match='learning_rate'):
                jxs.Hebb(learning_rate=bad_lr)
        with pytest.raises(TypeError, match='center'):
            jxs.Hebb(center=1)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match='validate'):
            jxs.Hebb(validate=0)  # type: ignore[arg-type]

        for bad_lr in (
            0.0,
            -0.5,
            float('nan'),
            float('inf'),
            True,
            jnp.array(True),
        ):
            with pytest.raises(ValueError, match='learning_rate'):
                jxs.Storkey(learning_rate=bad_lr)
        with pytest.raises(TypeError, match='validate'):
            jxs.Storkey(validate='yes')  # type: ignore[arg-type]

        for bad_ridge in (
            -1e-3,
            float('nan'),
            float('inf'),
            False,
            jnp.array(False),
            np.array(True),
        ):
            with pytest.raises(ValueError, match='ridge'):
                jxs.KanterSompolinsky(ridge=bad_ridge)
        with pytest.raises(TypeError, match='validate'):
            jxs.KanterSompolinsky(validate=1)  # type: ignore[arg-type]

    def test_init_model_type_and_shape_validation(self):
        X = jnp.array([[1, -1, 1], [-1, 1, -1]], dtype=jnp.int8)
        ising_3 = models.Ising.zeros(3)
        ising_4 = models.Ising.zeros(4)
        ind_3 = models.Independent.zeros(3)
        kin_3 = models.KineticIsing.zeros(3)

        with pytest.raises(TypeError, match='init_model=None'):
            jxs.fit(X, jxs.KanterSompolinsky(), init_model=ising_3)

        for method in (jxs.Hebb(), jxs.Storkey()):
            for bad_model in (ind_3, kin_3):
                with pytest.raises(TypeError, match='Ising'):
                    jxs.fit(X, method, init_model=bad_model)
            with pytest.raises(ValueError, match='spins'):
                jxs.fit(X, method, init_model=ising_4)

    @pytest.mark.parametrize(
        'method',
        [jxs.Hebb(), jxs.Storkey(), jxs.KanterSompolinsky()],
    )
    def test_data_validation_and_non_finite_guard(self, method):
        with pytest.raises(ValueError, match='2D'):
            jxs.fit(jnp.array([1, -1, 1], dtype=jnp.int8), method)
        with pytest.raises(ValueError, match='2D'):
            jxs.fit(jnp.empty((0, 3), dtype=jnp.int8), method)
        with pytest.raises(ValueError, match='binary spins'):
            jxs.fit(jnp.array([[1.0, 0.0, -1.0]]), method)

        nan_X = jnp.array([[1.0, jnp.nan, -1.0]])
        unchecked = dataclasses.replace(method, validate=False)
        with pytest.raises(ValueError, match='non-finite'):
            jxs.fit(nan_X, unchecked)

    _methods = [
        jxs.Hebb(),
        jxs.Storkey(),
        jxs.KanterSompolinsky(),
        jxs.KanterSompolinsky(ridge=0.1),
    ]

    @pytest.mark.parametrize('method', _methods)
    @pytest.mark.parametrize(
        'dtype', [jnp.int8, jnp.float16, jnp.bfloat16, jnp.float32]
    )
    def test_input_dtypes(self, method, dtype):
        X = jnp.array([[1, -1, 1, -1], [1, 1, -1, -1]], dtype=dtype)
        res = jxs.fit(X, method)
        _assert_closed_form_result(res)
        expected_dtype = (
            jnp.dtype(dtype) if dtype == jnp.float32 else jnp.asarray(0.0).dtype
        )
        assert res.model.J.dtype == expected_dtype
        assert jnp.all(jnp.isfinite(res.model.J))

    @pytest.mark.parametrize('method', _methods)
    def test_single_spin(self, method):
        X1 = jnp.array([[1], [-1]], dtype=jnp.int8)
        res1 = jxs.fit(X1, method)
        _assert_closed_form_result(res1)
        assert res1.model.J.shape == (1, 1)
        assert float(res1.model.J[0, 0]) == 0.0

    @pytest.mark.parametrize('method', _methods)
    def test_jit_and_vmap_composability(self, method):
        key = jax.random.key(99)
        X_batch = jax.random.choice(
            key, jnp.array([-1, 1], dtype=jnp.int8), shape=(3, 4, 6)
        )
        jit_J = jax.jit(lambda x: jxs.fit(x, method).model.J)(X_batch[0])
        eager_J = jxs.fit(X_batch[0], method).model.J
        assert jnp.allclose(jit_J, eager_J, atol=1e-6)

        vmap_J = jax.vmap(lambda x: jxs.fit(x, method).model.J)(X_batch)
        expected_J = jnp.stack([jxs.fit(x, method).model.J for x in X_batch])
        assert jnp.allclose(vmap_J, expected_J, atol=1e-6)


class TestHebb:
    """Tests for Hebbian, centered covariance, incremental, and anti-Hebbian rules."""

    def test_exact_formulas_and_normalizations(self):
        X = jnp.array(
            [
                [1, 1, -1, 1],
                [1, -1, -1, -1],
                [-1, 1, 1, -1],
            ],
            dtype=jnp.float32,
        )
        P, N = X.shape

        # Default: normalization='spins', learning_rate=1.0, center=False
        res_spins = jxs.fit(X, jxs.Hebb())
        _assert_closed_form_result(res_spins)
        expected_spins = (X.T @ X) / N
        expected_spins = expected_spins.at[jnp.diag_indices(N)].set(0.0)
        assert jnp.allclose(res_spins.model.J, expected_spins, atol=1e-6)

        # normalization='samples' with learning_rate
        lr = 0.75
        res_samples = jxs.fit(X, jxs.Hebb(normalization='samples', learning_rate=lr))
        expected_samples = (lr / P) * (X.T @ X)
        expected_samples = expected_samples.at[jnp.diag_indices(N)].set(0.0)
        assert jnp.allclose(res_samples.model.J, expected_samples, atol=1e-6)

        # Centered covariance Hebb
        res_centered = jxs.fit(X, jxs.Hebb(normalization='samples', center=True))
        Xc = X - jnp.mean(X, axis=0, keepdims=True)
        expected_c = (Xc.T @ Xc) / P
        expected_c = expected_c.at[jnp.diag_indices(N)].set(0.0)
        assert jnp.allclose(res_centered.model.J, expected_c, atol=1e-6)

        # Single pattern with center=True -> zero couplings
        res_one_c = jxs.fit(X[:1], jxs.Hebb(center=True))
        assert jnp.allclose(res_one_c.model.J, 0.0)

    def test_order_invariance_and_orthogonal_fixed_points(self):
        H = _hadamard(3)  # 8 x 8 orthogonal patterns
        patterns = H[:3]
        res1 = jxs.fit(patterns, jxs.Hebb())
        res2 = jxs.fit(patterns[::-1], jxs.Hebb())
        assert jnp.allclose(res1.model.J, res2.model.J, atol=1e-6)

        # Every stored orthogonal pattern is a strict fixed point: sign(J xi) == xi
        fields = patterns.astype(jnp.float32) @ res1.model.J.T
        assert jnp.array_equal(jnp.sign(fields), patterns.astype(jnp.float32))

    def test_incremental_updates_anti_hebbian_and_subclass(self):
        key = jax.random.key(7)
        X = jax.random.choice(key, jnp.array([-1, 1], dtype=jnp.int8), shape=(6, 8))
        h_init = jnp.linspace(-0.3, 0.3, 8, dtype=jnp.float32)
        base = _IsingSubclass(J=jnp.zeros((8, 8), dtype=jnp.float32), h=h_init)

        # Incremental equivalence
        full = jxs.fit(X, jxs.Hebb(), init_model=base)
        part1 = jxs.fit(X[:2], jxs.Hebb(), init_model=base)
        part2 = jxs.fit(X[2:], jxs.Hebb(), init_model=part1.model)
        _assert_closed_form_result(part2, expected_type=_IsingSubclass)
        assert jnp.allclose(full.model.J, part2.model.J, atol=1e-6)
        assert jnp.array_equal(part2.model.h, h_init)
        # Original init_model untouched
        assert jnp.all(base.J == 0.0)

        # Anti-Hebbian unlearning exactly cancels a stored batch
        unlearned = jxs.fit(X[2:], jxs.Hebb(learning_rate=-1.0), init_model=part2.model)
        assert jnp.allclose(unlearned.model.J, part1.model.J, atol=1e-6)

        # Zero learning rate is a no-op
        noop = jxs.fit(X, jxs.Hebb(learning_rate=0.0), init_model=part1.model)
        assert jnp.allclose(noop.model.J, part1.model.J, atol=1e-6)

    def test_init_model_preserves_float16_dtype(self):
        X = jnp.array([[1, -1, 1, -1], [1, 1, -1, -1]], dtype=jnp.int8)
        init = models.Ising.zeros(4, dtype=jnp.float16)
        res = jxs.fit(X, jxs.Hebb(), init_model=init)
        assert res.model.J.dtype == jnp.float16
        assert jnp.all(jnp.isfinite(res.model.J))


class TestStorkey:
    """Tests for Storkey (1997) local sequential learning rule."""

    @pytest.mark.parametrize('learning_rate', [1.0, 0.5])
    def test_matches_textbook_reference(self, learning_rate):
        key = jax.random.key(11)
        X = jax.random.choice(key, jnp.array([-1, 1], dtype=jnp.int8), shape=(5, 7))
        res = jxs.fit(X, jxs.Storkey(learning_rate=learning_rate))
        _assert_closed_form_result(res)
        expected = _naive_storkey(np.asarray(X), learning_rate=learning_rate)
        assert jnp.allclose(
            res.model.J, jnp.asarray(expected, dtype=res.model.J.dtype), atol=1e-5
        )

    def test_single_pattern_matches_hebb(self):
        X1 = jnp.array([[1, -1, 1, 1, -1, -1]], dtype=jnp.int8)
        res_s = jxs.fit(X1, jxs.Storkey(learning_rate=0.8))
        res_h = jxs.fit(X1, jxs.Hebb(normalization='spins', learning_rate=0.8))
        assert jnp.allclose(res_s.model.J, res_h.model.J, atol=1e-6)

        # Single pattern presented twice weakens to (4 / N) * J^(1)
        X_dup = jnp.repeat(X1, 2, axis=0)
        J_twice = jxs.fit(X_dup, jxs.Storkey(learning_rate=1.0)).model.J
        J_once = jxs.fit(X1, jxs.Storkey(learning_rate=1.0)).model.J
        assert jnp.allclose(J_twice, (4.0 / X1.shape[1]) * J_once, atol=1e-6)

    def test_incremental_chunking_subclass_and_order_dependence(self):
        key = jax.random.key(23)
        X = jax.random.choice(key, jnp.array([-1, 1], dtype=jnp.int8), shape=(6, 8))
        h_init = jnp.linspace(-0.2, 0.2, 8, dtype=jnp.float32)
        base = _IsingSubclass(J=jnp.zeros((8, 8), dtype=jnp.float32), h=h_init)

        full = jxs.fit(X, jxs.Storkey(), init_model=base)
        part1 = jxs.fit(X[:3], jxs.Storkey(), init_model=base)
        part2 = jxs.fit(X[3:], jxs.Storkey(), init_model=part1.model)
        _assert_closed_form_result(part2, expected_type=_IsingSubclass)
        assert jnp.allclose(full.model.J, part2.model.J, atol=1e-5)
        assert jnp.array_equal(part2.model.h, h_init)
        assert jnp.all(base.J == 0.0)

        # Also check naive reference starting from non-zero J_init
        expected_part2 = _naive_storkey(
            np.asarray(X[3:]), J_init=np.asarray(part1.model.J)
        )
        assert jnp.allclose(
            part2.model.J,
            jnp.asarray(expected_part2, dtype=part2.model.J.dtype),
            atol=1e-5,
        )

        # Permuting patterns produces a distinct coupling matrix
        reversed_fit = jxs.fit(X[::-1], jxs.Storkey())
        assert not jnp.allclose(full.model.J, reversed_fit.model.J, atol=1e-3)

    def test_higher_capacity_than_hebb_and_palimpsest_recency(self):
        # At load alpha = 10 / 40 = 0.25 (well above Hebb's ~0.138), Storkey
        # stabilizes strictly more patterns than Hebb.
        key = jax.random.key(101)
        X = jax.random.choice(key, jnp.array([-1, 1], dtype=jnp.int8), shape=(10, 40))
        Xf = X.astype(jnp.float32)

        J_hebb = jxs.fit(X, jxs.Hebb()).model.J
        J_storkey = jxs.fit(X, jxs.Storkey()).model.J

        stable_hebb = int(jnp.sum(jnp.all(jnp.sign(Xf @ J_hebb.T) == Xf, axis=1)))
        stable_storkey = int(jnp.sum(jnp.all(jnp.sign(Xf @ J_storkey.T) == Xf, axis=1)))
        assert stable_storkey == 10
        assert stable_storkey > stable_hebb

        # Palimpsest check: under overload (P = 30, N = 24), the most recent
        # pattern has stronger alignment (margin) than the oldest pattern.
        X_over = jax.random.choice(
            jax.random.key(202), jnp.array([-1, 1], dtype=jnp.int8), shape=(30, 24)
        )
        Xf_over = X_over.astype(jnp.float32)
        J_over = jxs.fit(X_over, jxs.Storkey()).model.J
        oldest_margin = float(jnp.mean(Xf_over[0] * (J_over @ Xf_over[0])))
        newest_margin = float(jnp.mean(Xf_over[-1] * (J_over @ Xf_over[-1])))
        assert newest_margin > oldest_margin

    def test_diluted_patterns_match_textbook_reference_when_unvalidated(self):
        X_diluted = jnp.array(
            [
                [1, 0, -1, 1, 0, -1],
                [0, 1, 1, 0, -1, 1],
                [-1, 1, 0, 1, 1, 0],
                [1, -1, 1, 0, 0, -1],
            ],
            dtype=jnp.int8,
        )
        res = jxs.fit(X_diluted, jxs.Storkey(learning_rate=0.75, validate=False))
        _assert_closed_form_result(res)
        expected = _naive_storkey(np.asarray(X_diluted), learning_rate=0.75)
        assert jnp.allclose(
            res.model.J, jnp.asarray(expected, dtype=res.model.J.dtype), atol=1e-6
        )


class TestKanterSompolinsky:
    """Tests for Kanter-Sompolinsky / Hopfield pseudoinverse rule."""

    def test_exact_projection_and_correlated_fixed_points(self):
        # Strongly correlated (biased) linearly independent patterns where Hebb fails
        key = jax.random.key(303)
        N, P = 24, 8
        u = jax.random.uniform(key, shape=(P, N))
        X = jnp.where(u < 0.8, 1, -1).astype(jnp.int8)
        Xf = X.astype(jnp.float32)

        res = jxs.fit(X, jxs.KanterSompolinsky())
        _assert_closed_form_result(res)

        # Alias produces the identical result
        res_alias = jxs.fit(X, jxs.HopfieldPseudoinverse())
        assert jnp.array_equal(res.model.J, res_alias.model.J)

        # Exact match to X^T (X X^T)^{-1} X with zero diagonal
        gram = Xf @ Xf.T
        P_exact = Xf.T @ jnp.linalg.solve(gram, Xf)
        J_exact = P_exact.at[jnp.diag_indices(N)].set(0.0)
        assert jnp.allclose(res.model.J, J_exact, atol=1e-5)

        # Every correlated pattern is an exact fixed point under KanterSompolinsky
        proj_fields = Xf @ res.model.J.T
        assert bool(jnp.all(jnp.sign(proj_fields) == Xf))

        # Whereas raw Hebb fails on strongly biased patterns
        J_hebb = jxs.fit(X, jxs.Hebb()).model.J
        hebb_stable = int(jnp.sum(jnp.all(jnp.sign(Xf @ J_hebb.T) == Xf, axis=1)))
        assert hebb_stable < P

    def test_ridge_matches_closed_form_for_both_p_le_n_and_p_gt_n(self):
        ridge = 0.25
        for shape in ((5, 10), (14, 6)):
            key = jax.random.key(shape[0] * 10 + shape[1])
            X = jax.random.choice(key, jnp.array([-1, 1], dtype=jnp.int8), shape=shape)
            P, N = shape
            Xf = X.astype(jnp.float32)
            A = Xf / jnp.sqrt(float(N))
            P_ref = A.T @ jnp.linalg.solve(A @ A.T + ridge * jnp.eye(P), A)
            J_ref = P_ref.at[jnp.diag_indices(N)].set(0.0)

            res = jxs.fit(X, jxs.KanterSompolinsky(ridge=ridge))
            _assert_closed_form_result(res)
            assert jnp.allclose(res.model.J, J_ref, atol=1e-5)

    def test_duplicate_patterns_full_rank_and_hebb_limit(self):
        H = _hadamard(3)  # 8 x 8 full-rank orthogonal matrix
        patterns = H[:3]
        duplicated = jnp.concatenate([patterns, patterns[:2]], axis=0)

        # Exact Moore-Penrose projection ignores duplicate rows
        res_unique = jxs.fit(patterns, jxs.KanterSompolinsky(ridge=0.0))
        res_dup = jxs.fit(duplicated, jxs.KanterSompolinsky(ridge=0.0))
        assert jnp.allclose(res_unique.model.J, res_dup.model.J, atol=1e-5)

        # Order invariance
        res_rev = jxs.fit(patterns[::-1], jxs.KanterSompolinsky(ridge=0.0))
        assert jnp.allclose(res_unique.model.J, res_rev.model.J, atol=1e-5)

        # Large ridge asymptotics: ridge * J_ks -> J_hebb
        X = jax.random.choice(
            jax.random.key(404), jnp.array([-1, 1], dtype=jnp.int8), shape=(4, 10)
        )
        large_ridge = 1e4
        J_ks = jxs.fit(X, jxs.KanterSompolinsky(ridge=large_ridge)).model.J
        J_hebb = jxs.fit(X, jxs.Hebb(normalization='spins')).model.J
        assert jnp.allclose(large_ridge * J_ks, J_hebb, rtol=1e-2, atol=1e-4)

    def test_full_column_rank_leaves_exact_zero_temperature_ties(self):
        # A non-orthogonal full-rank bank exposes SVD reconstruction roundoff.
        X = jnp.array([[1, 1, 1], [1, -1, 1], [1, 1, -1]], dtype=jnp.int8)
        model = jxs.fit(X, jxs.KanterSompolinsky()).model
        assert jnp.array_equal(model.J, jnp.zeros_like(model.J))
        assert jnp.array_equal(model.conditional_logits(X[0]), jnp.zeros(3))
        assert jnp.any(jxs.fit(X, jxs.KanterSompolinsky(ridge=0.25)).model.J != 0.0)

    def test_ridge_does_not_amplify_duplicate_pattern_roundoff(self):
        X = jnp.ones((256, 256), dtype=jnp.float32)
        ridge = 1e-8
        model = jxs.fit(X, jxs.KanterSompolinsky(ridge=ridge)).model
        expected = (1.0 - jnp.eye(256, dtype=X.dtype)) / (256 + ridge)
        assert jnp.allclose(model.J, expected, atol=1e-6)

    def test_rank_deficient_projection_leaves_decoupled_spin_at_exact_tie(self):
        X = jnp.array([[1, 1, 1], [-1, 1, 1]], dtype=jnp.int8)
        model = jxs.fit(X, jxs.KanterSompolinsky()).model
        assert jnp.array_equal(model.J[0], jnp.zeros(3))
        assert jnp.allclose(model.conditional_logits(X[0]), jnp.array([0.0, 1.0, 1.0]))


def test_end_to_end_cued_retrieval_with_gibbs():
    """Stored associative-memory Ising models work seamlessly with Gibbs retrieval."""
    k_pat, k_samp = jax.random.split(jax.random.key(55))
    patterns = jax.random.choice(
        k_pat, jnp.array([-1, 1], dtype=jnp.int8), shape=(3, 16)
    )
    model = jxs.fit(patterns, jxs.Storkey()).model

    # Corrupt 3 unclamped spins of pattern 0 while clamping the first 4 spins as a cue
    target = patterns[0]
    corrupted = target.at[jnp.array([5, 9, 13])].multiply(-1)
    cue = {i: int(target[i]) for i in range(4)}
    samples = jxs.sample(
        model,
        jxs.Gibbs(n_samples=32, burn_in=40, thinning=1, temperature=0.05),
        initial_state=corrupted,
        clamp_spins=cue,
        key=k_samp,
    )
    mean_overlap = float(
        jnp.mean(samples.astype(jnp.float32) @ target.astype(jnp.float32)) / 16.0
    )
    assert mean_overlap > 0.95
