"""Public normalizer results and replica-exchange uncertainty regressions."""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jax_spin as jxs
from jax_spin import estimation as est
from jax_spin import inference as inf
from jax_spin import models
from jax_spin import sampling as smp
from jax_spin.estimation._utils import _N_BOOTSTRAP


class TractableFields(models.EnergyModel):
    h: jnp.ndarray

    @property
    def n_spins(self) -> int:
        return self.h.size

    def energy(self, state: jnp.ndarray) -> jnp.ndarray:
        return -jnp.dot(self.h, state)

    def exact_log_partition(self) -> jnp.ndarray:
        return jnp.sum(jnp.logaddexp(self.h, -self.h))


def test_exact_result_uses_model_capability_above_enumeration_limit():
    model = TractableFields(jnp.linspace(-0.6, 0.6, 32))
    X = jnp.tile(jnp.array([[1], [1], [-1], [-1]], dtype=jnp.int8), (1, model.n_spins))
    exact = eqx.filter_jit(jxs.log_partition)(model)
    assert isinstance(exact, est.ExactLogZResult)
    assert exact.log_z.shape == ()
    assert jnp.allclose(exact.log_z, model.exact_log_partition())
    derivative = eqx.filter_grad(lambda m: jxs.log_partition(m).log_z)(model)
    assert jnp.allclose(derivative.h, jnp.tanh(model.h), atol=1e-6)
    assert jnp.allclose(jxs.log_prob(X, model), jxs.log_prob(X, model, log_z=exact))
    assert jnp.allclose(jxs.nll(X, model, log_z=exact), exact.log_z)
    result = jxs.fit(X, inf.ExactMLE(solver=inf.LBFGS(max_steps=30)), init_model=model)
    assert isinstance(result.model, TractableFields)
    assert jnp.max(jnp.abs(result.model.h)) < 1e-3
    assert jnp.allclose(result.final_data_loss, jxs.nll(X, result.model))


def test_normalizer_results_support_jit_and_vmap():
    base = models.Ising.zeros(2)
    keys = jax.random.split(jax.random.key(6), 3)
    ais = est.AIS(n_betas=3, n_chains=4)
    pt = smp.ParallelTempering(n_betas=3, n_samples=8, burn_in=2)
    with jax.enable_x64():
        batched_ais = jax.jit(
            jax.vmap(lambda key: jxs.log_partition(base, ais, key=key))
        )(keys)
        batched_pt = jax.jit(jax.vmap(lambda key: jxs.sample(base, pt, key=key)))(keys)
        batched_norm = jax.jit(jax.vmap(est.log_partition_from_pt))(batched_pt)

        expected = 2 * jnp.log(2.0)
        assert jnp.allclose(batched_ais.log_z, expected, atol=1e-6)
        assert batched_pt.samples.shape == (3, 8, 2)
        assert jnp.allclose(batched_norm.log_z, expected, atol=1e-6)
        assert 'batch_shape=(3,), n_chains=4' in repr(batched_ais)
        assert 'batch_shape=(3,), n_betas=3, n_samples=8, n_spins=2' in repr(batched_pt)
        assert 'batch_shape=(3,), n_betas=3' in repr(batched_norm)


def synthetic_pt(energies, betas=None, base_log_z=0.0):
    n_betas, n_samples = energies.shape
    return smp.PTResult(
        samples=jnp.ones((n_samples, 1), dtype=jnp.int8),
        final_states=jnp.ones((n_betas, 1), dtype=jnp.int8),
        swap_rates=jnp.ones(n_betas - 1),
        betas=jnp.linspace(0.0, 1.0, n_betas) if betas is None else betas,
        delta_energies=energies,
        base_log_z=jnp.asarray(base_log_z),
    )


def test_pt_log_partition_same_run_as_direct_route():
    method = smp.ParallelTempering(n_betas=8, n_samples=400, burn_in=20)
    key = jax.random.key(15)
    with jax.enable_x64():
        model = models.Ising(
            J=jnp.array([[0.0, 0.3], [0.3, 0.0]]), h=jnp.array([0.2, -0.1])
        )
        sampled = jxs.sample(model, method, key=key, return_all_replicas=True)
        result = est.log_partition_from_pt(sampled)
        convenience = jxs.log_partition(model, method, key=key)
        exact = jxs.log_partition(model).log_z
        assert sampled.samples.shape == (8, 400, 2)
        assert jnp.array_equal(result.log_z, convenience.log_z)
        assert jnp.array_equal(result.log_z_ti, convenience.log_z_ti)
        assert jnp.array_equal(result.swap_rates, convenience.swap_rates)
        assert jnp.abs(result.log_z - exact) < 0.05
        assert jnp.abs(result.log_z_ti - exact) < 0.05
    assert result.log_z_std is None and result.log_z_ti_std is None
    assert result.uncertainty_method is None and result.block_size is None


def test_pt_bootstrap_uses_shared_contiguous_indices_for_both_estimates():
    energies = jnp.array(
        [
            [-1.0, -3.0, 4.0, 2.0, 100.0],
            [1.0, 3.0, -4.0, -2.0, -100.0],
            [2.0, 1.0, -1.0, 0.0, 200.0],
        ]
    )
    pt = synthetic_pt(energies)
    key = jax.random.key(1)
    estimate = jax.jit(lambda p, k: est.log_partition_from_pt(p, block_size=2, key=k))
    with jax.enable_x64():
        direct = est.log_partition_from_pt(pt)
        result = estimate(pt, key)
        repeat = estimate(pt, key)
        block_choices = jax.vmap(
            lambda k: jax.random.randint(k, (2,), 0, 2, dtype=jnp.int32)
        )(jax.random.split(key, _N_BOOTSTRAP))
        draws = (2 * block_choices[..., None] + jnp.arange(2)).reshape(-1, 4)
        sampled = jnp.take(pt.delta_energies, draws, axis=1)
        expected_ss = (
            jax.scipy.special.logsumexp(-0.5 * sampled[:-1], axis=-1) - jnp.log(4.0)
        ).sum(axis=0)
        expected_ti = -(0.25 * sampled[0] + 0.5 * sampled[1] + 0.25 * sampled[2]).mean(
            axis=1
        )

    assert result.log_z == pytest.approx(float(direct.log_z))
    assert result.log_z_ti == pytest.approx(float(direct.log_z_ti))
    assert result.log_z_std == pytest.approx(float(expected_ss.std()), abs=1e-6)
    assert result.log_z_ti_std == pytest.approx(float(expected_ti.std()), abs=1e-6)
    assert jnp.array_equal(result.log_z_std, repeat.log_z_std)
    assert jnp.array_equal(result.log_z_ti_std, repeat.log_z_ti_std)
    assert result.block_size == 2 and result.uncertainty_method == 'block_bootstrap'
    leaves, tree = jax.tree_util.tree_flatten(result)
    assert all(isinstance(leaf, jax.Array) for leaf in leaves)
    assert jax.tree_util.tree_unflatten(tree, leaves).block_size == 2


def test_pt_bootstrap_reflects_serial_correlation():
    shared = jnp.repeat(jnp.tile(jnp.array([-1.0, 1.0]), 20), 12)
    pt_result = synthetic_pt(jnp.stack((shared, shared)))
    key = jax.random.key(3)
    with jax.enable_x64():
        iid = est.log_partition_from_pt(pt_result, block_size=1, key=key)
        blocked = est.log_partition_from_pt(pt_result, block_size=12, key=key)
        assert blocked.log_z_std > 2 * iid.log_z_std
        assert blocked.log_z_ti_std > 2 * iid.log_z_ti_std


def test_pt_bootstrap_insufficient_and_invalid_inputs():
    pt_result = synthetic_pt(jnp.full((3, 5), 2.5), base_log_z=4.0)
    key = jax.random.key(7)
    with jax.enable_x64():
        insufficient = est.log_partition_from_pt(pt_result, block_size=3, key=key)
        one = est.log_partition_from_pt(
            replace(pt_result, delta_energies=jnp.ones((3, 1)))
        )
    assert insufficient.log_z_std is None and insufficient.log_z_ti_std is None
    assert insufficient.block_size == 3 and insufficient.uncertainty_method is None
    for invalid_key in ('invalid', jax.random.split(key, 2)):
        with pytest.raises(TypeError, match='[Kk]ey'):
            est.log_partition_from_pt(pt_result, block_size=3, key=invalid_key)
    assert float(insufficient.log_z) == pytest.approx(1.5)
    assert float(insufficient.log_z_ti) == pytest.approx(1.5)
    assert jnp.isfinite(one.log_z) and jnp.isfinite(one.log_z_ti)
    assert one.log_z_std is None and one.log_z_ti_std is None
    for options in ({'key': key}, {'block_size': 3}):
        with pytest.raises(ValueError, match='both'):
            est.log_partition_from_pt(pt_result, **options)
    for bad in (False, 0, -1, 1.5):
        with pytest.raises(ValueError, match='block_size'):
            est.log_partition_from_pt(pt_result, block_size=bad, key=key)
    for values, message in (
        (jnp.zeros(3), '2D'),
        (jnp.zeros((2, 5)), 'first dimension'),
        (jnp.zeros((3, 0)), 'at least one sample'),
        (jnp.full((3, 5), jnp.nan), 'finite'),
        (jnp.ones((3, 5), dtype=bool), 'numeric dtype'),
    ):
        with pytest.raises(ValueError, match=message):
            est.log_partition_from_pt(replace(pt_result, delta_energies=values))
    with pytest.raises(ValueError, match='scalar'):
        est.log_partition_from_pt(replace(pt_result, base_log_z=jnp.zeros(2)))
    with pytest.raises(ValueError, match='finite'):
        est.log_partition_from_pt(replace(pt_result, base_log_z=jnp.asarray(jnp.inf)))


def test_pt_bootstrap_stays_finite_for_extreme_log_weights():
    energies = jnp.zeros((3, 40)).at[:, 0].set(-2000.0).at[:, 1].set(2000.0)
    with jax.enable_x64():
        result = est.log_partition_from_pt(
            synthetic_pt(energies), block_size=1, key=jax.random.key(400)
        )
        assert jnp.isfinite(result.log_z)
        assert jnp.isfinite(result.log_z_std)
        assert result.log_z_std > 0


def test_float32_pt_bootstrap_is_invariant_to_large_energy_offset():
    with jax.enable_x64(False):
        key = jax.random.key(24)
        betas = jnp.linspace(0.0, 1.0, 16) ** 2
        energies = 2000 + 0.05 * jax.random.normal(key, (16, 200))
        constant = synthetic_pt(jnp.full(energies.shape, 1e5), betas=betas)
        series = synthetic_pt(energies, betas=betas)
        with pytest.warns(UserWarning, match='float32'):
            zero = est.log_partition_from_pt(constant, block_size=5, key=key)
        with pytest.warns(UserWarning, match='float32'):
            estimate = est.log_partition_from_pt(series, block_size=5, key=key)
        assert zero.log_z_std == zero.log_z_ti_std == 0.0
    with jax.enable_x64():
        reference = est.log_partition_from_pt(series, block_size=5, key=key)
        assert estimate.log_z_std == pytest.approx(float(reference.log_z_std), rel=2e-3)
        assert estimate.log_z_ti_std == pytest.approx(
            float(reference.log_z_ti_std), rel=2e-3
        )


@pytest.mark.parametrize('chunk_size', [1, 2, 3, 4])
def test_float32_exact_statistics_at_large_couplings(chunk_size):
    with jax.enable_x64(False):
        large = models.Ising(jnp.array([[0.0, 1e7], [1e7, 0.0]]), jnp.zeros(2))
        m, second = est.moments(large, chunk_size=chunk_size)
        assert jnp.allclose(m, 0.0, atol=1e-7) and jnp.allclose(second, 1.0)
        assert est.entropy(large, chunk_size=chunk_size) == pytest.approx(
            float(jnp.log(2.0))
        )
        J = jnp.array([[0.0, 1000.0], [1000.0, 0.0]])
        p = models.Ising(J, jnp.zeros(2))
        q = models.Ising(J, jnp.array([0.1, 0.0]))
        assert est.kl_divergence(p, q, chunk_size=chunk_size) == pytest.approx(
            float(jnp.log(jnp.cosh(0.1))), abs=4e-6
        )


def test_closed_over_log_z_and_nonuniform_pt_are_jittable():
    model = models.Ising.zeros(2)
    with jax.enable_x64():
        log_z = jxs.log_partition(model)
        energies = jnp.broadcast_to(jnp.arange(4.0)[:, None], (4, 5))
        pt = synthetic_pt(energies, betas=jnp.array([0.0, 0.1, 0.7, 1.0]))
        nll = jax.jit(lambda X: jxs.nll(X, model, log_z=log_z))(jnp.ones((3, 2)))
        assert nll == pytest.approx(float(log_z.log_z))
        result = jax.jit(lambda: est.log_partition_from_pt(pt))()
        assert result.log_z == pytest.approx(-1.2)
        assert result.log_z_ti == pytest.approx(-1.7)


def test_rao_blackwell_requires_equilibrium_model():
    with pytest.raises(TypeError, match='EnergyModel'):
        est.rao_blackwell_moments(models.KineticIsing.zeros(2), jnp.ones((3, 2)))


def test_pt_precision_warning_points_to_the_caller():
    spec = smp.ParallelTempering(n_betas=2, n_samples=2, burn_in=0)
    with jax.enable_x64(False), pytest.warns(UserWarning, match='float32') as warnings:
        jxs.log_partition(models.Ising.zeros(2), spec, key=jax.random.key(2))
    assert warnings[0].filename == __file__


@pytest.mark.parametrize('chunk_size', [1, 3, 4])
def test_exact_scoring_preserves_probability_mass_at_large_energy_scale(chunk_size):
    with jax.enable_x64(False):
        model = models.Ising(jnp.array([[0.0, 1e7], [1e7, 0.0]]), jnp.zeros(2))
        X = jnp.array([[1, 1], [-1, -1]])
        expected = np.log(2.0)
        assert jnp.allclose(jxs.log_prob(X, model, chunk_size=chunk_size), -expected)
        assert jxs.log_prob(X[0], model, chunk_size=chunk_size) == pytest.approx(
            -expected
        )
        assert jxs.nll(X, model, chunk_size=chunk_size) == pytest.approx(expected)
        method = inf.ExactMLE(chunk_size=chunk_size, solver=inf.LBFGS(max_steps=0))
        assert jxs.fit(X, method, init_model=model).final_data_loss == pytest.approx(
            expected
        )


def test_overriding_independent_energy_disables_inherited_exact_capability():
    class ShiftedIndependent(models.Independent):
        def energy(self, state):
            return super().energy(state) + 2.0

        def batch_energy(self, states):
            return super().batch_energy(states) + 2.0

    model = ShiftedIndependent(jnp.zeros(2))
    assert jxs.log_partition(model).log_z == pytest.approx(2 * np.log(2.0) - 2.0)
    assert jxs.log_prob(jnp.ones(2), model) == pytest.approx(-2 * np.log(2.0))
