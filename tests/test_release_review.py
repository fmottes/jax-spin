"""Targeted regressions for numerical and public contracts from the release review."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jax_spin as jxs
from jax_spin import constraints, models, stats
from jax_spin import inference as inf
from jax_spin import sampling as smp


def test_preserve_noncontiguous_opaque_arrays_and_file_permissions(
    tmp_path, monkeypatch
):
    class OpaqueArray(eqx.Module):
        data: np.ndarray

    def fail(_mode):
        pytest.fail('save must not change the process umask')

    data = np.arange(16, dtype=np.float32).astype(jnp.bfloat16).reshape(4, 4).T
    assert not data.flags.c_contiguous
    monkeypatch.setattr('os.umask', fail)
    path = tmp_path / 'opaque.jxs'
    model = OpaqueArray(data)
    jxs.save(path, model)
    path.chmod(0o640)
    jxs.save(path, model)
    restored = jxs.load(path, like=model)
    assert restored.data.dtype == data.dtype
    np.testing.assert_array_equal(restored.data, data)
    assert path.stat().st_mode & 0o777 == 0o640


def test_decoupled_mask_construction_accepts_tracers_but_fit_requires_symmetry():
    @jax.jit
    def construct_and_extract(mask):
        return inf.DecoupledPseudolikelihood(
            constraint=constraints.ApplyMask(mask)
        ).constraint.mask

    make_mask = jax.jit(lambda mask: constraints.ApplyMask(mask))

    def make_spec(mask):
        return inf.DecoupledPseudolikelihood(
            constraint=make_mask(mask), solver=inf.LBFGS(max_steps=0)
        )

    symmetric = jnp.eye(3, dtype=bool)
    assert jnp.array_equal(construct_and_extract(symmetric), symmetric)
    data = jnp.ones((2, 3))
    fitted = jxs.fit(data, make_spec(symmetric))
    assert jnp.all(fitted.model.J == 0)
    with pytest.raises(ValueError, match='symmetric mask'):
        jxs.fit(data, make_spec(symmetric.at[0, 1].set(True)))
    with pytest.raises(TypeError, match='constraint'):
        inf.DecoupledPseudolikelihood(constraint=3)
    with pytest.raises(TypeError, match='fit_fn'):
        inf.FitAdapter(None)


def test_kinetic_zero_field_stays_random_at_low_temperature():
    with jax.enable_x64(False):
        model = models.KineticIsing.zeros(3, dtype=jnp.float16)
        state = jnp.ones((256, 3), dtype=jnp.int8)
        key = jax.random.key(9)
        steps = model.step(state, temperature=1e-8, key=key)
        assert jnp.array_equal(steps == 1, jax.random.bernoulli(key, 0.5, state.shape))
        rollouts = jxs.evolve(
            model, 1, initial_state=state, n_trajectories=256, temperature=1e-8, key=key
        )
        assert jnp.abs(rollouts[:, -1].mean()) < 0.2
        with pytest.raises(ValueError, match='inverse temperature'):
            model.step(state, temperature=1e-45, key=key)


def test_large_sample_count_and_finite_row_normalization():
    with jax.enable_x64(False):
        covariance = jnp.array([[1.0, 0.5], [0.5, 1.0]])
        assert jnp.allclose(stats.denoise_covariance(covariance, 2**31 + 1), covariance)
        value = jnp.finfo(jnp.float32).max
        model = models.KineticIsing(
            jnp.full((2, 2), value, dtype=jnp.float32), jnp.zeros(2)
        )
        assert jnp.allclose(
            jnp.linalg.norm(constraints.NormalizeRows()(model).J, axis=1), 1.0
        )


def test_closed_over_spin_encoding_and_mask_equality_are_jittable():
    bits = jnp.array([0, 1, 0], dtype=jnp.int8)
    assert jnp.array_equal(
        jax.jit(lambda: stats.binary_to_spins(bits))(), jnp.array([-1, 1, -1])
    )
    first = constraints.ApplyMask(jnp.eye(2, dtype=bool))
    second = constraints.ApplyMask(jnp.eye(2, dtype=bool))
    assert jax.jit(lambda: first == second)()


def test_constant_multichain_acf_matches_one_chain():
    chain = jnp.ones((8, 3))
    batched = jnp.stack((chain, chain))
    assert jnp.array_equal(
        smp.autocorrelation(chain, max_lag=3), smp.autocorrelation(batched, max_lag=3)
    )


@pytest.mark.parametrize('dtype', [jnp.bool_, jnp.complex64])
def test_real_input_contracts(dtype):
    with pytest.raises(TypeError, match='real numeric'):
        jxs.bits_per_spin(jnp.ones((), dtype=dtype), 2)
    with pytest.raises(ValueError, match='real numeric'):
        models.SparseCouplings.from_dense(jnp.zeros((2, 2), dtype=dtype))


def test_interpolated_projects_both_endpoint_models():
    first = models.Ising.zeros(2)
    second = models.Ising.zeros(2)
    matrix = jnp.array([[1.0, 2.0], [4.0, 1.0]])
    bridge = models.Interpolated(first, second, 0.5)
    modified = eqx.tree_at(
        lambda m: (m.model_a.J, m.model_b.J), bridge, (matrix, matrix)
    )
    expected = jnp.array([[0.0, 3.0], [3.0, 0.0]])
    for projected in (modified.project_invariants(), bridge.project_gradient(modified)):
        assert jnp.array_equal(projected.model_a.J, expected)
        assert jnp.array_equal(projected.model_b.J, expected)


def test_sampling_shape_flags_require_booleans():
    model = models.Ising.zeros(2)
    kinetic = models.KineticIsing.zeros(2)
    key = jax.random.key(0)
    for call, flag in (
        (lambda: jxs.sample(model, return_chains='yes', key=key), 'return_chains'),
        (
            lambda: jxs.sample(
                model, smp.ParallelTempering(), return_all_replicas='yes', key=key
            ),
            'return_all_replicas',
        ),
        (
            lambda: smp.advance_chain(model, return_trajectory='yes', key=key),
            'return_trajectory',
        ),
        (
            lambda: jxs.evolve(kinetic, return_trajectory='yes', key=key),
            'return_trajectory',
        ),
    ):
        with pytest.raises(TypeError, match=flag):
            call()


def test_ising_specialized_fits_respect_subclass_contracts():
    data = jnp.array([[1, 1, 1], [1, -1, 1], [-1, 1, -1]])

    class PlainIsingSubclass(models.Ising):
        pass

    class CustomEnergy(models.Ising):
        def energy(self, state):
            return super().energy(state) - 0.3 * jnp.prod(state)

        def batch_energy(self, states):
            return super().batch_energy(states) - 0.3 * jnp.prod(states, axis=-1)

    class CustomConditionals(models.Ising):
        def conditional_logits(self, state):
            return super().conditional_logits(state) * 2

    m, second = jxs.stats.moments(data)
    solver = inf.LBFGS(max_steps=0)
    exact = inf.ExactMLE(solver=solver)
    with pytest.raises(TypeError, match='pairwise Ising energy'):
        inf.fit_moments(
            exact,
            init_model=CustomEnergy.zeros(3),
            magnetizations=m,
            second_moments=second,
        )
    plain = PlainIsingSubclass.zeros(3)
    result = inf.fit_moments(
        exact, init_model=plain, magnetizations=m, second_moments=second
    )
    assert isinstance(result.model, PlainIsingSubclass)

    method = inf.DecoupledPseudolikelihood(solver=solver)
    with pytest.raises(TypeError, match='standard Ising conditionals'):
        jxs.fit(data, method, init_model=CustomConditionals.zeros(3))
    assert isinstance(jxs.fit(data, method, init_model=plain).model, PlainIsingSubclass)
