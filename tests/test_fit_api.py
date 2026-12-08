"""Regression tests for the data-first fitting and result contracts."""

import dataclasses

import jax
import jax.numpy as jnp
import optax
import pytest

import jax_spin as jxs
from jax_spin import inference as inf
from jax_spin import models
from jax_spin import sampling as smp


@pytest.fixture
def data():
    return jnp.array(
        [
            [1, 1, 1],
            [1, 1, -1],
            [1, -1, 1],
            [-1, 1, 1],
            [-1, -1, -1],
            [1, 1, 1],
            [1, -1, -1],
            [-1, 1, -1],
            [1, 1, 1],
        ],
        dtype=jnp.int8,
    )


def test_data_first_dispatch_and_adapter(data):
    model = models.Ising.zeros(3)
    method = inf.Pseudolikelihood(solver=inf.LBFGS(max_steps=0))
    assert inf.fit is jxs.fit
    assert not hasattr(method, 'fit')
    assert not hasattr(inf.ExactMLE(), 'fit_moments')
    assert not hasattr(inf.KineticMLE(), 'fit_transitions')
    with pytest.raises(dataclasses.FrozenInstanceError):
        method.verbose = True

    # Method must be passed explicitly
    with pytest.raises(TypeError, match='method'):
        jxs.fit(data)  # type: ignore[call-overload]
    with pytest.raises(TypeError, match='method'):
        jxs.fit(data, init_model=model)  # type: ignore[call-overload]

    explicit_res = jxs.fit(data, inf.Pseudolikelihood())
    warm_res = jxs.fit(data, inf.Pseudolikelihood(), init_model=model)
    assert jnp.allclose(warm_res.model.J, explicit_res.model.J)
    assert jnp.allclose(warm_res.model.h, explicit_res.model.h)

    key = jax.random.key(17)

    def custom(rows, *, init_model, key):
        assert rows is data
        assert key is expected_key
        return inf.FitResult(model=init_model)

    adapter = inf.FitAdapter(custom)
    expected_key = None
    assert jxs.fit(data, adapter, init_model=model).model is model
    expected_key = key
    assert jxs.fit(data, adapter, init_model=model, key=key).model is model

    # Deterministic methods accept and ignore unused key
    for det_method in (
        inf.MeanField(),
        inf.IndependentMLE(),
        inf.ExactMLE(solver=inf.LBFGS(max_steps=2)),
        inf.DecoupledPseudolikelihood(solver=inf.LBFGS(max_steps=2)),
        inf.KineticMLE(solver=inf.LBFGS(max_steps=2)),
    ):
        no_key = jxs.fit(data, det_method)
        with_key = jxs.fit(data, det_method, key=key)
        assert jnp.array_equal(no_key.model.h, with_key.model.h)

    # Default method for fit_transitions is KineticMLE()
    kin_default = inf.fit_transitions(data[:-1], data[1:])
    kin_explicit = inf.fit_transitions(data[:-1], data[1:], inf.KineticMLE())
    assert jnp.allclose(kin_default.model.J, kin_explicit.model.J)
    assert jnp.allclose(kin_default.model.h, kin_explicit.model.h)

    with pytest.raises(ValueError, match='key'):
        jxs.fit(data, inf.MLE(), init_model=model)
    with pytest.raises(ValueError, match='key'):
        jxs.fit(data, inf.NCE(), init_model=model)
    for invalid in (inf.MeanField, 'mean_field', object()):
        with pytest.raises(TypeError, match='instance'):
            jxs.fit(data, invalid)
    with pytest.raises(TypeError, match='init_model=None'):
        jxs.fit(data, inf.MeanField(), init_model=model)
    with pytest.raises(TypeError, match='KineticModel'):
        jxs.fit(data, inf.KineticMLE(), init_model=model)
    with pytest.raises(TypeError, match='EnergyModel'):
        jxs.fit(data, method, init_model=models.KineticIsing.zeros(3))
    with pytest.raises(TypeError, match='Ising'):
        jxs.fit(
            data,
            inf.DecoupledPseudolikelihood(),
            init_model=models.Independent.zeros(3),
        )


@pytest.mark.parametrize(
    'method',
    [
        inf.MeanField(),
        inf.IndependentPair(),
        inf.ExactMLE(solver=inf.LBFGS(max_steps=8)),
    ],
)
def test_moment_forms_and_raw_data_agree(data, method):
    m, second = jxs.stats.moments(data)
    assert jnp.all(m != 0)
    covariance = second - jnp.outer(m, m)
    raw = jxs.fit(data, method)
    from_cov = inf.fit_moments(method, magnetizations=m, covariance=covariance)
    from_second = inf.fit_moments(method, magnetizations=m, second_moments=second)
    for other in (from_cov, from_second):
        assert jnp.allclose(raw.model.h, other.model.h, atol=2e-5)
        assert jnp.allclose(raw.model.J, other.model.J, atol=2e-5)


def test_moment_diagonals_and_intentional_preprocessing(data):
    m, second = jxs.stats.moments(data)
    covariance = second - jnp.outer(m, m)
    method = inf.MeanField()
    preprocessed = covariance + 0.05 * jnp.eye(m.size)
    with pytest.raises(ValueError, match='covariance diagonal'):
        inf.fit_moments(method, magnetizations=m, covariance=preprocessed)
    with pytest.raises(ValueError, match='second_moments diagonal'):
        inf.fit_moments(method, magnetizations=m, second_moments=covariance)
    with pytest.raises(ValueError, match='exactly one'):
        inf.fit_moments(method, magnetizations=m)
    with pytest.raises(ValueError, match='exactly one'):
        inf.fit_moments(
            method, magnetizations=m, covariance=covariance, second_moments=second
        )
    assert jnp.all(
        jnp.isfinite(
            inf.fit_moments(
                inf.MeanField(validate=False), magnetizations=m, covariance=preprocessed
            ).model.J
        )
    )
    result = inf.fit_moments(
        method,
        magnetizations=jnp.zeros(2, dtype=jnp.int8),
        covariance=jnp.eye(2, dtype=jnp.int8),
    )
    assert jnp.issubdtype(result.model.J.dtype, jnp.floating)
    low_precision = inf.fit_moments(
        method,
        magnetizations=m.astype(jnp.float16),
        covariance=covariance.astype(jnp.float16),
    )
    assert jnp.all(jnp.isfinite(low_precision.model.h))


@pytest.mark.parametrize(
    'method_cls', [inf.Pseudolikelihood, inf.DecoupledPseudolikelihood]
)
def test_final_pl_is_measured_on_the_returned_model(data, method_cls):
    method = method_cls(
        solver=inf.LBFGS(max_steps=20),
        penalty=inf.Penalty(l2=0.7, penalize_fields=True),
    )
    init = models.Ising.zeros(3)
    result = jxs.fit(data, method, init_model=init)
    logits = jax.vmap(result.model.conditional_logits)(data)
    expected = jax.nn.softplus(-data * logits).sum(axis=1).mean()
    assert result.final_data_loss == pytest.approx(float(expected))
    assert result.history[-1] > result.final_data_loss + 1e-3
    assert jnp.all(init.J == 0)
    assert jnp.all(init.h == 0)


def test_decoupled_trace_describes_site_regressions_before_symmetrization():
    states = jxs.estimation.all_states(4)
    counts = jnp.array([9, 1, 2, 15, 4, 8, 3, 26, 2, 12, 1, 7, 11, 1, 2, 32])
    data = jnp.repeat(states, counts, axis=0)
    result = jxs.fit(
        data, inf.DecoupledPseudolikelihood(solver=inf.LBFGS(max_steps=50))
    )
    assert result.metric == 'penalized_site_nlpl'
    logits = jax.vmap(result.model.conditional_logits)(data)
    expected = jax.nn.softplus(-data * logits).sum(axis=1).mean()
    assert result.final_data_loss == pytest.approx(float(expected))
    assert result.history[-1] < result.final_data_loss - 1e-5


def test_final_loss_when_zero_steps_or_early_stop(data):
    model = models.Ising.zeros(3)
    method = inf.ExactMLE(solver=inf.LBFGS(max_steps=0))
    result = jxs.fit(data, method, init_model=model)
    assert result.n_steps == 0
    assert result.final_data_loss == pytest.approx(float(jxs.nll(data, model)))
    method = inf.Pseudolikelihood(
        solver=inf.Optax.adam(max_steps=20, tol=100.0, patience=2)
    )
    result = jxs.fit(data, method, init_model=model)
    assert result.converged
    assert 0 < result.n_steps < 20
    logits = jax.vmap(result.model.conditional_logits)(data)
    assert result.final_data_loss == pytest.approx(
        float(jax.nn.softplus(-data * logits).sum(axis=1).mean())
    )


@pytest.mark.parametrize(
    'solver',
    [inf.LBFGS(max_steps=3), inf.FISTA(max_steps=3), inf.Optax.adam(max_steps=3)],
)
def test_projected_initial_frozen_leaves_are_preserved(data, solver):
    import equinox as eqx

    model = models.Ising(J=jnp.zeros((3, 3)), h=jnp.ones(3))
    filters = eqx.tree_at(lambda m: m.h, jxs.models.default_filter_spec(model), False)

    def coupled_projection(model):
        return eqx.tree_at(
            lambda m: m.h, model, jnp.full_like(model.h, jnp.sum(model.J))
        )

    result = jxs.fit(
        data,
        inf.Pseudolikelihood(
            solver=solver, filter_spec=filters, constraint=coupled_projection
        ),
        init_model=model,
    )
    assert jnp.all(result.model.h == 0)
    assert jnp.any(result.model.J != 0)


def test_array_bearing_specifications_compare_by_value():
    from jax_spin import constraints
    from jax_spin import estimation as est
    from jax_spin import sampling as smp

    mask = jnp.eye(2, dtype=bool)
    for cls in (
        inf.Pseudolikelihood,
        inf.KineticMLE,
        inf.ExactMLE,
        inf.DecoupledPseudolikelihood,
    ):
        left = cls(constraint=constraints.ApplyMask(mask))
        equal = cls(constraint=constraints.ApplyMask(mask.copy()))
        different = cls(constraint=constraints.ApplyMask(~mask))
        assert left == equal and left != different
        with pytest.raises(TypeError, match='unhashable'):
            hash(left)
    for cls in (est.AIS, smp.ParallelTempering):
        left = cls(betas=jnp.array([0.0, 0.5, 1.0]))
        equal = cls(betas=jnp.array([0.0, 0.5, 1.0]))
        assert left == equal
        with pytest.raises(TypeError, match='unhashable'):
            hash(left)


def test_mle_data_loss_when_a_model_supplies_an_exact_normalizer(data):
    method = inf.MLE(solver=inf.Optax.adam(max_steps=0))
    key = jax.random.key(0)
    independent = models.Independent(jnp.array([0.25, 0.0, -0.25]))
    exact = jxs.fit(data, method, init_model=independent, key=key)
    assert jnp.allclose(exact.final_data_loss, jxs.nll(data, exact.model))
    unavailable = jxs.fit(data, method, init_model=models.Ising.zeros(3), key=key)
    assert unavailable.final_data_loss is None


@pytest.mark.parametrize('validate', [True, False])
def test_kinetic_trajectory_rejects_tuple_of_transition_pairs(data, validate):
    model = models.KineticIsing.zeros(3)
    pairs = data[:-1], data[1:]
    for score in (jxs.log_transition_prob, jxs.transition_nll):
        with pytest.raises(TypeError, match='trajectory.*array.*tuple'):
            score(pairs, model, validate=validate)
    with pytest.raises(TypeError, match='trajectory.*array.*tuple'):
        jxs.fit(pairs, inf.KineticMLE(validate=validate), init_model=model)


def test_fit_moments_accepts_float32_covariance_accumulation():
    with jax.enable_x64(False):
        bias = jnp.linspace(0.1, 0.8, 20)
        X = (
            2
            * jax.random.bernoulli(jax.random.key(0), bias, (1000, 20)).astype(jnp.int8)
            - 1
        )
        m = jxs.stats.magnetizations(X)
        C = jxs.stats.covariance(X)
        method = inf.MeanField()
        raw = jxs.fit(X, method)
        fitted = inf.fit_moments(method, magnetizations=m, covariance=C)
        assert jnp.allclose(fitted.model.J, raw.model.J)
        denoised = jxs.stats.denoise_covariance(C, n_samples=X.shape[0])
        fitted = inf.fit_moments(method, magnetizations=m, covariance=denoised)
        assert jnp.all(jnp.isfinite(fitted.model.J))


@pytest.mark.parametrize('dtype', [jnp.float16, jnp.bfloat16])
def test_uninitialized_analytic_and_kinetic_fits_promote_low_precision_data(
    data, dtype
):
    with jax.enable_x64(False):
        for method in (inf.MeanField(), inf.KineticMLE(solver=inf.LBFGS(max_steps=1))):
            reference = jxs.fit(data, method)
            fitted = jxs.fit(data.astype(dtype), method)
            assert fitted.model.J.dtype == jnp.float32
            assert jnp.array_equal(fitted.model.J, reference.model.J)


@pytest.mark.parametrize('dtype', [jnp.float16, jnp.bfloat16])
def test_adam_uses_finite_moments_for_low_precision_parameters(dtype):
    params = jnp.array([1.0, 0.0], dtype=dtype)
    grad = jnp.array([0.125, 0.0], dtype=dtype)
    opt, state = inf.Optax.adam(0.125).init_state(params)
    update, _ = jax.jit(opt.update)(grad, state, params)
    assert update.dtype == dtype
    assert jnp.allclose(update.astype(jnp.float32), jnp.array([-0.125, 0.0]), atol=1e-3)


def test_replacing_adam_configuration_preserves_learning_rate():
    original = inf.Optax.adam(0.037, max_steps=2)
    replaced = dataclasses.replace(original, max_steps=3)

    assert replaced == inf.Optax.adam(0.037, max_steps=3)
    assert replaced.optimizer is original.optimizer
    _, state = replaced.init_state(jnp.ones(1))
    assert float(state.hyperparams['learning_rate']) == pytest.approx(0.037)

    sgd = optax.inject_hyperparams(optax.sgd)(learning_rate=0.5)
    swapped = dataclasses.replace(original, optimizer=sgd)
    assert swapped == inf.Optax(sgd, max_steps=2)
    assert not repr(swapped).startswith('Optax.adam(')
    _, sgd_state = swapped.init_state(jnp.ones(1))
    assert float(sgd_state.hyperparams['learning_rate']) == pytest.approx(0.5)


def test_optax_requires_learning_rate_for_cached_adam():
    adam = inf.Optax.adam()
    with pytest.raises(ValueError, match='Optax.adam'):
        inf.Optax(adam.optimizer, max_steps=5)


@pytest.mark.parametrize(
    ('solver', 'microbatch_size'),
    [
        (inf.Optax.adam(max_steps=2, tol=1e-6), None),
        (inf.Optax.adam(max_steps=2, tol=1e-6), 66_000),
        (inf.LBFGS(max_steps=0), None),
    ],
    ids=['full-batch', 'microbatched', 'zero-steps'],
)
def test_joint_loss_reductions_accumulate_in_float32(solver, microbatch_size):
    X = jnp.ones((70_000, 4), dtype=jnp.int8)
    initial = models.Ising.zeros(4, dtype=jnp.float16)
    result = jxs.fit(
        X,
        inf.Pseudolikelihood(solver=solver, microbatch_size=microbatch_size),
        init_model=initial,
    )

    initial_loss = 4 * float(jnp.log(2.0))
    assert result.model.J.dtype == result.model.h.dtype == jnp.float16
    assert result.final_data_loss is not None
    assert result.final_data_loss.dtype == jnp.float32
    if solver.max_steps:
        assert result.history is not None
        assert float(result.history[0]) == pytest.approx(initial_loss, rel=1e-5)
        assert bool(jnp.all(jnp.isfinite(result.history)))
        assert bool(jnp.all(result.model.h > 0))
        assert float(result.final_data_loss) < initial_loss
    else:
        assert float(result.final_data_loss) == pytest.approx(initial_loss, rel=1e-5)


@pytest.mark.parametrize('freeze_wide', [True, False])
def test_lbfgs_with_narrow_first_leaf_and_frozen_wide_leaf(data, freeze_wide):
    with jax.enable_x64():
        model = models.Ising(
            jnp.zeros((3, 3), dtype=jnp.float32), jnp.zeros(3, dtype=jnp.float64)
        )
        result = jxs.fit(
            data,
            inf.Pseudolikelihood(
                solver=inf.LBFGS(max_steps=3),
                filter_spec=None
                if not freeze_wide
                else lambda leaf: getattr(leaf, 'dtype', None) == jnp.float32,
            ),
            init_model=model,
        )
        assert (
            result.model.J.dtype == jnp.float32 and result.model.h.dtype == jnp.float64
        )
        assert jnp.isfinite(result.final_data_loss)
        assert not jnp.array_equal(result.model.J, model.J)
        if freeze_wide:
            assert jnp.array_equal(result.model.h, model.h)


def test_fista_trace_evaluates_the_ordered_projection(data):
    mask = jnp.array([[False, True, False], [True, False, True], [False, True, False]])
    constraint = jxs.constraints.Compose(
        jxs.constraints.ApplyMask(mask), jxs.constraints.ClipCouplings(0.1, 0.5)
    )
    fitted = jxs.fit(
        data, inf.Pseudolikelihood(constraint=constraint, solver=inf.FISTA(max_steps=4))
    )
    assert jnp.isclose(fitted.model.J[0, 2], 0.1)
    assert jnp.isclose(fitted.history[-1], fitted.final_data_loss)


def test_fista_grows_tiny_step_without_reporting_convergence():
    from jax_spin.inference._solvers import fista_step, init_fista_state

    def loss(x):
        return 0.5 * (x - 1.0) ** 2

    x = jnp.asarray(0.5)
    state = init_fista_state(x, loss, init_step_size=1e-14)
    step = jax.jit(
        lambda x, state: fista_step(x, state, loss, jnp.zeros_like, lambda x, eta: x)
    )
    _, updated, _, residual, _ = step(x, state)
    assert updated.step_size > state.step_size
    assert residual == pytest.approx(0.5, abs=5e-4)


def test_fista_acceleration_state_does_not_overflow_in_float16():
    from jax_spin.inference._solvers import fista_step, init_fista_state

    def loss(x):
        return 0.5 * (x - 1.0) ** 2

    x = jnp.asarray(0.5, dtype=jnp.float16)
    state = init_fista_state(x, loss, init_step_size=0.25)
    state = state._replace(t=jnp.asarray(256, dtype=state.t.dtype))
    _, updated, _, _, _ = fista_step(x, state, loss, jnp.zeros_like, lambda p, eta: p)
    assert updated.t.dtype == jnp.float32
    assert jnp.isfinite(updated.t) and updated.t > state.t


@pytest.mark.parametrize('dtype', [jnp.float16, jnp.bfloat16])
def test_fista_probe_detects_a_rounded_away_half_precision_step(dtype):
    from jax_spin.inference._solvers import fista_step, init_fista_state

    def loss(x):
        return 0.5 * (x - 0.5) ** 2

    x = jnp.asarray(1.0, dtype=dtype)
    state = init_fista_state(x, loss, init_step_size=1e-14)

    def prox(x, step):
        return x

    x, state, _, residual, _ = fista_step(x, state, loss, jnp.zeros_like, prox)
    assert residual == pytest.approx(0.5, abs=0.05)
    updated, _, _, _, _ = fista_step(x, state, loss, jnp.zeros_like, prox)
    assert updated < x


@pytest.mark.parametrize('step_size', [1e-80, 1e80])
def test_fista_rejects_steps_outside_solver_dtype(data, step_size):
    with (
        jax.enable_x64(False),
        pytest.raises(ValueError, match='init_step_size.*float32'),
    ):
        method = inf.Pseudolikelihood(
            solver=inf.FISTA(init_step_size=step_size, max_steps=1)
        )
        jxs.fit(data, method)


@pytest.mark.parametrize(
    ('x64', 'data_dtype'),
    [(True, jnp.int8), (False, jnp.bfloat16), (False, jnp.float16)],
)
def test_exact_mle_matches_float_reference_on_small_samples(x64, data_dtype):
    with jax.enable_x64(x64):
        model_key, sample_key = jax.random.split(jax.random.key(0))
        model = models.Ising.random(5, key=model_key)
        reference_dtype = jnp.float64 if x64 else jnp.float32
        X = jxs.sample(model, smp.Gibbs(n_samples=10), key=sample_key).astype(
            data_dtype
        )
        fitted = jxs.fit(X, inf.ExactMLE())
        reference = jxs.fit(X.astype(reference_dtype), inf.ExactMLE())
        assert jnp.array_equal(fitted.model.J, reference.model.J)
        assert jnp.array_equal(fitted.model.h, reference.model.h)
        assert jnp.isfinite(fitted.final_data_loss)
        assert fitted.final_data_loss >= 0
        assert fitted.final_data_loss == pytest.approx(
            float(jxs.nll(X, fitted.model)), abs=2e-5
        )


@pytest.mark.parametrize(('x64', 'n_spins'), [(True, 10), (False, 2), (False, 3)])
def test_fit_moments_accepts_empirical_covariance_with_narrow_shapes(x64, n_spins):
    with jax.enable_x64(x64):
        X = (
            2
            * jax.random.bernoulli(jax.random.key(24), 0.23, (5000, n_spins)).astype(
                jnp.int8
            )
            - 1
        )
        m, second = jxs.stats.moments(X)
        C = jxs.stats.covariance(X)
        assert jnp.array_equal(C, second - jnp.outer(m, m))
        method = inf.MeanField()
        raw = jxs.fit(X, method)
        fitted = inf.fit_moments(method, magnetizations=m, covariance=C)
        assert fitted.model.J.dtype == (jnp.float64 if x64 else jnp.float32)
        assert jnp.array_equal(raw.model.J, fitted.model.J)
        if x64:
            external = jnp.cov(X.astype(jnp.float64).T, bias=True)
            fitted = inf.fit_moments(method, magnetizations=m, covariance=external)
            assert jnp.allclose(raw.model.J, fitted.model.J, atol=1e-12)
