"""Tests for noise-contrastive estimation."""

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
import pytest

import jax_spin as jxs
from jax_spin.constraints import (
    ApplyMask,
    Compose,
    NormalizeRows,
)
from jax_spin.estimation import all_states, log_partition, nll
from jax_spin.inference import NCE, FitResult, NCEResult, Optax, Penalty
from jax_spin.inference.nce import (
    _batched_log_prob,
    _initial_log_z_from_log_probs,
    _nce_loss_from_log_probs,
    _nce_scan,
    _nce_update_step_precomputed,
)
from jax_spin.models import (
    IdentityPotential,
    Independent,
    Ising,
    NonlinearIsing,
    PiecewiseLinearPotential,
    default_filter_spec,
    default_penalty_filter_spec,
)


def _exact_samples(model, n_samples, key):
    states = all_states(model.n_spins)
    probabilities = jax.nn.softmax(-eqx.filter_vmap(model.energy)(states))
    indices = jax.random.choice(key, states.shape[0], (n_samples,), p=probabilities)
    return states[indices]


@pytest.mark.parametrize('nu', [1.0, 1.7])
def test_noise_equals_model_degenerate_loss(nu):
    model = Independent(jnp.array([0.2, -0.3]))
    X = all_states(model.n_spins)
    trainable, static = eqx.partition(model, default_filter_spec(model))
    penalty_spec = default_penalty_filter_spec(model, penalize_fields=False)
    log_p = _batched_log_prob(model, X)
    log_z = _initial_log_z_from_log_probs(model, X, log_p)
    loss = _nce_loss_from_log_probs(
        (trainable, log_z), static, penalty_spec, X, log_p, X, log_p, nu
    )
    expected = (1 + nu) * jnp.log1p(nu) - nu * jnp.log(nu)
    assert jnp.allclose(log_z, model.exact_log_partition(), atol=1e-6)
    assert jnp.allclose(loss, expected, atol=3e-7)


def test_nce_loss_regularization_formula():
    """L1 and 0.5*L2 penalties respect penalize_fields and never penalize log_z."""
    model = Ising(
        J=jnp.array([[0.0, 0.5], [0.5, 0.0]], dtype=jnp.float32),
        h=jnp.array([0.3, -0.2], dtype=jnp.float32),
    )
    noise = Independent(jnp.zeros(2))
    X = jnp.array(
        [[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]], dtype=jnp.float32
    )
    log_p = _batched_log_prob(noise, X)
    trainable, static = eqx.partition(model, default_filter_spec(model))
    log_z = jnp.asarray(5.0)

    # Default penalize_fields=False penalizes only J (not h, not log_z)
    pen_no_h = default_penalty_filter_spec(model, penalize_fields=False)
    base = _nce_loss_from_log_probs(
        (trainable, log_z), static, pen_no_h, X, log_p, X, log_p, 1.0
    )
    reg_no_h = _nce_loss_from_log_probs(
        (trainable, log_z),
        static,
        pen_no_h,
        X,
        log_p,
        X,
        log_p,
        1.0,
        l1_reg=0.1,
        l2_reg=0.2,
    )
    expected_j_only = 0.1 * jnp.sum(jnp.abs(model.J)) + 0.5 * 0.2 * jnp.sum(model.J**2)
    assert jnp.isclose(reg_no_h - base, expected_j_only, atol=1e-6)

    # penalize_fields=True penalizes both J and h (still never log_z)
    pen_with_h = default_penalty_filter_spec(model, penalize_fields=True)
    reg_with_h = _nce_loss_from_log_probs(
        (trainable, log_z),
        static,
        pen_with_h,
        X,
        log_p,
        X,
        log_p,
        1.0,
        l1_reg=0.1,
        l2_reg=0.2,
    )
    expected_l1 = 0.1 * (jnp.sum(jnp.abs(model.J)) + jnp.sum(jnp.abs(model.h)))
    expected_l2 = 0.5 * 0.2 * (jnp.sum(model.J**2) + jnp.sum(model.h**2))
    assert jnp.isclose(reg_with_h - base, expected_l1 + expected_l2, atol=1e-6)


def test_log_z_initialization_includes_nonuniform_noise_density():
    model = Ising(jnp.zeros((2, 2)), jnp.zeros(2))
    noise = Independent(jnp.array([0.8, -0.4]))
    X_noise = jnp.array([[1, 1], [1, -1], [-1, -1]], dtype=jnp.float32)
    log_p_noise = _batched_log_prob(noise, X_noise)
    log_weights = -jax.vmap(model.energy)(X_noise) - log_p_noise
    expected = jax.scipy.special.logsumexp(log_weights) - jnp.log(X_noise.shape[0])
    assert jnp.allclose(
        _initial_log_z_from_log_probs(model, X_noise, log_p_noise), expected
    )


def test_ising_nce_improves_likelihood_and_learns_normalizer():
    n_spins = 6
    raw = 0.12 * jax.random.normal(jax.random.PRNGKey(10), (n_spins, n_spins))
    J = 0.5 * (raw + raw.T)
    J = J.at[jnp.diag_indices(n_spins)].set(0)
    target = Ising(J, jnp.linspace(-0.2, 0.2, n_spins))
    X = _exact_samples(target, 800, jax.random.PRNGKey(11))
    initial = Ising(jnp.zeros_like(J), jnp.zeros(n_spins))
    nll_before = nll(X, initial)
    result = jxs.fit(
        X,
        NCE(
            noise_batch_size=250,
            solver=Optax.adam(0.05, max_steps=50, batch_size=250),
        ),
        key=jax.random.PRNGKey(12),
    )
    assert isinstance(result, NCEResult)
    assert isinstance(result, FitResult)
    assert isinstance(result.model, Ising)
    assert result.metric == 'penalized_nce_loss'
    assert result.converged is None
    assert result.history is not None
    exact_nll = nll(X, result.model)
    estimated_nll = nll(X, result.model, log_z=result)
    assert exact_nll < nll_before
    assert jnp.allclose(result.final_data_loss, estimated_nll)
    assert jnp.abs(estimated_nll - exact_nll) < 0.12
    assert result.history[-1] < result.history[0]
    assert result.n_steps == 50
    assert jnp.abs(result.log_z - log_partition(result.model).log_z) < 0.12
    assert jnp.array_equal(result.model.J, result.model.J.T)
    assert jnp.array_equal(jnp.diag(result.model.J), jnp.zeros(n_spins))


def test_custom_nce_preserves_constraints_and_frozen_knots():
    n_spins = 4
    mask = jnp.array(
        [[0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0]], dtype=bool
    )
    knots = jnp.array([-2.0, -0.5, 0.5, 2.0])
    J_true = jnp.array(
        [[0, 0.8, 0, -0.6], [0.5, 0, 0.7, 0], [0, -0.8, 0, 0.6], [-0.5, 0, -0.7, 0]]
    )
    J_true = J_true / jnp.linalg.norm(J_true, axis=1, keepdims=True)
    target = NonlinearIsing(
        J_true,
        jnp.array([0.2, -0.1, 0.15, -0.2]),
        PiecewiseLinearPotential(knots, jnp.array([-0.3, 0.6, -0.2, 0.4])),
    )
    X = _exact_samples(target, 600, jax.random.PRNGKey(20))
    raw_J = jax.random.normal(jax.random.PRNGKey(21), (n_spins, n_spins)) * mask
    raw_J = raw_J.at[jnp.diag_indices(n_spins)].set(0)
    raw_J = raw_J / jnp.linalg.norm(raw_J, axis=1, keepdims=True)
    initial = NonlinearIsing(
        raw_J,
        jnp.zeros(n_spins),
        PiecewiseLinearPotential(knots, jnp.array([-0.1, 0.1, 0.1, -0.1])),
    )
    result = jxs.fit(
        X,
        NCE(
            noise_batch_size=250,
            solver=Optax.adam(0.05, max_steps=50, batch_size=250),
            constraint=Compose(ApplyMask(mask), NormalizeRows()),
        ),
        init_model=initial,
        key=jax.random.PRNGKey(22),
    )
    assert nll(X, result.model) < nll(X, initial)
    assert jnp.abs(result.log_z - log_partition(result.model).log_z) < 0.12
    assert jnp.array_equal(result.model.potential.knots, knots)
    assert jnp.all(result.model.J[~mask] == 0)
    assert jnp.allclose(jnp.linalg.norm(result.model.J, axis=1), 1.0, atol=1e-6)


def test_noninteger_nu_is_independent_of_noise_batch_and_fixed_noise_runs():
    # Reuse (n_spins=6, batch_size=250, noise_batch_size=250) JIT cache from test_ising_nce
    X = (
        2
        * jax.random.bernoulli(jax.random.PRNGKey(29), 0.5, (250, 6)).astype(
            jnp.float32
        )
        - 1
    )
    model = Ising(jnp.zeros((6, 6)), jnp.zeros(6))
    result = jxs.fit(
        X,
        NCE(
            nu=1.7,
            noise_batch_size=250,
            resample_noise=False,
            solver=Optax.adam(max_steps=3, batch_size=250),
        ),
        init_model=model,
        key=jax.random.PRNGKey(30),
    )
    assert result.history is not None
    assert result.history.shape == (3,)
    assert jnp.all(jnp.isfinite(result.history))


def test_nce_regularization_tol_and_step_zero_projection():
    """NCE supports Penalty(penalize_fields=...), tol early stopping, and step-0 projection."""
    X = jnp.array(
        [[1, 1, -1, 1], [1, -1, 1, -1], [-1, 1, 1, 1], [-1, -1, 1, -1], [1, -1, -1, 1]],
        dtype=jnp.float32,
    )
    # Regularization shrinks coupling norm under both penalize_fields=False and True
    res_unreg = jxs.fit(
        X,
        NCE(
            resample_noise=False,
            solver=Optax.adam(0.05, max_steps=30),
        ),
        key=jax.random.PRNGKey(50),
    )
    res_reg_default = jxs.fit(
        X,
        NCE(
            resample_noise=False,
            solver=Optax.adam(0.05, max_steps=30),
            penalty=Penalty(l1=0.05, l2=0.2),
        ),
        key=jax.random.PRNGKey(50),
    )
    res_reg_fields = jxs.fit(
        X,
        NCE(
            resample_noise=False,
            solver=Optax.adam(0.05, max_steps=30),
            penalty=Penalty(l1=0.05, l2=0.2, penalize_fields=True),
        ),
        key=jax.random.PRNGKey(50),
    )
    assert float(jnp.linalg.norm(res_reg_default.model.J)) < float(
        jnp.linalg.norm(res_unreg.model.J)
    )
    assert float(jnp.linalg.norm(res_reg_fields.model.J)) < float(
        jnp.linalg.norm(res_unreg.model.J)
    )

    # With J frozen, penalize_fields=False leaves h identical to unregularized while True shrinks h
    initial_ising = Ising.zeros(4)
    h_only_filter = eqx.tree_at(
        lambda m: (m.J, m.h),
        jax.tree_util.tree_map(lambda _: False, initial_ising),
        (False, True),
    )
    res_h_unreg = jxs.fit(
        X,
        NCE(
            resample_noise=False,
            solver=Optax.adam(0.05, max_steps=30),
            filter_spec=h_only_filter,
        ),
        init_model=initial_ising,
        key=jax.random.PRNGKey(50),
    )
    res_h_default = jxs.fit(
        X,
        NCE(
            resample_noise=False,
            solver=Optax.adam(0.05, max_steps=30),
            penalty=Penalty(l1=0.05, l2=0.2, penalize_fields=False),
            filter_spec=h_only_filter,
        ),
        init_model=initial_ising,
        key=jax.random.PRNGKey(50),
    )
    res_h_pen = jxs.fit(
        X,
        NCE(
            resample_noise=False,
            solver=Optax.adam(0.05, max_steps=30),
            penalty=Penalty(l1=0.05, l2=0.2, penalize_fields=True),
            filter_spec=h_only_filter,
        ),
        init_model=initial_ising,
        key=jax.random.PRNGKey(50),
    )
    assert jnp.allclose(res_h_default.model.h, res_h_unreg.model.h, atol=1e-6)
    assert float(jnp.linalg.norm(res_h_pen.model.h)) < float(
        jnp.linalg.norm(res_h_unreg.model.h)
    )

    # tol early stopping with fixed noise stops well before max_steps (reuses max_steps=30 tol cache)
    res_tol = jxs.fit(
        X,
        NCE(
            resample_noise=False,
            solver=Optax.adam(0.05, max_steps=30, tol=1e-2),
        ),
        key=jax.random.PRNGKey(51),
    )
    assert res_tol.n_steps < 30
    assert res_tol.converged is True
    assert res_tol.history is not None
    assert res_tol.history.shape == (res_tol.n_steps,)

    # Step-0 projection projects unnormalized model even with max_steps=0
    raw_J = jnp.array(
        [
            [0.0, 2.0, 0.0, 0.0],
            [3.0, 0.0, 4.0, 0.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 5.0, 0.0],
        ],
        dtype=jnp.float32,
    )
    unnorm = NonlinearIsing(raw_J, jnp.zeros(4), IdentityPotential())
    res_zero = jxs.fit(
        X,
        NCE(
            solver=Optax.adam(max_steps=0),
            constraint=NormalizeRows(),
        ),
        init_model=unnorm,
        key=jax.random.PRNGKey(52),
    )
    assert res_zero.n_steps == 0
    assert res_zero.converged is None
    assert jnp.allclose(jnp.linalg.norm(res_zero.model.J, axis=1), 1.0, atol=1e-6)


@pytest.mark.parametrize(
    ('factory', 'message'),
    [
        (lambda: NCE(nu=0.0), 'nu'),
        (lambda: NCE(nu=float('nan')), 'nu'),
        (lambda: NCE(nu=float('inf')), 'nu'),
        (lambda: NCE(nu=-float('inf')), 'nu'),
        (lambda: NCE(noise_batch_size=0), 'noise_batch_size'),
        (lambda: Optax.adam(float('nan')), 'learning_rate'),
        (lambda: Optax.adam(float('inf')), 'learning_rate'),
        (lambda: Optax.adam(tol=0.0), 'tol'),
        (lambda: Optax.adam(tol=-1e-3), 'tol'),
        (lambda: Penalty(l1=-0.1), 'l1'),
        (lambda: Penalty(l2=float('nan')), 'l2'),
    ],
)
def test_argument_validation(factory, message):
    with pytest.raises(ValueError, match=message):
        factory()


def test_dense_custom_model_nce_normalize_rows_preserves_unit_norms():
    """Dense NonlinearIsing with NormalizeRows keeps exact unit row norms and zero diag."""
    n_spins = 4
    X = jnp.array(
        [[1, 1, -1, 1], [1, -1, 1, -1], [-1, 1, 1, 1], [-1, -1, 1, -1], [1, -1, -1, 1]],
        dtype=jnp.float32,
    )
    raw_J = jax.random.normal(jax.random.PRNGKey(40), (n_spins, n_spins))
    raw_J = raw_J.at[jnp.diag_indices(n_spins)].set(0.0)
    raw_J = raw_J / jnp.linalg.norm(raw_J, axis=1, keepdims=True)
    initial = NonlinearIsing(raw_J, jnp.zeros(n_spins), IdentityPotential())
    result = jxs.fit(
        X,
        NCE(
            solver=Optax.adam(0.1, max_steps=3),
            constraint=NormalizeRows(),
        ),
        init_model=initial,
        key=jax.random.PRNGKey(41),
    )
    assert isinstance(result.model, NonlinearIsing)
    assert jnp.array_equal(jnp.diag(result.model.J), jnp.zeros(n_spins))
    assert jnp.allclose(jnp.linalg.norm(result.model.J, axis=1), 1.0, atol=1e-6)


def test_nce_update_step_projects_gradients_before_optimizer():
    """_nce_update_step_precomputed symmetrizes Ising grad.J and zeros NonlinearIsing diag(grad.J)."""
    X_data = jnp.array(
        [[1, 1, -1], [1, -1, 1], [-1, 1, 1], [-1, -1, 1]], dtype=jnp.float32
    )
    X_noise = jnp.array(
        [[-1, -1, -1], [1, -1, -1], [-1, 1, -1], [1, 1, 1]], dtype=jnp.float32
    )
    noise = Independent(jnp.zeros(3))
    log_p_data = _batched_log_prob(noise, X_data)
    log_p_noise = _batched_log_prob(noise, X_noise)

    def _recording_opt():
        def init_fn(params):
            return jax.tree_util.tree_map(jnp.zeros_like, params)

        def update_fn(updates, state, params=None):
            del state, params
            return updates, updates

        return optax.GradientTransformation(init_fn, update_fn)

    opt = _recording_opt()

    # Ising: grad.J must be symmetric with zero diagonal before opt.update
    ising = Ising(
        J=jnp.array([[0.0, 0.2, -0.1], [0.2, 0.0, 0.3], [-0.1, 0.3, 0.0]]),
        h=jnp.array([0.1, -0.2, 0.05]),
    )
    ising_filter = default_filter_spec(ising)
    ising_penalty = default_penalty_filter_spec(
        ising, filter_spec=ising_filter, penalize_fields=False
    )
    ising_trainable, _ = eqx.partition(ising, ising_filter)
    log_z = jnp.asarray(2.0)
    _, _, recorded_ising, _, _ = _nce_update_step_precomputed(
        ising,
        log_z,
        opt.init((ising_trainable, log_z)),
        X_data,
        log_p_data,
        X_noise,
        log_p_noise,
        1.0,
        opt,
        ising_filter,
        ising_penalty,
        None,
    )
    recorded_ising_grad, _ = recorded_ising
    assert jnp.array_equal(recorded_ising_grad.J, recorded_ising_grad.J.T)
    assert jnp.array_equal(jnp.diag(recorded_ising_grad.J), jnp.zeros(3))

    # Ising with frozen J: should not crash
    frozen_filter = eqx.tree_at(
        lambda m: (m.J, m.h),
        jax.tree_util.tree_map(lambda _: False, ising),
        (False, True),
    )
    frozen_penalty = default_penalty_filter_spec(
        ising, filter_spec=frozen_filter, penalize_fields=False
    )
    frozen_trainable, _ = eqx.partition(ising, frozen_filter)
    _, _, recorded_frozen, _, _ = _nce_update_step_precomputed(
        ising,
        log_z,
        opt.init((frozen_trainable, log_z)),
        X_data,
        log_p_data,
        X_noise,
        log_p_noise,
        1.0,
        opt,
        frozen_filter,
        frozen_penalty,
        None,
    )
    assert recorded_frozen[0].J is None

    # NonlinearIsing: diag(grad.J) must be zero before opt.update
    J_custom = jnp.array([[0.0, 0.3, -0.2], [-0.1, 0.0, 0.4], [0.2, -0.3, 0.0]])
    custom = NonlinearIsing(
        J_custom,
        jnp.array([0.1, -0.1, 0.2]),
        PiecewiseLinearPotential(
            jnp.array([-2.0, 0.0, 2.0]), jnp.array([-0.3, 0.4, 0.2])
        ),
    )
    custom_filter = default_filter_spec(custom)
    custom_penalty = default_penalty_filter_spec(
        custom, filter_spec=custom_filter, penalize_fields=False
    )
    custom_trainable, _ = eqx.partition(custom, custom_filter)
    _, _, recorded_custom, _, _ = _nce_update_step_precomputed(
        custom,
        log_z,
        opt.init((custom_trainable, log_z)),
        X_data,
        log_p_data,
        X_noise,
        log_p_noise,
        1.0,
        opt,
        custom_filter,
        custom_penalty,
        None,
    )
    recorded_custom_grad, _ = recorded_custom
    assert jnp.array_equal(jnp.diag(recorded_custom_grad.J), jnp.zeros(3))


def test_nce_result_compact_repr():
    """NCEResult.__repr__ is compact and displays log_z without dumping arrays."""
    model = Ising.zeros(3)
    res = NCEResult(
        model=model,
        history=jnp.array([1.2, 0.8]),
        metric='penalized_nce_loss',
        log_z=jnp.asarray(2.079),
    )
    rep = repr(res)
    assert 'NCEResult(' in rep
    assert 'n_steps=2' in rep
    assert 'penalized_nce_loss=0.8' in rep
    assert 'log_z=2.079' in rep
    assert 'Array(' not in rep

    res_empty = NCEResult(
        model=model,
        history=jnp.array([]),
        metric='penalized_nce_loss',
        log_z=jnp.asarray(2.079),
    )
    rep_empty = repr(res_empty)
    assert 'n_steps=0' in rep_empty
    assert 'log_z=2.079' in rep_empty
    assert 'penalized_nce_loss=' not in rep_empty


def test_nce_validate_false_and_float_spin_tolerance_default_noise():
    """NCE with noise=None accepts float spins within 1e-6 of ±1 and validate=False."""
    X_near = jnp.array(
        [
            [1.0 + 1e-7, -1.0 - 1e-7],
            [-1.0 + 1e-7, 1.0 - 1e-7],
            [1.0, 1.0],
            [-1.0, -1.0],
        ],
        dtype=jnp.float32,
    )
    res_val = jxs.fit(
        X_near,
        NCE(solver=Optax.adam(max_steps=2), validate=True),
        key=jax.random.PRNGKey(60),
    )
    res_noval = jxs.fit(
        X_near,
        NCE(solver=Optax.adam(max_steps=2), validate=False),
        key=jax.random.PRNGKey(60),
    )
    assert res_val.history is not None
    assert jnp.all(jnp.isfinite(res_val.history))
    assert jnp.allclose(res_val.model.J, res_noval.model.J)


def test_nce_stochastic_tol_patience():
    """NCE honors Optax.patience consecutive tol hits across fixed, resampled, and minibatched modes."""
    X = jnp.array(
        [[1, 1, -1, 1], [1, -1, 1, -1], [-1, 1, 1, 1], [-1, -1, 1, -1], [1, -1, -1, 1]],
        dtype=jnp.float32,
    )
    # tol=1e3 is satisfied on every step: patience=1 stops at 1, default patience=5 stops at 5
    res_pat1 = jxs.fit(
        X,
        NCE(
            resample_noise=False,
            solver=Optax.adam(max_steps=30, tol=1e3, patience=1),
        ),
        key=jax.random.PRNGKey(70),
    )
    res_det = jxs.fit(
        X,
        NCE(
            resample_noise=False,
            solver=Optax.adam(max_steps=30, tol=1e3),
        ),
        key=jax.random.PRNGKey(70),
    )
    res_resample = jxs.fit(
        X,
        NCE(
            resample_noise=True,
            solver=Optax.adam(max_steps=30, tol=1e3),
        ),
        key=jax.random.PRNGKey(70),
    )
    res_minibatch = jxs.fit(
        X,
        NCE(
            resample_noise=False,
            solver=Optax.adam(max_steps=30, batch_size=3, tol=1e3),
        ),
        key=jax.random.PRNGKey(70),
    )
    assert res_pat1.n_steps == 1
    assert res_pat1.converged is True
    assert res_det.n_steps == 5
    assert res_det.converged is True
    assert res_resample.n_steps == 5
    assert res_resample.converged is True
    assert res_minibatch.n_steps == 5
    assert res_minibatch.converged is True


def test_nce_optax_jit_cache_reuse_across_learning_rates():
    """Repeated NCE calls reuse the XLA cache across identical and varying learning rates."""
    X = jnp.array([[1, 1, -1], [1, -1, 1], [-1, 1, 1], [-1, -1, -1]], dtype=jnp.float32)
    initial = Ising.zeros(3)
    key = jax.random.PRNGKey(80)

    jxs.fit(X, NCE(solver=Optax.adam(1e-3, max_steps=2)), init_model=initial, key=key)
    size_after_first = _nce_scan._cached._cache_size()
    assert size_after_first >= 1

    jxs.fit(X, NCE(solver=Optax.adam(1e-3, max_steps=2)), init_model=initial, key=key)
    jxs.fit(X, NCE(solver=Optax.adam(5e-3, max_steps=2)), init_model=initial, key=key)
    assert _nce_scan._cached._cache_size() == size_after_first


def test_nce_custom_python_noise_distribution_fallback():
    """NCE supports non-Equinox custom Python NoiseDistribution objects when resampling."""

    class _UniformPythonNoise:
        def __init__(self, n_spins: int) -> None:
            self._n_spins = n_spins
            self._log_p = -n_spins * jnp.log(2.0)

        def sample(self, n_samples: int, *, key: jnp.ndarray) -> jnp.ndarray:
            return (
                2
                * jax.random.bernoulli(key, 0.5, (n_samples, self._n_spins)).astype(
                    jnp.float32
                )
                - 1
            )

        def log_prob(self, state: jnp.ndarray) -> jnp.ndarray:
            del state
            return self._log_p

    X = jnp.array([[1, 1, -1], [1, -1, 1], [-1, 1, 1], [-1, -1, -1]], dtype=jnp.float32)
    res = jxs.fit(
        X,
        NCE(
            noise=_UniformPythonNoise(3),
            resample_noise=True,
            solver=Optax.adam(max_steps=4),
        ),
        key=jax.random.PRNGKey(81),
    )
    assert res.n_steps == 4
    assert res.history is not None
    assert jnp.all(jnp.isfinite(res.history))
