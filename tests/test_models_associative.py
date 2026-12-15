"""Tests for DenseAssociativeMemory / ModernHopfield model and interactions."""

import io
import json
import warnings
import zipfile

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jax_spin as jxs
from jax_spin import estimation as est
from jax_spin import inference as inf
from jax_spin import sampling as smp
from jax_spin.models import (
    DenseAssociativeMemory,
    Interaction,
    LogSumExpInteraction,
    ModernHopfield,
    PolynomialInteraction,
)
from jax_spin.stats import second_moments
from tests.model_conformance import assert_model_conforms


class _TrainableSoftplusInteraction(Interaction):
    """Custom trainable interaction that reduces a single overlap vector."""

    weight: jnp.ndarray

    def __call__(self, overlaps: jnp.ndarray) -> jnp.ndarray:
        return jnp.sum(self.weight * jax.nn.softplus(overlaps))


class _ScalarOnlyLogSumExpSubclass(LogSumExpInteraction):
    """Built-in Interaction subclass overriding __call__ for 1D inputs only."""

    def __call__(self, overlaps: jnp.ndarray) -> jnp.ndarray:
        gamma = jnp.asarray(self.sharpness, dtype=overlaps.dtype)
        return jax.scipy.special.logsumexp(gamma * overlaps) / gamma


class _LinearPolynomialSubclass(PolynomialInteraction):
    def __call__(self, overlaps: jnp.ndarray) -> jnp.ndarray:
        return jnp.sum(overlaps)


class TestConstructorsAndValidation:
    """Exports, construction forms, alias identity, and argument validation."""

    def test_exports_alias_and_flexible_constructors(self):
        assert jxs.DenseAssociativeMemory is DenseAssociativeMemory
        assert jxs.ModernHopfield is DenseAssociativeMemory
        assert ModernHopfield is DenseAssociativeMemory

        patterns_i8 = jnp.array([[1, -1, 1, -1], [1, 1, -1, -1]], dtype=jnp.int8)
        # Default constructor: h=0, LogSumExpInteraction(sharpness=1.0)
        m_default = DenseAssociativeMemory(patterns_i8)
        assert m_default.n_spins == 4
        assert m_default.n_patterns == 2
        assert jnp.issubdtype(m_default.patterns.dtype, jnp.floating)
        assert jnp.all(m_default.h == 0.0)
        assert isinstance(m_default.interaction, LogSumExpInteraction)
        assert m_default.interaction.sharpness == 1.0
        assert 'DenseAssociativeMemory' in repr(m_default)

        # Direct positional and keyword forms with scalar h=0
        m_pos = DenseAssociativeMemory(patterns_i8, 0, PolynomialInteraction(3))
        m_kw = DenseAssociativeMemory(
            patterns_i8, h=0.0, interaction=PolynomialInteraction(3)
        )
        m_factory = DenseAssociativeMemory.polynomial(patterns_i8, power=3)
        assert jnp.array_equal(m_pos.patterns, m_kw.patterns)
        assert jnp.array_equal(m_pos.h, m_factory.h)
        assert repr(m_pos.interaction) == repr(m_factory.interaction)
        assert m_pos.energy(patterns_i8[0]) == -m_pos.interaction(
            m_pos.overlaps(patterns_i8[0])
        )

        # Standalone Interaction.__call__ works outside the model
        q = jnp.array([2.0, -1.0], dtype=jnp.float32)
        poly = PolynomialInteraction(power=3, rectified=True)
        assert float(poly(q)) == pytest.approx(8.0 / 3.0)
        lse = LogSumExpInteraction(sharpness=2.0)
        assert float(lse(q)) == pytest.approx(
            float(jax.scipy.special.logsumexp(2.0 * q) / 2.0)
        )

        # Alias, zeros, and random constructors
        m_alias = ModernHopfield.logsumexp(
            patterns_i8, sharpness=2.5, h=0.1, dtype=jnp.float32
        )
        assert type(m_alias) is DenseAssociativeMemory
        assert m_alias.patterns.dtype == jnp.float32
        assert jnp.allclose(m_alias.h, 0.1)

        m_zero = DenseAssociativeMemory.zeros(5, 3, PolynomialInteraction(4))
        assert m_zero.patterns.shape == (3, 5)
        assert jnp.all(m_zero.patterns == 0.0)
        assert jnp.all(m_zero.h == 0.0)

        m_rand = DenseAssociativeMemory.random(
            5, 3, LogSumExpInteraction(1.5), key=jax.random.key(0)
        )
        assert m_rand.patterns.shape == (3, 5)
        assert m_rand.h.shape == (5,)

    def test_standalone_interactions_promote_integer_overlaps(self):
        q = jnp.array([10, -1], dtype=jnp.int8)
        assert float(PolynomialInteraction(power=4)(q)) == pytest.approx(2500.0)
        assert float(PolynomialInteraction(power=3, scale=0.5)(q)) == pytest.approx(
            1000.0 / 12.0
        )
        lse = LogSumExpInteraction(sharpness=0.5)
        assert float(lse(q)) == pytest.approx(float(lse(q.astype(jnp.float32))))

    def test_validation_errors(self):
        good_p = jnp.ones((2, 4), dtype=jnp.float32)
        with pytest.raises(ValueError, match='2D'):
            DenseAssociativeMemory(jnp.ones((4,), dtype=jnp.float32))
        with pytest.raises(ValueError, match='2D'):
            DenseAssociativeMemory(jnp.empty((0, 4), dtype=jnp.float32))
        with pytest.raises(ValueError, match='real numeric'):
            DenseAssociativeMemory(jnp.ones((2, 4), dtype=bool))
        with pytest.raises(ValueError, match='shape'):
            DenseAssociativeMemory(good_p, h=jnp.zeros((3,), dtype=jnp.float32))
        with pytest.raises(TypeError, match='callable'):
            DenseAssociativeMemory(good_p, interaction=42)  # type: ignore[arg-type]

        with pytest.raises(TypeError, match='rectified'):
            PolynomialInteraction(3, rectified=1)  # type: ignore[arg-type]
        for bad_p in (
            0.5,
            0.0,
            -2.0,
            float('nan'),
            float('inf'),
            True,
            jnp.array(True),
            np.array(True),
        ):
            with pytest.raises(ValueError, match='power'):
                PolynomialInteraction(bad_p)
        with pytest.raises(ValueError, match='integer power'):
            PolynomialInteraction(2.5, rectified=False)
        for bad_s in (0.0, -1.0, float('nan'), float('inf'), True, jnp.array(True)):
            with pytest.raises(ValueError, match='scale'):
                PolynomialInteraction(3, scale=bad_s)
        for bad_g in (0.0, -1.0, float('nan'), float('inf'), False, jnp.array(True)):
            with pytest.raises(ValueError, match='sharpness'):
                LogSumExpInteraction(sharpness=bad_g)

        with pytest.raises(ValueError, match='n_spins'):
            DenseAssociativeMemory.zeros(0, 2)
        with pytest.raises(ValueError, match='n_patterns'):
            DenseAssociativeMemory.zeros(2, 0)
        with pytest.raises(ValueError, match='pattern_scale'):
            DenseAssociativeMemory.random(
                3, 2, pattern_scale=-1.0, key=jax.random.key(0)
            )


class TestConformanceAndPhysics:
    """Single-site protocol conformance, exact identities, and sampler cache."""

    def test_logsumexp_model_uses_sum_energy_reference(self):
        sharpness = 0.5
        model = ModernHopfield.logsumexp(jnp.ones((2, 1)), sharpness=sharpness)
        plus = jnp.array([1], dtype=jnp.int8)
        offset = np.log(2.0) / sharpness
        assert float(model.energy(plus)) == pytest.approx(-1.0 - offset)
        assert float(jxs.log_partition(model).log_z) == pytest.approx(
            np.logaddexp(1.0, -1.0) + offset
        )
        assert float(model.conditional_logit(plus, 0)) == pytest.approx(2.0)

    def test_float16_field_is_promoted_before_computing_logits(self):
        model = ModernHopfield.logsumexp(
            jnp.zeros((1, 1), dtype=jnp.float16), h=50_000.0
        )
        state = jnp.array([1], dtype=jnp.int8)
        assert model.conditional_logits(state)[0] == model.energy(
            -state
        ) - model.energy(state)

    @pytest.mark.parametrize(
        'interaction',
        [
            PolynomialInteraction(power=2, rectified=False),
            PolynomialInteraction(power=3, rectified=True),
            PolynomialInteraction(power=2.5, rectified=True),
            PolynomialInteraction(power=4, rectified=False, scale=0.25),
            LogSumExpInteraction(sharpness=1.5),
            lambda q: jnp.sum(jax.nn.softplus(0.5 * q)),
            _TrainableSoftplusInteraction(
                jnp.array([0.4, 0.7, 0.2], dtype=jnp.float32)
            ),
            _ScalarOnlyLogSumExpSubclass(sharpness=1.2),
        ],
    )
    def test_energy_and_conditional_conformance(self, interaction):
        k_p, k_h, k_s = jax.random.split(jax.random.key(12), 3)
        patterns = jax.random.normal(k_p, (3, 5), dtype=jnp.float32)
        h = 0.2 * jax.random.normal(k_h, (5,), dtype=jnp.float32)
        model = DenseAssociativeMemory(patterns, h, interaction)
        states = jax.random.choice(
            k_s, jnp.array([-1, 1], dtype=jnp.int8), shape=(12, 5)
        )
        assert_model_conforms(model, states)

        # Verify sampler cache updates match uncached conditional_logit step by step
        state = states[0]
        cache = model.init_sampler_cache(state)
        for idx in range(5):
            assert jnp.allclose(
                model.conditional_logit_cached(state, cache, idx),
                model.conditional_logit(state, idx),
                atol=1e-5,
            )
            old_spin = state[idx]
            new_spin = -old_spin
            state = state.at[idx].set(new_spin)
            cache = model.update_sampler_cache(cache, idx, new_spin - old_spin)
            assert jnp.allclose(cache, model.overlaps(state), atol=1e-5)

    def test_quadratic_polynomial_matches_hebb_up_to_constant(self):
        patterns = jax.random.choice(
            jax.random.key(3), jnp.array([-1, 1], dtype=jnp.int8), shape=(4, 6)
        )
        hebb = jxs.fit(patterns, jxs.Hebb()).model
        dam = DenseAssociativeMemory.polynomial(patterns, power=2, rectified=False)

        states = est.all_states(6)
        # H_dam(s) == H_hebb(s) - P / 2 for every binary configuration
        assert jnp.allclose(
            dam.batch_energy(states) + patterns.shape[0] / 2.0,
            hebb.batch_energy(states),
            atol=1e-5,
        )
        assert jnp.allclose(
            jax.vmap(dam.conditional_logits)(states),
            jax.vmap(hebb.conditional_logits)(states),
            atol=1e-5,
        )

    def test_polynomial_subclass_inherits_model_scale(self):
        class TaggedPolynomial(PolynomialInteraction):
            tag: str

            def __init__(self, tag: str):
                super().__init__()
                self.tag = tag

        interaction = TaggedPolynomial('memory')
        patterns = jnp.ones((1, 4))
        model = DenseAssociativeMemory(patterns, interaction=interaction)
        assert interaction.scale is None
        assert isinstance(model.interaction, TaggedPolynomial)
        assert model.interaction.tag == 'memory'
        assert model.interaction.scale == 0.25
        assert model.energy(patterns[0]) == DenseAssociativeMemory.polynomial(
            patterns
        ).energy(patterns[0])

    def test_quadratic_tie_across_three_memories(self):
        patterns = jnp.array([[1, 1, 1, -1, 1], [1, 1, -1, 1, 1], [1, -1, -1, -1, -1]])
        model = DenseAssociativeMemory.polynomial(patterns, power=2, rectified=False)
        # The three squared overlap differences are 8, 8 and -16.
        logits = eqx.filter_jit(model.conditional_logits)(jnp.ones(5, dtype=jnp.int8))
        assert logits[0] == 0.0

    def test_custom_polynomial_subclass_controls_energy_and_logits(self):
        model = DenseAssociativeMemory(
            jnp.ones((1, 4)), interaction=_LinearPolynomialSubclass()
        )
        state = jnp.ones(4, dtype=jnp.int8)
        assert model.energy(state) == -4.0
        assert jnp.array_equal(
            model.batch_energy(jnp.stack([state, -state])), jnp.array([-4.0, 4.0])
        )
        assert jnp.array_equal(model.conditional_logits(state), jnp.full((4,), 2.0))

    @pytest.mark.parametrize(
        ('interaction', 'n_spins'),
        [(LogSumExpInteraction(sharpness=0.3), 1), (PolynomialInteraction(), 5)],
    )
    def test_symmetric_memories_tie_in_compiled_zero_temperature_gibbs(
        self, interaction, n_spins
    ):
        patterns = jnp.ones((2, n_spins)).at[1, 0].set(-1)
        model = DenseAssociativeMemory(patterns, interaction=interaction)
        recalled = smp.advance_chain(
            model,
            n_steps=1,
            kernel=smp.GibbsKernel(temperature=0.0),
            initial_state=jnp.ones((128, n_spins), dtype=jnp.int8),
            clamp_spins=dict.fromkeys(range(1, n_spins), 1),
            key=jax.random.key(0),
        )
        assert 0.3 < jnp.mean(recalled[:, 0] == 1) < 0.7

    def test_logsumexp_overflow_safety_and_gradients(self):
        # High sharpness on N = 100 spins stays completely finite in float32
        patterns = jax.random.choice(
            jax.random.key(5), jnp.array([-1, 1], dtype=jnp.int8), shape=(10, 100)
        )
        dam = DenseAssociativeMemory.logsumexp(patterns, sharpness=50.0)
        e0 = dam.energy(patterns[0])
        assert jnp.isfinite(e0)
        assert float(e0) == pytest.approx(-100.0, abs=1e-3)
        sharp = DenseAssociativeMemory.logsumexp(patterns, sharpness=1e38)
        assert float(sharp.energy(patterns[0])) == pytest.approx(-100.0)
        assert jnp.array_equal(
            jax.grad(sharp.interaction)(jnp.array([1.0, -1.0], dtype=jnp.float32)),
            jnp.array([1.0, 0.0]),
        )
        # Sharpness above float32.max falls back to max without float32 cast warnings
        ultra_sharp = DenseAssociativeMemory.logsumexp(patterns, sharpness=1e39)
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            assert float(ultra_sharp.energy(patterns[0])) == pytest.approx(-100.0)
            assert jnp.array_equal(
                jax.grad(ultra_sharp.interaction)(
                    jnp.array([1.0, -1.0], dtype=jnp.float32)
                ),
                jnp.array([1.0, 0.0]),
            )

        # Finite 1st and 2nd order gradients across negative, zero, and positive overlaps
        # (including 1 < power < 2 rectified polynomials) and NaN preservation
        poly_frac = PolynomialInteraction(power=1.5, rectified=True)
        for x_val in (-1.0, 0.0, 1.0):
            x = jnp.array([x_val], dtype=jnp.float32)
            g1 = jax.grad(poly_frac)(x)
            g2 = jax.grad(lambda v: jnp.sum(jax.grad(poly_frac)(v)))(x)
            assert jnp.all(jnp.isfinite(g1))
            assert jnp.all(jnp.isfinite(g2))
        assert bool(jnp.isnan(poly_frac(jnp.array([jnp.nan], dtype=jnp.float32))))

        s = jnp.array([1.0, 1.0, -1.0, -1.0])  # exact zero overlap with both rows
        for inter in (
            PolynomialInteraction(power=1.5, rectified=True),
            PolynomialInteraction(power=2.5, rectified=True),
            PolynomialInteraction(power=3, rectified=False),
            LogSumExpInteraction(sharpness=1.5),
        ):
            m = DenseAssociativeMemory(
                jnp.array([[1.0, -1.0, 1.0, -1.0], [-1.0, 1.0, -1.0, 1.0]]),
                jnp.zeros(4),
                inter,
            )
            grads = eqx.filter_grad(lambda mod: mod.energy(s))(m)
            assert jnp.all(jnp.isfinite(grads.patterns))
            assert jnp.all(jnp.isfinite(grads.h))

    def test_interaction_difference_supports_batched_overlaps(self):
        q_plus_1 = jnp.array([[2.0], [-1.5], [0.5]], dtype=jnp.float32)
        q_minus_1 = jnp.array([[0.5], [-3.0], [0.5]], dtype=jnp.float32)
        q_plus_3 = jnp.array(
            [[2.0, -1.0, 0.5], [1.5, 1.5, -2.0], [-0.5, 0.25, 0.75]],
            dtype=jnp.float32,
        )
        q_minus_3 = jnp.array(
            [[0.0, 1.0, -1.5], [-0.5, 1.5, 0.0], [0.5, -0.75, 0.75]],
            dtype=jnp.float32,
        )
        for inter in (
            LogSumExpInteraction(sharpness=1.5),
            LogSumExpInteraction(sharpness=1e39),
            PolynomialInteraction(power=2, rectified=False, scale=0.25),
            PolynomialInteraction(power=3, rectified=True, scale=0.25),
        ):
            for q_p, q_m in ((q_plus_1, q_minus_1), (q_plus_3, q_minus_3)):
                expected = inter(q_p) - inter(q_m)
                actual = inter._difference(q_p, q_m)
                assert actual.shape == expected.shape
                assert jnp.allclose(actual, expected, atol=1e-6)


class TestSamplingEstimationInferenceAndIO:
    """End-to-end integration with sampling, AIS/Exact, PL/ExactMLE, and save/load."""

    @pytest.mark.parametrize(
        'kernel',
        [
            smp.GibbsKernel(temperature=0.0),
            smp.MetropolisKernel(temperature=0.0, stay_prob=0.0),
        ],
    )
    def test_bfloat16_cache_preserves_uphill_flip_cost(self, kernel):
        model = ModernHopfield.logsumexp(jnp.ones((1, 1022), dtype=jnp.bfloat16))
        state = jnp.ones(model.n_spins, dtype=jnp.int8)
        flipped = state.at[0].set(-1)
        cache = model.init_sampler_cache(state)
        assert model.patterns.dtype == jnp.bfloat16
        assert jnp.array_equal(
            model.update_sampler_cache(cache, 0, jnp.int8(-2)),
            model.overlaps(flipped),
        )
        assert float(model.energy(flipped) - model.energy(state)) == pytest.approx(2.0)
        assert float(model.conditional_logit(state, 0)) == pytest.approx(2.0)
        assert float(model.conditional_logit(flipped, 0)) == pytest.approx(2.0)
        recalled = smp.advance_chain(
            model,
            n_steps=12,
            initial_state=state,
            clamp_spins=dict.fromkeys(range(1, model.n_spins), 1),
            kernel=kernel,
            key=jax.random.key(0),
        )
        assert jnp.array_equal(recalled, state)

    def test_exact_boltzmann_sampling_with_cached_gibbs_and_metropolis(self):
        k_p, k_h, k_g, k_m = jax.random.split(jax.random.key(21), 4)
        patterns = 0.5 * jax.random.normal(k_p, (3, 4), dtype=jnp.float32)
        h = 0.2 * jax.random.normal(k_h, (4,), dtype=jnp.float32)
        dam = DenseAssociativeMemory(patterns, h, LogSumExpInteraction(sharpness=0.8))

        m_exact, corr_exact = est.moments(dam)
        for sampler, key in (
            (smp.Gibbs(n_samples=3000, burn_in=100, thinning=2, n_chains=10), k_g),
            (
                smp.Metropolis(
                    n_samples=3000, burn_in=100, thinning=2, n_chains=10, stay_prob=0.1
                ),
                k_m,
            ),
        ):
            samples = jxs.sample(dam, sampler, key=key)
            assert jnp.max(jnp.abs(jnp.mean(samples, axis=0) - m_exact)) < 0.06
            assert jnp.max(jnp.abs(second_moments(samples) - corr_exact)) < 0.06

    def test_superlinear_capacity_retrieval_at_zero_temperature(self):
        # P = 48 patterns on N = 24 spins (alpha = 2.0 > Hebb's 0.138 and KS's 1.0)
        k_pat, k_lse, k_poly = jax.random.split(jax.random.key(77), 3)
        patterns = jax.random.choice(
            k_pat, jnp.array([-1, 1], dtype=jnp.int8), shape=(48, 24)
        )
        pf = patterns.astype(jnp.float32)

        # Pairwise Hebb fails completely at P = 2N
        hebb = jxs.fit(patterns, jxs.Hebb()).model
        hebb_stable = int(jnp.sum(jnp.all(jnp.sign(pf @ hebb.J.T) == pf, axis=1)))
        assert hebb_stable < 24

        # Both LogSumExp and high-order Polynomial DAM stabilize all 48 patterns
        # and retrieve corrupted memories at T = 0
        target = patterns[0]
        corrupted = target.at[jnp.array([1, 7, 15])].multiply(-1)
        for dam, key in (
            (DenseAssociativeMemory.logsumexp(patterns, sharpness=2.0), k_lse),
            (
                DenseAssociativeMemory.polynomial(patterns, power=6, rectified=True),
                k_poly,
            ),
        ):
            logits = jax.vmap(dam.conditional_logits)(patterns)
            assert bool(jnp.all(jnp.sign(logits) == pf))

            recalled = smp.advance_chain(
                dam,
                n_steps=10,
                kernel=smp.GibbsKernel(temperature=0.0),
                initial_state=corrupted,
                key=key,
            )
            assert jnp.array_equal(recalled, target)

    def test_exact_ais_and_prototype_training_via_fit(self):
        k_true, k_samp, k_ais, k_init = jax.random.split(jax.random.key(88), 4)
        true_dam = DenseAssociativeMemory.random(
            5, 3, LogSumExpInteraction(sharpness=1.0), pattern_scale=0.6, key=k_true
        )
        # Exact vs AIS log_partition (under x64 for float64 accumulation)
        with jax.enable_x64():
            exact_lz = float(jxs.log_partition(true_dam, est.Exact()).log_z)
            ais_res = jxs.log_partition(
                true_dam,
                est.AIS(n_chains=128, n_betas=40, n_sweeps_per_beta=1),
                key=k_ais,
            )
        assert abs(float(ais_res.log_z) - exact_lz) < 0.25

        # Sample data and train prototypes with Pseudolikelihood and ExactMLE
        X = jxs.sample(
            true_dam,
            smp.Gibbs(n_samples=600, burn_in=50, thinning=2, n_chains=6),
            key=k_samp,
        )
        init = DenseAssociativeMemory.random(
            5, 3, LogSumExpInteraction(sharpness=1.0), pattern_scale=0.3, key=k_init
        )
        init_nll = float(jxs.nll(X, init))

        pl_res = jxs.fit(
            X,
            inf.Pseudolikelihood(
                penalty=inf.Penalty(l2=1e-2),
                solver=inf.LBFGS(max_steps=40),
            ),
            init_model=init,
        )
        assert isinstance(pl_res.model, DenseAssociativeMemory)
        assert float(jxs.nll(X, pl_res.model)) < init_nll - 0.1

        exact_res = jxs.fit(
            X,
            inf.ExactMLE(
                penalty=inf.Penalty(l2=1e-2),
                solver=inf.LBFGS(max_steps=30),
            ),
            init_model=init,
        )
        assert isinstance(exact_res.model, DenseAssociativeMemory)
        assert float(jxs.nll(X, exact_res.model)) < init_nll - 0.1

    def test_save_and_load_builtin_and_custom_interactions(self, tmp_path):
        patterns = jnp.array(
            [[1.0, -1.0, 1.0, -1.0], [1.0, 1.0, -1.0, -1.0]], dtype=jnp.float32
        )
        h = jnp.array([0.1, -0.2, 0.3, -0.4], dtype=jnp.float32)

        # Built-in interactions support zero-template save/load
        for idx, model in enumerate(
            (
                DenseAssociativeMemory.polynomial(
                    patterns, power=4, rectified=True, h=h
                ),
                DenseAssociativeMemory.polynomial(
                    patterns, power=2, rectified=False, scale=0.25, h=h
                ),
                DenseAssociativeMemory.logsumexp(patterns, sharpness=2.5, h=h),
            )
        ):
            path = tmp_path / f'dam_builtin_{idx}.jxs'
            jxs.save(path, model)
            reloaded = jxs.load(path)
            assert type(reloaded) is DenseAssociativeMemory
            assert jnp.array_equal(reloaded.patterns, model.patterns)
            assert jnp.array_equal(reloaded.h, model.h)
            assert repr(reloaded.interaction) == repr(model.interaction)

        # Custom trainable eqx.Module interaction round-trips via like=...
        custom_inter = _TrainableSoftplusInteraction(
            jnp.array([0.3, 0.9], dtype=jnp.float32)
        )
        custom_model = DenseAssociativeMemory(patterns, h, custom_inter)
        custom_path = tmp_path / 'dam_custom.jxs'
        jxs.save(custom_path, custom_model)
        template = DenseAssociativeMemory.zeros(
            4,
            2,
            _TrainableSoftplusInteraction(jnp.zeros((2,), dtype=jnp.float32)),
        )
        reloaded_custom = jxs.load(custom_path, like=template)
        assert jnp.array_equal(reloaded_custom.patterns, custom_model.patterns)
        assert jnp.array_equal(reloaded_custom.interaction.weight, custom_inter.weight)

        # Plain callable interaction round-trips via like=...
        def custom_fn(q: jnp.ndarray) -> jnp.ndarray:
            return jnp.sum(jnp.cosh(0.1 * q))

        fn_model = DenseAssociativeMemory(patterns, h, custom_fn)
        fn_path = tmp_path / 'dam_fn.jxs'
        jxs.save(fn_path, fn_model)
        reloaded_fn = jxs.load(
            fn_path, like=DenseAssociativeMemory.zeros(4, 2, custom_fn)
        )
        assert jnp.array_equal(reloaded_fn.patterns, fn_model.patterns)
        assert jnp.allclose(
            reloaded_fn.energy(patterns[0]), fn_model.energy(patterns[0])
        )

        # Corrupted float / optional_float metadata in archives is rejected cleanly
        buf = io.BytesIO()
        jxs.save(
            buf,
            DenseAssociativeMemory.polynomial(
                patterns, power=3, rectified=True, scale=0.5, h=h
            ),
        )
        raw_bytes = buf.getvalue()
        for field_name, bad_val in (
            ('power', True),
            ('power', 0.5),
            ('scale', 'bad'),
            ('scale', -1.0),
        ):
            with zipfile.ZipFile(io.BytesIO(raw_bytes), 'r') as zf_in:
                meta = json.loads(zf_in.read('metadata.json'))
                meta['root']['params']['interaction']['params'][field_name] = bad_val
                out = io.BytesIO()
                with zipfile.ZipFile(out, 'w') as zf_out:
                    zf_out.writestr('metadata.json', json.dumps(meta))
                    for entry in zf_in.namelist():
                        if entry != 'metadata.json':
                            zf_out.writestr(entry, zf_in.read(entry))
                out.seek(0)
                with pytest.raises((ValueError, TypeError)):
                    jxs.load(out)
