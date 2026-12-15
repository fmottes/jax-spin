"""Tests for zero-temperature (T = 0) dynamics across Gibbs, Metropolis, and Kinetic models."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jax_spin as jxs
from jax_spin import inference as inf
from jax_spin import models
from jax_spin import sampling as smp
from jax_spin.models._validation import gibbs_plus_prob


class TestZeroTemperatureEquilibrium:
    """Zero-temperature Gibbs and Metropolis dynamics on EnergyModel instances."""

    @pytest.mark.parametrize(
        'kernel',
        [
            smp.GibbsKernel(temperature=0.0, sweep_units=True, update='sequential'),
            smp.GibbsKernel(temperature=0.0, sweep_units=False, update='sequential'),
            smp.MetropolisKernel(temperature=0.0, sweep_units=True, stay_prob=0.0),
            smp.MetropolisKernel(temperature=0.0, sweep_units=True, stay_prob=0.1),
            smp.MetropolisKernel(temperature=0.0, sweep_units=False, stay_prob=0.0),
        ],
    )
    def test_energy_is_monotonically_nonincreasing_on_dense_ising(self, kernel):
        k_model, k_init, k_run = jax.random.split(jax.random.key(0), 3)
        model = models.Ising.random(
            12, coupling_scale=0.5, field_scale=0.4, key=k_model
        )
        s0 = jax.random.choice(k_init, jnp.array([-1, 1], dtype=jnp.int8), shape=(12,))
        traj = smp.advance_chain(
            model,
            n_steps=20,
            kernel=kernel,
            initial_state=s0,
            return_trajectory=True,
            key=k_run,
        )
        energies = model.batch_energy(traj)
        assert jnp.all(jnp.isfinite(energies))
        assert bool(jnp.all(jnp.diff(energies) <= 1e-5))

    def test_block_gibbs_zero_temperature_is_monotone_and_unbiased_on_zero_field(self):
        # Ferromagnetic 4x4 2D lattice (bipartite checkerboard coloring)
        lattice = models.LatticeIsing(
            grid_shape=(4, 4),
            offsets=((0, 1), (1, 0)),
            weights=jnp.array([1.0, 1.0], dtype=jnp.float32),
            h=jnp.full((16,), 0.25, dtype=jnp.float32),
            periodic=True,
        )
        k_init, k_run = jax.random.split(jax.random.key(1))
        s0 = jax.random.choice(k_init, jnp.array([-1, 1], dtype=jnp.int8), shape=(16,))
        traj = smp.advance_chain(
            lattice,
            n_steps=15,
            kernel=smp.GibbsKernel(temperature=0.0, update='block'),
            initial_state=s0,
            return_trajectory=True,
            key=k_run,
        )
        energies = lattice.batch_energy(traj)
        assert bool(jnp.all(jnp.diff(energies) <= 1e-5))

        # Zero-coupling, zero-field lattice stays unbiased 50/50 at T = 0
        flat_lattice = models.LatticeIsing(
            grid_shape=(4, 4),
            offsets=((0, 1), (1, 0)),
            weights=jnp.array([0.0, 0.0], dtype=jnp.float32),
            h=jnp.asarray(0.0, dtype=jnp.float32),
            periodic=True,
        )
        draws = jxs.sample(
            flat_lattice,
            smp.Gibbs(
                n_samples=256, burn_in=2, thinning=1, temperature=0.0, update='block'
            ),
            key=jax.random.key(2),
        )
        assert abs(float(jnp.mean(draws))) < 0.15

    def test_zero_field_tie_breaking_gibbs_and_metropolis(self):
        zero_model = models.Ising.zeros(8)

        # Single-chain and multi-chain batched Gibbs both break 0-logit ties 50/50
        for n_chains in (1, 4):
            samples = jxs.sample(
                zero_model,
                smp.Gibbs(
                    n_samples=512,
                    burn_in=2,
                    thinning=1,
                    n_chains=n_chains,
                    temperature=0.0,
                ),
                key=jax.random.key(10 + n_chains),
            )
            assert samples.dtype == jnp.int8
            assert abs(float(jnp.mean(samples))) < 0.12

        # Metropolis accepts all delta_E == 0 eligible moves at T = 0
        rate_flat = smp.acceptance_rate(
            zero_model,
            n_steps=100,
            temperature=0.0,
            stay_prob=0.0,
            key=jax.random.key(20),
        )
        assert float(rate_flat) == pytest.approx(1.0)

        # Metropolis rejects all uphill moves at a strict ground state
        ground = models.Ising(
            J=jnp.zeros((6, 6), dtype=jnp.float32),
            h=jnp.ones(6, dtype=jnp.float32),
        )
        all_up = jnp.ones(6, dtype=jnp.int8)
        rate_min = smp.acceptance_rate(
            ground,
            n_steps=50,
            initial_state=all_up,
            temperature=0.0,
            stay_prob=0.0,
            key=jax.random.key(21),
        )
        assert float(rate_min) == 0.0
        final = smp.advance_chain(
            ground,
            n_steps=20,
            kernel=smp.MetropolisKernel(temperature=0.0, stay_prob=0.0),
            initial_state=all_up,
            key=jax.random.key(22),
        )
        assert jnp.array_equal(final, all_up)

    def test_exact_hopfield_attractor_and_cued_retrieval(self):
        k_pat, k_async, k_batch, k_metro = jax.random.split(jax.random.key(33), 4)
        patterns = jax.random.choice(
            k_pat, jnp.array([-1, 1], dtype=jnp.int8), shape=(4, 24)
        )
        model = jxs.fit(patterns, jxs.Storkey()).model

        # Corrupt 5 spins of pattern 0 and retrieve with zero-T Gibbs
        target = patterns[0]
        corrupted = target.at[jnp.array([2, 6, 11, 17, 21])].multiply(-1)
        recalled = smp.advance_chain(
            model,
            n_steps=15,
            kernel=smp.GibbsKernel(temperature=0.0),
            initial_state=corrupted,
            key=k_async,
        )
        assert jnp.array_equal(recalled, target)

        # Batched multi-chain retrieval via sample() (exercises batched site updates)
        init_batch = jnp.stack([corrupted, patterns[1], patterns[2], patterns[3]])
        chains = jxs.sample(
            model,
            smp.Gibbs(
                n_samples=16,
                burn_in=15,
                thinning=1,
                n_chains=4,
                temperature=0.0,
            ),
            initial_state=init_batch,
            return_chains=True,
            key=k_batch,
        )
        assert jnp.array_equal(chains[0, -1], target)
        for idx in range(1, 4):
            assert jnp.array_equal(chains[idx, -1], patterns[idx])

        # Cued retrieval with Metropolis at T = 0 holds clamped spins fixed
        cue = {i: int(target[i]) for i in range(6)}
        metro_samples = jxs.sample(
            model,
            smp.Metropolis(
                n_samples=16,
                burn_in=20,
                thinning=1,
                n_chains=4,
                temperature=0.0,
                stay_prob=0.0,
            ),
            initial_state=corrupted,
            clamp_spins=cue,
            key=k_metro,
        )
        assert jnp.all(metro_samples == target[None, :])

    def test_spec_normalization_and_mle_rejection(self):
        assert hash(smp.GibbsKernel(temperature=jnp.array(0.0))) == hash(
            smp.GibbsKernel(temperature=0.0)
        )
        assert hash(smp.Metropolis(temperature=jnp.array(0.0))) == hash(
            smp.Metropolis(temperature=0.0)
        )
        with pytest.raises(ValueError, match='temperature == 1.0'):
            inf.MLE(sampler=smp.Gibbs(temperature=0.0))

        # 0D boolean arrays are rejected across temperature and stay_prob validators
        for bad_bool in (jnp.array(False), np.array(True)):
            with pytest.raises(ValueError, match='temperature'):
                smp.GibbsKernel(temperature=bad_bool)  # type: ignore[arg-type]
            with pytest.raises(ValueError, match='temperature'):
                smp.Metropolis(temperature=bad_bool)  # type: ignore[arg-type]
            with pytest.raises(TypeError, match='stay_prob'):
                smp.Metropolis(stay_prob=bad_bool)  # type: ignore[arg-type]

    def test_gibbs_plus_prob_exact_limits_and_sparse_lowrank_zero_temp(self):
        pos_inf = jnp.asarray(jnp.inf, dtype=jnp.float32)
        neg_inf = jnp.asarray(-jnp.inf, dtype=jnp.float32)
        logits = jnp.array(
            [1.0, -1.0, 0.0, -0.0, jnp.inf, -jnp.inf, jnp.nan], dtype=jnp.float32
        )
        probs = gibbs_plus_prob(logits, pos_inf)
        assert jnp.array_equal(probs[:6], jnp.array([1.0, 0.0, 0.5, 0.5, 1.0, 0.0]))
        assert bool(jnp.isnan(probs[6]))
        # Negative infinity is not misclassified as T -> 0+ (beta = +inf)
        assert (
            float(gibbs_plus_prob(jnp.asarray(1.0, dtype=jnp.float32), neg_inf)) == 0.0
        )

        # Sparse (block + sequential) and LowRankSparseIsing (cached) stay monotone at T=0
        k = jax.random.key(77)
        sparse = models.SparseIsing.from_edges(
            8, np.array([[0, 1], [1, 2], [2, 3], [4, 5]]), [0.6, -0.5, 0.4, 0.8]
        )
        lowrank = models.LowRankSparseIsing(
            U=jax.random.normal(k, (8, 2)), d=jnp.array([0.5, -0.3]), h=jnp.zeros(8)
        )
        for model, kernel in (
            (sparse, smp.GibbsKernel(temperature=0.0, update='block')),
            (sparse, smp.MetropolisKernel(temperature=0.0, stay_prob=0.0)),
            (lowrank, smp.GibbsKernel(temperature=0.0, update='sequential')),
            (lowrank, smp.MetropolisKernel(temperature=0.0, stay_prob=0.0)),
        ):
            traj = smp.advance_chain(
                model, n_steps=10, kernel=kernel, return_trajectory=True, key=k
            )
            energies = model.batch_energy(traj)
            assert jnp.all(jnp.isfinite(energies))
            assert bool(jnp.all(jnp.diff(energies) <= 1e-5))

        # All-clamped acceptance_rate at T = 0 returns 0.0 cleanly
        all_clamped = dict.fromkeys(range(sparse.n_spins), 1)
        ar = smp.acceptance_rate(
            sparse, n_steps=5, temperature=0.0, clamp_spins=all_clamped, key=k
        )
        assert float(ar) == 0.0


class TestZeroTemperatureKinetic:
    """Zero-temperature synchronous dynamics on KineticModel instances."""

    def test_synchronous_hopfield_retrieval_and_clamping(self):
        k_pat, k_step, k_evolve = jax.random.split(jax.random.key(44), 3)
        patterns = jax.random.choice(
            k_pat, jnp.array([-1, 1], dtype=jnp.int8), shape=(4, 24)
        )
        hopfield = jxs.fit(patterns, jxs.KanterSompolinsky()).model
        kinetic = models.KineticIsing(J=hopfield.J, h=hopfield.h)

        target = patterns[0]
        corrupted = target.at[jnp.array([1, 5, 10, 14])].multiply(-1)

        # Single step and multi-step synchronous rollout recover exact pattern
        next_s = kinetic.step(corrupted, temperature=0.0, key=k_step)
        assert next_s.dtype == jnp.int8
        traj = jxs.evolve(
            kinetic,
            n_steps=8,
            initial_state=corrupted,
            temperature=0.0,
            key=k_evolve,
        )
        assert jnp.array_equal(traj[-1], target)

        # Clamped spins remain strictly fixed
        flipped_cue = {0: -int(target[0]), 3: -int(target[3])}
        clamped_traj = jxs.evolve(
            kinetic,
            n_steps=5,
            initial_state=target,
            clamp_spins=flipped_cue,
            temperature=0.0,
            key=k_evolve,
        )
        assert bool(jnp.all(clamped_traj[:, 0] == flipped_cue[0]))
        assert bool(jnp.all(clamped_traj[:, 3] == flipped_cue[3]))

    def test_kinetic_zero_field_tie_breaking_at_exact_zero_temperature(self):
        model = models.KineticIsing.zeros(4, dtype=jnp.float16)
        state = jnp.ones((256, 4), dtype=jnp.int8)
        key = jax.random.key(9)
        steps = model.step(state, temperature=0.0, key=key)
        assert jnp.array_equal(steps == 1, jax.random.bernoulli(key, 0.5, state.shape))
        rollouts = jxs.evolve(
            model, 1, initial_state=state, n_trajectories=256, temperature=0.0, key=key
        )
        assert abs(float(rollouts[:, -1].mean())) < 0.2

        # KineticModel.step at T = 0 works cleanly under jax.jit
        jit_step = jax.jit(lambda s, k: model.step(s, temperature=0.0, key=k))
        assert jnp.array_equal(jit_step(state, key), steps)
