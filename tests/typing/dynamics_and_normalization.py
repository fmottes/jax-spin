"""Type checks for sampler-specific options and normalizer results."""

from typing import assert_type

import jax
import jax.numpy as jnp

import jax_spin as jxs
from jax_spin import estimation as est
from jax_spin import models
from jax_spin import sampling as smp


def check(
    equilibrium: models.Ising, kinetic: models.KineticIsing, X: jnp.ndarray
) -> None:
    key = jax.random.key(0)
    assert_type(jxs.sample(equilibrium, key=key), jnp.ndarray)
    assert_type(
        jxs.sample(
            equilibrium,
            smp.Gibbs(temperature=2.0, sweep_units=True, update='auto'),
            key=key,
        ),
        jnp.ndarray,
    )
    assert_type(
        jxs.sample(
            equilibrium,
            smp.Metropolis(temperature=2.0, stay_prob=0.0),
            key=key,
        ),
        jnp.ndarray,
    )
    assert_type(
        smp.acceptance_rate(equilibrium, temperature=2.0, stay_prob=0.0, key=key),
        jnp.ndarray,
    )
    assert_type(smp.advance_chain(equilibrium, key=key), jnp.ndarray)
    assert_type(smp.evolve(kinetic, key=key), jnp.ndarray)
    pt = jxs.sample(
        equilibrium, smp.ParallelTempering(), return_all_replicas=True, key=key
    )
    assert_type(pt, smp.PTResult)
    assert_type(jxs.log_partition(equilibrium), est.ExactLogZResult)
    assert_type(jxs.log_partition(equilibrium, key=key), est.ExactLogZResult)
    assert_type(jxs.log_partition(equilibrium, est.AIS(), key=key), est.AISResult)
    assert_type(est.log_partition_from_pt(pt, block_size=4, key=key), est.PTLogZResult)
    assert_type(jxs.log_prob(X, equilibrium), jnp.ndarray)
    assert_type(jxs.nll(X, equilibrium), jnp.ndarray)
    assert_type(jxs.log_transition_prob(X, kinetic), jnp.ndarray)
    assert_type(jxs.log_transition_prob(X, kinetic, next_states=X), jnp.ndarray)
    assert_type(jxs.transition_nll(X, kinetic, next_states=X), jnp.ndarray)
    jxs.sample(equilibrium, smp.Gibbs(), return_all_replicas=True, key=key)  # type: ignore[call-overload]
    jxs.sample(equilibrium, smp.ParallelTempering(), return_chains=True, key=key)  # type: ignore[call-overload]
    jxs.evolve(equilibrium, key=key)  # type: ignore[arg-type]
    smp.advance_chain(kinetic, key=key)  # type: ignore[arg-type]
    jxs.nll(X, kinetic)  # type: ignore[arg-type]
    jxs.log_transition_prob(X, equilibrium)  # type: ignore[arg-type]
    jxs.transition_nll(X, kinetic, X)  # type: ignore[call-arg]
    jxs.log_partition(pt)  # type: ignore[call-overload]
    est.log_partition_from_pt(pt, key=key)  # type: ignore[call-overload]
