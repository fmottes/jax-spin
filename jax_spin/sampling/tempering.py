"""Parallel Tempering (Replica Exchange) MCMC for binary energy-based models."""

from dataclasses import dataclass
from typing import cast

import equinox as eqx
import jax
import jax.numpy as jnp

from jax_spin.models import EnergyModel, Independent, Interpolated
from jax_spin.models._validation import validate_nonneg_int, validate_positive_int
from jax_spin.sampling._coloring import Coloring
from jax_spin.sampling._utils import (
    acc_float_dtype,
    base_log_partition,
    resolve_betas,
    validate_initial_state_batch,
)
from jax_spin.sampling.gibbs import _gibbs_advance, _resolve_gibbs_coloring
from jax_spin.sampling.specs import GibbsUpdateMode


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class PTResult:
    r"""Result of Parallel Tempering (Replica Exchange) sampling.

    Attributes:
        samples (jnp.ndarray): Collected spin configurations. Shape
            ``(n_samples, n_spins)`` for the target replica
            (``betas[-1] == 1.0``) when ``return_all_replicas=False``, or
            ``(n_betas, n_samples, n_spins)`` when ``return_all_replicas=True``.
        final_states (jnp.ndarray): Final spin configurations of all replicas
            at the end of the sampling phase, shape ``(n_betas, n_spins)``.
        swap_rates (jnp.ndarray): Empirical Metropolis swap acceptance rates
            for each adjacent pair ``(k, k + 1)`` during the sampling phase,
            shape ``(n_betas - 1,)``.
        betas (jnp.ndarray): Inverse-temperature ladder of shape
            ``(n_betas,)``.
        delta_energies (jnp.ndarray): Energy differences
            :math:`\Delta H(s) = H_1(s) - H_0(s)` recorded across all replicas
            at every collected sample, shape ``(n_betas, n_samples)``.
        base_log_z (jnp.ndarray): Exact scalar log-partition function of the
            ``base`` model at :math:`\beta = 0`, enabling zero-recompute
            :func:`~jax_spin.estimation.log_partition_from_pt` calls.
    """

    samples: jnp.ndarray
    final_states: jnp.ndarray
    swap_rates: jnp.ndarray
    betas: jnp.ndarray
    delta_energies: jnp.ndarray
    base_log_z: jnp.ndarray

    def __repr__(self) -> str:
        n_betas = self.betas.shape[-1]
        n_samples = self.delta_energies.shape[-1]
        n_spins = self.final_states.shape[-1]
        batch = f'batch_shape={self.betas.shape[:-1]}, ' if self.betas.ndim > 1 else ''
        swap_str = (
            '<traced>'
            if isinstance(self.swap_rates, jax.core.Tracer)
            else f'{float(jnp.mean(self.swap_rates)):.3f}'
        )
        return (
            f'PTResult({batch}n_betas={n_betas}, n_samples={n_samples}, n_spins={n_spins}, '
            f'samples_shape={self.samples.shape}, mean_swap_rate={swap_str})'
        )


@eqx.filter_jit
def _run_pt(
    base: Independent,
    model: EnergyModel,
    init_states: jnp.ndarray,
    betas: jnp.ndarray,
    key: jnp.ndarray,
    coloring: Coloring | None,
    n_samples: int,
    burn_in: jnp.ndarray,
    thinning: jnp.ndarray,
    n_sweeps_per_round: jnp.ndarray,
    return_all_replicas: bool,
    sweep_units: bool,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Run burn-in and sampling phases of parallel tempering in a single loop."""
    n_betas = betas.shape[0]
    n_spins = init_states.shape[1]
    acc_dtype = betas.dtype
    delta_betas = jnp.diff(betas)
    replica_indices = jnp.arange(n_betas, dtype=jnp.int32)
    pair_indices = jnp.arange(n_betas - 1, dtype=jnp.int32)
    is_clamped = jnp.zeros(n_spins, dtype=jnp.bool_)
    unit_beta = jnp.asarray(1.0, dtype=acc_dtype)

    def _local_update(
        state: jnp.ndarray, beta: jnp.ndarray, replica_key: jnp.ndarray
    ) -> jnp.ndarray:
        interp = Interpolated(base, model, beta)
        next_state, _ = _gibbs_advance(
            interp,
            state,
            is_clamped,
            unit_beta,
            n_sweeps_per_round,
            replica_key,
            sweep_units=sweep_units,
            coloring=coloring,
        )
        return next_state

    def _pt_round(
        states: jnp.ndarray,
        round_idx: jnp.ndarray,
        round_key: jnp.ndarray,
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        key_gibbs, key_swap = jax.random.split(round_key)
        gibbs_keys = jax.random.split(key_gibbs, n_betas)
        states = cast(
            jnp.ndarray, eqx.filter_vmap(_local_update)(states, betas, gibbs_keys)
        )
        delta_h = model.batch_energy(states).astype(acc_dtype) - base.batch_energy(
            states
        ).astype(acc_dtype)

        log_alpha = delta_betas * (delta_h[1:] - delta_h[:-1])
        u = jax.random.uniform(key_swap, shape=(n_betas - 1,), dtype=acc_dtype)
        if n_betas == 2:
            pair_mask = jnp.ones((1,), dtype=bool)
        else:
            parity = round_idx % 2
            pair_mask = (pair_indices % 2) == parity

        accepted = pair_mask & (u < jnp.exp(jnp.minimum(log_alpha, 0.0)))

        swap_with_right = jnp.concatenate([accepted, jnp.array([False])])
        swap_with_left = jnp.concatenate([jnp.array([False]), accepted])
        perm = (
            replica_indices
            + swap_with_right.astype(jnp.int32)
            - swap_with_left.astype(jnp.int32)
        )
        states = states[perm]
        delta_h = delta_h[perm]
        return states, delta_h, accepted, pair_mask

    total_rounds = burn_in + jnp.asarray(n_samples, dtype=jnp.int32) * thinning
    sample_shape = (
        (n_samples, n_betas, n_spins) if return_all_replicas else (n_samples, n_spins)
    )
    init_samples = jnp.empty(sample_shape, dtype=init_states.dtype)
    init_delta_h = jnp.empty((n_samples, n_betas), dtype=acc_dtype)
    init_accepted = jnp.zeros((n_betas - 1,), dtype=jnp.int32)
    init_proposed = jnp.zeros((n_betas - 1,), dtype=jnp.int32)

    def _round_body(
        round_idx: jnp.ndarray,
        carry: tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray],
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        st, acc_total, prop_total, samples_buf, dh_buf = carry
        r_key = jax.random.fold_in(key, round_idx)
        st, delta_h, accepted, pair_mask = _pt_round(st, round_idx, r_key)

        is_sampling = round_idx >= burn_in
        acc_total = acc_total + jnp.where(is_sampling, accepted.astype(jnp.int32), 0)
        prop_total = prop_total + jnp.where(is_sampling, pair_mask.astype(jnp.int32), 0)

        post_burn = round_idx - burn_in
        should_record = is_sampling & (((post_burn + 1) % thinning) == 0)
        write_idx = post_burn // thinning
        recorded_state = st if return_all_replicas else st[-1]

        samples_buf, dh_buf = jax.lax.cond(
            should_record,
            lambda bufs: (
                bufs[0].at[write_idx].set(recorded_state),
                bufs[1].at[write_idx].set(delta_h),
            ),
            lambda bufs: bufs,
            (samples_buf, dh_buf),
        )
        return st, acc_total, prop_total, samples_buf, dh_buf

    final_states, total_accepted, total_proposed, raw_samples, raw_delta_h = (
        jax.lax.fori_loop(
            jnp.asarray(0, dtype=jnp.int32),
            total_rounds,
            _round_body,
            (init_states, init_accepted, init_proposed, init_samples, init_delta_h),
        )
    )

    samples = jnp.swapaxes(raw_samples, 0, 1) if return_all_replicas else raw_samples
    delta_energies = raw_delta_h.T
    swap_rates = jnp.where(
        total_proposed > 0,
        total_accepted.astype(acc_dtype)
        / jnp.maximum(total_proposed, 1).astype(acc_dtype),
        jnp.asarray(0.0, dtype=acc_dtype),
    )
    return samples, final_states, swap_rates, delta_energies


def _parallel_tempering(
    model: EnergyModel,
    *,
    base: Independent | None = None,
    betas: jnp.ndarray | None = None,
    n_betas: int = 16,
    n_samples: int = 500,
    burn_in: int = 200,
    thinning: int = 1,
    n_sweeps_per_round: int = 1,
    initial_state: jnp.ndarray | None = None,
    return_all_replicas: bool = False,
    sweep_units: bool = True,
    update: GibbsUpdateMode = 'auto',
    key: jnp.ndarray,
) -> PTResult:
    r"""Sample from a binary energy model using Parallel Tempering (Replica Exchange).

    Runs :math:`K = \text{len}(\beta)` coupled replicas along the thermodynamic
    bridge :math:`H_\beta(s) = (1 - \beta) H_0(s) + \beta H_1(s)` connecting a
    tractable ``base`` distribution (:math:`\beta = 0`) to the target ``model``
    (:math:`\beta = 1`). Each round performs vectorized local Gibbs updates
    followed by an alternating even/odd adjacent-replica Metropolis-Hastings
    swap sweep with exact log-acceptance

    .. math::
        \log \alpha_{k, k+1} = (\beta_{k+1} - \beta_k)\,
            \big(\Delta H(s_{k+1}) - \Delta H(s_k)\big),
        \qquad \Delta H(s) = H_1(s) - H_0(s).

    Args:
        model (EnergyModel): Target binary energy-based model.
        base (Independent | None, optional): Tractable base
            distribution at ``beta = 0``. If ``None`` (default), uses the
            uniform independent model ``Independent(jnp.zeros(n_spins))``.
        betas (jnp.ndarray | None, optional): Custom 1D non-decreasing
            inverse-temperature ladder of length ``>= 2`` starting at ``0.0``
            and ending at ``1.0``. If ``None``, uses
            ``jnp.linspace(0.0, 1.0, n_betas)``.
        n_betas (int, optional): Number of linear ladder points when ``betas``
            is ``None``. Must be ``>= 2``. Default is ``16``.
        n_samples (int, optional): Number of post-burn-in samples to collect.
            Must be ``>= 1``. Default is ``500``.
        burn_in (int, optional): Number of burn-in PT rounds before collecting
            samples. Must be ``>= 0``. Default is ``200``.
        thinning (int, optional): Number of PT rounds between consecutive
            collected samples. Must be ``>= 1``. Default is ``1``.
        n_sweeps_per_round (int, optional): Number of Gibbs steps (or full
            random-permutation sweeps when ``sweep_units=True``) per replica
            in each PT round. Must be ``>= 1``. Default is ``1``.
        initial_state (jnp.ndarray | None, optional): Optional initial spin
            configuration with values in ``{-1, +1}``. If ``None``, initialized
            by iid draws from ``base``. If 1D with shape ``(n_spins,)``,
            broadcast to all ``n_betas`` replicas. If 2D with shape
            ``(n_betas, n_spins)``, each replica gets its own initial state.
        return_all_replicas (bool, optional): If ``False`` (default),
            ``PTResult.samples`` contains only the target replica
            (``betas[-1] == 1.0``) with shape ``(n_samples, n_spins)``. If
            ``True``, returns all replicas with shape
            ``(n_betas, n_samples, n_spins)``.
        sweep_units (bool, optional): Whether ``n_sweeps_per_round`` counts
            full random-permutation sweeps over all spins (``True``, default)
            or single-site updates (``False``).
        update (GibbsUpdateMode, optional): Site update schedule for local Gibbs
            sweeps: ``"auto"`` (default), ``"sequential"``, or ``"block"``.
        key (jnp.ndarray): JAX PRNG key (required, keyword-only).

    Returns:
        PTResult: Dataclass containing ``samples``, ``final_states``,
        ``swap_rates``, ``betas``, ``delta_energies``, and ``base_log_z``.

    Raises:
        ValueError: If any schedule, count, model-size, or ``initial_state``
            argument is invalid.
    """
    n_samples_int = validate_positive_int(n_samples, 'n_samples')
    burn_in_int = validate_nonneg_int(burn_in, 'burn_in')
    thinning_int = validate_positive_int(thinning, 'thinning')
    n_sweeps_int = validate_positive_int(n_sweeps_per_round, 'n_sweeps_per_round')

    acc_dtype = acc_float_dtype()

    if base is None:
        base = Independent(jnp.zeros(model.n_spins, dtype=acc_dtype))
    elif base.n_spins != model.n_spins:
        raise ValueError(
            f'base and model must have the same number of spins, '
            f'got {base.n_spins} and {model.n_spins}'
        )

    betas_arr = resolve_betas(betas, n_betas, acc_dtype)
    k_betas = betas_arr.shape[0]

    key_init, key_run = jax.random.split(key)
    if initial_state is None:
        init_states = base.sample(k_betas, key=key_init).astype(jnp.int8)
    else:
        init_states = validate_initial_state_batch(
            initial_state, n_batch=k_betas, n_spins=model.n_spins, batch_name='n_betas'
        )

    coloring = _resolve_gibbs_coloring(model, update=update, sweep_units=sweep_units)
    samples, final_states, swap_rates, delta_energies = _run_pt(
        base,
        model,
        init_states,
        betas_arr,
        key_run,
        coloring,
        n_samples_int,
        jnp.asarray(burn_in_int, dtype=jnp.int32),
        jnp.asarray(thinning_int, dtype=jnp.int32),
        jnp.asarray(n_sweeps_int, dtype=jnp.int32),
        return_all_replicas,
        sweep_units,
    )

    return PTResult(
        samples=samples,
        final_states=final_states,
        swap_rates=swap_rates,
        betas=betas_arr,
        delta_energies=delta_energies,
        base_log_z=base_log_partition(base, acc_dtype),
    )
