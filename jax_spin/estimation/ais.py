"""Annealed Importance Sampling (AIS) for log-partition function estimation."""

from dataclasses import dataclass
from typing import cast

import equinox as eqx
import jax
import jax.numpy as jnp

from jax_spin.estimation._utils import _bootstrap_lse_std, _warn_if_float32
from jax_spin.models import EnergyModel, Independent, Interpolated
from jax_spin.models._validation import validate_positive_int
from jax_spin.sampling._coloring import Coloring
from jax_spin.sampling._utils import (
    acc_float_dtype,
    base_log_partition,
    resolve_betas,
    validate_betas_spec,
    validate_update_mode,
)
from jax_spin.sampling.gibbs import _gibbs_advance, _resolve_gibbs_coloring
from jax_spin.sampling.specs import GibbsUpdateMode


@dataclass(frozen=True, eq=False)
class AIS:
    """Configuration for Annealed Importance Sampling log-partition estimation.

    Passed as ``method`` to :func:`jax_spin.estimation.log_partition`.

    Attributes:
        n_betas: Number of linearly spaced inverse temperatures when ``betas`` is ``None``.
        betas: Optional custom 1D non-decreasing inverse-temperature schedule of
            length ``>= 2`` starting at ``0.0`` and ending at ``1.0``.
        base: Optional tractable :class:`~jax_spin.models.Independent` at
            ``beta = 0``. Defaults to uniform independent spins.
        n_chains: Number of independent AIS chains.
        n_sweeps_per_beta: Number of Gibbs sweeps (or single-site steps when
            ``sweep_units=False``) per intermediate temperature.
        sweep_units: If ``True``, ``n_sweeps_per_beta`` counts full random-permutation
            sweeps over all spins; otherwise single-site updates.
        update: Site update schedule for intermediate Gibbs sweeps: ``"auto"``
            (default), ``"sequential"``, or ``"block"``.
    """

    n_betas: int = 1000
    betas: jnp.ndarray | None = None
    base: Independent | None = None
    n_chains: int = 100
    n_sweeps_per_beta: int = 1
    sweep_units: bool = True
    update: GibbsUpdateMode = 'auto'

    def __post_init__(self) -> None:
        normalized_betas = validate_betas_spec(self.betas, self.n_betas)
        if normalized_betas is not None:
            object.__setattr__(self, 'betas', normalized_betas)
        if self.base is not None and not isinstance(self.base, Independent):
            raise TypeError(
                f'base must be an Independent or None, got {type(self.base).__name__}'
            )
        validate_positive_int(self.n_chains, 'n_chains')
        validate_positive_int(self.n_sweeps_per_beta, 'n_sweeps_per_beta')
        if not isinstance(self.sweep_units, bool):
            raise TypeError(
                f'sweep_units must be a bool, got {type(self.sweep_units).__name__}'
            )
        validate_update_mode(self.update, sweep_units=self.sweep_units, owner='AIS')

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AIS):
            return NotImplemented
        if self.betas is None and other.betas is None:
            schedule_eq = self.n_betas == other.n_betas
        elif self.betas is not None and other.betas is not None:
            schedule_eq = bool(jnp.array_equal(self.betas, other.betas))
        else:
            schedule_eq = False
        base_eq = (self.base is None and other.base is None) or (
            self.base is not None
            and other.base is not None
            and bool(jnp.array_equal(self.base.h, other.base.h))
        )
        return (
            schedule_eq
            and base_eq
            and self.n_chains == other.n_chains
            and self.n_sweeps_per_beta == other.n_sweeps_per_beta
            and self.sweep_units == other.sweep_units
            and self.update == other.update
        )


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class AISResult:
    """Result of Annealed Importance Sampling for log-partition estimation.

    Attributes:
        log_z (jnp.ndarray): Scalar estimate of the log-partition function
            :math:`\\log \\hat{Z}`.
        log_weights (jnp.ndarray): Per-chain log importance weights of shape
            ``(n_chains,)``.
        ess (jnp.ndarray): Absolute effective sample size in
            ``[1, n_chains]``, computed as
            :math:`\\exp(-\\operatorname{logsumexp}(2 \\log \\bar{w}))`.
        log_z_std (jnp.ndarray): Bootstrap standard deviation of ``log_z``
            computed from ``1000`` resamples of ``log_weights``.
    """

    log_z: jnp.ndarray
    log_weights: jnp.ndarray
    ess: jnp.ndarray
    log_z_std: jnp.ndarray

    def __repr__(self) -> str:
        n_chains = self.log_weights.shape[-1]
        if self.log_z.ndim:
            return f'AISResult(batch_shape={self.log_z.shape}, n_chains={n_chains})'
        if isinstance(self.log_z, jax.core.Tracer):
            return f'AISResult(n_chains={n_chains}, log_z=<traced>)'
        return (
            f'AISResult(log_z={float(self.log_z):.4f}, log_z_std={float(self.log_z_std):.4f}, '
            f'ess={float(self.ess):.1f}, n_chains={n_chains})'
        )


@eqx.filter_jit
def _run_ais_chains(
    base: Independent,
    model: EnergyModel,
    init_states: jnp.ndarray,
    betas: jnp.ndarray,
    key: jnp.ndarray,
    coloring: Coloring | None,
    n_sweeps_per_beta: jnp.ndarray,
    sweep_units: bool,
) -> jnp.ndarray:
    """Run ``n_chains`` independent AIS chains and return per-chain log weights."""
    acc_dtype = betas.dtype
    if betas.shape[0] == 2:
        # 2-point schedule [0, 1] is exact single-step importance sampling with
        # no intermediate MCMC transitions.
        return base.batch_energy(init_states).astype(acc_dtype) - model.batch_energy(
            init_states
        ).astype(acc_dtype)

    delta_betas = jnp.diff(betas)
    n_chains = init_states.shape[0]
    n_spins = init_states.shape[1]
    n_transitions = betas.shape[0] - 2
    chain_keys = jax.random.split(key, n_chains)
    is_clamped = jnp.zeros(n_spins, dtype=jnp.bool_)
    unit_beta = jnp.asarray(1.0, dtype=acc_dtype)

    def _single_chain(init_state: jnp.ndarray, chain_key: jnp.ndarray) -> jnp.ndarray:
        step_keys = jax.random.split(chain_key, n_transitions)

        def _scan_step(
            carry: tuple[jnp.ndarray, jnp.ndarray],
            xs: tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray],
        ) -> tuple[tuple[jnp.ndarray, jnp.ndarray], None]:
            state, log_w = carry
            delta_beta, beta_next, step_key = xs
            h0 = base.energy(state).astype(acc_dtype)
            h1 = model.energy(state).astype(acc_dtype)
            log_w = log_w + delta_beta * (h0 - h1)
            interp = Interpolated(base, model, beta_next)
            next_state, _ = _gibbs_advance(
                interp,
                state,
                is_clamped,
                unit_beta,
                n_sweeps_per_beta,
                step_key,
                sweep_units=sweep_units,
                coloring=coloring,
            )
            return (next_state, log_w), None

        (final_state, log_w), _ = jax.lax.scan(
            _scan_step,
            (init_state, jnp.asarray(0.0, dtype=acc_dtype)),
            (delta_betas[:-1], betas[1:-1], step_keys),
        )
        h0_final = base.energy(final_state).astype(acc_dtype)
        h1_final = model.energy(final_state).astype(acc_dtype)
        return log_w + delta_betas[-1] * (h0_final - h1_final)

    return cast(jnp.ndarray, jax.vmap(_single_chain)(init_states, chain_keys))


def _ais_log_partition(
    model: EnergyModel,
    *,
    base: Independent | None = None,
    betas: jnp.ndarray | None = None,
    n_betas: int = 1000,
    n_chains: int = 100,
    n_sweeps_per_beta: int = 1,
    sweep_units: bool = True,
    update: GibbsUpdateMode = 'auto',
    key: jnp.ndarray,
) -> AISResult:
    r"""Estimate the log-partition function via Annealed Importance Sampling.

    Constructs a geometric / thermodynamic path
    :math:`H_\beta(s) = (1 - \beta) H_0(s) + \beta H_1(s)` from a tractable
    ``base`` distribution :math:`p_0(s) \propto \exp(-H_0(s))` to the target
    ``model`` :math:`p_1(s) \propto \exp(-H_1(s))` along an inverse-temperature
    schedule :math:`0 = \beta_0 \le \beta_1 \le \dots \le \beta_T = 1`,
    following Neal (2001) and Salakhutdinov & Murray (2008).

    Args:
        model (EnergyModel): Target binary energy-based model.
        base (Independent | None, optional): Tractable base
            distribution. If ``None`` (default), uses the uniform independent
            model ``Independent(jnp.zeros(model.n_spins))``. To use a
            data-adapted base, fit ``Independent.from_data(X_train)``
            on training data only and pass it explicitly.
        betas (jnp.ndarray | None, optional): Custom 1D non-decreasing schedule
            of length ``>= 2`` with ``betas[0] == 0.0`` and ``betas[-1] == 1.0``.
            If ``None``, uses ``jnp.linspace(0.0, 1.0, n_betas)``.
        n_betas (int, optional): Number of linear schedule points when
            ``betas`` is ``None``. Must be ``>= 2``. Default is ``1000``.
        n_chains (int, optional): Number of independent AIS chains. Must be
            ``>= 1``. Default is ``100``.
        n_sweeps_per_beta (int, optional): Number of Gibbs steps (or sweeps
            when ``sweep_units=True``) per intermediate temperature. Must be
            ``>= 1``. Default is ``1``.
        sweep_units (bool, optional): Whether ``n_sweeps_per_beta`` counts
            full random-permutation sweeps over all spins (``True``, default)
            or single-site updates (``False``).
        update (GibbsUpdateMode, optional): Site update schedule for
            intermediate Gibbs sweeps: ``"auto"`` (default), ``"sequential"``,
            or ``"block"``.
        key (jnp.ndarray): JAX PRNG key (required, keyword-only).

    Returns:
        AISResult: Dataclass containing ``log_z``, ``log_weights``, absolute
        ``ess``, and bootstrap ``log_z_std``.

    Raises:
        ValueError: If ``base.n_spins != model.n_spins``, if ``n_chains < 1``,
            ``n_sweeps_per_beta < 1``, ``n_betas < 2``, or if custom ``betas``
            is not a finite, 1D, non-decreasing schedule starting at ``0`` and
            ending at ``1`` with length ``>= 2``.

    Notes:
        **Jensen's inequality bias:** Each chain produces an unbiased estimator
        of the partition ratio :math:`\mathbb{E}[w] = Z / Z_0`, so
        :math:`\mathbb{E}[\hat{Z}] = Z`. By Jensen's inequality for the concave
        logarithm, :math:`\mathbb{E}[\log \hat{Z}] \le \log Z`. Consequently,
        AIS tends to *underestimate* :math:`\log Z` on average, which makes
        AIS-estimated negative log-likelihoods
        :math:`\mathbb{E}_X[H(s)] + \log \hat{Z}` optimistic (biased downward)
        on average—especially when ``ess`` is small.

        **Numerical precision:** When ``jax.config.jax_enable_x64`` is ``True``,
        weights and reductions are accumulated in ``float64``. Otherwise,
        accumulation uses ``float32`` and a ``UserWarning`` is emitted because
        ``float32`` ``logsumexp`` over long schedules can introduce numerical
        bias.

    References:
        .. [1] Neal, R. M. (2001). "Annealed importance sampling." Statistics
               and Computing, 11(2), 125-139.
        .. [2] Salakhutdinov, R., & Murray, I. (2008). "On the quantitative
               analysis of deep belief networks." Proceedings of the 25th
               International Conference on Machine Learning (ICML), 872-879.
    """
    n_chains_int = validate_positive_int(n_chains, 'n_chains')
    n_sweeps_int = validate_positive_int(n_sweeps_per_beta, 'n_sweeps_per_beta')

    acc_dtype = acc_float_dtype()

    if base is None:
        base = Independent(jnp.zeros(model.n_spins, dtype=acc_dtype))
    elif base.n_spins != model.n_spins:
        raise ValueError(
            f'base and model must have the same number of spins, '
            f'got {base.n_spins} and {model.n_spins}'
        )

    betas_arr = resolve_betas(betas, n_betas, acc_dtype)
    _warn_if_float32('AIS')

    key_init, key_chains, key_boot = jax.random.split(key, 3)
    init_states = base.sample(n_chains_int, key=key_init)

    coloring = _resolve_gibbs_coloring(model, update=update, sweep_units=sweep_units)
    log_weights = _run_ais_chains(
        base,
        model,
        init_states,
        betas_arr,
        key_chains,
        coloring,
        jnp.asarray(n_sweeps_int, dtype=jnp.int32),
        sweep_units,
    )

    log_z0 = base_log_partition(base, acc_dtype)
    log_n_chains = jnp.log(jnp.asarray(n_chains_int, dtype=acc_dtype))
    lse_w = jax.scipy.special.logsumexp(log_weights)
    log_z = log_z0 + lse_w - log_n_chains

    log_w_norm = log_weights - lse_w
    ess = jnp.exp(-jax.scipy.special.logsumexp(2.0 * log_w_norm))
    log_z_std = _bootstrap_lse_std(log_weights, lse_w, key_boot)

    return AISResult(
        log_z=log_z,
        log_weights=log_weights,
        ess=ess,
        log_z_std=log_z_std,
    )
