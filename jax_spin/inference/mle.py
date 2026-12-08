"""Maximum likelihood inference (MCMC-MLE and SNIS-MLE) for binary energy-based models.

Provides :class:`MLE` and :class:`SNIS`, reusing :class:`~jax_spin.sampling.Gibbs`,
:class:`~jax_spin.inference.Optax`, and :class:`~jax_spin.inference.Penalty`.

Dense :class:`~jax_spin.models.Ising` and :class:`~jax_spin.models.SparseIsing`
fits (with default ``filter_spec=None`` and full-batch data) use specialized
sufficient-statistics fast paths with optional Rao-Blackwellized model moments.
Other :class:`~jax_spin.models.EnergyModel` subclasses, custom ``filter_spec``,
or minibatched fits use ``eqx.filter_grad`` of the contrastive energy surrogate
``E_data[H(s)] - E_model[H(s)]``.
"""

import math
from dataclasses import dataclass, field
from typing import Any, Literal, cast

import equinox as eqx
import jax
import jax.numpy as jnp

from jax_spin.constraints import Constraint
from jax_spin.inference._mle_kernels import (
    MCMCState,
    MLEBackendMode,
    MLEPayload,
    SNISState,
    _compute_ess,
    _compute_sparse_data_moments,
    _DensePayload,
    _GenericPayload,
    _mcmc_mle_scan,
    _snis_mle_scan,
    _SparsePayload,
)
from jax_spin.inference._results import FitResult
from jax_spin.inference._utils import (
    _ArrayBearingSpec,
    project_model,
    run_chunked_scan,
    spins_to_int8,
    validate_batch_size,
    validate_estimator_common,
    validate_training_data,
    widest_float_dtype,
)
from jax_spin.inference.solvers import Optax, Penalty
from jax_spin.models import (
    EnergyModel,
    Ising,
    SparseIsing,
    default_penalty_filter_spec,
    resolve_filter_spec,
)
from jax_spin.models._validation import validate_nonneg_int
from jax_spin.sampling.gibbs import _resolve_gibbs_coloring
from jax_spin.sampling.specs import Gibbs
from jax_spin.stats import moments


@dataclass(frozen=True)
class SNIS:
    """Self-Normalized Importance Sampling (SNIS) sample-reuse configuration for :class:`MLE`.

    Reuses MCMC samples across gradient steps via importance reweighting,
    resampling when the effective sample size drops below
    ``ess_threshold * sampler.n_samples`` or (optionally) after ``max_reuse``
    consecutive reuse steps.

    Attributes:
        ess_threshold: Relative ESS cutoff in ``(0, 1]`` triggering resampling.
            Default is ``0.95``.
        ess_type: ESS metric: ``"variance"`` (:math:`1 / \\sum w_i^2`, default)
            or ``"perplexity"`` (:math:`\\exp(-\\sum w_i \\log w_i)`).
        max_reuse: Optional upper bound on consecutive reuse steps between
            forced MCMC refreshes (``>= 0``; ``0`` resamples every step).
            Default is ``None`` (resample on ESS only). Setting a finite cap
            (e.g. ``max_reuse=20``) prevents silent drift along unsampled modes
            in strongly coupled / near-frozen regimes.
    """

    ess_threshold: float = 0.95
    ess_type: Literal['variance', 'perplexity'] = 'variance'
    max_reuse: int | None = None

    def __post_init__(self) -> None:
        if isinstance(self.ess_threshold, bool) or not (
            math.isfinite(self.ess_threshold) and 0.0 < self.ess_threshold <= 1.0
        ):
            raise ValueError(
                f'ess_threshold must be finite and in (0, 1], got {self.ess_threshold!r}'
            )
        if self.ess_type not in ('variance', 'perplexity'):
            raise ValueError(
                f"ess_type must be 'variance' or 'perplexity', got {self.ess_type!r}"
            )
        if self.max_reuse is not None:
            validate_nonneg_int(self.max_reuse, 'max_reuse')


def _available_data_loss(model: EnergyModel, X: jnp.ndarray) -> jnp.ndarray | None:
    """Evaluate normalized data loss when the fitted model supplies it directly."""
    log_z = model.exact_log_partition()
    return None if log_z is None else jnp.mean(model.batch_energy(X)) + log_z


def _default_mle_sampler() -> Gibbs:
    return Gibbs(n_samples=500, burn_in=10, thinning=1, n_chains=1)


def _default_mle_solver() -> Optax:
    return Optax.adam(1e-3, max_steps=1000)


@dataclass(frozen=True, eq=False)
class MLE(_ArrayBearingSpec):
    """MCMC-based maximum likelihood estimator (with optional SNIS sample reuse).

    Estimates model expectations by persistent-chain Gibbs sampling
    (PCD-style) using ``sampler`` and applies gradient updates via ``solver``.
    When ``reweight=SNIS(...)`` is provided, reuses samples across steps via
    self-normalized importance sampling and reports
    ``diagnostics={"n_resamples": ..., "final_ess": ...}`` on the returned
    :class:`~jax_spin.inference.FitResult`.

    Attributes:
        sampler: :class:`~jax_spin.sampling.Gibbs` configuration for drawing
            model samples (must have ``temperature == 1.0``).
        solver: :class:`~jax_spin.inference.Optax` optimizer configuration.
        penalty: :class:`~jax_spin.inference.Penalty` regularization config.
            External fields ``h`` are unpenalized by default.
        reweight: ``None`` for standard MCMC-MLE, or :class:`SNIS` for SNIS-MLE.
        persistent: If ``True`` (default), maintain persistent MCMC chains across
            gradient steps (PCD). If ``False``, re-initialize chains from random
            data configurations at every step (Contrastive Divergence, CD-k;
            for CD-1 with ``B`` chains use e.g.
            ``Gibbs(n_samples=B, n_chains=B, burn_in=0, thinning=1)``).
            Cannot be combined with ``reweight=SNIS(...)``.
        rao_blackwell: If ``True`` (default), use Rao-Blackwellized model moments
            on the dense :class:`~jax_spin.models.Ising` and
            :class:`~jax_spin.models.SparseIsing` fast paths.
        filter_spec: Optional Equinox filter selecting trainable parameters.
        constraint: Optional model projection applied before step 0 and after
            each optimizer update.
        verbose: If ``True``, display a tqdm progress bar. Default is ``False``.
        validate: If ``True`` (default), verify ``X`` contains binary spins in
            ``{-1, +1}``.
    """

    sampler: Gibbs = field(default_factory=_default_mle_sampler)
    solver: Optax = field(default_factory=_default_mle_solver)
    penalty: Penalty = field(default_factory=Penalty)
    reweight: SNIS | None = None
    persistent: bool = True
    rao_blackwell: bool = True
    filter_spec: Any = None
    constraint: Constraint | None = None
    verbose: bool = False
    validate: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.sampler, Gibbs):
            raise TypeError(
                f'sampler must be a Gibbs spec, got {type(self.sampler).__name__}'
            )
        if self.sampler.temperature != 1.0:
            raise ValueError(
                f'MLE requires sampler.temperature == 1.0, got {self.sampler.temperature}'
            )
        if not isinstance(self.solver, Optax):
            raise TypeError(
                f'solver must be an Optax config, got {type(self.solver).__name__}'
            )
        if self.solver.tol is not None:
            raise ValueError(
                'MLE does not support early stopping via solver.tol; pass tol=None on Optax.'
            )
        validate_estimator_common(
            penalty=self.penalty,
            solver=self.solver,
            verbose=self.verbose,
            validate=self.validate,
            constraint=self.constraint,
        )
        if self.reweight is not None and not isinstance(self.reweight, SNIS):
            raise TypeError(
                f'reweight must be SNIS or None, got {type(self.reweight).__name__}'
            )
        if not isinstance(self.persistent, bool):
            raise TypeError(
                f'persistent must be a bool, got {type(self.persistent).__name__}'
            )
        if not self.persistent and self.reweight is not None:
            raise ValueError(
                'MLE(persistent=False) (Contrastive Divergence) cannot be combined with '
                'reweight=SNIS(...) because SNIS requires stationary samples.'
            )
        if not isinstance(self.rao_blackwell, bool):
            raise TypeError(
                f'rao_blackwell must be a bool, got {type(self.rao_blackwell).__name__}'
            )

    def _fit(
        self,
        model: EnergyModel | None,
        X: jnp.ndarray,
        *,
        key: jnp.ndarray,
    ) -> FitResult[Any]:
        """Fit ``model`` (default ``Ising.zeros(N)``) to spin configurations ``X``."""
        if key is None:
            raise ValueError('key is required for MLE.')
        n_data, n_spins = validate_training_data(X, validate=self.validate, model=model)
        X_arr = jnp.asarray(X)
        resolved_batch_size = validate_batch_size(self.solver.batch_size, n_data)
        batch_size = resolved_batch_size if resolved_batch_size < n_data else None

        cur_model: EnergyModel = Ising.zeros(n_spins) if model is None else model
        cur_model = project_model(cur_model, self.constraint)

        use_fast_ising = (
            type(cur_model) is Ising and self.filter_spec is None and batch_size is None
        )
        use_fast_sparse = (
            type(cur_model) is SparseIsing
            and self.filter_spec is None
            and batch_size is None
        )
        resolved_filter_spec = resolve_filter_spec(cur_model, self.filter_spec)
        penalty_spec = default_penalty_filter_spec(
            cur_model,
            filter_spec=resolved_filter_spec,
            penalize_fields=self.penalty.penalize_fields,
        )
        trainable, _ = eqx.partition(cur_model, resolved_filter_spec)
        dtype = widest_float_dtype(cur_model)
        if not jnp.issubdtype(X_arr.dtype, jnp.integer):
            X_arr = X_arr.astype(dtype)
        n_steps = self.solver.max_steps
        coloring = _resolve_gibbs_coloring(
            cur_model,
            update=self.sampler.update,
            sweep_units=self.sampler.sweep_units,
        )

        if n_steps == 0:
            diags: dict[str, Any] = (
                {'n_resamples': 0, 'final_ess': 0.0}
                if self.reweight is not None
                else {}
            )
            return FitResult(
                model=cur_model,
                history=jnp.asarray([], dtype=dtype),
                metric='penalized_gradient_norm_sq',
                converged=None,
                diagnostics=diags,
                final_data_loss=_available_data_loss(cur_model, X_arr),
            )

        l1_arr = jnp.asarray(self.penalty.l1, dtype=dtype)
        l2_arr = jnp.asarray(self.penalty.l2, dtype=dtype)
        l1_h_arr = (
            l1_arr if self.penalty.penalize_fields else jnp.asarray(0.0, dtype=dtype)
        )
        l2_h_arr = (
            l2_arr if self.penalty.penalize_fields else jnp.asarray(0.0, dtype=dtype)
        )
        burn_in_arr = jnp.asarray(self.sampler.burn_in, dtype=jnp.int32)
        thinning_arr = jnp.asarray(self.sampler.thinning, dtype=jnp.int32)
        beta_arr = jnp.asarray(1.0, dtype=dtype)
        n_samples = self.sampler.n_samples
        n_chains = self.sampler.n_chains
        sweep_units = self.sampler.sweep_units

        mode, payload, opt, opt_state = self._prepare_backend(
            cur_model=cur_model,
            trainable=trainable,
            X_arr=X_arr,
            dtype=dtype,
            use_fast_ising=use_fast_ising,
            use_fast_sparse=use_fast_sparse,
            l1_arr=l1_arr,
            l2_arr=l2_arr,
            l1_h_arr=l1_h_arr,
            l2_h_arr=l2_h_arr,
        )
        key, init_key = jax.random.split(key)
        states = (
            2 * jax.random.bernoulli(init_key, p=0.5, shape=(n_chains, n_spins)) - 1
        ).astype(jnp.int8)

        if self.reweight is None:
            X_init_i8 = (
                spins_to_int8(X_arr)
                if not self.persistent and mode != 'generic'
                else jnp.empty((1, n_spins), dtype=jnp.int8)
            )
            init_mcmc = MCMCState(cur_model, opt_state, states, key)

            def _mcmc_chunk(
                st: MCMCState, chunk_len: int
            ) -> tuple[MCMCState, jnp.ndarray, int, bool, dict[str, Any]]:
                next_st, chunk_hist = _mcmc_mle_scan(
                    st,
                    payload,
                    X_init_i8,
                    burn_in_arr,
                    thinning_arr,
                    beta_arr,
                    opt,
                    resolved_filter_spec,
                    penalty_spec,
                    self.constraint,
                    coloring,
                    mode=mode,
                    n_steps_chunk=chunk_len,
                    n_samples=n_samples,
                    n_chains=n_chains,
                    sweep_units=sweep_units,
                    rao_blackwell=self.rao_blackwell,
                    batch_size=batch_size,
                    persistent=self.persistent,
                )
                postfix = (
                    {'grad_norm_sq': f'{float(chunk_hist[-1]):.4f}'}
                    if self.verbose
                    else {}
                )
                return next_st, chunk_hist, chunk_len, False, postfix

            final_mcmc, history = run_chunked_scan(
                n_steps,
                init_mcmc,
                _mcmc_chunk,
                dtype=dtype,
                desc='MLE',
                verbose=self.verbose,
            )
            return FitResult(
                model=final_mcmc.model,
                history=history,
                metric='penalized_gradient_norm_sq',
                final_data_loss=_available_data_loss(final_mcmc.model, X_arr),
            )

        snis = self.reweight
        ess_threshold_arr = jnp.asarray(snis.ess_threshold, dtype=dtype)
        max_reuse_arr = jnp.asarray(
            -1 if snis.max_reuse is None else int(snis.max_reuse), dtype=jnp.int32
        )
        init_snis = SNISState(
            model=cur_model,
            opt_state=opt_state,
            key=key,
            states=states,
            samples=jnp.ones((n_samples, n_spins), dtype=jnp.int8),
            E_ref=jnp.zeros((n_samples,), dtype=dtype),
            weights=jnp.full((n_samples,), 1.0 / n_samples, dtype=dtype),
            has_samples=jnp.asarray(False),
            n_resamples=jnp.asarray(0, dtype=jnp.int32),
            reuse_count=jnp.asarray(0, dtype=jnp.int32),
        )

        def _snis_chunk(
            st: SNISState, chunk_len: int
        ) -> tuple[SNISState, jnp.ndarray, int, bool, dict[str, Any]]:
            next_st, chunk_hist = _snis_mle_scan(
                st,
                payload,
                burn_in_arr,
                thinning_arr,
                ess_threshold_arr,
                max_reuse_arr,
                beta_arr,
                opt,
                resolved_filter_spec,
                penalty_spec,
                self.constraint,
                coloring,
                mode=mode,
                n_steps_chunk=chunk_len,
                n_samples=n_samples,
                n_chains=n_chains,
                sweep_units=sweep_units,
                ess_type=snis.ess_type,
                rao_blackwell=self.rao_blackwell,
                batch_size=batch_size,
            )
            postfix = (
                {
                    'grad_norm_sq': f'{float(chunk_hist[-1]):.4f}',
                    'resamples': int(next_st.n_resamples),
                }
                if self.verbose
                else {}
            )
            return next_st, chunk_hist, chunk_len, False, postfix

        final_snis, history = run_chunked_scan(
            n_steps,
            init_snis,
            _snis_chunk,
            dtype=dtype,
            desc='MLE (SNIS)',
            verbose=self.verbose,
        )
        final_ess = (
            float(_compute_ess(final_snis.weights, ess_type=snis.ess_type))
            if bool(final_snis.has_samples)
            else 0.0
        )
        return FitResult(
            model=final_snis.model,
            history=history,
            metric='penalized_gradient_norm_sq',
            final_data_loss=_available_data_loss(final_snis.model, X_arr),
            diagnostics={
                'n_resamples': int(final_snis.n_resamples),
                'final_ess': final_ess,
            },
        )

    def _prepare_backend(
        self,
        *,
        cur_model: EnergyModel,
        trainable: EnergyModel,
        X_arr: jnp.ndarray,
        dtype: jnp.dtype,
        use_fast_ising: bool,
        use_fast_sparse: bool,
        l1_arr: jnp.ndarray,
        l2_arr: jnp.ndarray,
        l1_h_arr: jnp.ndarray,
        l2_h_arr: jnp.ndarray,
    ) -> tuple[MLEBackendMode, MLEPayload, Any, Any]:
        """Select dense, sparse, or generic MLE backend and initialize optimizer state."""
        if use_fast_ising:
            ising_model = cast(Ising, cur_model)
            X_f = X_arr.astype(dtype) if X_arr.dtype != dtype else X_arr
            m_data, corr_data = moments(X_f)
            payload: MLEPayload = _DensePayload(
                m_data.astype(dtype),
                corr_data.astype(dtype),
                l1_arr,
                l2_arr,
                l1_h_arr,
                l2_h_arr,
            )
            opt, opt_state = self.solver.init_state(ising_model)
            return 'dense', payload, opt, opt_state
        if use_fast_sparse:
            sparse_model = cast(SparseIsing, cur_model)
            m_data, edge_corr_data = _compute_sparse_data_moments(
                sparse_model, X_arr, dtype=dtype
            )
            payload = _SparsePayload(
                m_data,
                edge_corr_data,
                l1_arr,
                l2_arr,
                l1_h_arr,
                l2_h_arr,
            )
            opt, opt_state = self.solver.init_state(trainable)
            return 'sparse', payload, opt, opt_state
        payload = _GenericPayload(X_arr, l1_arr, l2_arr)
        opt, opt_state = self.solver.init_state(trainable)
        return 'generic', payload, opt, opt_state
