"""Noise-contrastive estimation (NCE) for binary energy-based models."""

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, NamedTuple, Protocol, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from tqdm import tqdm

from jax_spin.constraints import Constraint
from jax_spin.inference._results import NCEResult
from jax_spin.inference._solvers import optax_patience_update, tree_l2_norm
from jax_spin.inference._utils import (
    _ArrayBearingSpec,
    l1_l2_penalty_term,
    project_fit_update,
    project_model,
    project_model_gradient,
    run_chunked_scan,
    sample_minibatch,
    validate_batch_size,
    validate_estimator_common,
    validate_training_data,
    widest_float_dtype,
)
from jax_spin.inference.solvers import Optax, Penalty
from jax_spin.models import (
    EnergyModel,
    Independent,
    Ising,
    default_penalty_filter_spec,
    resolve_filter_spec,
)
from jax_spin.models._validation import validate_pos_finite, validate_positive_int


class NoiseDistribution(Protocol):
    """Structural protocol for an exactly normalized noise distribution."""

    def sample(self, n_samples: int, *, key: jnp.ndarray) -> jnp.ndarray:
        """Draw iid noise states."""

    def log_prob(self, state: jnp.ndarray) -> jnp.ndarray:
        """Return the exact normalized log probability of one state."""


def _batched_energy(model: EnergyModel, X: jnp.ndarray) -> jnp.ndarray:
    return model.batch_energy(X)


def _batched_log_prob(noise: NoiseDistribution, X: jnp.ndarray) -> jnp.ndarray:
    return cast(jnp.ndarray, eqx.filter_vmap(noise.log_prob)(X))


def _nce_loss_from_log_probs(
    parameters: tuple[EnergyModel, jnp.ndarray],
    static: EnergyModel,
    penalty_spec: Any,
    X_data: jnp.ndarray,
    log_p_data: jnp.ndarray,
    X_noise: jnp.ndarray,
    log_p_noise: jnp.ndarray,
    nu: float | jnp.ndarray,
    l1_reg: float | jnp.ndarray = 0.0,
    l2_reg: float | jnp.ndarray = 0.0,
) -> jnp.ndarray:
    trainable, log_z = parameters
    model = eqx.combine(trainable, static)
    log_nu = jnp.log(nu)
    data_logit = -_batched_energy(model, X_data) - log_z - log_p_data - log_nu
    noise_logit = -_batched_energy(model, X_noise) - log_z - log_p_noise - log_nu
    loss = jnp.mean(jax.nn.softplus(-data_logit)) + nu * jnp.mean(
        jax.nn.softplus(noise_logit)
    )
    return loss + l1_l2_penalty_term(
        trainable, penalty_spec, l1_reg, l2_reg, loss.dtype
    )


def _nce_apply_step(
    model: EnergyModel,
    log_z: jnp.ndarray,
    opt_state: Any,
    X_data: jnp.ndarray,
    log_p_data: jnp.ndarray,
    X_noise: jnp.ndarray,
    log_p_noise: jnp.ndarray,
    nu: float | jnp.ndarray,
    opt: optax.GradientTransformation,
    filter_spec: Any,
    penalty_spec: Any,
    constraint: Callable[[Any], Any] | None,
    l1_reg: float | jnp.ndarray = 0.0,
    l2_reg: float | jnp.ndarray = 0.0,
) -> tuple[EnergyModel, jnp.ndarray, Any, jnp.ndarray, jnp.ndarray]:
    trainable, static = eqx.partition(model, filter_spec)
    parameters = (trainable, log_z)
    loss, (grad_model, grad_log_z) = eqx.filter_value_and_grad(
        _nce_loss_from_log_probs
    )(
        parameters,
        static,
        penalty_spec,
        X_data,
        log_p_data,
        X_noise,
        log_p_noise,
        nu,
        l1_reg,
        l2_reg,
    )
    grad_model = project_model_gradient(model, grad_model, constraint)
    grad_norm = tree_l2_norm((grad_model, grad_log_z))
    updates, opt_state = opt.update((grad_model, grad_log_z), opt_state, parameters)
    trainable, log_z = eqx.apply_updates(parameters, updates)
    model = project_fit_update(trainable, static, filter_spec, constraint)
    return model, log_z, opt_state, loss, grad_norm


@eqx.filter_jit
def _nce_update_step_precomputed(
    model: EnergyModel,
    log_z: jnp.ndarray,
    opt_state: Any,
    X_data: jnp.ndarray,
    log_p_data: jnp.ndarray,
    X_noise: jnp.ndarray,
    log_p_noise: jnp.ndarray,
    nu: float | jnp.ndarray,
    opt: optax.GradientTransformation,
    filter_spec: Any,
    penalty_spec: Any,
    constraint: Callable[[Any], Any] | None,
    l1_reg: float | jnp.ndarray = 0.0,
    l2_reg: float | jnp.ndarray = 0.0,
) -> tuple[EnergyModel, jnp.ndarray, Any, jnp.ndarray, jnp.ndarray]:
    return _nce_apply_step(
        model,
        log_z,
        opt_state,
        X_data,
        log_p_data,
        X_noise,
        log_p_noise,
        nu,
        opt,
        filter_spec,
        penalty_spec,
        constraint,
        l1_reg,
        l2_reg,
    )


class _NCECarry(NamedTuple):
    model: EnergyModel
    log_z: jnp.ndarray
    opt_state: Any
    key: jnp.ndarray
    has_prev: jnp.ndarray
    prev_loss: jnp.ndarray
    patience_count: jnp.ndarray
    stopped: jnp.ndarray


@eqx.filter_jit
def _nce_scan(
    state: _NCECarry,
    X: jnp.ndarray,
    log_p_data_all: jnp.ndarray,
    fixed_noise: jnp.ndarray,
    log_p_fixed_noise: jnp.ndarray,
    noise: NoiseDistribution | None,
    nu: jnp.ndarray,
    l1_reg: jnp.ndarray,
    l2_reg: jnp.ndarray,
    tol_val: jnp.ndarray,
    opt: optax.GradientTransformation,
    filter_spec: Any,
    penalty_spec: Any,
    constraint: Callable[[Any], Any] | None,
    *,
    n_steps_chunk: int,
    batch_size: int,
    noise_batch_size: int,
    resample_noise: bool,
    use_tol: bool,
    required_patience: int,
) -> tuple[_NCECarry, jnp.ndarray, jnp.ndarray]:
    """Fused JIT-compiled ``jax.lax.scan`` over NCE steps."""

    def _one_step(
        cur_model: EnergyModel,
        cur_log_z: jnp.ndarray,
        cur_opt_state: Any,
        cur_key: jnp.ndarray,
    ) -> tuple[EnergyModel, jnp.ndarray, Any, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        next_key, data_key, noise_key = jax.random.split(cur_key, 3)
        X_data, log_p_data = sample_minibatch((X, log_p_data_all), batch_size, data_key)
        if resample_noise:
            assert noise is not None
            X_noise = noise.sample(noise_batch_size, key=noise_key).astype(X.dtype)
            log_p_noise = _batched_log_prob(noise, X_noise).astype(cur_log_z.dtype)
        else:
            X_noise = fixed_noise
            log_p_noise = log_p_fixed_noise
        next_model, next_log_z, next_opt_state, loss, grad_norm = _nce_apply_step(
            cur_model,
            cur_log_z,
            cur_opt_state,
            X_data,
            log_p_data,
            X_noise,
            log_p_noise,
            nu,
            opt,
            filter_spec,
            penalty_spec,
            constraint,
            l1_reg,
            l2_reg,
        )
        return next_model, next_log_z, next_opt_state, next_key, loss, grad_norm

    if not use_tol:

        def body_notol(
            carry: tuple[EnergyModel, jnp.ndarray, Any, jnp.ndarray],
            _unused: None,
        ) -> tuple[tuple[EnergyModel, jnp.ndarray, Any, jnp.ndarray], jnp.ndarray]:
            cur_m, cur_lz, cur_st, cur_k = carry
            next_m, next_lz, next_st, next_k, loss, _ = _one_step(
                cur_m, cur_lz, cur_st, cur_k
            )
            return (next_m, next_lz, next_st, next_k), loss

        (final_m, final_lz, final_st, final_k), losses = jax.lax.scan(
            body_notol,
            (state.model, state.log_z, state.opt_state, state.key),
            xs=None,
            length=n_steps_chunk,
        )
        out_state = _NCECarry(
            model=final_m,
            log_z=final_lz,
            opt_state=final_st,
            key=final_k,
            has_prev=jnp.asarray(True),
            prev_loss=losses[-1],
            patience_count=state.patience_count,
            stopped=state.stopped,
        )
        return out_state, jnp.asarray(n_steps_chunk, dtype=jnp.int32), losses

    def body_tol(
        carry: tuple[_NCECarry, jnp.ndarray],
        _: None,
    ) -> tuple[tuple[_NCECarry, jnp.ndarray], jnp.ndarray]:
        cur_state, cur_n = carry

        def _do(
            args: tuple[_NCECarry, jnp.ndarray],
        ) -> tuple[_NCECarry, jnp.ndarray, jnp.ndarray]:
            st, n_done = args
            next_m, next_lz, next_opt_st, next_k, loss, gnorm = _one_step(
                st.model, st.log_z, st.opt_state, st.key
            )
            next_pat, now_stop = optax_patience_update(
                st.has_prev,
                st.prev_loss,
                loss,
                gnorm,
                st.patience_count,
                tol_val,
                required_patience,
            )
            out_st = _NCECarry(
                model=next_m,
                log_z=next_lz,
                opt_state=next_opt_st,
                key=next_k,
                has_prev=jnp.asarray(True),
                prev_loss=loss,
                patience_count=next_pat,
                stopped=now_stop,
            )
            return out_st, n_done + jnp.asarray(1, dtype=jnp.int32), loss

        def _skip(
            args: tuple[_NCECarry, jnp.ndarray],
        ) -> tuple[_NCECarry, jnp.ndarray, jnp.ndarray]:
            st, n_done = args
            return st._replace(stopped=jnp.asarray(True)), n_done, st.prev_loss

        next_st, next_n, step_loss = jax.lax.cond(
            cur_state.stopped, _skip, _do, (cur_state, cur_n)
        )
        return (next_st, next_n), step_loss

    (final_state, n_completed), losses = jax.lax.scan(
        body_tol,
        (state, jnp.asarray(0, dtype=jnp.int32)),
        xs=None,
        length=n_steps_chunk,
    )
    return final_state, n_completed, losses


def _initial_log_z_from_log_probs(
    model: EnergyModel,
    X_noise: jnp.ndarray,
    log_p_noise: jnp.ndarray,
) -> jnp.ndarray:
    log_weights = -_batched_energy(model, X_noise) - log_p_noise
    return jax.scipy.special.logsumexp(log_weights) - jnp.log(X_noise.shape[0])


def _default_nce_solver() -> Optax:
    return Optax.adam(1e-3, max_steps=1000)


@dataclass(frozen=True, eq=False)
class NCE(_ArrayBearingSpec):
    """Noise-Contrastive Estimation (NCE) for binary energy-based models.

    Jointly estimates model parameters and the scalar log-partition function
    ``log_z`` (which is never regularized) by contrasting data configurations
    against an exactly normalized ``noise`` distribution.

    Attributes:
        noise: Optional normalized :class:`NoiseDistribution`. ``None`` fits
            independent data marginals with Laplace smoothing ``pseudocount=1.0``.
        nu: Positive noise-to-data prior ratio in the NCE objective. Default ``1.0``.
        noise_batch_size: Noise samples per update step (``None`` matches the
            data batch size).
        resample_noise: If ``True`` (default), draw fresh noise each step; if
            ``False``, reuse one fixed noise sample set.
        solver: :class:`~jax_spin.inference.Optax` optimizer configuration.
        penalty: :class:`~jax_spin.inference.Penalty` regularization config
            (fields ``h`` unpenalized by default; ``log_z`` never penalized).
        filter_spec: Optional Equinox filter selecting trainable parameters.
        constraint: Optional model projection applied before step 0 and after
            each update.
        verbose: If ``True``, show a tqdm progress bar. Default is ``False``.
        validate: If ``True`` (default), verify ``X`` contains binary spins.
    """

    noise: NoiseDistribution | None = None
    nu: float = 1.0
    noise_batch_size: int | None = None
    resample_noise: bool = True
    solver: Optax = field(default_factory=_default_nce_solver)
    penalty: Penalty = field(default_factory=Penalty)
    filter_spec: Any = None
    constraint: Constraint | None = None
    verbose: bool = False
    validate: bool = True

    def __post_init__(self) -> None:
        validate_pos_finite(self.nu, 'nu')
        if self.noise_batch_size is not None:
            validate_positive_int(self.noise_batch_size, 'noise_batch_size')
        if not isinstance(self.resample_noise, bool):
            raise TypeError(
                f'resample_noise must be a bool, got {type(self.resample_noise).__name__}'
            )
        if not isinstance(self.solver, Optax):
            raise TypeError(
                f'solver must be an Optax config, got {type(self.solver).__name__}'
            )
        validate_estimator_common(
            penalty=self.penalty,
            solver=self.solver,
            verbose=self.verbose,
            validate=self.validate,
            constraint=self.constraint,
        )
        if self.noise is not None and (
            not callable(getattr(self.noise, 'sample', None))
            or not callable(getattr(self.noise, 'log_prob', None))
        ):
            raise TypeError(
                'noise must provide callable sample(n_samples, *, key=...) and log_prob(state)'
            )

    def _fit(
        self,
        model: EnergyModel | None,
        X: jnp.ndarray,
        *,
        key: jnp.ndarray,
    ) -> NCEResult[Any]:
        """Fit ``model`` (default ``Ising.zeros(N)``) and ``log_z`` via NCE."""
        if key is None:
            raise ValueError('key is required for NCE.')
        n_data, n_spins = validate_training_data(X, validate=self.validate, model=model)
        X_arr = jnp.asarray(X)
        resolved_batch_size = validate_batch_size(self.solver.batch_size, n_data)
        resolved_noise_batch_size = (
            resolved_batch_size
            if self.noise_batch_size is None
            else self.noise_batch_size
        )

        cur_model: EnergyModel = Ising.zeros(n_spins) if model is None else model
        cur_model = project_model(cur_model, self.constraint)

        resolved_filter_spec = resolve_filter_spec(cur_model, self.filter_spec)
        penalty_spec = default_penalty_filter_spec(
            cur_model,
            filter_spec=resolved_filter_spec,
            penalize_fields=self.penalty.penalize_fields,
        )
        trainable, _ = eqx.partition(cur_model, resolved_filter_spec)
        dtype = widest_float_dtype(cur_model)
        X_arr = X_arr.astype(dtype)

        resolved_noise: NoiseDistribution
        if self.noise is None:
            ind_noise = Independent.from_data(X_arr, pseudocount=1.0, validate=False)
            resolved_noise = Independent(ind_noise.h.astype(dtype))
        else:
            resolved_noise = self.noise

        key, init_noise_key = jax.random.split(key)
        fixed_noise = resolved_noise.sample(
            resolved_noise_batch_size, key=init_noise_key
        ).astype(dtype)
        if fixed_noise.shape != (resolved_noise_batch_size, cur_model.n_spins):
            raise ValueError(
                'noise.sample returned shape '
                f'{fixed_noise.shape}, expected {(resolved_noise_batch_size, cur_model.n_spins)}'
            )
        log_p_fixed_noise = _batched_log_prob(resolved_noise, fixed_noise).astype(dtype)
        if log_p_fixed_noise.shape != (resolved_noise_batch_size,):
            raise ValueError(
                'noise.log_prob must return a scalar per state; batched result had shape '
                f'{log_p_fixed_noise.shape}, expected {(resolved_noise_batch_size,)}'
            )
        log_z = _initial_log_z_from_log_probs(
            cur_model, fixed_noise, log_p_fixed_noise
        ).astype(dtype)

        n_steps = self.solver.max_steps
        tol = self.solver.tol

        if n_steps == 0:
            return NCEResult(
                model=cur_model,
                history=jnp.asarray([], dtype=dtype),
                metric='penalized_nce_loss',
                converged=False if tol is not None else None,
                log_z=log_z,
                final_data_loss=jnp.mean(cur_model.batch_energy(X_arr)) + log_z,
            )

        opt, opt_state = self.solver.init_state((trainable, log_z))
        nu_arr = jnp.asarray(self.nu, dtype=dtype)
        l1_arr = jnp.asarray(self.penalty.l1, dtype=dtype)
        l2_arr = jnp.asarray(self.penalty.l2, dtype=dtype)
        tol_arr = jnp.asarray(0.0 if tol is None else tol, dtype=dtype)
        use_tol = tol is not None
        required_patience = self.solver.patience

        log_p_data_all = _batched_log_prob(resolved_noise, X_arr).astype(dtype)
        if log_p_data_all.shape != (n_data,):
            raise ValueError(
                'noise.log_prob must return a scalar per state; batched result had shape '
                f'{log_p_data_all.shape}, expected {(n_data,)}'
            )
        can_fuse_scan = (not self.resample_noise) or isinstance(
            resolved_noise, eqx.Module
        )

        if can_fuse_scan:
            scan_noise: NoiseDistribution | None = (
                resolved_noise if self.resample_noise else None
            )
            init_carry = _NCECarry(
                model=cur_model,
                log_z=log_z,
                opt_state=opt_state,
                key=key,
                has_prev=jnp.asarray(False),
                prev_loss=jnp.asarray(0.0, dtype=dtype),
                patience_count=jnp.asarray(0, dtype=jnp.int32),
                stopped=jnp.asarray(False),
            )

            def _nce_chunk(
                st: _NCECarry, chunk_len: int
            ) -> tuple[_NCECarry, jnp.ndarray, int, bool, dict[str, Any]]:
                next_st, n_comp, ch_losses = _nce_scan(
                    st,
                    X_arr,
                    log_p_data_all,
                    fixed_noise,
                    log_p_fixed_noise,
                    scan_noise,
                    nu_arr,
                    l1_arr,
                    l2_arr,
                    tol_arr,
                    opt,
                    resolved_filter_spec,
                    penalty_spec,
                    self.constraint,
                    n_steps_chunk=chunk_len,
                    batch_size=resolved_batch_size,
                    noise_batch_size=resolved_noise_batch_size,
                    resample_noise=self.resample_noise,
                    use_tol=use_tol,
                    required_patience=required_patience,
                )
                n_done = int(n_comp) if use_tol else chunk_len
                postfix: dict[str, Any] = {}
                if self.verbose:
                    loss_v = (
                        float(ch_losses[n_done - 1])
                        if n_done > 0
                        else float(next_st.prev_loss)
                    )
                    postfix = {
                        'loss': f'{loss_v:.4f}',
                        'log_z': f'{float(next_st.log_z):.3f}',
                    }
                return (
                    next_st,
                    ch_losses,
                    n_done,
                    use_tol and bool(next_st.stopped),
                    postfix,
                )

            final_carry, losses_out = run_chunked_scan(
                n_steps,
                init_carry,
                _nce_chunk,
                dtype=dtype,
                desc='NCE',
                verbose=self.verbose,
            )
            return NCEResult(
                model=final_carry.model,
                history=losses_out,
                metric='penalized_nce_loss',
                converged=bool(final_carry.stopped) if use_tol else None,
                log_z=final_carry.log_z,
                final_data_loss=jnp.mean(final_carry.model.batch_energy(X_arr))
                + final_carry.log_z,
            )

        # Fallback for custom Python (non-eqx.Module) noise distributions with resample_noise=True
        losses_list: list[float] = []
        prev_loss_f: float | None = None
        pat_count = 0
        conv_flag: bool | None = False if tol is not None else None
        with tqdm(range(n_steps), disable=not self.verbose, desc='NCE') as pbar:
            for step in pbar:
                try:
                    key, data_key, noise_key = jax.random.split(key, 3)
                    X_data, log_p_data = sample_minibatch(
                        (X_arr, log_p_data_all), resolved_batch_size, data_key
                    )
                    X_noise = resolved_noise.sample(
                        resolved_noise_batch_size, key=noise_key
                    ).astype(dtype)
                    log_p_noise = _batched_log_prob(resolved_noise, X_noise).astype(
                        dtype
                    )
                    next_model, next_log_z, next_opt_state, loss, gnorm = (
                        _nce_update_step_precomputed(
                            cur_model,
                            log_z,
                            opt_state,
                            X_data,
                            log_p_data,
                            X_noise,
                            log_p_noise,
                            nu_arr,
                            opt,
                            resolved_filter_spec,
                            penalty_spec,
                            self.constraint,
                            l1_arr,
                            l2_arr,
                        )
                    )
                    loss_val = float(loss)
                    cur_model, log_z, opt_state = (
                        next_model,
                        next_log_z,
                        next_opt_state,
                    )
                    losses_list.append(loss_val)
                    if self.verbose:
                        pbar.set_postfix(
                            {'loss': f'{loss_val:.4f}', 'log_z': f'{float(log_z):.3f}'}
                        )
                    if tol is not None:
                        gnorm_val = float(gnorm)
                        rel_change = (
                            abs(prev_loss_f - loss_val) / max(1.0, abs(prev_loss_f))
                            if prev_loss_f is not None
                            else math.inf
                        )
                        if (
                            math.isfinite(loss_val)
                            and math.isfinite(gnorm_val)
                            and (gnorm_val <= tol or rel_change <= tol)
                        ):
                            pat_count += 1
                            if pat_count >= required_patience:
                                conv_flag = True
                                break
                        else:
                            pat_count = 0
                        prev_loss_f = loss_val
                except KeyboardInterrupt:
                    if self.verbose:
                        print(f'\nStopped early at step {step}')
                    break

        return NCEResult(
            model=cur_model,
            history=jnp.asarray(losses_list, dtype=dtype),
            metric='penalized_nce_loss',
            converged=conv_flag,
            log_z=log_z,
            final_data_loss=jnp.mean(cur_model.batch_energy(X_arr)) + log_z,
        )
