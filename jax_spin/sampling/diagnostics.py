"""MCMC diagnostic functions for assessing convergence and mixing.

This module provides standard diagnostic tools for analyzing MCMC trajectories,
including autocorrelation, effective sample size, and convergence diagnostics.
All functions accept either a single 2D chain ``(n_samples, n_spins)`` or
multi-chain 3D trajectories ``(n_chains, n_samples, n_spins)``.
"""

import functools
import numbers
from dataclasses import dataclass
from typing import cast

import equinox as eqx
import jax
import jax.numpy as jnp

from jax_spin.models._validation import validate_nonneg_int


@dataclass(frozen=True, eq=False)
class DiagnosticsSummary:
    """Typed summary of MCMC convergence and mixing diagnostics.

    Attributes:
        n_chains (int): Number of chains (``1`` for 2D single-chain input).
        n_samples (int): Number of samples per chain.
        n_spins (int): Number of spins.
        ess (float): Effective sample size averaged across spins.
        ess_per_spin (jnp.ndarray): Per-spin effective sample size, shape ``(n_spins,)``.
        ess_per_sample (float): Average ESS divided by total samples
            (``n_chains * n_samples``).
        min_ess (float): Minimum per-spin effective sample size.
        iat (float): Integrated autocorrelation time averaged across spins.
        iat_per_spin (jnp.ndarray): Per-spin integrated autocorrelation time,
            shape ``(n_spins,)``.
        rhat (jnp.ndarray): Per-spin Gelman-Rubin R-hat, shape ``(n_spins,)``.
            Computed via split multi-chain R-hat for multi-chain 3D inputs
            (when ``n_samples >= 4``) and via split-R-hat for single-chain inputs.
        max_rhat (float): Maximum R-hat across spins.
        converged (bool): ``True`` when all spins have finite ``rhat < 1.1``.
        acf (jnp.ndarray): Average autocorrelation function across spins
            (incorporating between-chain variance for 3D multi-chain inputs),
            shape ``(lag_len,)``.
    """

    n_chains: int
    n_samples: int
    n_spins: int
    ess: float
    ess_per_spin: jnp.ndarray
    ess_per_sample: float
    min_ess: float
    iat: float
    iat_per_spin: jnp.ndarray
    rhat: jnp.ndarray
    max_rhat: float
    converged: bool
    acf: jnp.ndarray

    def __repr__(self) -> str:
        return (
            f'DiagnosticsSummary(n_chains={self.n_chains}, n_samples={self.n_samples}, '
            f'n_spins={self.n_spins}, ess={self.ess:.1f}, iat={self.iat:.2f}, '
            f'max_rhat={self.max_rhat:.3f}, converged={self.converged})'
        )


def _validate_n_splits(n_splits: int) -> int:
    if (
        isinstance(n_splits, bool)
        or not isinstance(n_splits, numbers.Integral)
        or n_splits < 2
    ):
        raise ValueError(f'n_splits must be an integer at least 2, got {n_splits!r}')
    return int(n_splits)


def _promote_trajectory(trajectory: jnp.ndarray) -> jnp.ndarray:
    if trajectory.dtype in (jnp.float16, jnp.bfloat16):
        return trajectory.astype(jnp.float32)
    return trajectory


@functools.partial(jax.jit, static_argnames=('lag',))
def _acf_2d_core(trajectory: jnp.ndarray, lag: int) -> tuple[jnp.ndarray, jnp.ndarray]:
    n_steps = trajectory.shape[0]
    trajectory = _promote_trajectory(trajectory)
    mean = jnp.mean(trajectory, axis=0, keepdims=True)
    centered = trajectory - mean
    var = jnp.mean(centered**2, axis=0)

    padded = jnp.concatenate([centered, jnp.zeros_like(centered)], axis=0)
    spectrum = jnp.fft.rfft(padded, axis=0)
    raw_corr = jnp.fft.irfft(spectrum * jnp.conj(spectrum), n=2 * n_steps, axis=0)[
        : lag + 1
    ]
    covs = raw_corr / n_steps
    safe_var = jnp.where(var[None, :] > 1e-10, var[None, :], 1.0)
    acf = jnp.where(var[None, :] > 1e-10, covs / safe_var, 0.0)
    return acf.at[0].set(1.0), var


def _autocorrelation_and_var_2d(
    trajectory: jnp.ndarray, max_lag: int
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Compute per-spin normalized biased FFT autocorrelation and variance for a 2D chain."""
    max_lag_int = validate_nonneg_int(max_lag, 'max_lag')
    n_steps = trajectory.shape[0]
    if n_steps < 1:
        raise ValueError(
            f'trajectory must contain at least 1 sample, got shape {trajectory.shape}'
        )
    lag = min(max_lag_int, n_steps - 1)
    return cast(tuple[jnp.ndarray, jnp.ndarray], _acf_2d_core(trajectory, lag=lag))


@functools.partial(jax.jit, static_argnames=('lag',))
def _acf_3d_core(
    trajectories: jnp.ndarray, lag: int
) -> tuple[jnp.ndarray, jnp.ndarray]:
    n_chains, n_steps, _ = trajectories.shape
    trajectories = _promote_trajectory(trajectories)
    chain_means = jnp.mean(trajectories, axis=1)
    overall_mean = jnp.mean(chain_means, axis=0)
    B = (n_steps / (n_chains - 1)) * jnp.sum((chain_means - overall_mean) ** 2, axis=0)

    centered = trajectories - chain_means[:, None, :]
    chain_vars = jnp.sum(centered**2, axis=1) / (n_steps - 1)
    W = jnp.mean(chain_vars, axis=0)
    var_plus = ((n_steps - 1) / n_steps) * W + (1.0 / n_steps) * B

    padded = jnp.concatenate([centered, jnp.zeros_like(centered)], axis=1)
    spectrum = jnp.fft.rfft(padded, axis=1)
    raw_corr = jnp.fft.irfft(spectrum * jnp.conj(spectrum), n=2 * n_steps, axis=1)[
        :, : lag + 1, :
    ]
    c_bar = jnp.mean(raw_corr / n_steps, axis=0)

    has_var_plus = var_plus > 1e-10
    safe_var_plus = jnp.where(has_var_plus, var_plus, 1.0)
    # Pair biased autocovariance c_bar (denominator n_steps) with its matching
    # lag-0 within-chain variance c_bar[0] = ((n_steps - 1) / n_steps) * W so
    # acf[0] == 1, acf stays in [-1, 1], and B == 0 matches the 2D ACF exactly.
    acf = jnp.where(
        has_var_plus[None, :],
        1.0 - (c_bar[:1, :] - c_bar) / safe_var_plus[None, :],
        0.0,
    )
    return acf.at[0].set(1.0), W


def _autocorrelation_and_stats_3d(
    trajectories: jnp.ndarray, max_lag: int
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Compute multi-chain FFT autocorrelation incorporating between-chain variance ``B``.

    Follows the Gelman et al. (BDA3) / Vehtari et al. (2021) combined estimator:
    ``rho_hat[t] = 1 - (W - c_bar[t]) / var_plus`` with ``rho_hat[0] = 1``,
    where ``W`` is the mean within-chain variance, ``B`` is the between-chain
    variance, ``var_plus = ((N - 1) / N) * W + (1 / N) * B``, and ``c_bar[t]``
    is the chain-averaged biased FFT autocovariance.

    Returns ``(acf, W)`` with shapes ``(lag + 1, n_spins)`` and ``(n_spins,)``.
    """
    max_lag_int = validate_nonneg_int(max_lag, 'max_lag')
    n_chains, n_steps, _ = trajectories.shape
    if n_chains < 2:
        raise ValueError(f'Expected at least 2 chains, got {n_chains}')
    if n_steps < 2:
        raise ValueError(f'Need at least 2 samples per chain, got {n_steps}')

    lag = min(max_lag_int, n_steps - 1)
    return cast(tuple[jnp.ndarray, jnp.ndarray], _acf_3d_core(trajectories, lag=lag))


def _acf_and_has_var(
    trajectory: jnp.ndarray,
    max_lag: int,
) -> tuple[jnp.ndarray, jnp.ndarray, int]:
    """Compute per-spin ACF, variance mask, and total sample count in a single FFT pass."""
    arr = jnp.asarray(trajectory)
    if arr.ndim == 2:
        acf, var = _autocorrelation_and_var_2d(arr, max_lag)
        return acf, var > 1e-10, int(arr.shape[0])
    if arr.ndim == 3:
        if arr.shape[0] < 1:
            raise ValueError(f'Need at least 1 chain, got {arr.shape[0]}')
        if arr.shape[0] == 1:
            acf, var = _autocorrelation_and_var_2d(arr[0], max_lag)
            return acf, var > 1e-10, int(arr.shape[1])
        acf, W = _autocorrelation_and_stats_3d(arr, max_lag)
        return acf, W > 1e-10, int(arr.shape[0] * arr.shape[1])
    raise ValueError(
        'trajectory must be 2D (n_samples, n_spins) or '
        f'3D (n_chains, n_samples, n_spins), got shape {arr.shape}'
    )


def _iat_from_acf(acf: jnp.ndarray, has_variance: jnp.ndarray) -> jnp.ndarray:
    """Compute per-spin IAT from an ACF array via Geyer's initial positive sequence."""
    n_pairs = acf.shape[0] // 2
    if n_pairs == 0:
        iat = jnp.ones(acf.shape[1], dtype=acf.dtype)
    else:
        pairs = acf[: 2 * n_pairs].reshape(n_pairs, 2, acf.shape[1])
        gamma = jnp.sum(pairs, axis=1)
        mask = jnp.cumprod((gamma > 0.0).astype(acf.dtype), axis=0)
        iat = jnp.maximum(-1.0 + 2.0 * jnp.sum(gamma * mask, axis=0), 1.0)
    return jnp.where(has_variance, iat, jnp.inf)


def _ess_from_iat(iat: jnp.ndarray, n_total: int) -> jnp.ndarray:
    """Compute per-spin ESS from IAT and total sample count."""
    finite = jnp.isfinite(iat)
    safe_iat = jnp.where(finite, jnp.maximum(iat, 1.0), 1.0)
    return jnp.where(finite, n_total / safe_iat, 0.0)


def autocorrelation(
    trajectory: jnp.ndarray, max_lag: int = 100, per_spin: bool = False
) -> jnp.ndarray:
    """Compute autocorrelation function of MCMC trajectory or chains.

    Computes the normalized autocorrelation function for each spin or averaged
    across all spins. For 3D multi-chain inputs ``(n_chains, n_samples, n_spins)``
    with ``n_chains >= 2``, computes the combined multi-chain autocorrelation
    incorporating between-chain variance ``B`` (Gelman et al. / Vehtari et al.).

    Args:
        trajectory: MCMC trajectory of shape ``(n_samples, n_spins)`` or
            multi-chain trajectories of shape ``(n_chains, n_samples, n_spins)``.
        max_lag: Maximum lag to compute autocorrelation for. Clamped to
            ``n_samples - 1``. Default is 100.
        per_spin: If True, return autocorrelation for each spin separately.
            If False, return average autocorrelation across all spins.
            Default is False.

    Returns:
        If ``per_spin`` is False, array of shape ``(lag_len,)`` containing the
        average autocorrelation at each lag. If ``per_spin`` is True, array of
        shape ``(lag_len, n_spins)``.

    Raises:
        ValueError: If ``trajectory`` is not 2D or 3D, or has zero chains.
    """
    acf, _, _ = _acf_and_has_var(trajectory, max_lag)
    return acf if per_spin else jnp.mean(acf, axis=1)


def integrated_autocorr_time(
    trajectory: jnp.ndarray, max_lag: int = 100, per_spin: bool = False
) -> jnp.ndarray:
    """Compute integrated autocorrelation time (IAT).

    For 3D multi-chain inputs ``(n_chains, n_samples, n_spins)`` with
    ``n_chains >= 2``, applies Geyer's initial positive sequence to the
    combined multi-chain autocorrelation (incorporating between-chain variance).

    Args:
        trajectory: MCMC trajectory of shape ``(n_samples, n_spins)`` or
            multi-chain trajectories of shape ``(n_chains, n_samples, n_spins)``.
        max_lag: Maximum lag to use in summation. Default is 100.
        per_spin: If True, return IAT for each spin separately.
            If False, return average IAT across all spins. Default is False.

    Returns:
        Scalar IAT array if ``per_spin`` is False, otherwise array of shape
        ``(n_spins,)``.

    Raises:
        ValueError: If ``trajectory`` is not 2D or 3D, or has zero chains.
    """
    acf, has_var, _ = _acf_and_has_var(trajectory, max_lag)
    iat = _iat_from_acf(acf, has_var)
    return iat if per_spin else jnp.mean(iat)


def ess(
    trajectory: jnp.ndarray, max_lag: int = 100, per_spin: bool = False
) -> jnp.ndarray:
    """Compute effective sample size (ESS) from MCMC trajectory or chains.

    For 3D multi-chain inputs ``(n_chains, n_samples, n_spins)`` with
    ``n_chains >= 2``, computes ``(n_chains * n_samples) / tau_int`` using the
    combined multi-chain autocorrelation that incorporates between-chain
    variance ``B``, so poorly mixing or mode-trapped chains cannot inflate ESS.

    Args:
        trajectory: MCMC trajectory of shape ``(n_samples, n_spins)`` or
            multi-chain trajectories of shape ``(n_chains, n_samples, n_spins)``.
        max_lag: Maximum lag to use in IAT computation. Default is 100.
        per_spin: If True, return ESS for each spin separately.
            If False, return average ESS across all spins. Default is False.

    Returns:
        Scalar ESS array if ``per_spin`` is False, otherwise array of shape
        ``(n_spins,)``.

    Raises:
        ValueError: If ``trajectory`` is not 2D or 3D, or has zero chains.
    """
    acf, has_var, n_total = _acf_and_has_var(trajectory, max_lag)
    ess_vals = _ess_from_iat(_iat_from_acf(acf, has_var), n_total)
    return ess_vals if per_spin else jnp.mean(ess_vals)


@eqx.filter_jit
def _rhat_3d(trajectories: jnp.ndarray) -> jnp.ndarray:
    """Compute Gelman-Rubin R-hat for a validated 3D ``(n_chains, n_steps, n_spins)`` array."""
    n_chains, n_steps, _ = trajectories.shape

    trajectories = _promote_trajectory(trajectories)
    chain_means = jnp.mean(trajectories, axis=1)
    overall_mean = jnp.mean(chain_means, axis=0)

    B = n_steps / (n_chains - 1) * jnp.sum((chain_means - overall_mean) ** 2, axis=0)

    chain_vars = jnp.var(trajectories, axis=1, ddof=1)
    W = jnp.mean(chain_vars, axis=0)

    var_plus = ((n_steps - 1) / n_steps) * W + (1 / n_steps) * B
    has_within_var = W > 1e-10
    safe_W = jnp.where(has_within_var, W, 1.0)
    rhat_finite = jnp.sqrt(var_plus / safe_W)
    degenerate = jnp.where(B > 1e-10, jnp.inf, jnp.nan)
    return jnp.where(has_within_var, rhat_finite, degenerate)


def rhat(
    trajectory: jnp.ndarray,
    split_chains: bool = True,
    n_splits: int = 2,
) -> jnp.ndarray:
    """Compute Gelman-Rubin R-hat convergence diagnostic.

    R-hat measures convergence by comparing within-chain and between-chain
    variance. Values close to 1.0 indicate convergence, while values ``> 1.1``
    suggest the chains have not converged.

    Args:
        trajectory: Either multiple chains of shape ``(n_chains, n_samples, n_spins)``
            or a single chain of shape ``(n_samples, n_spins)``.
        split_chains: If True (default), split each chain into ``n_splits`` equal
            segments before computing R-hat (detecting within-chain non-stationarity
            and joint drift across chains).
        n_splits: Number of segments per chain when ``split_chains=True``.
            Must be ``>= 2``. Default is 2.

    Returns:
        Array of shape ``(n_spins,)`` containing R-hat value for each spin.

    Raises:
        ValueError: If input is 2D with ``split_chains=False``, if input is not
            2D or 3D, if a 3D input has fewer than 2 chains (without splitting),
            or if segments have fewer than 2 samples.
    """
    arr = jnp.asarray(trajectory)
    if arr.ndim == 2:
        if not split_chains:
            raise ValueError(
                'Input is 2D (single chain) but split_chains=False. '
                'Either provide 3D input (n_chains, n_steps, n_spins) '
                'or set split_chains=True.'
            )
        arr = arr[None, :, :]
    elif arr.ndim != 3:
        raise ValueError(f'trajectory must be 2D or 3D, got shape {arr.shape}')

    n_chains, n_samples, n_spins = arr.shape
    if n_chains < 1:
        raise ValueError(f'Need at least 1 chain for R-hat, got {n_chains}')
    if n_chains == 1 and not split_chains:
        raise ValueError(f'Need at least 2 chains for R-hat, got {n_chains}')

    if split_chains:
        n_splits_int = _validate_n_splits(n_splits)
        seg_len = n_samples // n_splits_int
        if seg_len < 2:
            raise ValueError(
                f'Each split segment would have only {seg_len} samples (need at least 2). '
                f'Got n_samples={n_samples} and n_splits={n_splits_int}.'
            )
        trimmed = arr[:, : n_splits_int * seg_len, :]
        split_trajs = trimmed.reshape(n_chains * n_splits_int, seg_len, n_spins)
        return _rhat_3d(split_trajs)

    if n_samples < 2:
        raise ValueError(
            f'Need at least 2 samples per chain for R-hat, got {n_samples}'
        )

    return _rhat_3d(arr)


def summarize_diagnostics(
    trajectory: jnp.ndarray,
    max_lag: int = 100,
    verbose: bool = False,
) -> DiagnosticsSummary:
    """Compute and summarize MCMC diagnostics for a 2D chain or 3D multi-chain ensemble.

    When given a 3D multi-chain array ``(n_chains, n_samples, n_spins)`` with
    ``n_chains >= 2``, computes split multi-chain R-hat (when ``n_samples >= 4``)
    and combined multi-chain ESS/IAT/ACF incorporating between-chain variance.
    When given a 2D single-chain array ``(n_samples, n_spins)`` (or 3D with
    ``n_chains == 1``), computes split R-hat with ``n_splits=2`` (requiring
    ``n_samples >= 4``).

    Args:
        trajectory: MCMC trajectory of shape ``(n_samples, n_spins)`` or
            multi-chain trajectories of shape ``(n_chains, n_samples, n_spins)``.
        max_lag: Maximum lag for autocorrelation computations. Default is 100.
        verbose: If ``True``, print a formatted summary to stdout. Default is ``False``.

    Returns:
        DiagnosticsSummary: Typed dataclass containing ESS, IAT, R-hat, ACF,
        and convergence summary fields.

    Raises:
        ValueError: If ``trajectory`` is not 2D or 3D, has zero chains or spins,
            or has too few samples for R-hat estimation.
    """
    validate_nonneg_int(max_lag, 'max_lag')
    arr = jnp.asarray(trajectory)
    if arr.ndim == 2:
        n_chains = 1
        n_samples, n_spins = arr.shape
        if n_spins < 1:
            raise ValueError(
                f'trajectory must have at least 1 spin, got shape {arr.shape}'
            )
        if n_samples < 4:
            raise ValueError(
                f'Need at least 4 samples for single-chain diagnostics, got {n_samples}'
            )
        rhat_values = rhat(arr, split_chains=True, n_splits=2)
        rhat_label = 'Split R-hat'
    elif arr.ndim == 3:
        n_chains, n_samples, n_spins = arr.shape
        if n_spins < 1:
            raise ValueError(
                f'trajectory must have at least 1 spin, got shape {arr.shape}'
            )
        if n_chains < 1:
            raise ValueError(f'Need at least 1 chain for diagnostics, got {n_chains}')
        if n_chains >= 2:
            if n_samples < 2:
                raise ValueError(
                    f'Need at least 2 samples per chain for diagnostics, got {n_samples}'
                )
            use_split = n_samples >= 4
            rhat_values = rhat(arr, split_chains=use_split)
            rhat_label = 'Multi-chain split R-hat' if use_split else 'Multi-chain R-hat'
        else:
            if n_samples < 4:
                raise ValueError(
                    f'Need at least 4 samples for single-chain diagnostics, got {n_samples}'
                )
            rhat_values = rhat(arr[0], split_chains=True, n_splits=2)
            rhat_label = 'Split R-hat'
    else:
        raise ValueError(
            'trajectory must be 2D (n_samples, n_spins) or '
            f'3D (n_chains, n_samples, n_spins), got shape {arr.shape}'
        )

    acf_per_spin, has_var, n_total = _acf_and_has_var(arr, max_lag)
    iat_per_spin = _iat_from_acf(acf_per_spin, has_var)
    ess_per_spin = _ess_from_iat(iat_per_spin, n_total)
    acf = jnp.mean(acf_per_spin, axis=1)

    ess_avg = float(jnp.mean(ess_per_spin))
    ess_per_sample = ess_avg / n_total
    min_ess = float(jnp.min(ess_per_spin))
    iat_avg = float(jnp.mean(iat_per_spin))
    max_rhat = float(jnp.max(rhat_values))
    converged = bool(jnp.all(jnp.isfinite(rhat_values) & (rhat_values < 1.1)))

    summary = DiagnosticsSummary(
        n_chains=n_chains,
        n_samples=n_samples,
        n_spins=n_spins,
        ess=ess_avg,
        ess_per_spin=ess_per_spin,
        ess_per_sample=ess_per_sample,
        min_ess=min_ess,
        iat=iat_avg,
        iat_per_spin=iat_per_spin,
        rhat=rhat_values,
        max_rhat=max_rhat,
        converged=converged,
        acf=acf,
    )

    if verbose:
        print('MCMC Diagnostics Summary')
        print('=' * 50)
        if n_chains > 1:
            print(f'Trajectory shape: ({n_chains}, {n_samples}, {n_spins})')
        else:
            print(f'Trajectory shape: ({n_samples}, {n_spins})')
        print()
        print('Effective Sample Size (ESS):')
        print(f'  Average: {ess_avg:.1f} ({ess_per_sample:.3f} per sample)')
        print(f'  Range: [{min_ess:.1f}, {float(jnp.max(ess_per_spin)):.1f}]')
        print(f'  Min ESS spin: {int(jnp.argmin(ess_per_spin))}')
        print()
        print('Integrated Autocorrelation Time (IAT):')
        print(f'  Average: {iat_avg:.2f}')
        print(
            f'  Range: [{float(jnp.min(iat_per_spin)):.2f}, {float(jnp.max(iat_per_spin)):.2f}]'
        )
        print()
        print(f'Convergence ({rhat_label}):')
        print(f'  Max R-hat: {max_rhat:.3f}')
        print(f'  All R-hat < 1.1: {converged}')
        print(
            f'  All R-hat < 1.05: {bool(jnp.all(jnp.isfinite(rhat_values) & (rhat_values < 1.05)))}'
        )
        print()

    return summary
