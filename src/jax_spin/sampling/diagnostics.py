"""MCMC diagnostic functions for assessing convergence and mixing.

This module provides standard diagnostic tools for analyzing MCMC trajectories,
including autocorrelation, effective sample size, and convergence diagnostics.
"""

import jax
import jax.numpy as jnp
import equinox as eqx
from typing import Union


def compute_autocorrelation(
    trajectory: jnp.ndarray,
    max_lag: int = 100,
    per_spin: bool = False
) -> jnp.ndarray:
    """Compute autocorrelation function of MCMC trajectory.

    Computes the normalized autocorrelation function for each spin or averaged
    across all spins. The autocorrelation at lag k measures the correlation
    between samples separated by k steps.

    Args:
        trajectory: MCMC trajectory of shape (n_steps, n_spins).
        max_lag: Maximum lag to compute autocorrelation for. Must be less than
            n_steps. Default is 100.
        per_spin: If True, return autocorrelation for each spin separately.
            If False, return average autocorrelation across all spins.
            Default is False.

    Returns:
        If per_spin is False, returns array of shape (max_lag + 1,) containing
        the average autocorrelation at each lag.
        If per_spin is True, returns array of shape (max_lag + 1, n_spins)
        containing autocorrelation for each spin at each lag.

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> from jax_spin.models import IsingModel
        >>> from jax_spin.sampling import gibbs_chain
        >>> from jax_spin.sampling.diagnostics import compute_autocorrelation
        >>>
        >>> # Generate MCMC trajectory
        >>> model = IsingModel.create_random(n_spins=10, key=jax.random.PRNGKey(0))
        >>> _, trajectory = gibbs_chain(
        ...     model, n_steps=1000, key=jax.random.PRNGKey(1),
        ...     return_trajectory=True
        ... )
        >>>
        >>> # Compute average autocorrelation
        >>> acf = compute_autocorrelation(trajectory, max_lag=50)
        >>> acf.shape
        (51,)
        >>> acf[0]  # Should be 1.0 at lag 0
        Array(1., dtype=float32)
        >>>
        >>> # Compute per-spin autocorrelation
        >>> acf_per_spin = compute_autocorrelation(trajectory, max_lag=50, per_spin=True)
        >>> acf_per_spin.shape
        (51, 10)

    Notes:
        The autocorrelation function is defined as:

        ρ(k) = Cov(X_t, X_{t+k}) / Var(X_t)

        where X_t is the trajectory at time t. For binary spins in {-1, +1},
        this measures how quickly the chain forgets its initial state.

        A slower decay indicates higher autocorrelation and poorer mixing.
        The integrated autocorrelation time can be estimated by summing the
        autocorrelation function.
    """
    n_steps, n_spins = trajectory.shape
    max_lag = min(max_lag, n_steps - 1)

    # Center the trajectory
    mean = jnp.mean(trajectory, axis=0, keepdims=True)
    centered = trajectory - mean

    # Compute variance (at lag 0)
    var = jnp.mean(centered**2, axis=0)

    # Compute autocorrelation for all lags
    # Using Python loop since this is a diagnostic function (not performance-critical)
    acf_list = []
    for lag in range(max_lag + 1):
        if lag == 0:
            # Autocorrelation at lag 0 is always 1.0
            acf_list.append(jnp.ones(n_spins))
        else:
            # Covariance at this lag
            cov = jnp.mean(centered[:-lag] * centered[lag:], axis=0)
            # Normalize by variance (handle zero variance case)
            acf_lag = jnp.where(var > 1e-10, cov / var, 0.0)
            acf_list.append(acf_lag)

    acf = jnp.stack(acf_list, axis=0)  # Shape: (max_lag + 1, n_spins)

    if per_spin:
        return acf
    else:
        # Average across spins
        return jnp.mean(acf, axis=1)


def compute_integrated_autocorr_time(
    trajectory: jnp.ndarray,
    max_lag: int = 100,
    per_spin: bool = False
) -> Union[float, jnp.ndarray]:
    """Compute integrated autocorrelation time.

    The integrated autocorrelation time (IAT) estimates how many MCMC steps
    are needed to obtain an effectively independent sample. It is computed
    by summing the autocorrelation function.

    Args:
        trajectory: MCMC trajectory of shape (n_steps, n_spins).
        max_lag: Maximum lag to use in summation. Default is 100.
        per_spin: If True, return IAT for each spin separately.
            If False, return average IAT across all spins. Default is False.

    Returns:
        If per_spin is False, returns scalar integrated autocorrelation time.
        If per_spin is True, returns array of shape (n_spins,) with IAT for
        each spin.

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> from jax_spin.models import IsingModel
        >>> from jax_spin.sampling import gibbs_chain
        >>> from jax_spin.sampling.diagnostics import compute_integrated_autocorr_time
        >>>
        >>> # Generate MCMC trajectory
        >>> model = IsingModel.create_random(n_spins=10, key=jax.random.PRNGKey(0))
        >>> _, trajectory = gibbs_chain(
        ...     model, n_steps=1000, key=jax.random.PRNGKey(1),
        ...     return_trajectory=True
        ... )
        >>>
        >>> # Compute average IAT
        >>> iat = compute_integrated_autocorr_time(trajectory, max_lag=50)
        >>> iat  # Number of steps for independent sample
        Array(5.234, dtype=float32)
        >>>
        >>> # Compute per-spin IAT
        >>> iat_per_spin = compute_integrated_autocorr_time(trajectory, per_spin=True)
        >>> iat_per_spin.shape
        (10,)

    Notes:
        The integrated autocorrelation time is defined as:

        τ_int = 1 + 2 * Σ_{k=1}^{max_lag} ρ(k)

        where ρ(k) is the autocorrelation at lag k. This gives the factor by
        which the effective sample size is reduced due to correlation.

        For example, if τ_int = 5, then 1000 MCMC samples are equivalent to
        approximately 200 independent samples.

        The effective sample size can be estimated as: ESS ≈ n_steps / τ_int
    """
    acf = compute_autocorrelation(trajectory, max_lag=max_lag, per_spin=True)

    # IAT = 1 + 2 * sum of autocorrelations (excluding lag 0)
    # Sum over lags (axis 0), keeping spin dimension
    iat = 1.0 + 2.0 * jnp.sum(acf[1:], axis=0)

    if per_spin:
        return iat
    else:
        return jnp.mean(iat)


def compute_ess(
    trajectory: jnp.ndarray,
    max_lag: int = 100,
    per_spin: bool = False
) -> Union[float, jnp.ndarray]:
    """Compute effective sample size (ESS) from MCMC trajectory.

    The effective sample size estimates the number of independent samples
    represented by the correlated MCMC trajectory. It accounts for
    autocorrelation by dividing the number of samples by the integrated
    autocorrelation time.

    Args:
        trajectory: MCMC trajectory of shape (n_steps, n_spins).
        max_lag: Maximum lag to use in IAT computation. Default is 100.
        per_spin: If True, return ESS for each spin separately.
            If False, return average ESS across all spins. Default is False.

    Returns:
        If per_spin is False, returns scalar effective sample size.
        If per_spin is True, returns array of shape (n_spins,) with ESS for
        each spin.

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> from jax_spin.models import IsingModel
        >>> from jax_spin.sampling import gibbs_chain
        >>> from jax_spin.sampling.diagnostics import compute_ess
        >>>
        >>> # Generate MCMC trajectory
        >>> model = IsingModel.create_random(n_spins=10, key=jax.random.PRNGKey(0))
        >>> _, trajectory = gibbs_chain(
        ...     model, n_steps=1000, key=jax.random.PRNGKey(1),
        ...     return_trajectory=True
        ... )
        >>>
        >>> # Compute average ESS
        >>> ess = compute_ess(trajectory, max_lag=50)
        >>> ess  # Effective number of independent samples
        Array(191.2, dtype=float32)
        >>>
        >>> # With 1000 samples and ESS ~191, we have ~5x autocorrelation
        >>> 1000 / ess
        Array(5.23, dtype=float32)

    Notes:
        The effective sample size is defined as:

        ESS = n_steps / τ_int

        where τ_int is the integrated autocorrelation time. This represents
        the number of effectively independent samples in the trajectory.

        Higher ESS indicates better mixing and less autocorrelation. ESS close
        to n_steps indicates nearly independent samples, while ESS << n_steps
        indicates strong autocorrelation.
    """
    n_steps = trajectory.shape[0]
    iat = compute_integrated_autocorr_time(trajectory, max_lag=max_lag, per_spin=True)

    # ESS = n_steps / IAT, avoid division by very small numbers
    ess = n_steps / jnp.maximum(iat, 1e-10)

    if per_spin:
        return ess
    else:
        return jnp.mean(ess)


@eqx.filter_jit
def compute_rhat(trajectories: jnp.ndarray, split_chains: bool = True) -> jnp.ndarray:
    """Compute Gelman-Rubin R-hat convergence diagnostic.

    R-hat measures convergence by comparing within-chain and between-chain
    variance. Values close to 1.0 indicate convergence, while values > 1.1
    suggest the chains have not converged.

    Args:
        trajectories: Either multiple chains of shape (n_chains, n_steps, n_spins)
            or a single chain of shape (n_steps, n_spins). If split_chains is
            True and input is 2D, the chain will be split in half to create
            two chains.
        split_chains: If True and input is 2D, split the single chain in half
            to create two chains for R-hat computation. Default is True.

    Returns:
        Array of shape (n_spins,) containing R-hat value for each spin.
        Values close to 1.0 indicate convergence.

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> from jax_spin.models import IsingModel
        >>> from jax_spin.sampling import gibbs_chain
        >>> from jax_spin.sampling.diagnostics import compute_rhat
        >>>
        >>> # Generate multiple MCMC chains
        >>> model = IsingModel.create_random(n_spins=10, key=jax.random.PRNGKey(0))
        >>> keys = jax.random.split(jax.random.PRNGKey(1), 4)
        >>> chains = []
        >>> for key in keys:
        ...     _, trajectory = gibbs_chain(
        ...         model, n_steps=1000, key=key, return_trajectory=True
        ...     )
        ...     chains.append(trajectory)
        >>> trajectories = jnp.stack(chains)  # Shape: (4, 1000, 10)
        >>>
        >>> # Compute R-hat for each spin
        >>> rhat = compute_rhat(trajectories, split_chains=False)
        >>> rhat.shape
        (10,)
        >>> # All values should be close to 1.0 if converged
        >>> jnp.all(rhat < 1.1)
        Array(True, dtype=bool)
        >>>
        >>> # Can also use a single chain (will be split in half)
        >>> _, single_trajectory = gibbs_chain(
        ...     model, n_steps=2000, key=jax.random.PRNGKey(2),
        ...     return_trajectory=True
        ... )
        >>> rhat_split = compute_rhat(single_trajectory, split_chains=True)
        >>> rhat_split.shape
        (10,)

    Notes:
        The Gelman-Rubin R-hat statistic is defined as:

        R-hat = sqrt((Var+ / W))

        where:
        - W is the within-chain variance (average variance within each chain)
        - Var+ is the posterior variance estimate (weighted combination of
          within-chain and between-chain variance)

        Interpretation:
        - R-hat ≈ 1.0: Chains have converged
        - R-hat > 1.1: Chains have not converged, run longer
        - R-hat > 1.2: Poor convergence, investigate further

        The split-chain approach divides a single long chain in half and treats
        the halves as independent chains. This is useful when you only have
        one chain available.

        Reference: Gelman et al. (2013), Bayesian Data Analysis, 3rd ed.
    """
    # Handle input format
    if trajectories.ndim == 2:
        if not split_chains:
            raise ValueError(
                "Input is 2D (single chain) but split_chains=False. "
                "Either provide 3D input (n_chains, n_steps, n_spins) "
                "or set split_chains=True."
            )
        # Split chain in half
        n_steps, n_spins = trajectories.shape
        half = n_steps // 2
        chain1 = trajectories[:half]
        chain2 = trajectories[half:2*half]
        trajectories = jnp.stack([chain1, chain2])  # Shape: (2, half, n_spins)

    elif trajectories.ndim != 3:
        raise ValueError(
            f"trajectories must be 2D or 3D, got shape {trajectories.shape}"
        )

    n_chains, n_steps, n_spins = trajectories.shape

    if n_chains < 2:
        raise ValueError(f"Need at least 2 chains for R-hat, got {n_chains}")

    # Compute chain means: shape (n_chains, n_spins)
    chain_means = jnp.mean(trajectories, axis=1)

    # Compute overall mean: shape (n_spins,)
    overall_mean = jnp.mean(chain_means, axis=0)

    # Between-chain variance: B
    B = n_steps / (n_chains - 1) * jnp.sum(
        (chain_means - overall_mean)**2, axis=0
    )

    # Within-chain variance: W
    chain_vars = jnp.var(trajectories, axis=1, ddof=1)  # Shape: (n_chains, n_spins)
    W = jnp.mean(chain_vars, axis=0)

    # Posterior variance estimate: Var+
    var_plus = ((n_steps - 1) / n_steps) * W + (1 / n_steps) * B

    # R-hat statistic
    rhat = jnp.sqrt(var_plus / jnp.maximum(W, 1e-10))

    return rhat


@eqx.filter_jit
def compute_split_rhat(trajectory: jnp.ndarray, n_splits: int = 2) -> jnp.ndarray:
    """Compute R-hat by splitting a single chain into multiple segments.

    This is a convenience function that splits a single chain into n_splits
    equal segments and computes R-hat across these segments. Useful for
    assessing convergence when only one chain is available.

    Args:
        trajectory: MCMC trajectory of shape (n_steps, n_spins).
        n_splits: Number of segments to split the chain into. Must be at least 2.
            Default is 2.

    Returns:
        Array of shape (n_spins,) containing R-hat value for each spin.

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> from jax_spin.models import IsingModel
        >>> from jax_spin.sampling import gibbs_chain
        >>> from jax_spin.sampling.diagnostics import compute_split_rhat
        >>>
        >>> # Generate long MCMC trajectory
        >>> model = IsingModel.create_random(n_spins=10, key=jax.random.PRNGKey(0))
        >>> _, trajectory = gibbs_chain(
        ...     model, n_steps=2000, key=jax.random.PRNGKey(1),
        ...     return_trajectory=True
        ... )
        >>>
        >>> # Split into 4 segments and compute R-hat
        >>> rhat = compute_split_rhat(trajectory, n_splits=4)
        >>> rhat.shape
        (10,)

    Notes:
        This function splits the trajectory into n_splits equal-length segments
        (discarding any remaining samples) and computes R-hat across these
        segments. This is equivalent to treating each segment as an independent
        chain.

        More splits (larger n_splits) can give better convergence assessment
        but requires longer chains. A common choice is n_splits=4.
    """
    if n_splits < 2:
        raise ValueError(f"n_splits must be at least 2, got {n_splits}")

    n_steps, n_spins = trajectory.shape
    segment_length = n_steps // n_splits

    if segment_length < 10:
        raise ValueError(
            f"Each segment would have only {segment_length} steps. "
            f"Need longer trajectory or fewer splits."
        )

    # Split trajectory into segments
    segments = []
    for i in range(n_splits):
        start = i * segment_length
        end = start + segment_length
        segments.append(trajectory[start:end])

    trajectories = jnp.stack(segments)  # Shape: (n_splits, segment_length, n_spins)

    return compute_rhat(trajectories, split_chains=False)


def summarize_diagnostics(
    trajectory: jnp.ndarray,
    max_lag: int = 100,
    print_summary: bool = True
) -> dict:
    """Compute and summarize all MCMC diagnostics for a trajectory.

    This convenience function computes all standard diagnostics and optionally
    prints a formatted summary. Useful for quick assessment of MCMC quality.

    Args:
        trajectory: MCMC trajectory of shape (n_steps, n_spins).
        max_lag: Maximum lag for autocorrelation computations. Default is 100.
        print_summary: If True, print formatted summary to stdout. Default is True.

    Returns:
        Dictionary containing:
        - 'ess': Effective sample size (averaged across spins)
        - 'ess_per_spin': ESS for each spin, shape (n_spins,)
        - 'iat': Integrated autocorrelation time (averaged)
        - 'iat_per_spin': IAT for each spin, shape (n_spins,)
        - 'rhat': R-hat from split-chain analysis, shape (n_spins,)
        - 'acf': Autocorrelation function (averaged), shape (max_lag + 1,)
        - 'n_steps': Number of steps in trajectory
        - 'n_spins': Number of spins

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> from jax_spin.models import IsingModel
        >>> from jax_spin.sampling import gibbs_chain
        >>> from jax_spin.sampling.diagnostics import summarize_diagnostics
        >>>
        >>> # Generate MCMC trajectory
        >>> model = IsingModel.create_random(n_spins=10, key=jax.random.PRNGKey(0))
        >>> _, trajectory = gibbs_chain(
        ...     model, n_steps=2000, key=jax.random.PRNGKey(1),
        ...     return_trajectory=True
        ... )
        >>>
        >>> # Compute and print all diagnostics
        >>> diagnostics = summarize_diagnostics(trajectory)
        MCMC Diagnostics Summary
        ========================
        Trajectory shape: (2000, 10)

        Effective Sample Size (ESS):
          Average: 382.4
          Range: [341.2, 428.9]
          Min ESS spin: 3

        Integrated Autocorrelation Time (IAT):
          Average: 5.23
          Range: [4.66, 5.86]

        Convergence (Split R-hat):
          Max R-hat: 1.02
          All R-hat < 1.1: True

        >>> # Access individual diagnostics
        >>> diagnostics['ess']
        382.4
        >>> diagnostics['rhat']
        array([1.01, 1.02, 1.00, ...])

    Notes:
        This function provides a quick overview of MCMC quality. Key things
        to check:

        1. ESS should be reasonably large (> 100 is good, > 500 is excellent)
        2. IAT should be small (< 10 is good, < 5 is excellent)
        3. R-hat should be close to 1.0 (< 1.05 is good, < 1.01 is excellent)
        4. ACF should decay quickly (reaching ~0 within max_lag)

        If diagnostics look poor:
        - Increase burn-in to allow chain to reach equilibrium
        - Run chain longer to get more samples
        - Increase thinning to reduce autocorrelation
        - Check if model parameters are reasonable
    """
    n_steps, n_spins = trajectory.shape

    # Compute all diagnostics
    ess = compute_ess(trajectory, max_lag=max_lag, per_spin=False)
    ess_per_spin = compute_ess(trajectory, max_lag=max_lag, per_spin=True)
    iat = compute_integrated_autocorr_time(trajectory, max_lag=max_lag, per_spin=False)
    iat_per_spin = compute_integrated_autocorr_time(trajectory, max_lag=max_lag, per_spin=True)
    rhat = compute_split_rhat(trajectory, n_splits=2)
    acf = compute_autocorrelation(trajectory, max_lag=max_lag, per_spin=False)

    diagnostics = {
        'ess': float(ess),
        'ess_per_spin': ess_per_spin,
        'iat': float(iat),
        'iat_per_spin': iat_per_spin,
        'rhat': rhat,
        'acf': acf,
        'n_steps': n_steps,
        'n_spins': n_spins,
    }

    if print_summary:
        print("MCMC Diagnostics Summary")
        print("=" * 50)
        print(f"Trajectory shape: ({n_steps}, {n_spins})")
        print()
        print("Effective Sample Size (ESS):")
        print(f"  Average: {ess:.1f}")
        print(f"  Range: [{jnp.min(ess_per_spin):.1f}, {jnp.max(ess_per_spin):.1f}]")
        print(f"  Min ESS spin: {jnp.argmin(ess_per_spin)}")
        print()
        print("Integrated Autocorrelation Time (IAT):")
        print(f"  Average: {iat:.2f}")
        print(f"  Range: [{jnp.min(iat_per_spin):.2f}, {jnp.max(iat_per_spin):.2f}]")
        print()
        print("Convergence (Split R-hat):")
        print(f"  Max R-hat: {jnp.max(rhat):.3f}")
        print(f"  All R-hat < 1.1: {jnp.all(rhat < 1.1)}")
        print(f"  All R-hat < 1.05: {jnp.all(rhat < 1.05)}")
        print()

    return diagnostics
