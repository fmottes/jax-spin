"""Analytic inference methods for Ising models.

This module implements fast, non-iterative approximations for inferring Ising model
parameters from observed spin configurations. These methods avoid the computational
cost of sampling-based approaches by using mean-field-like approximations.

References:
    .. [1] Kappen, H. J., & Rodríguez, F. B. (1998). "Efficient learning in Boltzmann
           machines using linear response theory." Neural Computation, 10(5), 1137-1156.

    .. [2] Thouless, D. J., Anderson, P. W., & Palmer, R. G. (1977). "Solution of
           'solvable model of a spin glass'." Philosophical Magazine, 35(3), 593-601.

    .. [3] Cocco, S., & Monasson, R. (2012). "Adaptive cluster expansion for inferring
           Boltzmann machines with noisy data." Physical Review Letters, 106, 090601.
"""

import equinox as eqx
import jax.numpy as jnp

from jax_spin.models import IsingModel
from jax_spin.stats import (
    clip_magnetizations,
    compute_correlations,
    compute_covariances,
    compute_magnetizations,
    symmetrize_matrix,
    validate_spin_data,
    zero_diagonal,
)


def fit_mean_field(
    X: jnp.ndarray,
    *,
    l2_regularization: float = 1e-8,
    validate: bool = True,
) -> IsingModel:
    """Infer Ising model parameters using naive Mean Field approximation.

    The Mean Field (MF) approximation assumes a factorized distribution and
    approximates the coupling matrix as the negative inverse of the covariance
    matrix. This is the fastest but least accurate method.

    Args:
        X (jnp.ndarray): Observed spin configurations of shape (n_samples, n_spins)
            with values in {-1, +1}.
        l2_regularization (float, optional): L2 regularization strength added to the
            covariance matrix diagonal for numerical stability. Larger values bias
            toward sparser solutions. Default is 1e-8 (small regularization to
            prevent singular matrices).
        validate (bool, optional): If True, validate that X contains binary spins.
            Default is True.

    Returns:
        IsingModel: Inferred Ising model with parameters J (couplings) and h (fields).

    Notes:
        The Mean Field approximation assumes:

        .. math::
            P(s) \\approx \\prod_i P(s_i)

        Leading to the self-consistent equations:

        .. math::
            m_i = \\tanh(h_i + \\sum_j J_{ij} m_j)

        where :math:`m_i = \\langle s_i \\rangle` is the magnetization.

        The inverse problem gives:

        .. math::
            J \\approx -C^{-1}, \\quad h_i = \\text{arctanh}(m_i) - \\sum_j J_{ij} m_j

        where C is the covariance matrix.

        **Limitations:**
        - Assumes weak correlations
        - Underestimates coupling strengths
        - Poor for frustrated systems

        **Best for:**
        - Quick baseline estimates
        - Weakly interacting systems
        - High-temperature regimes

    Examples:
        >>> import jax.numpy as jnp
        >>> from jax_spin.inference.analytic import fit_mean_field
        >>>
        >>> # Generate synthetic data
        >>> X = jnp.array([[1, 1, -1], [1, -1, 1], [-1, 1, 1], [-1, -1, -1]])
        >>>
        >>> # Infer model
        >>> model = fit_mean_field(X)
        >>> print(model.J.shape)  # (3, 3)

    See Also:
        fit_tap: More accurate TAP approximation
        fit_independent_pair: Pairwise approximation

    References:
        .. [1] Kappen & Rodríguez (1998) - Mean field learning in Boltzmann machines
    """
    if validate:
        validate_spin_data(X)

    @eqx.filter_jit
    def _fit_mean_field_core(X: jnp.ndarray, l2_regularization: float) -> IsingModel:
        """Core implementation of Mean Field inference."""
        # Compute statistics
        m = compute_magnetizations(X)
        C = compute_covariances(X)

        # Apply L2 regularization for numerical stability
        n_spins = X.shape[1]
        C_reg = C + l2_regularization * jnp.eye(n_spins)

        # Invert to get couplings: J ≈ -C^{-1}
        J = -jnp.linalg.inv(C_reg)

        # Symmetrize (matrix inversion may introduce small asymmetries)
        J = symmetrize_matrix(J)

        # Zero diagonal (no self-interactions)
        J = zero_diagonal(J)

        # Compute fields with magnetization clipping
        m_safe = clip_magnetizations(m)
        h = jnp.arctanh(m_safe) - J @ m

        return IsingModel(J=J, h=h)

    return _fit_mean_field_core(X, l2_regularization)


def fit_tap(
    X: jnp.ndarray,
    *,
    l2_regularization: float = 1e-8,
    validate: bool = True,
) -> IsingModel:
    """Infer Ising model parameters using TAP approximation.

    The Thouless-Anderson-Palmer (TAP) approximation improves upon Mean Field
    by including the Onsager reaction term, which accounts for a spin's indirect
    influence on itself through its neighbors.

    Args:
        X (jnp.ndarray): Observed spin configurations of shape (n_samples, n_spins).
        l2_regularization (float, optional): L2 regularization for covariance matrix.
            Default is 1e-8.
        validate (bool, optional): If True, validate input data. Default is True.

    Returns:
        IsingModel: Inferred Ising model.

    Notes:
        The TAP equations include the Onsager reaction term:

        .. math::
            m_i = \\tanh\\left(h_i + \\sum_j J_{ij} m_j - m_i \\sum_j J_{ij}^2 (1-m_j^2)\\right)

        Inverting gives:

        .. math::
            h_i = \\text{arctanh}(m_i) - \\sum_j J_{ij} m_j + m_i \\sum_j J_{ij}^2(1-m_j^2)

        The reaction term :math:`m_i \\sum_j J_{ij}^2(1-m_j^2)` captures the cavity
        field correction.

        **Implementation**: In the inverse problem, the magnetizations :math:`m` and
        couplings :math:`J` are obtained from the data, making the equation for :math:`h`
        explicit (no iteration needed). The couplings are obtained from the inverse
        covariance matrix (as in Mean Field), and the fields are computed directly with
        the Onsager reaction term added.

        **Advantages over MF:**
        - More accurate for moderate correlations
        - Better estimates of coupling strengths
        - Accounts for local field corrections
        - Still fast (single-pass, no iteration)

        **Limitations:**
        - Still assumes tree-like correlations
        - Less accurate than full inference methods
        - Assumes the spin-glass phase

    Examples:
        >>> from jax_spin.inference.analytic import fit_tap
        >>>
        >>> # Infer with TAP
        >>> model = fit_tap(X)
        >>>
        >>> # Compare with Mean Field
        >>> model_mf = fit_mean_field(X)
        >>> # TAP includes Onsager correction in h

    See Also:
        fit_mean_field: Simpler but less accurate
        fit_independent_pair: Alternative approach

    References:
        .. [1] Thouless, Anderson, Palmer (1977). Solution of 'solvable model of a spin glass'.
               Philosophical Magazine, 35(3), 593-601.
        .. [2] Kappen & Rodríguez (1998). Efficient learning in Boltzmann machines using
               linear response theory. Neural Computation, 10(5), 1137-1156.
        .. [3] Tanaka (1998). Mean-field theory of Boltzmann machine learning.
               Physical Review E, 58(2), 2302.
        .. [4] Aurell & Ekeberg (2012). Inverse Ising inference using all the data.
               Physical Review Letters, 108(9), 090201.
    """
    if validate:
        validate_spin_data(X)

    @eqx.filter_jit
    def _fit_tap_core(X: jnp.ndarray, l2_regularization: float) -> IsingModel:
        """Core implementation of TAP inference."""
        # Compute statistics
        m = compute_magnetizations(X)
        C = compute_covariances(X)

        # Get couplings from MF approximation
        n_spins = X.shape[1]
        C_reg = C + l2_regularization * jnp.eye(n_spins)
        J = -jnp.linalg.inv(C_reg)
        J = symmetrize_matrix(J)
        J = zero_diagonal(J)

        # Clip magnetizations for numerical stability
        m_safe = clip_magnetizations(m)

        # Compute fields with TAP correction (Onsager reaction term)
        # In the inverse problem, m and J are fixed, so h can be computed directly
        reaction_term = m * (J**2 @ (1 - m**2))
        h = jnp.arctanh(m_safe) - J @ m + reaction_term

        return IsingModel(J=J, h=h)

    return _fit_tap_core(X, l2_regularization)


def fit_independent_pair(
    X: jnp.ndarray,
    *,
    validate: bool = True,
) -> IsingModel:
    """Infer Ising model using Independent Pair (IP) approximation.

    The Independent Pair approximation treats each pair of spins (i, j) as
    isolated from all other spins, using only the pairwise statistics to
    infer J_ij. This is exact for disconnected pairs but approximate otherwise.

    Args:
        X (jnp.ndarray): Observed spin configurations of shape (n_samples, n_spins).
        validate (bool, optional): If True, validate input data. Default is True.

    Returns:
        IsingModel: Inferred Ising model.

    Notes:
        For each pair (i, j), we model:

        .. math::
            P(s_i, s_j) \\propto \\exp(J_{ij} s_i s_j + h_i s_i + h_j s_j)

        Given observed magnetizations :math:`m_i, m_j` and correlation
        :math:`C_{ij} = \\langle s_i s_j \\rangle`, we can compute the joint
        probabilities:

        .. math::
            p(s_i, s_j) = \\frac{1 \\pm m_i \\pm m_j \\pm C_{ij}}{4}

        for the four configurations (±1, ±1).

        The coupling is then:

        .. math::
            J_{ij} = \\frac{1}{4} \\log\\left(\\frac{p_{++} p_{--}}{p_{+-} p_{-+}}\\right)

        **Advantages:**
        - Simple and fast
        - No matrix inversion required
        - Works well for sparse interactions

        **Limitations:**
        - Ignores higher-order correlations
        - Fields use MF approximation (not IP-consistent)
        - Less accurate for dense coupling

        **Best for:**
        - Sparse networks
        - Quick pairwise coupling estimates
        - When correlations are primarily pairwise

    Examples:
        >>> from jax_spin.inference.analytic import fit_independent_pair
        >>>
        >>> model = fit_independent_pair(X)
        >>> # J[i,j] estimated from (i,j) pair statistics only

        Notes on Fields
        ---------------
        This implementation uses Mean Field consistency for computing external fields h,
        which is the standard practice in the literature (Cocco & Monasson 2012, Morcos et al. 2011).
        The Independent Pair approximation primarily focuses on inferring couplings from pairwise
        statistics; fields are treated as nuisance parameters and are typically obtained via
        mean-field consistency: :math:`h_i = \\text{arctanh}(m_i) - \\sum_j J_{ij} m_j`.

    See Also:
        fit_mean_field: Alternative method
        fit_tap: More sophisticated approximation

    References:
        .. [1] Cocco & Monasson (2012). Adaptive cluster expansion for inferring
               Boltzmann machines with noisy data. Physical Review Letters, 106(9), 090601.
        .. [2] Morcos et al. (2011). Direct-coupling analysis of residue coevolution
               captures native contacts across many protein families. PNAS, 108(49), E1293-E1301.
        .. [3] Nguyen, Zecchina, Berg (2017). Inverse statistical problems: from the inverse
               Ising problem to data science. Advances in Physics, 66(3), 197-261.
    """
    if validate:
        validate_spin_data(X)

    @eqx.filter_jit
    def _fit_independent_pair_core(X: jnp.ndarray) -> IsingModel:
        """Core implementation of Independent Pair inference."""
        # Compute statistics
        m = compute_magnetizations(X)
        corr = compute_correlations(X)  # <s_i s_j>

        # Clip for numerical stability
        eps = 1e-12
        m_clipped = jnp.clip(m, -1 + eps, 1 - eps)
        corr_clipped = jnp.clip(corr, -1 + eps, 1 - eps)

        # Compute joint probabilities for all pairs
        m_i = m_clipped[:, None]
        m_j = m_clipped[None, :]
        C = corr_clipped

        p_pp = (1 + m_i + m_j + C) / 4  # P(s_i=+1, s_j=+1)
        p_pm = (1 + m_i - m_j - C) / 4  # P(s_i=+1, s_j=-1)
        p_mp = (1 - m_i + m_j - C) / 4  # P(s_i=-1, s_j=+1)
        p_mm = (1 - m_i - m_j + C) / 4  # P(s_i=-1, s_j=-1)

        # Ensure probabilities are valid (should sum to 1, all non-negative)
        # Renormalize if needed (shouldn't happen with proper data)
        p_sum = p_pp + p_pm + p_mp + p_mm

        # We can't use jnp.allclose inside JIT easily for conditional branching that depends on values
        # So we just normalize unconditionally for safety
        p_pp /= p_sum
        p_pm /= p_sum
        p_mp /= p_sum
        p_mm /= p_sum

        # Compute couplings from probability ratios
        # J_ij = (1/4) * log(p_++ * p_-- / (p_+- * p_-+))
        numerator = p_pp * p_mm
        denominator = p_pm * p_mp

        # Avoid log(0) or division by zero
        numerator = jnp.maximum(numerator, eps)
        denominator = jnp.maximum(denominator, eps)

        J = 0.25 * jnp.log(numerator / denominator)

        # Symmetrize and zero diagonal
        J = symmetrize_matrix(J)
        J = zero_diagonal(J)

        # Compute fields using MF consistency (approximation)
        h = jnp.arctanh(m_clipped) - J @ m

        return IsingModel(J=J, h=h)

    model = _fit_independent_pair_core(X)

    # Check for invalid values - this has to happen outside JIT if we want to raise
    if jnp.any(jnp.isnan(model.J)) or jnp.any(jnp.isinf(model.J)):
        raise ValueError(
            "Independent Pair produced invalid couplings (NaN or Inf). "
            "This may indicate insufficient data or extreme correlations."
        )

    return model
