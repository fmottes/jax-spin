"""Gradient-based inference methods for Ising models.

This module implements iterative optimization-based approaches for inferring Ising
model parameters. Unlike analytic methods, these use gradient descent/ascent and
may require sampling from the model.

Methods
-------
- MCMC-MLE: Maximum likelihood estimation with MCMC sampling
- SNIS-MLE: Self-normalized importance sampling MLE (sample reuse)
- Pseudolikelihood: Sampling-free pseudolikelihood maximization

References
----------
.. [1] Ackley, Hinton, & Sejnowski (1985). "A learning algorithm for Boltzmann
       machines." Cognitive Science, 9(1), 147-169.

.. [2] Besag (1975). "Statistical analysis of non-lattice data."
       The Statistician, 24(3), 179-195.

.. [3] Burda, Grosse, & Salakhutdinov (2015). "Importance weighted autoencoders."
       arXiv:1509.00519.

.. [4] Nguyen, Zecchina, & Berg (2017). "Inverse statistical problems: from the
       inverse Ising problem to data science." Advances in Physics, 66(3), 197-261.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from tqdm import tqdm

from jax_spin.models import IsingModel
from jax_spin.sampling import gibbs_ensemble
from jax_spin.stats import compute_correlations, compute_magnetizations, validate_spin_data


@dataclass
class InferenceResult:
    """Result from gradient-based inference.

    Attributes:
        model (IsingModel): Inferred Ising model.
        losses (jnp.ndarray): Training losses per epoch (length may be < n_epochs if stopped early).
        n_epochs_completed (int): Number of epochs completed.
    """

    model: IsingModel
    losses: jnp.ndarray
    n_epochs_completed: int


def _symmetrize_gradient(grad: IsingModel) -> IsingModel:
    """Enforce J symmetry and zero diagonal on gradient.

    Args:
        grad (IsingModel): Gradient to symmetrize.

    Returns:
        IsingModel: Symmetrized gradient with J_ii = 0.
    """
    J_sym = (grad.J + grad.J.T) / 2
    J_sym = J_sym.at[jnp.diag_indices_from(J_sym)].set(0)
    return eqx.tree_at(lambda m: m.J, grad, J_sym)


def _initialize_model(
    n_spins: int,
    initial_model: IsingModel | None,
    key: jnp.ndarray,
) -> IsingModel:
    """Initialize model for gradient-based inference.

    Args:
        n_spins (int): Number of spins.
        initial_model (IsingModel | None): Pre-initialized model. If None, random initialization is used.
        key (jnp.ndarray): JAX random key for initialization.

    Returns:
        IsingModel: Initialized model.
    """
    if initial_model is not None:
        return initial_model

    # Random initialization
    key_J, key_h = jax.random.split(key)

    J = jax.random.normal(key_J, (n_spins, n_spins))
    J = (J + J.T) / 2
    J = J.at[jnp.diag_indices(n_spins)].set(0)

    h = jax.random.normal(key_h, (n_spins,))

    return IsingModel(J=J, h=h)


@eqx.filter_jit
def _mcmc_mle_update_step(
    model: IsingModel,
    opt_state: Any,
    samples: jnp.ndarray,
    m_data: jnp.ndarray,
    corr_data: jnp.ndarray,
    l1_reg: float,
    l2_reg: float,
    opt: optax.GradientTransformation,
):
    """JIT-compiled update step for MCMC-MLE."""
    # Compute model statistics
    m_model = compute_magnetizations(samples)
    corr_model = compute_correlations(samples)

    # Compute log-likelihood gradient
    dL_dJ = corr_data - corr_model
    dL_dh = m_data - m_model

    # Apply regularization
    if l1_reg > 0.0:
        dL_dJ = dL_dJ - l1_reg * jnp.sign(model.J)
        dL_dh = dL_dh - l1_reg * jnp.sign(model.h)

    if l2_reg > 0.0:
        dL_dJ = dL_dJ - l2_reg * model.J
        dL_dh = dL_dh - l2_reg * model.h

    # Negate for gradient descent (optax minimizes, we want to maximize)
    grad = IsingModel(J=-dL_dJ, h=-dL_dh)

    # Enforce constraints
    grad = _symmetrize_gradient(grad)

    # Update model
    updates, opt_state = opt.update(grad, opt_state, model)
    model = eqx.apply_updates(model, updates)

    # Track loss (gradient magnitude as proxy)
    loss = jnp.sum(dL_dJ**2) + jnp.sum(dL_dh**2)

    return model, opt_state, loss


def fit_mcmc_mle(
    X: jnp.ndarray,
    *,
    n_epochs: int = 1000,
    burn_in: int = 100,
    thinning: int = 10,
    n_samples: int = 100,
    learning_rate: float = 1e-3,
    l1_reg: float = 0.0,
    l2_reg: float = 0.0,
    optimizer: Callable = optax.adam,
    initial_model: IsingModel | None = None,
    key: jnp.ndarray,
    verbose: bool = True,
    validate: bool = True,
) -> InferenceResult:
    """Infer Ising model using MCMC-based maximum likelihood estimation.

    This method uses gradient ascent on the log-likelihood, where gradients are
    estimated by MCMC sampling from the current model. This is the standard
    approach for training Boltzmann machines.

    Args:
        X (jnp.ndarray): Observed spin configurations of shape (n_samples, n_spins).
        n_epochs (int, optional): Number of gradient updates. Default is 1000.
        burn_in (int, optional): MCMC burn-in steps before collecting samples. Default is 100.
        thinning (int, optional): MCMC thinning (steps between samples). Default is 10.
        n_samples (int, optional): Number of MCMC samples per gradient estimate. Default is 100.
        learning_rate (float, optional): Learning rate for optimizer. Default is 1e-3.
        l1_reg (float, optional): L1 regularization strength. Default is 0.0 (no regularization).
        l2_reg (float, optional): L2 regularization strength. Default is 0.0 (no regularization).
        optimizer (Callable, optional): Optax optimizer factory. Default is optax.adam.
        initial_model (IsingModel | None, optional): Initial model. If None, uses random initialization. Default is None.
        key (jnp.ndarray): JAX random key.
        verbose (bool, optional): If True, show progress bar. Default is True.
        validate (bool, optional): If True, validate input data. Default is True.

    Returns:
        InferenceResult: Result containing inferred model and training losses.

    Notes:
        The log-likelihood gradient for the Ising model is:

        .. math::
            \\frac{\\partial \\log L}{\\partial J_{ij}} = \\langle s_i s_j \\rangle_\\text{data}
                                                          - \\langle s_i s_j \\rangle_\\text{model}

            \\frac{\\partial \\log L}{\\partial h_i} = \\langle s_i \\rangle_\\text{data}
                                                      - \\langle s_i \\rangle_\\text{model}

        The model statistics are estimated by MCMC sampling. This is *gradient ascent*
        (maximizing likelihood), so we negate gradients for optax which minimizes.

        **Advantages:**
        - Theoretically principled (MLE)
        - Asymptotically efficient estimator
        - Works for any system size

        **Disadvantages:**
        - Expensive (requires MCMC per gradient)
        - Slow convergence for large systems
        - Can be unstable without careful tuning

        **Best for:**
        - Small to medium systems (N < 50)
        - When computational budget allows
        - Research/benchmarking against other methods

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> from jax_spin.inference.gradient import fit_mcmc_mle
        >>>
        >>> # Generate synthetic data
        >>> key = jax.random.PRNGKey(0)
        >>> X = jnp.array([[1, 1, -1], [1, -1, 1], [-1, 1, 1], [-1, -1, -1]])
        >>>
        >>> # Infer model
        >>> result = fit_mcmc_mle(X, n_epochs=100, key=key, verbose=False)
        >>> print(result.model.J.shape)  # (3, 3)
        >>> print(result.losses.shape)   # (100,)

    See Also:
        fit_snis_mle: More sample-efficient SNIS variant
        fit_pseudolikelihood: Sampling-free alternative

    References:
        .. [1] Ackley, Hinton, & Sejnowski (1985) - Original Boltzmann machine learning
        .. [2] Nguyen et al. (2017) - Review of inverse Ising methods
    """
    if validate:
        validate_spin_data(X)

    n_data, n_spins = X.shape

    # Compute data statistics
    m_data = compute_magnetizations(X)
    corr_data = compute_correlations(X)

    # Initialize model
    key, subkey = jax.random.split(key)
    model = _initialize_model(n_spins, initial_model, subkey)

    # Initialize optimizer
    opt = optimizer(learning_rate=learning_rate)
    opt_state = opt.init(model)

    # Initialize MCMC chain
    key, subkey = jax.random.split(key)
    current_state = 2 * jax.random.bernoulli(subkey, p=0.5, shape=(n_spins,)) - 1

    # Pre-burn the chain
    key, subkey = jax.random.split(key)
    current_state = gibbs_ensemble(
        model,
        n_samples=1,
        burn_in=burn_in,
        thinning=0,
        initial_state=current_state,
        key=subkey,
    )[0]

    losses = []
    pbar = tqdm(range(n_epochs), disable=not verbose, desc="MCMC-MLE")

    for epoch in pbar:
        try:
            # Sample from current model
            key, subkey = jax.random.split(key)
            samples = gibbs_ensemble(
                model,
                n_samples=n_samples,
                burn_in=burn_in,
                thinning=thinning,
                initial_state=current_state,
                key=subkey,
            )

            # Update model
            model, opt_state, loss = _mcmc_mle_update_step(
                model, opt_state, samples, m_data, corr_data, l1_reg, l2_reg, opt
            )

            losses.append(float(loss))

            if verbose:
                pbar.set_postfix({"loss": f"{loss:.4f}"})

            # Update chain state from samples
            key, subkey = jax.random.split(key)
            idx = jax.random.randint(subkey, (), 0, n_samples)
            current_state = samples[idx]

        except KeyboardInterrupt:
            if verbose:
                print(f"\nStopped early at epoch {epoch}")
            break

    return InferenceResult(
        model=model,
        losses=jnp.array(losses),
        n_epochs_completed=len(losses),
    )


def _pseudolikelihood_loss(
    model: IsingModel,
    X_batch: jnp.ndarray,
    l1_reg: float,
    l2_reg: float,
) -> float:
    """Negative mean log-pseudolikelihood with regularization."""
    nlpl = eqx.filter_vmap(model.neg_log_pseudolikelihood)(X_batch)
    loss = jnp.mean(nlpl)

    if l1_reg > 0.0:
        loss = loss + l1_reg * (jnp.sum(jnp.abs(model.J)) + jnp.sum(jnp.abs(model.h)))

    if l2_reg > 0.0:
        loss = loss + l2_reg * (jnp.sum(model.J**2) + jnp.sum(model.h**2))

    return loss


@eqx.filter_jit
def _pseudolikelihood_update_step(
    model: IsingModel,
    opt_state: Any,
    X_batch: jnp.ndarray,
    l1_reg: float,
    l2_reg: float,
    opt: optax.GradientTransformation,
):
    """JIT-compiled update step for pseudolikelihood."""
    loss, grad = eqx.filter_value_and_grad(_pseudolikelihood_loss)(model, X_batch, l1_reg, l2_reg)
    grad = _symmetrize_gradient(grad)
    updates, opt_state = opt.update(grad, opt_state, model)
    model = eqx.apply_updates(model, updates)
    return model, opt_state, loss


def fit_pseudolikelihood(
    X: jnp.ndarray,
    *,
    n_epochs: int = 1000,
    learning_rate: float = 1e-3,
    l1_reg: float = 0.0,
    l2_reg: float = 0.0,
    optimizer: Callable = optax.adam,
    initial_model: IsingModel | None = None,
    key: jnp.ndarray,
    verbose: bool = True,
    validate: bool = True,
) -> InferenceResult:
    """Infer Ising model by minimizing pseudolikelihood.

    Pseudolikelihood is a sampling-free alternative to full MLE that optimizes
    the product of conditional probabilities P(s_i | s_{-i}) instead of the
    joint probability P(s). This is much faster than MCMC-MLE but less
    statistically efficient.

    Args:
        X (jnp.ndarray): Observed spin configurations of shape (n_samples, n_spins).
        n_epochs (int, optional): Number of gradient updates. Default is 1000.
        learning_rate (float, optional): Learning rate for optimizer. Default is 1e-3.
        l1_reg (float, optional): L1 regularization strength. Default is 0.0.
        l2_reg (float, optional): L2 regularization strength. Default is 0.0.
        optimizer (Callable, optional): Optax optimizer factory. Default is optax.adam.
        initial_model (IsingModel | None, optional): Initial model. If None, uses random initialization. Default is None.
        key (jnp.ndarray): JAX random key.
        verbose (bool, optional): If True, show progress bar. Default is True.
        validate (bool, optional): If True, validate input data. Default is True.

    Returns:
        InferenceResult: Result containing inferred model and training losses.

    Notes:
        The pseudolikelihood is:

        .. math::
            PL(\\theta) = \\prod_n \\prod_i P(s_i^n | s_{-i}^n, \\theta)

        For the Ising model:

        .. math::
            P(s_i | s_{-i}) = \\sigma(s_i \\cdot h_{\\text{eff}, i})

            h_{\\text{eff}, i} = h_i + \\sum_j J_{ij} s_j

        where :math:`\\sigma(x) = 1/(1 + e^{-2x})`.

        The negative log-pseudolikelihood is:

        .. math::
            -\\log PL = \\sum_n \\sum_i \\log(1 + e^{-2 s_i h_{\\text{eff}, i}})

        **Advantages:**
        - Very fast (no sampling required)
        - Scales to large systems (N > 1000)
        - Stable convergence
        - JIT-compilable with automatic differentiation

        **Disadvantages:**
        - Less statistically efficient than MLE
        - Biased for small sample sizes
        - May underestimate correlations

        **Best for:**
        - Large systems where MCMC is prohibitive
        - Quick baseline estimates
        - When speed is critical

    Examples:
        >>> from jax_spin.inference.gradient import fit_pseudolikelihood
        >>>
        >>> result = fit_pseudolikelihood(X, n_epochs=500, key=key, verbose=False)
        >>> # Much faster than MCMC-MLE

    See Also:
        fit_mcmc_mle: More accurate but slower MLE
        fit_snis_mle: Sample-efficient SNIS alternative

    References:
        .. [1] Besag (1975) - Original pseudolikelihood paper
        .. [2] Aurell & Ekeberg (2012) - Inverse Ising via pseudolikelihood
    """
    if validate:
        validate_spin_data(X)

    n_data, n_spins = X.shape

    # Initialize model
    key, subkey = jax.random.split(key)
    model = _initialize_model(n_spins, initial_model, subkey)

    # Initialize optimizer
    opt = optimizer(learning_rate=learning_rate)
    opt_state = opt.init(model)

    losses = []
    pbar = tqdm(range(n_epochs), disable=not verbose, desc="Pseudolikelihood")

    for epoch in pbar:
        try:
            # Update model
            model, opt_state, loss = _pseudolikelihood_update_step(
                model, opt_state, X, l1_reg, l2_reg, opt
            )

            losses.append(float(loss))

            if verbose:
                pbar.set_postfix({"loss": f"{loss:.4f}"})

        except KeyboardInterrupt:
            if verbose:
                print(f"\nStopped early at epoch {epoch}")
            break

    return InferenceResult(
        model=model,
        losses=jnp.array(losses),
        n_epochs_completed=len(losses),
    )


@eqx.filter_jit
def _snis_mle_update_step(
    model: IsingModel,
    opt_state: Any,
    samples: jnp.ndarray,
    E_ref: jnp.ndarray,
    m_data: jnp.ndarray,
    corr_data: jnp.ndarray,
    l1_reg: float,
    l2_reg: float,
    opt: optax.GradientTransformation,
):
    """JIT-compiled update step for SNIS-MLE."""
    # Compute importance weights
    E_model = eqx.filter_vmap(model.energy)(samples)
    weights = jax.nn.softmax(-(E_model - E_ref))

    # Compute weighted model statistics
    weighted_samples = samples * weights[:, None]
    m_model = jnp.sum(weighted_samples, axis=0)
    corr_model = samples.T @ weighted_samples

    # Compute gradient
    dL_dJ = corr_data - corr_model
    dL_dh = m_data - m_model

    # Apply regularization
    if l1_reg > 0.0:
        dL_dJ = dL_dJ - l1_reg * jnp.sign(model.J)
        dL_dh = dL_dh - l1_reg * jnp.sign(model.h)

    if l2_reg > 0.0:
        dL_dJ = dL_dJ - l2_reg * model.J
        dL_dh = dL_dh - l2_reg * model.h

    # Negate for gradient descent
    grad = IsingModel(J=-dL_dJ, h=-dL_dh)

    # Enforce constraints
    grad = _symmetrize_gradient(grad)

    # Update model
    updates, opt_state = opt.update(grad, opt_state, model)
    model = eqx.apply_updates(model, updates)

    # Track loss
    loss = jnp.sum(dL_dJ**2) + jnp.sum(dL_dh**2)

    return model, opt_state, loss, weights


def fit_snis_mle(
    X: jnp.ndarray,
    *,
    n_epochs: int = 1000,
    burn_in: int = 100,
    thinning: int = 10,
    n_samples: int = 100,
    ess_threshold: float = 0.95,
    ess_type: str = "perplexity",
    learning_rate: float = 1e-3,
    l1_reg: float = 0.0,
    l2_reg: float = 0.0,
    optimizer: Callable = optax.adam,
    initial_model: IsingModel | None = None,
    key: jnp.ndarray,
    verbose: bool = True,
    validate: bool = True,
) -> InferenceResult:
    """Infer Ising model using Self-Normalized Importance Sampling MLE.

    SNIS-MLE improves upon MCMC-MLE by reusing samples via importance weighting,
    only resampling when the effective sample size (ESS) drops below a threshold.
    This can be much more sample-efficient than naive MCMC-MLE.

    Args:
        X (jnp.ndarray): Observed spin configurations of shape (n_samples, n_spins).
        n_epochs (int, optional): Number of gradient updates. Default is 1000.
        burn_in (int, optional): MCMC burn-in steps. Default is 100.
        thinning (int, optional): MCMC thinning steps. Default is 10.
        n_samples (int, optional): Number of samples to draw when resampling. Default is 100.
        ess_threshold (float, optional): Resample when ESS/n_samples < threshold. Default is 0.5.
        ess_type (str, optional): ESS metric: "variance" (1/Σw²) or "perplexity" (exp(-Σw log w)).
            Default is "perplexity".
        learning_rate (float, optional): Learning rate. Default is 1e-3.
        l1_reg (float, optional): L1 regularization. Default is 0.0.
        l2_reg (float, optional): L2 regularization. Default is 0.0.
        optimizer (Callable, optional): Optax optimizer factory. Default is optax.adam.
        initial_model (IsingModel | None, optional): Initial model. If None, random initialization. Default is None.
        key (jnp.ndarray): JAX random key.
        verbose (bool, optional): Show progress bar. Default is True.
        validate (bool, optional): Validate input. Default is True.

    Returns:
        InferenceResult: Result with inferred model and losses.

    Notes:
        SNIS reweights samples from a reference distribution P_ref to estimate
        expectations under the current model P_model:

        .. math::
            \\langle f(s) \\rangle_{\\text{model}} \\approx \\sum_i w_i f(s_i)

        where the normalized importance weights are:

        .. math::
            w_i = \\frac{\\exp(-E_{\\text{model}}(s_i) + E_{\\text{ref}}(s_i))}
                       {\\sum_j \\exp(-E_{\\text{model}}(s_j) + E_{\\text{ref}}(s_j))}

        The effective sample size (ESS) measures how much information the weighted
        samples contain. When ESS is low, the samples are reweighted from an
        outdated reference and should be regenerated.

        **ESS Metrics:**

        - Variance: :math:`\\text{ESS} = 1 / \\sum_i w_i^2`
        - Perplexity: :math:`\\text{ESS} = \\exp(-\\sum_i w_i \\log w_i)`

        **Advantages over MCMC-MLE:**
        - More sample-efficient (reuses samples)
        - Fewer MCMC runs required
        - Can be much faster in practice

        **Disadvantages:**
        - More complex to implement
        - ESS threshold requires tuning
        - Can be unstable if ESS threshold too low

        **Best for:**
        - Medium systems (N = 20-100)
        - When sampling is expensive
        - When gradient variance is high

    Examples:
        >>> from jax_spin.inference.gradient import fit_snis_mle
        >>>
        >>> result = fit_snis_mle(
        ...     X,
        ...     n_epochs=1000,
        ...     ess_threshold=0.5,
        ...     key=key,
        ...     verbose=True
        ... )
        >>> # Will print resampling statistics

    See Also:
        fit_mcmc_mle: Standard MCMC-MLE
        fit_pseudolikelihood: Sampling-free alternative

    References:
        .. [1] Burda et al. (2015) - Importance weighted autoencoders
        .. [2] Ionides (2008) - Truncated importance sampling
    """
    if validate:
        validate_spin_data(X)

    n_data, n_spins = X.shape

    # Validate ESS type
    if ess_type not in ("variance", "perplexity"):
        raise ValueError(f"ess_type must be 'variance' or 'perplexity', got {ess_type}")

    # Compute data statistics
    m_data = compute_magnetizations(X)
    corr_data = compute_correlations(X)

    # Initialize model
    key, subkey = jax.random.split(key)
    model = _initialize_model(n_spins, initial_model, subkey)

    # Initialize optimizer
    opt = optimizer(learning_rate=learning_rate)
    opt_state = opt.init(model)

    # ESS function
    def compute_ess(weights: jnp.ndarray) -> float:
        """Compute effective sample size from normalized weights."""
        if ess_type == "variance":
            # Avoid division by zero
            sum_sq = jnp.sum(weights**2)
            return jnp.where(sum_sq > 0, 1.0 / sum_sq, 0.0)
        else:  # perplexity
            # Avoid log(0) by clipping
            log_w = jnp.where(weights > 0, jnp.log(weights), 0.0)
            return jnp.exp(-jnp.sum(weights * log_w))

    # Initialize - samples will be generated on first iteration
    samples = None
    weights = None
    E_ref = None
    n_resample_triggered = 0

    losses = []
    pbar = tqdm(range(n_epochs), disable=not verbose, desc="SNIS-MLE")

    for epoch in pbar:
        try:
            # Check if we need to resample (or if this is first iteration)
            if samples is None or weights is None:
                need_resample = True
                ess = 0.0
            else:
                ess = compute_ess(weights)
                need_resample = ess < ess_threshold * n_samples

            if need_resample:
                # Resample from current model
                if samples is None:
                    # First iteration: initialize chain
                    key, subkey = jax.random.split(key)
                    initial_state = 2 * jax.random.bernoulli(subkey, p=0.5, shape=(n_spins,)) - 1
                else:
                    # Use last sample as initial state
                    initial_state = samples[-1]

                key, subkey = jax.random.split(key)
                samples = gibbs_ensemble(
                    model,
                    n_samples=n_samples,
                    burn_in=burn_in,
                    thinning=thinning,
                    initial_state=initial_state,
                    key=subkey,
                )

                # Update reference model and energies
                ref_model = model
                E_ref = eqx.filter_vmap(ref_model.energy)(samples)

                n_resample_triggered += 1

            # Update model
            model, opt_state, loss, weights = _snis_mle_update_step(
                model, opt_state, samples, E_ref, m_data, corr_data, l1_reg, l2_reg, opt
            )

            losses.append(float(loss))

            if verbose:
                # Re-compute ess for display if we just resampled (weights changed)
                # Note: compute_ess is cheap
                ess = compute_ess(weights)
                pbar.set_postfix({"loss": f"{loss:.4f}", "ESS": f"{ess:.1f}"})

        except KeyboardInterrupt:
            if verbose:
                print(f"\nStopped early at epoch {epoch}")
            break

    if verbose and n_resample_triggered > 0:
        resample_rate = n_resample_triggered / len(losses) * 100
        print(f"Resampled {n_resample_triggered} times ({resample_rate:.1f}% of epochs)")

    return InferenceResult(
        model=model,
        losses=jnp.array(losses),
        n_epochs_completed=len(losses),
    )
