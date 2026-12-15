# Inference

Call `jxs.fit(X, method, *, init_model=None, key=None)` with an explicit frozen method specification. Omit `init_model` (or pass `None`) to use the method's default initializer; pass `init_model=` to warm-start, fit a structured/custom model, or incrementally update an `Ising` model with `Hebb` or `Storkey`. Closed-form analytic specifications, `IndependentMLE`, and `KanterSompolinsky` construct the model directly and require `init_model=None`. Equilibrium methods take configurations of shape `(M, N)`. `KineticMLE` takes an ordered trajectory of shape `(T, N)` or a batch of trajectories of shape `(B, T, N)`.

When a method supports Optax minibatching, a `batch_size` smaller than the dataset draws rows uniformly with replacement at every optimizer step. A batch size equal to the dataset size uses all rows, as does `batch_size=None`.

```python
import jax_spin as jxs
from jax_spin import inference as inf

pl = jxs.fit(X, inf.Pseudolikelihood())
fit = jxs.fit(X, inf.MLE(reweight=inf.SNIS()), init_model=pl.model, key=k_fit)
kinetic_fit = jxs.fit(trajectory, inf.KineticMLE())
pair_fit = inf.fit_transitions(states, next_states)  # defaults to KineticMLE()

m, s2 = jxs.stats.moments(X)
approx = inf.fit_moments(inf.Bethe(), magnetizations=m, second_moments=s2)
```

MLE and NCE require a PRNG key. Joint pseudolikelihood requires a key when its Optax batch size is smaller than the dataset. Other built-in methods are deterministic (and accept and ignore `key` if passed).

A third-party fitter can be passed as `inf.FitAdapter(fit_fn)`. Define `fit_fn(X, *, init_model, key)` to return a `FitResult` or a subclass, accepting `init_model=None` and `key=None` when omitted. Callbacks validate their own input and model requirements.

| Specification | Details |
| --- | --- |
| `MeanField`, `TAP`, `IndependentPair`, `SessakMonasson`, `Bethe`, `IndependentMLE` | [Closed-form estimators](analytic.md) |
| `Hebb`, `Storkey`, `KanterSompolinsky` (`HopfieldPseudoinverse`) | [Associative-memory learning rules](associative.md) |
| `Pseudolikelihood`, `DecoupledPseudolikelihood` | [Joint and per-site pseudolikelihood](pseudolikelihood.md) |
| `ExactMLE`, `MLE`, `SNIS` | [Exact and MCMC maximum likelihood](mle.md) |
| `NCE` | [Noise-contrastive estimation](nce.md) |
| `KineticMLE` | [Conditional maximum likelihood](kinetic.md) |

## Moments

Use exactly one of `covariance=` or `second_moments=`. The expected diagonals are `1 - m**2` and `1`, respectively. For intentionally altered diagonals, such as after covariance denoising, choose a method with `validate=False` to use the supplied matrix as is. `ExactMLE` accepts an optional dense `init_model=` for moment fitting.

## Fit results

`FitResult.model` holds the fitted model. `history` is the solver's scalar trace and `metric` identifies the quantity it tracks. `converged` reports the stopping criterion when enabled, `n_steps` is the length of the trace, and `diagnostics` holds method-specific summaries. Closed-form results have `history=None` and `n_steps == 0`.

| Trace metric | Quantity |
| --- | --- |
| `penalized_nlpl` | Negative conditional log probabilities summed over sites and averaged per configuration, in nats, plus the penalty. Optax can record minibatch values. |
| `penalized_site_nlpl` | Penalized negative log-pseudolikelihood of the independent site regressions, summed over sites and averaged per configuration, before symmetrization. |
| `penalized_nll` | Mean exact negative log-likelihood per configuration, in nats, plus the penalty. |
| `penalized_transition_nll` | Mean transition negative log-likelihood per state pair, in nats, plus the penalty. |
| `penalized_nce_loss` | Noise-contrastive logistic objective, in nats, with the noise contribution weighted by `nu`, plus the penalty. |
| `penalized_gradient_norm_sq` | Squared parameter-space norm of the projected MCMC-MLE gradient estimate including the penalty. |

When available, `final_data_loss` is the unregularized full-data loss on the returned model, including the symmetric model for decoupled pseudolikelihood. For that fitter, `history` and `converged` describe the site regressions. NCE returns `NCEResult` with `log_z`, and its `final_data_loss` is mean NLL with that learned normalizer. MCMC-MLE reports a data loss when its fitted model supplies an exact normalizer. Closed-form independent fitting reports its exact mean NLL.

## Solvers and constraints

Deterministic iterative estimators choose L-BFGS for smooth objectives and FISTA when L1 or a box constraint requires a proximal step. L-BFGS supports masks and differentiable projections for smooth full-batch objectives. FISTA uses soft-thresholding for L1 and supports masks and box constraints. FISTA also applies general projections after the proximal step, with convergence depending on the chosen projection. Optax applies masks, box constraints, and general projections to each update and uses a zero-at-zero L1 subgradient. Use `ApplyMask` on joint, decoupled pseudolikelihood, and kinetic paths. Decoupled pseudolikelihood requires a symmetric mask. Kinetic site regressions support directed masks and self-loops. A projection establishes the feasible starting point before filters freeze leaves. Subsequent updates keep those frozen values. A general projection must be compatible with the selected frozen leaves to keep every constraint satisfied. See [constraints and filters](../utilities.md).

Fitting orchestrates validation, stopping criteria, and progress on the host. JAX transformations apply to the numerical kernels called internally by the methods.
