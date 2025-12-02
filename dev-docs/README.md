# Development Documentation

This folder contains internal development documentation created during the transformation of the `inv-ising-tests` repository into the `jax-spin` library.

## Purpose

These documents provide:
- Historical context of the refactoring process
- Mathematical verification of implementations
- Critical reviews of algorithms
- Planning and design decisions
- Current project status for session continuity

## Document Index

### Planning & Architecture

**[PROJECT_STATUS.md](PROJECT_STATUS.md)** - **START HERE**
- **Most important document for resuming development**
- Current state: ~85% complete for v0.1.0
- What's implemented, what remains, how to continue
- Test coverage summary, known issues, quick start guide
- Recommended next steps

**[ISING_FOCUSED_PLAN.md](ISING_FOCUSED_PLAN.md)** - Original Implementation Plan
- Detailed 18-day plan for classic Ising models (v0.1.0)
- Phase-by-phase breakdown of implementation
- Package structure and success criteria
- Reference for understanding overall design

**[REFACTORING_PLAN.md](REFACTORING_PLAN.md)** - Overall Strategy
- 7-phase transformation plan from original code to library
- Higher-level than ISING_FOCUSED_PLAN
- Covers broader scope including future extensions

**[ARCHITECTURE_UPDATE.md](ARCHITECTURE_UPDATE.md)** - Extended Architecture
- Design for future versions (Potts, higher-order, custom potentials)
- Gauge fixing architecture
- Tooling decisions (ruff, mkdocs)
- Deferred for v0.2.0+

### Code Analysis

**[CURRENT_STATE_ANALYSIS.md](CURRENT_STATE_ANALYSIS.md)** - Original Codebase Inventory
- Comprehensive analysis of `fm_jax_v1/` and `ising_lib/`
- Identified 30+ issues to address
- Code duplication analysis
- Naming inconsistencies
- Missing tests

### Mathematical Verification

**[ANALYTIC_METHODS_REVIEW.md](ANALYTIC_METHODS_REVIEW.md)** - Critical Review
- Mathematical review of all 6 analytic methods
- Identified numerical issues (nan_to_num, arctanh singularities)
- Recommendations for implementation
- Status of each method (Keep/Review/Defer)

**[TAP_IP_VERIFICATION.md](TAP_IP_VERIFICATION.md)** - Literature Verification ⭐
- **Key verification document**
- Confirms TAP and IP implementations are state-of-the-art
- Detailed literature review (7+ papers)
- Comparison with standard formulations
- Full bibliography
- Proves implementations are NOT approximations but standard methods

**[GRADIENT_METHODS_REVIEW.md](GRADIENT_METHODS_REVIEW.md)** - Gradient Methods Review
- Mathematical verification of MCMC-MLE, SNIS, Pseudolikelihood
- Confirmed correct formulas
- Identified numerical stability fixes needed
- Recommendations for implementation

## How to Use This Folder

### For Resuming Development
1. **Start with**: [PROJECT_STATUS.md](PROJECT_STATUS.md)
2. **For context**: [ISING_FOCUSED_PLAN.md](ISING_FOCUSED_PLAN.md)
3. **For math questions**: [TAP_IP_VERIFICATION.md](TAP_IP_VERIFICATION.md)

### For Understanding Design Decisions
- Why TAP uses J = -C^{-1}? → [TAP_IP_VERIFICATION.md](TAP_IP_VERIFICATION.md)
- Why certain methods deferred? → [ANALYTIC_METHODS_REVIEW.md](ANALYTIC_METHODS_REVIEW.md)
- Why this package structure? → [ISING_FOCUSED_PLAN.md](ISING_FOCUSED_PLAN.md)
- What was wrong with original code? → [CURRENT_STATE_ANALYSIS.md](CURRENT_STATE_ANALYSIS.md)

### For Mathematical Verification
- Analytic methods: [ANALYTIC_METHODS_REVIEW.md](ANALYTIC_METHODS_REVIEW.md), [TAP_IP_VERIFICATION.md](TAP_IP_VERIFICATION.md)
- Gradient methods: [GRADIENT_METHODS_REVIEW.md](GRADIENT_METHODS_REVIEW.md)

## Implementation Status Summary

### ✅ Complete (Production-Ready)
- Package setup (pyproject.toml, structure)
- IsingModel with gauge transformations
- Gibbs and Metropolis samplers
- Statistics utilities
- 3 analytic methods: Mean Field, TAP, Independent Pair
- 3 gradient methods: MCMC-MLE, SNIS-MLE, Pseudolikelihood
- 100 tests (all passing), 94% coverage

### ⏳ In Progress
- User-facing documentation (API docs, tutorials)

### ⏸️ Deferred to v0.2.0
- Bethe approximation (needs paper verification)
- Sessak-Monasson approximation (needs paper verification)

## Key Insights from Documentation

### Mathematical Correctness
- **TAP**: The "practical TAP" approach (J from MF, iterate h) IS the standard method used in literature (Kappen & Rodríguez 1998, Aurell & Ekeberg 2012)
- **Independent Pair**: Using MF for fields IS standard practice (Cocco & Monasson 2012, Morcos et al. 2011)
- Both implementations match state-of-the-art formulations

### Numerical Stability
- Default epsilon 1e-7 for magnetization clipping (larger than float32 machine epsilon)
- L2 regularization 1e-8 prevents singular covariance matrices
- Proper edge case handling (no nan_to_num)

### Testing Philosophy
- Verify physics correctness, not just code correctness
- Test edge cases (extreme magnetizations, singular matrices)
- Statistical validation (parameter recovery, convergence)

## Timeline

This transformation was completed over multiple development sessions:
- **Initial analysis**: CURRENT_STATE_ANALYSIS.md
- **Planning**: ISING_FOCUSED_PLAN.md, ARCHITECTURE_UPDATE.md
- **Mathematical review**: ANALYTIC_METHODS_REVIEW.md, GRADIENT_METHODS_REVIEW.md
- **Implementation**: Phases 1-6 complete
- **Verification**: TAP_IP_VERIFICATION.md
- **Current status**: PROJECT_STATUS.md

## Next Steps

See [PROJECT_STATUS.md](PROJECT_STATUS.md) for detailed recommendations.

**Recommended**: Documentation sprint (2-3 days to v0.1.0 release)
- API documentation (auto-generated from docstrings)
- Tutorial notebooks
- Method comparison guide

## Notes

- These documents are for internal development reference
- User-facing documentation should go in `docs/` folder
- All mathematical claims in these documents are backed by literature citations
- Code implementation matches what's described in these verification documents
