# Replica exchange normalization

`est.log_partition_from_pt(pt_result)` computes stepping-stone and thermodynamic integration (TI) estimates from the energy series in an existing replica exchange run. `jxs.log_partition(model, pt_spec, key=key)` samples and calls the same post-processor with point estimation. Both routes return `PTLogZResult` with the ladder and swap acceptance rates.

Use JAX's x64 mode for partition estimation to reduce rounding error in the energy reductions.

```python
import jax
import jax_spin as jxs
from jax_spin import estimation as est, sampling as smp

pt_spec = smp.ParallelTempering(n_betas=16, n_samples=1000)
with jax.enable_x64():
    pt = jxs.sample(model, pt_spec, key=k_pt)
    point = est.log_partition_from_pt(pt)
    with_errors = est.log_partition_from_pt(pt, block_size=20, key=k_boot)
    loss = jxs.nll(pt.samples, model, log_z=point)
```

`.log_z` is the stepping-stone estimate. It adds to the base log normalizer a sum of adjacent ladder log ratios, each computed as a log mean of exponential weights. `.log_z_ti` integrates the mean energy difference along the ladder with the trapezoidal rule.

## Monte Carlo standard errors

Supply both `block_size` and an independent PRNG `key` to compute `.log_z_std` and `.log_z_ti_std` from 1,000 bootstrap replicates. Each replicate draws complete contiguous blocks with replacement, using the same block indices across all replica rows and for both estimates. Blocks are nonoverlapping and start at the first retained time index. The point estimates use all retained times. Resampling uses the complete blocks, omitting a partial block at the end. A block size of one gives an IID bootstrap.

A block bootstrap assumes the retained series is approximately stationary and that the blocks are long enough to capture the relevant temporal dependence while leaving enough blocks for resampling. The TI error measures sampling uncertainty. TI quadrature error depends on the ladder spacing and curvature of the mean energy along the ladder.

Both standard errors are `None` when resampling is omitted or the series has fewer than two complete blocks. The requested method and block size are stored as static PyTree metadata. Close over the block size or mark it static when compiling the post-processor with JAX.
