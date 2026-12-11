# cucount-style frontend (`jzradius.types`)

`jzradius.types` is a drop-in neighbour of `cucount.types` for isotropic
two-point counts: same constructor shapes, same call signature, same
`lsstypes` output containers.  The intended switch is two import lines:

```python
# before
from cucount.types import count2, count2_soft
from cucount.jax import Particles, BinAttrs, MeshAttrs

# after
from jzradius.types import count2, count2_soft
from jzradius.types import Particles, BinAttrs, MeshAttrs
```

`lsstypes` is optional and imported lazily: install it with
`pip install jzradius[types]`.  Importing `jzradius.types` only needs JAX.

## Usage

```python
import numpy as np
from jzradius.types import Particles, BinAttrs, MeshAttrs, count2, count2_soft

pos = np.random.uniform(0.0, 2000.0, (500_000, 3))
w = np.ones(len(pos))
edges = np.geomspace(0.5, 40.0, 26)

particles = Particles(positions=pos, weights=w)
battrs = BinAttrs(s=edges)                     # only the s axis
mattrs = MeshAttrs(boxsize=2000.0)             # periodic by default

dd = count2(particles, battrs=battrs, mattrs=mattrs)["weight"]
# <lsstypes.Count2>; dd.values('counts'), dd.norm, dd.attrs['wsum']

dd_soft = count2_soft(particles, battrs=battrs, mattrs=mattrs)["weight"]
dd_soft.attrs['soft_alpha']                    # 0.5: sigma_b = alpha * ds_b
```

A cross count is the same call with two `Particles`:

```python
dr = count2(data, randoms, battrs=battrs, mattrs=mattrs)["weight"]
```

The result is `{"weight": Count2}` exactly as in cucount (the key is the
native weight-column name; only plain weights are served).

## Conventions (why the numbers match cucount)

* **Pair ordering.** jzradius enumerates each unordered pair once.  cucount
  reports an autocorrelation as *ordered* pairs, so the shim doubles the
  autocorrelation counts; a cross count is each `(query, source)` pair once in
  both libraries and is not doubled.
* **Normalisation.** `Count2.norm` is cucount's: `(sum w)^2 - sum w^2` for an
  autocorrelation and `sum w1 * sum w2` for a cross count, replicated over
  bins.  jzradius's unique enumeration never contains the diagonal, so no
  self-pair subtraction is needed (cucount does it explicitly).
* **`attrs`.** `wsum` is `[sum w1, sum w2]`; the soft container additionally
  records `soft_alpha`, `soft_sigma` and `soft_norm`.

On the CPU mirror the autocorrelation and cross counts agree with
`cucount.types.count2` at the `1e-15` level (`tests/test_types.py`).
jzradius's soft kernel is cucount's `soft_norm='gaussian'` quadrature
estimator with `soft_pad=0`, the configuration that matches cucount's padded
default to `~1e-13` on the full LRG catalogue (D026 in
`docs/discrepancies.md`).

## Soft options

| argument | behaviour |
|---|---|
| `soft_sigma=None` | half a bin, matching cucount (`soft_alpha = 0.5`). |
| `soft_sigma=<float>` | a uniform grid only: translated to `soft_alpha = sigma / ds`. |
| `soft_sigma=<array>` | accepted when `sigma_b / ds_b` is the same for every bin; otherwise `NotImplementedError` (jzradius's width is a fixed fraction of the bin). |
| `soft_alpha=<float>` | direct control, the native jzradius parameter. |
| `soft_cutoff`, `soft_norm`, `soft_pad` | jzradius's kernel has fixed taps at `1e-13`, implements `soft_norm='gaussian'`, and has no buffer bins; other values raise. |
| `soft_mu_*` | rejected: there is no `mu`/`pole` axis. |

## Limits

The shim is deliberately narrow, and every unsupported request raises instead
of being ignored:

* isotropic separation bins only (`BinAttrs(s=...)`); `mu`, `pole`, `theta`
  and `k` raise.  Multipoles (`Count2Poles`), `theta` and `(rp, pi)` are
  planned in `PLAN_MULTIPOLES.md`;
* no jackknife splits (`spattrs` with `nsplits`), selections (`sattrs`),
  spin/bitwise weights (`wattrs`), `exchange`, or sharding;
* no `count3`;
* `lsstypes` containers are not pytrees, so a function that returns one cannot
  be `jax.jit`-ed.  Under `jit` use the array API
  (`jzradius.radius_softmax_histogram`) and wrap the result outside, exactly as
  with cucount.

The CPU mirror is eager-only (host tree building), so on CPU the shim runs
eagerly; on a GPU it composes with `jit`/`grad` like the rest of jzradius.
