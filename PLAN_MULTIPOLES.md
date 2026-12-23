# Plan: anisotropic pair counts — multipoles, theta and (s_perp, pi)

Status: **implemented through M8** (core scope: M1-M7, plus the M8 frontend
completion).  M1/M2 (hard multipoles, all LOS), M3 (soft multipoles,
`gaussian` and `softmax`), M4 (pole frontend, oracle harness, docs), M5 (hard
`theta`, plus cucount-style soft padding), M6 (hard `(s_perp, pi)`, signed
`pi`, all LOS), M7 (soft `theta`/`(s_perp, pi)`, Gaussian + softmax) and M8
(`(s, mu)` axis, pair selections, sky-table `Particles`) are implemented.
M1-M6 are validated on the GPU against cucount/pyfcfc, M7 against a NumPy
reference and finite differences, and M8 against cucount (hard `(s, mu)` and
selections), the raw kernels and finite differences.

## 1. Where things stand

jzradius counts the isotropic separation axis, and since M1-M3 it also counts
redshift-space multipoles on the same s bins.  `radius_softmax_histogram` takes
`bin_edges`, optional `ells` and a `los`, and returns `(n_bins,)` without a
pole axis and `(n_bins, n_ells)` with one.  `binning="theta"` takes degree
edges on unit-vector positions, and `binning="rp_pi"` takes `bin_edges` (rp)
plus `bin_edges2` (signed pi) and returns `(n_rp, n_pi)`.  The cucount-style
frontend (`jzradius/types.py`) serves `BinAttrs(s=edges, pole=(ells, los))`
as a `Count2Poles`, `BinAttrs(theta=edges)`,
`BinAttrs(rp=(edges, los), pi=(edges, los))` and
`BinAttrs(s=edges, mu=(mu_edges, los))` as `Count2`; `SelectionAttrs(s=...,
theta=...)` filters pairs and `Particles(positions_type="rdd"/"rd")` converts
sky tables.  Only `k` remains rejected; soft `(s, mu)` and anisotropic
combinations such as `pole`+`mu` raise `NotImplementedError`.
(`PLAN.md`'s "multipole" exclusion refers to fast multipole *expansions*, not
redshift-space multipoles, and is unrelated.)

The target is parity with `cucount`'s hard kernels and with the pyfcfc/pycorr
conventions, since the frontend is meant to be a drop-in.  Three binning
families are in scope:

1. **multipoles**: `(s, pole=(ells, los))` — the anisotropic moments of
   `xi(s, mu)`;
2. **angular**: `theta` in degrees on the unit sphere (angular correlation
   function, no box);
3. **Cartesian projections**: `(rp, pi)` = `(s_perp, pi)` along a line of
   sight, i.e. the standard `xi(s_perp, pi)` / `w_p` decomposition.

That fixes the conventions, not just the API, so they are spelled out below.
The work is staged: multipoles first (§8), then `theta` and `(rp, pi)`; the
kernel machinery (a second binning coordinate, LOS geometry, adjoint terms) is
shared.

## 2. Definition and conventions

For a pair with separation `s = |x2 - x1|` and `mu = s_parallel / s`:

**Hard multipoles** (cucount `count2` with `BinAttrs(s=edges, pole=(ells, los))`)

```
H[b, l] = sum_pairs a_ij * (2l + 1) * P_l(mu) * 1{edges[b] <= s < edges[b+1]}
```

`a_ij = w_i w_j * pair_scale`.  There is **no** normalisation by the mu
distribution: `l = 0` reproduces exactly today's counts, and higher moments
can be negative.  Bins are half-open as now; pairs outside `[edges[0],
edges[-1])` are dropped, which is the standard (finite-range) estimator.

**Soft multipoles** (cucount `count2_soft` with `pole=...`)

```
M[b, l](mu_pair) = sum_j Wmu_j(mu_pair) * (2l + 1) * P_l(c_j) / sum_j Wmu_j
H[b, l]         = sum_pairs a_ij * M[b, l](mu_pair) * W_s,b(s)
```

with `W_s` the existing width-scaled Gaussian.  Two properties to preserve:

* the mu weights are **always renormalised** (mu lives in `[-1, 1]`, so an
  unnormalised kernel loses mass at the poles), which makes `M_0 == 1` and
  therefore **soft `l = 0` bit-identical to today's soft counts**;
* the default mu grid matches cucount: uniform over `[-1, 1]`, `sigma_mu =
  0.5 * dmu`, 40 cells when `soft_mu_sigma is None` (cucount: `nmu = 40`,
  `dmu = 0.05`), tap cutoff `1e-13` like the s axis.

The existing `mode="softmax"` (temperature-based, per-pair renormalised over
the s bins) also needs the multipole treatment: with
`temperature = sqrt(2) * sigma` it is pyfcfc's `soft_hist` kernel and
cucount's `soft_norm='softmax'`, and the mu profile is renormalised in both
soft modes.  Do not drop it: it is the only soft estimator pyfcfc can oracle
(§3.2).

**Self-correlation convention (orientations).**  jzradius counts each
unordered self-pair once, while cucount's autocorrelation sums both ordered
orientations.  For `l > 0` a single orientation is *not* enough to double into
the oracle when the LOS depends on the endpoints: `P_l(mu_ij)` and
`P_l(mu_ji)` differ for `firstpoint`/`endpoint` (and odd `l` cancels for the
global axes/midpoint).  The kernel therefore stores the **symmetrised** pair
contribution

```
H[b, l] = sum_{i<j} a_ij * (2l+1) * 0.5 * [P_l(mu_ij) + P_l(mu_ji)]
```

so that `2 * H` equals cucount's ordered sum for every LOS, including odd
`l`.  For `l = 0` the two orientations both give 1, so the stored value is
exactly the unique-pair count and remains bit-identical to today's counts.
Cross-correlations (`self_query=False`) enumerate every `(query, source)`
ordered pair in both packages and are not symmetrised.  The backward pass
averages the two orientation gradients with the same `0.5`, routing each
particle's cotangent to the role it plays in that orientation.

**Angular binning (theta).**  Positions are **unit vectors** (directions on the
sky); no box and no periodic image.  cucount's convention:

```
theta_ij = acos(clamp(x_i . x_j))          # radians internally
bins in degrees (cucount's BinAttrs(theta=edges))
```

The kernels bin the angle directly, but the traversal is still a distance
query: the chord length is `r = 2 sin(theta/2)`, so a theta range
`[tmin, tmax]` becomes the traversal window
`r in [2 sin(tmin/2), 2 sin(tmax/2)]`, with `r_max = 2 sin(tmax/2)`.  This
keeps the tree/pruning code unchanged.  `theta` cannot be combined with a
Cartesian `s`/`rp`/`pi` axis, and `pole`/`mu` are not defined on the angular
mesh.

**Cartesian projections (rp, pi).**  Same LOS machinery as multipoles; with
`mu = s_parallel / s`:

```
pi = mu * s                (signed, cucount convention)
rp = s * sqrt(1 - mu^2)    (>= 0, s_perp)
```

Bins are half-open rectangles in `(rp, pi)`; `pi` edges may be negative
(cucount keeps the sign), which is what allows `pi`-even/odd decompositions.
The traversal window is the smallest enclosing disc,
`r_max = hypot(rp_max, pi_max)` and `r_min = hypot(rp_min, pi_min)`.  pyfcfc
folds to `|pi|` (`pi` is computed squared), so pyfcfc comparisons use
non-negative `pi` edges and sum the two sign bins in jzradius (§3.2).
`rp = 0` (`mu = +/-1`) is a regular bin edge, not a singularity.

**Line of sight.**  Mirror cucount's `compute_pair_mu` / `LOS_TYPE`:
`'z'` (and `'x'`, `'y'`), `'midpoint'`, `'firstpoint'`, `'endpoint'`.  The first
three are *global* axes (planar/box coordinates); the last three are *local*
lines of sight built from the particles themselves, which is what a sky
catalogue needs:

* `'midpoint'`: `mu = (r1 - r2) . (r1 + r2) / (|r1 + r2| |r1 - r2|)`, the
  direction of the pair midpoint as seen from the origin.  This is FCFC's
  definition (`pi = (r1-r2).(r1+r2)/|r1+r2|`, `mu = |pi|/s`) and the natural
  local LOS for RA/Dec/redshift catalogues;
* `'firstpoint'` / `'endpoint'`: the unit vector of the first / second
  particle's position.

`mu` is never folded here (cucount keeps it signed); pyfcfc folds it to
`[0, 1]`, which is why it can only oracle even moments (§3.2).

**Geometry.**  Three cases, in increasing order of work:

1. *cubic periodic* (today): scalar `boxsize`, minimum image on each axis;
2. *anisotropic periodic*: `boxsize=(Lx, Ly, Lz)`, minimum image per axis.
   `mic_component` is already componentwise, so this is mostly plumbing
   (`Params`, validation); there is no `r_max` upper bound: the M9.4 probe
   (D033) showed cucount bins the single minimum-image separation per ordered
   pair even when `r_max >= L/2`.
3. *non-periodic / sky*: positions are Cartesian comoving Mpc as handed in,
   `periodic=False`, **no minimum image**, and the local LOS is
   midpoint/firstpoint/endpoint.  `boxsize` is then irrelevant and `r_max` is
   bounded by the catalogue extent, not the box.

For periodic cases the LOS is built from the *imaged* positions, matching
cucount.  pyfcfc has both kinds: `pyfcfc.boxes` wraps a periodic cube with
the line of sight along z, `pyfcfc.sky` is survey-like (no wrap, local
midpoint LOS).  Neither has an anisotropic-box oracle, so cucount covers
`boxsize=(Lx, Ly, Lz)`.

**Multipole orders.**  `pole` is defined for the `s` axis.  Combining `pole`
with `theta` or `(rp, pi)` binning is out of scope initially (pyfcfc cannot
check it; cucount can, so it is a natural follow-up).  Non-negative integers,
strictly increasing, `l <= 8`
(cucount's `MAX_POLE`; the recurrence is cheap, so 16 is possible, but matching
cucount avoids a silent capability difference).  Output is s-major:
`slot = b * n_ells + ill`, reshaped to `(n_bins, n_ells)`.

## 3. Oracles: cucount and pyfcfc

Two independent implementations anchor the work; neither is optional, and a
disagreement between them is itself a finding to resolve before touching the
kernel.

**Brute force is never an oracle.**  No `O(N^2)` NumPy reference (including
`jzradius/reference.py`) is accepted as validation for any anisotropic or
multipole path: it is too slow to run on the catalogues that matter and it
shares this package's own reading of the conventions, so it cannot catch a
shared misconception.  Every acceptance number below comes from cucount,
pyfcfc, or both.  Where neither implementation serves a binning/estimator
combination, the path is explicitly left *unoracled* and labelled as such
rather than "checked against brute force"; finite-difference gradients check
the adjoint of the code that is there, not the forward definition.

### 3.1 cucount (primary)

`cucount` is the specification this feature is matching, so it is the primary
numeric oracle for **both hard and soft** multipoles:

* `count2(Particles, battrs=BinAttrs(s=edges, pole=(ells, los)), mattrs=...)`
  for hard counts, on random catalogues and the LRG catalogue;
* `count2_soft(..., soft_norm='gaussian')` for the quadrature Gaussian and
  `soft_norm='softmax'` for the per-pair-renormalised variant (pyfcfc's
  kernel); both `cucount.jax` (raw arrays, traceable) and `cucount.types`
  (`Count2Poles`) are usable;
* `count2_soft_vjp` (or `jax.grad` through `cucount.jax.count2_soft`) for the
  adjoint, compared as a scaled L-infinity difference and a correlation, the
  way the isotropic adjoint was validated;
* `BinAttrs(theta=edges)` and `BinAttrs(rp=(edges, los), pi=(edges, los))`
  for the hard angular and Cartesian-projection kernels, all LOS values, since
  cucount keeps `mu` signed and exposes the same `los` vocabulary.

**cucount soft is s(+pole) only.**  `cucount.soft` rejects `theta`, `rp` and
`pi` explicitly ("softens the 's' axis and, optionally, a 'pole' axis"), so
there is **no cucount numeric oracle for soft theta / soft rp / soft pi**.
Those soft paths are therefore *unoracled* in the acceptance sense; only the
pyfcfc softmax kernel where it applies (§3.2) and finite-difference gradients
are available.  They must not be reported as "validated against brute force".

Acceptance: hard counts exact (the isotropic cases were bit-identical) for
multipoles, theta and `(rp, pi)`; soft Gaussian multipole counts `~1e-13`
relative with matching defaults (mu grid 40 cells, `sigma_mu = 0.5 dmu`,
cutoff `1e-13`); gradients agreeing to the same scale as the isotropic adjoint
(`3e-13` scaled L-inf, correlation `1.0000`).

### 3.2 pyfcfc (independent)

`pyfcfc` is a second, independent implementation (different tree, different
accumulation) and is the oracle that catches a shared misconception rather
than a shared bug.  What it can and cannot validate must be stated up front:

* **Hard multipoles, periodic cubic, `los='z'`, even `ell` only.**
  `pyfcfc.boxes.py_compute_cf(..., bin=1, nmu=N, multipole=[0, 2, 4],
  pair=['DD'], label=[...], box=L)` takes periodic-box coordinates with
  "the z axis along the line of sight".  Verified empirically (D027, M4):
  `pairs['DD']` is already normalised, so the raw ordered counts are
  `pairs['DD'] * normalization['DD']`; they have shape `(ns, nmu)`, both
  orderings are included, and `mu` is folded to `|mu|` in `[0, 1)`
  (`mu = (j+0.5)/nmu`).  The oracle multipole is therefore
  `sum_j (2*ell+1) * P_ell(mu_j) * raw[:, j]` — no extra factor of two (the
  fold is already ordered), and no `1/nmu` (the cells hold counts, not a
  density).  This is the independent check for the **periodic cubic + z-LOS**
  case.  FCFC's `|mu|` grid is capped (~200 usable bins; larger requests
  return empty counts), so the comparison is quadrature-limited at the
  ~1e-4..1e-2 level depending on how much signal the catalogue has.
* **Hard multipoles, survey/sky, local LOS, even `ell` only.**
  `pyfcfc.sky.py_compute_cf(...)` is the survey-like component: no periodic
  wrap, positions may be `{RA, Dec, redshift}` converted internally
  (`convert=True` + cosmology kwargs) or Cartesian, and its `pi`/`mu` use
  the **midpoint line of sight**
  `pi = (r1-r2).(r1+r2)/|r1+r2|` (`metric_common.c`, `soft_hist.c`).  That
  is the oracle for `periodic=False, los='midpoint'` on a sky-like
  catalogue, using the same `fac * P_ell` projection.  Anisotropic periodic
  boxes have no pyfcfc counterpart (`boxes` is a cubic box); cucount covers
  them.
* Odd moments cannot be checked with either pyfcfc module (folding loses
  the sign); cucount covers odd `ell` and `firstpoint`/`endpoint`/
  `x`/`y` LOS.
* **Hard `(s_perp, pi)`** (`bin=2`, `sedges` + `pedges`): supported by both
  modules — `boxes` for periodic cubic + z LOS, `sky` for non-periodic +
  midpoint LOS.  FCFC computes `pi` squared, so it reports `|pi|`; compare
  with non-negative jzradius `pi` edges and add the two sign bins.  This is
  the independent oracle for the Cartesian-projection kernel (both axes).
* **Hard `theta`, via the chord reduction.**  FCFC 2pt has no `theta` binning
  axis, but `pyfcfc.utils.compute_wtheta` (PR #23, present in 0.3.0)
  converts `{RA, Dec}` to unit-sphere Cartesian positions, maps
  `theta -> s = 2 sin(theta/2)` and runs the ordinary isotropic counter; the
  map is monotone, so the resulting chord-bin counts are exactly the theta-bin
  counts.  Call it with `pair=['DD']`, `cf=[]` (or read `pairs['DD']`) and
  compare directly with jzradius's `binning="theta"` output on the same
  edges; it returns the theta centres/edges and accepts degrees (default) or
  radians.  Equivalently, call `pyfcfc.sky.py_compute_cf` with unit-sphere
  positions and `sedges = 2 sin(theta_edges/2)`.  The function rescales the
  sphere by `1/chord_max` internally for FCFC's bin lookup, which leaves the
  counts unchanged.
  This is a *hard-count* oracle only: `soft_hist=True` smooths the **chord**
  axis, not the angle, so it is not the same estimator as jzradius's soft
  theta (width-scaled in `dtheta`).  Soft theta has no oracle and is left
  unoracled (only finite-difference gradients).
* **Soft `s_perp` / soft `pi`.**  `soft_hist=True` softens the `s` (or
  `s_perp`) axis, `soft_pi=True` softens `pi`, and both can be combined.
  That is the softmax kernel, i.e. jzradius `mode="softmax"`, and gives an
  independent oracle for soft `(s_perp, pi)`; the quadrature-Gaussian mode
  has no cucount counterpart (cucount soft is s(+pole) only) and is left
  unoracled.
* **Pair ordering.**  pyfcfc reports auto pairs twice (ordered), the same
  convention as cucount, so its counts are compared directly with jzradius's
  autocorrelation counts (which are doubled in `jzradius.types`, or doubled
  by the comparison script when the raw array API is used).
* **Soft, softmax kernel, hard mu.**  `soft_hist=True, soft_mu=False,
  soft_pad=0, soft_sigma=...` spreads each pair over the s bins with
  `softmax_i(-(s-c_i)^2/(2 sigma^2))`, which is jzradius's
  `mode="softmax"` with `temperature = sqrt(2) * sigma`.  That makes pyfcfc
  an independent oracle for the softmax s-kernel and for the multipole
  projection of soft counts (again after projecting its `(ns, nmu)` counts
  with the `fac * P_ell` sum).  It is **not** an oracle for the
  quadrature-Gaussian estimator (`mode="gaussian"`, cucount
  `soft_norm='gaussian'`) nor for the renormalised soft-mu grid: pyfcfc's
  mu axis is hard-binned unless `soft_mu=True`, and even then it softmaxes
  over `[0, 1]` rather than the renormalised `[-1, 1]` profile.  The same
  estimator mismatch was documented for the isotropic soft path (D026).
* pyfcfc's own `multipoles` output is computed from the *correlation
  function*, not from counts, so it is compared only end-to-end through
  `xi = DD/RR` (analytic RR or the same random catalogue), never as a raw
  count oracle.
* **Which pyfcfc module.**  `pyfcfc.boxes` is periodic-cubic with z as the
  LOS; `pyfcfc.sky` is survey-like, non-periodic, with the midpoint LOS
  (`|(r1-r2).(r1+r2)|/(|r1+r2||r1-r2|)`, `metric_common.c` / `soft_hist.c`)
  and optional RA/Dec/redshift conversion.  Match the module to the case:
  `boxes` for periodic cubic + `los='z'`, `sky` for `periodic=False` +
  `los='midpoint'`.  Anisotropic boxes and signed/odd moments have no
  pyfcfc oracle; cucount covers those.
* Use the AVX2+LTO build (`PYFCFC_WITH_SIMD=1`) for any timing; numeric
  oracle runs are single-threaded or matched-thread and flagged as such in
  the artifact.

Deliverable: `scripts/compare_anisotropic_oracles.py` (or an `--oracles`
path inside the existing benchmark) that runs a case through jzradius,
cucount and pyfcfc — skipping the oracle that does not serve a given binning —
and emits the maxima, so every implementation step is checked against every
applicable oracle before it is benchmarked.

## 4. Public API

Python (both histogram entry points and `reference_histogram`):

```python
# multipoles (s axis)
radius_softmax_histogram(
    pos, bin_edges=edges, boxsize=L, r_max=edges[-1],
    mode="gaussian", soft_alpha=0.5,
    ells=(0, 2, 4), los="midpoint",
)

# angular correlation: positions are unit vectors
radius_softmax_histogram(
    pos_unit, bin_edges=theta_edges, binning="theta",
    mode="hard",
)

# Cartesian projections: two binning axes
radius_softmax_histogram(
    pos, bin_edges=rp_edges, bin_edges2=pi_edges, binning="rp_pi",
    los="midpoint", boxsize=None, periodic=False,
    mode="gaussian", soft_alpha=0.5,     # soft on the first axis
)
```

* `binning` selects the axis family: `"s"` (default), `"theta"`, `"rp_pi"`.
  `bin_edges` is the first (or only) axis; `bin_edges2` is required for
  `"rp_pi"` and rejected otherwise.  `theta` and `rp_pi` take no `r_max`
  (derived from the edges) and `theta` takes no `boxsize`.
* Returns `(n_bins,)` for `"s"`/`"theta"` and `(n_bins, n_bins2)` for
  `"rp_pi"` (FFI flat, s-major: `slot = i1 * n_bins2 + i2`).  Multipoles
  append the ell axis: `(n_bins, n_ells)`.
* `ells=None` keeps today's shape; a single `ell` is squeezed for backward
  compatibility (`l=0` must remain a drop-in).
* `los` defaults to `'z'` for `"s"`/`"rp_pi"`, validated against the five
  names above; it is meaningless for `"theta"` and rejected there.
* `RadiusHistogramConfig` gains `binning`, `ells`, `los`, `periodic`,
  `soft_axis`; `boxsize` becomes scalar-or-3-vector and optional when
  non-periodic; `r_max` validation depends on the axis family (see §5.8).
* FFI: add scalar attrs `axis` (enum), `n_bins2`, `n_ells`, `ell_max`,
  `los`, `periodic`, `soft_axis_2`, and one `int32[n_ells]` array for the
  ells.  `boxsize` becomes three doubles.  `bin_edges2` reuses the same
  edges-buffer convention as `bin_edges`.  Hard mode evaluates `P_l(mu)` and
  the second coordinate directly; soft mode derives the mu grid from scalars
  like cucount.
* `jzradius.types`: accept `BinAttrs(s=edges, pole=(ells, los))` and return
  `Count2Poles`; accept `BinAttrs(theta=edges)` and
  `BinAttrs(rp=(edges, los), pi=(edges, los))` and return `Count2` with
  coords `('theta',)` / `('rp', 'pi')` and the matching edge arrays, same
  `norm` and `attrs['wsum']`.  Autocorrelation counts stay doubled
  (cucount's convention), cross counts unchanged.  `MeshAttrs` accepts a
  3-vector `boxsize`, `periodic=False`, and an angular mesh (unit vectors).
  `mu` as a *binning* axis, `k`, selections, spin and jackknife stay out.

## 5. Kernel design

### 5.1 Shared math header (`src/cuda/jzradius_kernels.cuh`, CPU mirror)

Add a small geometry header shared by both kernels:

```
struct PairGeometry { double mu, mu2; double rhat[3], lhat[3]; };

PairGeometry pair_geometry(const double d[3], const double xq[3],
                           const double xs[3], double r, int los);
// d is the (imaged, when periodic) displacement xs - xq; xq/xs are the
// imaged positions, so midpoint/firstpoint/endpoint use the right frame.
double legendre(int ell, double mu);        // Bonnet recurrence, cached per pair
double legendre_deriv(int ell, double mu, const double *P);
```

* `legendre`: fill `P[0..ell_max]` once per pair (the s loop does not change
  mu), specialising even-only requests as cucount does.
* `leg` factor is `(2*l + 1) * P[l]` in the forward direction and
  `(2*l + 1) * P'[l]` for the mu cotangent.
* `mu = 1`/`-1` limits for `P_l'` (`l(l+1)/2` at `mu=1`, `(-1)^{l+1}
  l(l+1)/2` at `mu=-1`); clamp `|mu| <= 1` for float32 round-off.

### 5.2 Hard forward

`accumulate_pair_forward` gains `ells`, `n_ells`, `los`, `d`, `xq`, `xs`:

1. compute `mu` once (only when `n_ells > 1` or `ell_max > 0`);
2. hard bin index `k` as today;
3. `for ill: hist[k * n_ells + ill] += scale * (2*ell+1) * P[ell]`.

`n_ells == 1 && ells[0] == 0` takes the existing code path verbatim: no mu, no
Legendre, no extra atomics.  This is the regression guard for today's speed.

### 5.3 Hard backward

Today `accumulate_pair_backward` computes `A` (sum of bin weights times
cotangent), `C` (dL/dr) and writes `dL/dr * d / r`.  Multipoles add a mu
cotangent:

```
D = sum_{b,l} g[b,l] * a? (2l+1) P_l'(mu) * W_b(s)      (dL/dmu)
```

and the position update becomes

```
dL/dx_s =  a * [ (C/r) * d  +  D * dmu/dx_s ]
dL/dx_q = -a * [ (C/r) * d  +  D * dmu/dx_q ]
```

with (`rhat = d/r`, `d = x_s - x_q`):

| LOS | `mu` | `dmu/dx_s` | `dmu/dx_q` |
|---|---|---|---|
| `z` (`e`) | `d_z/r` | `(e - mu*rhat)/r` | `-(e - mu*rhat)/r` |
| `firstpoint` | `d·x_q/(|x_q| r)` | `lhat/r` | `-lhat/r + d_perp/(|x_q| r) + mu*rhat/r` |
| `endpoint` | `d·x_s/(|x_s| r)` | `lhat/r + d_perp/(|x_s| r) - mu*rhat/r` | `-lhat/r + mu*rhat/r` |
| `midpoint` | `d·v/(|v| r)`, `v=x_q+x_s` | `lhat/r + d_perp/(|v| r) - mu*rhat/r` | `-lhat/r + d_perp/(|v| r) + mu*rhat/r` |

where `lhat = v/|v|` (or the axis for `z`), `d_perp = d - (d·lhat) lhat`
and the `± mu*rhat/r` terms are the derivative of `1/r`.  These are the same
expressions cucount uses (`out->dmu`, `count2_soft.cu` ~line 2401); derive
them once more and unit-test against finite differences rather than copying
blindly.  Note `D` is per pair and does not depend on the s bin except through
`W_b(s)`.

### 5.4 Two-axis binning and theta

Generalise the bin index to `(i1, i2)` (i2 == 0 for one-axis requests):

```
value1, value2 = pair_coords(d, xq, xs, r, axis, los)   # s/rp and pi; or theta
i1 = bin_index(value1, edges1); i2 = bin_index(value2, edges2)
slot = i1 * n_bins2 + i2
```

`pair_coords` is the single place that knows the axis family; the existing
hard-bin lookup, the soft window walk and the backward pair statistics all
consume `(i1, i2)` instead of one index.  For `"s"` the second value is unused
and `n_bins2 == 1`, so the layout and the code path are those of today.

**theta.**  Positions are unit vectors; `cos_theta = clamp(x_q . x_s)` and the
bin lookup can compare `cos_theta` directly with `cos(edges)` (monotone
decreasing) to avoid an `acos` per pair; the value is only materialised for
the adjoint.  This is the same unit-sphere/chord reduction pyfcfc's
`compute_wtheta` uses, which makes the hard counts directly comparable.  The
traversal window is the chord interval
`[2 sin(tmin/2), 2 sin(tmax/2)]`, computed on the host from the theta edges and
fed through the existing `r_max` machinery; the tree, pruning and plane walk
are unchanged.  `theta` uses no `mu`, no `boxsize`, no periodic image, and no
`pole`.

**rp/pi.**  `mu` comes from `pair_geometry` exactly as for multipoles
(`pi = mu*s`, `rp = s*sqrt(1-mu^2)`), so the LOS table and its imaged frame
carry over.  The traversal window is `r in [hypot(rp_min, pi_min),
hypot(rp_max, pi_max)]`; the upper value is the `r_max`.  `pi` keeps its sign.

### 5.5 Adjoint for theta and (rp, pi)

**theta.**  With `c = x_q . x_s`, `theta = acos(c)` and cotangent `g_theta`
(per radian internally; multiply by `pi/180` for per-degree cotangents),

```
dL/dx_q = -g_theta * (x_s - c*x_q) / sqrt(1 - c^2)
dL/dx_s = -g_theta * (x_q - c*x_s) / sqrt(1 - c^2)
```

These are the full unconstrained 3-D gradients of `acos(x_q.x_s)`; the radial
parts are annihilated when the inputs stay on the unit sphere, and users
optimising an unconstrained parameterisation get the correct chain rule for
free.  `theta -> 0` or `pi` makes the denominator vanish; clamp `|c| <= 1 -
eps`, and note that such pairs are also at the edge of the traversal window.
No LOS or `mu` term enters.

**rp/pi.**  Express the bin cotangents first as `(dL/ds, dL/dmu)`:

```
dL/ds  = g_rp * (rp/s) + g_pi * mu
dL/dmu = -g_rp * (s*mu/rp) + g_pi * s
```

then use the existing `dL/ds` (radial) and `dL/dmu` (LOS) position updates of
§5.3.  The `1/rp` term is singular at `rp = 0` (`mu = +/-1`); either use the
direct vector form there,
`dL/dx_s = g_rp * perp_hat + g_pi * lhat` (`perp_hat = (d - pi*lhat)/rp`),
or guard the `mu = +/-1` bin.  For local LOS (`midpoint`/`firstpoint`/
`endpoint`) the `lhat` depends on the positions, so the `dL/dmu` route through
§5.3's table is the one that stays correct; for a global axis the direct form
is exact.  Finite differences per LOS/binning pin this down.

Placeholders are deliberate: these formulas are short but easy to get a sign
wrong, so the implementation must be driven by the FD tests, not by copying
this text.

### 5.6 Soft forward

Fused, like cucount's `soft_add_pole`:

1. compute `mu` once and the mu profile `M[ill]` (renormalised Gaussian
   quadrature over the mu grid, windowed at `1e-13`; cost ~`kmu * n_ells` with
   `kmu` small, default 40-cell grid);
2. walk the s window once **per ell**, depositing `scale * M[ill] * W_s,b(s)`
   into `hist[b*n_ells + ill]`.

The s window normalisation (`pair_norm`) is ell-independent and computed once;
for `mode="softmax"` it is the same per-pair sum the isotropic softmax path
already uses.  Atomics are `taps_s * n_ells`; the mu profile is evaluated once
per pair.

**Soft theta / soft rp-pi.**  The same machinery applies to a non-`s` axis:
replace the 1-D s window by the window(s) of the binned coordinate(s).  For
`(rp, pi)` the window is separable, and either axis or both can be soft
(`soft_axis` selects; `mode="gaussian"` uses the width-scaled Gaussian per
axis, `mode="softmax"` renormalises each pair's joint window, matching
pyfcfc's `soft_hist` + `soft_pi`, which multiplies two per-axis softmax
kernels).  Cost is `taps1 * taps2 * n_ells` atomics, so the default window
sizes matter: cap the taps and fall back to hard binning on an axis explicitly
rather than silently truncating.  For `theta`, the kernel is the same Gaussian
in degrees (`sigma = soft_alpha * dtheta`), truncated to the theta range, with
the chord window for traversal.  There is no cucount oracle for any of these
(cucount soft is s(+pole) only): these paths are unoracled, with only pyfcfc's
softmax `(rp, pi)` kernel where its estimator matches.
`M[0] == 1` means the monopole slot is numerically today's soft count (up to
round-off in the renormalisation — assert `<= 1e-14` in tests, or special-case
`ill==0` to write the plain `scale * W_s` if bit-identity is required).

### 5.7 Soft backward

Given the `(n_bins, n_ells)` cotangent `g`:

1. `dL/dmu = sum_{b,ill} g[b,ill] * a * W_b(s) * dM_ill/dmu`, with
   `dM/dmu = (dnum - M*dsum)/sum` (same formula as cucount);
2. the s cotangent is unchanged: `sum_{b,ill} g[b,ill] * a * M[ill] *
   W'_b(s)`;
3. position update as in 5.3 with both terms.

The weight cotangents (`dL/dw_i`, `dL/dw_j`) stay `pair_scale * w_other *
sum_{b,ill} g*W*M`.

### 5.8 Shared memory / atomics

The block histogram becomes `n_bins1 * n_bins2 * n_ells` doubles.  For the
benchmark grids (149 x 3) that is 3.6 KB; a 40x40 `(rp, pi)` grid is 12.8 KB
and a 100x100 grid is 80 KB, so the shared path must fall back to global
atomics above the device budget.  Validate the existing shared-memory
budget check (`shared_leaf` + histogram) and fall back to the global path if
`n_bins * n_ells` exceeds it.  Keep the per-thread staging and the single
flush.  For `n_ells == 1` the layout is identical to today.

### 5.9 Edge cases

* `s = 0` (self pairs are excluded, but near-duplicates can round to 0):
  define `mu = 0`, matching cucount's guard; document it.
* `mu` outside `[-1, 1]` by float32 round-off: clamp before `P_l`.
* `midpoint` with `|v| = 0` (antipodal pair across the box): guard, `mu = 0`.
* `r < edges[0]` in soft mode: the existing truncation applies per pair
  before the multipole projection.
* float32: mu/P_l in the particle dtype? Compute geometry in double inside
  the kernel as today (`Params` use doubles for scalars); positions may be
  float32.  For sky catalogues the Cartesian coordinates are O(1e3) Mpc, so
  float32 quantises positions at ~1e-4 Mpc and `s` differences lose digits;
  document float64 as the recommended dtype for sky/local-LOS work and test
  float32 separately.
* `|r1 + r2| -> 0` for midpoint (antipodal pair through the observer):
  guard and set `mu = 0`, as for `s = 0`.
* Non-periodic catalogues: no wrap means no `r_max < L/2` restriction, and
  the traversal's box pass must be disabled (it currently assumes a periodic
  box for the plane bounds).
* No gradient support through `ells`/`los`/`binning` (static).
* `theta` precondition: positions must be unit vectors.  Validate
  `|x| ~= 1` within tolerance and raise otherwise (a 1e3 Mpc Cartesian
  catalogue passed by mistake silently produces nonsense angles).
* `theta` near 0: use `cos(theta)` for the bin lookup and clamp the adjoint
  denominator; `theta` bins below ~1e-7 rad are not resolvable in float32.
* `pi` sign: cucount keeps it signed, pyfcfc reports `|pi|`.  Do not silently
  fold; make the comparison script sum the two jzradius sign bins.
* `rp = 0` (`mu = +/-1`) in the adjoint and in `rp` soft windows.
* 2-D soft cost: `taps1 * taps2` can explode for wide kernels; enforce a
  documented cap and require the user to hard-bin one axis beyond it.

## 6. Reference, traversal and tests

* `jzradius/reference.py`: the `O(N^2)` implementation is kept only as a
  development aid for shapes/conventions; it is **not** a validation oracle
  (§3).  It is not run in the test suite and no acceptance claim rests on it.
* `jzradius/traversal.py` host mirror: same, for the eager CPU path
  (`theta` uses chord distances for the pair search, then bins the angle).
* `jzradius/types.py`: pole support as in §4; the self-pair term in cucount's
  zero mask is `(2l+1)P_l(0)` — jzradius excludes diagonals, so no correction
  is needed, but verify against cucount on a grid including `s = 0` so the
  difference is explicit.
* Tests (all numeric comparisons against cucount and/or pyfcfc only):
  - `ells=(0,)` hard and soft equal today's output (tight, ideally bitwise);
  - cucount parity: hard exact, soft `~1e-13`, on random catalogues and the
    LRG catalogue; both auto and cross; `jzradius.types` `Count2Poles` values,
    norms and attrs; every LOS; log and linear grids; weights;
  - gradient `jax.grad` vs central finite differences for every LOS, ells
    `(0,2)`, `(0,2,4)`; include a pair near `mu=±1`;
  - pyfcfc parity: hard even multipoles via its `(ns, nmu)` pair counts and
    the `fac * P_ell` projection — `pyfcfc.boxes` for periodic cubic with
    `los='z'`, `pyfcfc.sky` for `periodic=False` with `los='midpoint'`;
    softmax multipoles with `soft_hist=True, soft_mu=False, soft_pad=0`;
    record the even-only and module/LOS caveats in the artifact;
  - geometry: anisotropic periodic `boxsize=(Lx, Ly, Lz)` against cucount
    (per-axis minimum image), and non-periodic/sky against `pyfcfc.sky`
    (no wrap, local midpoint LOS); the cubic periodic path must stay
    bit-identical to today;
  - `theta`: hard counts vs cucount's angular mesh and vs
    `pyfcfc.compute_wtheta` (chord reduction, `pair=['DD']`), log/linear
    degree bins, weights; gradient vs finite differences including pairs near
    `theta=0` and `theta=pi`; a non-unit-vector catalogue must raise;
  - `(rp, pi)`: hard counts vs cucount (signed `pi`, cubic and anisotropic
    boxes, every LOS) and vs `pyfcfc.boxes`/`pyfcfc.sky` (periodic z / sky
    midpoint, `|pi|` folded and sign bins summed); gradient vs finite
    differences for every LOS, including `rp=0` and `mu=+/-1`; soft `rp`/`pi`
    vs pyfcfc's `soft_hist`/`soft_pi` softmax kernel where the axes match,
    otherwise unoracled;
  - input validation (`ells` order/range, unknown `los`, unknown `binning`,
    `bin_edges2` with `"s"`, non-unit vectors for `"theta"`), float32 vs
    float64.
* Full GPU suite plus the existing isotropic tests must stay green.

## 7. Performance plan

Cost model: `n_ells` multiplies atomics and the s-window walk in soft mode,
adds one `O(n_ells)` Legendre evaluation per pair in hard mode (negligible),
and triples the shared histogram for `(0,2,4)`.  A second hard axis adds one
bin lookup and one store per pair (theta adds a `cos`; rp/pi add a `sqrt`);
soft on two axes multiplies the tap counts, which is the dangerous case.

Targets on the L40S, N=7.2M catalogue, relative to the current numbers
(hard log 0.461 s, soft log 2.625 s, adjoint 5.327 s):

* hard `(0,2)` and `(0,2,4)`: <= 2x the monopole hard time;
* soft `(0,2,4)`: <= 3.5x the monopole soft time (cucount's own ratio is the
  yardstick);
* adjoint: <= one extra forward, as now;
* `theta` hard: within 1.2x of the isotropic hard time (same pair set, one
  `cos`/`acos` per pair);
* `(rp, pi)` hard: <= 2x isotropic hard on the same `N` (two bin lookups,
  extra geometry);
* soft `(rp, pi)`: report the measured `taps1*taps2` multiplier rather than a
  target; document the cost and the tap cap in the benchmark table.

Benchmarks: add `--ells`, `--binning {s,theta,rp_pi}` (and keep `--mode`) to
`scripts/bench_real_catalog_2pcf.py`, compare against cucount hard and soft
multipoles, cucount hard theta/rp-pi, and pyfcfc for `(s, mu)`/`(s_perp, pi)`
and theta (via `compute_wtheta`); publish the table in `docs/benchmarks.md`.  A dedicated
`scripts/bench_anisotropic.py` is only worth it if the case sweep grows.

## 8. Milestones

| # | deliverable | files | estimate |
|---|---|---|---|
| M1 | API, config, FFI attrs, ells buffer, output shapes, `ell=0` fast path, cucount/pyfcfc oracle harness, validation, geometry (`boxsize` 3-vector + `periodic` flag) | `histogram.py`, `ffi.py`, `config.py`, `traversal.py`, `cpu_path.py`, `src/*` | 3-4 d |
| M2 | hard forward + backward (geometry, Legendre, dmu), CPU parity vs oracle and cucount | `jzradius_kernels.cuh`, `jzradius_cuda.cu`, `jzradius_cpu.cpp` | 2-3 d |
| M3 | soft forward + backward (mu grid/profile, renormalisation, dM/dmu), adjoint tests | same | 3-4 d |
| M4 | `jzradius.types` poles, the cucount/pyfcfc oracle comparison script, docs, benchmark table, D-note for any deliberate differences | `types.py`, `scripts/compare_anisotropic_oracles.py`, `docs/*`, `benchmarks/*` | 3 d (done) |
| M5 | hard `theta` via the chord reduction (`binning="theta"`, unit-vector check, `Count2` theta frontend), oracle (`compute_wtheta`) + tests; cucount-style soft padding in the Python frontend | `histogram.py`, `types.py`, `scripts/compare_anisotropic_oracles.py`, `tests/*`, `docs/*` | 3-4 d (done) |
| M6 | `(rp, pi)` hard forward + backward, signed `pi`, LOS/jacobian, cucount + pyfcfc tests | same | 3 d (done) |
| M7 | soft `theta` and soft `rp`/`pi` (width-scaled Gaussian and softmax), tap caps, pyfcfc-softmax tests where applicable (otherwise unoracled), benchmarks | same | 4 d (done) |
| M8 | frontend completion: `(s, mu)` hard axis, `SelectionAttrs`, sky-table `Particles` | `types.py`, `histogram.py`, `ffi.py`, kernels, tests, docs | 3 d (done) |

Total ~3.5 weeks of focused work; M1+M2 give usable hard multipoles and
M5+M6 the hard `theta`/`(s_perp, pi)` counts, which cover the standard
clustering analyses before any soft extension.

## 9. Risks / open questions

* **Midpoint/firstpoint derivatives** are the main correctness risk; write
  them from scratch, test against finite differences, and cross-check against
  cucount's adjoint rather than trusting the table above.
* **Geometry scope creep.**  Anisotropic periodic boxes are cheap; the
  non-periodic/sky path touches the traversal bounds and the `r_max`
  validation, so keep it behind `periodic=False` and prove the periodic path
  is bit-identical.  RA/Dec/redshift conversion itself stays out of
  jzradius: take Cartesian positions (pyfcfc.sky or astropy does the
  conversion).
* **Oracle coverage is asymmetric.**  cucount covers signed mu, every LOS,
  hard theta and hard rp/pi; pyfcfc covers even multipoles (`boxes` z-LOS,
  `sky` midpoint), hard theta via `compute_wtheta`'s chord reduction, hard
  `(s_perp, pi)` (with `|pi|`) and the softmax kernel.  Neither covers soft
  theta, soft `(rp, pi)` in the Gaussian quadrature, or odd moments with
  pyfcfc.  Keep an explicit oracle matrix in the comparison script so a
  missing oracle is visible, not silently skipped.
* **Soft mu-grid parity.**  Matching cucount's defaults (40 cells, `dmu =
  0.05`, `sigma_mu = 0.025`) is required for `1e-13` counts; any deviation
  becomes a visible systematic in the quadrupole.
* **Soft padding.**  Implemented as cucount's extend-then-trim: buffer bins
  continue the grid beyond both edges and are discarded from the result.
  `jzradius.types` defaults to cucount's `soft_pad=2.0`; the raw
  `radius_softmax_histogram` API defaults to `0` so the pre-padding numbers
  remain reproducible.  In a periodic box the extension is clamped below `L/2`
  (cucount reduces the pad there); the general softmax mode does not pad
  (Gaussian only).
* **Atomics and shared memory.**  `n_bins1 * n_bins2 * n_ells` may push the
  fast path over the shared budget on wide grids (a 100x100 rp/pi grid is
  80 KB); keep a global fallback.
* **theta is a different metric.**  Unit-vector precondition, `acos`
  conditioning near 0/pi, and a traversal window that must be derived from the
  theta edges (chord conversion) rather than from `r_max` directly.  A wrong
  conversion drops pairs silently, so test it against the exact pair set.
* **`(rp, pi)` sign and jacobian.**  pyfcfc folds `pi`, cucount does not;
  and the `dL/dmu` route through `rp` has a `1/rp` singularity at `mu=+/-1`.
  Both are easy to mask in aggregate statistics and need targeted tests.
* **Two-dimensional soft cost.**  `taps1 * taps2` per pair can be orders of
  magnitude above the isotropic soft kernel; set a hard cap and fail loudly
  rather than truncating a kernel silently.
* **float32 gradients.**  `dmu` involves `1/s` and `1/|v|`; test the float32
  path separately (jzradius does not force x64).
* **`mu` near 0 for tiny s.**  Excluded pairs are the diagonal only; pairs
  with `s -> 0` but distinct can have unstable mu.  Decide whether to floor s
  for the LOS (cucount does not) and document.
* **API shape for one ell.**  Squeezing `(n_bins, 1)` keeps `ell=0` drop-in
  but makes the return shape depend on the argument; alternative is always 2-D
  and a breaking change for nothing.  Recommend squeeze.

## 10. Explicitly out of scope

* `k` as a *binning* axis;
* `pole` combined with `theta`, `(rp, pi)` or `mu`; angular triplets
  (`count3`);
* jackknife and spin/bitwise weights; soft `(s, mu)`;
* RA/Dec/redshift conversion in the core histogram API (the `Particles`
  wrapper's `positions_type="rdd"/"rd"` is a convenience; the histogram stays
  Cartesian and differentiable through the conversion);
* FMM/multipole expansions (still excluded by `PLAN.md`);
* per-pair adaptive mu (the mu grid is static, as in cucount).

## 11. M8 — frontend completion

Conventions and validation for the remaining cucount-style requests, without
touching the core estimator:

* **`(s, mu)` axis.**  `BinAttrs(s=edges, mu=(mu_edges, los))` maps to
  `binning="s_mu"` / `radius_softmax_histogram(bin_edges=s, bin_edges2=mu,
  binning="s_mu", los=..., mode="hard")`.  `mu = (s_sep . u) / s` uses the
  same `los` codes as multipoles; `mu_edges` must lie in `[-1, 1]`, the axis
  shares the `s` LOS, and `r_max = s_edges[-1]` (the traversal is radial).
  Output is `(n_s, n_mu)` with slot `i_s * n_mu + i_mu`; self pairs store half
  per orientation as in `(s_perp, pi)`.  `mu` is hard-only, refuses `ells`,
  `soft_pad` and soft modes, and raises `NotImplementedError` for combos.
* **Selections.**  `SelectionAttrs(s=(s_min, s_max), theta=(t_min, t_max))`
  (degrees, inclusive both ends, 0 <= min <= max; theta <= 180) is applied to
  every pair as `s` / `cos(theta) = (q_hat . s_hat)`; with the local-LOS
  convention the stored positions define the angle regardless of periodicity
  (no wrapped image).  Both predicates are piecewise constant in the
  positions, so position gradients stay zero and weight gradients are exact.
  `sattrs` is a bitmask (`1` = s, `2` = cos theta) plus the four bounds, all
  static kernel attrs; sharding, exchange, etc. support is unchanged.
* **Sky tables.**  `Particles(positions_type="rdd")` converts
  `(RA, Dec, distance)` in degrees; `"rd"` gives unit vectors; `"pos"`,
  `"xyz"` and `None` pass Cartesian positions through.  Unknown strings raise
  `RadiusConfigError`.  Conversion runs once in NumPy/JAX before the call, so
  gradients with respect to sky coordinates still work; the core histogram
  itself stays Cartesian.
* **Tests.**  `tests/test_frontend_complete.py` checks `(s, mu)` against the
  hard s/multipole kernels and cucount-style ordered sums (all LOS, cross,
  gradients, validation, `Count2` shape/coords), `s`/`theta` selections
  against cucount (periodic and non-periodic, both bounds, combined AND),
  sky conversions (`ra/dec` unit vectors, distance scaling, all position
  types), and the combinations that must raise.  `benchmarks/anisotropic.json`
  is unaffected (no estimator change; `(s, mu)` reuses the hard-s traversal).
