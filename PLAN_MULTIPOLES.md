# Plan: multipole (anisotropic) pair counts

Status: **proposed, not started**.  Nothing in this file exists yet.

## 1. Where things stand

jzradius counts the isotropic separation axis only.  `radius_softmax_histogram`
takes `bin_edges` and returns `(n_bins,)`; the kernels never compute a
line-of-sight angle.  The cucount-style frontend (`jzradius/types.py`) rejects
`BinAttrs(pole=...)` with `NotImplementedError`, and `docs/limitations.md`
records the gap.  (`PLAN.md`'s "multipole" exclusion refers to fast multipole
*expansions*, not redshift-space multipoles, and is unrelated.)

The target is parity with `cucount`'s hard and soft multipoles, since the
frontend is meant to be a drop-in.  That fixes the conventions, not just the
API, so they are spelled out below.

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
   (`Params`, validation, the `r_max < L/2` check per axis);
3. *non-periodic / sky*: positions are Cartesian comoving Mpc as handed in,
   `periodic=False`, **no minimum image**, and the local LOS is
   midpoint/firstpoint/endpoint.  `boxsize` is then irrelevant and `r_max` is
   bounded by the catalogue extent, not the box.

For periodic cases the LOS is built from the *imaged* positions, matching
cucount.  pyfcfc has both kinds: `pyfcfc.boxes` wraps a periodic cube with
the line of sight along z, `pyfcfc.sky` is survey-like (no wrap, local
midpoint LOS).  Neither has an anisotropic-box oracle, so cucount covers
`boxsize=(Lx, Ly, Lz)`.

**Multipole orders.**  Non-negative integers, strictly increasing, `l <= 8`
(cucount's `MAX_POLE`; the recurrence is cheap, so 16 is possible, but matching
cucount avoids a silent capability difference).  Output is s-major:
`slot = b * n_ells + ill`, reshaped to `(n_bins, n_ells)`.

## 3. Oracles: cucount and pyfcfc

Two independent implementations anchor the work; neither is optional, and a
disagreement between them is itself a finding to resolve before touching the
kernel.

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
* all LOS values, since cucount keeps `mu` signed and exposes the same
  `los` vocabulary.

Acceptance: hard counts exact (the isotropic cases were bit-identical);
soft Gaussian counts `~1e-13` relative with matching defaults (mu grid 40
cells, `sigma_mu = 0.5 dmu`, cutoff `1e-13`); gradients agreeing to the same
scale as the isotropic adjoint (`3e-13` scaled L-inf, correlation `1.0000`).

### 3.2 pyfcfc (independent)

`pyfcfc` is a second, independent implementation (different tree, different
accumulation) and is the oracle that catches a shared misconception rather
than a shared bug.  What it can and cannot validate must be stated up front:

* **Hard multipoles, periodic cubic, `los='z'`, even `ell` only.**
  `pyfcfc.boxes.py_compute_cf(..., bin=1, nmu=N, multipole=[0, 2, 4],
  pair=['DD'], label=[...], box=L)` takes periodic-box coordinates with
  "the z axis along the line of sight" and returns raw pair counts
  `pairs['DD']` with shape `(ns, nmu)` plus `normalization`.  pyfcfc folds
  `mu` to `[0, 1]` (`mu` is the absolute value), exactly as FCFC's own
  `eval_cf_mp` does with `fac = (2*ell+1)/nmu` and `mu = (j+0.5)/nmu`; the
  oracle multipole is `sum_j fac * P_ell(mu_j) * pairs[:, j]`.  This is the
  independent check for the **periodic cubic + z-LOS** case, the one the
  current benchmarks use.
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

Deliverable: `scripts/compare_multipoles_oracles.py` (or a `--oracles` path
inside the existing benchmark) that runs a case through jzradius, cucount and
pyfcfc and emits the three maxima, so every implementation step is checked
against both before it is benchmarked.

## 4. Public API

Python (both histogram entry points and `reference_histogram`):

```python
radius_softmax_histogram(
    pos, bin_edges=edges, boxsize=L, r_max=edges[-1],
    mode="gaussian", soft_alpha=0.5,
    ells=(0, 2, 4), los="z",          # new
)
```

* `ells=None` keeps today's `(n_bins,)` return; `ells=(0,)` may return
  `(n_bins, 1)` or be squeezed to `(n_bins,)` — decide once and document
  (recommendation: squeeze a single ell, because `l=0` must remain a
  drop-in).
* `los` defaults to `'z'`; validated against the five names above.
* `RadiusHistogramConfig` gains `ells`, `los`, `periodic`, and `boxsize`
  becomes scalar-or-3-vector; `_resolve_centers_and_rmax` validates
  `r_max < min(L)/2` only when periodic.  Non-periodic calls may omit
  `boxsize` (or pass `None`).
* FFI: the edges buffer is reused; add one `int32[n_ells]` array argument for
  the ells, plus scalar attrs `n_ells`, `ell_max`, `los`.  No float buffer for
  mu: hard mode evaluates `P_l(mu_pair)` directly; soft mode derives the mu
  grid from scalars (`nmu`, `mu_c0`, `dmu`, `mu_sigma`) like cucount.
* `jzradius.types`: accept `BinAttrs(s=edges, pole=(ells, los))` and return
  `Count2Poles([Count2Pole(..., ell=l), ...])`, with the same `norm` and
  `attrs['wsum']`; autocorrelation counts stay doubled per ell (cucount's
  convention), cross counts unchanged.  `MeshAttrs` accepts a 3-vector
  `boxsize` and `periodic=False` (sky/survey catalogues).  Non-isotropic
  `mu`/`theta`/`k` binning stays out of scope.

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

### 5.4 Soft forward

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
`M[0] == 1` means the monopole slot is numerically today's soft count (up to
round-off in the renormalisation — assert `<= 1e-14` in tests, or special-case
`ill==0` to write the plain `scale * W_s` if bit-identity is required).

### 5.5 Soft backward

Given the `(n_bins, n_ells)` cotangent `g`:

1. `dL/dmu = sum_{b,ill} g[b,ill] * a * W_b(s) * dM_ill/dmu`, with
   `dM/dmu = (dnum - M*dsum)/sum` (same formula as cucount);
2. the s cotangent is unchanged: `sum_{b,ill} g[b,ill] * a * M[ill] *
   W'_b(s)`;
3. position update as in 5.3 with both terms.

The weight cotangents (`dL/dw_i`, `dL/dw_j`) stay `pair_scale * w_other *
sum_{b,ill} g*W*M`.

### 5.6 Shared memory / atomics

The block histogram becomes `n_bins * n_ells` doubles.  For the benchmark
grids (149 x 3) that is 3.6 KB, fine; validate the existing shared-memory
budget check (`shared_leaf` + histogram) and fall back to the global path if
`n_bins * n_ells` exceeds it.  Keep the per-thread staging and the single
flush.  For `n_ells == 1` the layout is identical to today.

### 5.7 Edge cases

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
* No gradient support through `ells`/`los` (integers/strings, static).

## 6. Reference, traversal and tests

* `jzradius/reference.py`: brute-force `O(N^2)` oracle gains `ells`, `los`;
  reuse `periodic_delta`, compute mu in NumPy, return `(n_bins, n_ells)`.
  This is the primary CPU check.
* `jzradius/traversal.py` host mirror: same, for the eager CPU path.
* `jzradius/types.py`: pole support as in §4; the self-pair term in cucount's
  zero mask is `(2l+1)P_l(0)` — jzradius excludes diagonals, so no correction
  is needed, but verify against cucount on a grid including `s = 0` so the
  difference is explicit.
* Tests:
  - `ells=(0,)` hard and soft equal today's output (tight, ideally bitwise);
  - hard/soft `(n_bins, n_ells)` vs the NumPy oracle, several LOS, log and
    linear grids, weights;
  - gradient `jax.grad` vs central finite differences for every LOS, ells
    `(0,2)`, `(0,2,4)`; include a pair near `mu=±1`;
  - cucount parity: hard exact, soft `~1e-13`, on random catalogues and the
    LRG catalogue; both auto and cross; `jzradius.types` `Count2Poles` values,
    norms and attrs;
  - pyfcfc parity: hard even multipoles via its `(ns, nmu)` pair counts and
    the `fac * P_ell` projection — `pyfcfc.boxes` for periodic cubic with
    `los='z'`, `pyfcfc.sky` for `periodic=False` with `los='midpoint'`;
    softmax multipoles with `soft_hist=True, soft_mu=False, soft_pad=0`;
    record the even-only and module/LOS caveats in the artifact;
  - geometry: anisotropic periodic `boxsize=(Lx, Ly, Lz)` against cucount
    (per-axis minimum image), and non-periodic/sky against `pyfcfc.sky`
    (no wrap, local midpoint LOS); the cubic periodic path must stay
    bit-identical to today;
  - input validation (`ells` order/range, unknown `los`), float32 vs float64.
* Full GPU suite plus the existing isotropic tests must stay green.

## 7. Performance plan

Cost model: `n_ells` multiplies atomics and the s-window walk in soft mode,
adds one `O(n_ells)` Legendre evaluation per pair in hard mode (negligible),
and triples the shared histogram for `(0,2,4)`.

Targets on the L40S, N=7.2M catalogue, relative to the current numbers
(hard log 0.461 s, soft log 2.625 s, adjoint 5.327 s):

* hard `(0,2)` and `(0,2,4)`: <= 2x the monopole hard time;
* soft `(0,2,4)`: <= 3.5x the monopole soft time (cucount's own ratio is the
  yardstick);
* adjoint: <= one extra forward, as now.

Benchmarks: add `--ells` (and keep `--mode`) to
`scripts/bench_real_catalog_2pcf.py`, compare against cucount hard and soft
multipoles, and pyfcfc where it computes multipoles; publish the table in
`docs/benchmarks.md`.  A dedicated `scripts/bench_multipoles.py` is only worth
it if the case sweep grows.

## 8. Milestones

| # | deliverable | files | estimate |
|---|---|---|---|
| M1 | API, config, FFI attrs, ells buffer, output shapes, `ell=0` fast path, NumPy oracle, validation, geometry (`boxsize` 3-vector + `periodic` flag) | `histogram.py`, `ffi.py`, `config.py`, `reference.py`, `traversal.py`, `cpu_path.py`, `src/*` | 3-4 d |
| M2 | hard forward + backward (geometry, Legendre, dmu), CPU parity vs oracle and cucount | `jzradius_kernels.cuh`, `jzradius_cuda.cu`, `jzradius_cpu.cpp` | 2-3 d |
| M3 | soft forward + backward (mu grid/profile, renormalisation, dM/dmu), adjoint tests | same | 3-4 d |
| M4 | `jzradius.types` poles, the cucount/pyfcfc oracle comparison script, docs, benchmark table, D-note for any deliberate differences | `types.py`, `scripts/compare_multipoles_oracles.py`, `docs/*`, `benchmarks/*` | 2-3 d |

Total ~2 weeks of focused work; M1+M2 already give usable hard multipoles,
which is what most clustering analyses need.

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
* **Oracle coverage is asymmetric.**  cucount covers signed mu, every LOS and
  both soft normalisations; pyfcfc covers even multipoles at `los='z'` and
  the softmax kernel with hard mu bins.  Do not treat a pyfcfc match as
  evidence for odd multipoles, non-z LOS, the Gaussian quadrature soft
  estimator or the soft-mu profile, and do not treat a cucount match as
  independent confirmation of the tree selection.
* **Soft mu-grid parity.**  Matching cucount's defaults (40 cells, `dmu =
  0.05`, `sigma_mu = 0.025`) is required for `1e-13` counts; any deviation
  becomes a visible systematic in the quadrupole.
* **Soft padding.**  jzradius has no buffer bins (`soft_pad=0`); cucount's
  default pads.  The isotropic comparison was still `~1e-13`, but the
  quadrupole is more sensitive to the outer bins — measure before claiming
  parity, and if it matters implement padding for both.
* **Atomics and shared memory.**  `n_bins * n_ells` may push the fast path over
  the shared budget on wide linear grids; keep a global fallback.
* **float32 gradients.**  `dmu` involves `1/s` and `1/|v|`; test the float32
  path separately (jzradius does not force x64).
* **`mu` near 0 for tiny s.**  Excluded pairs are the diagonal only; pairs
  with `s -> 0` but distinct can have unstable mu.  Decide whether to floor s
  for the LOS (cucount does not) and document.
* **API shape for one ell.**  Squeezing `(n_bins, 1)` keeps `ell=0` drop-in
  but makes the return shape depend on the argument; alternative is always 2-D
  and a breaking change for nothing.  Recommend squeeze.

## 10. Explicitly out of scope

* RA/Dec/redshift → Cartesian conversion (feed Cartesian positions; use
  `pyfcfc.sky` or astropy);
* non-Cartesian metrics (angular correlation `theta`, `s_perp`/`pi` binning);
* `mu`/`theta`/`k` as *binning* axes (only the `pole` projection is served);
* `Count2Jackknife` multipoles, selections, spin/bitwise weights, `count3`;
* FMM/multipole expansions (still excluded by `PLAN.md`);
* per-pair adaptive mu (the mu grid is static, as in cucount).
