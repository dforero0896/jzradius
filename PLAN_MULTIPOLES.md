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

**Line of sight.**  Mirror cucount's `compute_pair_mu` / `LOS_TYPE`:
`'z'` (and `'x'`, `'y'`), `'midpoint'`, `'firstpoint'`, `'endpoint'`.  `mu` is
never folded; periodic images are applied first and the LOS is built from the
imaged positions (this matters for midpoint/firstpoint/endpoint).

**Multipole orders.**  Non-negative integers, strictly increasing, `l <= 8`
(cucount's `MAX_POLE`; the recurrence is cheap, so 16 is possible, but matching
cucount avoids a silent capability difference).  Output is s-major:
`slot = b * n_ells + ill`, reshaped to `(n_bins, n_ells)`.

## 3. Public API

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
* `RadiusHistogramConfig` gains `ells`, `los`; `_resolve_centers_and_rmax`
  unchanged.
* FFI: the edges buffer is reused; add one `int32[n_ells]` array argument for
  the ells, plus scalar attrs `n_ells`, `ell_max`, `los`.  No float buffer for
  mu: hard mode evaluates `P_l(mu_pair)` directly; soft mode derives the mu
  grid from scalars (`nmu`, `mu_c0`, `dmu`, `mu_sigma`) like cucount.
* `jzradius.types`: accept `BinAttrs(s=edges, pole=(ells, los))` and return
  `Count2Poles([Count2Pole(..., ell=l), ...])`, with the same `norm` and
  `attrs['wsum']`; autocorrelation counts stay doubled per ell (cucount's
  convention), cross counts unchanged.  Non-isotropic `mu`/`theta`/`k` binning
  stays out of scope.

## 4. Kernel design

### 4.1 Shared math header (`src/cuda/jzradius_kernels.cuh`, CPU mirror)

Add a small geometry header shared by both kernels:

```
struct PairGeometry { double mu, mu2; double rhat[3], lhat[3]; };

PairGeometry pair_geometry(const double d[3], const double xq[3],
                           const double xs[3], double r, int los);
double legendre(int ell, double mu);        // Bonnet recurrence, cached per pair
double legendre_deriv(int ell, double mu, const double *P);
```

* `legendre`: fill `P[0..ell_max]` once per pair (the s loop does not change
  mu), specialising even-only requests as cucount does.
* `leg` factor is `(2*l + 1) * P[l]` in the forward direction and
  `(2*l + 1) * P'[l]` for the mu cotangent.
* `mu = 1`/`-1` limits for `P_l'` (`l(l+1)/2` at `mu=1`, `(-1)^{l+1}
  l(l+1)/2` at `mu=-1`); clamp `|mu| <= 1` for float32 round-off.

### 4.2 Hard forward

`accumulate_pair_forward` gains `ells`, `n_ells`, `los`, `d`, `xq`, `xs`:

1. compute `mu` once (only when `n_ells > 1` or `ell_max > 0`);
2. hard bin index `k` as today;
3. `for ill: hist[k * n_ells + ill] += scale * (2*ell+1) * P[ell]`.

`n_ells == 1 && ells[0] == 0` takes the existing code path verbatim: no mu, no
Legendre, no extra atomics.  This is the regression guard for today's speed.

### 4.3 Hard backward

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

### 4.4 Soft forward

Fused, like cucount's `soft_add_pole`:

1. compute `mu` once and the mu profile `M[ill]` (renormalised Gaussian
   quadrature over the mu grid, windowed at `1e-13`; cost ~`kmu * n_ells` with
   `kmu` small, default 40-cell grid);
2. walk the s window once **per ell**, depositing `scale * M[ill] * W_s,b(s)`
   into `hist[b*n_ells + ill]`.

The s window normalisation (`pair_norm`) is ell-independent and computed once.
Atomics are `taps_s * n_ells`; the mu profile is evaluated once per pair.
`M[0] == 1` means the monopole slot is numerically today's soft count (up to
round-off in the renormalisation — assert `<= 1e-14` in tests, or special-case
`ill==0` to write the plain `scale * W_s` if bit-identity is required).

### 4.5 Soft backward

Given the `(n_bins, n_ells)` cotangent `g`:

1. `dL/dmu = sum_{b,ill} g[b,ill] * a * W_b(s) * dM_ill/dmu`, with
   `dM/dmu = (dnum - M*dsum)/sum` (same formula as cucount);
2. the s cotangent is unchanged: `sum_{b,ill} g[b,ill] * a * M[ill] *
   W'_b(s)`;
3. position update as in 4.3 with both terms.

The weight cotangents (`dL/dw_i`, `dL/dw_j`) stay `pair_scale * w_other *
sum_{b,ill} g*W*M`.

### 4.6 Shared memory / atomics

The block histogram becomes `n_bins * n_ells` doubles.  For the benchmark
grids (149 x 3) that is 3.6 KB, fine; validate the existing shared-memory
budget check (`shared_leaf` + histogram) and fall back to the global path if
`n_bins * n_ells` exceeds it.  Keep the per-thread staging and the single
flush.  For `n_ells == 1` the layout is identical to today.

### 4.7 Edge cases

* `s = 0` (self pairs are excluded, but near-duplicates can round to 0):
  define `mu = 0`, matching cucount's guard; document it.
* `mu` outside `[-1, 1]` by float32 round-off: clamp before `P_l`.
* `midpoint` with `|v| = 0` (antipodal pair across the box): guard, `mu = 0`.
* `r < edges[0]` in soft mode: the existing truncation applies per pair
  before the multipole projection.
* float32: mu/P_l in the particle dtype? Compute geometry in double inside
  the kernel as today (`Params` use doubles for scalars); positions may be
  float32, which limits mu to ~1e-7 — acceptable for `l <= 4`, state it.
* No gradient support through `ells`/`los` (integers/strings, static).

## 5. Reference, traversal and tests

* `jzradius/reference.py`: brute-force `O(N^2)` oracle gains `ells`, `los`;
  reuse `periodic_delta`, compute mu in NumPy, return `(n_bins, n_ells)`.
  This is the primary CPU check.
* `jzradius/traversal.py` host mirror: same, for the eager CPU path.
* `jzradius/types.py`: pole support as in §3; the self-pair term in cucount's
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
  - input validation (`ells` order/range, unknown `los`), float32 vs float64.
* Full GPU suite plus the existing isotropic tests must stay green.

## 6. Performance plan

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

## 7. Milestones

| # | deliverable | files | estimate |
|---|---|---|---|
| M1 | API, config, FFI attrs, ells buffer, output shapes, `ell=0` fast path, NumPy oracle, validation | `histogram.py`, `ffi.py`, `config.py`, `reference.py`, `traversal.py`, `cpu_path.py`, `src/*` | 2-3 d |
| M2 | hard forward + backward (geometry, Legendre, dmu), CPU parity vs oracle and cucount | `jzradius_kernels.cuh`, `jzradius_cuda.cu`, `jzradius_cpu.cpp` | 2-3 d |
| M3 | soft forward + backward (mu grid/profile, renormalisation, dM/dmu), adjoint tests | same | 3-4 d |
| M4 | `jzradius.types` poles, docs, benchmark table, D-note for any deliberate differences | `types.py`, `docs/*`, `benchmarks/*` | 2 d |

Total ~2 weeks of focused work; M1+M2 already give usable hard multipoles,
which is what most clustering analyses need.

## 8. Risks / open questions

* **Midpoint/firstpoint derivatives** are the main correctness risk; write
  them from scratch, test against finite differences, and cross-check against
  cucount's adjoint rather than trusting the table above.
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

## 9. Explicitly out of scope

* `mu`/`theta`/`k` as *binning* axes (only the `pole` projection is served);
* `Count2Jackknife` multipoles, selections, spin/bitwise weights, `count3`;
* FMM/multipole expansions (still excluded by `PLAN.md`);
* per-pair adaptive mu (the mu grid is static, as in cucount).
