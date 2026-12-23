# Next steps after M8 (frontend completion)

State: M9.1-M9.5 are implemented.  M9.1-M9.3 (rectangular box geometry:
helpers, per-axis pruning and traversal, pair kernels, selections,
soft/anisotropic paths and the cucount frontend) are committed and `main`
includes M8 (`e31d139`) through M9.3 (`eaa9b99`).  M9.4-M9.5 (D033): the
cucount probe established that periodic counts use exactly one minimum-image
separation per ordered pair and never enumerate extra images, so the
`r_max < min(boxsize)/2` validation gate was lifted and pinned by
`tests/test_multi_image.py`; this is a Python-validation + test/doc change
(no kernel or ABI rebuild needed).

Verification already done for M9.4-M9.5:

- Inline CPU oracle probe against `cucount.jax.count2` for `r_max > L/2`
  (cubic and rectangular, cross/self, multipoles): max relative error ~1e-15.
- Full test-file / GPU verification pending after the initial M9.3 run below.

Verification already done for M8-M9.3:

- CPU mirror and CUDA artifact rebuilt with `scripts/build_ext.py --force`.
- CPU: 131 passed (`test_frontend_complete`, `test_projected`, `test_types`,
  `test_multipoles`, `test_rp_pi`, `test_theta`, `test_soft_anisotropic`).
- GPU (`gn01`, l40s): 135 passed on the same files.
- Two findings fixed during verification: `pair_mu` now follows cucount's
  orientation convention `mu = (s - q) . u / |s - q|` (so odd-ell cross
  multipoles match cucount too; added `test_cross_odd_poles_match_cucount`),
  and `positions_type="xyz"` always column-stacks like cucount.

## 1. Immediate

1. Done: commit M8 (code, tests, docs, `PLAN_MULTIPOLES.md`, this file).
2. Done: spot-check the oracle harness.
3. Done: update `docs/benchmarks.md` only if a benchmark number changes.
4. Done: M9.1 GPU tests (`tests/test_box_geometry.py`), M9.2 GPU tests and
   M9.3 rectangular-box tests (`tests/test_anisotropic_box.py` 14 passed,
   plus anomalous multipole/theta/rp_pi/frontend/soft/hygiene regression:
   144 passed on `gn01`; both artifacts rebuilt).  Done: M9.4 probe and M9.5
   convention closure (`tests/test_multi_image.py`, D033; no rebuild needed).
   Next: M10 (frontend parity: `k`, splits, non-plain weights) or M11
   (performance), per the roadmap.

## 2. Open work / follow-ups (in rough priority)

* **Anisotropic benchmark table.** Run the sweep on `gn01` against
  `PYFCFC_WITH_SIMD=1` LTO pyfcfc and cucount (equal cores, adjoint columns,
  hard and soft separate), including `(s, mu)` and selections, then publish in
  `docs/benchmarks.md` and keep `benchmarks/anisotropic.json`.
* **`(s, mu)` extensions.** `pole` + `mu` (`Count2Poles` over s, mu) and soft
  `(s, mu)` (soft s x hard mu, or soft both axes) are cheap on the two-axis
  machinery; currently rejected.
* **Selections scope.** Selections combine with hard/soft s, theta, rp_pi and
  s_mu via the kernel predicate (and are static attrs, so sharding carries
  them); check explicit sharded coverage and document the stored-position
  theta semantics for periodic boxes (D031).
* **Sharding / multi-node.** `exchange=True` multi-node exchange, sharded
  gradients and CPU-under-`shard_map` remain unimplemented
  (`docs/multidevice-plan.md`).
* **Packaging / CI.** Verify `pip install` from sdist/wheel builds both libs;
  add a CI matrix (CPU mirror + GPU nightly on `gn01`); run the full suite and
  `compute-sanitizer` on the new kernels before the next release.
* **jztree upstream.** The fork/PR adding the needed jztree flags is not
  opened yet.
* **Remaining exclusions.** `k` binning axis, jackknife, spin/bitwise
  weights, `count3`.

## 3. Things to watch

* `nondiff_argnums` in `_hist_core` covers arg positions 5..30 (26 static
  args); any new trailing static argument must extend it.
* CPU and CUDA kernels must stay in sync (same `Params` fields, same
  `pair_mu` sign, `pair_selected` / `s_mu` arithmetic).  When adding attrs,
  update `ffi.build_params`, `ffi._attrs`, `decode_params` and the FFI handler
  registrations on both CUDA and CPU.
* jzradius never forces `jax_enable_x64`; new tests must run in float32 by
  default.
