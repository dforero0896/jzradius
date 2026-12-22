# Next steps after M8 (frontend completion)

State: M8 is implemented, built (CPU + CUDA sm_89), tested, committed and
pushed (`main` = `e31d139`).  M9 is in progress: M9.0 (plan hygiene), M9.1
(rectangular geometry helpers in `config.py`/`math.py`) and M9.2 (per-axis
rectangular pruning/traversal) are implemented on disk and GPU-tested; M9.3
(rectangular pair kernels) is next.

Verification already done for M8:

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
4. Done: M9.1 GPU tests (`tests/test_box_geometry.py` 11 passed) and M9.2
   GPU tests (`tests/test_traverse_planes.py tests/test_box_geometry.py
   tests/test_periodic.py` all passed on `gn01`; both artifacts rebuilt).
   Next: M9.3 (rectangular pair kernels).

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
