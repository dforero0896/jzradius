# Known limitations (PLAN.md §23)

Status: Rev 4. Forward/backward kernels and the plane-native traversal run on
device, and the public call is `jax.jit`-able on a GPU. The live limitations are
below; the ones that bind most in practice are performance evidence (item 11),
the traced failure contract (item 12) and the CPU mirror (item 13).

## 1. One minimum image per ordered pair (no multi-image enumeration)

`periodic_delta` subtracts a single nearest image per axis:
`d -= L * round(d / L)`.  This matches cucount's convention exactly: each
ordered pair contributes at most once, at its componentwise minimum-image
separation, even when `r_max >= L/2` (the caller may bin minimum-image
separations up to the box half-diagonal).  No extra lattice images
`x_i + n L` and no nonzero self-images `i == i + nL` are enumerated; if a
distance distribution needs contributions from several images, this library
cannot represent it.  Non-periodic axes (`periodic=False`) use the raw pair
displacement and have no upper `r_max` bound.

## 2. Discrete topology

The neighbour set is a hard cutoff at `r_max`, so the map from positions to the
pair set is piecewise constant. Gradients are those of the *smooth* part
(softmax/Gaussian bin weights) and are correct almost everywhere; crossing
`r_max` or a leaf/work-item boundary changes the set and the gradient jumps.
Soft binning does not remove this discontinuity, and no attempt is made to
detect or report it.

## 3. Atomics and `deterministic=False`

The CUDA forward/backward kernels accumulate with `atomicAdd`. Runs are
usually bitwise identical on the same device, but the hardware provides no
ordering guarantee. `deterministic=True` is rejected with an explicit
`JzRadiusError` in v1 rather than silently ignored. A deterministic path
(sorted accumulation or per-block reduction trees) is future work.

## 4. Softmax tail truncation at `r_max`

Pairs are dropped at `r_max`, so the sum of softmax weights over the
*retained* catalogue is not the full-catalogue sum. For very small `T` the
dropped tail is negligible; for `T` comparable to `r_max` it is not.
Callers who need a normalization that includes the tail must add the analytic
tail themselves — this library reports the truncated sum.

## 5. Small `T` conditioning

`temperature` is floored at `1e-6` (float64) / `1e-4` (float32) by
`validate_temperature`. As `T -> 0` the softmax saturates: weights become 0/1,
`dL/dr` collapses to the nearest bin only, and the VJP becomes poorly
conditioned (`dL/dr = C - A*B` loses precision through cancellation). Expect
gradient noise proportional to `1/T^2`; prefer larger `T` or Gaussian mode for
gradient-based work.

## 6. Coincident particles and `r_safe`

Distances are evaluated as `r = sqrt(r2 + eps)` with `eps = 1e-60` (float64) /
`1e-30` (float32), which keeps `r > 0` for exactly coincident distinct
particles. The backward pass additionally skips pairs with
`r < r_safe = max(1e-12 * L, eps)`, so those pairs contribute to the forward
histogram but receive **zero** gradient. This avoids `1/r` blow-up but means a
zero-separation configuration is not differentiable.

## 7. Static binning parameters / recompilation

`bin_centers`, `temperature`, `r_max`, `boxsize`, `leaf_size`, `mode` and the
pair convention are static arguments of the `custom_vjp` core
(`jax.custom_vjp(nondiff_argnums=...)`). Changing any of them retraces the
forward and recompiles the FFI calls. Changing `n_bins` also changes the output
shape, so a caller looping over bin counts triggers one compilation per count.

## 8. Devices and sharding

`sharding_mesh=None` (the default) keeps the single-device path. Passing a mesh
from `jzradius.create_sharding_mesh()` shards the **query** catalogue along the
mesh axis, replicates the source, and sums the per-device histograms: cross
correlations and `pair_convention="unique"` self-correlations are supported on
one node's GPUs (Phases 1-2 of `docs/multidevice-plan.md`, validated exactly at
`D = 1..3`). The self path walks a per-device suffix of the padded catalogue so
the work stays at `N^2/2`; its memory cost is one replicated copy of the source
per device, which is the limit for catalogue sizes.

The anisotropic axes ride the same walk: multipoles (any `ells` <= 8, global
and local lines of sight), `binning="theta"` and `binning="rp_pi"`, in hard
mode and in the soft modes (Gaussian and softmax).  The second grid (the
angular axis or the `pi` edges) is taken from the closure rather than a
`shard_map` operand because `_hist_core` receives it in a `custom_vjp`
nondiff slot, where a traced operand is rejected; every unordered pair is
still visited on exactly one device, and the self-pair symmetrisation
(odd multipoles, `(rp, pi)` orientation split) follows the same rule as the
unsharded self walk, so the anisotropic counts match the single-device result
up to summation order (exactly for unit-weight hard counts).  `mode="softmax"`
with `soft_axes!="both"` is still refused, as on the single-device path.

Not implemented yet: multi-node meshes and `exchange=True` (Phase 5),
`pair_convention="directed_half"` under sharding, and the CPU backend under
`shard_map` (the host mirror is eager-only). Those raise with a pointer to the
plan rather than returning a wrong count. `max_work_items` and the frontier
ceiling describe **one shard**, not the whole job.

## 9. Upstream attribution

`jztree` is consumed as an installed dependency (pinned commit in
`docs/environment_lock.md`); no source is vendored or forked. If code is ever
copied from it, the original copyright and license must be retained and the
copy called out in `docs/discrepancies.md`.

## 10. KNN scaffolding never on the production path

`jztree.knn` was inspected during the M2 upstream audit and is **not** used by
`jzradius`. The production path is Morton-tree adaptation plus dual-tree radius
traversal (`jzradius/traversal.py` for CPU/work-item generation,
`src/cuda/jzradius_cuda.cu` for the device kernels). No approximate-KNN result
is used to claim a radius query.

## 11. Residual host work in the call path

`custom_vjp`'s forward rule builds the jztree hierarchy on the device but still
flattens it and drives the FFI calls from Python. After the M9 work (device-side
dual-tree work queue, D013, and balancing levels over jztree's flat small-N
hierarchies, D014) the wall-clock forward on one A30 (float64, 20 bins,
`r_max=0.05`, `L=1`) is 0.162 s at N=1e4, 0.180 s at N=5e4 and 0.310 s at
N=1e5, with `jax.grad` within 1.08x, i.e. 9.4x faster than v1 at N=1e5. The
host share of the call is 14% at N=1e4 and 45% at N=1e5 (validation,
`jnp.take`, `ffi_call` dispatch, sync) -- that, not the tree build, is what
remains of D012. The PLAN §21 targets (1e6 particles in seconds) are still not
demonstrated: N=1e6 needs the §2.5 scale-tier approval, and removing the Python
overhead needs the jit-able entry point (next item).

## 12. GPU jit support, traced failure contract, eager CPU fallback

On the GPU, `jax.jit` works for both self-query and cross-correlation calls:
the jztree hierarchy, plane traversal and pair counting are device programs.
Tracing requires an explicit `r_max`; the median-spacing default needs a host
read. `jax.grad`/`value_and_grad` use the analytic kernel VJP.

The CPU path still needs host-side trees (`jzradius/cpu_path.py`) and remains
eager-only. The GPU path never falls back to the legacy host-flattened work
queue; if the packed-plane hierarchy cannot be built it raises with the jztree
cause attached instead of silently switching paths.

Failure contract asymmetry (D016), the one thing callers must know:

| condition | eager | inside `jax.jit` |
|---|---|---|
| emitted leaf rectangles exceed `max_work_items` (fused) or the legacy list overflows | `WorkQueueOverflow` | histogram and all cotangents are `NaN` |
| malformed packed planes (status 2) | `JzRadiusError` | `NaN` |
| hard `bin_edges` / centres beyond `r_max` | `RadiusConfigError` | `NaN` |

A trace cannot read a device scalar or raise on it, so the traced branch
poisons the output rather than returning an under-counted histogram. Size
`max_work_items` conservatively for traced calls and assert finiteness if the
result feeds an optimizer; `jax.experimental.checkify` composes with the eager
form.

Note on sizing (D021/D022): the traversal has **two** static capacities -- the
interaction list (`work_cap`) and the frontier (`frontier_cap`) -- and both are
estimates derived from packed-plane shapes, never from device data. Emitted rows
grow with density (`r_max/L`, clustering) and, for cross-correlation, with the
*product* of the two trees' node counts, so no fixed multiple of the node count
is safe. Eagerly both are grown and retried (4x per attempt) up to
`max_work_items` / `1<<22`; under `jax.jit` there is no retry, so a wide or dense
radius needs an explicit, generous `max_work_items` -- worst case about the
leaf-pair count `n_leaves^2 / 2` for self, `n_leaves_q * n_leaves_s` for cross --
since an overflow becomes `NaN` rather than an exception.  Since M11.1 each
interaction-list row is a compact two-`int32` packed `(start, count)` pair rather
than four separate endpoints, halving the memory attributed to `work_cap`; the
capacity itself still has to be sized from node/leaf counts, not device-read pair
counts.

Since M11.2 the CUDA default is **fused traversal**: no interaction-list buffer
is allocated. `max_work_items` is still enforced as the maximum number of
emitted leaf rectangles (status 5), but only `frontier_cap` is a real allocation
capacity; eagerly it is grown and retried, while under `jax.jit` it remains
static. `max_work_items` itself does not grow the frontier. Set the static
environment variable `JZRADIUS_TRAVERSAL_MODE=legacy` (or `bfs`/`off`/`0`/`false`)
before importing jzradius to restore the old BFS + flat-list behaviour.

Also (D023): the effective leaf size is clamped to `min(leaf_size, N//2)`,
because jztree returns a zero-leaf hierarchy when the catalogue is no larger than
`max_leaf_size`. The same value is used as the CUDA shared-memory staging bound,
so tree, traversal and kernels agree by construction; `leaf_size` above that
clamp is silently reduced rather than rejected.

## 13. Small-input tree fallback

`jztree`'s leaf-buffer estimate can raise "Tree-Leaf allocation too small" for
small/irregular inputs (e.g. N=17 with `max_leaf_size=32`). The eager CPU
compatibility path may still use the in-house median-split tree, which is exact
but slower to build (D011). The GPU production path refuses that fallback and
uses a conservative static allocation factor instead -- which means that under
`jax.jit`, where jztree's guard is suppressed (D015), an undersized allocation
shows up as a traversal status word / `NaN`, not as a jztree exception.

## 14. Hard mode gradients (D017)

`mode="hard"` is differentiable in the weights and *not* in the positions: the
bin assignment is piecewise constant in `r`, so `dL/dr = 0` and coordinate
cotangents are exactly zero, while `dL/dwq_i = pair_scale * sum_j ws_j g_{k(r)}`
is the exact count derivative. A caller who needs a differentiable radial
distribution must use `softmax`/`gaussian` mode; hard mode is the counting and
validation path.

## 15. `cross` traversal is CUDA-only

`ffi.traverse_cross` has no CPU symbol; on the CPU backend cross-correlation
runs through the legacy host descent. The plane-native cross path is therefore
only exercised on a GPU (`tests/test_jit_path.py`,
`tests/test_plane_parity.py`) (D019).

## Verification status

The counts below are the ones a run must reproduce; they are recorded per run in
`STATUS.md`. The CPU column is measured for this tree; the CUDA runtime column
is pending `docs/validation-plan.md` V2.

- CPU mirror of the shared arithmetic: compiled (`libjzradius_cpu.so`, g++ 12.4
  against jaxlib 0.10.2 headers) and exercised through the **same
  typed-FFI/custom_vjp path** as the GPU build. Measured 2026-12-07:
  **385 collected, 362 passed, 23 skipped, 0 failed, 102.7 s**, with pyfcfc 0.3.0
  importable so the oracle tiers ran (`test_phase_o_gate.py` 24,
  `test_hard_mode.py` 5, `test_oracle_pyfcfc.py` 8, `test_external_pyfcfc.py` 5).
  All 23 skips are GPU-marked tests (D020).
- CUDA: `nvcc` 12.3 builds `libjzradius_cuda.so` for `sm_80/86/89/90` and
  exports `JzRadiusForward`, `JzRadiusBackward`, `JzRadiusNodeBounds`,
  `JzRadiusWork`, `JzRadiusTraverse`, `JzRadiusTraverseCross` (verified with
  `nm -D`, and both handlers register under the locked jaxlib 0.10.2).
- CUDA **runtime**: pending for this tree (V2: validate driver + full suite +
  `compute-sanitizer`). Historical records: v1/M9.1 `293 passed, 1 skipped` on an
  A30 in ~4 min; the Rev 4 partial runs reached only "CPU 253 passed, GPU 14
  passed" (`docs/m9-handoff.md`), which is a subset, not the suite. Until V2
  completes, GPU execution of the plane path, the shared-memory kernels and the
  jit entry point is *unproven*, and note that the in-tree artifacts once failed
  to register at all because they had been built by a newer jaxlib -- see
  `docs/environment_lock.md`.
- External cross-check (independent implementation and adjoint): pyfcfc
  `0.3.0`. Hard counts match exactly (`tests/test_phase_o_gate.py`); soft
  counts match to `5e-15` relative and cross-adjoint gradients to `2e-13`
  (N = 220, 8 bins, T = 0.01, `sigma = T/sqrt(2)`). pyfcfc's **auto-pair**
  `soft_hist_vjp` is not used as an oracle: it disagrees with pyfcfc's own
  finite-difference counts once its index-preserving tree splits. Self
  gradients are obtained from the correct cross adjoint on two identical
  catalogues. Run with `examples/example_soft_hist_jax.py`,
  `tests/test_external_pyfcfc.py`, or `tests/test_phase_o_gate.py`.
- Timing (not a correctness gate) is in `docs/benchmarks.md`; the recorded table
  reflects the M9.1 host-side construction, see item 11.

## `jzradius.types`: what the frontend does not serve

The cucount-style frontend (`docs/lsstypes.md`) serves `BinAttrs(s=...)` with
an optional `pole=(ells, los)` axis or a `mu=(edges, los)` second axis,
`BinAttrs(s=..., k=...)` with `pole` (hard `(s, k)` multipoles),
`BinAttrs(theta=...)` on unit-vector positions and
`BinAttrs(rp=(edges, los), pi=(edges, los))`, with `SelectionAttrs(s=..., theta=...)`
and sky-table `Particles` (`positions_type="rdd"/"rd"`), always with plain
weights.  Hard jackknife splits (`Particles(splits=...)` +
`spattrs=SplitAttrs(mode="jackknife", nsplits=N)`) return an
`lsstypes.Count2Jackknife` with the `ii`/`ij`/`ji` blocks and per-realisation
norms; soft counts reject splits.  Spin/bitwise weights and `count3` are not
implemented; the wrappers raise `NotImplementedError` instead of silently
counting something else.  Rectangular `boxsize` (three positive sides) is
supported, including non-periodic axes via `periodic=False`; `theta` selections are on stored *unit* vectors
(use `positions_type="rd"`/`"rdd"`), and `mu`-axis, `(s, k)` and split counts
are hard-only (soft kernels work on `s`, `theta` and `(rp, pi)`).

Soft `theta` and soft `(rp, pi)` (width-scaled Gaussian and softmax) are served
(M7).  There is no cucount or pyfcfc oracle for them — cucount's anisotropic
frontend is hard-only and pyfcfc's soft kernel is softmax-normalised — so they
are validated against an ordered-pair NumPy reference and finite differences.
`PLAN_MULTIPOLES.md` records the conventions, the adjoint and the validation
gates.
