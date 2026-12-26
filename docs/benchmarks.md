# Benchmarks

## What has been measured

Both backends. The GPU node stall reported as D003 has since cleared, so the
suite and a timing sweep now run on a real device.

### CUDA kernels on one A30 (24 GB, driver 610.57.04)

`scratch/gpu_bench.py`, float64, `L=1.0`, `r_max=0.05`, 20 bin centers,
`temperature=0.05`, uniform points, `self_query=True`, softmax. Wall clock
includes the host-side tree build and work-item generation (they dominate —
see D012); "cold" is the first call including compilation.

| N | fwd | fwd (cold) | fwd+bwd (`jax.grad`) | ratio bwd/fwd |
|---|---|---|---|---|
| 10 000 | 0.76 s | 10.4 s | 0.87 s | 1.14 |
| 50 000 | 12.4 s | 17.7 s | 12.3 s | 0.99 |
| 100 000 | 3.05 s | 11.3 s | 3.02 s | 0.99 |
| 300 000 | 18.2 s | 25.3 s | 18.4 s | 1.01 |

The `grad` call costs essentially the same as the forward call because the
kernels are a small part of the total: the Python/NumPy tree build and the
work-item descent dominate. The `n=50 000` row is slower than `n=100 000`
because the host build is not monotone in wall clock on this filesystem; treat
these as order-of-magnitude numbers, not a scaling law.

Correctness at the same sizes was checked separately against pyfcfc's **hard
counts** (exact pair set) and pyfcfc's soft histogram / cross adjoint (float64
~1e-15 relative values, ~1e-13 gradients). Brute-force timings are not used:
pyfcfc is the reference implementation. `reference_histogram` is kept only as
a small-N unit oracle.

### CPU mirror, single-threaded

Host: login node `nyx`, AMD EPYC 7763, Python 3.11.17, JAX 0.10.2
(`JAX_PLATFORMS=cpu`), float64, `leaf_size=32`, `r_max=0.25`, `L=1.0`,
16 bin centers, `temperature=0.05`, uniform points, softmax mode.
Timings are wall-clock including host-side tree construction and work-item
generation; the "steady" column is a second identical call (kernels already
registered/compiled), and `fwd+bwd` is one `jax.grad` of the summed histogram
including retracing.

| N | first call | steady call | fwd+bwd |
|---|---|---|---|
| 512 | 0.152 s | 0.010 s | 0.389 s |
| 2048 | 0.224 s | 0.097 s | 0.358 s |
| 8192 | 1.381 s | 1.219 s | 2.328 s |

These numbers are dominated by the scalar CPU loops and host tree build. They
are useful only as a correctness-path sanity check and to bound the work-item
count; they say nothing about GPU throughput.

## M9.1 component breakdown (legacy: device work queue + host balancing)

**These numbers are from the retired production path** (`work_queue.py` +
`tree_adapter.add_balancing_levels`), superseded by the plane-native traversal
and the shared-memory kernels. They are kept as the "before" half of the Rev 4
Gate B comparison and as the v1 trajectory; `docs/benchmarks-legacy-m9.1.md`
section markers aside, the current table is the next one.

`scripts/bench_components.py`, median of 5 repetitions, node-local scratch
(`/tmp`, never NFS -- see D003), one A30, float64, `L=1.0`, `r_max=0.05`,
20 bins, `temperature=0.05`, `leaf_size=32`, `self_query=True`, uniform points.
Frozen v1 numbers are in `benchmarks/baseline_v1.json`, the current tree in
`benchmarks/components.json`. `host_frac` = (`wall_fwd` - device stages) /
`wall_fwd`, where the device stages are the jztree build, the device work-item
queue and the histogram kernel.

| N | nodes | work items | jztree build | flatten | host descent | device queue | fwd kernel | wall fwd | wall grad | host frac |
|---|-------|-----------|--------------|---------|--------------|--------------|------------|----------|-----------|-----------|
| 1e4 | 636 | 6 487 | 130 ms | 8 ms | 201 ms | 8.5 ms | 0.7 ms | 0.162 s | 0.164 s | 14.0% |
| 5e4 | 2 885 | 29 761 | 146 ms | 13 ms | 1 021 ms | 9.6 ms | 1.5 ms | 0.180 s | 0.194 s | 12.5% |
| 1e5 | 5 398 | 63 854 | 159 ms | 21 ms | 1 303 ms | 9.6 ms | 2.7 ms | 0.310 s | 0.322 s | 44.7% |

Reading of the table:

- The **device work queue** (D013) is 20-130x faster than the interpreted host
  descent it replaces: 1.30 s -> 9.6 ms at N=1e5. Its item set is compared
  against the host descent on every benchmark case
  (`work_items_device_matches_host`).
- **Tree balancing** (D014) removed the flat-hierarchy cliff: jztree returns a
  root-with-all-leaves tree below ~6e4 particles, so N=5e4 used to cost
  2.31e6 node-pair visits in the host descent. After grouping the leaves into
  4-ary parents the same case needs 2.17e5 visits and the old N=5e4 anomaly
  (1.26 s, 4-7x slower than N=1e5) is gone: 0.180 s.
- **v1 comparison** (`baseline_v1.json`, same node, same protocol) at N=1e5:
  wall fwd 2.906 s -> 0.310 s (9.4x), wall grad 2.916 s -> 0.322 s, host
  fraction 95.4% -> 44.7%.
- `bwd/fwd` = `wall_grad/wall_fwd` = 1.01-1.08, well inside the <= 2.0 target.
- The remaining host time is the Python call path around the kernels
  (input validation, `jnp.take` permutation, `ffi_call` dispatch, device->host
  sync), not tree construction. Getting it under the plan addendum's 10%
  target at N=1e5 needs the jit-able entry point (M9.2, D008), where that
  Python work is traced away instead of re-executed per call.
- N=1e6 was **not** run: it is a scale-tier measurement that needs approval
  (PLAN.md 2.6), and with 20 neighbours it would need ~1e7 interactions
  (~120 MB) for the interaction list alone.

## Rev 4 component breakdown (plane-native traversal + shared memory)

**Measured 2026-12-08** on gn01, NVIDIA L40S (46 GB, driver 610.57.04),
jax/jaxlib 0.10.2, float64, `L=1.0`, `r_max=0.05`, 20 bins, `temperature=0.05`,
`self_query=True`, `unique`, uniform points, median of 5 with both paths warmed.
`scripts/bench_components.py`, artifacts `benchmarks/components.json` and
`logs/v3c/leaf{16,64}.json` (the M9.1 tree is archived in
`benchmarks/components_m9.1.json`).

| N | leaf | items | work_cap | traverse | fwd kernel | bwd kernel | wall fwd (eager) | **jit fwd** | jit val+grad | dispatch share | fwd / jit fwd |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 000 | 32 | 6 487 | 20 016 | 1.4 ms | 1.9 ms | 2.1 ms | 0.213 s | **3.1 ms** | 4.8 ms | 98.6% | 63% |
| 50 000 | 32 | 29 761 | 100 016 | 2.9 ms | 12.8 ms | 12.8 ms | 0.306 s | **16.6 ms** | 28.6 ms | 94.6% | 77% |
| 100 000 | 32 | 63 854 | 200 016 | 5.1 ms | 34.1 ms | 33.9 ms | 0.646 s | **43.3 ms** | 75.9 ms | 93.3% | 79% |

`traverse` is the entire dual-tree walk in one FFI op; `items` is the interaction
list it produced; every case has `traverse_status = 0`, `tree_fallbacks = 0` and
`steps` between 9 and 11 (budget `2*nlevels+1`). The item counts match the M9.1
table exactly (6 487 / 29 761 / 63 854), which is the traversal-parity gate
holding on measured data rather than on a test alone.

| N=1e5 leaf sweep | items | traverse | fwd kernel | jit fwd | ns / candidate pair |
|---|---|---|---|---|---|
| leaf 16 | 210 803 | 9.5 ms | 47.1 ms | 64.5 ms | 0.87 |
| leaf 32 | 63 854 | 5.1 ms | 34.1 ms | 43.3 ms | 0.52 |
| leaf 64 | 29 024 | 2.8 ms | 38.4 ms | 42.5 ms | 0.32 |

### What the numbers say

* **jit removes 93-99% of the eager wall.** The traced call is one XLA program,
  so the Rev 4 "host fraction <= 5%" gate is satisfied on that path by
  construction; the eager path still pays 0.20-0.60 s of Python dispatch, which is
  what `jit` was added to remove (D008 closed by D016). Eager wall timings are
  also noisy run to run (0.285 s vs 0.646 s at N=1e5 across two invocations of the
  same script) for the same reason; the jit columns are the stable ones.
* **The leaf kernels are now the dominant device cost** -- 63-79% of the jitted
  forward. This inverts the M9.1 premise ("forward kernel is 1-3 ms, not the
  bottleneck"), and it means the remaining wins are inside the kernel: one `exp`
  per bin instead of two passes, a warp-level reduction before the shared
  histogram atomics, and more than one rectangle per block (the list in
  `docs/m9-handoff.md` Task 4, which its own decision rule had deferred until the
  kernels were known to be large -- they are).
* **`forward_kernel_s = 2.7 ms` in the M9.1 table was an async-launch artifact**,
  exactly as `docs/m9-handoff.md` Task 1 suspected: it timed the launch, not the
  kernel. The properly blocked value at N=1e5 is 34.1 ms, which is the right order
  for ~6.5e7 candidate pairs x 20 bins. Consequently **Gate B's kernel-time
  before/after cannot be scored against that baseline**; the honest statement is
  that the shared-memory kernels are now measured correctly and are the hot path,
  with no evidence of regression (and the wall-clock comparison, 0.310 s eager
  then vs 43.3 ms jitted now, is 7.2x).
* **Padding the interaction list costs nothing measurable.** `work_cap` is 3.1x
  the item count at N=1e5, and timing the padded launch instead of the real rows
  differs by <= 0.4 ms (`forward_kernel_padded_s` is recorded to keep this
  checkable). This refutes the hypothesis, written earlier in the validation
  plan, that the padded `grid(work_cap)` launch explained the apparent kernel
  regression: sentinel blocks exit on the first load and are effectively free.
* **Larger leaves are cheaper per candidate pair** (0.87 -> 0.52 -> 0.32
  ns/pair for leaf 16/32/64), because the shared-memory source leaf is amortized
  over more query particles. Leaf 64 also cuts the item count 2.2x. `leaf_size=32`
  is therefore not the tuning optimum for kernel cost; it is the default inherited
  from jztree, and it stays the default because it minimizes `traverse` and memory
  together -- but leaf 64 is the setting to benchmark for a cosmology-sized run.

### Known measurement caveats

* `host_frac` from the M9.1 protocol (subtracting standalone eager stage times
  from a wall time) is **not** a host fraction and went negative at N=1e5; it is
  reported as `host_frac_legacy`, and `host_frac_jit` is clamped at 0 because the
  staged programs each materialize their own outputs (the traversal stage pays for
  copying a `(work_cap, 2)` buffer that the full program consumes on device).
  "Dispatch share" above is `1 - jit_fwd / wall_fwd`, which is the meaningful
  quantity.
* Absolute times are on an L40S, not the A30 the M9.1 numbers came from.

## M11.1 compact interaction list (2026-12-25)

The interaction-list rows were packed from four `int32` fields (`q0,q1,s0,s1`,
16 bytes/row) to two `int32` fields (8 bytes/row).  Each packed field stores
`(start, count)` for one leaf range; the split point is derived from the particle
count and cached in `Params.work_bits`, while `-1` remains the sentinel row used
by the padded traced API.  The eager production path asks for `pad_tail=False`,
reads `n_work` on the host and slices the real rows before launching the
histogram kernels.

`scripts/bench_components.py --n 10000 50000 100000 --repeats 5` on gn01,
NVIDIA L40S, jax/jaxlib 0.11.2, float64, `L=1.0`, `r_max=0.05`, 20 bins,
`temperature=0.05`, `leaf_size=32`, self/uniform.  Artifact:
`benchmarks/components_m11_1.json`.

| N | items | work_cap | traverse | fwd kernel | bwd kernel | jit fwd | old/new bytes for items | old/new bytes for work_cap |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 000 | 6 487 | 20 016 | 1.6 ms | 3.1 ms | 3.2 ms | 3.0 ms | 103.8 kB / 51.9 kB | 320.3 kB / 160.1 kB |
| 50 000 | 29 761 | 100 016 | 3.4 ms | 17.5 ms | 14.4 ms | 19.5 ms | 476.2 kB / 238.1 kB | 1.60 MB / 0.80 MB |
| 100 000 | 63 854 | 200 016 | 5.2 ms | 48.8 ms | 36.0 ms | 56.1 ms | 1.02 MB / 0.51 MB | 3.20 MB / 1.60 MB |

The interaction-list item counts are identical to the M11.0 baseline (6 487 /
29 761 / 63 854), and all traversal statuses are 0: the packing changes storage,
not which leaf pairs are found.  The N=100k `r_max=0.2` comparison was rerun at
the explicit large-capacity setting used by M11.0 (`max_work_items=1<<27`) and
stored in `benchmarks/vs_cucount_rmax0.2_m11_1_bits.json`: jzradius 283.1 ms vs
cucount 125.3 ms, speedup 0.44x, exact parity.  This is within run-to-run noise
of the previous 281.7 ms result, while the full-capacity work list is halved from
1.074 GB to 0.537 GB.  An intermediate version that recomputed the packing split
per kernel block cost 387 ms; caching the bit split in `Params.work_bits` removed
that regression.

**What M11.1 fixed:** the interaction-list memory footprint and the allocation
cliff at `1<<27` work slots.  **What it did not fix:** the dense-walk leaf-kernel
cost or the small-`r_max` mesh regime; N=1e5, `r_max=0.2` is still 2.3x slower
than cucount even though it now fits.

## M11.2 fused traversal (2026-12-26)

The GPU traversal now runs the leaf kernels directly from each traversal step,
without materialising the interaction list: blocks grab batches of frontier
items, write children for the next level and append packed `(start, count)`
leaf rectangles to a bounded shared-memory queue (256 rows), then all block
threads process that queue immediately with the same leaf kernels as the legacy
path.  `max_work_items` is still honoured as a contract: emitted leaf
rectangles are counted atomically and exceeding the budget returns dedicated
status 5 (`WorkQueueOverflow` eagerly, `NaN` under `jit`), without allocating
a work buffer.  The frontier remains the only allocated capacity and is grown
by eager retries; the original BFS + flat-list path stays available behind the
static switch `JZRADIUS_TRAVERSAL_MODE=legacy` (also `bfs`/`off`/`0`/`false`).

Dense uniform benchmark, `benchmarks/vs_cucount_rmax0.2_m11_2_fused.json`
(`scripts/bench_vs_cucount.py`, N=100000, `r_max=0.2`, 20 bins, leaf 32, L40S,
5 repeats):

| case | jzradius jit | cucount jit | speedup | parity |
|---|---:|---:|---:|---:|
| N=1e5, `r_max=0.2L`, default `max_work_items=1<<22` | **98.2 ms** | 125.4 ms | **1.28x** | 0 |

The emitted list would have been 869,378 compact rows (~7 MB), far below the
default budget, and the fused path neither allocates the old `1<<27`-slot
buffer nor drops to `0.44x` against cucount.  This removes the capacity cliff
described in the M11.1 section.  All targeted GPU test files pass with fused
default, including self/cross, unique/ordered, folded images, local LOS,
multipoles, soft/Gaussian, theta, `(rp, pi)`, `(s, mu)`, `k`, jackknife,
float32 and adjoint; legacy mode remains covered by the same tests.

On the full AbacusSummit LRG linear request (7,178,983 objects, leaf 256,
`r_max=149.01`, `max_work_items=1<<27`), a controlled same-process A/B run
(2 warm-ups, 3 timed calls) measured **6.692 s fused vs 6.692 s legacy BFS**
(individual samples 6.691/6.693/6.692 vs 6.692/6.692/6.693 s, bit-identical
counts).  The earlier M11.0 baseline was 6.675 s; the fused path therefore
matches the legacy linear time within run-to-run variance while removing its
work-list allocation.  A separate `bench_real_catalog_2pcf.py --grid linear
--mode hard` run recorded 7.012 s vs cucount 25.242 s (parity 0) in
`benchmarks/real_catalog_linear_m11_2.json`.

**Why keep the fallback:** the fused path is the default and wins the dense
regime; the legacy BFS path is retained as a static rollback and for existing
FFI/ABI tests.  M11.3 still targets the sparse small-`r_max` regime where
cucount's mesh wins, and M11.4 targets the anisotropic soft kernels.

## Preliminary device-program timing (validate-driver probe, not V3)

`scratch/plane_validate.py`, NVIDIA L40S, float64, `L=1`, `r_max=0.05`, 12 bins,
`leaf_size=32`, `self_query=True`, uniform:

| N | first eager fwd | jit fwd (steady) | eager grad |
|---|---|---|---|
| 10 000 | 14.315 s | **0.003 s** | 3.267 s |
| 40 000 | 16.163 s | **0.018 s** | 2.975 s |

Two readings, one of which is a warning about my own measurement:

* **What is solid:** the jitted plane pipeline runs forward in ~3 ms at N=1e4 and
  ~18 ms at N=4e4 (superlinear but mild), i.e. the device-resident path is not
  the bottleneck anywhere near these sizes. For comparison the retired M9.1 host
  path took 0.162 s / 0.310 s for the *whole* forward.
* **What is NOT established:** the "eager" column. The probe times the *first*
  eager call after a jit compile, so it is dominated by tracing/compilation and
  per-op dispatch, and it is not comparable to the steady jit column. It also
  contradicts itself (eager grad < eager fwd), which is only possible if fixed
  overhead dominates. On jaxlib 0.10.2 that overhead is expected (environment
  lock §FFI ABI pairing, cluster rule §10.2), but the number itself is bad
  methodology and must not be quoted.
* Consequence for V3: warm up **both** paths, report median-of-5 steady values,
  and print ns/element alongside seconds (`GPU_SLOWNESS_REPORT.md` §10.5).
  `scripts/bench_components.py` already does this; the probe does not, and is
  labelled accordingly.

## Head-to-head vs pyfcfc

![jzradius vs pyfcfc](../figures/bench_vs_pyfcfc.png)

**Measured 2026-12-09** on gn01, NVIDIA L40S, jaxlib 0.10.2, float64, `L=1.0`,
`r_max=0.05`, 20 bins, `sigma = temperature/sqrt(2) = 0.0354` for the soft rows,
self pairs, uniform points, median of 5 after warm-up. pyfcfc 0.3.0 is built
with the **stock SIMD + LTO flags** (`PYFCFC_WITH_SIMD=1`, no `NO_LTO`) and
reports `simd_info() == (2, 'AVX2')` on this node (EPYC 7763, no AVX-512). It
runs with `OMP_NUM_THREADS=32` on a 64-CPU allocation: 32 physical cores plus
their SMT siblings. A thread sweep at N=1e5 (soft, on the SIMD build before LTO
was enabled) gave 54.6 / 44.2 / 42.1 / 44.5 ms for 8 / 16 / 32 / 64 threads, so
32 -- one per physical core -- is pyfcfc's best configuration here and the one
used for the final run; the extra logical CPUs hurt. Artifacts: `benchmarks/vs_pyfcfc.json`,
`figures/bench_vs_pyfcfc.{png,pdf}`, log `../logs/vs_pyfcfc/bench_simd32.log`.
Script: `scripts/bench_vs_pyfcfc.py`.

| N | mode | pyfcfc (AVX2, 32t) | jzradius eager | jzradius jit | pyfcfc / jit | count parity |
|---|---|---|---|---|---|---|
| 1 000 | hard | 1.79 ms | 154 ms | **1.04 ms** | 1.73x | 1e-16 |
| 1 000 | soft | 1.55 ms | 109 ms | **1.16 ms** | 1.34x | 7e-16 |
| 10 000 | hard | 6.24 ms | 208 ms | **1.81 ms** | 3.45x | 1e-16 |
| 10 000 | soft | 6.59 ms | 105 ms | **2.58 ms** | 2.55x | 2e-15 |
| 50 000 | hard | 20.2 ms | 126 ms | **5.46 ms** | 3.70x | 2e-16 |
| 50 000 | soft | 31.5 ms | 196 ms | **15.1 ms** | 2.09x | 9e-15 |
| 100 000 | hard | 38.2 ms | 174 ms | **12.0 ms** | 3.18x | 1e-16 |
| 100 000 | soft | 50.7 ms | 232 ms | **41.0 ms** | 1.24x | 2e-14 |
| 300 000 | hard | 123 ms | 449 ms | **41.3 ms** | 2.98x | 2e-16 |
| 300 000 | soft | 196 ms | 424 ms | **243 ms** | **0.81x** | 4e-14 |

Soft-histogram gradient (`value_and_grad` vs `soft_hist_vjp`):
1.35 / 2.50 / 1.27 / 0.88 / 0.72x, i.e. a win through N=5e4 and a
12-28% *loss* at N=1e5-3e5.

**This is the stringent baseline, and it does not flatter us:**

* **Hard counting is a clear GPU win**: 1.7x at N=1e3 rising to 3.0-3.7x
  from N=5e4 up. pyfcfc's hard kernel is cheap, so the GPU's advantage is
  compute headroom, not host amortization; the leaf-kernel work
  (`mic_component_fast`, diagonal start) is what moved the large-N rows from
  ~2.3x to ~3.0-3.7x.
* **Soft histogramming wins up to N=1e5 and loses only at the largest N**:
  1.34x at 1e3, 2.55x at 1e4, 2.09x at 5e4, 1.24x at 1e5, then 0.81x at 3e5,
  with the gradient still winning 1.27x at 5e4 and losing 12-28% from 1e5.
  pyfcfc's SIMD build vectorises the soft window and uses glibc `libmvec` for
  the vector exponential; jzradius' soft kernel evaluates the Gaussian per bin
  per pair with a shared-memory histogram, and that is the remaining bottleneck
  at large N. **The kernel optimizations listed in `m9-handoff.md` Task 4 (one
  `exp` per bin, warp-level reduction before the shared atomics, more than one
  rectangle per block) are still the next performance task for N >= 1e5.**
* **The earlier "2.4-3.8x" was against the scalar pyfcfc build** with 8
  threads, which was not the stringent comparison. That run is kept as
  `benchmarks/vs_pyfcfc_scalar8t.json` and
  `figures/bench_vs_pyfcfc_scalar8t.{png,pdf}` for contrast, but it must not be
  quoted as the headline. Building SIMD alone moved pyfcfc's N=1e5 soft time
  from 106 ms to ~40 ms (2.7x), which is the entire difference between "GPU
  wins 2.4x" and "GPU is at parity".
* **At N=1e3 both modes now win** (1.73x hard, 1.34x soft); ~1 ms of
  launch/staging is already below pyfcfc's sub-2 ms call. The plot starts at
  1e3 because that is where the GPU stops paying the fixed cost.
* **The eager public call is never competitive** (0.14-0.49 s, flat in N): it
  is dominated by Python dispatch, matching the 93-99% dispatch share in the
  Rev 4 component table. jzradius' speed claim is a *jitted* claim.
* **The comparison is value-valid, not just time-valid.** Every row has
  `count_max_rel_diff <= 4e-14` against `2 * ours == pyfcfc` (ordered vs
  unique). A timing plot without that column would be unfalsifiable.

## Head-to-head vs cucount (tree vs mesh, both on GPU)

![jzradius vs cucount](../figures/bench_vs_cucount.png)

cucount is the no-tree GPU pair counter (a cell mesh plus brute force within
cells). Both engines get the same uniform points in a periodic unit box, the
same 20 hard edges from 0 to `r_max`, and count each unordered pair once
(jzradius `unique`; cucount is called as two copies and `2 * jz == cucount`).
Every timing is the median of 5 jitted calls after warm-up; parity is exact
(`0.0` relative) at every row.

| N | jzradius jit | cucount jit | cucount / jz | count parity |
|---:|---:|---:|---:|---:|
| 1 000 | 1.01 ms | 1.11 ms | 1.10x | 0 |
| 10 000 | 1.90 ms | 1.14 ms | 0.60x | 0 |
| 50 000 | 6.36 ms | 3.02 ms | 0.47x | 0 |
| 100 000 | 13.82 ms | 5.59 ms | 0.40x | 0 |
| 300 000 | 53.59 ms | 38.17 ms | 0.71x | 0 |

`r_max = 0.05`, unit box, L40S, measured 2026-12-25 (M11.0 baseline rerun).
Artifacts:
`benchmarks/vs_cucount.json`, `figures/bench_vs_cucount.{png,pdf}`; script
`scripts/bench_vs_cucount.py`.

**At this small `r_max` cucount's mesh wins from N=1e4 up** (2.47x at 1e5).
That is expected: with `r_max/L = 0.05`, a cell holds only a few particles, so
the mesh does close to the minimum number of distance tests and pays no tree
build or traversal. The tree's advantage appears when the neighbour count
grows: at `r_max = 0.2` and N=1e4, jzradius is **6.29x faster** (2.42 ms vs
15.25 ms; `benchmarks/vs_cucount_rmax0.2.json`), because a mesh cell then holds
enough particles that its intra-cell brute force dominates.

Two caveats that bound the claim:

* The box is uniform. Clustered catalogues change both structures (mesh
  occupancy vs tree pruning), so this table is a regime map, not a global
  ranking.
* At `r_max = 0.2`, N >= 1e5 used to exhaust jzradius' interaction-list capacity
  under the default budget (`NaN` under `jit`, `WorkQueueOverflow` eagerly).
  M11.1's compact `(work_cap, 2)` rows made an explicit `max_work_items=1<<27`
  valid (283 ms vs cucount 125 ms, 0.44x; `benchmarks/vs_cucount_rmax0.2_m11_1_bits.json`)
  but still allocated ~0.54 GB.  M11.2 fused traversal removes that allocation:
  the same request under the default budget now runs in 98.2 ms vs cucount
  125.4 ms (1.28x), exact parity,
  `benchmarks/vs_cucount_rmax0.2_m11_2_fused.json`.  The remaining small-`r_max`
  mesh gap is M11.3.

## Real catalogue: AbacusSummit LRG, log and linear bins

![Real-catalogue 2pcf](../figures/real_catalog_2pcf.png)

The AbacusSummit base c000 ph000 LRG catalogue
(`abacus_HF_LRG_0p500_..._clustering.dat.fits`, real-space `X/Y/Z`,
7,178,983 objects, periodic 2000 Mpc/h box) through all three codes. Two
requests: 25 log bins from 0.5 to 40 Mpc/h, and the linear grid
`np.arange(0.01, 150, 1)` (149 bins). Medians of 3 calls after warm-up, measured
2026-12-25 for the M11.0 baseline rerun.

| binning | jzradius (jit) | cucount (mesh) | pyfcfc (AVX2, 32t) | fastest |
| --- | --- | --- | --- | --- |
| log 0.5–40 | **0.554 s** (leaf 128) | 2.491 s | 3.061 s | jzradius, 4.50x vs cucount |
| linear 0.01–149 | **6.675 s** (leaf 256) | 25.263 s | 11.693 s | jzradius, 3.79x vs cucount |

The soft path is a separate comparison (a soft count is not a pair count, so
the two are never mixed in one table). Both codes run the width-scaled
quadrature Gaussian, `sigma_b = 0.5 ds_b`, cucount with
`soft_norm="gaussian", soft_pad=0, soft_sigma=None`; pyfcfc implements only
the legacy softmax normalisation, so its soft counts are timed but not
compared. Loss for the adjoint is `sum(h^2)`; times are forward or
forward+backward medians of 3 calls after warm-up.

| soft case | jzradius fwd | cucount fwd | pyfcfc fwd | parity vs cucount | jzradius fwd+bwd | cucount fwd+bwd | grad. corr. |
| --- | --- | --- | --- | --- | --- | --- | --- |
| log 0.5–40, 25 bins | **2.957 s** | 4.979 s | 7.236 s | 6.5e-13 | **5.805 s** | 12.468 s | 1.0000 |
| linear 0.01–40, 40 bins | **3.978 s** | 4.037 s | 5.583 s | 1.2e-13 | **7.857 s** | 11.033 s | 1.0000 |

The soft linear grid stops at 40 Mpc/h: the pair count in a 1 Mpc/h binning
grows as `r_max^3`, and at 149 Mpc/h one forward call costs 82 s in jzradius,
164 s in cucount and 139 s in pyfcfc (cucount's vjp 329 s), which is not a
useful use of a shared GPU. The 40 Mpc/h soft case is the same radial range as
the log grid, and the linear hard table above keeps its 149 Mpc/h reach.

The gaussian kernel is windowed: taps below `1e-13` (cucount's
`soft_cutoff`) are dropped by expanding outwards from the peak bin, so a soft
call costs a handful of exponentials per pair instead of one per bin. Before
the window the 149-bin soft forward took 2.044 s at N=2e5; after it, 0.212 s,
i.e. 2.2x the hard pass instead of 22x.

The leaf sizes are the measured optima of the sweep below, not the old
defaults: leaf 64 is 0.522 s on the log grid and the linear grid is 5.80 s at
leaf 128 vs 5.60 s at leaf 256. Before the leaf-kernel, single-image and
backward fixes the same requests took 1.085 s and 16.16 s -- pyfcfc, not
jzradius, was then the fastest code on the linear grid.

Counts agree exactly (`2 * jzradius == ordered`: max rel. diff `0` vs cucount,
`1.5e-16` vs pyfcfc), so the three curves in the figure lie on top of one
another. `xi = DD/RR - 1` uses the analytic periodic RR with unit weights.
Timings are forward passes only; the point transfer is outside the timed
region. Cucount uses its default CUDA mesh (153^3 at 40 Mpc/h, 80^3 at 149
Mpc/h); jzradius uses leaf 128 with a 1<<26 work cap for the log grid, and leaf
256 with a 1<<27 work cap for the linear grid. Both jzradius rows are jitted and
float64. pyfcfc runs with AVX2 and LTO on 32 cores (the same allocation the
jzradius job was given); on 16 cores it measures 19.5 s on the linear grid, so
the core count is part of the comparison.

The leaf-128 setting needed a ceiling fix: a dense walk holds more simultaneous
node pairs than it emits leaf rows, and `_caps` clamped the frontier to 1<<22
while the traversal handler allowed 1<<24. At leaf 128 / s_max = 149 Mpc/h the
walk needs ~14M frontier pairs, so the *public* jitted call returned NaN (the
stage probe passed `frontier_cap=0` and inherited the device heuristic, which is
why it measured 7.76 s happily). A dense `max_work_items` (>= 1<<27) now raises
the frontier alongside the interaction list, and the eager grow-and-retry path
grows to the same ceiling. The handler's own clamp is now `kFrontierMax = 1 << 26`
(~1.6 GB of frontier buffers, opened only for an explicit dense request), which
made leaf 64 valid on the linear grid as well.

The tree wins both requests against the no-tree mesh: 4.50x at 40 Mpc/h and
3.79x at 149 Mpc/h, and it is also 1.75x faster than pyfcfc's SIMD CPU kernel
at the largest reach (6.675 s vs 11.693 s). The M11.2 fused traversal matches
the legacy linear time in a same-process A/B (6.692 s vs 6.692 s, bit-identical
counts) without materialising the work list. At that radius the device interaction
list is far above the
static node-count estimate a trace would size it from, so the linear request
passes an explicit `max_work_items` of 1<<27: a dense cap is read as the
caller's requested capacity and the list is allocated once, which lets the
jitted path replace grow-and-retry.

### Why the leaf kernel was losing to a CPU kernel, and what fixed it

`scripts/probe_real_stages.py` splits the same request into stages on 7.18M
objects (`benchmarks/real_stages*.json`):

| quantity | value |
| --- | --- |
| leaf pairs emitted (leaf 256) | 6.15M |
| candidate pairs (leaf-rectangle area) | 185.9G |
| accepted unique pairs | 44.81G (24% of candidates) |
| traversal | 0.05 s |
| leaf kernel, before | 16.11 s = 0.359 ns/accepted pair |
| leaf kernel, after | 8.64 s = 0.193 ns/accepted pair |

Three measurements identified the cost, and two of them ruled out the obvious
suspects:

* **The bin search is free.** 149 bins (16.11 s), 10 bins (16.93 s) and 1 bin
  (18.73 s) are the same speed or *slower* with fewer bins: the time is in the
  distance, not in `hard_bin`. The single-bin case is slower because every
  accepted pair then hits one shared-memory double with `atomicAdd`.
* **float32 inputs are not faster.** 19.53 s vs 16.11 s for float64: the kernel
  widens positions, weights and the histogram to `double` on load, so the
  arithmetic is FP64 whatever the caller's dtype. An Ada card runs FP64 at 1/64
  of FP32, which is why a 32-core AVX2 CPU kernel can look competitive.
* **The divisions were the cost.** The minimum image was
  `d - L * round(d / L)`: three FP64 divisions per pair, ~10^11 of them.
  `mic_component_fast` replaces the quotient with `rint(d * (1/L))` and the
  remainder with an FMA, which is exact for `|d| <= L` (Sterbenz), so the counts
  are bit-identical. The CUDA kernel also started each source leaf at index 0
  and skipped `j <= i` per pair, walking the lower half of every self-leaf
  rectangle; it now starts past the diagonal, as the CPU mirror always did.

Together: 1.86x on the linear grid, 1.88x on the log grid, counts unchanged
(`2 * jzradius == ordered` still exactly `0` against cucount and `1.5e-16`
against pyfcfc).

What is left, in measured order of size:

* **Pruning depth is set by the leaf size, and the leaf size was set by the
  frontier** (resolved: the ceiling is now `kFrontierMax = 1 << 26` behind an
  explicit dense request). Current sweep through the public jitted API —
  `scripts/probe_leaf_size.py`, counts checked bit-identical to the published
  DD arrays, medians of 3:

  | leaf | log 0.5–40 | linear 0.01–149 |
  | --- | ---: | ---: |
  | 32 | NaN (frontier) | NaN |
  | 64 | 0.522 s | 7.37 s |
  | 128 | **0.460 s** | 5.80 s |
  | 256 | 0.470 s | **5.60 s** |

  Leaf 64 is now *valid* on the linear grid (exact counts) where it used to
  truncate at `1 << 24`; leaf 32 still overflows. The single-image kernel
  changed the optimum: leaf 256 regressed from 8.76 s to ~5.60 s because the
  per-rectangle shift now pays off on wide rectangles, and the log grid prefers
  leaf 128 over 64. Leaf 32 loses for the reason above (the image machinery
  cannot amortize over 1024 pairs) plus its frontier demand.

  The earlier leaf-256 profile, kept for the kernel cost comparison:

  | leaf | cells (Mpc/h) | leaf pairs | candidates | tested/accepted | kernel |
  | --- | --- | --- | --- | --- | --- |
  | 32 | 26 | 1.00M (truncated) | 0.41G | -- | invalid |
  | 64 | 33 | 1.68M (truncated) | 2.91G | -- | invalid |
  | 128 | 42 | 18.98M | 140.5G | 1.57x | **7.76 s** (now 5.80 s) |
  | 256 | 66 | 6.15M | 185.9G | 2.07x | 8.64 s (now 5.60 s) |
  | 512 | 105 | 2.04M | 257.8G | 2.87x | 10.45 s |

  `tested/accepted` counts the upper triangle only, and the accepted 44.81G
  pairs are the answer itself: every one of them has to be binned, so 1.0 is
  the floor. Against the 25.76 trillion unique pairs of the catalogue, the
  traversal already discards 99.8% of them -- this is not brute force, it is a
  1.6x boundary overhead. The overhead is the shell fuzziness of a box-vs-sphere
  test: a node pair whose bounding boxes straddle `s_max` must descend, and a
  leaf pair that straddles contributes its whole rectangle. Halving the leaf
  halves the fuzz but squares the frontier pressure; the ceiling is now
  `kFrontierMax = 1 << 26` for dense requests (~1.6 GB of frontier buffers, so
  deliberately opt-in), which is what made leaf 64 valid.

* **Shared-atomic contention** (the 1-bin probe: +39% over 149 bins). A
  per-warp or per-block-slice histogram in shared memory, reduced once at the
  end, is the analogue of FCFC's thread-private histograms -- FCFC uses no
  atomics at all.
* **FP64 arithmetic** (the whole kernel). A true float32 path -- keep `dx, dy,
  dz` and `r2` in float32 after centring, which bounds the absolute error at
  ~1e-4 Mpc/h against 1 Mpc/h bins -- would move the distance math to the 64x
  wider FP32 pipe. This needs a dtype-dependent kernel, not just float32
  storage.
* **Per-pair wrapping** (done, see "Single-image rectangles" above). FCFC
  computes the periodic shift *once per node pair* (`shift[3]`, saved by the
  pruning test); the kernels now do the same for any leaf rectangle that fits
  one image and fall back to per-pair wrapping otherwise.
* **The backward kernel** still uses the division form and the full-rectangle
  loop; the same two changes should give a similar ~1.8x there.

### Single-image rectangles and the division-free backward (done)

Both kernels now exploit the fact that a leaf rectangle usually lies inside one
periodic image on all three axes (design and exactness argument in
`docs/algorithm.md` §5, "Single-image rectangles"):

* `block_minmax6` + `leaf_image` decide once per block whether the rectangle
  fits one image; if it does, the shift is folded into the staged source leaf
  and the inner loop is plain subtractions, with `m*L` rounded once so the
  arithmetic is bit-identical to the per-pair form. Rectangles that fail keep
  the old path. The choice is made by instantiating the loop twice, so there is
  no per-pair branch.
* The `kImageGatePairs = 2048` threshold skips the machinery for small
  rectangles: ungated, leaf 32 (1024 pairs/block) lost ~20% on the uniform-box
  micro benchmarks, while leaf 64/128 win.
* The backward kernel got the same treatment plus the division-free MIC, so
  forward and backward now share the same distance code.

Measured (7.18M LRG, medians of 3). The "before" column is the leaf-kernel
state at the old benchmark settings (leaf 64 log, leaf 128 linear); the "after"
column is at the now-published optima (leaf 128 log, leaf 256 linear):

| quantity | before | after |
| --- | ---: | ---: |
| log grid forward | 0.578 s (leaf 64) | **0.459 s** (leaf 128) |
| linear grid forward | 7.912 s (leaf 128) | **5.597 s** (leaf 256) |
| linear grid backward (grad) | 17.34 s | **9.04 s** |

Counts are unchanged (still exactly `0` vs cucount, `1.5e-16` vs pyfcfc). The
`accept` fraction is the real headroom left: at leaf 128 only 31.9% of the
140.47G candidate pairs are in range, so the remaining lever is pruning
candidates, not making each one cheaper.

Two rejected experiments, recorded so they are not re-tried:

* **float32 pre-rejection filter.** Rejecting `r2 > (r_max + 2*sqrt(3)*eps*bmax)^2`
  in float before the FP64 arithmetic (a sound test: it cannot drop an accepted
  pair) bought 1% on the linear grid and *lost* 13% on the log grid -- the loop
  is latency-bound, so an extra staging pass and shared traffic cost more than
  the skipped FP64 work. A float32 win has to move the accepted arithmetic, not
  just the rejection test.
* **Per-warp/per-block histogram slices.** See the shared-atomic note above: the
  1-bin probe (one atomic instead of 149 bins' worth of spread) is only ~35%
  slower than the real case, so the contention is not large enough to pay for a
  reduction pass yet.

Artifacts: `benchmarks/real_catalog_2pcf.json`,
`figures/real_catalog_2pcf.{png,pdf}`; script
`scripts/bench_real_catalog_2pcf.py`; stage profile
`scripts/probe_real_stages.py` with `benchmarks/real_stages*.json`; leaf sweep
`scripts/probe_leaf_size.py`; the optimisation campaign's variants and counts
digests in `benchmarks/leaf_kernel_experiments.json`.

## Adjoint: forward+backward on the real catalogue

A hard pair count is piecewise constant in the pair separation, so its coordinate
gradient is identically zero; an adjoint benchmark therefore has to use soft
weights. `bench_real_catalog_2pcf.py` records hard and soft as **separate cases**
(`--mode hard|soft|both`, default `both`, with `--adjoint`/`--no-adjoint` for the
soft ones) and times `jax.value_and_grad` for jzradius against cucount's
`count2_soft` analytic vjp, with the gradient agreement as a diagnostic.

One caveat decides where the soft case runs: the three codes do not define the
soft weight the same way for unequal bins, so on the log grid there is nothing
to compare (D026 in `docs/discrepancies.md`). The soft/adjoint case is therefore
restricted to the uniform grid, where the estimators coincide to `1.6e-3` in the
counts.

Smoke run, N=2e5, 149 bins of 1 Mpc/h, L40S, median of 2 after warm-up (not the
headline 7.18M numbers):

| case | jzradius | cucount | ratio |
|---|---|---|---|
| hard forward | 0.094 s | 0.061 s | 1.55x |
| soft forward | 2.162 s | 0.125 s | 17x |
| soft forward+backward | 4.225 s | 0.318 s | 13x |

The soft kernel is 20x the hard one for jzradius because every pair evaluates 149
exponentials (one per bin) instead of resolving a single bin index. The adjoint
itself costs about one extra forward (2.16 s -> 4.23 s), which is the same
one-pass-per-direction ratio cucount reports (0.125 s -> 0.318 s). Gradient
agreement is recorded but not gated: both adjoints match their own central
finite differences at this size (D026), while the fields correlate at 0.05
because the remaining count difference sits at the range edges where the
gradient is largest.

## Multi-device scaling: sharded cross and self correlations

![Multi-device scaling](../figures/multidevice_scaling.png)

The same 7,178,983-object LRG catalogue, counted with 1, 2 and 3 L40S GPUs
through `sharding_mesh=`: 20 log bins from 0.5 to 40 Mpc/h, leaf 128, dense
`max_work_items = 1 << 27`, median of 3 jitted calls after warm-up. `cross` is
data x an independent same-size random catalogue (query sharded, source
replicated); `self` is the catalogue against itself (the Phase 2 suffix walk).
For reference, the same request through the ordinary single-device entry point
is 1.053 s (cross) and 0.695 s (self).

| devices | cross | speedup / efficiency | self | speedup / efficiency |
|---:|---:|---:|---:|---:|
| 1 | 1.052 s | 1.00x / 100% | 0.782 s | 1.00x / 100% |
| 2 | 0.715 s | 1.47x / 74% | 0.597 s | 1.31x / 66% |
| 3 | 0.626 s | 1.68x / 56% | 0.583 s | 1.34x / 45% |

Counts are **bit-identical at every device count** — `max |dCount| / Count` is
exactly `0` against `D=1` for all 20 bins (1,727,017,652 ordered cross pairs;
960,277,557 unique self pairs). This is the correctness claim: sharding changes
the schedule, never the answer.

Two performance facts fall out of the measurements, and both were bugs first:

* The sharded self correlation first came out at `unique x (1 + 1/D)`. The
  kernel's unordered-pair rule needs the **source's** permutation, but the FFI
  only carried the query's: for `D=1` the two coincide and the result looked
  right, while for `D>1` `orig[j]` indexed a too-short query array. A second
  `orig_s` operand now runs through the CUDA kernels, the CPU mirror, `ffi.py`
  and `_hist_core_fwd/bwd` (`orig_s=perm_s`; existing callers default it to
  `orig`).
* The suffix walk then ran 6x *slower* at `D=2-3` (6.23 s / 8.13 s). The
  padding that makes every device's source window a fixed `N_pad` long was
  built from identical column-mean points; millions of coincident particles
  form a degenerate tree and the walk explodes. Padding with a **zero-weight
  wrap copy of the catalogue head** (real positions) keeps bit-identical
  counts and puts `D=2/3` at 0.60 s / 0.58 s.

**The cross walk scales honestly**: 1.68x on 3 GPUs at 56% efficiency, with
D=2 at 74%. (Re-measured after the single-image kernel: the earlier run gave
1.85x/62% at 1.61 s, so absolute times improved ~35% while the efficiency fell
slightly -- the fixed overheads are now a larger share of a smaller total.) The
self walk is correct but load-imbalanced: the suffix
scheme gives device `k` the query shard `[kL,(k+1)L)`, so device 0 counts pairs
against the whole catalogue while the last device only sees its own shard
(device `k`'s share is proportional to `D-k`). That caps the D=3 speedup at
roughly 1.4x (1.34x measured); the fix is the
usual triangular-tile assignment (`D(D+1)/2` equal tiles spread over `D`
devices), which is future work, not a correctness issue. `D=1` sharded self is
also 1.12x the plain call because the suffix tree is a second tree over the
same particles.

Artifacts: `benchmarks/multidevice_scaling.json`,
`benchmarks/multidevice_scaling_self.json`,
`figures/multidevice_scaling.{png,pdf}`; script
`scripts/bench_multidevice.py` (needs `JAX_ENABLE_X64=1` for hard counts above
2^24, which the script sets itself). Design notes: `docs/multidevice-plan.md`.

## Anisotropic multipoles (M4)

Random uniform catalogue, `n=200,000`, `box=2000`, `r_max=200` (12 linear
bins), `ells=(0,2,4)`, `los='z'`, weights `U(0.5,1.5)`, float64.  One forward
call produces all three poles; timings are the median of 3 after warm-up, so
they are not directly comparable to the single-pole row counts above.

| mode | code | ell=0 | ell=2 | ell=4 | seconds |
|---|---|---|---|---|---|
| hard | jzradius | 2.9e-14 | 3.1e-12 | 2.4e-12 | 0.095 |
| hard | cucount | — | — | — | 0.172 |
| gaussian | jzradius | 1.1e-13 | 1.7e-12 | 1.5e-13 | 0.717 |
| gaussian | cucount | — | — | — | 0.901 |

The jzradius columns are the maximum relative difference from cucount
(`count2` / `count2_soft(soft_norm='gaussian', soft_pad=0.0)`); the agreement
is at float64 round-off for every pole and line of sight.

pyfcfc reproduces the hard monopole exactly (its `pairs` x `normalization` is
the ordered pair count) and the even higher poles to the finite-`|mu|`
quadrature.  On the signal-free uniform catalogue above that column is not
informative — the true multipoles are zero, so the residual is dominated by
the within-cell scatter of `mu`.  With `--clustered` (`n=20,000`, 20 Gaussian
clusters, `sigma=6`, `r_max=100`, `--nmu 200`, FCFC's usable cap) the same
comparison gives `ell=0: 5e-14`, `ell=2: 5.9e-4`, `ell=4: 7.5e-3`; the
residual is the `|mu|` quadrature, not a kernel disagreement, and FCFC returns
empty counts above ~200 mu bins.  pyfcfc has no oracle for the width-scaled
Gaussian (`mode='gaussian'`) because its soft kernel is softmax-normalised.

Reproduce (from the project root, on a GPU node):

```bash
export CUCOUNT_ROOT=/home/dforero/coder/cucount_dev
export PYFCFC=/home/dforero/coder/jzradius_dev/.pyfcfc_simd_lto
export PYTHONPATH=$PWD
srun -p gpu --gpus=l40s:1 -w gn01 -n1 -c8 -t 0:20:00 --mem=32G \
  ../.venv/bin/python scripts/compare_anisotropic_oracles.py \
    --n 200000 --rmax 200 --ells 0,2,4 --mode hard --time
```

## Angular counts: hard theta (M5)

Unit-sphere catalogue, `n=100,000`, 12 linear theta bins in `[1, 20]` degrees,
weights `U(0.5,1.5)`, float64, `pair_convention="unique"` doubled to ordered
pairs. The oracle is `pyfcfc.utils.compute_wtheta` (RA/Dec input, chord
reduction `s = 2 sin(theta/2)`), whose raw `pairs['AA'] x normalization` are the
ordered counts:

| quantity | value |
|---|---|
| max relative count difference vs pyfcfc | **9.3e-14** (worst bin 8) |
| jzradius forward (12 bins) | **0.029 s** |
| pyfcfc `compute_wtheta` | 1.92 s |

Hard theta reuses the s-axis kernel through the chord map, so the timings are
in the same regime as hard s counts; pyfcfc's column includes its RA/Dec →
Cartesian conversion and its own binning table. There is no cucount theta
oracle in its JAX frontend. Soft theta is M7 and not served yet.

```bash
export PYFCFC=/home/dforero/coder/jzradius_dev/.pyfcfc_simd_lto
export PYTHONPATH=$PWD
srun -p gpu --gpus=l40s:1 -w gn01 -n1 -c8 -t 0:20:00 --mem=32G \
  ../.venv/bin/python scripts/compare_anisotropic_oracles.py \
    --binning theta --n 100000 --time
```

## Cartesian projections: hard (rp, pi) (M6)

Cubic box, `n=100,000`, 10 linear `rp` bins in `[1, 40]`, 20 signed `pi` bins
in `[-60, 60]`, unit weights, float64, `pair_convention="unique"` doubled to
ordered pairs.  The oracle is `cucount.jax.count2` with
`BinAttrs(rp=(edges, los), pi=(edges, los))`:

| line of sight | max relative count difference vs cucount | jzradius | cucount |
|---|---|---|---|
| `z` (global) | **3.9e-15** | **0.0119 s** | 0.0108 s |
| `midpoint` (local) | **3.7e-15** | **0.0149 s** | 0.0135 s |

Local lines of sight disable the folded-image fast path (cucount's convention
normalises the *stored* positions), which is why `midpoint` costs ~25% more.

```bash
export CUCOUNT_ROOT=/home/dforero/coder/cucount_dev
export PYTHONPATH=$PWD
srun -p gpu --gpus=l40s:1 -w gn01 -n1 -c8 -t 0:20:00 --mem=32G \
  ../.venv/bin/python scripts/compare_anisotropic_oracles.py \
    --binning rp_pi --n 100000 --nbins 10 --rmin 1 --rmax 40 --pi-rmax 60 \
    --los z --time
```

`jzradius.projected` turns those counts into the standard projected
correlation: `landy_szalay` (raw counts plus pair normalisations) and
`projected_wp(xi, pi_edges)` = `2 * sum_i xi * dpi_i`.
`examples/projected_correlation.py` runs the whole chain on a toy clustered
catalogue.

## Soft angular and projected kernels (M7)

Unit-sphere catalogue (`n=100,000` random unit vectors, 12 theta bins in
`[1, 20]` deg, local LOS irrelevant) and cubic box (`n=100,000`, 10 `rp` bins
in `[1, 40]`, 20 signed `pi` bins in `[-60, 60]`, `los="z"`), unit weights,
float64, `pair_convention="unique"`, soft width `temperature=2.0` Mpc for
`rp`/`pi`, default Gaussian `soft_alpha=0.5`:

| kernel | forward | adjoint |
|---|---|---|
| theta, hard | 0.0357 s | — |
| theta, gaussian | 0.2677 s | 0.2384 s |
| theta, softmax | 0.4000 s | 0.2659 s |
| `(rp, pi)`, hard | 0.0126 s | — |
| `(rp, pi)`, gaussian, both axes | 0.0329 s | 0.0423 s |
| `(rp, pi)`, gaussian, `soft_axes="rp"` | 0.0217 s | — |
| `(rp, pi)`, softmax, both axes | 0.1161 s | 0.1111 s |

There is no oracle for the soft anisotropic kernels: cucount's anisotropic
frontend is hard-only (its soft `s` kernel is isotropic) and pyfcfc's soft
kernel is softmax-normalised with a different temperature convention.  They
are validated instead against an independent ordered-pair NumPy reference
(Gaussian taps `w >= 1e-13`, softmax normalised per soft axis) and central
finite differences of the position gradients (`tests/test_soft_anisotropic.py`).
The traversal window is the chord radius for theta and
`hypot(rp_max, |pi|_max)` for projections; softmax per-axis denormalisation and
the Gaussian products are separable across axes, so `soft_axes="rp"` costs
less than both axes.

## Anisotropic sweep: one run, one artifact (M1-M7)

The tables above are individual measurements.  The whole anisotropic family
(multipoles, `theta`, `(rp, pi)`; hard, Gaussian and softmax) sweeps in one
process with forward and adjoint timings, hard-case parity against cucount and
the ratio of every case to the hard monopole:

```bash
python scripts/bench_anisotropic.py \
    --n 100000 1000000 7178983 \
    --catalog $JZRADIUS_CATALOG \
    --out benchmarks/anisotropic.json --fig figures/anisotropic
```

`--families multipoles theta rp_pi` selects a subset, `--dtype float32`
switches precision (parity is only computed in float64, which is what cucount's
hard kernels require), `--no-adjoint` skips the backward pass, and
`--plot-only` re-renders the figure from an existing JSON.  The JSON records
`forward_s`/`adjoint_s` medians per case, `adjoint_over_forward`,
`over_hard_monopole` (the §7 target ratio) and `oracle_max_rel`.  The engine
column is recorded too, so a run on a different GPU is self-describing.

For a head-to-head against both external oracles (cucount and pyfcfc) on the
real catalogue, including pyfcfc's CPU time, use the oracle harness:

```bash
PYFCFC=$PWD/../.pyfcfc_simd_lto OMP_NUM_THREADS=32 CUCOUNT_ROOT=$CUCOUNT_ROOT \
python scripts/compare_anisotropic_oracles.py --binning s --time \
    --catalog $JZRADIUS_CATALOG --n 0 --nbins 12 --ells 0,2,4
```

`--n 0` keeps every row of the FITS file (`--n N` subsamples with a fixed
seed), the catalogue is wrapped into `[0, --box)` and its weight column used
when present.  The table reports per-ell parity against cucount and pyfcfc
(even ells only for pyfcfc, whose `|mu|` grid is folded) and the median times
with `cc/jz` and `pfc/jz` speed-up columns.  The default `--rmax` is
`0.10 * box` (200 Mpc/h for the AbacusSummit 2000 Mpc/h box).

## Targets from the plan (§21)

- 10^6 particles forward: seconds, not minutes.
- backward: no more than ~3x forward.
- Correctness outranks speed at every gate.

## How to reproduce the GPU numbers

```bash
module load cuda/12.3
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# component breakdown (jzradius only)
srun -p gpu --gpus=l40s:1 -w gn01 -n1 -c8 -t 2:59:00 --mem=32G \
  scratch/run_gpu.sh $PWD/jzradius script scripts/bench_components.py \
    --n 10000 50000 100000 --repeats 5 --out $PWD/jzradius/benchmarks/components.json

# head-to-head vs pyfcfc (both libraries in one process).
# Build the SIMD pyfcfc once, into a prefix the runner can see:
(cd ../.thirdparty/pyfcfc && PYFCFC_WITH_SIMD=1 \
   /home/dforero/coder/jzradius_dev/.venv/bin/python -m pip install \
   --no-build-isolation --no-deps --target /home/dforero/coder/jzradius_dev/.pyfcfc_simd .)
export PYFCFC=/home/dforero/coder/jzradius_dev/.pyfcfc_simd_lto
export OMP_NUM_THREADS=32          # one per physical core; 64 logical is slower
srun -p gpu --gpus=l40s:1 -w gn01 -n1 -c64 -t 2:59:00 --mem=32G \
  scratch/run_gpu.sh $PWD/jzradius script scripts/bench_vs_pyfcfc.py \
    --n 1000 10000 50000 100000 300000 --repeats 5 \
    --out $PWD/jzradius/benchmarks/vs_pyfcfc.json \
    --fig $PWD/jzradius/figures/bench_vs_pyfcfc
```

The cucount comparison uses the sibling build at
`/home/dforero/coder/cucount_dev` (configure/build per its `COMPILE_GUIDE.md`;
the existing build tree is already pinned to `80/86/89/90`). The script
bootstraps `cucount_dev/.devlib` itself, so only the CUDA runner is needed:

```bash
srun -p gpu --gpus=l40s:1 -w gn01 -n1 -c8 -t 0:30:00 --mem=32G \
  scratch/run_gpu.sh $PWD/jzradius script scripts/bench_vs_cucount.py \
    --out $PWD/jzradius/benchmarks/vs_cucount.json \
    --fig $PWD/jzradius/figures/bench_vs_cucount
# larger reach, where the tree wins at low N:
srun -p gpu --gpus=l40s:1 -w gn01 -n1 -c8 -t 0:15:00 --mem=32G \
  scratch/run_gpu.sh $PWD/jzradius script scripts/bench_vs_cucount.py \
    --n 10000 --r-max 0.2 \
    --out $PWD/jzradius/benchmarks/vs_cucount_rmax0.2.json \
    --fig $PWD/jzradius/figures/bench_vs_cucount_rmax0.2
```

Real catalogue (all three codes in one process; pyfcfc needs the CPU
allocation for its 32 OpenMP threads):

```bash
export PYFCFC=/home/dforero/coder/jzradius_dev/.pyfcfc_simd_lto
export OMP_NUM_THREADS=32
srun -p gpu --gpus=l40s:1 -w gn01 -n1 -c32 -t 0:50:00 --mem=64G \
  scratch/run_gpu.sh $PWD/jzradius script scripts/bench_real_catalog_2pcf.py \
    --out $PWD/jzradius/benchmarks/real_catalog_2pcf.json \
    --fig $PWD/jzradius/figures/real_catalog_2pcf
# replot only:
JAX_PLATFORMS=cpu PYTHONPATH=$PWD/jzradius:$PYFCFC \
  .venv/bin/python $PWD/jzradius/scripts/bench_real_catalog_2pcf.py --plot-only
```

Multi-device scaling (needs 3 GPUs on one node; `JZRADIUS_ROOT` is required by
the script, the runner does not export it):

```bash
for corr in cross self; do
  JZRADIUS_ROOT=$PWD/jzradius srun -p gpu --gpus=l40s:3 -w gn01 -n1 -c32 \
    -t 1:00:00 --mem=64G scratch/run_gpu.sh $PWD/jzradius script \
    scripts/bench_multidevice.py --corr $corr --devices 1 2 3 \
      --max-work-items 134217728 --repeats 3 \
      --out $PWD/jzradius/benchmarks/multidevice_scaling${corr/cross/}.json \
      --fig /tmp/opencode/md_$corr
done
# combine both JSONs into the published two-panel figure:
JAX_PLATFORMS=cpu JZRADIUS_ROOT=$PWD/jzradius PYTHONPATH=$PWD/jzradius \
  .venv/bin/python $PWD/jzradius/scripts/bench_multidevice.py --plot-only \
    --plot $PWD/jzradius/benchmarks/multidevice_scaling.json \
           $PWD/jzradius/benchmarks/multidevice_scaling_self.json \
    --fig $PWD/jzradius/figures/multidevice_scaling
```

Record: GPU model and driver, `nvidia-smi` output, N, `r_max/L`, mean
neighbours, leaf size, forward seconds, backward seconds, peak memory, and the
work-item count (`TraversalStats.max_queue_size` / `n_leaf_pairs`). For the
pyfcfc comparison also record the thread count and `pyfcfc.boxes.simd_info()`.
Scale tier (N >= 10^6) requires explicit approval per PLAN §2.5.
