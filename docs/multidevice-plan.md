# Multi-device pair counting: sharding plan

Status: **Phases 0, 1 and 2 implemented and validated** on 3x NVIDIA L40S
(`tests/test_multidevice.py`, 19/19 green). A 1-device mesh reproduces the
plain call exactly (including uneven `N = 1001/500` and `999/517`, which
exercise padding); a 3-device mesh reproduces the single-device result for
hard and softmax with unit and random weights (max relative difference
`4.5e-16`, ulp-level from the reordered per-shard sums); the total-pair
invariant is bit-equal. Sharded **self**-correlations use the suffix scheme in
§3.1 and are exact for `D = 1..3` (the `D = 1` regression is bit-identical, and
unit-weight hard counts match at `D = 2, 3`). The blocker-B1 risk -- sizing the
replicated source's level schedule from `num_total = ns * ndev` -- is
empirically benign for correctness at D=3. Phases 3-6 remain planned-only:
gradients through the mesh, `exchange=True` and the CPU backend all raise with a
pointer to this document rather than mis-counting. Written 2026-12-08 after the
real-catalogue benchmark, because the leaf-size sweep found the frontier
ceiling (`docs/benchmarks.md`) and sharding relieves it: per-device frontier and
interaction-list pressure scale with the *shard*, so the leaf 64 that aborts on
one device becomes reachable on four.

Reference implementation studied: cucount's JAX frontend
(`cucount/jax/__init__.py:132-142, 247-260, 420-427`, `cucount/jax/soft.py:450-539`).
The goal is the same user-facing behaviour with jzradius' own architecture.

## 1. Goal and non-goals

Goal: one `radius_softmax_histogram` call whose work is split across the devices
of a JAX mesh, with counts and gradients identical to a single-device call, on
one node, one process, 2-4 GPUs.

Non-goals for the first phases: multi-node (`jax.distributed`), catalogues too
large to replicate, and CPU-mesh sharding. Each gets a phase below, none is
required for the 7.18M-object case (172 MB of float64 positions per device).

## 2. What is already shard-safe

Measured from the code, not assumed:

| component | status | evidence |
| --- | --- | --- |
| forward/backward/traverse handlers | device-correct | every impl takes `ffi::PlatformStream<cudaStream_t>` and launches/mallocs on that stream (`src/cuda/jzradius_cuda.cu:438,544,602,760`; `cudaMallocAsync(..., stream)` in `jzradius_traverse.cu:463`) |
| global mutable FFI state | **none** | no `set_*_attrs`, no static buffers; all configuration arrives as operands + attrs per call. (cucount has the opposite: process-global `mattrs2/battrs2/index_value2` staged before each call, `cuda/src/ffi_bind.cu:33-64`.) |
| host synchronisation in the traversal | **none** | no `cudaMemcpyAsync`/`cudaStreamSynchronize` anywhere in `jzradius_traverse.cu`; the dead `pinned_counters()` helper (`:505`) is never called |
| `zsort` | per-shard clean | one FFI call on the local length, no collectives, and it already fixes VMA with `pcast_like` (`jztree/tree.py:88-92`) |
| `build_tree_hierarchy` | per-shard clean *given* `num_total` | device ops + FFI only; the only `psum` is on the regularization path, which jzradius does not enable (`tree.py:63-64`, `regularization=None`) |
| capacities | shard-local automatically | `_caps` reads `n_nodes` from the plane buffer shapes (`histogram.py:570-593`), so under a mesh they become per-shard sizes |
| error channel | shard-safe by construction | overflow/invalid-edges become `NaN` in the histogram (`histogram.py:21,149`), and `NaN` survives `psum` -- one bad shard poisons the reduced result, which is the desired behaviour |

## 3. The four real blockers

**B1 -- `build_tree_hierarchy` inside `shard_map` demands a static global count.**
`tree.py:812` calls `get_num_total(partz, default_to_length=not in_shard_map_context())`,
and `data.py:92-99` raises `ValueError("Need num_total attribute ...")` for a bare
`jax.Array`. jzradius passes exactly that (`histogram.py:73,82-90`).
Fix: pass `jztree.data.Pos(pos=posz, num_total=N_global)` -- `num_total` is a
`static_field`, and `np_per_dev = npart_tot // ndev` then sizes the node
allocation per shard (`tree.py:813-818`), which is the correct behaviour.
Caveat found in the same file: `verify_ilist` asserts `num_total == len(pos)`
("So far this function cannot handle padded particles", `data.py:119`), so the
padding of B2 and the `num_total` must be reconciled -- either jztree relaxes the
assert or we pass `num_total` as the *padded* length and mask padded rows by
weight.

**B2 -- uneven shards need padding that cannot create pairs.**
`shard_map` requires an even split along the axis. cucount pads positions with
the column **mean** and value columns with **0** (`jax/__init__.py:156-189,259-260`);
zero weight is what makes the filler harmless. jzradius cannot copy this
blindly: `_hist_core` *folds absent weights into ones* and skips the weight
arrays entirely (`has_wq`/`has_ws`/`fold_ws_into_wq`, `histogram.py:466-483`), so
an unweighted call has no zero channel to hide behind. When padding is needed the
sharded path must materialise `wq`/`ws` with zeros in the pad rows and disable
the folding. Pad positions must additionally be *valid* coordinates (mean, not
NaN): a NaN position yields NaN distances and `0 * NaN = NaN`, poisoning the bin.

**B3 -- `unique` self-pairs are defined in global input-index space.**
The kernel orients unordered pairs by *input* index (`orig_i > orig_j`,
`src/cuda/jzradius_cuda.cu:180-188`, PLAN.md D010) and `orig` is the shard-local
`idz`. Two consequences:

* the offset must be added: `orig_global = idz_local + axis_index('x') * shard_n`
  (static inside the mesh; `axis_index` is legal in `shard_map`), and
* with the query sharded and the source replicated, a self-correlation is no
  longer a one-tree walk -- it is a **cross** walk between the shard tree and the
  full tree, so the masking rule must be `orig_q[i] < orig_s[j]` rather than the
  current `j <= i` on a single index space. `ffi.traverse_cross` already exposes
  `unique_pairs` (`jzradius/ffi.py:397-414`), but the device kernels only apply
  it when `self_query` is set, so `unique_pairs` and `self_query` must be
  decoupled in the traversal and in `forward_kernel_bins`/`backward_kernel`.

With that rule the pair set is exactly right: for `{i,j}` with `gi < gj`, device
`shard(gi)` sees `(query=i, source=j)` and passes the test, device `shard(gj)`
sees `(query=j, source=i)` and rejects it. Every unordered pair is counted once,
across shards or within one.

### 3.1 Phase 2 implementation: suffix walk and the `orig_s` operand

Sharding the *query* and replicating the source turns a self-correlation into a
cross walk, so the unordered rule must compare **global input indices**.  Two
design choices make it cheap and exact:

* **Suffix source.** Device `k` queries its shard `[kL, (k+1)L)` against the
  fixed-length slice `s[kL : kL + N_pad]` of the padded catalogue.  Every
  unordered pair `{i, j}`, `i < j`, is then seen exactly once -- by the device
  owning `i` -- so total work stays at `N^2/2` rather than the `N^2` of a naive
  full-source replication.  Device `k` only needs the real suffix
  `[kL, N_pad)`; the last `kL` rows of its window are a **zero-weight wrap
  copy of the catalogue head**.  Padding with identical column-mean points
  instead (the first implementation) put millions of coincident particles in
  one tree and made the walk ~6x slower at `D=2-3` (6.23 s / 8.13 s vs
  0.79 s / 0.75 s after the fix), while counts stayed bit-identical.  The slice
  start is `lax.axis_index(axis) * shard_len` inside `shard_map`
  (`histogram.py::_sharded_hist_core`), and `plane_num_totals` gives each tree
  the global size for its level schedule.
* **Two permutations.** The plain self path orients pairs with one `orig` array
  because query and source are the same tree (`perm_q == perm_s`).  A suffix
  walk sorts two different arrays, so the kernel needs the *source's* mapping as
  well: `ffi.forward`/`ffi.backward` take `orig_s` (defaulting to `orig`, so
  every existing caller is unchanged) and the kernels' unordered rule is
  `orig_q[i] >= orig_s[j]`.  The shared-memory staging also loads `orig_s[j]`;
  for a true self walk that is bit-identical to the old `orig[j]`.

Only `pair_convention="unique"` is meaningful here; `directed_half` remains
refused under sharding, and the traversal is a cross walk with
`self_query=False, unique_pairs=True` (the two flags are decoupled in
`build_params`).

**Anisotropic axes on the sharded walk.**  The same cross walk carries the
anisotropic binning families (multipoles, `theta`, `(s_perp, pi)`, hard and
soft): the per-device output is one flat histogram of whatever length the bin
specification implies, and `ells`/`los`/`soft_axes` travel unchanged.  Two
points need care.  First, the kernels' self-pair symmetrisation (averaging
both orientations, which makes odd multipoles and the `(rp, pi)` orientation
split agree with the doubled ordered counts) used to be gated on
`self_query && unique_pairs`; on the sharded walk `self_query` is false, so it
is now gated on `unique_pairs` alone -- identical on the unsharded paths,
correct on the sharded one.  Second, the second grid (angular axis or `pi`
edges) is a static closure variable, not a `shard_map` operand: `_hist_core`
holds it in a `custom_vjp` nondiff slot, and a mapped operand is a tracer
there.  The `theta`/`(rp, pi)` and multipole counts therefore reproduce the
single-device values exactly for unit-weight hard counts and to round-off
otherwise.

**Measured scaling** (LRG, 7.18M, 20 log bins to 40 Mpc/h, leaf 128, 3x L40S,
median of 3; re-measured after the single-image kernel):
`cross` 1.052 / 0.715 / 0.626 s for `D=1/2/3` (1.68x at 56%
efficiency); `self` 0.782 / 0.597 / 0.583 s (1.34x at 45%).  Cross counts are
bit-identical across `D`; self counts too.  The self suffix scheme is
**load-imbalanced by construction** -- device `k`'s work is proportional to
`N - kL` -- which caps the `D=3` gain at ~1.4x; triangular tiling of the
`D(D+1)/2` block pairs over the devices is the planned fix.  Numbers and
artifacts are in `docs/benchmarks.md` ("Multi-device scaling").

**B4 -- VMA/sharding annotations on FFI results.**
cucount hit this and worked around it by putting `custom_vjp` *outside*
`shard_map` and hand-writing a sharded backward
(`soft.py:49-54`: "a custom_vjp inside shard_map must return gradients whose
avals carry the same `{V:axis}` annotations as the shard-local primals, and FFI
result buffers do not"). jzradius' `_hist_core` is already a `custom_vjp` with
every config argument in `nondiff_argnums`, so the cheap first attempt is to
`shard_map` the *inside* of that rule and let JAX transpose it automatically. If
the annotation mismatch appears, the fix is jztree's own `pcast_like`
(`jax_ext.py:264-268`) applied to the FFI outputs inside the rule -- the same
thing `zsort` does -- rather than abandoning automatic transposition.

## 4. Data placement

Phase-1 layout, identical to cucount's:

```
query  catalogue: sharded along axis 0   P('x')   -> per-device tree of N/D
source catalogue: replicated             P(None)  -> per-device tree of N
histogram:        psum over 'x'          out_specs=P(None)
```

Memory per device at N=7.18M float64: replicated source 172 MB, its tree buffers
~1.5x, its own query shard 43 MB, interaction list at the dense cap 134M x 16 B
= 2.1 GB, frontier at 1<<24 = 200 MB. Comfortable on a 48 GB L40S; this is why
replication is the right first move.

The duplicated cost is the **source tree**, built identically on every device.
Phase 4 removes it by building the source planes once outside `shard_map` and
feeding them as `P(None)` operands, which also gives jzradius something no rival
has: a reusable tree across calls (the same random catalogue counted many
times).

Sharding *both* catalogues (for catalogues too large to replicate) needs either
an `all_gather` of the source per step or a shard-pair schedule over `D^2`
combinations; that is Phase 5 and deliberately not in the first cut.

## 5. API sketch

```python
from jzradius import radius_softmax_histogram, create_sharding_mesh

with create_sharding_mesh() as mesh:            # (len(jax.devices()),), axis 'x'
    hist = radius_softmax_histogram(
        pos_data, pos_random,                  # pos_data is split, pos_random replicated
        bin_edges=edges, boxsize=2000.0, r_max=149.01, mode="hard",
        sharding_mesh=mesh,                    # None -> today's single-device path
        exchange=False,                        # True: input already split per process
    )
```

Rules, mirroring cucount so the two frontends feel alike:

* `sharding_mesh=None` (default) keeps the current code path untouched -- no new
  failure modes for existing users.
* `exchange=False`: the caller passes the *global* arrays; jzradius splits them
  (padding as in B2) with `jax.make_array_from_process_local_data` when a mesh
  has more than one process, else `shard_at`/`device_put`.
* `exchange=True`: the caller's arrays are already shard-local; only
  `num_total`/padding bookkeeping is added.
* `max_work_items` and the frontier cap are **per shard**; the docstring says so
  explicitly, because the dense-cap semantics added for the real-catalogue
  benchmark (`histogram.py::_caps`) are otherwise easy to misread.
* A cross call with `pair_convention="unique"` and a sharded query is the
  self-correlation case and must be routed through B3's decoupled masking; a
  plain data-random cross call needs nothing new.

## 6. Phases

| # | deliverable | touches | exit criterion |
| --- | --- | --- | --- |
| 0 | `create_sharding_mesh`, `Pos(num_total=...)` wrapper, padding helper, per-shard cap docs | `jzradius/histogram.py`, new `jzradius/mesh.py`, `jztree` `verify_ilist` question | a 2-device `shard_map` round-trips a trivial `zsort` + tree build |
| 1 | sharded **cross** count (data x random), forward only | `histogram.py` (`sharding_mesh` kwarg, `shard_map` around `_hist_core`), `ffi.forward` VMA | sharded counts == single-device counts exactly (unweighted hard: bit-identical) |
| 2 | **DONE** sharded **self** count: suffix source + decoupled `unique_pairs`, global-index masking, `orig_s` operand | `src/cuda/jzradius_cuda.cu`, `src/cpu/jzradius_cpu.cpp` mirror, `ffi.py`, `histogram.py` | sharded self == single-device self, both modes, `D = 1..3` (3-GPU node); the `D=1` regression is exact |
| 3 | gradients through the mesh | `_hist_core_bwd`, VMA on FFI results, `psum` of the replicated operand's cotangent | `jax.grad`/`value_and_grad` sharded vs single-device within tolerance; hard-mode weight grads exact |
| 4 | source-tree reuse: build planes outside `shard_map`, pass as `P(None)` operands | `_hist_core_fwd` split into "planes" and "walk" stages; public `planes=`/`tree=` keyword | tree build counted once, not D times; benchmark shows the saving |
| 5 | multi-node + oversized catalogues | `jax.distributed.initialize()` docs, `exchange=True` path, shard-pair schedule | 2 processes x 2 GPUs reproduces the single-process result |
| 6 | tests + benchmark + docs | `tests/test_multidevice.py` (skips under 2 devices), `scripts/bench_multidevice.py`, `docs/benchmarks.md`, `docs/limitations.md` | CI-safe skip on 1-device nodes; real numbers on gn01 (3x L40S) |

Phase 2 was the only item that changes device kernels, and it was also the only
one with a real chance of silently changing the pair set -- hence the `D=1`
equivalence test, which caught a first implementation that compared the query
permutation against source indices (correct only when both trees were the same
array).

## 7. Validation matrix

* **Exactness.** Unweighted hard counts are integers below 2^53, so sharded vs
  single-device must be *bit-identical*, not close. Weighted and soft counts
  differ by accumulation order: assert `max rel < 1e-12` (float64) and record it.
* **Pair-set equivalence** (the existing `tests/test_pair_set_equivalence.py`
  idea) extended to `D in {1,2,3}` with a 3-device mesh, including a deliberately
  uneven `N` (e.g. 1001) to exercise padding, and asymmetric weights so a
  mis-oriented `unique` pair shows up immediately.
* **Overflow channel.** Force a small `max_work_items` on one shard only; the
  reduced histogram must be `NaN`, and the message must name the shard.
* **Gradients.** `grad` w.r.t. sharded positions stays shard-local; w.r.t. the
  replicated source must be the sum over shards (the transpose of replicate).
  Compare against a finite-difference check on a small `N`.
* **Determinism.** `deterministic=True` today serialises atomics; across devices
  the `psum` order is fixed but per-device atomic order is not. Document that
  sharded + `deterministic` is deterministic only up to the per-device reduction
  order, or extend the flag to force a fixed traversal order per shard.
* **dtype.** float32 sharded must behave as it does single-device (the kernels
  widen to double), including the `num_total`/padding path.

## 8. Performance model

The leaf kernel partitions perfectly: each device does `1/D` of the query rows
and the same per-pair work, so the linear-grid forward (5.6 s at leaf 256 after
the single-image kernel; it was 8.7 s when this section was written) should
approach `t/D + overhead`. The overheads are the replicated source tree build (Phase 4
removes the duplication), the traversal down to the partition level, and one
`psum` of `n_bins` doubles (microseconds).

The interesting part is B3/frontier relief, which is a *quality* gain, not just a
speed one. Frontier and interaction-list pressure scale with the shard, so the
leaf sizes that abort today become available:

| leaf | single-device frontier need | per-device at D=4 |
| --- | --- | --- |
| 256 | 6.15M leaf pairs, fits | fits |
| 128 | ~14.4M, fits (5.80 s end-to-end) | ~3.6M |
| 64 | fits since `kFrontierMax = 1 << 26` (7.37 s end-to-end) | ~16M |
| 32 | aborts (needs more than `1 << 26`) | ~4M -- valid |

Update since this was written: the Python ceiling was raised to the handler's
`1 << 24`, then the handler's own clamp became `kFrontierMax = 1 << 26` behind
an explicit dense request (`max_work_items >= 1 << 27`). That is what made leaf
64 valid through the public API; leaf 32 still aborts on the linear grid.

`tested/accepted` improves with smaller leaves (2.07 -> 1.57 measured between
256 and 128), so the sharded run should beat a simple `D x` linear speed-up:
4 devices at leaf 64 plausibly land near `8.7 / 4 / 1.3 ~ 1.7 s` for the linear
grid. That claim is a prediction, not a measurement, and Phase 6 is what turns it
into a number.

## 9. Risks

1. **`verify_ilist`'s padded-particle assert** (`jztree/data.py:119`) may reject
   the padded shard; needs a jztree-side answer (accept `num < num_total`, or
   pass the unpadded count via `num`, which is exactly what that field is for --
   `num` is documented as the filled count, possibly dynamic).
2. **VMA annotations on FFI results** (B4). Worst case we adopt cucount's
   structure: `custom_vjp` outside, a hand-written sharded backward that `psum`s
   only the replicated operand's cotangent (`soft.py:515-521`). That is ~150
   lines instead of ~15, and it is a known-good design.
3. **`disabled_raise_if` is process-global** and documented "only around tracing"
   (`jztree/jax_ext.py:189-192`); a sharded trace must keep that discipline, and
   a multi-threaded caller could break it.
4. **Memory blow-up at the dense cap**: `max_work_items` is per shard, so 4
   devices at `1<<27` reserve 8.4 GB of interaction lists in total. Fine on
   L40S, not on an 11 GB card; the docs must say so.
5. **GPU heterogeneity**: gn01 (3x L40S), gn02 (2x A30 + 1x A40), gn03/gn05
   (H100/L40S). A mesh over mixed cards is load-imbalanced by construction; the
   benchmark should pin one type per measurement.

## 10. Phase 1 implementation notes (measured, not predicted)

* **jax calls a GPU device `platform == "gpu"`, not `"cuda"`.** Filtering
  `jax.devices()` on `"cuda"` returns an empty list on a node with three GPUs,
  which silently skipped every multi-device test while still exiting 0. Match
  `("gpu", "cuda")` or use `jax.default_backend()`.
* **Exactness depends on the weights, not on the mode.** "Hard" binning with
  random weights sums floats, so per-shard partial sums reorder the addition
  and `array_equal` fails at ~4.5e-16 while the counts are right. Only
  unit-weight hard counts are integers and therefore order-proof.
* `shard_map` lives at `jax.shard_map` in jax 0.10; `jax.experimental.shard_map`
  still works but warns as deprecated.
* `centers=None` (the default-bin case) must be resolved *before* entering
  `shard_map`: `None` is an empty pytree leaf, so it desynchronises the
  `in_specs` tuple from the argument list.
* `num_total` per side, not per call: the sharded query gets the padded global
  count, the replicated source gets `ns * ndev`, because jztree derives
  `np_per_dev = num_total // ndev` for the allocation and `num_total` itself
  for the level schedule. The inflated source schedule is the one thing here
  that is validated only for correctness so far -- Phase 4 (build the source
  planes once, outside the mesh) removes the question entirely.
