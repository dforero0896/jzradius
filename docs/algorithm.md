# Algorithm

Scope: exact periodic radius pair counting with smooth (softmax or Gaussian)
bin weights, differentiable in positions and in per-particle weights.
This document describes the implemented path, not the aspirational one.

## 1. Tree adaptation (`jzradius/tree_adapter.py`)

`jztree` stores a Morton (z-order) hierarchy as *level planes*: for each level
`l`, one entry per node, plus two prefix-sum ("split") arrays `ispl_n2l`
(node → covering leaves) and `ispl_n2n` (node → children). The kernel wants a
flat node array, so `build_radius_tree_from_levels` flattens the planes:

- level 0 = finest (leaf) level; level `NL-1` = coarsest;
- nodes are numbered level by level, children before parents, so a child id is
  always strictly smaller than its parent id;
- a synthetic root covering the whole periodic box is appended and made the
  parent of the coarsest real node;
- `node_start`/`node_count` are particle ranges, `node_left`/`node_right` are
  the contiguous child range (a partition of the child id space, because ids
  are assigned contiguously per parent), `node_level`, `node_parent`,
  `node_lo`/`node_hi`/`node_center`/`node_radius` complete the record.

Boxes: a leaf box is the exact particle min/max in that leaf; an inner box is
the union of its children's boxes; `node_radius` is half the box diagonal.
This is conservative by construction (PLAN §9.5 priority 3: tight particle
bounds, not Morton-cell bounds) and is validated by `check_tree_invariants`:
invertible `sorted_to_orig`/`orig_to_sorted`, disjoint complete leaf
partitioning, child-count consistency, box containment, `root.count == N`.

`build_naive_radius_tree` implements the same flat layout with median splits
for CPU tests; it is a test scaffold, never the production tree. Both
`build_radius_tree_from_levels` and `build_radius_tree_from_jztree` are used only
by the CPU mirror (`jzradius/cpu_path.py`) and by parity tests: the GPU
production path never flattens, it hands the packed planes to `ffi.traverse`.

## 2. Periodic lower bounds (`jzradius/bounds.py`)

For two axis-aligned boxes and scalar box length `L`, the minimum-image gap on
one axis is

```
gap_1d(a0,a1,b0,b1) = min over s in {-L,0,+L} of max(0, b0+s - a1, a0 - (b1+s))
```

and the 3-D bound is `sqrt(gap_x^2 + gap_y^2 + gap_z^2)` (PLAN §10.3). It is
provably a lower bound on the true minimum-image particle distance, so
`lb > r_max + tol` is a safe prune. The tolerance is `8 * eps * L`
(`prune_tolerance`). A bounding-sphere variant (`lower_bound_spheres`) is
available for callers that prefer tighter spheres.

## 3. Dual-tree traversal and work-item generation

`jzradius/traversal.py::traverse_tree_pairs` is the CPU reference: an explicit
stack of `(node_q, node_s)` pairs. The larger side is split (or the only
splittable side), a node pair is pushed back when its lower bound is within
`r_max + tol`, and two leaves enumerate particle pairs.

`build_work_items` performs the same descent but emits only leaf pairs as
`int32 (q0,q1,s0,s1)` rectangles (exclusive ends), which is the unit of work
for both the forward and the backward target. Properties:

- self-query: `q0..q1` and `s0..s1` are the same leaf; the rectangle is walked
  as an upper triangle (`unique`) or fully ordered (`directed_half`);
- cross: two independent trees/leaf ranges;
- overflow is explicit: more than `max_work_items` items raises
  `WorkQueueOverflow`; nothing is silently dropped;
- work items depend only on geometry and `r_max`, so the backward pass reuses
  the forward's list instead of re-traversing with different rounding.

### Plane-native traversal (`src/cuda/jzradius_traverse.cu`, production)

Both host-side routes above cost O(node-pair visits) in Python or per-level host
round-trips: 88% of an N=1e5 call (2.59 s of 2.91 s, D012/D013). The production
path therefore consumes jztree's **packed planes directly** in one typed-FFI
call, `ffi.traverse` / `ffi.traverse_cross` (Rev 4 G1–G3):

1. `plane_meta_kernel` derives `id_base`, node/leaf counts, the root plane and
   the initial frontier size on device, and sets `kMetaError` (status word 2)
   if the planes are not a dense bottom-up packing or a plane below the root is
   empty;
2. `structure_kernel` materialises the canonical node arrays
   (`start/count/left/right`) from the packed planes, and `leaf_boxes_kernel` +
   `internal_boxes_kernel` build the conservative AABBs bottom-up (jztree stores
   centres only);
3. a fixed C++ loop over `2*nlevels+1` steps runs
   refine → block scan → scatter → advance: the frontier size, the emit count,
   the work cursor and the overflow flag are *device* scalars, so there is no
   host read between levels and no Python level loop. Compaction is
   prefix-sum based, so the interaction list is deterministic (byte-identical
   across repeats).  Rows are compact `(start, count)` pairs packed into two
   `int32` fields (M11.1); `pad_kernel` sentinel-fills the unused tail with `-1`
   when the caller asks for a padded static list, while the eager production path
   requests `pad_tail=False` and slices to `n_work`;
4. `counts = [n_work, status, steps]` comes back as a device vector.

The prune/emit/expand decision is still the single `plan_pair` in
`src/cuda/jzradius_kernels.cuh`, shared with the CPU mirror
(`src/cpu/jzradius_traverse_cpu.cpp`), so CUDA and CPU cannot drift. Capacities
are static: `work_cap = min(max(1024, 16 * n_nodes_bound), max_work_items)` with
`n_nodes_bound` the packed-buffer length, so sizing the interaction list needs no
device read (A2).

Failure contract (Rev 4 overflow gate, D016): eagerly the status word raises
`WorkQueueOverflow` (1) or `JzRadiusError` (2); inside `jax.jit` a program
cannot raise, so the same condition turns the histogram (and every cotangent)
into `NaN`. An under-counted pair set can therefore never be mistaken for a
number.

### Fused traversal and leaf processing (M11.2 default)

The production CUDA path no longer materialises the interaction list. In each
traversal level, `fused_process_kernel` grabs batches of frontier items, runs
the same `refine_counts`/`child_pair_at` expansion as the legacy scatter,
appends packed `(start, count)` leaf rectangles to a static shared-memory queue
(256 entries), and immediately calls the shared leaf forward/backward helpers
(`src/cuda/jzradius_leaf.cuh`) from all block threads. The traversal status is
still device-resident: frontier overflow is status 1, malformed planes 2, stuck
4, and the separate `max_work_items` contract is enforced by an atomic count of
emitted leaf rectangles with status 5 (no work buffer is allocated). The old
BFS + flat work-list path remains selectable with the static environment switch
`JZRADIUS_TRAVERSAL_MODE=legacy` (or `bfs`/`off`/`0`/`false`) and powers the
legacy FFI handlers.

### Retired production paths (test-only)

`jzradius/work_queue.py::build_work_items_device` (per-level device queue, D013)
and `jzradius/tree_adapter.py::add_balancing_levels` (D014, the fix for jztree's
flat hierarchies below ~6e4 particles) are kept as reference implementations and
parity oracles (`tests/test_device_workitems.py`,
`tests/test_tree_adapter.py`); the public call no longer uses either. jztree's
own `coarse_fac=4, stop_coarsen=1` configuration now supplies a balanced depth,
which is why the host re-balancing pass disappeared.
`jzradius/cpu_path.py` holds the host-tree branch (D011's naive-tree fallback
included) and is reachable only when `jax.default_backend()` is not `gpu`.

## 4. Pair conventions

| setting | enumerated | scale |
|---|---|---|
| `self_query=True, "unique"` | unordered `i < j` once | 1 |
| `self_query=True, "directed_half"` | ordered `i != j` | 1/2 in the differentiable graph |
| cross-correlation (both args) | full cartesian product | 1 |

For `self_query=True, unique`, "i < j" is defined in **input index space**
(the traversal visits tree-sorted indices and maps back before reporting).
See D006 for the consequence with asymmetric weights.

## 5. Distances and bin weights

Single minimum image per axis, then

```
d_k = (x_q,k - x_s,k) - L * round((x_q,k - x_s,k)/L)
r   = sqrt(sum_k d_k^2 + eps)          eps = 1e-60 (f64) / 1e-30 (f32)
```

`round` is treated as a constant (its derivative is zero a.e.), so
`dr/dx_q,k = d_k / r`. Pairs with `r > r_max` are skipped; the backward pass
additionally skips `r < r_safe = max(1e-12 L, eps)` to avoid `1/r` blow-up.

Softmax weights, with `alpha = 1/T^2`, `q_b(r) = -alpha (r - c_b)^2`:

```
m      = max_b q_b
W_b    = exp(q_b - m) / sum_c exp(q_c - m)
q'_b   = -2 alpha (r - c_b)
```

Gaussian mode (`mode="gaussian"`, `bin_edges` required) is the width-scaled
quadrature estimator shared with pyfcfc and cucount. With
`ds_b = edges[b+1] - edges[b]`, `sigma_b = soft_alpha * ds_b` (default
`soft_alpha = 0.5`), `c_b = (edges[b] + edges[b+1]) / 2` and
`A_b = ds_b / (sqrt(2 pi) sigma_b) = 1 / (sqrt(2 pi) soft_alpha)`:

```
q_b    = -(r - c_b)^2 / (2 sigma_b^2)
W_b    = A_b exp(q_b)                 (unnormalized)
q'_b   = -(r - c_b) / sigma_b^2
```

Because `sigma_b` scales with the bin width, `A_b` is constant across bins and
the weight is a proper quadrature: each pair deposits ~1 total weight up to the
truncation error, and a log grid keeps a constant *relative* resolution. The
estimator is truncated to the requested binning range: pairs with
`r < edges[0]` or `r >= edges[-1]` are dropped whole, matching cucount
`soft_pad=0` and pyfcfc. `bin_edges` carries `n_bins + 1` values -- the same
buffer hard mode uses -- and the kernel derives centres and widths from it; only
the scalar `soft_alpha` crosses the FFI. Taps whose weight falls below
`1e-13` (cucount's `soft_cutoff`) are dropped: the kernel starts at the bin
containing `r` and expands outwards until a tap falls below the cutoff. A fixed
index half-width would be wrong on a geometric grid, where `sigma_b` grows with
the bin and a far wide bin can still exceed the cutoff. The max-shift is applied only in
softmax mode; in Gaussian mode the prefactor is bounded and `q_b <= 0` on the
retained window, so `exp(q_b)` cannot overflow.

Hard mode (`mode="hard"`, `bin_edges` required) replaces the smooth weights by
the half-open bin indicator `W_b(r) = 1[edges[b] <= r < edges[b+1]]`
(`jzradius::hard_bin`, binary search). The rule matches pyfcfc's, including
dropping pairs with `r < edges[0]` or `r >= edges[-1]`, and `edges` has
`n_bins + 1` entries -- both FFI handlers derive `n_bins` from the buffer length
accordingly (D017).

Histogram: `H_b += a_ij * W_b`, with `a_ij = wq[i] * ws[j] * pair_scale`.

Histogram: `H_b += a_ij * W_b`, with `a_ij = wq[i] * ws[j] * pair_scale`.

### Single-image rectangles (production kernels)

`mic_component` costs a division per axis per pair; `mic_component_fast`
(`rint(d / L)` + one FMA) removes the division and is bit-identical (see the
header comment). The kernels go one step further: a leaf rectangle usually fits
inside **one** periodic image on all three axes, in which case the image vector
is a per-rectangle constant and the inner loop collapses to plain subtractions.

* `block_minmax6` reduces the staged source leaf's and the query leaf's
  coordinate ranges across the block (warp shuffles, two barriers).
* `leaf_image` accepts the fast path only when the *exact* difference interval
  `[qlo - shi, qhi - slo]` fits inside one image cell per axis. It is derived
  from the leaf coordinates, not the node bounds, so a rectangle that passes
  cannot contain a pair with a different image. `m * L` is rounded once, which
  makes the shifted arithmetic bit-identical to the per-pair form; rectangles
  that fail run the per-pair loop unchanged.
* The choice is made outside the pair loop by instantiating the loop twice
  (`forward_pairs<T, C, Uniform>`), so there is no per-pair branch.
* `kImageGatePairs = 2048` skips the machinery for small rectangles: the bound
  reduction costs about a dozen FP64 pair evaluations per block, so at leaf 32
  (1024 pairs/block, uniform box, 28% of rectangles failing the image test) it
  measured ~20% *slower* than the plain loop, while leaf 64/128 gained 1.13x and
  1.40x on the real catalogue.
* Same treatment in `backward_kernel` (`backward_pairs`), plus the division-free
  MIC: the backward went 17.34 s -> 11.26 s -> 9.04 s on the linear grid.

Measured and reverted: an FP32 pre-rejection filter on the same shared staging
(reject `r2 > (r_max + 2*sqrt(3)*FLT_EPSILON*bmax)^2` in float before doing the
FP64 arithmetic, which cannot drop an accepted pair). It bought 1% on the linear
grid and cost 13% on the log grid, i.e. the loop is latency-bound, not
FP64-throughput-bound, and the extra float staging pass plus shared traffic is
not free. The FP32 route to a large speedup therefore has to move the *accepted*
arithmetic too, not just the rejection test.

## 6. VJP derivation (`custom_vjp`)

Let `g_b = dL/dH_b` and define, per accepted pair,

```
A = sum_b g_b W_b
B = sum_b W_b q'_b
C = sum_b g_b W_b q'_b
```

Then

```
softmax : dL/dr = a_ij * (C - A B)      (the -A B term is the softmax Jacobian)
gaussian: dL/dr = a_ij * C
s       = dL/dr / r
grad x_q +=  s * d
grad x_s += -s * d
grad wq[i] += pair_scale * ws[j] * A
grad ws[j] += pair_scale * wq[i] * A
```

The kernels compute `A, B, C` in one streaming pass over bins (no per-bin
scratch, so `n_bins` is unbounded); the forward does a second pass to write
`H`. Accumulation into particles and weights uses `atomicAdd` on GPU and plain
`+=` in the CPU mirror.

**Hard mode** is the degenerate case `W_b = 1[b == k(r)]`: `q'_b = 0`, hence
`B = C = 0` and `dL/dr = 0`, so coordinate cotangents vanish *and* the same
backward kernel still yields the exact weight cotangent
`grad wq[i] += pair_scale * ws[j] * g_{k(r)}` (`A = g_k`, D017). A hard count is
linear in the weights, so returning zeros there would be wrong; the Python
backward rule no longer short-circuits hard mode.

### Shared-memory leaf rectangles (`src/cuda/jzradius_cuda.cu`, G4)

One block owns one interaction rectangle:

* the source leaf's positions, weights and `orig` indices are cooperatively
  staged into `extern __shared__` once per block (and, in backward, the output
  cotangent `g[b]` too), followed by `__syncthreads()`;
* each thread owns a query particle and loops over the shared source, so the
  source leaf is read `s_count` times per block instead of once per pair;
* forward accumulates into a **per-block shared histogram** and flushes one
  global `atomicAdd` per bin, instead of one global atomic per pair per bin;
* a source leaf larger than `max_leaf_size` (or `max_leaf_size <= 0`) falls back
  to global reads instead of overrunning shared memory, and the launcher returns
  an FFI error if `cudaFuncSetAttribute` cannot raise the dynamic shared-memory
  limit -- never a silently zeroed histogram.

`max_leaf_size` is an FFI attribute carried from `ffi.build_params` through
`_attrs` to both handlers, and it is the same `leaf_size` used to build the tree
(so the staging bound is the invariant the traversal actually guarantees).

`custom_vjp` is used because `ffi_call` is not differentiable. The forward
returns the histogram and closes over the residual
`(perm_q, perm_s, centers, work, params, sorted positions/weights, bad)`; the
backward runs the VJP target and scatters gradients back with
`jnp.zeros(...).at[perm].add(...)`. For self-query, forward and backward share
the same position array, so the backward's query and source gradients are
summed along with the two weight gradients (`fold_ws_into_wq`), avoiding
double-counting of the same residual in the outer `jax.grad`. The `bad` flag is
the device-side overflow/bin flag described above; when present it poisons every
cotangent, so a truncated pair list cannot yield finite gradients.

### jit residency (Rev 4 G5)

On a GPU backend every stage is a device program, so `jax.jit`,
`jit(jax.grad(...))` and `jit(value_and_grad(...))` all work: `zsort` and
`build_tree_hierarchy` are JAX code (the latter built under jztree's
`disabled_raise_if()` so its `io_callback` guards do not enter the jaxpr, A1/D015),
`ffi.traverse` takes only static capacities, and the kernels take the padded
interaction list. `tests/test_jit_path.py` asserts the jaxpr contains no host
callback; `tests/test_production_hygiene.py` asserts the modules contain no
untagged device read, no `while` loop and no loop inside the traced rules.

## 7. Complexity

With `N` particles, leaf size `l`, and `P` accepted pairs, the traversal is
`O(N log N)` for tree construction plus `O(P)` for the pair work; pruning makes
the constant depend on density and `r_max`, not on `N^2`. Work-item generation
is `O(number of leaf pairs within range)`, executed as `O(nlevels)` kernel
launch batches rather than `O(visits)` Python steps.
