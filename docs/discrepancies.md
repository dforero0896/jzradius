# Discrepancies Between PLAN.md and Reality

Every entry is also appended to the Deviation Log in `PLAN.md` §25.
Format: plan section, plan claim, observed fact, decision.

## D001 — `jax.lib.xla_extension` removed (plan §4.3)

Plan's `check_env.py` snippet prints
`jax.lib.xla_extension.version()`. In JAX 0.10.2 that attribute is gone
(`hasattr(jax.lib, "xla_extension") == False`; jaxlib 0.10.2).

Decision: `scripts/check_env.py` reports `None` for it and prints
`jax.__version__` / `jaxlib.__version__` instead. No functional dependency on
the removed API anywhere else.

## D002 — `jztree` backend major vs JAX major (plan §4.2)

Plan assumes `pip install "jztree[cuda12|cuda13]"` matched to the stack. The
active environment instead has an **editable** dev build of the pinned clone
(`1.1.1.dev2+g39eea8ec2`) whose `jztree_cuda` comes from the clone's
`build/` directory and reports `CUDA_MAJOR = 12`, while JAX uses the CUDA 13
plugin (`jax-cuda13-plugin 0.10.2`). Import fails with the backend guard.

Decisions:

1. Keep the editable clone (user instruction; allows upstream edits).
2. Import with `JZTREE_SKIP_JAX_CUDA_CHECK=1` for CPU-side API work.
3. `jztree-cu13==1.1.0` installed in `.venv` as fallback, currently shadowed
   by the editable finder.
4. At M5, prove the cu12-backend/cu13-JAX mix with the trivial FFI op. If it
   fails, rebuild the editable extension with CUDA 13 or switch to the
   non-editable `jztree==1.1.0 + jztree-cu13` pair in `.venv`.

## D003 — GPU compute nodes stall on NFS-hosted Python (plan §4.1)

Plan treats GPU nodes as directly usable. On gn02, Python from `/home`
(NFSv3) takes ~18 s to start and `import numpy` exceeds 120 s at ~0 CPU;
login-node execution is normal.

Decision: CPU work proceeds; GPU execution is deferred. Mitigations to try at
M5 (in order): warm-cache rerun, node-local copy of the venv, container
image, or `pip install --target` into node-local `/tmp`. Escalate per §2.8 if
none works. This is a platform issue, not a library defect.

## D004 — `jztree.__version__` is absent (plan §4.3)

Plan's snippet uses `getattr(jztree, "__version__", "unknown")`, which is
correct: the editable build exposes the version only via
`jztree._version.version`. Documented so no code reads a missing attribute.

## D005 — Namespace shadowing of `jztree` by the clone (tooling)

Running Python from the repository root makes `./jztree/` (the clone) a
namespace package and hides the real install; it also affects
`import jztree_cuda`. `scripts/check_env.py` strips the CWD from `sys.path`,
and all tooling should run from `scripts/` or with `cd /tmp` avoided by using
the helper.

## D006 — Unordered self-pair orientation with asymmetric weights (plan §6.5)

For `self_query=True, pair_convention="unique"` the orientation of an
unordered pair depends on the index space. Enumerating `i < j` in the input
space vs a permuted tree-sorted space pairs `wq[i]*ws[j]` the other way round;
with `wq != ws` the two weighted histograms differ (observed ~6% for N=64),
while unweighted pair sets are identical. Decision: `unique` means `i < j` in
input space (CPU/GPU traversal authoritative); document that asymmetric
weights are orientation-dependent for auto-correlation. Classification:
SPEC_CLARIFICATION.

## D007 — `deterministic=True` rejected (plan §7.1, §23.3)

Both kernels accumulate with atomics; no deterministic reduction exists in v1.
`jzradius/histogram.py` raises `JzRadiusError` for `deterministic=True` instead
of silently returning run-to-run-varying sums. Classification: MISSING_FEATURE.

## D008 — Host-side tree build makes the public API eager-only (plan §14.1)

`custom_vjp` makes the *gradient* analytic, but the forward rule needs concrete
host arrays for `jztree`'s tree construction, so `jax.jit` around the public
call cannot trace it. `jax.grad`/`value_and_grad` work eagerly and raise an
actionable `JzRadiusError` under `jit`. Classification: PLATFORM.

Resolved: the tree hierarchy is now a traced JAX program and the public call is
`jit`-able on a GPU (D016 closes the raise path, D021/D022 the capacities).
Kept as history: `ffi_notes.md` §jit residency and `tests/test_jit_path.py`.

## D009 — CUDA compiled but not yet executed (plan §1.5, M5–M8)

`nvcc` 12.3 builds `libjzradius_cuda.so` for sm_80/86/89/90 and exports
`JzRadiusForward`, `JzRadiusBackward`, `JzRadiusNodeBounds`. The numeric path is
validated through the CPU mirror of the same shared header, the same FFI
registration and the same `custom_vjp` rule. GPU execution is blocked by the
cluster stall (D003), so GPU tests skip (never pass) and completion is not
claimed. Classification: PLATFORM.

Resolved: the kernels execute and are validated on L40S GPUs (Rev 4 gates, the
multidevice suite and the real-catalogue benchmarks); GPU tests no longer skip.

## D010 — `unique` self pairs are oriented by input index in the kernels (plan §6.5)

v1 enumerated unordered pairs in tree-sorted space, so with asymmetric
`weights_query != weights_source` both the value and the VJPs depended on the
permutation. The kernels now take an `orig` (sorted→original) buffer and
orient each unordered pair by `orig[i] < orig[j]`, swapping the query/source
roles, the weight slots, the accumulation indices and flipping the separation
vector. Evidence: `src/cuda/jzradius_cuda.cu`, `src/cpu/jzradius_cpu.cpp`,
`jzradius/ffi.py`, `jzradius/histogram.py`. Test:
`tests/test_ffi_backward.py::test_self_asymmetric_weights_follow_input_order`.
Classification: CORRECTNESS.

## D011 — Exact in-house tree fallback when jztree under-allocates leaves (plan §9.4)

`jztree`'s leaf buffer estimate raises `Tree-Leaf allocation too small` for
some small inputs (e.g. N=17, `max_leaf_size=32`); `alloc_fac_nodes` does not
help on that path. We retry, then fall back to the median-split tree, which is
exact (same traversal/kernels, only slower to build). Evidence:
`jztree/src/jztree/tree.py:257`, `jzradius/histogram.py::_build_jztree_trees`.
Classification: API_DRIFT.

## D012 — Host-side tree build dominates GPU runtime (plan §21)

Measured on one A30 (float64, 20 bins, r_max=0.05, L=1): fwd 0.76 s (n=1e4),
3.05 s (n=1e5), 18.2 s (n=3e5); `grad` ≈ 1.0x `fwd` because the kernels are
negligible beside the Python/NumPy tree + work-item construction. The >=1e6
scale tier still needs approval; device-side tree construction is the M9 fix.
Classification: PERFORMANCE.

Resolved: tree construction, plane traversal and pair counting are all device
programs now; on the 7.18M LRG catalogue a jitted forward is 0.46 s / 5.60 s
(log/linear grids) against 2.5 s / 25.3 s for cucount's GPU mesh
(`docs/benchmarks.md`).

## D013 — Dual-tree work queue runs on the device (plan §11, addendum M9.1)

The host descent in `jzradius/traversal.py` is interpreted Python and was 88%
of the call at N=1e5 (2.59 s of 2.91 s). The descent now runs as one typed-FFI
kernel per BFS level (`JzRadiusWork`/`JzRadiusWorkCpu`), with the prune/expand
decision factored into `jzradius::plan_pair` in the shared arithmetic header so
the CUDA kernel and its CPU mirror cannot drift. The host descent is kept as
the reference implementation and the parity oracle
(`tests/test_device_workitems.py`). Budgets are per-level capacities; an
overflow re-runs that level with 4x buffers, and a level that cannot fit
raises instead of silently dropping interactions. Measured (A30, N=1e5,
leaf_size=32, r_max=0.05): work items 2.59 s -> 9.6 ms, end-to-end forward
2.91 s -> 0.31 s, identical item sets. Classification: PERFORMANCE.

## D014 — Balancing levels on top of a flat jztree hierarchy (plan §9.4, M9.1)

`jztree` derives its tree depth from `TreeConfig.stop_coarsen=1024` and
`coarse_fac=6`, so below ~6e4 particles it returns a *flat* hierarchy: at
N=5e4 the adapted tree had 2168 leaves and 0 internal nodes other than the
virtual root, i.e. the root's children were every leaf. The dual-tree walk then
degenerates to leaf-by-leaf comparison (2 305 879 node-pair visits,
36 node-pair visits per work item). `add_balancing_levels` groups the returned
nodes into 4-ary parents until the top fan-out is <= 4; leaves, particle
ranges and the pair set are unchanged (new boxes are conservative unions), and
`check_tree_invariants` still passes. After: 216 598 visits at N=5e4 (10.6x
fewer), wall forward 1.26 s -> 0.18 s; at N=1e5 0.455 s -> 0.31 s.
Classification: PERFORMANCE.

## D015 — jztree's `raise_if` guards are host callbacks on the traced path (plan §Rev4 A1)

Rev 4 A1 asks for a jaxpr audit of `zsort` + `build_tree_hierarchy`. Result:

* `zsort` (`jztree/tree.py:96`) is clean for tracing: an FFI call plus a
  `custom_vjp` scatter, no `io_callback`.
* `build_tree_hierarchy` is **not** clean. It reaches `raise_if` three times on
  the success path -- `tree.py:257` (leaf allocation), `tree.py:735` (node
  allocation), `tree.py:887`/`:944` (interaction-list allocation) -- and
  `jztree/jax_ext.py:232` implements `raise_if` as `io_callback`. Traced
  unmodified, every call would therefore leave a host callback in the jaxpr,
  which fails Rev 4 G5.

Decision: build the hierarchy inside
`jztree.jax_ext.disabled_raise_if()` (`jzradius/histogram.py:79-81`), a
context manager that makes `raise_if` return an unused int32 instead of
installing a callback branch. Allocation failures are then covered by our own
device status word (`plane_meta_kernel` -> `counts[1]`), not by jztree's guard.

**Dependency (resolved):** `disabled_raise_if` does not exist upstream -- it was
an uncommitted local edit of the pinned clone (`jztree/src/jztree/jax_ext.py:184`
on top of `39eea8e`). Upstream has since rewritten the guards (commit `739784f`,
jztree 1.2): `raise_if` lives in `jztree/checks.py`, runs as a `RuntimeCheck`
XLA-FFI kernel rather than an `io_callback`, and reads at trace time so it never
installs a Python callback in the jaxpr; `JZ_SKIP_CHECKS`/`set_skip_checks()`
switch it off. jzradius now depends on the fork
(`dforero0896/jztree`, pinned commit) which adds the scoped
`jztree.checks.skip_checks()`, and `jzradius.histogram._jztree_check_scope`
selects whichever of the three switches the installed jztree provides, so the
traced path also works with unpatched upstream >= 1.2. The old patch is kept only
for the `39eea8e` environment (`docs/environment_lock.md`).
Classification: PLATFORM / UPSTREAM_MODIFICATION. Status: RESOLVED (fork
dependency, see `docs/installation.md`).

## D016 — Traced calls cannot raise: overflow poisons the output (plan §Rev4 overflow gate)

The Rev 4 gate demands "explicit `WorkQueueOverflow` / checkify error; no
truncation". Eagerly this holds (`histogram.py::_check_status_eager` reads the
status word once and raises). Inside `jax.jit` there is no host read, so a
too-small `max_work_items` (or hard `bin_edges` beyond `r_max`) would leave the
interaction list truncated and the kernels would happily count the surviving
rectangles -- a silently low histogram.

Decision: the traversal's device status is kept as a residual and folded into a
`bad` flag; when tracing, `hist` and every cotangent are overwritten with `NaN`
if `bad` is set (`histogram.py:563-583`, `_hist_core_bwd`). That is loud,
device-resident, adds no host callback, and needs no `checkify` wrapper around
the whole program. Eager callers still get exceptions; `checkify` composition
remains available for callers who prefer it.
Tests: `tests/test_jit_path.py::test_jit_overflow_poisons_instead_of_undercounting`,
`test_jit_overflow_poisons_gradients`, `test_jit_hard_edges_beyond_rmax_poison`,
`test_eager_overflow_raises`, `test_eager_hard_edges_beyond_rmax_raises`.
Classification: CORRECTNESS (fail-loud contract).

## D017 — Hard mode: exact weight cotangent, and a latent `n_bins` bug in both backward handlers (plan §Rev4 O3)

Rev 4 O3 allows "gradient explicitly zero/discrete, or raise; document either
choice". The first implementation returned zeros for *all* hard-mode cotangents
from the Python backward rule. That is wrong for the weights: a hard count is
linear in `a_ij = wq_i * ws_j`, so `dL/dwq_i = pair_scale * ws_j * g_{k(r)}` is
not zero, only the *coordinate* derivative is.

Root cause of why nobody noticed: both `BackwardImpl` (`jzradius_cuda.cu:460`)
and `BackwardCpu` (`jzradius_cpu.cpp:250`) decoded `n_bins` as
`centers.element_count()`, which is `n_bins + 1` in hard mode (edges, not
centres). Every hard-mode backward call failed `check_common` with
"backward buffer mismatch", so the zero short-circuit looked like the only
working option.

Decision: derive `n_bins` mode-aware in both handlers (as the forward handlers
already did), add the hard branch to `pair_statistics`
(`jzradius_kernels.cuh`: `A = g_k`, `B = C = 0`), delete the Python
short-circuit, and let hard mode run through the ordinary backward kernel.
Coordinate cotangents are zero because `dL/dr = 0`; weight cotangents are the
exact count derivative.
Tests: `tests/test_hard_gradients.py` (values vs a brute-force bin indicator,
weight gradients vs central differences and vs the oracle, coordinate
gradients exactly zero), plus the pyfcfc exactness in
`tests/test_hard_mode.py` / `tests/test_phase_o_gate.py`.
Classification: CORRECTNESS.

## D018 — The CUDA traversal validates a different plane contract than the CPU mirror (plan §Rev4 A3)

`src/cpu/jzradius_traverse_cpu.cpp:107-118` rejects empty planes below the root
and requires the root nodes to tile the particle array
(`roots_tile_particles`). The CUDA handler previously only checked offset
monotonicity, buffer capacity and `n2n`/`n2l` node-count agreement, and
`jzradius_traverse.cuh:110-112` still claimed the handler copies the planes to
the host to run the tiling check -- it does not, and after A3b it must not.

Decision: add the empty-plane-below-root rule to `plane_meta_kernel` (device,
status word 2) so the two backends reject the same malformed hierarchies. The
tiling rule stays CPU-only on the *host* side, because a device implementation
would read `n2l`/plane-0 splits for the root forest inside the metadata kernel;
instead `tests/test_plane_parity.py` asserts on a GPU that real jztree planes
satisfy the tiling rule, so the unenforced check cannot be silently violated by
the only producer we care about.

**Measured consequence (GPU run, 2026-12-07):** the two backends also differ in
*how* they report it, and `tests/test_traverse_planes.py::test_traverse_rejects_inconsistent_planes`
assumed the CPU form. The CPU mirror validates the layout in the handler and
returns `InvalidArgument`, so `ffi.traverse` raises; the CUDA handler discovers
the problem in `plane_meta_kernel`, i.e. asynchronously on device, and turning
that into an exception would require the host read A3b deliberately removed
(locked by `test_cuda_traverse_source_has_no_host_syncs`). It therefore returns
`Success` with `counts[1] == 2` and an empty interaction list, and the eager
wrapper raises via `_check_status_eager`.

Decision: the contract is stated per channel and pinned on both backends --
CPU: op raises; CUDA: op sets status 2, emits 0 items, pads the whole list with
`-1`, and `_check_status_eager` raises `JzRadiusError`. Callers get the exception
either way, but only through the public API; `ffi.traverse` on CUDA is a
flag-returning op by design.
Classification: SPEC_CLARIFICATION / CORRECTNESS.

## D019 — Cross-correlation and jit are CUDA-only; the CPU mirror stays eager (plan §Rev4 G6/G8)

`ffi.traverse_cross` has no CPU symbol (`_SYMBOLS["cpu"]` omits it) and
`cpu_path.host_work_items` builds trees on the host, so on the CPU backend the
public call remains eager-only and cross-correlation runs through the legacy
host descent. The GPU path has no fallback: if the packed-plane build fails it
raises rather than switching paths (`histogram.py:503-511`).

Decision: accepted for Rev 4 (G8 explicitly restricts the CPU build to parity
and CI). The asymmetry is documented in `docs/limitations.md` and pinned by
`tests/test_ffi_backward.py::test_jit_grad_follows_the_backend`, which asserts
jit works on GPU and raises on CPU.
Classification: SPEC_CLARIFICATION.

## D020 — `gpu`-marked tests were not skipped on CPU hosts (plan §Rev4 C1/testing)

`docs/testing.md` states "GPU markers are skipped explicitly on CPU hosts. A
skipped GPU test is never counted as a pass", but no `conftest` hook existed:
`pyproject.toml` only registers the marker, and `addopts` is `-q --maxfail=3`.
A bare `pytest tests` on the login node therefore *ran* the device tests and
errored them (`ModuleNotFoundError: jztree` from `histogram.jztree_planes`),
while the tier runner hid it by filtering `-m "not gpu and not slow"`. This
mattered as soon as the Rev 4 GPU files (`test_jit_path.py`,
`test_plane_parity.py`) were added: the documented single command became
red on a machine that cannot run those tests.

Decision: `tests/conftest.py::pytest_collection_modifyitems` skips every item
with the `gpu` keyword when `jax.default_backend() != "gpu"`, so one command is
valid on both hosts and the skip count is the honest signal of what a machine
could not check. Recorded counts in `STATUS.md` distinguish "skipped for lack of
a GPU" from "skipped for lack of an optional dependency" (the latter means a
gate was *not* validated).
Classification: TEST_INFRA.

## D021 — The static interaction-list capacity is an estimate, not a bound (plan §Rev4 A2)

Rev 4 A2 derives `work_cap` from static shapes only
(`min(max(1024, 16 * n_nodes_bound), max_work_items)`) so that no device read is
needed to size the interaction list. Rev 4 §6 already lists the risk ("static
`work_cap` wastes memory or overflows") and prescribes "expose work_cap; retry once
with 2x in eager; checkify in jit", but the first GPU run of the suite showed the
estimate is not merely tight, it is structurally wrong for wide radii:

```
FAILED tests/test_phase_o_gate.py::test_hard_self_gate[unit-uniform-10000]
FAILED tests/test_phase_o_gate.py::test_hard_self_gate[unit-clustered-10000]
FAILED tests/test_hard_mode.py::test_hard_mode_has_zero_gradient
E  WorkQueueOverflow: device traversal interaction list overflowed max_work_items=4194304
```

The emitted rows are leaf **pairs within range** -- their count grows with density
(`r_max/L`, clustering) and quadratically in the leaf count -- while
`n_nodes_bound` grows linearly in the leaf count. At `r_max = 0.3 L` and
N = 1e4 the ~5e4 required rectangles exceed a 16x-node estimate by more than an
order of magnitude. The identical case passes on the CPU mirror because the host
descent sizes itself per level and grows, and the error message named
`max_work_items` (4.19e6) rather than the capacity that actually tripped, which
made it look like a caller-sizing mistake.

Decision:
1. keep the static estimate (it must stay host-read-free for `jit`);
2. eager: grow-and-retry, 4x per attempt, up to `max_work_items`
   (`histogram.py::_traverse_plane_eager`). This is deterministic-safe: the
   prefix-sum compaction means a larger capacity returns the same list plus the
   rows that did not fit, so a retry can never change *which* pairs are found
   (`tests/test_plane_parity.py::test_dense_radius_needs_the_retry_and_stays_exact`
   checks the hard counts against brute force after a growth);
3. traced: unchanged -- one attempt at the estimate, overflow poisons with `NaN`
   (D016), because a trace cannot branch on a device value;
4. error messages name the capacity that tripped, not just `max_work_items`.

Consequence for callers: under `jax.jit` a dense radius needs an explicit
`max_work_items` that can absorb `n_leaves^2 / 2` rectangles; eagerly it is
handled automatically up to that same limit.
Classification: CORRECTNESS (sizing contract) / PERFORMANCE.

## D022 — The frontier capacity is a second, independent resource (plan §Rev4 A2/A4)

D021 made `work_cap` grow-and-retry eagerly, which fixed the *self* wide-radius
cases but not the cross ones:

```
FAILED tests/test_phase_o_gate.py::test_hard_cross_gate[unit-uniform-10000]   (+3 more)
E  WorkQueueOverflow: device traversal still overflowed after growing the
   interaction list to 4194304 items (max_work_items=4194304)
```

Probing the real trees on a GPU (`scratch/probe_planes_layout.py`) shows why: at
N=1e4, `leaf=32` the cross walk has `n_top = 2x2` and `leaves = 478x476`, so the
frontier peaks near 2.3e5 node pairs, while `traverse_cross_typed` sized it as
`64 * max(q_bound, s_bound) = 8e4`. The walk therefore aborted with
`n_work = 0` **even at a 16.7 M interaction list** -- growing the work list was
the wrong lever, exactly as the numbers show (`steps=8, n_work=0, status=1`).

Decision: expose the frontier capacity as its own FFI attribute
(`frontier_cap`, 0 = internal heuristic) on both ops and both backends, size it
in Python from static plane lengths -- `min(1<<22, max(4096, n_nodes_q *
n_nodes_s))` for cross, `64 * n_nodes_bound` for self -- and grow *both* caps on
an eager retry. The CPU mirror enforces the same ceiling so the two backends
fail on the same configurations rather than only one of them.
Tests: `test_phase_o_gate.py` cross tiers, `test_plane_parity.py::test_dense_radius_needs_the_retry_and_stays_exact`.
Classification: CORRECTNESS (capacity model) / PERFORMANCE.

## D023 — jztree yields a zero-leaf hierarchy when N <= max_leaf_size (plan §Rev4 G2)

Measured on device: N=20 with `leaf_size=32` gives `ispl_n2n = [0, 0]`, i.e.
`plane_nodes(0) == 0` and `n_top == 0`. There is no tree to walk. Before D018's
device-side check this produced `n_work = 0` and therefore an **all-zero
histogram for a valid catalogue** -- a silent wrong answer. After it, the op
reports status word 2 and the wrapper raises, which is honest but still a hard
failure for a legitimate input size (it was hit by
`tests/test_hard_mode.py::test_hard_mode_has_zero_gradient`, N=20).

Decision: clamp the effective leaf size to the catalogue in
`histogram.py`: `leaf_eff = max(1, min(leaf_size, min(nq, ns) // 2))`, used
consistently for the jztree build, the traversal and the `max_leaf_size` FFI
attribute (which is also the shared-memory staging bound, so the three must
agree by construction). This guarantees at least two leaves, keeps the invariant
the kernels rely on (`s_count <= max_leaf_size`), and leaves `leaf_eff == 1` for
tiny catalogues -- degenerate but valid, and still exact.

`build_radius_trees`'s in-house naive-tree fallback (D011) remains the eager CPU
behaviour for such inputs; the GPU path no longer needs it, because the clamp
makes the tree well-formed instead of catching it after the fact.
Classification: CORRECTNESS (input regime).

## D024 — `RadiusConfigError` escaped `except JzRadiusError` (plan §Rev4 A5)

The GPU validation driver crashed on the failure-contract probe rather than
reporting it: after catching `WorkQueueOverflow` it re-raised into a bare
`except JzRadiusError` for the bins-beyond-`r_max` case, and the process died.
Cause: `RadiusConfigError` inherited only from `ValueError`, while every other
package error inherits from `JzRadiusError(RuntimeError)` -- so the documented
"catch the package base class" pattern silently missed all configuration
failures, including the ones this revision added (traced-vs-eager contract, hard
edges beyond `r_max`).

Decision: `class RadiusConfigError(JzRadiusError, ValueError)`. `except
JzRadiusError` now covers configuration errors, and existing `except ValueError`
call sites and tests keep working (verified: both `issubclass` checks hold, and
the CPU suite is unchanged at 387 collected / 363 passed / 24 skipped).
Classification: API.

## D025 — Childless internal nodes silently dropped pairs on *both* backends (plan §Rev4 G1, §10)

The last GPU failure looked like a capacity problem, because the shape of the
error resembled D021/D022: in `test_plane_parity.py::test_dense_radius_needs_the_retry_and_stays_exact`
the traversal reported `status = 0` (clean) yet its hard counts covered only

```
bin 0: 3916 / 4846    bin 1: 20914 / 32748    bin 2: 47589 / 90138
```

i.e. exact pair counting was violated with **no overflow flag anywhere**. The
coverage getting worse with bin index is the signature: coarse nodes own the
wide separations, so losing a coarse node loses its far pairs first.

Root cause is in the node-normalisation step, and it was present in *both*
implementations, so the CPU mirror could never have caught it -- the shared
`plan_pair` decision was fine, the data feeding it was not:

```
structure_kernel / TraverseCpu:   left[k] = leaf ? -1 : c0;
                                  right[k] = leaf ? -1 : c1;
```

`leaf` is true only for plane 0. A plane > 0 node whose split range is empty
(`n2n[p][i] == n2n[p][i+1]`, which jztree emits for nodes that own no children at
that level) therefore gets `left >= 0` -- "internal" -- with `right == left`.
`plan_pair` then chooses an expansion, `refine_counts` reports
`n_child = 0`, and the frontier pair is dropped. Nothing is flagged: the walk
completes, `n_work` is consistent with the rectangles it made, and every particle
under that node is simply absent from the histogram.

Fix (same rule in both backends, so they cannot drift):

* `structure_kernel` / the CPU mirror normalise a childless node to a leaf
  (`as_leaf = leaf || c1 <= c0`). Emitting its particle range as a rectangle is
  exact -- the per-pair distance test in the histogram kernels does the filtering;
  a range larger than `max_leaf_size` just takes the kernels' global-memory path.
* that makes the box passes wrong unless they follow: `leaf_boxes_kernel` now
  boxes **every** `left < 0` node from its particles (not just plane 0), and
  `internal_boxes_kernel` skips `left < 0` nodes. Without this second half the
  union would have been computed from `clo[3 * -1]` -- an out-of-bounds read.
* `finalize_meta_kernel` additionally reports status word 4 if the fixed kernel
  launch budget (`2 * nlevels + 1`) ends with pairs still on the frontier, so a
  truncated walk can no longer present itself as a clean run (D016's principle,
  applied to the step budget rather than the buffer size). The eager wrapper
  raises on it.

Proof that the regression test is not vacuous: with the fix reverted in the CPU
mirror and everything else unchanged,
`test_childless_internal_node_counts_as_leaf` fails with
`ACTUAL [28, 0, 0]` vs `DESIRED [56, 64, 0]` -- the childless node's 8 particles
lose all 28 of their internal pairs and all 64 cross-cluster pairs. With the fix
the same test passes, and the full CPU suite is 388 collected / 364 passed /
24 skipped / 0 failed.

This is the class of bug Rev 4 exists to make impossible: it is silent, it is a
correctness failure rather than a performance one, and no oracle that only checks
*self-consistency* (counts against the same traversal, gradients against the same
pair set) could detect it -- only an independent exact counter could.

**Correction (same day, after re-running with the fix built).** The GPU
under-count above was *not* caused by this mechanism. With the fixed artifact in
place the numbers were byte-identical, and the real cause was in the new test's
own oracle: `_hard_from_work` skipped pairs by **input** index (`idz[i] >=
idz[j]`) while the walk canonicalizes in **sorted** index space (`i >= j`); the
D010 input-index rule only chooses which weight slot a pair uses, it does not
change which pairs are enumerated. Filtering by input index discards about half
of each rectangle, and because close pairs correlate more strongly with sorted
neighbourhood than far pairs do, the loss looked density-dependent (0.81 / 0.64 /
0.53) -- an artifact of the test, not the traversal. With the oracle fixed, the
same comparison on the CPU mirror reproduces brute force exactly
(`[4669, 33070, 89219]`, 100% coverage).

The D025 defect itself is real and remains fixed: the counterfactual (revert
`as_leaf` in the CPU mirror, everything else unchanged) turns
`test_childless_internal_node_counts_as_leaf` from green to
`ACTUAL [28, 0, 0]` vs `DESIRED [56, 64, 0]`. It is simply *not* what the GPU
dense failure was, and the two must not be conflated. The GPU oracle tier passing
42/42 at the same `r_max / L = 0.3` (`logs/v2e/slow.log`) is the independent
evidence that the dense CUDA path counts exactly.
Classification: CORRECTNESS (silent data loss) -- for the childless-node case;
the GPU symptom was TEST_BUG.

## D026 — Soft binning estimator mismatch with cucount/pyfcfc (resolved)

Status: **resolved** by redefining `mode="gaussian"` as the width-scaled
quadrature Gaussian (`sigma_b = soft_alpha * ds_b`, prefactor
`A_b = ds_b / (sqrt(2 pi) sigma_b)`) and truncating it to `[edges[0], edges[-1])`.
`mode="softmax"` keeps its original categorical semantics.

Original observation (Rev 4): hard counts matched bit-for-bit, but the soft path
did not. On the real catalogue, log grid (0.5-40 Mpc/h, 25 bins), N=2e5,
jzradius-versus-cucount per-bin count ratios were `2.49, 1.90, 1.52, 1.28, ...`,
and the adjoint fields correlated at only `0.05`. Cause: jzradius's softmax
weights ignored the bin width, while cucount/pyfcfc carry the quadrature
prefactor; on equal-width bins the two nearly coincide, which is why uniform-grid
comparisons looked fine.

After the redefinition, with both codes on the same width-scaled kernel and no
padding:

* CPU/GPU parity probe, two disjoint catalogues (N=4096 x 6144), uniform and
  log grids: `max_rel = 9.6e-15` (float64) and `1.4e-6` (float32) on both.
* Full real catalogue, N=7,178,983: log grid `6.5e-13` (25 bins) and linear
  grid `1.2e-13` (40 bins to 40 Mpc/h); adjoint
  `grad_max_abs_diff_over_scale = 3.3e-13 / 4.7e-13`,
  `grad_correlation = 1.0000` on both.

pyfcfc's `soft_hist` implements only the legacy softmax normalisation, so it is
timed as a rival but excluded from soft parity (`count_max_rel_diff_pyfcfc` is
`null`); the adjoint reference is cucount `count2_soft(soft_norm="gaussian",
soft_pad=0, soft_sigma=None)`.

Classification: SEMANTICS — resolved by the `mode="gaussian"` redefinition.

### Historical detail (pre-redefinition)

jzradius's `mode="softmax"` was a categorical softmax over the bin centres,
`W_i = exp(-(r-c_i)^2/T^2) / sum_j exp(...)`, with no reference to bin width;
`A_i` was absent. Even where histograms agreed to `1.6e-3` on the uniform grid,
the adjoint fields differed: both were correct for their own loss (verified
against central finite differences at N=2e5), but the small smooth count
difference sat at the range edges where `dW/dr` is largest, so individual
gradient components differed by up to 100x.

## D027 — Deliberate differences from cucount/pyfcfc on the multipole axis (accepted)

Status: **accepted**, documented rather than "fixed", because matching would
either add buffer bins to the estimator or remove a deliberate simplification.
The numeric comparisons in `scripts/compare_anisotropic_oracles.py` and
`tests/test_multipoles.py` use cucount's *matching* configuration.

* **Soft padding.** The frontend defaults to cucount's `soft_pad=2.0` kernel
  widths: buffer bins continue the grid beyond both edges, the outermost real
  bins collect the pairs just outside the range, and the buffer bins are
  trimmed.  `soft_pad=0` is the bare-range estimator used by every pre-padding
  comparison.  The raw `radius_softmax_histogram` API defaults to `0` to keep
  those numbers reproducible; the padding, when requested, is the cucount
  mechanism (geometric continuation on log grids, arithmetic otherwise,
  clamped below `L/2` in a periodic box).
* **Fixed mu quadrature.** 40 cells over `[-1, 1]`, `sigma_mu` = half a cell,
  taps below `1e-13`, matching cucount's defaults.  A non-default
  `soft_mu_sigma`/`soft_mu_bins`/`soft_mu_edges` raises instead of silently
  producing a different estimator.
* **No zero-lag term.** jzradius enumerates unique pairs only, so the
  autocorrelation never contains the `(i, i)` pair and no `(2l+1)P_l(0)`
  correction is needed.  cucount subtracts that term explicitly; with the
  documented doubling of our autocorrelation counts the results agree.
* **Container shape.** The array API squeezes a single requested ell for
  backward compatibility (`(n_bins, 1) -> (n_bins,)`).  `jzradius.types`
  mirrors cucount and always returns `Count2Poles` when a pole axis is present,
  including a single ell.
* **Local LOS frame.** `midpoint`/`firstpoint`/`endpoint` normalise the
  *stored* positions, not their periodic images; the wrap applies to the
  separation only.  This is cucount's convention, and it costs the folded-image
  fast path for those LOS in a periodic box (a performance, not a numerical,
  difference).
* **float32.** Supported and tested, but sky/local-LOS Cartesian coordinates
  are O(1e3) Mpc, so float32 quantises positions at `~1e-4` Mpc.  float64 is
  the recommended dtype for that regime.
* **pyfcfc comparison is quadrature-limited.** FCFC's `boxes` kernel bins
  `|mu|` on a grid that is capped at ~200 usable cells, so the even hard
  poles it reports carry a `|mu|` quadrature error (`~1e-4..1e-2` depending on
  the signal); its raw counts are
  `pairs['DD'] * normalization['DD']`, already ordered and folded, so no
  factor of two is applied.  FCFC's soft kernel is softmax-normalised and is
  therefore not an oracle for the width-scaled `mode='gaussian'`.

## D028 — Cartesian projections `(rp, pi)`

* **Signed `pi`.** jzradius bins the signed parallel separation, exactly like
  cucount; the sign is part of the bin index.  pyfcfc's `(s_perp, pi)` output
  folds to `|pi|`, so a comparison must sum our `+pi` and `-pi` bins before it
  is meaningful (`scripts/compare_anisotropic_oracles.py` does that for the
  folded oracle and states so in its output).
* **Self-correlations store half in each orientation.** For an unordered pair
  the two orientations usually land in different `pi` bins, so the unique-pair
  count stores `0.5` in each.  The documented doubling of an autocorrelation
  then reproduces cucount's ordered counts bin by bin (including `pi ~ 0`,
  where both halves hit the same bin).
* **Soft is separable.** `mode="gaussian"` and `mode="softmax"` are supported
  on `rp` and `pi` (see D030).  `ells` is rejected on this axis.
* **No coordinate gradients.** The hard 2-D bin assignment is piecewise
  constant in the positions, so position cotangents are exactly zero; the
  weight cotangents are the exact derivative of the count.
* **Shared histogram.** The per-block shared histogram is `n_rp * n_pi`
  doubles.  A dense grid (e.g. 100x100) can exceed the per-block budget; use a
  coarser grid or a smaller `leaf_size` until the global-atomic fallback lands.

## D029 — Role order of a self-pair in the forward (fixed)

`pair_convention="unique"` counts each unordered pair once, and the roles are
`(query, source) = (smaller input index, larger input index)` (D010).  The
backward pass always implemented that rule, but the **CUDA forward** picked the
roles from the *tree* order instead: the pair weight was `wq[i]*ws[j]` with
`i` the smaller *sorted* index.

* With `wq == ws` the value is unchanged (the product is symmetric), so every
  count-based oracle still matched and the bug only showed up in the adjoint of
  a self-correlation: the analytic gradient no longer matched a central
  difference of the counts (it disagreed by up to a factor of ~4 on the test
  cloud), and the forward returned a tree-permutation-dependent answer when
  `wq != ws`.
* The forward now canonicalises the roles exactly like the backward (weights,
  `d` sign and the two positions for the LOS/multipole kernels).  The CPU
  mirror does the same, including in the `rp_pi` and soft-multipole branches.
* The hard/multipole counts are bit-identical to before for `wq == ws`, so no
  benchmark or oracle table changed; only the asymmetric-weight forward and the
  self-query weight gradient changed (both are now correct and match finite
  differences to ~1e-10).


## D030 — Soft angular `theta` and projected `(rp, pi)`

* **No external oracle.**  cucount's anisotropic frontend is hard-only and
  pyfcfc's soft kernel is softmax-normalised with its own temperature
  convention, so these kernels are validated against an independent
  ordered-pair NumPy reference and central finite differences
  (`tests/test_soft_anisotropic.py`), not against cucount/pyfcfc.
* **Width-scaled per axis.**  Gaussian soft weights use
  `sigma_b = soft_alpha * (e_{b+1} - e_b)` on each soft axis (theta in
  degrees; the kernel converts to radians), taps `w >= 1e-13`, truncated to
  the bin range.  `soft_alpha = 0.5` is the default.  For `(rp, pi)` the
  Gaussian weight is the product of the two per-axis quadratics; the
  traversal window is `hypot(rp_max, |pi|_max)`.
* **Softmax needs centre grids.**  `mode="softmax"` takes `bin_centers` and
  bin widths from the centres; for `(rp, pi)` both axes must be softmax and
  the second axis is passed as `bin_edges2` (centres).  Softmax normalises
  the weights per soft axis (matching pyfcfc's separable softmax product).
  `soft_axes` (`"rp"`/`"pi"`/`"both"`) selects which Gaussian axes are soft;
  softmax with `soft_axes != "both"` raises `NotImplementedError`.
* **128-bin cap per soft axis.**  A soft axis may have at most 128 bins
  (hard axes are unbounded); beyond that the tap windows are too wide and
  the request raises `RadiusConfigError` instead of silently truncating.
* **No soft padding.**  `soft_pad` is rejected for `theta` and `(rp, pi)`;
  the cucount continuation padding applies to the isotropic `s` axis only.
* **Position gradients.**  The soft theta and `(rp, pi)` kernels return
  analytic position cotangents (chord reduction `dr/dtheta` for theta; product
  rule through `drp/dr` and `dpi` for projections), checked by finite
  differences.  Self-correlations are symmetrised with weight `0.5` per
  orientation, matching D028.


## D031 — `(s, mu)` binning, pair selections and sky positions

* **`mu` axis.**  `BinAttrs(s=edges, mu=(mu_edges, los))` bins `s` and
  `mu = (s_sep . u) / s` on the same `los`; the `mu` edges must lie inside
  `[-1, 1]` and the result is a `Count2(coords=['s', 'mu'])`.  `mu` is hard
  only (soft kernels cover `s`, `theta`, `(rp, pi)`), and it cannot be combined
  with a `pole`, `theta` or `(rp, pi)`.  As with all hard axes the bin
  assignment is piecewise constant in the positions, so position gradients are
  zero and the weight gradients are exact; an autocorrelation stores half in
  each orientation (D028).  The same orientation convention is used by the
  multipoles (`mu = (s - q) . u / |s - q|`), so odd `ell` cross-correlations
  match cucount's sign as well as even ones.
* **Selections.**  `SelectionAttrs(s=(smin, smax), theta=(tmin, tmax))` is
  inclusive on both bounds and combines with AND.  `s` is the wrapped pair
  separation; `theta` is the opening angle in *degrees* between the stored
  position vectors (like the local-LOS convention, no periodic image), so it
  is meant for unit-vector/sky catalogues.  Selections are applied per pair
  inside the kernels, which keeps their cost on the traversal path and leaves
  the adjoint exact (the selection predicate is piecewise constant in the
  positions); they do not alter the normalisation or the doubling convention.
* **Sky tables.**  `Particles(positions_type=...)` accepts `rdd`
  `(RA, Dec, distance)` in degrees and `rd` `(RA, Dec)`, converting to
  Cartesian once at construction.  This is a convenience wrapper only: the
  histogram stays in Cartesian coordinates and remains differentiable through
  the conversion.  Unknown `positions_type` values raise.


## D032 — Rectangular periodic boxes

* **Per-axis minimum image.**  `boxsize` may be a positive scalar or three
  positive sides; distances use the componentwise minimum image.  The
  traversal prunes with per-axis gaps.  The former `r_max < min(boxsize)/2`
  gate was lifted in D033 after the cucount probe showed no such limit.
  `periodic=False` stores zero sides (no wrap) per axis.
* **Single-image fast path** remains available per leaf rectangle; its shift
  is chosen independently on each axis and a mixed periodic/aperiodic box
  simply shifts only the periodic axes.  Results are bit-identical to the
  per-pair minimum-image path.
* **Anisotropic frontend.**  `MeshAttrs` accepts three unequal sides; the
  count2/count3 limits documented in `docs/lsstypes.md` are narrowed
  accordingly.

## D033 — Periodic convention at and beyond `r_max >= L/2` (M9.4)

Oracle probe (`cucount.jax.count2`, float64, N = 1..8, `L = 2` and
rectangular boxes, `r_max` = 3.1 > L/2): cucount wraps each pair displacement
once per axis (`d -= L * round(d / L)`) and bins that single minimum-image
distance.  It does **not** enumerate additional images `k*L` even when they
fall inside `r_max`; nonzero self-images `i == i + nL` are never counted.
Self-correlations are ordered (`N^2` entries, so each distinct pair appears
twice, and coincident/diagonal separation 0 contributes only if the first bin
includes 0); jzradius's `pair_convention="unique"` remains half of that
ordered count.  Non-periodic callers use the raw displacement.

Decision: mirror cucount exactly and **lift the old `r_max < L/2`
validation**.  The kernels already use the per-axis minimum-image arithmetic,
so accepting `r_max >= L/2` admits minimum-image separations up to the box
half-diagonal with no extra-image enumeration; bins beyond the half-diagonal
simply stay empty.  Pinned by `tests/test_multi_image.py` (cubic and
rectangular boxes, self/cross, multipoles, float32) and
`tests/test_box_geometry.py`.
Classification: ORACLE_CONVENTION / CORRECTNESS.


## D034 — Jackknife split counts (M10.3)

* **Contract.** `Particles(splits=labels)` (integer labels in
  `[0, nsplits)`) with `spattrs=SplitAttrs(mode="jackknife", nsplits=N)`
  returns an `lsstypes.Count2Jackknife` (or a `Count2Jackknife` of
  `Count2Poles` when a pole axis is present) with `ii`, `ij` and `ji` blocks
  keyed by realisation `0..N-1`.  Labels are required on both catalogues for
  cross counts and are stored as an index column; unsplit calls are unchanged.
* **Kernel blocks.** The raw output is `3*N` blocks of histogram cells:
  same-split directed pairs contribute to block `split_q` (`ii`); different
  split pairs contribute to `N + split_q` (`ij`) and `2*N + split_s` (`ji`).
  jzradius enumerates each unordered pair once, so the `ii` block already
  excludes diagonal/self pairs and the frontend does not double it; the
  backward mirrors block routing, giving exact weight and position gradients.
* **Norms and attrs.** Per-realisation `ii` norm is autocorrelation
  `(sum w_s)^2 - sum w_s^2`, `ij` is `sum wq_s * sum ws_not_s`, `ji` is
  `sum wq_not_s * sum ws_s`; `attrs['wsum']` records the corresponding masked
  query/source weight sums, matching cucount.  Soft counts reject splits with
  `NotImplementedError` (cucount's soft kernel does not serve splits).
  Pinned by `tests/test_jackknife.py` against `cucount.types.count2` and raw
  block partition checks.
Classification: ORACLE_PARITY / FRONTEND.
