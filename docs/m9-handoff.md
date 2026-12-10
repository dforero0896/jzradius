# M9 / Rev 4 handoff — state of play and next GPU tasks

Written 2026-10-26 while the GPU partition was unresponsive (jobs sat in `R` with
no output for 6+ minutes; see "Cluster notes"). Nothing below was measured on a
healthy GPU, so no performance claim should be quoted from this page.

**Superseded by `PLAN_ADDENDUM_REV4.md` + `docs/validation-plan.md`.** The
"not yet validated on GPU" state below is still true of the plane path as of
this writing: the only recorded runs since are "CPU 253 passed, GPU 14 passed",
which is a subset, not the suite (see Task 2 and V2 in the validation plan).

## Where the code stands

* `HEAD = add31b2` (packaging) on top of `92fa78d`; the Rev 4 work is
  **uncommitted** in the working tree.
* Working tree (uncommitted) contains the plane-native work: the single
  `jzradius_traverse` op (`src/cuda/jzradius_traverse.{cuh,cu}`,
  `src/cpu/jzradius_traverse_cpu.cpp`), the `ffi.traverse`/`traverse_cross`
  bindings, the production switch in `jzradius/histogram.py` (GPU uses
  `jztree_planes` with `coarse_fac=4, stop_coarsen=1`), sentinel padding of the
  interaction list, `jzradius/cpu_path.py` (the host mirror, D019), hard mode
  (D017), the traced NaN failure contract (D016), `tests/test_traverse_planes.py`
  (green on CPU), `tests/test_jit_path.py`, `tests/test_plane_parity.py`,
  `tests/test_hard_gradients.py`, `tests/test_production_hygiene.py`.
* CPU suite state for this tree: not re-run since the plane switch (the last
  recorded full CPU run was `303 passed, 4 skipped` on the M9.1 tree). See V1.
* **Not yet validated on GPU**: the plane path's numerics (histogram + gradients
  + hard mode), the jit path, and its timing. The previous attempt died in the
  cluster, not in the code.
* The shared-memory G4 optimisation is now implemented in `jzradius_cuda.cu`
  (one arithmetic header, `max_leaf_size` plumbing, source-leaf staging,
  per-block histogram, shared cotangent for backward). The duplicate draft
  files have been removed.
* Environment caveat that gates everything: the `.so` artifacts in
  `jzradius/_libs` register against jax 0.11.2 but **fail to register against
  the locked jaxlib 0.10.2** (handler ABI 0.4 vs 0.3). Resolve in V0 before
  trusting any measurement; `docs/environment_lock.md` has the table.

## Task 1 — measure the kernel (decides when G4 happens)

`benchmarks/components.json` says `forward_kernel_s = 2.7 ms` at N=1e5, which
cannot be right for ~6e7 candidate pairs and ~2.6e6 accepted pairs × 2·`n_bins`
`exp` calls. Suspect that field timed the asynchronous launch, not the kernel.

`scratch/kernel_timer.py` (outside the repo) isolates it: the `ffi` call is
wrapped in `jax.jit`, 20 calls are queued and one `block_until_ready()` amortises
launch overhead, a single-sync median is reported beside it, and candidate counts
are summed from the interaction list so the arithmetic floor is visible.

```
cd /home/dforero/coder/jzradius_dev
NOBUILD=1 srun -p gpu --gres=gpu:1 -n1 -t 0:20:00 \
  scratch/run_gpu.sh /home/dforero/coder/jzradius_dev/jzradius timer
```

The runner copies the repo to node-local `/tmp` (D003), rebuilds only when
`NOBUILD` is unset, and mirrors stdout to `jzradius/gpulog.txt`. Both `.so`
artifacts were rebuilt on the login node at 16:44 (sm_80/86/89/90), so
`NOBUILD=1` is correct as long as the sources do not change.

Decision rule — G4 is worth doing **now** only if the forward+backward kernels
are a large share of the ~0.31 s wall time at N=1e5. If they come out at a few
tens of ms (the expected answer), G4 stays queued behind Task 3, because the
remaining wall time is host-side jztree tree construction plus Python dispatch.

## Task 2 — validate the plane path on GPU

```
NOBUILD=1 srun -p gpu --gres=gpu:1 -n1 -t 0:25:00 \
  scratch/run_gpu.sh /home/dforero/coder/jzradius_dev/jzradius validate
```

`scratch/plane_validate.py` compares the public API against the pyfcfc
hard-count / soft-adjoint oracles (value, position gradients, weight gradients)
at N=500/2000,
then times N=1e4/1e5 and reports `len(_TREE_FALLBACKS)` so a silent fall back to
the naive tree cannot be mistaken for the plane path. Then the full suite:

```
NOBUILD=1 srun -p gpu --gres=gpu:1 -n1 -t 0:40:00 \
  scratch/run_gpu.sh /home/dforero/coder/jzradius_dev/jzradius pytest
```

Expect `JAX_PLATFORMS=cuda,cpu` inside the runner (part of the suite uses
`jax.io_callback`, which needs a CPU platform registered). GPU totals last
measured on a healthy A30: 293 passed, 1 skipped; they must not regress.

## Task 3 — host path first (highest value)

`build_tree_hierarchy` alone was 120–160 ms at N=1e5, i.e. about half the wall
clock, and no kernel work touches it. Addendum T1/T4 (plane-native traversal
already done) plus a `histogram_from_tree` entry point that accepts a
pre-built plane set would remove it. Do this before G4 unless Task 1 says the
kernels are dominant.

## Task 4 — shared-memory G4 (completed)

The shared-memory path is implemented in `src/cuda/jzradius_cuda.cu`:

* one `Params`/arithmetic header (`jzradius_kernels.cuh`), with
  `max_leaf_size` carried through `ffi.build_params`, `_attrs`, both FFI
  bindings, and `histogram.py`;
* source positions, source weights, original indices (and, for backward, the
  output cotangent) staged in shared memory once per leaf rectangle;
* forward accumulates into a per-block shared histogram and flushes one global
  atomic per bin; hard mode uses the same shared path;
* backward caches `g[b]` in shared memory and keeps position/weight cotangents
  on the existing global atomics;
* an oversized source leaf falls back to global reads instead of overflowing
  shared memory, and the launcher validates `max_leaf_size >= 1` and returns an
  FFI error if the dynamic shared-memory limit cannot be configured.

Verification: CPU 253 passed, GPU 14 passed. The old duplicate draft files
(`jzradius_cuda_shared.cu`, `jzradius_kernels_shared.cuh`) were removed.

Remaining cheap wins: compute `pair_norm` and `bin_weight` with a single `exp`
per bin, and replace shared-`double` histogram atomics with a warp-level
reduction if profiling shows that is the bottleneck.

## Cluster notes

* Symptom of the current outage: `squeue` shows `R` with growing `TIME`, but
  `gpulog.txt` only ever contains the `== timer` banner — no Python output at
  all, i.e. the stall is before/inside `import jax` (same signature as D003).
  Cancel rather than wait; earlier attempts burned 700 s and a 25 min wall clock
  with zero output.
* Always run on node-local `/tmp` via `scratch/run_gpu.sh`; never time anything
  from `/home` (NFS).
* `scancel -u dforero` clears stragglers; check `squeue` before starting a new
  attempt so a zombie step does not shadow your job on the same node.

## Housekeeping

`gpulog.txt`, `plane_validate.py` and `run_gpu.sh` leaked into the repo root
(untrusted scratch copies). Delete or gitignore them before the next commit.
