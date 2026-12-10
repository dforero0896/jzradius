# Validation plan — Rev 4 (GPU-resident tree, traversal, counting)

This is the procedure that turns "the code exists" (see `STATUS.md`) into
"gates met, with artifacts". Every step names the command, the pass condition,
and the file where the evidence goes. No number or claim is promoted into
`STATUS.md` / `README.md` / `docs/benchmarks.md` without the artifact this step
produces.

Normative source: `PLAN_ADDENDUM_REV4.md` §5 (acceptance gates) and §7
(definition of done). Deviations found while validating go to
`docs/discrepancies.md` as D020+.

## 0. Known blockers (measured, not hypothetical)

| # | Blocker | Evidence | Resolves in |
|---|---|---|---|
| B1 | The artifacts in `jzradius/_libs` do **not** register under the locked jaxlib 0.10.2: `XLA FFI handler registration ... handler's API version (0.4) is incompatible with the framework's API version (0.3)`. They do register under jax 0.11.2. | probed 2026-12-07, both `.so`, table in `docs/environment_lock.md` | V0 |
| B2 | Cluster rule: `webjax` (jaxlib 0.10.2) is banned for GPU jobs (~500x scatter-add regression, `~/coder/holi-refactor/docs/reports/GPU_SLOWNESS_REPORT.md` §10.2). Our backward rule scatters with `zeros.at[perm].add`, i.e. it is exactly that operation. | same | V0 |
| B3 | `scratch/run_gpu.sh` hardcodes `.venv` → `webjax` python and the clone's `PYTHONPATH`; it cannot run a different interpreter without editing. | `scratch/run_gpu.sh:5-7` | V0 |
| B4 | The GPU jit path needs the **uncommitted** jztree patch (`disabled_raise_if`, `../jztree/src/jztree/jax_ext.py:184`). A released wheel has no such symbol and `histogram.py` reports it as "GPU plane traversal unavailable". | D015 | V0 |
| B5 | A previous GPU run of this suite died with `CUDA_ERROR_ILLEGAL_ADDRESS` (`scratch/gpu_m9.log`, 2026-10-27, M9.1 tree). The shared-memory kernels and the traversal scratch allocator are new since; a memory bug would show up as a late, unrelated failure. | `scratch/gpu_m9.log` tail | V2 (sanitizer) |
| B6 | `/home` is NFS: never time or run from it; use node-local `/tmp` via the runner (D003). Cold `import jax` on a GPU node costs 126–200 s. | `GPU_SLOWNESS_REPORT.md` §10.4 | all V-steps |

## V0 — Environment decision (prerequisite; nothing else is trustworthy before it)

**Resolved 2026-12-07:** the artifacts in `jzradius/_libs` were stale (built by a
jax 0.11.2 interpreter). Rebuilt inside the locked interpreter
(`build_ext.py`, nvcc 12.3, jaxlib 0.10.2 headers) both register and the CPU
suite is green (V1). `libjzradius_cuda.so` exports
`JzRadiusForward/Backward/NodeBounds/Work/Traverse/TraverseCross` for
sm_80/86/89/90. Remaining V0 consequence for **timings only**: jaxlib 0.10.2 is
banned for GPU jobs by the cluster rule (B2), so V3 runs the scatter probe first.

Decide the single (python, jax, jaxlib, nvcc, jztree) tuple Rev 4 is validated
against, and make the artifacts and the lock agree.

1. Inventory the candidates:

   ```bash
   cd /home/dforero/coder/jzradius_dev
   for py in .venv/bin/python \
             /home/dforero/coder/holi-refactor/_jax_gpu_probe/venvs/jax0112/bin/python; do
     echo "== $py"; $py -c "import sys,jax;print(sys.version.split()[0], jax.__version__)"
   done
   ```

2. For the chosen interpreter, rebuild **both** artifacts in it and prove the
   registration works (this is the only reliable ABI test):

   ```bash
   module load cuda/12.3
   PYTHONPATH=$PWD $py scripts/build_ext.py --force --out /tmp/jzlibs
   PYTHONPATH=$PWD:$PWD/jztree/src JAX_PLATFORMS=cpu $py -c "
   from jzradius import ffi; ffi._load('cpu'); print('cpu ok')"
   ```

3. Confirm jztree imports from the patched clone and that `disabled_raise_if`
   exists in *that* interpreter's jztree (B4):

   ```bash
   JZTREE_SKIP_JAX_CUDA_CHECK=1 $py -c "
   import sys; sys.path.insert(0,'jztree/src')
   import jztree, jztree.jax_ext as J; print(jztree.__file__, hasattr(J,'disabled_raise_if'))"
   ```

   If it prints `False`, the jit path is untestable until the patch is committed
   to the clone (or upstreamed): do that first, record the commit in
   `docs/environment_lock.md`.

4. Parameterise `scratch/run_gpu.sh`: replace the hardcoded `V`, `W`, `PY` with
   `${JZR_PY}`, `${JZR_SITE}` (defaulting to today's values) so one runner drives
   whichever interpreter V0 chose (B3).

**Pass:** step 2 prints `cpu ok` and the CUDA artifact loads under the same
jaxlib; step 3 prints `True`.
**Record:** rewrite the `## FFI ABI pairing` and `## JAX / Python` tables in
`docs/environment_lock.md` with the chosen tuple, and note the jztree commit.
**Time:** ~20 min login node. **Side effects:** rebuilds `jzradius/_libs/*.so`.

## V1 — CPU mirror, full suite (correctness without a device)

**DONE, re-verified 2026-12-08: 388 collected, 364 passed, 24 skipped, 0 failed, 100.5 s**
(`--junit-xml` counts in `STATUS.md`). All 24 skips are `requires a CUDA GPU
backend` (D020 fixed the missing hook); no skip is an optional-dependency skip,
so `test_phase_o_gate.py` (24), `test_hard_mode.py` (5),
`test_oracle_pyfcfc.py` (8) and `test_external_pyfcfc.py` (5) really ran: Gate O
is validated on the mirror. `test_hard_gradients.py` (5),
`test_production_hygiene.py` (11 of 12) and `test_traverse_planes.py` (16) are
green, which is what pins D016/D017/C1 without a device.

The CPU build is a real gate of its own: `src/cpu/*.cpp` compile the *same*
`jzradius_kernels.cuh` / `jzradius_traverse.cuh` the GPU uses, so pair arithmetic,
bin conventions, the traversal control flow and the VJP are all checked here.

```bash
cd /home/dforero/coder/jzradius_dev
V=.venv/lib/python3.11/site-packages; W=/home/dforero/miniconda3/envs/webjax/lib/python3.11/site-packages
env PYTHONPATH="$PWD/jzradius:$V:$W:$PWD/.pyfcfc_site" JAX_PLATFORMS=cpu \
  jzradius/.venv/bin/python -S -m pytest jzradius/tests -p no:randomly -q
```

Run in tiers first, because `pyproject.toml` sets `--maxfail=3` and a cascade
hides the rest:

```bash
jzradius/.venv/bin/python jzradius/scripts/run_unit.py         # not gpu, not slow, <= 300 s
jzradius/.venv/bin/python jzradius/scripts/run_integration.py  # integration, <= 900 s
```

**Pass conditions**

- zero failures, zero errors;
- the Rev 4 additions actually ran (not skipped): `test_traverse_planes.py`
  (11 checks, 16 collected with parametrization), `test_hard_gradients.py` (5),
  `test_production_hygiene.py` (11 of 12 collected on CPU; the 12th is
  GPU-marked), `test_hard_mode.py` + `test_phase_o_gate.py` +
  `test_oracle_pyfcfc.py` (with `.pyfcfc_site` on the path — if these skip, the
  oracle gate is *not* validated, so re-run with pyfcfc importable and record the
  count);
- `test_ffi_backward.py::test_jit_grad_follows_the_backend` takes its CPU branch.

**Record in `STATUS.md`:** exact pass/skip counts, pytest version, the tier
runtime. Expected order of magnitude: ~330 collected, ~4 skipped.
**Failure playbook:** a `test_production_hygiene` failure means the production
modules regressed toward host work (that test is the gate, fix the code, not the
test); a `test_traverse_planes` numeric failure is a shared-header change that
broke CUDA and CPU together.

## V2 — GPU correctness (the gate Rev 4 is actually about)

**DONE 2026-12-08 — full GPU suite green.** Three tiers, run separately because
the whole suite does not fit one phase on jaxlib 0.10.2:

| tier | result | artifact |
|---|---|---|
| validate driver (15 gates) | `SUMMARY pass=15 fail=0` | `logs/v2d/validate.log` |
| `-m slow` (pyfcfc oracles) | 42 passed, 0 failed | `logs/v2e/slow.log` |
| `-m "not slow"` | 346 passed, exit 0, no failures | `logs/v2f/broad.log` |
| `compute-sanitizer memcheck` | `ERROR SUMMARY: 0 errors` | `logs/v2e/sanitizer.log` |

346 + 42 = 388, identical to the CPU collection, so no module silently dropped.
Note for future runs: passing explicit test files *after* the `pytest` mode of
`run_gpu.sh` appends them to its own `tests/` argument, which selects everything
twice and makes a 25-minute tier take 40+ -- use `-m` selection instead.

**Oracle tier: DONE 2026-12-07 -- 42 passed, 0 failed** on device
(`logs/v2e/slow.log`): `test_phase_o_gate.py` (24, including N=10 000 self and
cross, weighted and unweighted, uniform and clustered), `test_hard_mode.py` (5),
`test_external_pyfcfc.py` (5), `test_oracle_pyfcfc.py` (8). Gate O is therefore
validated **on the GPU**, not only on the mirror -- which is what item 1 above
exists to guarantee.

**Sanitizer: DONE -- `ERROR SUMMARY: 0 errors`** for
`test_traverse_planes.py` + `test_plane_parity.py` under
`/usr/local/cuda-12.3/bin/compute-sanitizer --tool memcheck`
(`logs/v2e/sanitizer.log`), i.e. no invalid `__shared__` write, no OOB in the
traversal scratch or the padded interaction list. One test failed in that run,
which was my own oracle's orientation bug (see the correction in D025), not a
memory fault.

**Validate driver: DONE 2026-12-07 -- `SUMMARY pass=15 fail=0`** on an L40S
(`logs/v2d/validate.log`): abi, backend, fallbacks (0), eager values/grads (self
+ cross), jit values/grads (rel 0.0 to 2.0e-16), `jaxpr_clean`, pyfcfc hard
counts (`max diff = 0.000e+00` of 1950), pyfcfc soft counts 3.7e-16 / grads
2.2e-15, `poison`, `determinism`. Remaining V2 evidence is the full-suite tier.

**Harness prerequisites, learned the hard way (2026-12-07 runs):**

1. `.pyfcfc_site` must be on `PYTHONPATH` inside the allocation, or every
   `importorskip("pyfcfc")` module silently drops out of collection and the run
   reports green while Gate O was never executed. Symptom: ~347 collected on the
   GPU vs ~386 on CPU. Fixed in `scratch/run_gpu.sh` (`$PYFCFC`).
2. `pyproject.toml` sets `--maxfail=3`, which truncates a device run at the first
   unrelated failure. Pass `--maxfail=60` for validation runs.
3. `scratch/run_gpu.sh` truncates `gpulog.txt` on every invocation, so chaining
   phases in one allocation loses all but the last log. `tee` each phase to
   `logs/v2/<phase>.log` on the workspace, and run correctness phases separately
   from timing phases (the first N=1e5 timing loop ate a 2000 s budget).
4. The runner has a `sh` mode for commands that are not the interpreter itself
   (needed for `compute-sanitizer`, which wraps python).
5. My own background shell timeouts must exceed the allocation: a 120 s tool
   timeout killed the first attempt at cold start (cold `import jax` here is
   126–200 s), producing an empty log that looked like a hang.
6. `sh` mode must pin `PATH` to the venv's bin. The inherited login PATH starts
   with another user's miniconda, so a bare `python` runs a foreign interpreter
   whose numpy is broken ("No module named 'numpy._core._multiarray_umath'").
   That invalidated an entire sanitizer phase before it was diagnosed: any new
   mode should assert `python -c "import numpy; print(numpy.__file__)"` first.
7. A full GPU suite does not fit one 40-minute phase on this environment, because
   eager dispatch is expensive on jaxlib 0.10.2: split `-m "not slow"` from
   `-m "slow"` rather than only raising the timeout.
8. `compute-sanitizer` is not on `PATH` on the compute nodes; use
   `/usr/local/cuda-12.3/bin/compute-sanitizer`, and note that a process which
   exits before any CUDA call reports "Target application terminated before
   first instrumented API call" -- that is a diagnostic, not a failure.

One allocation, node-local copy, everything in it (B6). `-t 1:59:00`: cold start
~3 min, validate ~10 min, suite ~25 min, sanitizer ~20 min.

```bash
cd /home/dforero/coder/jzradius_dev
sinfo -p gpu -N -o "%N %G %t %C"          # pick a healthy node, never assume
squeue -p gpu | head                       # no zombie step of your own on that node
srun -p gpu --gpus=a30:1 -w gn02 -n1 -c8 -t 1:00:00 --mem=32G \
  timeout 3300 scratch/run_gpu.sh $PWD/jzradius validate
```

Then, in the same allocation shape (a second `srun`, `NOBUILD=1`):

```bash
NOBUILD=1 srun -p gpu --gpus=a30:1 -w gn02 -n1 -c8 -t 1:00:00 --mem=32G \
  timeout 3300 scratch/run_gpu.sh $PWD/jzradius pytest
```

**Pass conditions**

*validate driver* (`scratch/plane_validate.py`, greppable one line per gate):
`abi`, `backend`, `fallbacks` (0), `eager_value`, `eager_grad`, `jit_value`,
`jit_grad`, `jaxpr_clean`, `hard_counts`, `soft_pyfcfc`, `poison`,
`determinism` → `SUMMARY ... fail=0`.

*full suite* (`pytest tests -q`, `JAX_PLATFORMS=cuda,cpu`): zero failures, and
specifically the GPU-only files green: `test_jit_path.py` (13),
`test_plane_parity.py` (4), `test_integration.py`,
`test_production_hygiene.py::test_gpu_path_never_calls_the_host_tree_builder`,
`test_tree_adapter.py`'s jztree case, `test_device_workitems.py`'s CUDA case.

**Gate → test mapping (Rev 4 §5)**

| Gate | Test | Pass condition |
|---|---|---|
| Oracle — hard | `test_phase_o_gate.py`, `test_hard_mode.py` | exact counts (`atol=0`, `rtol<=1e-12` weighted) at N=220/2e3/1e4, self+cross, weighted+unweighted |
| Oracle — soft | `test_external_pyfcfc.py` | counts ≤1e-12, grads ≤1e-11 relative |
| GPU residency | `test_jit_path.py::test_jitted_*_has_no_host_callbacks`, driver `jaxpr_clean`, `test_production_hygiene.py`, driver `fallbacks` | no host callback in jaxpr, no untagged device read, 0 host-tree fallbacks |
| Jit | `test_jit_path.py`, driver `jit_*` | jit == eager, values 1e-12 / grads 1e-10 |
| Traversal | `test_plane_parity.py` | same accepted pair set as the old op and brute force; byte-identical across repeats |
| Shared memory | V3 + `test_ffi_*` green on device | no numeric regression vs M9.1 baseline; kernel time recorded |
| Overflow | `test_jit_path.py` poison cases, driver `poison` | eager raises; traced → NaN; never a truncated count |

**Memory-error sub-step (B5).** The new kernels allocate dynamic shared memory
and per-call `cudaMallocAsync` scratch; an out-of-bounds write can surface
hundreds of tests later as `CUDA_ERROR_ILLEGAL_ADDRESS`. Run the sanitizer on
the device tests only:

```bash
NOBUILD=1 srun -p gpu --gpus=a30:1 -w gn02 -n1 -c8 -t 1:00:00 --mem=32G \
  timeout 3300 scratch/run_gpu.sh $PWD/jzradius script \
  -c "compute-sanitizer --tool memcheck --error-exitcode 9 \
      python -m pytest tests/test_traverse_planes.py tests/test_jit_path.py \
      tests/test_plane_parity.py tests/test_hard_gradients.py -p no:randomly -q"
```

**Pass:** `ERROR SUMMARY: 0 errors`. Any `Invalid __shared__ write` or
`Invalid write` points at `shared_bytes`/`configure_shared_memory` sizing in
`src/cuda/jzradius_cuda.cu` or the frontier/scan capacities in
`jzradius_traverse.cu` — fix before taking any timing number, because a sanitizer
failure invalidates V3 as well.
**Record:** `jzradius/gpulog.txt` (the runner mirrors it into the repo), plus the
counts and device/driver line in `STATUS.md`.

## V3 — Performance (Rev 4 Gate B, performance gate, C3)

**DONE 2026-12-08** (`benchmarks/components.json`, `logs/v3c/`, table in
`docs/benchmarks.md`). Outcomes: jit removes 93-99% of the eager wall (host-share
gate met on the jitted path); the leaf kernels are now 63-79% of jitted forward
time, so further optimization moves into the kernels; and the M9.1 kernel baseline
(2.7 ms) turns out to have been an async-launch artifact, which makes Gate B's
kernel before/after **undetermined** rather than passed. The scatter probe cleared
the jaxlib concern. `work_cap` padding was measured to cost <= 0.4 ms, refuting
the hypothesis recorded below and since corrected in the benchmarks doc.

**Preflight: RUN 2026-12-08, and it cleared the environment concern.** jaxlib
0.10.2's scatter regression is collision-dependent, and jzradius does not have
collisions. Measured on gn01 (L40S, same probe the cluster rule is based on):

| probe | time | ns/element |
|---|---|---|
| `scatter unique` (3 000 000 distinct bins) | 0.11 ms | **0.04** |
| `scatter cyclic57` | 1181.65 ms | 393.88 |
| `scatter random57` | 1621.75 ms | 540.58 |
| `histogram 57 bins` | 1751.75 ms | 583.92 |
| `rfftn 256^3` (node sanity anchor) | 1.47 ms | -- |

The pathological figures are scatters into ~57 bins, i.e. many updates per index.
Our backward ends with `jnp.zeros_like(q_sorted).at[perm_q].add(gq_s)` where
`perm_q` is a **permutation**: every output index is written exactly once, which is
the `unique` row (0.04 ns/element, ~10 000x faster than the cyclic case). The
345+ ns/element threshold that normally means "apply §9.4" therefore does *not*
apply here, and V3 wall times taken under the locked jax 0.10.2 are measurements
of jzradius rather than of the jaxlib defect. (The node itself is healthy: the
`rfftn` anchor is inside the 2.4-3.1 ms band the report quotes for A40/L40S, and
1.47 ms on an L40S is better than that.)

This supersedes the earlier concern that V3 would need a jax 0.11.2 migration to
be interpretable. Run the probe again after any jaxlib change:

```bash
srun -p gpu --gpus=l40s:1 -w gn01 -n1 -c8 -t 0:15:00 --mem=32G \
  env -u XLA_FLAGS /home/dforero/coder/jzradius_dev/.venv/bin/python -u \
  /home/dforero/coder/holi-refactor/tests/probes/scatter_probe.py --n 3000000
```

`scatter cyclic57` ≈ 0.2–0.6 ns/element → fine; ≈ 345+ ns/element → the timings
below are floor-limited by jaxlib, and that must be stated in
`docs/benchmarks.md` (or the environment moved to jax 0.11.2 and V0/V1/V2
re-run there) instead of being reported as a jzradius property.

`scripts/bench_components.py` was rewritten for the plane path; the M9.1 tree it
previously produced is still the historical "before" column.

```bash
cd /home/dforero/coder/jzradius_dev
git -C jzradius mv benchmarks/components.json benchmarks/components_m9.1.json  # archive first
NOBUILD=1 srun -p gpu --gpus=a40:1 -w gn04 -n1 -c8 -t 1:00:00 --mem=32G \
  timeout 3300 scratch/run_gpu.sh $PWD/jzradius script \
  scripts/bench_components.py --n 10000 50000 100000 --repeats 5 \
  --out benchmarks/components.json
```

**Measurement corrections made during V3, all of them my own instrumentation,
not the library.** Each produced a number that looked like a finding:

1. *Warm up both paths.* The first probe timed the first eager call after a jit
   compile: `eager_fwd = 14.3 s` vs `jit_fwd = 0.003 s`, with `eager_grad <
   eager_fwd` -- impossible unless tracing dominates. Fixed by warming each
   callable before its median, and by making every timing wrapper a zero-arg
   closure over a function that actually uses its argument (the first version
   differentiated a `loss(p)` that ignored `p`, which yields either a TypeError
   or an all-zero gradient).
2. *Time kernels over the rows that carry work.* `ffi.forward` launches
   `grid(work_cap)` and early-exits on `-1` sentinels, so timing the padded list
   measures empty blocks: at N=1e5 it reported 34.5 ms against M9.1's 2.7 ms and
   made the shared-memory change look like a 13x **regression**, when the leaf
   loop was never what was being measured. V3 now records `forward_kernel_s`
   (real rows, the Gate B number) and `forward_kernel_padded_s` separately; the
   difference is the padding waste, which is a genuine optimization target
   (`work_cap` is a capacity, not a row count) rather than a kernel cost.
3. *Do not call a subtracted eager stage a host fraction.* The original
   `host_frac = 1 - (tree_build + traverse + fwd)/wall_fwd` used standalone eager
   stage timings, which each carry their own Python dispatch, so the sum exceeded
   the whole call and produced **-81%** at N=1e5. The metric is now
   `host_frac_jit = 1 - (jit_tree_traverse + forward_kernel)/jit_fwd`, i.e. what
   the single traced forward spends outside its own staged device programs, and
   the old value is kept under `host_frac_legacy` for continuity only.
4. *Verify the scatter assumption before blaming jaxlib* (item above): the
   cluster's 0.10.2 ban is about collision-heavy scatters, and our permutation
   scatter is the fast case.

**Pass / record conditions**

- every case has `traverse_status = 0` and `tree_fallbacks = 0` (an overflowed
  or host-fallback run is not a measurement);
- `bwd/fwd ≤ 2.0` (M9.1: 1.01–1.08 — must not regress);
- **host fraction ≤ 5% at N=1e5** (M9.1: 44.7%). If it is still >5%, break the
  remainder down (python dispatch vs `jnp.take` vs `ffi_call`) and record it as
  D020 rather than quietly relabel the target;
- Gate B: kernel and wall time before/after shared memory vs
  `benchmarks/components_m9.1.json` (0.7 ms fwd kernel / 0.162 s wall at 1e4,
  2.7 ms / 0.310 s at 1e5). Neutral is acceptable per Rev 4 ("measured
  improvement or documented neutral, no regression") — a regression is a
  blocker;
- `jit_speedup_fwd` reported for every N (this is the jit-vs-eager row C3 asks
  for), plus the leaf-size sensitivity `--leaf-size 16/32/64` on the largest N,
  since `max_leaf_size` now also sizes the shared-memory staging buffer.

**Record:** `benchmarks/components.json` + the table in `docs/benchmarks.md`
("Rev 4 component breakdown"), including GPU model, driver, `jax.__version__`,
`host`, `cwd`, and the git describe string the script writes.
**Discipline (`GPU_SLOWNESS_REPORT.md` §10.5):** warm-up call discarded,
`block_until_ready` around each device segment, median of ≥5, and never a timing
run from NFS.

## V4 — Documentation and release hygiene (Rev 4 C2 tail)

- `STATUS.md`: replace the "not yet run" markers with the V1/V2/V3 artifacts;
  the milestone table rows A6/B/C3 flip to PASS only on evidence.
- `docs/limitations.md` §Verification status: same numbers, no others.
- `README.md`: the test-count sentence may quote a count only after V1/V2.
- `docs/discrepancies.md`: D015–D019 are written; add whatever V0–V3 turns up.
- Commit: the whole Rev 4 tree is still uncommitted. Split as
  (1) traversal op + ffi + cpu_path/histogram restructure + hard mode,
  (2) tests, (3) docs/benchmarks, and tag `v1.1.0.dev1`.
- `jztree`: commit or upstream the `disabled_raise_if` patch and pin the commit
  (B4). Until then the wheel-installed path cannot jit, which belongs in
  `docs/installation.md` too.

## V5 — Scale tier (optional, needs approval)

N ≥ 1e6 is PLAN §2.5-gated; ask before launching. What it must show, per
Rev 4 §7: "seconds, not minutes" for the forward, and the interaction list
actually fitting.

Memory pre-flight (do this on the login node, no GPU needed): for N=1e6,
`leaf_size=32`, `r_max=0.05`, `L=1`, `n_nodes_bound ≈ alloc_fac * N/leaf` and
`work_cap = min(16 * n_nodes_bound, max_work_items)`; the list is
`work_cap * 16 B` int32 plus the traversal scratch (`~(16+24+…) * fcap` bytes
with `fcap = min(64 * n_nodes_bound, 1<<24)`) — on an A30 (24 GB) with
`XLA_PYTHON_CLIENT_PREALLOCATE=false` that is the binding constraint, not the
particle arrays. If `traverse_status = 1` appears at any N, `work_cap` sizing is
wrong for that density: raise `max_work_items`, re-run, and record the number.

**Pass:** wall fwd and wall fwd+bwd in seconds, `traverse_status = 0`,
`tree_fallbacks = 0`, peak memory recorded, and hard counts spot-checked
against pyfcfc at the same N (pyfcfc is CPU, so this is a correctness check, not
a speed comparison — say so in the table, as C3 requires).

## V6 — Definition of done (Rev 4 §7 checklist)

| # | Condition | Step |
|---|---|---|
| 1 | `jit(value_and_grad(loss))` runs on GPU and matches eager | V2 |
| 2 | no device-data host reads, no Python level loop in production | V1 (hygiene AST) + V2 (`fallbacks`, `jaxpr_clean`) |
| 3 | tree, traversal, counting on device, shared memory in leaf kernels | V2 + V3 (kernel timing proves the kernels are what costs) |
| 4 | pyfcfc hard counts certify counting; soft counts/adjoint certify the differentiable path | V1 + V2 |
| 5 | no brute-force benchmark used as validation or performance evidence | V4 (docs audit) |
| 6 | full CPU and GPU suites green, docs match code | V1 + V2 + V4 |
| — | performance gates: host ≤5%, bwd/fwd ≤2, no Gate B regression | V3 |
| — | scale tier (optional, approval-gated) | V5 |

Order: **V0 → V1 → V2 → V3 → V4 → (V5)**. V0 and V1 need no allocation and cost
~30 min; V2 is the decision point for everything else, and V3 must not be run
before V2 (including the sanitizer pass) is clean.
