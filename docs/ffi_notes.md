# FFI and build notes

## Chosen path

Typed XLA FFI, `api_version=1`, registered per platform through
`jax.ffi.register_ffi_target`. This is the same mechanism `jztree` uses
(`jax.ffi.register_ffi_target("PosZorderSort", ...)` then `jax.ffi.ffi_call`),
so there is one registration style in the process and no legacy
`xla_client` custom-call plumbing.

Registration (`jzradius/ffi.py`):

```python
lib = ctypes.CDLL(path)                     # RTLD_LOCAL by default
jax.ffi.register_ffi_target(
    "jzradius_forward",
    jax.ffi.pycapsule(getattr(lib, "JzRadiusForward")),
    platform="cpu" or "CUDA",
    api_version=1,
)
```

The PyCapsule name XLA looks for is `xla_ffi_function_v1`; `jax.ffi.pycapsule`
creates it. This was verified end-to-end with a trivial `y = x + 1` handler
before any radius code was written (M5 gate).

Calls go through `jax.ffi.ffi_call(target, out_shapes, vmap_method="sequential")`
with `custom_call_api_version` left at the current default (4). Scalar
parameters are passed as FFI **attributes**, not buffers, so no host-device
copies occur for them:

| attribute | type | meaning |
|---|---|---|
| `self_query`, `unique_pairs`, `mode` | `int32` | pair-convention switches |
| `r_max`, `boxsize`, `temperature`, `eps`, `r_safe`, `pair_scale` | `double` | numerics |
| `max_leaf_size` | `int32` | CUDA shared-memory staging capacity (G4); must match the `leaf_size` the tree was built with |

The traversal ops carry their own attributes (`work_cap`, `prune_tol`, and the
plane buffers) and take no stream-dependent state: `ffi.traverse` receives the
packed planes as ordinary buffers.

Both kernels take `Ctx<PlatformStream<cudaStream_t>>` (CUDA) or the CPU stream
context, so launches run on the XLA-provided stream; no secondary stream is
created, which keeps ordering with surrounding JAX work.

## Output buffers

XLA does **not** guarantee zero-initialized output buffers for
`Result<AnyBuffer>`. Both handlers therefore clear their outputs themselves:
`cudaMemsetAsync` on the CUDA side (before the early-out for `n_work == 0`,
otherwise an empty interaction list would return garbage) and `std::memset` in
the CPU mirror. This was found the hard way: the first end-to-end run produced
~1e243 garbage before the memset was added.

## Layout of the code

```
src/cuda/jzradius_kernels.cuh   shared arithmetic (host & device), no CUDA-only types
src/cuda/jzradius_cuda.cu       forward/backward kernels + typed-FFI handlers (nvcc)
src/cuda/jzradius_traverse.cuh  packed-plane layout + plan_pair reuse (host & device)
src/cuda/jzradius_traverse.cu   plane-native traversal op, self and cross (nvcc)
src/cpu/jzradius_cpu.cpp        CPU mirror of the kernels using the same header (g++)
src/cpu/jzradius_traverse_cpu.cpp CPU mirror of the traversal op
jzradius/ffi.py                 ctypes loading, registration, attrs, calls
jzradius/histogram.py           custom_vjp wrapper: device path, jit-able
jzradius/cpu_path.py            host-tree / eager mirror (test + CPU CI only, D019)
scripts/build_ext.py            incremental build of both artifacts
```

The shared header is the single source of truth for MIC distance,
softmax/Gaussian weights, the `A/B/C` streaming statistics and the periodic
box lower bound. The CPU artifact is therefore a behavioural mirror of the GPU
kernels, which is what makes the CPU test suite meaningful while the cluster's
GPU nodes are unusable: the tests exercise the same math, the same FFI
registration and the same `custom_vjp` path, only with a different backend.

## Exported symbols

Only these three have default visibility (built with
`-fvisibility=default`; `hidden` silently produced `undefined symbol` at
`ctypes` load time):

- `JzRadiusForward` / `JzRadiusForwardCpu`
- `JzRadiusBackward` / `JzRadiusBackwardCpu`
- `JzRadiusNodeBounds` / `JzRadiusNodeBoundsCpu`

## Build

```bash
python scripts/build_ext.py            # honour source mtimes
python scripts/build_ext.py --force
python scripts/build_ext.py --no-cuda
```

- CPU: `g++ -O3 -std=c++17 -shared -fPIC -fvisibility=default` with
  `jax.ffi.include_dir()` on the include path.
- CUDA: `nvcc -O3 -std=c++17 --shared -Xcompiler -fPIC
  -Xcompiler -fvisibility=default --expt-relaxed-constexpr`, one `-gencode`
  per architecture. Default set is `sm_80, sm_86, sm_89, sm_90` covering the
  cluster's A30/A40, L40S and H100; override with
  `JZRADIUS_CUDA_ARCH=sm_90` (comma-separated).
- If `nvcc` is not on `PATH` the script also checks `/usr/local/cuda*/bin`;
  on this cluster the login node needs `module load cuda/12.3`.
- Artifacts land in `jzradius/_libs/` and are loaded lazily; a missing
  artifact raises `FfiUnavailable` with the build command in the message.

## Why `custom_vjp` (and not `jax.custom_jit` / `pure_callback`)

`ffi_call` is opaque to autodiff, so the derivative has to be supplied by hand.
The chosen split is:

- forward `custom_vjp` rule: validate + build the device hierarchy
  (`jztree_planes`) + one `ffi.traverse` op + `ffi.forward`, returning the
  histogram and a residual tuple;
- backward rule: `ffi.backward` with the incoming histogram cotangent, then
  scatter-add back to the original index order.

Every stage traces, so on a GPU backend `jax.jit`, `jax.grad`,
`value_and_grad` and `jit(grad(...))` all work: the jztree hierarchy is a JAX
program, the traversal takes static capacities and reports its status as a
device value, and the kernels are typed-FFI calls. The eager-only deviation D008
is closed by D016; `tests/test_jit_path.py` and
`tests/test_production_hygiene.py` pin it.

Two things still cannot happen inside a trace, and both are handled on the
device rather than the host:

* a value-dependent capacity cannot be *read*, so `work_cap` is derived from
  static buffer shapes (A2) and an overflow poisons the output with `NaN`
  instead of raising (D016);
* jztree's allocation guards are `io_callback` branches, so the traced build
  runs inside `disabled_raise_if()` (D015).

The CPU mirror (`jzradius/cpu_path.py`) still builds trees on the host and
therefore stays eager-only; tracing there raises `JzRadiusError` (D019).

## The traversal op

`ffi.traverse` / `ffi.traverse_cross` return `(work, counts)`:

* `work` is a `(work_cap, 2)` int32 interaction list in Morton-sorted particle
  space. Each row stores the two leaf ranges packed as `(start, count)` pairs:
  the split point is cached in `Params.work_bits` from the particle count, and
  `-1` is the sentinel row.  `pad_tail=True` (the traced/default API contract)
  writes sentinels from `n_work` to `work_cap`; the eager production path asks
  for `pad_tail=False`, reads `n_work`, and slices the list before launching the
  histogram kernels.  When padding is requested, kernels launch one block per
  row and return early on a sentinel row, so the padded tail costs a thread
  block, not a wrong count;
* `counts` is `(3,)` int32 `[n_work, status, steps]`, written by a final kernel.
  `status` 1 = capacity overflow, 2 = malformed packed planes. The op returns
  `ffi::Error::Success()` even on overflow so the flag stays observable as a
  device value (an FFI error would abort the whole XLA program). On the CPU
  mirror the same defects are detected in the handler and returned as
  `InvalidArgument`, so `ffi.traverse` raises there and flags on CUDA -- the
  public API raises on both, through `_check_status_eager` (D018).
* `src/cuda/jzradius_traverse.cu` contains no `cudaMemcpy…Host`, no
  `cudaStreamSynchronize` and does not advertise `kCmdBufferCompatible` (it
  allocates per-call scratch with `cudaMallocAsync`, which CUDA 12.3 cannot add
  to a captured graph). `test_cuda_traverse_source_has_no_host_syncs` greps the
  source to keep it that way.

### Fused traversal ops (M11.2)

On CUDA the production histogram calls `jzradius_traverse_forward` /
`jzradius_traverse_backward` (`ffi.fused_forward` / `ffi.fused_backward`)
instead of materialising the interaction list. They take both query and source
packed planes/positions plus the same leaf weight and split buffers, and return
`hist` + `counts` (forward) or four cotangent buffers + `counts` (backward).
The attrs are the ordinary parameter attrs plus `frontier_cap`, `prune_tol`,
and (forward only) `max_work_items`. The handlers do not allocate a work buffer;
blocks emit packed leaf rectangles into a 256-row shared-memory queue and run
the leaf kernels immediately. `counts = [0, status, steps]` keeps the same
status meanings as `traverse` and adds status 5 = emitted leaf rectangles
exceeded `max_work_items`. Legacy `ffi.traverse*` / `ffi.forward` /
`ffi.backward` remain unchanged and are selected by
`JZRADIUS_TRAVERSAL_MODE=legacy` (or `bfs`/`off`/`0`/`false`) before import.

## Determinism

Both kernels accumulate with atomics. `deterministic=True` is rejected (D007)
instead of being accepted and quietly producing run-to-run variation. A
deterministic path would need sorted or per-block reduction accumulation.
