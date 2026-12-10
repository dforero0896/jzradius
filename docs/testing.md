# Testing

Test policy follows PLAN.md §18: tiered by size, fixed seeds, three point
distributions, and exact pair-set comparisons instead of count-only checks.

## Tiers and commands

| Tier | Marker | Size cap | Wall cap | Script |
|---|---|---|---|---|
| smoke | `smoke` | N ≤ 32 | 60 s | `scripts/run_smoke.py` |
| unit | `unit` | N ≤ 256 | 300 s | `scripts/run_unit.py` |
| integration | `integration` | N ≤ 20 000 | 900 s | `scripts/run_integration.py` (GPU) |
| scale | — | N ≥ 1e6 | approval | `scripts/run_benchmark.py` (not written) |

```bash
# while .venv lives on NFS, the -S/PYTHONPATH shim avoids the site stall (D003)
V=.venv/lib/python3.11/site-packages
W=/home/dforero/miniconda3/envs/webjax/lib/python3.11/site-packages
env PYTHONPATH="$PWD:$V:$W" JAX_PLATFORMS=cpu .venv/bin/python -S -m pytest tests/ -q
env PYTHONPATH="$PWD:$V:$W" JAX_PLATFORMS=cpu .venv/bin/python -S scripts/run_unit.py
env PYTHONPATH="$PWD:$V:$W" JAX_PLATFORMS=cpu .venv/bin/python -S scripts/run_smoke.py
```

Current totals: 303 passed, 4 skipped on CPU, and 293 passed, 1 skipped on a
GPU (one A30, ~4 min). The CPU skips are the two `@pytest.mark.gpu` tests
(jztree adapter, device work queue on CUDA), the jztree-dependent FFI test when
`jztree` is not on `PYTHONPATH`, and `tests/test_external_pyfcfc.py`, which needs
the optional pyfcfc build (see `docs/examples.md`); on a GPU node with jztree
importable only the optional pyfcfc check remains. The GPU run needs both platforms registered:

```bash
srun -p gpu --gres=gpu:1 -n1 -t 0:20:00 /bin/bash -c '
  cd /home/dforero/coder/jzradius_dev && V=$PWD/.venv/lib/python3.11/site-packages
  W=/home/dforero/miniconda3/envs/webjax/lib/python3.11/site-packages
  env PYTHONPATH="$PWD:$PWD/jztree/src:$V:$W" JAX_PLATFORMS=cuda,cpu \
      JZTREE_SKIP_JAX_CUDA_CHECK=1 XLA_PYTHON_CLIENT_PREALLOCATE=false \
      .venv/bin/python -S -m pytest tests -p no:randomly'
```

`JAX_PLATFORMS=cuda,cpu` (not `cuda` alone) is required: several tests use
`jax.io_callback`, which needs a CPU device and otherwise fails with
"failed to find a local CPU device". `$PWD/jztree/src` keeps the editable
upstream clone importable inside the allocation (D005).

The optional external parity test against pyfcfc's independent soft-histogram
adjoint lives in `tests/test_external_pyfcfc.py` (marked `slow`, module-level
`importorskip`), so it never blocks the default tiers:

```bash
V=.venv/lib/python3.11/site-packages
W=/home/dforero/miniconda3/envs/webjax/lib/python3.11/site-packages
env PYTHONPATH="$PWD:$V:$W:$PWD/.pyfcfc_site" JAX_PLATFORMS=cpu \
    .venv/bin/python -S -m pytest tests/test_external_pyfcfc.py -q
```

`scripts/_runner.py` enforces the wall cap with a `timeout`, runs
`--maxfail=3`, and prints only the tail (context hygiene, PLAN §2.4).

## Fixtures

`tests/conftest.py` enables x64 **before** importing `jax.numpy`, defines
`SEEDS = [0, 1, 7, 42, 1234]`, and three distributions:

- `uniform_points` — iid uniform in `[0, L)^3`
- `clustered_points` — 5 lognormal-scale clusters (σ = 0.01 L), wrapped
- `boundary_points` — near the 0/L faces, including seam-crossing samples

`tests/test_float32_dtype.py` deliberately turns x64 off inside the test (and
restores it) to check that float32 positions, weights and centres work end to
end, including the jitted GPU path and its gradients.  The library itself never
sets `jax_enable_x64`.

Clustered data is mandatory for pruning tests (PLAN §18.4).

## Test inventory

| File | Covers |
|---|---|
| `test_math.py` | softmax normalization/stability, analytic `dW/dr`, VJP identities, single-bin limit, config validation |
| `test_periodic.py` | MIC wraparound table, half-box ties, zero separation, MIC gradient, NumPy oracle agreement |
| `test_reference.py` | pair conventions, weights, periodic distances, finite-difference gradient, pair-set ordering |
| `test_bounds.py` | `periodic_interval_gap` vs NumPy oracle, seam boxes, **mandatory lower-bound ≤ true min distance property test** (PLAN §10.5), sphere bounds, prune tolerance |
| `test_tree_adapter.py` | mapping invertibility, leaf partition, conservative boxes, radius = ½ box diagonal, synthetic level planes, invariant checker, GPU-gated real `TreeHierarchy` |
| `test_traversal_cpu.py` | stats consistency, pruning effectiveness, tiny-radius/no-pair edge cases, determinism, leaf-size independence, validation |
| `test_pair_set_equivalence.py` | **exact pair set** vs the O(N²) unit reference: N ∈ {2,3,17,64,257}, 3 distributions, L ∈ {1,100}, all seeds, `unique`/`directed_half`/cross, weighted/unweighted histograms |
| `test_ffi_forward.py` | typed-FFI forward through the real `custom_vjp` API vs `reference_histogram`: softmax/Gaussian, f32/f64, L ∈ {1,100}, 3 distributions; raw kernel vs CPU traversal; `directed_half == unique`; empty interaction list; GPU smoke (gated) |
| `test_ffi_backward.py` | typed-FFI backward vs `jax.grad(reference_histogram)`: positions and weights, self and cross correlation, f32/f64, `grad_wq`/`grad_ws` independence, unused-weight zero, and the backend-dependent `jit` behaviour (works on GPU, raises on the CPU mirror) |
| `test_device_workitems.py` | device dual-tree work queue (D013) vs the host descent: leaf-rectangle set equality over N, seeds, `r_max`, `unique_pairs`, cross correlation, `WorkQueueOverflow`, no-pair case, typed/contiguous node arrays, GPU-gated CUDA run |
| `test_traverse_planes.py` | single `jzradius_traverse` op driven by synthetic packed planes (no `jztree` needed): histogram vs `reference_histogram` for softmax/Gaussian, `directed_half == unique`, `-1` padding of the tail, determinism, overflow flag, empty result, malformed `ispl` rejected, over-allocated plane buffers accepted, and (GPU) a source grep that the CUDA op contains no device-to-host copy or stream sync |
| `test_plane_parity.py` | **Rev 4 traversal gate on real jztree planes** (GPU): the packed layout satisfies the handler's invariants (dense packing, no empty plane below the root, roots tile the particle array), the interaction list induces exactly the accepted pair set of the host descent *and* of brute force, and it is byte-identical across repeats |
| `test_hard_gradients.py` | hard mode vs a brute-force bin indicator: values, exact weight gradient (central differences + oracle), coordinate gradient exactly zero |
| `test_jit_path.py` | Rev 4 A6/G5 (GPU): `jit`, `jit(grad)`, `jit(value_and_grad)` match eager for self and cross, the jaxpr has no host callback, eager overflow raises, and a traced overflow / hard edges beyond `r_max` poison the histogram and the gradients with `NaN` instead of under-counting |
| `test_production_hygiene.py` | Rev 4 C1: AST/import rules on `histogram.py` and `ffi.py` -- no device read outside an `*_eager` scope, no `while` loop, no loop inside the traced rules, no retired host-path import, no host-callback primitive; plus (GPU) that the CPU mirror is unreachable on a GPU backend |
| `test_integration.py` | PLAN §18.1 integration tier: N=1000/4000 vs `traverse_tree_pairs`; marked `integration` + `gpu` |
| `test_oracle_pyfcfc.py` | pyfcfc wrapper conventions: raw vs normalized counts, ordered auto counts, half-open hard bins, soft counts and two-particle adjoint checks |
| `test_phase_o_gate.py` | pyfcfc **hard counts** exactness at N=220/2 000/10 000, self/cross, weighted/unweighted, uniform/clustered, `rtol=1e-12` |
| `test_external_pyfcfc.py` | optional cross-check against pyfcfc (hard/soft counts, cross coordinate gradients, self gradients via the cross adjoint), marked `slow`, module-level `importorskip` |

## Tolerances (PLAN §18.3)

| Quantity | Tolerance |
|---|---|
| float64 forward, deterministic reduction | atol 1e-9, rtol 1e-8 |
| float64 forward, atomics | atol 1e-7, rtol 1e-6 |
| float64 gradient | atol/rtol 1e-5 |
| float32 gradient | atol/rtol 1e-3 |

CPU traversal tests compare pair sets by canonical `(min(i,j), max(i,j))`
because permuting back from tree-sorted order may flip `i`/`j`. Distances are
compared at 1e-12, histograms at 1e-9 absolute.

## Index-space rules (learned the hard way)

- `traverse_tree_pairs` returns **original input indices**; do not apply
  `sorted_to_orig` a second time.
- `reference_histogram` / `reference_pair_set` operate in the index space of
  the arrays passed in. If you hand them `tree.sorted_pos`, per-particle
  weight arrays must be permuted with `tree.sorted_to_orig`.
- For `self_query=True` with asymmetric query/source weights the orientation
  of an unordered pair is index-space dependent (D006); use symmetric weights
  or cross-correlation for weighted histogram comparisons.
- FFI outputs come back in original input order; do not unsort them again.
- `build_work_items(unique_pairs=...)` controls whether both orientations are
  emitted for self-query: `True` for `unique`, `False` for `directed_half`.
- Unit-scale gradients are checked against `jax.grad(reference_histogram)` with
  the same conventions; realistic-size gradients are checked against pyfcfc's
  cross adjoint (for self pairs, duplicate the catalogue and use `pair="AB"`),
  not against a hand-rolled formula. pyfcfc 0.2.0/0.3.0's auto-pair adjoint is
  not a valid oracle once its tree splits.

## Skips

`tests/conftest.py::pytest_collection_modifyitems` skips every item carrying the
`gpu` keyword when `jax.default_backend() != "gpu"`; before D020 was fixed the
marker only existed in `pyproject.toml` and a bare `pytest tests` on a login node
errored the device tests on `import jztree`. A skipped GPU test is never counted
as a pass, and the reported numbers always separate the two skip reasons:

- *requires a CUDA GPU backend* -- the machine could not check it (V2 does);
- *optional external cross-check* -- `pyfcfc` missing, i.e. **the oracle gate was
  not validated**. Put `.pyfcfc_site` on `PYTHONPATH` and re-run, or say the gate
  is unvalidated.

CPU reference run (V1, 2026-12-07): `385 collected, 362 passed, 23 skipped, 0
failed, 102.7 s`, with all 23 skips in the first category.

The CPU FFI tests need `jzradius/_libs/libjzradius_cpu.so`; the `ffi_cpu`
session fixture builds it via `scripts/build_ext.py --no-cuda` when absent and
skips (with the build error) if `g++`/the headers are unavailable. The CUDA
artifact is built by the same script but only loaded when
`jax.default_backend() == "gpu"`, so a stale CUDA `.so` can never mask a CPU run
-- but see `docs/environment_lock.md`: an `.so` built by a *different jaxlib*
than the loading interpreter fails registration outright.

## Backend parity

`src/cuda/jzradius_kernels.cuh` is compiled twice — by `nvcc` into
`libjzradius_cuda.so` and by `g++` into `libjzradius_cpu.so`. Tests drive the
CPU artifact through the same `jax.ffi.register_ffi_target` +
`jax.ffi.ffi_call` + `custom_vjp` path used on GPU, so a passing CPU suite
checks tree construction, work-item generation, FFI plumbing, bin math and the
VJP. The CUDA artifact is additionally exercised on-device: the whole suite
(including `test_forward_on_cuda_backend`, unit-scale parity against
`jax.grad(reference_histogram)`, and pyfcfc hard/soft oracle checks) passes on
an A30 with `JAX_PLATFORMS=cuda,cpu`.

`self_query=True, pair_convention="unique"` orients each unordered pair by
**input** index (`orig` buffer, D010); with asymmetric query/source weights
this is what makes the histogram permutation invariant, so weighted self tests
must pass `weights_query` only (or symmetric arrays).
