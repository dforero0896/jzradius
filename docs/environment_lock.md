# Environment Lock

Recorded: 2026-10-24 (Europe/Berlin). Update whenever the interpreter, CUDA
stack, or upstream pin changes.

## Upstream pin

- `jztree` remote: https://github.com/jstuecker/jztree.git
- commit: `39eea8ec22f97551476c5196a94115f4c3a49a1a` (2026-10-16,
  "Use local tree construction on one-device shard maps")
- install mode: **editable** from `/home/dforero/coder/jzradius_dev/jztree`
  (scikit-build-core dev build `1.1.1.dev2+g39eea8ec2`). The clone at the
  pinned commit is what is imported, per the user's instruction; it may be
  edited if upstream fixes are needed.
- backend ABI: the editable finder (`_editable_skbc_jztree.pth`) resolves
  `jztree_cuda` to the clone's `build/` directory, compiled with
  `CUDA_MAJOR = 12`. It is loaded under the CUDA 13 JAX stack by setting
  `JZTREE_SKIP_JAX_CUDA_CHECK=1` (Deviation D004). Runtime validity of that
  mix is proven or refuted at M5 by the trivial FFI op.
- `jztree-cu13==1.1.0` is also installed in `.venv` (27.1 MB wheel) as a
  fallback, but the editable finder takes precedence; it is not currently the
  imported backend.

## JAX / Python

| Component | Version |
|---|---|
| Python | 3.11.17 (`/home/dforero/miniconda3/envs/webjax/bin/python`) |
| jax | 0.10.2 |
| jaxlib | 0.10.2 |
| jax-cuda13-pjrt / jax-cuda13-plugin | 0.10.2 |
| numpy | 2.4.6 |
| scipy | 1.17.1 |
| pytest | 9.1.1 |

`jax.lib.xla_extension` no longer exists in JAX 0.10.2
(`hasattr(jax.lib, "xla_extension") == False`); see Deviation D001.

## Local upstream modification (required by the jit path)

The pinned clone is **not pristine**: `src/jztree/jax_ext.py` adds
`disabled_raise_if()` (a context manager that turns `raise_if` into a no-op
returning `int32(0)`), which the traced tree build needs because jztree's
allocation guards are `io_callback` branches (Deviation D015).

```
$ cd ../jztree && git status --short
 M src/jztree/jax_ext.py     # + def disabled_raise_if(): ... (jax_ext.py:184)
```

Consequences to keep in mind:

- the GPU `jax.jit` path only works with this patched clone (or an equivalent
  upstream change); a released `jztree` wheel raises `ImportError` on
  `disabled_raise_if`, which the code surfaces as "GPU plane traversal
  unavailable";
- suppressing the guard moves allocation-failure detection onto us: the
  traversal status word and the `NaN` poisoning (D016) are the substitute.

## FFI ABI pairing (measured 2026-12-07)

`register_ffi_target` is version-checked by jaxlib, so an artifact and the
interpreter that loads it must agree:

| artifact built by | loaded under jax 0.10.2 | loaded under jax 0.11.2 |
|---|---|---|
| 0.11.2 headers (the `Dec 7 09:22` artifacts) | **fails**: "handler's API version (0.4) is incompatible with the framework's API version (0.3)" | ok |
| 0.10.2 headers (`scripts/build_ext.py` run inside this lock, `Dec 7 16:47`) | **ok**: cpu + CUDA register, suite green | untested |

So this is a stale-artifact failure, not a source incompatibility: rebuilding in
the interpreter that will run the tests fixes it, and `scripts/build_ext.py`
already keys its incremental check on mtime. Rule for every validation run:
**build with the same interpreter you test with** (V0 step 2 in
`docs/validation-plan.md`), and never ship a `.so` from a different jaxlib than
`docs/environment_lock.md` names.

Separately, the cluster bans `webjax` (jaxlib 0.10.2) for GPU **jobs** because of
a collision-heavy scatter-add regression
(`~/coder/holi-refactor/docs/reports/GPU_SLOWNESS_REPORT.md` §10.2, §9). That rule
was written for workloads doing many updates per output index. **Measured here on
2026-12-08 it does not bind jzradius**: our backward ends with
`jnp.zeros_like(q_sorted).at[perm].add(g)` where `perm` is a permutation, so each
index is written once, and the cluster's own probe gives `scatter unique`
0.04 ns/element against 393.9 (cyclic57) / 540.6 (random57) on this very node.
Correctness and timing numbers from this environment are therefore both
meaningful, and `rfftn 256^3 = 1.47 ms` confirms the device is healthy. Table and
reproduction command: `docs/validation-plan.md` V3 preflight. Re-check the probe
after any jaxlib change, since this conclusion is a measurement, not a property
of the code.

## CUDA / toolchain

| Item | Value |
|---|---|
| system toolkit | `/usr/local/cuda` -> CUDA 12.3, `nvcc V12.3.107` |
| pip toolkit | `nvidia-cuda-nvcc==13.4.92`, `nvidia-cuda-runtime==13.4.92`, CCCL 13.3.4 |
| driver (GPU node gn02) | 610.57.04 |
| cmake | 3.26.5 (login node) |
| ninja | not installed on login node; install into `.venv` for CUDA builds |

## Hardware

- Login node `nyx`: no GPU (`nvidia-smi` absent).
- SLURM `gpu` partition (2026-10-24): `gn01 l40s:3 idle`,
  `gn02 a30:2,a40:1 idle`, `gn03 h100:1 idle`, `gn04 a40:3 mix`,
  `gn05 l40s:1 drain`.
- Allocation used so far: gn02, NVIDIA A30 24576 MiB, driver 610.57.04.
- Compute capability: H100 9.0, L40S 8.9, A40 8.6, A30 8.0 (NVIDIA specs;
  re-confirm on-node via JAX device query when GPU tests first run).

## Known platform issue (GPU nodes)

On gn02, a conda-env Python launched through `srun` needed ~18 s just to
print (`real 17.9 s`, `user 0.02 s`), and `import numpy` did not finish
within 120 s at near-zero CPU. `/home` is NFSv3 (`nyx-data100:/home`).
Directory listing is fast, so this is interpreter/site-packages loading, not
GPU or arithmetic. GPU test execution is therefore deferred until a
node-local/containerized interpreter is available; see
`docs/discrepancies.md`. CPU tiers are unaffected (login node).

## Reproduction

```
module load cuda/12.3           # system nvcc for CMake builds
JAX_PLATFORMS=cpu .venv/bin/python scripts/check_env.py --write docs/environment_probe.txt
```

Full dependency snapshot: `docs/pip-freeze.txt` (120 pinned entries).
