# jzradius

Differentiable periodic two-point pair counting on GPU via Morton-tree radius
traversal, built on [`jztree`](https://github.com/jstuecker/jztree) and JAX.

`jzradius` computes a soft histogram of pairwise minimum-image distances below
`r_max`, differentiable with respect to particle positions (and optional
weights), using a dual-tree traversal instead of an O(N²) pair list.

## Status

Beta. `v1.0.0` is the frozen correctness baseline; the `1.1.0.dev0` series adds
the single device-side traversal op. The full stack exists: periodic bounds, tree adapter, exact
dual-tree traversal, CUDA forward/backward kernels, typed XLA-FFI host
launchers, build integration and the `custom_vjp` wrapper. The kernels run on
device: the complete suite passes on one A30, including exact hard counts
against pyfcfc's tree traversal, soft counts against pyfcfc's soft histogram,
and position/weight gradients against pyfcfc's cross adjoint
(`tests/test_phase_o_gate.py`, `tests/test_external_pyfcfc.py`). Tree
construction, dual-tree traversal and pair counting all run on the device, with
shared-memory leaf kernels, and the public call is `jax.jit`-able on a GPU.
Hard/soft counting is benchmarked against pyfcfc (AVX2+LTO) and against
cucount's mesh on the GPU, including a 7.18M-object catalogue
(`docs/benchmarks.md`). Remaining gaps are the CPU mirror, which is still
host-built and eager-only (D019), multi-node `exchange=True`, and sharded
gradients — see `STATUS.md` and `docs/limitations.md`.

## Install

```bash
git clone git@github.com:dforero0896/jzradius.git
cd jzradius
python -m venv --system-site-packages .venv
.venv/bin/python -m pip install -e .          # CPU library (+ CUDA if nvcc is found)
```

The pip build hook runs `scripts/build_ext.py`, so a wheel or sdist install
builds the same kernels the tests use; `JZRADIUS_SKIP_NATIVE=1` installs the
Python layer only (`FfiUnavailable` on the kernel entry point), and
`JAXLIB_INCLUDE` points the build at the XLA FFI headers when `jax` is not
importable at build time. The GPU stack must match jztree's backend (see
`docs/environment_lock.md`); wheels are `py3-none-linux_x86_64` because they
carry shared objects but link no Python ABI. `jztree` itself is a dependency
(a pinned commit of the fork, installed as a pure-Python wheel) and the
`cuda12`/`cuda13` extra pulls its matching backend wheel, so
`pip install ".[cuda13]"` is enough for the GPU path. Full matrix, verification
snippet and packaging gaps: [`docs/installation.md`](docs/installation.md).

## Minimal usage

```python
import jax
import jax.numpy as jnp
import jzradius

# float32 or float64: jzradius does not require jax_enable_x64.
pos = jax.random.uniform(jax.random.PRNGKey(0), (256, 3))
centers = jnp.linspace(0.01, 0.2, 20)

def loss(p):
    return jnp.sum(jzradius.radius_softmax_histogram(
        p, bin_centers=centers, temperature=0.05, boxsize=1.0,
        r_max=0.22, self_query=True, pair_convention="unique",
    ))

values, grads = jax.value_and_grad(loss)(pos)
```

On a GPU backend the whole call is a device program, so it also works under
`jax.jit`:

```python
values, grads = jax.jit(jax.value_and_grad(loss))(pos)   # GPU only
```

Tracing requires an explicit `r_max` (the median-spacing default needs a host
read) and a conservative `max_work_items`: a traced call cannot raise, so an
interaction-list overflow yields `NaN` instead of a silently low histogram
(D016). Build the FFI libraries once with `python scripts/build_ext.py` (add
`module load cuda/12.3` on the login node for the CUDA artifact), then import
`jzradius`. `jzradius.reference_histogram` remains available as a small-scale
O(N²) unit oracle; realistic-size exactness and benchmarks use pyfcfc hard
counts.

### cucount-style frontend (`lsstypes`)

`jzradius.types` mirrors `cucount.types` for isotropic two-point counts, so a
cucount script switches by changing the import only:

```python
from jzradius.types import Particles, BinAttrs, MeshAttrs, count2, count2_soft

dd = count2(Particles(positions=pos, weights=w), battrs=BinAttrs(s=edges),
            mattrs=MeshAttrs(boxsize=2000.0))["weight"]   # lsstypes.Count2
```

Same constructors, same `{name: Count2}` output, cucount's pair-ordering and
normalisation conventions, and the same soft estimator (`soft_sigma=None`
means half a bin). Counts agree with `cucount.types` at `1e-15` on the CPU
mirror. `BinAttrs(s=edges, pole=((0, 2, 4), los))` returns the cucount
multipoles as a `Count2Poles`, for hard and soft counts. Jackknife splits,
spin weights and `count3` raise rather than being ignored.
`pip install jzradius[types]` pulls `lsstypes`; details and
the exact convention table are in [`docs/lsstypes.md`](docs/lsstypes.md).

## Tests

```bash
python scripts/build_ext.py            # CPU mirror (+ CUDA when nvcc exists)
JAX_PLATFORMS=cpu .venv/bin/python -m pytest tests/ -q
# on a GPU node (both platforms registered: some tests use jax.io_callback)
JAX_PLATFORMS=cuda,cpu .venv/bin/python -m pytest tests/ -q
```

Counts are recorded in `STATUS.md` per run rather than quoted here, because the
plane-native path needs a device: the GPU-only files are
`tests/test_jit_path.py`, `tests/test_plane_parity.py`,
`tests/test_integration.py` and the GPU cases of
`tests/test_production_hygiene.py`.

Tiered runners (`scripts/run_smoke.py`, `run_unit.py`, `run_integration.py`)
enforce the PLAN §18 caps of 60 s / 300 s / 900 s.

Tolerances, seeds and distributions follow `PLAN.md` §18.

## Examples

`examples/example_soft_hist_jax.py` — adjoint vs finite differences, a
differentiable anisotropic-stretch fit with Adam, a cross-histogram rigid-shift
recovery, and the optional pyfcfc cross-check. Like pyfcfc's examples it writes
2x2 summary figures to `figures/`:

| figure | what it shows |
|---|---|
| `figures/soft_hist_jax.png` | adjoint vs FD scatter, Adam loss, `(a, b)` trajectory, fitted vs target soft histogram |
| `figures/soft_hist_fit.png` | gradient bar chart (FD vs adjoint), loss, `t` trajectory, cross histograms |

Measured (CPU mirror, `boxsize = 100`, `s_max = 40`, 20 bins, `T = 0.5`): FD
check `2.1e-06`; stretch `[1.06, 0.94] → (1.00000, 1.00000)` in 250 steps;
shift `(1.2, -0.8, 0.6) → (1.1999, -0.7999, 0.5996)` in 250 steps. Numbers and
the smoothness discussion: `docs/examples.md`.

`examples/gradient_descent.py` — the minimal version: generate a catalogue,
stretch it by an unknown scale, and recover that scale with Adam on
`||h - h_true||^2`. It is self-contained (no catalogue file, no matplotlib),
runs in float32 on CPU or GPU, and recovers `1.08 → 1.0794` in 80 steps. The
loss is `jax.jit`-wrapped on GPU (the loop is not).

A30 timings are in `docs/benchmarks.md`. The recorded table is from the M9.1
path (device work queue + host balancing): wall-clock forward 0.162 s at 1e4,
0.180 s at 5e4, 0.310 s at 1e5, `jax.grad` within 1.08x, 9.4x faster than v1 at
1e5. Those numbers predate the plane-native traversal and the shared-memory
kernels, so they are labelled legacy there; `scripts/bench_components.py`
regenerates the current table and the jit-vs-eager comparison.

## Layout

```
jzradius/          API, custom_vjp, FFI bindings, device path, cpu mirror
src/cuda/          kernels + traversal op + shared arithmetic header
src/cpu/           CPU mirror of the same arithmetic (test harness)
scripts/           build_ext, check_env, check_budget, bench, tier runners
docs/              lock, audit, algorithm, ffi notes, testing, limitations
tests/             unit/smoke/integration tiers + pyfcfc oracles
```

`PLAN_ADDENDUM_REV4.md` is the current normative amendment (fully GPU-resident
tree, traversal and counting, pyfcfc hard/soft oracle); `PLAN.md` remains the
base specification. `docs/validation-plan.md` is the gate-by-gate validation
procedure and `docs/limitations.md` lists known limits.
