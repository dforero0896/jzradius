# Benchmark artifacts

Every JSON here was produced by a script in `../scripts/` on the real
AbacusSummit LRG catalogue (7,178,983 objects, periodic 2000 Mpc/h) unless it
says otherwise. Timings are medians of 3 calls after warm-up; counts are
checked against the rivals in the same run.

| file | script | what it measures |
|---|---|---|
| `real_catalog_2pcf.json` | `bench_real_catalog_2pcf.py` | **headline**: jzradius vs cucount vs pyfcfc on 25 log bins and 149 linear bins (`xi` arrays included) |
| `real_catalog_2pcf_n500k.json` | same, `--n 500000` | the same comparison at a size where cucount's mesh is not yet amortized |
| `real_stages*.json` | `probe_real_stages.py` | stage split (planes / traverse / leaf kernel / backward), preset and leaf sweeps |
| `leaf_kernel_experiments.json` | `probe_real_stages.py`, `probe_leaf_size.py` | the leaf-kernel optimisation campaign: one record per variant, plus counts digests so exactness is checkable without the arrays |
| `multidevice_scaling{,_self}.json` | `bench_multidevice.py` | D=1/2/3 scaling for cross and self |
| `vs_pyfcfc*.json`, `vs_cucount*.json` | `bench_vs_pyfcfc.py`, `bench_vs_cucount.py` | uniform-box regime maps on CPU/GPU rivals |
| `components.json` | `bench_components.py` | Rev 4 component breakdown on the plane path (the `*_m9.1.json` file is the retired host path, kept for comparison) |
| `baseline_v1.json` | — | the frozen v1.0.0 baseline |

`docs/benchmarks.md` is the narrative; this directory is the raw record.

## Re-running on another cluster

`docs/benchmarks.md` has the exact commands ("How to reproduce the GPU
numbers"). Two things that will bite on a new machine:

1. **pyfcfc must be the AVX2+LTO build** (`PYFCFC_WITH_SIMD=1` plus LTO) and
   must get the same core allocation as the jzradius job (`-c 32` on the
   reference node, `OMP_NUM_THREADS=32`). On 16 cores the same pyfcfc run takes
   19.5 s instead of 13 s on the linear grid, which would flatter jzradius
   silently. The scripts print `simd=… threads=…`; check that line.
2. **`jax.jit` needs jztree with switchable checks.** `pip install jzradius`
   pulls the fork (see `docs/installation.md`); the `real_stages` and
   `leaf_kernel` records report `jit_*` columns only when the traced path works,
   so check those instead of assuming a run that "works" exercised it.

The scripts locate the catalogue with an absolute path at the top
(`CAT` in `bench_real_catalog_2pcf.py`, `--n` for a prefix subsample); point it
at the local copy. `scratch/run_gpu.sh` builds into a `/tmp` copy of the tree —
artifacts written to a node-local `/tmp` are lost, so keep `--out` on shared
storage.
