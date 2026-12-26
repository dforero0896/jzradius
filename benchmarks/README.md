# Benchmark artifacts

Every JSON here was produced by a script in `../scripts/` on the real
AbacusSummit LRG catalogue (7,178,983 objects, periodic 2000 Mpc/h) unless it
says otherwise. Timings are medians of 3 calls after warm-up; counts are
checked against the rivals in the same run.

| file | script | what it measures |
|---|---|---|
| `real_catalog_2pcf.json` | `bench_real_catalog_2pcf.py` | **headline**: jzradius vs cucount vs pyfcfc on 25 log bins (0.5-40 Mpc/h) and 149 linear bins to 149 Mpc/h for hard counts, plus separate soft cases (log grid and 40 linear bins to 40 Mpc/h) and their forward+backward (adjoint) times |
| `real_catalog_2pcf_n500k.json` | same, `--n 500000` | the same comparison at a size where cucount's mesh is not yet amortized |
| `real_stages*.json` | `probe_real_stages.py` | stage split (planes / traverse / leaf kernel / backward), preset and leaf sweeps |
| `leaf_kernel_experiments.json` | `probe_real_stages.py`, `probe_leaf_size.py` | the leaf-kernel optimisation campaign: one record per variant, plus counts digests so exactness is checkable without the arrays |
| `multidevice_scaling{,_self}.json` | `bench_multidevice.py` | D=1/2/3 scaling for cross and self |
| `vs_pyfcfc*.json`, `vs_cucount*.json` | `bench_vs_pyfcfc.py`, `bench_vs_cucount.py` | uniform-box regime maps on CPU/GPU rivals |
| `components.json` | `bench_components.py` | Rev 4 component breakdown on the plane path (the `*_m9.1.json` file is the retired host path, kept for comparison) |
| `components_m11_1.json` | `bench_components.py` | M11.1 compact `(work_cap, 2)` interaction-list rows: same traversal item counts and component timings after the row-encoding change |
| `vs_cucount_rmax0.2_m11_1_bits.json` | `bench_vs_cucount.py` | N=1e5, `r_max=0.2`, explicit `max_work_items=1<<27` after M11.1; exact parity plus halved work-list memory |
| `vs_cucount_rmax0.2_m11_2_fused.json` | `bench_vs_cucount.py` | N=1e5, `r_max=0.2`, default budget with M11.2 fused traversal; 98.2 ms vs cucount 125.4 ms, parity 0, no work-list allocation |
| `real_catalog_linear_m11_2.json` | `bench_real_catalog_2pcf.py --grid linear --mode hard` | M11.2 full LRG linear hard run: jz 7.012 s vs cucount 25.242 s, parity 0 (controlled A/B fused vs legacy 6.692 s both) |
| `vs_cucount_rmax0.2_m11_0_densecap.json` | `bench_vs_cucount.py` | M11.0 dense-cap regime sweep at `r_max=0.2`; kept separately because the explicit `1<<27` cap costs ~0.2 s of allocation overhead even at small N |
| `anisotropic.json` | `bench_anisotropic.py` | multipoles (hard (0)/(0,2)/(0,2,4), gaussian (0,2,4)), `theta` (hard/gaussian/softmax) and `(rp, pi)` (hard, gaussian both/rp, softmax) on the real catalogue: forward and adjoint times, hard-case parity vs cucount, and each case's cost over the hard monopole |
| `baseline_v1.json` | — | the frozen v1.0.0 baseline |

`docs/benchmarks.md` is the narrative; this directory is the raw record.

## Running the benchmarks

These scripts produce the artifacts above; nothing else is needed to reproduce a
row. On the target machine you need:

- `jzradius` installed **with the CUDA library** — `pip install -e ".[cuda13]"`
  with a CUDA toolkit loaded, or the build silently falls back to CPU-only and
  every number here is wrong (check `from jzradius import ffi;
  ffi.ffi_available()` on a GPU node, and `ffi.active_platform()`, which follows
  the JAX backend);
- `cucount` and `pyfcfc` importable in the same interpreter;
- `astropy` (the FITS catalogue) and `matplotlib` (figures);
- a GPU allocation. Every script is single-process, so one GPU per job is enough
  except for `bench_multidevice.py`.

The scripts live in the checkout (`scripts/`), not in the installed package, so
run them from a clone. Check which `jzradius` you are measuring with
`python -c "import jzradius; print(jzradius.__file__)"`: running from the
repository root imports the checkout, not an installed copy.

### Catalogue

The real-catalogue scripts take the FITS file with `--catalog`, defaulting to
`$JZRADIUS_CATALOG` and then to the path the published numbers were measured on:

```bash
export JZRADIUS_CATALOG=/path/to/abacus_HF_LRG_..._clustering.dat.fits
python scripts/bench_real_catalog_2pcf.py --out … --fig …
# or per invocation
python scripts/probe_real_stages.py --catalog /path/to/catalogue.fits --leaf 256
```

`--catalog` exists on `bench_real_catalog_2pcf.py`, `bench_multidevice.py`,
`probe_leaf_size.py`, `probe_real_jz.py` and `probe_real_stages.py`; the path
used is written into the output JSON, so an artifact always says which catalogue
produced it. `--n` takes a prefix subsample. `boxsize` is *not* a flag: it is the
`BOX` constant next to the default path in each script, and must match the box of
the catalogue you point at (2000 Mpc/h for the AbacusSummit LRG boxes).

`bench_components.py`, `bench_vs_pyfcfc.py` and `bench_vs_cucount.py` use uniform
random boxes and need no catalogue at all.

### Hard, soft and the adjoint

`bench_real_catalog_2pcf.py` writes three kinds of case into one artifact:

* **hard** (log and linear grids) — pair counts. This is the headline table, and
  the only place where counts are compared bit for bit; `xi` is computed here.
* **soft** (log and linear grids) — the width-scaled quadrature Gaussian
  (`sigma_b = soft_alpha * ds_b`, `--soft-alpha`, default 0.5) against cucount's
  `count2_soft(soft_norm="gaussian", soft_pad=0, soft_sigma=None)`. Older
cucount releases predate `soft_norm`/`soft_pad`/`soft_accum`; the script drops
the kwargs such a release rejects (its default is the same quadrature Gaussian)
and prints a notice, so the bench also runs on those clusters. pyfcfc only
  implements the legacy softmax normalisation, so its soft counts are timed but
  not compared (`count_max_rel_diff_pyfcfc` is `null`). `--mode hard` or
  `--mode soft` restricts the run.
* **adjoint** (`--adjoint`, on by default for soft) — `jax.value_and_grad` of
  `sum(h^2)` for both codes. A hard count has a zero coordinate gradient, so
  there is no hard adjoint to time.

Do not read the soft counts as pair counts. The soft parity check is meaningful
now: jzradius and cucount share the same width-scaled estimator and agree to
~1e-14 (float64) / ~1e-6 (float32) on both grids, and their adjoint fields
correlate at 1.0000 (D026 in `docs/discrepancies.md`). The artifact records
`grad_max_abs_diff_over_scale` and `grad_correlation` as diagnostics.

The gaussian kernel only evaluates taps above cucount's `soft_cutoff = 1e-13`
(a handful per pair), so soft costs ~2-6x the hard pass rather than one
exponential per bin. The default `--mode both` run is still dominated by the
*rivals* on the linear grid, which is why the soft linear case is capped at
40 Mpc/h (`--linear-soft-rmax`).

### Commands

All of them are ordinary Python entry points; wrap them in whatever launcher the
cluster uses (`srun`, `sbatch`, `bsub`, …) with one GPU and enough cores for the
rival's threads (see the fairness rules below).

| goal | command |
|---|---|
| component breakdown, no rival, no catalogue | `python scripts/bench_components.py --n 10000 50000 100000 --repeats 5 --out $PWD/benchmarks/components.json` |
| **headline** comparison on the real catalogue (hard + soft + adjoint) | `python scripts/bench_real_catalog_2pcf.py --out $PWD/benchmarks/real_catalog_2pcf.json --fig $PWD/figures/real_catalog_2pcf` |
| … hard only, the published v1 numbers | same, `--mode hard` |
| … soft + adjoint only | same, `--mode soft` |
| … smaller catalogue (mesh not yet amortized) | same, `--n 500000 --out …/real_catalog_2pcf_n500k.json` |
| stage split of the plane path | `python scripts/probe_real_stages.py --case linear --leaf 256 --out $PWD/benchmarks/real_stages_stepB_linear.json` |
| leaf-size sweep through the public API | `python scripts/probe_leaf_size.py --case both --leaves 64 128 256 --out $PWD/benchmarks/real_stages_leafsweep.json` |
| uniform-box regime map vs a rival | `python scripts/bench_vs_pyfcfc.py --n 1000 10000 50000 100000 300000 --repeats 5 --out … --fig …` (same shape for `bench_vs_cucount.py`) |
| multi-device scaling (needs 3 GPUs) | `python scripts/bench_multidevice.py --corr cross --devices 1 2 3 --repeats 3 --out $PWD/benchmarks/multidevice_scaling.json` |
| replot an existing JSON | add `--plot-only` to `bench_real_catalog_2pcf.py` / `bench_multidevice.py` |

`bench_multidevice.py` runs `--corr cross` and `--corr self` separately
(`multidevice_scaling.json`, `multidevice_scaling_self.json`); its combined
figure is drawn by passing both JSONs to `--plot-only --plot`.

`--plot-only` does not avoid the rival imports in
`bench_real_catalog_2pcf.py`: `cucount` and `pyfcfc` must still be importable,
even though only the JSON is read. Run replots with `JAX_PLATFORMS=cpu` so they
do not take a GPU.

### Environment variables the scripts read

| variable | effect |
|---|---|
| `OMP_NUM_THREADS` | threads pyfcfc uses. **Must equal the cores you allocated** (see below). |
| `CUCOUNT_ROOT` | **leave unset for a normal install.** The scripts assume `import cucount` works. Only when benchmarking a source checkout of cucount (this dev cluster: `/home/dforero/coder/cucount_dev`) set it to that tree; the script then puts it and its `.devlib` on `sys.path` before importing. |
| `JZRADIUS_ROOT` | where relative `--out`/`--fig` paths are resolved. Set it when the job runs from a copy of the tree (a runner that copies to node-local `/tmp` would otherwise write the artifacts into a directory that disappears with the job). |
| `JAX_PLATFORMS` | leave unset for timing runs; a leftover `cpu` from a replot is the classic way to benchmark the Host backend by accident. |
| `XLA_PYTHON_CLIENT_PREALLOCATE=false` | set by the scripts themselves; keep it that way for the multi-device runs. |

### Fairness rules

1. **pyfcfc must be the AVX2+LTO build** (`PYFCFC_WITH_SIMD=1` plus LTO) and must
   get the same core allocation as the jzradius job (`OMP_NUM_THREADS=32` with
   `-c 32` on the reference node). On 16 cores the same pyfcfc run takes 19.5 s
   instead of 13 s on the linear grid, which would flatter jzradius silently.
   The scripts print `simd=… threads=…`; read that line.
2. **Check the counts before the timings.** Each case in
   `real_catalog_2pcf.json` carries `count_max_rel_diff` (vs cucount) and
   `count_max_rel_diff_pyfcfc`; on the reference data these are exactly `0` and
   `1.5e-16`. A timing on mismatched counts is not a result.
3. **`jax.jit` needs jztree with switchable checks.** `pip install jzradius`
   pulls the fork (see `docs/installation.md`); the `real_stages` and
   `leaf_kernel` records report `jit_*` columns only when the traced path works,
   so check those instead of assuming a run that "works" exercised it.
4. Report the device, `jax`/`cucount`/`pyfcfc` versions, `N`, `r_max`, leaf
   size, repeats and the core allocation with any number you quote; the JSON
   records all of them.

The original cluster-specific commands (including `scratch/run_gpu.sh`, which
rebuilds in a `/tmp` copy) are in `docs/benchmarks.md`, section "How to reproduce
the GPU numbers".
