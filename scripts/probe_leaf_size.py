"""Leaf-size sweep through the *public* API on the real catalogue.

A finer tree prunes more: the interaction list shrinks and so does the kernel
time, because fewer candidate pairs are distance-tested.  The constraint is the
frontier -- one level of the dual-tree walk -- which is a per-call device buffer
(see `kFrontierMax` in `src/cuda/jzradius_traverse.cu`), and the two want
opposite things: leaf 32 needs far more simultaneous node pairs than leaf 256.

This script answers the question the stage probe cannot: what does each leaf
size actually cost *and* is its answer correct?  Correctness is checked against
the published DD arrays in `benchmarks/real_catalog_2pcf.json`, which are
bit-identical to cucount's (`count_max_rel_diff == 0.0`), so a truncated walk
shows up as a count mismatch rather than as a suspiciously fast time.

    python scripts/probe_leaf_size.py --case both --leaves 32 64 128 256
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from typing import Dict, List

os.environ.setdefault("JAX_ENABLE_X64", "1")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from jzradius.histogram import radius_softmax_histogram  # noqa: E402

ROOT = os.environ.get(
    "JZRADIUS_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
CAT = (
    "/home/dforero/cosmo3d/desi/mocks/cai/abacus_HF/DR2_v1.0/"
    "AbacusSummit_base_c000_ph000/Boxes/LRG/"
    "abacus_HF_LRG_0p500_DR2_v1.0_AbacusSummit_base_c000_ph000_clustering.dat.fits"
)
BOX = 2000.0


def load_catalog(n: int | None, path: str = CAT) -> np.ndarray:
    from astropy.io import fits

    with fits.open(path, memmap=True) as h:
        d = h[1].data
        m = len(d)
        if n is None or n >= m:
            idx = slice(None)
        else:
            idx = np.sort(np.random.default_rng(0).choice(m, n, replace=False))
        pos = np.column_stack(
            [np.asarray(d[c][idx], dtype=np.float64) for c in ("X", "Y", "Z")]
        )
    # Abacus boxes are centred on zero; the histogram expects [0, BOX).
    pos += 0.5 * BOX
    return np.ascontiguousarray(pos)


def reference_counts() -> Dict[str, List[float]]:
    """Published DD arrays, keyed by binning kind."""
    path = os.path.join(ROOT, "benchmarks", "real_catalog_2pcf.json")
    with open(path) as fh:
        doc = json.load(fh)
    return {c["kind"]: list(c["dd_jzradius"]) for c in doc["cases"]}


def cases(kind: str):
    """(name, edges, r_max, max_work_items) for the requested binning."""
    if kind in ("log", "both"):
        edges = np.geomspace(0.5, 40.0, 26)  # same construction as the bench
        yield "log", edges, 40.0, 1 << 26
    if kind in ("linear", "both"):
        edges = np.arange(0.01, 150.0, 1.0)
        yield "linear", edges, float(edges[-1]), 1 << 27


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", default=os.environ.get("JZRADIUS_CATALOG", CAT),
                    help="FITS catalogue to read (default: $JZRADIUS_CATALOG or "
                         "the path this benchmark was published with)")
    ap.add_argument("--case", default="both", choices=("log", "linear", "both"))
    ap.add_argument("--leaves", type=int, nargs="+", default=[64, 128, 256])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--dtype", default="float64", choices=("float64", "float32"))
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    pos = load_catalog(args.n, args.catalog)
    dtype = np.float32 if args.dtype == "float32" else np.float64
    q = jax.device_put(jnp.asarray(pos, dtype), jax.devices()[0])
    print(f"device={jax.devices()[0].device_kind} n={len(pos):,} dtype={args.dtype}",
          flush=True)
    refs = reference_counts()
    rows: List[Dict[str, object]] = []
    for kind, edges, r_max, cap in cases(args.case):
        ref = np.asarray(refs.get(kind, []), dtype=float)
        n_bins = len(edges) - 1
        print(f"case={kind} bins={n_bins} r_max={r_max:.3f} cap={cap >> 20}M",
              flush=True)
        for leaf in args.leaves:
            fn = jax.jit(
                lambda x: radius_softmax_histogram(
                    x, bin_edges=edges, boxsize=BOX, r_max=r_max, mode="hard",
                    leaf_size=leaf, max_work_items=cap,
                )
            )
            try:
                h = np.asarray(fn(q), dtype=np.float64)
                jax.block_until_ready(h)
                ts = []
                for _ in range(args.repeats):
                    t0 = time.perf_counter()
                    h = np.asarray(fn(q), dtype=np.float64)
                    jax.block_until_ready(h)
                    ts.append(time.perf_counter() - t0)
            except Exception as exc:  # noqa: BLE001 - report, do not abort sweep
                print(f"  leaf={leaf:4d}: FAILED {type(exc).__name__}: "
                      f"{str(exc)[:120]}", flush=True)
                rows.append({"kind": kind, "leaf": leaf, "error": repr(exc)[:200]})
                continue
            med = statistics.median(ts)
            ok = "n/a" if ref.size != h.size else bool(np.array_equal(ref, h))
            nan = bool(np.isnan(h).any())
            pairs = float(h.sum())
            print(f"  leaf={leaf:4d}: fwd={med:8.4f}s  pairs={pairs:,.0f} "
                  f"nan={nan} counts_match_reference={ok}", flush=True)
            rows.append({"kind": kind, "leaf": leaf, "median_s": med,
                         "min_s": min(ts), "pairs": pairs, "nan": nan,
                         "counts_match_reference": ok, "max_work_items": cap})
    if args.out:
        with open(args.out, "w") as fh:
            json.dump({"catalog": args.catalog, "n": int(len(pos)), "box": BOX,
                       "dtype": args.dtype, "device": jax.devices()[0].device_kind,
                       "jax_version": jax.__version__, "rows": rows}, fh, indent=2)
        print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
