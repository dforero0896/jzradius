"""Quick feasibility probe: jzradius on the Abacus LRG box at r_max=40 and 149."""
from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from jzradius.histogram import radius_softmax_histogram  # noqa: E402

CAT = (
    "/home/dforero/cosmo3d/desi/mocks/cai/abacus_HF/DR2_v1.0/"
    "AbacusSummit_base_c000_ph000/Boxes/LRG/"
    "abacus_HF_LRG_0p500_DR2_v1.0_AbacusSummit_base_c000_ph000_clustering.dat.fits"
)
BOX = 2000.0


def load(n=None, path=CAT):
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
    pos += 0.5 * BOX
    return np.ascontiguousarray(pos)


def run(n, edges, leaf, max_work, mode, catalog=CAT):
    pos = load(n, catalog)
    p = jnp.asarray(pos)
    print(f"N={len(pos)} edges={edges[0]:.4g}..{edges[-1]:.4g} "
          f"nbins={len(edges)-1} leaf={leaf} cap={max_work}", flush=True)

    def f(p):
        return radius_softmax_histogram(
            p, bin_edges=edges, boxsize=BOX, r_max=float(edges[-1]),
            mode="hard", leaf_size=leaf, max_work_items=max_work,
        )

    t0 = time.perf_counter()
    out_eager = f(p)
    jax.block_until_ready(out_eager)
    print(f"  eager first {time.perf_counter()-t0:.2f}s sum={float(out_eager.sum()):.6g} "
          f"finite={bool(jnp.isfinite(out_eager).all())}", flush=True)
    for i in range(2):
        t0 = time.perf_counter()
        out_eager = f(p)
        jax.block_until_ready(out_eager)
        print(f"  eager run {i+1} {time.perf_counter()-t0:.2f}s", flush=True)
    fj = jax.jit(f)
    t0 = time.perf_counter()
    out = fj(p)
    jax.block_until_ready(out)
    print(f"  jit first {time.perf_counter()-t0:.2f}s sum={float(out.sum()):.6g} "
          f"finite={bool(jnp.isfinite(out).all())}", flush=True)
    for i in range(2):
        t0 = time.perf_counter()
        out = fj(p)
        jax.block_until_ready(out)
        print(f"  jit run {i+1} {time.perf_counter()-t0:.2f}s", flush=True)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog",
                    default=os.environ.get("JZRADIUS_CATALOG", CAT),
                    help="FITS catalogue to read (default: $JZRADIUS_CATALOG or "
                         "the path this benchmark was published with)")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--leaf-size", type=int, default=64)
    ap.add_argument("--max-work-items", type=int, default=1 << 26)
    ap.add_argument("--case", choices=["log", "linear", "both"], default="both")
    args = ap.parse_args()

    log_edges = np.geomspace(0.5, 40.0, 26)
    lin_edges = np.arange(0.01, 150.0, 1.0)
    if args.case in ("log", "both"):
        run(args.n, log_edges, args.leaf_size, args.max_work_items, "log",
            args.catalog)
    if args.case in ("linear", "both"):
        run(args.n, lin_edges, args.leaf_size, args.max_work_items, "linear",
            args.catalog)
