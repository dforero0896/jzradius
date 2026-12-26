"""Stage-level profile of the real-catalogue requests (GPU, jzradius only).

The head-to-head benchmark (``bench_real_catalog_2pcf.py``) says pyfcfc is 1.16x
faster than jzradius at ``s_max = 149`` Mpc/h on 7.18M objects.  This script
splits jzradius' own forward pass into the stages that could explain that:

    plane construction -> traversal -> leaf kernel

and reports the cost *per candidate pair* (the pairs the kernel actually
evaluates, i.e. the areas of the emitted leaf pairs) next to the cost per
accepted pair.  It also runs the same request in float32, because the leaf
kernel does its arithmetic in the particle dtype and an Ada card (L40S) has a
1/64 FP64 rate: if float32 is much faster, the gap is arithmetic, not algorithmic.

Usage (on a GPU node, through scratch/run_gpu.sh):
    python scripts/probe_real_stages.py --leaf 256 --dtypes float64,float32
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List

import numpy as np

# The float64 branch of the sweep is only meaningful with x64 enabled, and the
# candidate-pair sums below overflow int32 at 4e11 pairs.
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from jzradius import ffi
from jzradius.histogram import jztree_planes
from jzradius.math import pair_r_safe

CATALOG = (
    "/home/dforero/cosmo3d/desi/mocks/cai/abacus_HF/DR2_v1.0/"
    "AbacusSummit_base_c000_ph000/Boxes/LRG/"
    "abacus_HF_LRG_0p500_DR2_v1.0_AbacusSummit_base_c000_ph000_clustering.dat.fits"
)
BOX = 2000.0


def load(n: int | None, path: str = CATALOG) -> np.ndarray:
    from astropy.io import fits

    with fits.open(path, memmap=True) as h:
        d = h[1].data
        pos = np.empty((len(d), 3), dtype=np.float64)
        for k, col in enumerate(("X", "Y", "Z")):
            pos[:, k] = np.asarray(d[col])
    pos = pos + BOX / 2.0  # the mock is stored centred on zero
    if n is not None and n < len(pos):
        pos = pos[:n]
    return np.ascontiguousarray(pos)


def _median(fn, k: int) -> float:
    jax.block_until_ready(fn())
    ts: List[float] = []
    for _ in range(k):
        t0 = time.perf_counter()
        out = fn()
        jax.block_until_ready(out)
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def run_case(pos64: np.ndarray, edge_sets: List[tuple], leaf: int, dtype: str,
             cap: int, repeats: int, args) -> List[Dict[str, object]]:
    """One tree and one traversal, then the leaf kernel per binning.

    ``edge_sets`` is a list of ``(name, edges)``; the traversal does not depend
    on the binning, so the tree walk and the interaction list are built once and
    only the kernel is re-timed -- which is what separates the bin-search and
    histogram costs from the distance cost.
    """
    n = len(pos64)
    r_max = float(max(float(e[-1]) for _, e in edge_sets))
    pos = jnp.asarray(pos64.astype(dtype))
    w = jnp.ones((n,), dtype=dtype)

    t0 = time.perf_counter()
    planes = jztree_planes(pos, leaf_size=leaf)
    posz, idz, th = planes
    jax.block_until_ready((posz, idz))
    t_planes = time.perf_counter() - t0

    nlevels = int(th.ispl_n2n.ispl.shape[0]) - 1
    n_nodes = int(th.ispl_n2n.data.shape[0]) - nlevels
    work_cap = min(max(1024, 16 * n_nodes), cap)
    if cap >= (1 << 27):
        work_cap = cap
    prune_tol = 8.0 * np.finfo(np.float64).eps * BOX
    # 0 = the device heuristic; the handler clamps any explicit value to 1<<24.
    fcap = args.frontier

    # traversal, timed on its own
    t_trav = _median(
        lambda: ffi.traverse(
            th.ispl_n2n.data, th.ispl_n2n.ispl, th.ispl_n2l.data,
            th.ispl_n2l.ispl, posz, work_cap=work_cap, self_query=True,
            unique_pairs=True, r_max=r_max, prune_tol=prune_tol, boxsize=BOX,
            frontier_cap=fcap),
        k=3)
    work, status = ffi.traverse(
        th.ispl_n2n.data, th.ispl_n2n.ispl, th.ispl_n2l.data, th.ispl_n2l.ispl,
        posz, work_cap=work_cap, self_query=True, unique_pairs=True,
        r_max=r_max, prune_tol=prune_tol, boxsize=BOX, frontier_cap=fcap)
    st = np.asarray(status)
    n_work = int(st[0])
    overflow = int(st[1]) if st.size > 1 else 0

    # candidate pairs = area of every emitted leaf pair (int64 on device)
    from jzradius.traversal import unpack_work_items

    rects = jnp.asarray(unpack_work_items(np.asarray(work)[:n_work], n))
    lo = rects[:, 0].astype(jnp.int64)
    hi = rects[:, 1].astype(jnp.int64)
    s0 = rects[:, 2].astype(jnp.int64)
    s1 = rects[:, 3].astype(jnp.int64)
    cand = int(jnp.sum((hi - lo) * (s1 - s0)))
    jax.block_until_ready(work)

    orig = jnp.asarray(np.asarray(idz, dtype=np.int32))
    results: List[Dict[str, object]] = []

    for name, edges in edge_sets:
        n_bins = len(edges) - 1
        centers = jnp.asarray(edges, dtype=dtype)
        params = ffi.build_params(
            n_q=n, n_s=n, n_bins=n_bins, n_work=work_cap, self_query=True,
            triangular=True, mode="hard", r_max=float(edges[-1]), boxsize=BOX,
            temperature=1.0, eps=1e-60 if dtype == "float64" else 1e-30,
            r_safe=pair_r_safe(BOX, dtype), pair_scale=1.0,
            max_leaf_size=leaf)

        fwd = jax.jit(
            lambda q, c, k, o: ffi.forward(q, q, c, k, w, w, o, params))
        t_fwd = _median(lambda: fwd(posz, centers, work, orig), k=repeats)
        hist = np.asarray(fwd(posz, centers, work, orig), dtype=np.float64)
        accepted = float(hist.sum())

        # Backward over the same interaction list (the autodiff path already
        # reuses it, so this is the per-pair gradient cost, not a rebuild).
        g_ones = jnp.ones((n_bins,), dtype=dtype)

        def _bwd(q, c, k, o, gg):
            outs = ffi.backward(q, q, c, k, w, w, o, gg, params)
            # Materialise all four cotangents; the sum is a device scalar and
            # costs nothing against a multi-second kernel.
            return sum(jnp.sum(x) for x in outs)

        bwd = jax.jit(_bwd)
        t_bwd = _median(lambda: bwd(posz, centers, work, orig, g_ones),
                        k=repeats)

        out = {
            "binning": name, "dtype": dtype, "leaf_size": leaf, "n": n,
            "r_max": float(edges[-1]), "n_bins": n_bins,
            "n_nodes": n_nodes, "work_cap": work_cap, "n_work": n_work,
            "overflow": overflow, "candidate_pairs": cand,
            "accepted_pairs": accepted,
            "accept_fraction": accepted / cand if cand else float("nan"),
            "planes_s": t_planes, "traverse_s": t_trav, "forward_s": t_fwd,
            "backward_s": t_bwd,
            "ns_per_candidate_fwd":
                t_fwd * 1e9 / cand if cand else float("nan"),
            "ns_per_accepted_fwd":
                t_fwd * 1e9 / accepted if accepted else float("nan"),
            "counts": hist.tolist(),
        }
        print(f"  {dtype} leaf={leaf:4d} {name:6s}: bins={n_bins:4d} "
              f"cand={cand/1e9:8.2f}G acc={accepted/1e9:7.2f}G "
              f"accept={out['accept_fraction']:.4f} | fwd={t_fwd:6.2f}s "
              f"({out['ns_per_candidate_fwd']:.3f} ns/candidate, "
              f"{out['ns_per_accepted_fwd']:.3f} ns/accepted) "
              f"bwd={t_bwd:6.2f}s | "
              f"planes={t_planes:.2f}s trav={t_trav:.2f}s", flush=True)
        results.append(out)

    print(f"  {dtype} leaf={leaf}: nodes={n_nodes:,} work={n_work:,} "
          f"cap={work_cap:,} overflow={overflow} "
          f"cand={cand/1e9:.2f}G pairs", flush=True)
    del work, posz, idz, th, planes
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--catalog",
                    default=os.environ.get("JZRADIUS_CATALOG", CATALOG),
                    help="FITS catalogue to read (default: $JZRADIUS_CATALOG or "
                         "the path this benchmark was published with)")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--leaf", type=int, default=256)
    ap.add_argument("--leaves", default=None,
                    help="comma-separated leaf sizes (default: just --leaf)")
    ap.add_argument("--dtypes", default="float64,float32")
    ap.add_argument("--case", default="linear", choices=("log", "linear"))
    ap.add_argument("--presets", default="full,ten,one",
                    help="comma-separated binning presets: full (the benchmark "
                         "grid), ten (10 bins), one (a single bin)")
    ap.add_argument("--cap", type=int, default=1 << 27)
    ap.add_argument("--frontier", type=int, default=0,
                    help="explicit frontier capacity for the traversal "
                         "(0 = device heuristic; the handler clamps to 1<<24)")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = os.environ.get("JZRADIUS_ROOT",
                          "/home/dforero/coder/jzradius_dev/jzradius")
    if args.out and not os.path.isabs(args.out):
        args.out = os.path.join(root, args.out)

    print(f"device={jax.devices()[0].device_kind} jax={jax.__version__}",
          flush=True)
    pos64 = load(args.n, args.catalog)
    print(f"loaded {len(pos64):,} points", flush=True)
    # All presets share the outermost edge, so the traversal (which depends on
    # r_max, not on the binning) is identical across them: the only variable is
    # how many bins the leaf kernel has to search and accumulate.
    if args.case == "linear":
        hi = 149.01
        presets = {"full": np.arange(0.01, 150.0, 1.0),
                   "ten": np.linspace(0.01, hi, 11),
                   "one": np.array([0.01, hi])}
    else:
        presets = {"full": np.geomspace(0.5, 40.0, 26),
                   "ten": np.geomspace(0.5, 40.0, 11),
                   "one": np.array([0.5, 40.0])}
    names = args.presets.split(",")
    edge_sets = [(k, presets[k]) for k in names]
    r_max = max(float(e[-1]) for _, e in edge_sets)
    print(f"case={args.case} presets={names} r_max={r_max:.3f} "
          f"s_max/L={r_max / BOX:.4f}", flush=True)

    leaves = ([int(x) for x in args.leaves.split(",")] if args.leaves
              else [args.leaf])
    results = []
    for dtype in args.dtypes.split(","):
        for leaf in leaves:
            try:
                results.extend(run_case(pos64, edge_sets, leaf, dtype,
                                        args.cap, args.repeats, args))
            except Exception as exc:  # keep the rest of the sweep
                print(f"  {dtype} leaf={leaf}: FAILED {type(exc).__name__}: "
                      f"{str(exc)[:200]}", flush=True)
                results.append({"dtype": dtype, "leaf_size": leaf,
                                "error": f"{type(exc).__name__}: {exc}"})
    if args.out:
        with open(args.out, "w") as fh:
            json.dump({"catalog": args.catalog, "box": BOX, "case": args.case,
                       "r_max": r_max,
                       "edges": {k: v.tolist() for k, v in presets.items()},
                       "results": results}, fh, indent=2)
        print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
