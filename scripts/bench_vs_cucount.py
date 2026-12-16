"""Head-to-head pair-count benchmark: jzradius (tree) vs cucount (mesh, GPU).

Both engines are given the *same* points, periodic box, and hard bin edges, and
both count autocorrelation pairs once (jzradius unique convention; cucount is
called as two copies and the ordered count is twice the unique one).  Every
timing is the median of ``--repeats`` calls of the jitted forward after warm-up;
JAX compilation is outside the timed region.

cucount lives in a sibling workspace and has its own built extensions; the
import bootstrap below points at that build and drops scikit-build-core's
redirecting finder so the fresh .so files win over site-packages.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from typing import Callable, Dict, List

# --- cucount import bootstrap (must run before importing cucount) ----------
# A normal install is assumed: only do the source-tree bootstrap when the
# caller explicitly points at a checkout (this cluster's dev layout).  On a
# machine where cucount was pip-installed, CUCOUNT_ROOT stays unset and the
# import below just works.
CUCOUNT_ROOT = os.environ.get("CUCOUNT_ROOT")
if CUCOUNT_ROOT:
    sys.meta_path[:] = [
        f for f in sys.meta_path
        if "ScikitBuildRedirectingFinder" not in type(f).__name__
    ]
    # `.devlib` (the freshly built extensions) must precede the editable
    # install in site-packages, which may be older than the source tree.
    sys.path.insert(0, os.path.join(CUCOUNT_ROOT, "cucount"))
    sys.path.insert(0, os.path.join(CUCOUNT_ROOT, ".devlib"))

# cucount's hard kernel requires double precision, so the whole benchmark runs
# in float64 (jzradius accepts either dtype).  Set before importing jax.
os.environ.setdefault("JAX_ENABLE_X64", "1")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from cucount.jax import BinAttrs, MeshAttrs, Particles, count2  # noqa: E402
from jzradius.histogram import radius_softmax_histogram  # noqa: E402


def _sync() -> None:
    jax.block_until_ready(jnp.zeros(1, dtype=jnp.float32))


def _median_run(fn: Callable[[], object], repeats: int) -> Dict[str, float]:
    """Warm up twice, then time ``repeats`` runs; return median/min/max seconds."""
    for _ in range(2):
        jax.block_until_ready(fn())
    _sync()
    samples: List[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        jax.block_until_ready(out)
        _sync()
        samples.append(time.perf_counter() - t0)
    return {
        "median": statistics.median(samples),
        "min": min(samples),
        "max": max(samples),
    }


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    denom = np.maximum(np.abs(b), 1e-300)
    return float(np.max(np.abs(a - b) / denom)) if b.size else 0.0


def bench_case(n: int, *, repeats: int, box: float, r_max: float,
               n_bins: int, leaf_size: int,
               max_work_items: int) -> Dict[str, object]:
    rng = np.random.default_rng(1234)
    pos = np.ascontiguousarray(rng.uniform(0.0, box, (n, 3)))
    pos_j = jnp.asarray(pos)

    # Start above zero: cucount's diagonal (self) pairs then fall outside the
    # binning, exactly as jzradius' unique convention excludes them.
    ds = r_max / n_bins
    edges = np.linspace(ds, r_max, n_bins + 1)
    battrs = BinAttrs(s=edges)
    mattrs = MeshAttrs(pos_j, pos_j, boxsize=box, battrs=battrs, periodic=True)

    def jz_forward(p):
        return radius_softmax_histogram(
            p, bin_edges=edges, boxsize=box, r_max=r_max, mode="hard",
            leaf_size=leaf_size, max_work_items=max_work_items,
        )

    def cc_forward(p):
        return count2(
            Particles(p), Particles(p), battrs=battrs, mattrs=mattrs,
        )["weight"]

    jz_jit = jax.jit(jz_forward)
    cc_jit = jax.jit(cc_forward)

    jz_t = _median_run(lambda: jz_jit(pos_j), repeats)
    cc_t = _median_run(lambda: cc_jit(pos_j), repeats)

    ours = np.asarray(jz_jit(pos_j))
    jax.block_until_ready(ours)
    theirs = np.asarray(cc_jit(pos_j))
    jax.block_until_ready(theirs)

    return {
        "N": n,
        "box": box,
        "r_max": r_max,
        "n_bins": n_bins,
        "leaf_size": leaf_size,
        "meshsize": [int(x) for x in mattrs.meshsize],
        "jzradius_jit_forward_s": jz_t,
        "cucount_jit_forward_s": cc_t,
        "speedup": cc_t["median"] / jz_t["median"],
        # cucount is ordered (two copies), jzradius unique: 2 * ours == theirs.
        "count_max_rel_diff": _rel(2.0 * ours, theirs),
        "sum_jzradius": float(np.sum(ours)),
        "sum_cucount_half": 0.5 * float(np.sum(theirs)),
    }


def make_plots(payload: Dict[str, object], out_prefix: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cases = sorted(payload["cases"], key=lambda c: c["N"])
    ns = [c["N"] for c in cases]
    dev = payload["device"]

    fig, (ax_t, ax_s) = plt.subplots(
        1, 2, figsize=(11.0, 4.4), layout="constrained"
    )

    ax_t.plot(ns, [c["jzradius_jit_forward_s"]["median"] for c in cases],
              "-o", color="C0", lw=1.8, ms=6, label="jzradius (tree, GPU)")
    ax_t.plot(ns, [c["cucount_jit_forward_s"]["median"] for c in cases],
              "--s", color="C3", lw=1.6, ms=5, label="cucount (mesh, GPU)")
    ax_t.set_xscale("log")
    ax_t.set_yscale("log")
    ax_t.set_xlabel(r"$N$")
    ax_t.set_ylabel("forward wall time [s]")
    ax_t.set_title(f"Hard pair counts, periodic box\n{dev}, "
                   f"{payload['n_bins']} bins to r_max={payload['r_max']}")
    ax_t.grid(alpha=0.3, which="both")
    ax_t.legend(fontsize=8)
    par = max(c["count_max_rel_diff"] for c in cases)
    ax_t.text(0.03, 0.05, f"2·jzradius vs cucount: max rel diff {par:.1e}",
              transform=ax_t.transAxes, fontsize=8)

    ax_s.plot(ns, [c["speedup"] for c in cases], "-o", color="C2",
              lw=1.8, ms=6)
    ax_s.axhline(1.0, color="k", lw=0.9)
    ax_s.set_xscale("log")
    ax_s.set_yscale("log")
    ax_s.set_xlabel(r"$N$")
    ax_s.set_ylabel("cucount time / jzradius time")
    ax_s.set_title("Speedup (>1 = jzradius faster)")
    ax_s.grid(alpha=0.3, which="both")
    for c in cases:
        ax_s.annotate(f"{c['speedup']:.2f}×", (c["N"], c["speedup"]),
                      textcoords="offset points", xytext=(0, 7),
                      ha="center", fontsize=7)

    for ext in ("png", "pdf"):
        fig.savefig(f"{out_prefix}.{ext}", dpi=160)
    print(f"wrote {out_prefix}.png / .pdf")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, nargs="+",
                    default=[1000, 10000, 50000, 100000, 300000])
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--leaf-size", type=int, default=32)
    ap.add_argument("--box", type=float, default=1.0)
    ap.add_argument("--r-max", type=float, default=0.05)
    ap.add_argument("--n-bins", type=int, default=20)
    ap.add_argument("--max-work-items", type=int, default=1 << 22)
    ap.add_argument("--out", default="benchmarks/vs_cucount.json")
    ap.add_argument("--fig", default="figures/bench_vs_cucount")
    args = ap.parse_args()

    import cucount

    device = jax.devices()[0].device_kind
    print(f"device={device}  jax={jax.__version__}  "
          f"cucount={getattr(cucount, '__version__', '?')}", flush=True)

    cases: List[Dict[str, object]] = []
    for n in args.n:
        t0 = time.time()
        case = bench_case(
            n, repeats=args.repeats, box=args.box, r_max=args.r_max,
            n_bins=args.n_bins, leaf_size=args.leaf_size,
            max_work_items=args.max_work_items,
        )
        cases.append(case)
        print(
            f"N={n:>7}  jz={1e3*case['jzradius_jit_forward_s']['median']:9.3f}ms  "
            f"cc={1e3*case['cucount_jit_forward_s']['median']:9.3f}ms  "
            f"speedup={case['speedup']:7.2f}x  "
            f"parity={case['count_max_rel_diff']:.1e}  "
            f"mesh={case['meshsize']}  ({time.time()-t0:.1f}s)",
            flush=True,
        )

    payload = {
        "device": device,
        "jax_version": jax.__version__,
        "cucount_root": CUCOUNT_ROOT,
        "cucount_version": getattr(cucount, "__version__", None),
        "cwd": os.getcwd(),
        "repeats": args.repeats,
        "box": args.box,
        "r_max": args.r_max,
        "n_bins": args.n_bins,
        "max_work_items": args.max_work_items,
        "convention": "hard bins; cucount ordered (2 copies) vs jzradius unique",
        "cases": cases,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"wrote {args.out}")
    if args.fig:
        os.makedirs(os.path.dirname(os.path.abspath(args.fig)) or ".",
                    exist_ok=True)
        make_plots(payload, args.fig)


if __name__ == "__main__":
    main()
