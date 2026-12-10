"""Multi-device scaling benchmark (plan Phase 6-lite): real LRG data x random.

Measures the sharded cross-correlation on an AbacusSummit LRG catalogue at
D = 1, 2, 3 devices (one node of L40S) and reports strong scaling against the
plain single-device call.  Bins are the 20 log-spaced edges from 0.5 to 40
Mpc/h used by the 2pcf benchmark, hard-counted with unit weights.

Every D > 1 result is checked against the plain call: unit-weight hard counts
are integers held exactly in float64, so the comparison is *bit equality*, not
a tolerance.  That is the correctness guard that makes the timing table
meaningful -- a shard dropped or double-counted would show up as a different
integer, not as a slightly different runtime.

The query catalogue is the data; the source is a random catalogue of the same
size over the same box (the usual DD/DR pair for an estimator), so the work per
query is representative of a clustering measurement.

Usage (single node, all visible GPUs)::

    srun -p gpu -w gn01 --gpus=l40s:3 -n1 -c 32 --mem=64G -t 0:30:00 \
        bash scratch/run_gpu.sh "$PWD/jzradius" script scripts/bench_multidevice.py
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from typing import Callable, Dict, List

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
# Counts here reach ~1e9.  float32 has a 2**24 integer horizon, so without x64
# the histogram itself rounds and "bit-identical" becomes meaningless (it
# differs by float32 ulps in the high-count outer bins -- observed before this
# line existed).  The *library* never forces x64; this benchmark explicitly
# opts in, exactly like scripts/bench_real_catalog_2pcf.py.
os.environ.setdefault("JAX_ENABLE_X64", "1")

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from jzradius import create_sharding_mesh, radius_softmax_histogram  # noqa: E402

CAT = (
    "/home/dforero/cosmo3d/desi/mocks/cai/abacus_HF/DR2_v1.0/"
    "AbacusSummit_base_c000_ph000/Boxes/LRG/"
    "abacus_HF_LRG_0p500_DR2_v1.0_AbacusSummit_base_c000_ph000_clustering.dat.fits"
)
BOX = 2000.0
ROOT = os.environ.get("JZRADIUS_ROOT", os.path.dirname(os.path.dirname(__file__)))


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
    pos += 0.5 * BOX  # Abacus boxes are centred on zero
    return np.ascontiguousarray(pos)


def _sync() -> None:
    jax.block_until_ready(jnp.zeros(1))


def _median(fn: Callable[[], object], repeats: int) -> Dict[str, float]:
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


def _gpu_count() -> int:
    return len([d for d in jax.devices() if d.platform in ("gpu", "cuda")])


def run_case(q_np, s_np, edges, *, ndev, leaf_size, max_work_items, repeats,
             corr="cross", jit=True):
    q = jnp.asarray(q_np)
    s = jnp.asarray(s_np)
    r_max = float(edges[-1])
    # ndev == 0 means "no sharding_mesh keyword at all": the plain path, used
    # to price the shard_map wrapper itself.
    mesh = None if ndev == 0 else create_sharding_mesh((ndev,))

    def forward(q_, s_):
        if corr == "self":
            return radius_softmax_histogram(
                q_, bin_edges=edges, boxsize=BOX, r_max=r_max, mode="hard",
                leaf_size=leaf_size, max_work_items=max_work_items,
                sharding_mesh=mesh,
            )
        return radius_softmax_histogram(
            q_, s_, bin_edges=edges, boxsize=BOX, r_max=r_max, mode="hard",
            leaf_size=leaf_size, max_work_items=max_work_items,
            sharding_mesh=mesh,
        )

    fn = jax.jit(forward) if jit else forward
    timing = _median(lambda: fn(q, s), repeats)
    counts = np.asarray(fn(q, s))
    jax.block_until_ready(counts)
    return {
        "corr": corr,
        "devices": int(ndev),
        "mesh": None if mesh is None else list(mesh.shape),
        "leaf_size": leaf_size,
        "max_work_items": max_work_items,
        "n_bins": int(len(edges) - 1),
        "r_max": r_max,
        "forward_s": timing,
        "pairs": float(counts.sum()),
        "counts": counts.tolist(),
    }


def plot_scaling(payloads: List[Dict[str, object]], fig_prefix: str) -> None:
    """Draw wall time and speedup vs devices for one or both correlations."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax_t, ax_s) = plt.subplots(
        1, 2, figsize=(10.0, 4.0), layout="constrained"
    )
    colors = {"cross": "C0", "self": "C3"}
    for payload in payloads:
        cases = sorted(payload["cases"], key=lambda c: c["devices"])
        corr = payload["corr"]
        col = colors.get(corr, "C2")
        devs = [c["devices"] for c in cases]
        times = [c["forward_s"]["median"] for c in cases]
        speed = [c["speedup_vs_D1"] for c in cases]
        n = payload["N_data"]
        ax_t.plot(devs, times, "-o", color=col, lw=1.8, ms=6,
                  label=f"{corr} (N={n:,})")
        ax_s.plot(devs, speed, "-o", color=col, lw=1.8, ms=6,
                  label=f"{corr} (N={n:,})")
    all_devs = sorted({d for p in payloads for d in
                       (c["devices"] for c in p["cases"])})
    if all_devs:
        ax_t.plot(all_devs, [all_devs[0] * 0 + all_devs[0] / d for d in all_devs],
                  "k--", lw=0.9, label="ideal 1/D")
        ax_s.plot(all_devs, all_devs, "k--", lw=0.9, label="ideal")
    ax_t.set_xlabel("devices $D$")
    ax_t.set_ylabel("forward wall time [s]")
    ax_t.set_title("Sharded pair counting: strong scaling")
    ax_t.set_xticks(all_devs)
    ax_t.grid(alpha=0.3)
    ax_t.legend(fontsize=7)
    ax_s.set_xlabel("devices $D$")
    ax_s.set_ylabel("speedup vs $D=1$")
    ax_s.set_title("Speedup (counts bit-identical)")
    ax_s.set_xticks(all_devs)
    ax_s.grid(alpha=0.3)
    ax_s.legend(fontsize=7)
    os.makedirs(os.path.dirname(fig_prefix), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{fig_prefix}.{ext}", dpi=160)
    print(f"wrote {fig_prefix}.png/.pdf")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", default=os.environ.get("JZRADIUS_CATALOG", CAT),
                    help="FITS catalogue to read (default: $JZRADIUS_CATALOG or "
                         "the path this benchmark was published with)")
    ap.add_argument("--n", type=int, default=0,
                    help="catalogue size; 0 means the whole file")
    ap.add_argument("--devices", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--leaf", type=int, default=128)
    ap.add_argument("--max-work-items", type=int, default=1 << 24)
    ap.add_argument("--bins", type=int, default=20)
    ap.add_argument("--corr", choices=("cross", "self"), default="cross",
                    help="cross = data x random (query sharded); "
                         "self = the data against itself (Phase 2)")
    ap.add_argument("--out", default=os.path.join(
        ROOT, "benchmarks", "multidevice_scaling.json"))
    ap.add_argument("--fig", default=os.path.join(
        ROOT, "figures", "multidevice_scaling"),
        help="plot prefix; combines --plot inputs with this run's result")
    ap.add_argument("--plot", nargs="+", default=None,
                    help="JSON payloads to plot with --plot-only")
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()

    if args.plot_only:
        paths = args.plot or [
            os.path.join(ROOT, "benchmarks", "multidevice_scaling.json"),
            os.path.join(ROOT, "benchmarks", "multidevice_scaling_self.json"),
        ]
        payloads = []
        for path in paths:
            if not os.path.exists(path):
                continue
            with open(path) as fh:
                payloads.append(json.load(fh))
        if not payloads:
            print("no payloads to plot", file=sys.stderr)
            return 2
        plot_scaling(payloads, args.fig)
        return 0

    n_avail = _gpu_count()
    requested = [d for d in args.devices if 1 <= d <= n_avail]
    skipped = [d for d in args.devices if d > n_avail]
    print(f"jax devices: {n_avail} gpu -> testing {requested}"
          + (f", skipping {skipped}" if skipped else ""))

    pos = load_catalog(args.n if args.n > 0 else None, args.catalog)
    n = len(pos)
    rng = np.random.default_rng(7)
    src = rng.uniform(0.0, BOX, size=pos.shape)
    edges = np.geomspace(0.5, 40.0, args.bins + 1)
    print(f"N_data={n} N_random={len(src)} bins={args.bins} "
          f"r_max={edges[-1]:.1f} leaf={args.leaf}")

    cases = []
    for ndev in requested:
        case = run_case(pos, src, edges, ndev=ndev,
                        leaf_size=args.leaf,
                        max_work_items=args.max_work_items,
                        repeats=args.repeats, corr=args.corr)
        t = case["forward_s"]["median"]
        print(f"  D={ndev}: {t:8.3f} s   pairs={case['pairs']:.0f}")
        cases.append(case)

    # Plain (no mesh keyword) reference at D=1, to price the shard_map wrapper.
    plain = run_case(pos, src, edges, ndev=0, leaf_size=args.leaf,
                     max_work_items=args.max_work_items, repeats=args.repeats,
                     corr=args.corr)
    print(f"  D=0 (plain): {plain['forward_s']['median']:8.3f} s")

    ref = np.asarray(cases[0]["counts"], dtype=np.float64)
    base = cases[0]["forward_s"]["median"]
    for case in cases:
        case["speedup_vs_D1"] = base / case["forward_s"]["median"]
        case["efficiency"] = case["speedup_vs_D1"] / case["devices"]
        counts = np.asarray(case["counts"], dtype=np.float64)
        case["counts_bit_identical_to_D1"] = bool(np.array_equal(counts, ref))
        case["counts_max_rel_diff_vs_D1"] = float(
            np.max(np.abs(counts - ref) / np.maximum(np.abs(ref), 1.0))
        )

    result = {
        "corr": args.corr,
        "catalog": args.catalog,
        "N_data": n,
        "N_random": int(len(src)),
        "boxsize": BOX,
        "edges": edges.tolist(),
        "jax_devices": n_avail,
        "jax_version": jax.__version__,
        "cases": cases,
        "plain_D1": plain,
        "plain_vs_sharded_D1": (
            plain["forward_s"]["median"] / base
        ),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=2)
    print(f"wrote {args.out}")
    plot_scaling([result], args.fig)
    bad = [c["devices"] for c in cases if not c["counts_bit_identical_to_D1"]]
    if bad:
        print(f"ERROR: counts not bit-identical at D={bad}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
