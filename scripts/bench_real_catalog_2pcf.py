"""Real-catalogue 2pcf benchmark: jzradius (tree) vs cucount (mesh), GPU.

Runs the same AbacusSummit LRG clustering catalogue through both engines on a
periodic 2000 Mpc/h box, for

* log-spaced bins from 0.5 to 40 Mpc/h, and
* the linear grid ``np.arange(0.01, 150, 1)``,

times each forward pass, and plots the natural-estimator 2pcf
``xi = DD/RR - 1`` (analytic periodic RR) in the two requested panels.

Both cases are jitted.  At r_max = 149 Mpc/h the device interaction list is far
above the static estimate used inside a trace, so the linear case passes an
explicit ``max_work_items`` above the default; the traced path reads that as the
requested capacity (see ``_caps`` in histogram.py) and sizes the list once.  The
JSON records which path was timed.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from typing import Callable, Dict, List

# --- cucount bootstrap (before importing jax/cucount) ----------------------
CUCOUNT_ROOT = os.environ.get("CUCOUNT_ROOT", "/home/dforero/coder/cucount_dev")
sys.meta_path[:] = [
    f for f in sys.meta_path
    if "ScikitBuildRedirectingFinder" not in type(f).__name__
]
sys.path.insert(0, os.path.join(CUCOUNT_ROOT, ".devlib"))
sys.path.insert(0, CUCOUNT_ROOT)

os.environ.setdefault("JAX_ENABLE_X64", "1")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from cucount.jax import BinAttrs, MeshAttrs, Particles, count2  # noqa: E402
from jzradius.histogram import radius_softmax_histogram  # noqa: E402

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
    # Abacus boxes are centred on zero; both engines expect [0, BOX).
    pos += 0.5 * BOX
    return np.ascontiguousarray(pos)


def _sync() -> None:
    jax.block_until_ready(jnp.zeros(1, dtype=jnp.float32))


def _median_run(fn: Callable[[], object], repeats: int) -> Dict[str, float]:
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


def _median_cpu(fn: Callable[[], object], repeats: int) -> Dict[str, float]:
    fn()
    samples: List[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    return {
        "median": statistics.median(samples),
        "min": min(samples),
        "max": max(samples),
    }


def _pyfcfc_forward(pos: np.ndarray, edges: np.ndarray, *, soft: bool = False,
                    sigma: float | None = None) -> np.ndarray:
    from pyfcfc.boxes import py_compute_cf

    w = np.ones(len(pos), dtype=np.float64)
    kwargs = {}
    if soft:
        # Same request as bench_vs_pyfcfc.py: Gaussian soft histogram with
        # sigma = temperature / sqrt(2) and soft_pad=0 so the pair sets match.
        kwargs = dict(soft_hist=True, soft_sigma=sigma, soft_pad=0.0)
    res = py_compute_cf(
        [pos], [w], edges, None, 1,
        label=["A"], bin=0, pair=["AA"], box=BOX, verbose=False, **kwargs,
    )
    return np.asarray(res["pairs"]["AA"]) * np.asarray(res["normalization"]["AA"])


def _soft_centers(edges: np.ndarray) -> np.ndarray:
    """Bin centres as cucount derives them from the edges (arithmetic midpoints).

    jzradius takes explicit centres, cucount's soft kernel derives them from the
    bin edges; using the same convention is what makes the two count arrays
    comparable. Geometric midpoints would be the natural choice for log bins,
    but they would not be the same histogram.
    """
    edges = np.asarray(edges, dtype=np.float64)
    return 0.5 * (edges[:-1] + edges[1:])


def run_adjoint(pos: np.ndarray, *, edges: np.ndarray, temperature: float,
                repeats: int, leaf_size: int,
                max_work_items: int) -> Dict[str, object]:
    """Forward+backward on a soft histogram: jzradius vs cucount's analytic vjp.

    A hard count is piecewise constant in the pair separation, so its coordinate
    gradient is identically zero -- an adjoint benchmark has to use soft weights.
    Both codes get the same centres, sigma and loss ``sum(h^2)``; cucount counts
    ordered pairs, so its histogram is halved before the loss to compare the same
    quantity (and therefore the same gradient).
    """
    import cucount.jax.soft as ccsoft

    p = jnp.asarray(pos)
    edges = np.asarray(edges, dtype=np.float64)
    r_max = float(edges[-1])
    centers = _soft_centers(edges)
    sigma = float(temperature) / np.sqrt(2.0)
    battrs = BinAttrs(s=edges)
    mattrs = MeshAttrs(p, p, boxsize=BOX, battrs=battrs, periodic=True)

    def jz_soft(q):
        return radius_softmax_histogram(
            q, bin_centers=centers, temperature=temperature, boxsize=BOX,
            r_max=r_max, leaf_size=leaf_size, max_work_items=max_work_items,
        )

    def cc_soft(q):
        return ccsoft.count2_soft(
            Particles(q), Particles(q), battrs=battrs, soft_sigma=sigma,
            soft_norm="softmax", soft_accum="float64", mattrs=mattrs,
        )["weight"]

    def jz_loss(q):
        return jnp.sum(jz_soft(q) ** 2)

    def cc_loss(q):
        return jnp.sum((0.5 * cc_soft(q)) ** 2)

    jz_vg = jax.jit(jax.value_and_grad(jz_loss))
    cc_vg = jax.jit(jax.value_and_grad(cc_loss))

    jz_t = _median_run(lambda: jz_vg(p), repeats)
    cc_t = _median_run(lambda: cc_vg(p), repeats)

    # Histograms come from the forward functions, not from value_and_grad: that
    # returns the scalar loss, and comparing losses as if they were counts is a
    # trap this script already fell into once.
    h_jz = np.asarray(jz_soft(p), dtype=np.float64)
    h_cc = np.asarray(0.5 * cc_soft(p), dtype=np.float64)
    g_jz = np.asarray(jax.grad(jz_loss)(p), dtype=np.float64)
    g_cc = np.asarray(jax.grad(cc_loss)(p), dtype=np.float64)
    jax.block_until_ready((g_jz, g_cc))
    if not (np.all(np.isfinite(g_jz)) and np.all(np.isfinite(g_cc))):
        raise RuntimeError("adjoint produced non-finite gradients")
    scale = float(np.max(np.abs(g_cc)))
    corr = float(np.corrcoef(g_jz.ravel(), g_cc.ravel())[0, 1])

    return {
        "temperature": float(temperature),
        "sigma": sigma,
        "jzradius_fwd_bwd_s": jz_t,
        "cucount_fwd_bwd_s": cc_t,
        "speedup_adjoint_cc_over_jz": cc_t["median"] / jz_t["median"],
        "count_max_rel_diff": _rel(h_jz, h_cc),
        # Element-wise relative differences are meaningless here: individual
        # gradient components cancel to ~0, so the ratio explodes without any
        # real disagreement. Scale the L-infinity difference by the largest
        # component and keep the correlation as the shape check.
        "grad_max_abs_diff_over_scale": float(np.max(np.abs(g_jz - g_cc))) / scale,
        "grad_correlation": corr,
        "grad_scale": scale,
    }


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    denom = np.maximum(np.abs(b), 1e-300)
    return float(np.max(np.abs(a - b) / denom)) if b.size else 0.0


def run_case(pos: np.ndarray, edges: np.ndarray, *, repeats: int,
             leaf_size: int, max_work_items: int, jz_jit: bool,
             mode: str = "hard", temperature: float | None = None,
             adjoint: bool = False) -> Dict[str, object]:
    """One (binning mode, bin grid) comparison.

    ``mode="hard"`` is the pair-count comparison of the headline table;
    ``mode="soft"`` replaces the step kernel with jzradius's softmax over bins
    (``temperature``) and cucount's ``count2_soft`` with the equivalent normal-
    isation, which is the only setting in which an adjoint exists. The two modes
    are recorded as separate cases on purpose: a soft count is not a pair count,
    so the numbers must not be mixed.
    """
    n = len(pos)
    p = jnp.asarray(pos)
    edges = np.asarray(edges, dtype=np.float64)
    r_max = float(edges[-1])
    soft = mode == "soft"
    centers = _soft_centers(edges) if soft else None
    if soft and temperature is None:
        # Scale the kernel to the grid: half the median shell width keeps the
        # soft weights from collapsing onto one bin (nearly hard) or smearing
        # across the whole range.
        temperature = 0.5 * float(np.median(np.diff(edges)))
    sigma = (float(temperature) / np.sqrt(2.0)) if soft else None

    battrs = BinAttrs(s=edges)
    mattrs = MeshAttrs(p, p, boxsize=BOX, battrs=battrs, periodic=True)

    if soft:
        def jz_forward(q):
            return radius_softmax_histogram(
                q, bin_centers=centers, temperature=temperature, boxsize=BOX,
                r_max=r_max, leaf_size=leaf_size,
                max_work_items=max_work_items,
            )

        def cc_forward(q):
            import cucount.jax.soft as ccsoft

            return ccsoft.count2_soft(
                Particles(q), Particles(q), battrs=battrs, soft_sigma=sigma,
                soft_norm="softmax", soft_accum="float64", mattrs=mattrs,
            )["weight"]
    else:
        def jz_forward(q):
            return radius_softmax_histogram(
                q, bin_edges=edges, boxsize=BOX, r_max=r_max, mode="hard",
                leaf_size=leaf_size, max_work_items=max_work_items,
            )

        def cc_forward(q):
            return count2(
                Particles(q), Particles(q), battrs=battrs, mattrs=mattrs,
            )["weight"]

    jz_fn = jax.jit(jz_forward) if jz_jit else jz_forward
    cc_jit = jax.jit(cc_forward)

    jz_t = _median_run(lambda: jz_fn(p), repeats)
    cc_t = _median_run(lambda: cc_jit(p), repeats)
    py_t = _median_cpu(
        lambda: _pyfcfc_forward(pos, edges, soft=soft, sigma=sigma), repeats
    )

    ours = np.asarray(jz_fn(p))
    jax.block_until_ready(ours)
    theirs = np.asarray(cc_jit(p))
    jax.block_until_ready(theirs)
    py = _pyfcfc_forward(pos, edges, soft=soft, sigma=sigma)

    if not np.all(np.isfinite(ours)):
        raise RuntimeError(
            f"jzradius returned non-finite counts at r_max={r_max:.3f} "
            f"(leaf={leaf_size}, max_work_items={max_work_items}); "
            "raise the work cap or use the eager path"
        )

    case: Dict[str, object] = {
        "N": n,
        "kind_mode": f"{mode}",
        "binning": mode,
        "r_max": r_max,
        "n_bins": int(len(edges) - 1),
        "edges": edges.tolist(),
        "jz_mode": "jit" if jz_jit else "eager",
        "leaf_size": leaf_size,
        "max_work_items": max_work_items,
        "meshsize": [int(x) for x in mattrs.meshsize],
        "jzradius_forward_s": jz_t,
        "cucount_forward_s": cc_t,
        "pyfcfc_forward_s": py_t,
        "speedup_cc_over_jz": cc_t["median"] / jz_t["median"],
        "speedup_py_over_jz": py_t["median"] / jz_t["median"],
        "count_max_rel_diff": _rel(2.0 * ours, theirs),
        "count_max_rel_diff_pyfcfc": _rel(2.0 * ours, py),
        "dd_jzradius": ours.tolist(),
        "dd_cucount_unique": (0.5 * theirs).tolist(),
        "dd_pyfcfc_unique": (0.5 * py).tolist(),
    }
    if soft:
        case["temperature"] = float(temperature)
        case["sigma"] = sigma
        if adjoint:
            case["adjoint"] = run_adjoint(
                pos, edges=edges, temperature=float(temperature),
                repeats=repeats, leaf_size=leaf_size,
                max_work_items=max_work_items,
            )
    return case


def add_2pcf(case: Dict[str, object], n: int) -> None:
    edges = np.asarray(case["edges"], dtype=np.float64)
    dd = np.asarray(case["dd_jzradius"], dtype=np.float64)
    vol = (4.0 * np.pi / 3.0) * (edges[1:] ** 3 - edges[:-1] ** 3)
    # Unit weights: unordered random pairs in each shell.
    rr = 0.5 * n * (n - 1) * vol / BOX ** 3
    case["rr"] = rr.tolist()
    case["xi"] = (dd / rr - 1.0).tolist()


def make_plots(payload: Dict[str, object], out_prefix: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Hard and soft cases share a kind, so key on both; only the hard pair
    # counts have an xi to plot.
    cases = {(c["kind"], c.get("binning", "hard")): c for c in payload["cases"]}
    dev = payload["device"]
    if not any(k[1] == "hard" for k in cases):
        print("no hard case in the payload; nothing to plot")
        return

    fig, (ax_log, ax_lin) = plt.subplots(
        1, 2, figsize=(12.2, 4.9), layout="constrained",
    )

    def curves(ax, kind, yfun, xfun, ylabel, title, xscale):
        c = cases[(kind, "hard")]
        edges = np.asarray(c["edges"], dtype=np.float64)
        xi = np.asarray(c["xi"], dtype=np.float64)
        if xscale == "log":
            s = np.sqrt(edges[:-1] * edges[1:])
        else:
            s = 0.5 * (edges[:-1] + edges[1:])
        y = yfun(s, xi)
        ax.plot(s, y, ":", color="C2", lw=2.0, alpha=0.85,
                label=f"pyfcfc CPU/32th ({c['pyfcfc_forward_s']['median']:.2f} s)")
        ax.plot(s, y, "--", color="C3", lw=2.2, alpha=0.7,
                label=f"cucount mesh ({c['cucount_forward_s']['median']:.2f} s)")
        jz_label = "jzradius tree" + (
            "" if c["jz_mode"] == "jit" else " (eager)")
        ax.plot(s, y, "o", color="C0", ms=4.2, mfc="none", mew=1.0,
                label=f"{jz_label} ({c['jzradius_forward_s']['median']:.2f} s)")
        ax.set_xscale(xscale)
        if xscale == "log":
            ax.set_yscale("log")
        ax.set_xlabel(r"$s$ [Mpc/$h$]")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
        ax.text(
            0.03, 0.04,
            f"N={c['N']:,}  bins={c['n_bins']}  "
            f"parity cc/py={c['count_max_rel_diff']:.1e}/"
            f"{c['count_max_rel_diff_pyfcfc']:.1e}",
            transform=ax.transAxes, fontsize=8,
        )
        cs = cases.get((kind, "soft"))
        if cs is not None:
            note = (
                f"soft fwd: jz {cs['jzradius_forward_s']['median']:.2f}s, "
                f"cc {cs['cucount_forward_s']['median']:.2f}s"
            )
            adj = cs.get("adjoint")
            if adj:
                note += (
                    f"; fwd+bwd: jz {adj['jzradius_fwd_bwd_s']['median']:.2f}s, "
                    f"cc {adj['cucount_fwd_bwd_s']['median']:.2f}s"
                )
            ax.text(0.03, 0.115, note, transform=ax.transAxes, fontsize=8)

    curves(ax_log, "log", lambda s, xi: xi, None, r"$\xi(s)$",
           f"Log bins to 40 Mpc/$h$  ({dev})", "log")
    curves(ax_lin, "linear", lambda s, xi: s ** 2 * xi, None,
           r"$s^2\,\xi(s)$ [Mpc$^2/h^2$]",
           f"Linear bins to 150 Mpc/$h$  ({dev})", "linear")
    ax_lin.set_xlim(0.0, 152.0)

    for ext in ("png", "pdf"):
        fig.savefig(f"{out_prefix}.{ext}", dpi=160)
    print(f"wrote {out_prefix}.png / .pdf")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--catalog", default=os.environ.get("JZRADIUS_CATALOG", CAT),
                    help="FITS catalogue to read (default: $JZRADIUS_CATALOG or the path this benchmark was published with)")
    ap.add_argument("--n", type=int, default=None,
                    help="subsample size (default: all 7,178,983 objects)")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--leaf-size", type=int, default=128)
    ap.add_argument("--linear-leaf-size", type=int, default=256)
    ap.add_argument("--max-work-items", type=int, default=1 << 26)
    ap.add_argument("--linear-max-work-items", type=int, default=1 << 27)
    ap.add_argument("--mode", choices=("hard", "soft", "both"), default="both",
                    help="hard = pair counts (no adjoint exists: the coordinate "
                         "gradient is zero), soft = differentiable weights; "
                         "each mode is stored as its own case")
    ap.add_argument("--temperature", type=float, default=None,
                    help="soft-mode kernel width in Mpc/h; default is half the "
                         "median shell width of each grid")
    ap.add_argument("--adjoint", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="time the forward+backward pass of each soft case "
                         "(default; --no-adjoint skips it)")
    ap.add_argument("--out", default="benchmarks/real_catalog_2pcf.json")
    ap.add_argument("--fig", default="figures/real_catalog_2pcf")
    ap.add_argument("--plot-only", action="store_true",
                    help="replot an existing JSON without re-running the codes")
    args = ap.parse_args()

    # run_gpu.sh executes from a node-local copy of the workspace, so relative
    # artifact paths would land in a temp directory that disappears with the
    # job.  Resolve them against the repository checkout on shared storage.
    root = os.environ.get("JZRADIUS_ROOT",
                          "/home/dforero/coder/jzradius_dev/jzradius")
    if not os.path.isabs(args.out):
        args.out = os.path.join(root, args.out)
    if not os.path.isabs(args.fig):
        args.fig = os.path.join(root, args.fig)

    if args.plot_only:
        with open(args.out) as fh:
            payload = json.load(fh)
        make_plots(payload, args.fig)
        return

    import cucount
    import pyfcfc
    from pyfcfc.boxes import simd_info

    device = jax.devices()[0].device_kind
    threads = int(os.environ.get("OMP_NUM_THREADS", "1"))
    print(f"device={device}  jax={jax.__version__}  "
          f"cucount={getattr(cucount, '__version__', '?')}  "
          f"pyfcfc={pyfcfc.__version__} simd={simd_info()[1]} "
          f"threads={threads}", flush=True)

    t0 = time.time()
    pos = load_catalog(args.n, args.catalog)
    print(f"loaded {len(pos):,} points in {time.time()-t0:.1f}s", flush=True)

    log_edges = np.geomspace(0.5, 40.0, 26)
    lin_edges = np.arange(0.01, 150.0, 1.0)

    cases: List[Dict[str, object]] = []
    modes = ["hard", "soft"] if args.mode == "both" else [args.mode]
    if "soft" in modes:
        print(
            "soft cases run on the uniform (linear) grid only: with unequal bin "
            "widths cucount/pyfcfc weight each bin by its width (quadrature), "
            "while jzradius applies a categorical softmax; the two are different "
            "estimators, so a parity or gradient comparison would be meaningless",
            flush=True,
        )
    for kind, edges, leaf, cap, jz_jit in (
        ("log", log_edges, args.leaf_size, args.max_work_items, True),
        ("linear", lin_edges, args.linear_leaf_size,
         args.linear_max_work_items, True),
    ):
        for mode in modes:
            if mode == "soft" and not np.allclose(np.diff(edges), np.diff(edges)[0]):
                continue
            ts = time.time()
            case = run_case(
                pos, edges, repeats=args.repeats, leaf_size=leaf,
                max_work_items=cap, jz_jit=jz_jit, mode=mode,
                temperature=args.temperature,
                adjoint=args.adjoint and mode == "soft",
            )
            case["kind"] = kind
            if mode == "hard":
                # xi is defined for pair counts only; a soft histogram has no
                # shell counts to divide by RR.
                add_2pcf(case, len(pos))
            cases.append(case)
            line = (
                f"{kind:>6} {mode:<5}: jz({case['jz_mode']})="
                f"{case['jzradius_forward_s']['median']:.3f}s  "
                f"cc={case['cucount_forward_s']['median']:.3f}s  "
                f"py={case['pyfcfc_forward_s']['median']:.3f}s  "
                f"cc/jz={case['speedup_cc_over_jz']:.2f}x  "
                f"parity={case['count_max_rel_diff']:.1e}/"
                f"{case['count_max_rel_diff_pyfcfc']:.1e}  "
                f"mesh={case['meshsize']}"
            )
            if "adjoint" in case:
                adj = case["adjoint"]
                line += (
                    f"  | fwd+bwd jz={adj['jzradius_fwd_bwd_s']['median']:.3f}s "
                    f"cc={adj['cucount_fwd_bwd_s']['median']:.3f}s "
                    f"cc/jz={adj['speedup_adjoint_cc_over_jz']:.2f}x "
                    f"grad L-inf/scale="
                    f"{adj['grad_max_abs_diff_over_scale']:.1e} "
                    f"corr={adj['grad_correlation']:.4f}"
                )
            print(line + f"  ({time.time()-ts:.1f}s)", flush=True)

    payload = {
        "catalog": args.catalog,
        "N": len(pos),
        "box": BOX,
        "device": device,
        "jax_version": jax.__version__,
        "cucount_version": getattr(cucount, "__version__", None),
        "pyfcfc_version": pyfcfc.__version__,
        "pyfcfc_simd": simd_info()[1],
        "pyfcfc_threads": threads,
        "repeats": args.repeats,
        "convention": (
            "hard and soft cases are separate. hard: pair counts, cucount two "
            "copies (ordered) vs jzradius unique, xi = DD/RR - 1 with analytic "
            "periodic RR, unit weights. soft: same centres and sigma for both "
            "codes, loss sum(h^2); the adjoint block records forward+backward "
            "for jzradius and cucount's analytic vjp, and a gradient "
            "rel-difference. pyfcfc has no adjoint in this script."
        ),
        "cases": cases,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(payload, fh)
    print(f"wrote {args.out}")
    if args.fig:
        os.makedirs(os.path.dirname(os.path.abspath(args.fig)) or ".",
                    exist_ok=True)
        make_plots(payload, args.fig)


if __name__ == "__main__":
    main()
