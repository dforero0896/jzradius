"""Anisotropic pair-count benchmark: multipoles, ``theta`` and ``(rp, pi)``.

Times the jzradius kernels from ``PLAN_MULTIPOLES.md`` (M1-M7) on a sweep of
catalogue sizes, forward and adjoint, and (when cucount is importable) checks
parity of the hard cases against it.  One JSON artifact and one figure are
written per run, so the numbers in ``docs/benchmarks.md`` are reproducible with
a single command:

    python scripts/bench_anisotropic.py --n 100000 1000000 \
        --out benchmarks/anisotropic.json --fig figures/anisotropic

Families (``--families`` to select a subset):

``multipoles``
    ``binning="s"`` with ``ells=(0,)``/``(0,2)``/``(0,2,4)`` in ``mode="hard"``
    plus a ``mode="gaussian"`` ``(0,2,4)`` case.  Cubed sphere of ``N`` points in
    a periodic box.
``theta``
    ``binning="theta"`` on ``N`` random unit vectors, ``mode="hard"``,
    ``"gaussian"`` and ``"softmax"``.
``rp_pi``
    ``binning="rp_pi"``, ``mode="hard"``, ``"gaussian"`` (both axes) and
    ``"softmax"`` (both axes).

Every timing is the median of ``--repeats`` jitted calls after warm-up; JAX
compilation is outside the timed region.  The adjoint case times
``jax.grad(lambda p: sum(counts))`` with respect to the positions.

Cucount is optional: with no cucount install the hard cases still run and the
JSON records ``"oracle": "unavailable"``.  Parity is only computed in float64
(cucount's hard kernels require it).  No part of this script forces
``jax_enable_x64``: that switch is set only when ``--dtype float64`` (the
default, because that is what the oracles use) and the process is the one that
pays for it.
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
    sys.path.insert(0, os.path.join(CUCOUNT_ROOT, "cucount"))
    sys.path.insert(0, os.path.join(CUCOUNT_ROOT, ".devlib"))

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax  # noqa: E402

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from jzradius.histogram import radius_softmax_histogram  # noqa: E402

CAT = (
    "/home/dforero/cosmo3d/desi/mocks/cai/abacus_HF/DR2_v1.0/"
    "AbacusSummit_base_c000_ph000/Boxes/LRG/"
    "abacus_HF_LRG_0p500_DR2_v1.0_AbacusSummit_base_c000_ph000_clustering.dat.fits"
)
BOX = 2000.0

FAMILIES = ("multipoles", "theta", "rp_pi")


# --------------------------------------------------------------------------
# inputs
# --------------------------------------------------------------------------
def load_catalog(n: int | None, path: str = CAT) -> np.ndarray:
    """Read a FITS catalogue and centre it in ``[0, BOX)``."""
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


def load_positions(n: int, args) -> np.ndarray:
    if args.catalog:
        return load_catalog(n, args.catalog)
    rng = np.random.default_rng(1234 + n)
    return np.ascontiguousarray(rng.uniform(0.0, args.box, size=(n, 3)))


def unit_sphere(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return np.ascontiguousarray(v)


# --------------------------------------------------------------------------
# timing
# --------------------------------------------------------------------------
def _sync() -> None:
    jax.block_until_ready(jnp.zeros(1, dtype=jnp.float32))


def _median_run(fn: Callable[[], object], repeats: int) -> Dict[str, float]:
    for _ in range(2):
        jax.block_until_ready(fn())
    _sync()
    samples: List[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        jax.block_until_ready(fn())
        _sync()
        samples.append(time.perf_counter() - t0)
    return {
        "median": statistics.median(samples),
        "min": min(samples),
        "max": max(samples),
    }


def _rel(a, b) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    denom = np.maximum(np.abs(b), 1e-300)
    return float(np.max(np.abs(a - b) / denom)) if b.size else 0.0


# --------------------------------------------------------------------------
# case definitions
# --------------------------------------------------------------------------
def case_defs(args) -> List[Dict[str, object]]:
    """The case matrix: name, family, mode and the kernel kwargs."""
    cases: List[Dict[str, object]] = []
    theta_edges = np.linspace(1.0, 20.0, 13)
    rp_edges = np.linspace(1.0, args.rp_max, args.n_rp + 1)
    pi_edges = np.linspace(-args.pi_max, args.pi_max, 2 * args.n_rp + 1)
    rp_mid = 0.5 * (rp_edges[:-1] + rp_edges[1:])
    pi_mid = 0.5 * (pi_edges[:-1] + pi_edges[1:])

    if "multipoles" in args.families:
        for ells in ((0,), (0, 2), (0, 2, 4)):
            for mode in ("hard",):
                cases.append({
                    "name": "s_" + mode + "_" + "".join(map(str, ells)),
                    "family": "multipoles", "mode": mode,
                    # An explicit r_max keeps the traced call host-free; it
                    # is also the traversal window the plan quotes.
                    "kwargs": {
                        "bin_edges": args.s_edges, "binning": "s",
                        "ells": ells, "los": "z", "r_max": float(args.s_max),
                    },
                })
        cases.append({
            "name": "s_gaussian_024",
            "family": "multipoles", "mode": "gaussian",
            "kwargs": {
                "bin_edges": args.s_edges, "binning": "s", "ells": (0, 2, 4),
                "los": "z", "r_max": float(args.s_max),
            },
        })

    if "theta" in args.families:
        for mode in ("hard", "gaussian"):
            cases.append({
                "name": "theta_" + mode,
                "family": "theta", "mode": mode,
                "kwargs": {"bin_edges": theta_edges, "binning": "theta"},
            })
        cases.append({
            "name": "theta_softmax",
            "family": "theta", "mode": "softmax",
            # theta always takes its *edges* in degrees; the kernel derives
            # the angular centres itself for the softmax weights.
            "kwargs": {"bin_edges": theta_edges, "binning": "theta",
                       "temperature": args.theta_temperature},
        })

    if "rp_pi" in args.families:
        cases.append({
            "name": "rp_pi_hard",
            "family": "rp_pi", "mode": "hard",
            "kwargs": {"bin_edges": rp_edges, "bin_edges2": pi_edges,
                       "binning": "rp_pi", "los": args.rp_los},
        })
        cases.append({
            "name": "rp_pi_gaussian_both",
            "family": "rp_pi", "mode": "gaussian",
            "kwargs": {"bin_edges": rp_edges, "bin_edges2": pi_edges,
                       "binning": "rp_pi", "los": args.rp_los,
                       "temperature": args.rp_temperature},
        })
        cases.append({
            "name": "rp_pi_gaussian_rp",
            "family": "rp_pi", "mode": "gaussian",
            "kwargs": {"bin_edges": rp_edges, "bin_edges2": pi_edges,
                       "binning": "rp_pi", "los": args.rp_los,
                       "temperature": args.rp_temperature,
                       "soft_axes": "rp"},
        })
        cases.append({
            "name": "rp_pi_softmax_both",
            "family": "rp_pi", "mode": "softmax",
            "kwargs": {"bin_centers": rp_mid, "bin_edges2": pi_mid,
                       "binning": "rp_pi", "los": args.rp_los,
                       "temperature": args.rp_temperature},
        })
    return cases


def _positions_for(case: Dict[str, object], pos, pos_unit, args):
    return pos_unit if case["family"] == "theta" else pos


def _call(case: Dict[str, object], p, w, args):
    kw = dict(case["kwargs"])
    if case["family"] == "theta":
        kw.setdefault("temperature", 0.05)
        return radius_softmax_histogram(
            p, None, mode=case["mode"], boxsize=None, periodic=False,
            weights_query=w, weights_source=w, self_query=True,
            pair_convention="unique", leaf_size=args.leaf_size,
            max_work_items=int(args.max_work_items), **kw,
        )
    return radius_softmax_histogram(
        p, None, mode=case["mode"], boxsize=args.box,
        weights_query=w, weights_source=w, self_query=True,
        pair_convention="unique", leaf_size=args.leaf_size,
        max_work_items=int(args.max_work_items), **kw,
    )


# --------------------------------------------------------------------------
# optional oracles (cucount only; pyfcfc is used by the oracle script)
# --------------------------------------------------------------------------
def cucount_counts(case: Dict[str, object], pos, w, args):
    """Ordered cucount hard counts for the cases cucount can serve."""
    if case["mode"] != "hard":
        return None
    try:
        from cucount.jax import BinAttrs, MeshAttrs, Particles, count2
    except ImportError:
        return None
    p = Particles(jnp.asarray(pos), jnp.asarray(w))
    kw = case["kwargs"]
    if case["family"] == "multipoles":
        battrs = BinAttrs(s=kw["bin_edges"], pole=(kw["ells"], kw["los"]))
        mattrs = MeshAttrs(p, p, boxsize=args.box, battrs=battrs, periodic=True)
        # cucount reports ordered pairs; the caller doubles jzradius' unique
        # count before comparing.
        return np.asarray(count2(p, p, battrs=battrs, mattrs=mattrs)["weight"])
    if case["family"] == "rp_pi":
        battrs = BinAttrs(rp=(kw["bin_edges"], kw["los"]),
                          pi=(kw["bin_edges2"], kw["los"]))
        mattrs = MeshAttrs(p, p, boxsize=args.box, battrs=battrs, periodic=True)
        return np.asarray(count2(p, p, battrs=battrs, mattrs=mattrs)["weight"])
    return None  # no cucount theta frontend


# --------------------------------------------------------------------------
# one case
# --------------------------------------------------------------------------
def bench_case(case: Dict[str, object], pos, pos_unit, args) -> Dict[str, object]:
    n = len(pos)
    w = np.ones(n, dtype=np.float64)
    p = jnp.asarray(pos, dtype=args.jnp_dtype)
    pu = jnp.asarray(pos_unit, dtype=args.jnp_dtype)
    wj = jnp.asarray(w, dtype=args.jnp_dtype)
    p_case = _positions_for(case, p, pu, args)

    forward = jax.jit(lambda x, wt: _call(case, x, wt, args))
    fwd_t = _median_run(lambda: forward(p_case, wj), args.repeats)
    out = np.asarray(forward(p_case, wj))
    jax.block_until_ready(out)

    row: Dict[str, object] = {
        "case": case["name"],
        "family": case["family"],
        "mode": case["mode"],
        "N": n,
        "config": {
            k: (list(v) if isinstance(v, tuple) else v)
            for k, v in case["kwargs"].items()
            if k not in ("bin_edges", "bin_edges2", "bin_centers")
        },
        "n_bins": list(out.shape),
        "forward_s": fwd_t,
        "count_sum": float(np.sum(out)),
    }

    if args.adjoint:
        def loss(x, wt):
            return jnp.sum(_call(case, x, wt, args))

        grad = jax.jit(jax.grad(loss, argnums=0))
        try:
            adj_t = _median_run(lambda: grad(p_case, wj), args.repeats)
            g = grad(p_case, wj)
            jax.block_until_ready(g)
            row["adjoint_s"] = adj_t
            row["adjoint_over_forward"] = adj_t["median"] / fwd_t["median"]
            row["grad_finite"] = bool(np.all(np.isfinite(np.asarray(g))))
        except Exception as exc:  # keep the forward numbers of the run
            row["adjoint_error"] = f"{type(exc).__name__}: {exc}"

    if args.oracle == "cucount" and args.jnp_dtype == jnp.float64:
        ref = cucount_counts(case, pos, w, args)
        if ref is None:
            row["oracle"] = "unavailable"
        else:
            row["oracle"] = "cucount"
            row["oracle_max_rel"] = _rel(2.0 * out, ref)
    else:
        row["oracle"] = "skipped"
    return row


# --------------------------------------------------------------------------
# ratio table (PLAN_MULTIPOLES.md section 7 targets)
# --------------------------------------------------------------------------
def add_ratios(rows: List[Dict[str, object]]) -> None:
    """Normalise each case against the hard monopole at the same N."""
    base = {r["N"]: r for r in rows if r["case"] == "s_hard_0"}
    for r in rows:
        b = base.get(r["N"])
        if b is not None:
            r["over_hard_monopole"] = (
                r["forward_s"]["median"] / b["forward_s"]["median"]
            )


# --------------------------------------------------------------------------
# plots
# --------------------------------------------------------------------------
FAMILY_STYLE = {
    "multipoles": ("C0", "o"),
    "theta": ("C1", "s"),
    "rp_pi": ("C2", "^"),
}
MODE_STYLE = {"hard": "-", "gaussian": "--", "softmax": ":"}


def make_plots(payload: Dict[str, object], prefix: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = payload["cases"]
    dev = payload.get("device", "?")
    ns = sorted({r["N"] for r in rows})
    names = [r["case"] for r in rows if r["N"] == ns[0]]

    fig, (ax_f, ax_r) = plt.subplots(1, 2, figsize=(12.4, 4.6),
                                     layout="constrained")
    for name in names:
        series = sorted((r for r in rows if r["case"] == name),
                        key=lambda r: r["N"])
        fam = series[0]["family"]
        mode = series[0]["mode"]
        color, marker = FAMILY_STYLE.get(fam, ("C7", "x"))
        ax_f.plot([r["N"] for r in series],
                  [r["forward_s"]["median"] for r in series],
                  marker=marker, ls=MODE_STYLE.get(mode, "-"), color=color,
                  lw=1.5, ms=5,
                  label=f"{name}" if len(ns) > 1 else name)
        if payload["adjoint"]:
            have = [r for r in series if "adjoint_over_forward" in r]
            if have:
                ax_r.plot([r["N"] for r in have],
                          [r["adjoint_over_forward"] for r in have],
                          marker=marker, ls=MODE_STYLE.get(mode, "-"),
                          color=color, lw=1.5, ms=5)

    ax_f.set_xscale("log")
    ax_f.set_yscale("log")
    ax_f.set_xlabel(r"$N$")
    ax_f.set_ylabel("forward wall time [s]")
    ax_f.set_title(f"Anisotropic kernels ({dev})")
    ax_f.grid(alpha=0.3, which="both")
    if len(ns) == 1:
        ax_f.set_xticks(ns)
        ax_f.tick_params(axis="x", labelrotation=15)
    ax_f.legend(fontsize=7, ncol=2)

    ax_r.axhline(1.0, color="k", lw=0.9)
    ax_r.axhline(3.0, color="k", lw=0.7, ls=":")
    ax_r.set_xscale("log")
    ax_r.set_xlabel(r"$N$")
    ax_r.set_ylabel("adjoint / forward")
    ax_r.set_title("Adjoint cost (dotted: 3x budget)")
    ax_r.grid(alpha=0.3, which="both")

    par = [r["oracle_max_rel"] for r in rows if "oracle_max_rel" in r]
    if par:
        ax_r.text(0.03, 0.05, f"max parity error vs cucount: {max(par):.1e}",
                  transform=ax_r.transAxes, fontsize=8)

    for ext in ("png", "pdf"):
        fig.savefig(f"{prefix}.{ext}", dpi=160)
    print(f"wrote {prefix}.png / .pdf")


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, nargs="+", default=[100_000, 1_000_000])
    ap.add_argument("--catalog", default=os.environ.get("JZRADIUS_CATALOG"),
                    help="FITS catalogue; default: a uniform random box")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--families", nargs="+", default=list(FAMILIES),
                    choices=list(FAMILIES))
    ap.add_argument("--dtype", choices=("float32", "float64"),
                    default="float64",
                    help="float64 (default) is what the oracles use; float32 "
                         "is supported by the kernels")
    ap.add_argument("--oracle", choices=("cucount", "none"), default="cucount")
    ap.add_argument("--leaf-size", type=int, default=128)
    ap.add_argument("--max-work-items", type=int, default=1 << 26)
    ap.add_argument("--adjoint", action=argparse.BooleanOptionalAction,
                    default=True)
    ap.add_argument("--box", type=float, default=BOX)
    ap.add_argument("--s-max", type=float, default=40.0)
    ap.add_argument("--n-s", type=int, default=20)
    ap.add_argument("--rp-max", type=float, default=40.0)
    ap.add_argument("--pi-max", type=float, default=60.0)
    ap.add_argument("--n-rp", type=int, default=10)
    ap.add_argument("--rp-los", default="z")
    ap.add_argument("--rp-temperature", type=float, default=2.0,
                    help="softmax/Gaussian temperature in Mpc (soft rp_pi)")
    ap.add_argument("--theta-temperature", type=float, default=0.05,
                    help="softmax temperature in radians (soft theta)")
    ap.add_argument("--out", default="benchmarks/anisotropic.json")
    ap.add_argument("--fig", default="figures/anisotropic")
    ap.add_argument("--plot-only", action="store_true",
                    help="replot an existing JSON without re-running")
    args = ap.parse_args()

    if args.dtype == "float64":
        os.environ.setdefault("JAX_ENABLE_X64", "1")
        jax.config.update("jax_enable_x64", True)
    args.jnp_dtype = jnp.float64 if args.dtype == "float64" else jnp.float32
    args.s_edges = np.geomspace(0.5, args.s_max, args.n_s + 1)

    # run_gpu.sh may execute from a node-local copy: honour an explicit root.
    root = os.environ.get("JZRADIUS_ROOT")
    if root and not os.path.isabs(args.out):
        args.out = os.path.join(root, args.out)
    if root and not os.path.isabs(args.fig):
        args.fig = os.path.join(root, args.fig)
    for ext in (".png", ".pdf"):
        if args.fig.endswith(ext):
            args.fig = args.fig[: -len(ext)]

    if args.plot_only:
        with open(args.out) as fh:
            make_plots(json.load(fh), args.fig)
        return

    device = jax.devices()[0].device_kind
    cc_version = None
    if args.oracle == "cucount":
        try:
            import cucount
            cc_version = getattr(cucount, "__version__", "?")
        except ImportError:
            print("cucount not importable: running without parity", flush=True)
    print(f"device={device}  jax={jax.__version__}  "
          f"cucount={cc_version}  dtype={args.dtype}", flush=True)

    cases = case_defs(args)
    rows: List[Dict[str, object]] = []
    for n in args.n:
        t0 = time.time()
        pos = load_positions(n, args)
        pos_unit = unit_sphere(n, seed=1234 + n)
        print(f"\nN={n:,}  ({time.time()-t0:.1f}s to load)", flush=True)
        for case in cases:
            t1 = time.time()
            row = bench_case(case, pos, pos_unit, args)
            rows.append(row)
            adj = row.get("adjoint_s")
            print(
                f"  {row['case']:>22s}  fwd={1e3*row['forward_s']['median']:9.3f}ms"
                + (f"  adj={1e3*adj['median']:9.3f}ms"
                   f"  ({row['adjoint_over_forward']:.2f}x)"
                   if adj else "  adj=--")
                + (f"  par={row['oracle_max_rel']:.1e}"
                   if "oracle_max_rel" in row else "")
                + f"  ({time.time()-t1:.1f}s)",
                flush=True,
            )

    add_ratios(rows)
    payload = {
        "device": device,
        "jax_version": jax.__version__,
        "cucount_root": CUCOUNT_ROOT,
        "cucount_version": cc_version,
        "cwd": os.getcwd(),
        "dtype": args.dtype,
        "repeats": args.repeats,
        "adjoint": args.adjoint,
        "catalog": args.catalog,
        "box": args.box,
        "leaf_size": args.leaf_size,
        "max_work_items": int(args.max_work_items),
        "s_edges": args.s_edges.tolist(),
        "rp_max": args.rp_max,
        "pi_max": args.pi_max,
        "n_rp": args.n_rp,
        "rp_los": args.rp_los,
        "rp_temperature": args.rp_temperature,
        "theta_temperature": args.theta_temperature,
        "convention": ("hard: jzradius unique doubled vs cucount ordered; "
                       "soft: jzradius width-scaled Gaussian / per-axis "
                       "softmax (no oracle)"),
        "cases": rows,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"\nwrote {args.out}")
    if args.fig:
        os.makedirs(os.path.dirname(os.path.abspath(args.fig)) or ".",
                    exist_ok=True)
        make_plots(payload, args.fig)


if __name__ == "__main__":
    main()
