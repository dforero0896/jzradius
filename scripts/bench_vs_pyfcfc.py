"""End-to-end benchmark of jzradius against pyfcfc.

This is the head-to-head companion to ``bench_components.py``.  The component
script answers "where does a jzradius call spend its time"; this one answers
"how long does the same pair-counting problem take in each library, and is the
comparison even valid".

Fairness contract
-----------------
Both libraries are given the *same* points, box, and bin edges, and both are
asked for the same physical quantity:

* ``hard``  half-open pair counts in ``[e_k, e_{k+1})`` for ``k`` over the
  edges, auto pairs only.
* ``soft``  Gaussian soft histogram with ``sigma = temperature / sqrt(2)``
  (pyfcfc's definition, see ``tests/oracle_pyfcfc.py``), ``soft_pad=0`` so the
  pair sets match.

jzradius counts each unordered pair once (``pair_convention="unique"``) while
pyfcfc counts ordered pairs, so the parity check compares ``2 * ours`` with
pyfcfc and the timing is unaffected by that convention.  Every case records
``max_rel_diff``; a plot built on mismatched pair sets is not worth looking at.

What is timed
-------------
* ``pyfcfc`` -- the complete ``py_compute_cf`` call on ``OMP_NUM_THREADS`` CPU
  threads (recorded in the JSON; a GPU compared against one CPU core would be a
  fake speedup).
* ``jzradius_eager`` -- the full public call, unfused.
* ``jzradius_jit`` -- ``jax.jit`` of the same public call, steady state.
* ``grad`` (soft only) -- jzradius ``jax.value_and_grad`` (eager and jitted)
  against pyfcfc's ``soft_hist_vjp``.  pyfcfc's *auto-pair* adjoint is known to
  disagree with its own finite differences once its tree splits (see
  ``soft_adjoint_self``), so the gradient row is a cost comparison, not a
  correctness gate; ``max_rel_diff`` for gradients is recorded but not gated.

Method matches the rest of the repo: warm up once, then report the median of
``--repeats`` runs, closing every device call with ``block_until_ready``.  Use
min/median consistently when comparing to earlier runs.

Usage
-----
    python scripts/bench_vs_pyfcfc.py --n 1000 10000 50000 100000 \
        --out benchmarks/vs_pyfcfc.json --fig figures/bench_vs_pyfcfc

On a GPU node, run it through ``scratch/run_gpu.sh <workspace> script ...`` so
the pyfcfc oracle prefix and CUDA arch are on the path.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from typing import Callable, Dict, List

import numpy as np

# Set before importing jax so the flag applies to the backend.
os.environ.setdefault("JAX_ENABLE_X64", "1")

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402  (after the x64 flag)

from jzradius.histogram import radius_softmax_histogram  # noqa: E402


def _sync() -> None:
    jax.block_until_ready(jnp.zeros(1, dtype=jnp.float32))


def _median_run(fn: Callable[[], object], repeats: int) -> Dict[str, float]:
    """Warm up once, then time ``repeats`` runs; return median/min/max seconds."""
    fn()
    _sync()
    samples: List[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        if isinstance(out, jax.Array):
            jax.block_until_ready(out)
        elif isinstance(out, (tuple, list)):
            for o in out:
                if isinstance(o, jax.Array):
                    jax.block_until_ready(o)
        _sync()
        samples.append(time.perf_counter() - t0)
    return {
        "median": statistics.median(samples),
        "min": min(samples),
        "max": max(samples),
    }


def _pyfcfc_forward(pos: np.ndarray, edges: np.ndarray, box: float, soft: bool,
                    sigma: float):
    from pyfcfc.boxes import py_compute_cf

    w = np.ones(len(pos), dtype=np.float64)
    kwargs = {}
    if soft:
        kwargs = dict(soft_hist=True, soft_sigma=sigma, soft_pad=0.0)
    return py_compute_cf(
        [pos], [w], edges, None, 1,
        label=["A"], bin=0, pair=["AA"], box=box, verbose=False, **kwargs,
    )


def _pyfcfc_vjp(pos: np.ndarray, edges: np.ndarray, box: float, sigma: float,
                cotangent: np.ndarray):
    from pyfcfc.boxes import soft_hist_vjp

    w = np.ones(len(pos), dtype=np.float64)
    return soft_hist_vjp(
        [pos], [w], edges, None, 1,
        pair="AA", cotangent=cotangent, soft_sigma=sigma, soft_pad=0.0,
        bin=0, box=box, grad_wts=False, verbose=False,
    )


def _raw(result, pair: str) -> np.ndarray:
    return np.asarray(result["pairs"][pair]) * np.asarray(
        result["normalization"][pair]
    )


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    denom = np.maximum(np.abs(b), 1e-300)
    return float(np.max(np.abs(a - b) / denom)) if b.size else 0.0


def bench_case(n: int, *, repeats: int, leaf_size: int, box: float,
               r_max: float, n_bins: int, temperature: float,
               mode: str) -> Dict[str, object]:
    rng = np.random.default_rng(1234)
    pos = np.ascontiguousarray(rng.uniform(0.0, box, (n, 3)))
    pos_j = jnp.asarray(pos)

    edges = np.linspace(0.0, r_max, n_bins + 1)
    centers = 0.5 * (edges[1:] + edges[:-1])
    sigma = temperature / np.sqrt(2.0)
    soft = mode == "soft"

    # --- jzradius forward -------------------------------------------------
    def jz_forward(p):
        if soft:
            return radius_softmax_histogram(
                p, bin_centers=centers, temperature=temperature,
                boxsize=box, r_max=r_max, leaf_size=leaf_size,
            )
        return radius_softmax_histogram(
            p, bin_edges=edges, boxsize=box, r_max=r_max, mode="hard",
            leaf_size=leaf_size,
        )

    jz_jit_fwd = jax.jit(jz_forward)
    eager_fwd = _median_run(lambda: jz_forward(pos_j), repeats)
    jit_fwd = _median_run(lambda: jz_jit_fwd(pos_j), repeats)

    ours = np.asarray(jz_forward(pos_j))
    jax.block_until_ready(ours)

    # --- pyfcfc forward ---------------------------------------------------
    py_fwd = _median_run(
        lambda: _pyfcfc_forward(pos, edges, box, soft, sigma), repeats
    )
    theirs = _raw(_pyfcfc_forward(pos, edges, box, soft, sigma), "AA")
    # pyfcfc is ordered, jzradius unique: 2 * ours == theirs.
    value_rel = _rel(2.0 * ours, theirs)

    case: Dict[str, object] = {
        "N": n,
        "mode": mode,
        "leaf_size": leaf_size,
        "box": box,
        "r_max": r_max,
        "n_bins": n_bins,
        "temperature": temperature,
        "pyfcfc_forward_s": py_fwd,
        "jzradius_eager_forward_s": eager_fwd,
        "jzradius_jit_forward_s": jit_fwd,
        "speedup_eager": py_fwd["median"] / eager_fwd["median"],
        "speedup_jit": py_fwd["median"] / jit_fwd["median"],
        "count_max_rel_diff": value_rel,
        "sum_ours": float(np.sum(ours)),
        "sum_pyfcfc_half": 0.5 * float(np.sum(theirs)),
    }

    # --- soft gradient (cost comparison only; see module docstring) -------
    if soft:
        def jz_loss(p):
            return jnp.sum(jz_forward(p) ** 2)

        jz_vg = jax.jit(jax.value_and_grad(jz_loss))
        cot = np.full(len(edges) - 1, 0.1, dtype=np.float64)

        eager_grad = _median_run(
            lambda: jax.value_and_grad(jz_loss)(pos_j), repeats
        )
        jit_grad = _median_run(lambda: jz_vg(pos_j), repeats)
        py_grad = _median_run(
            lambda: _pyfcfc_vjp(pos, edges, box, sigma, cot), repeats
        )
        case.update({
            "pyfcfc_vjp_s": py_grad,
            "jzradius_eager_vjp_s": eager_grad,
            "jzradius_jit_vjp_s": jit_grad,
            "speedup_vjp_eager": py_grad["median"] / eager_grad["median"],
            "speedup_vjp_jit": py_grad["median"] / jit_grad["median"],
        })

    return case


def make_plots(payload: Dict[str, object], out_prefix: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cases = payload["cases"]
    dev = payload["device"]
    threads = payload["threads"]
    simd = payload["pyfcfc_simd"]

    def series(mode):
        return sorted((c for c in cases if c["mode"] == mode),
                      key=lambda c: c["N"])

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), layout="constrained")
    (ax_t, ax_s), (ax_g, ax_e) = axes

    colors = {"hard": "C0", "soft": "C3"}
    for mode in ("hard", "soft"):
        cs = series(mode)
        if not cs:
            continue
        ns = [c["N"] for c in cs]
        ax_t.plot(ns, [c["pyfcfc_forward_s"]["median"] for c in cs],
                  "--o", color=colors[mode], lw=1.4, ms=5,
                  label=f"pyfcfc {mode} ({threads} CPU threads)")
        ax_t.plot(ns, [c["jzradius_eager_forward_s"]["median"] for c in cs],
                  ":s", color=colors[mode], lw=1.2, ms=4,
                  label=f"jzradius {mode} eager")
        ax_t.plot(ns, [c["jzradius_jit_forward_s"]["median"] for c in cs],
                  "-o", color=colors[mode], lw=1.8, ms=6,
                  label=f"jzradius {mode} jit (GPU)")

    ax_t.set_xscale("log")
    ax_t.set_yscale("log")
    ax_t.set_xlabel(r"$N$")
    ax_t.set_ylabel("forward wall time [s]")
    ax_t.set_title(f"Pair counting: jzradius vs pyfcfc\n{dev}, {threads} CPU threads, SIMD={simd}")
    ax_t.grid(alpha=0.3, which="both")
    ax_t.legend(fontsize=7, ncol=1)

    for mode in ("hard", "soft"):
        cs = series(mode)
        if not cs:
            continue
        ns = [c["N"] for c in cs]
        ax_s.plot(ns, [c["speedup_eager"] for c in cs], ":s",
                  color=colors[mode], lw=1.2, ms=4,
                  label=f"{mode}: eager")
        ax_s.plot(ns, [c["speedup_jit"] for c in cs], "-o",
                  color=colors[mode], lw=1.8, ms=6,
                  label=f"{mode}: jit")
    ax_s.axhline(1.0, color="k", lw=0.9)
    ax_s.set_xscale("log")
    ax_s.set_yscale("log")
    ax_s.set_xlabel(r"$N$")
    ax_s.set_ylabel("pyfcfc time / jzradius time")
    ax_s.set_title("Speedup vs pyfcfc (>1 = jzradius faster)")
    ax_s.grid(alpha=0.3, which="both")
    ax_s.legend(fontsize=7)

    cs = series("soft")
    if cs:
        ns = [c["N"] for c in cs]
        ax_g.plot(ns, [c["pyfcfc_vjp_s"]["median"] for c in cs], "--o",
                  color="C2", lw=1.4, ms=5, label="pyfcfc soft vjp")
        ax_g.plot(ns, [c["jzradius_eager_vjp_s"]["median"] for c in cs], ":s",
                  color="C2", lw=1.2, ms=4, label="jzradius eager val+grad")
        ax_g.plot(ns, [c["jzradius_jit_vjp_s"]["median"] for c in cs], "-o",
                  color="C2", lw=1.8, ms=6, label="jzradius jit val+grad")
        ax_g.set_xscale("log")
        ax_g.set_yscale("log")
        ax_g.set_xlabel(r"$N$")
        ax_g.set_ylabel("value + gradient wall time [s]")
        ax_g.set_title("Soft-histogram gradient (cost only)")
        ax_g.grid(alpha=0.3, which="both")
        ax_g.legend(fontsize=7)

    # Count parity panel: a timing plot is only meaningful if the values match.
    for mode in ("hard", "soft"):
        cs = series(mode)
        if not cs:
            continue
        ns = [c["N"] for c in cs]
        ax_e.plot(ns, [c["count_max_rel_diff"] for c in cs], "-o",
                  color=colors[mode], lw=1.5, ms=5,
                  label=f"{mode}")
    ax_e.axhline(1e-12, color="k", lw=0.8, ls="--", label="float64 round-off")
    ax_e.set_xscale("log")
    ax_e.set_yscale("log")
    ax_e.set_xlabel(r"$N$")
    ax_e.set_ylabel("max relative difference (2*jzradius vs pyfcfc)")
    ax_e.set_title("Value parity on the benchmarked catalogues")
    ax_e.grid(alpha=0.3, which="both")
    ax_e.legend(fontsize=7)

    for ext in ("png", "pdf"):
        fig.savefig(f"{out_prefix}.{ext}", dpi=160)
    print(f"wrote {out_prefix}.png / .pdf")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, nargs="+",
                    default=[1000, 10000, 50000, 100000])
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--leaf-size", type=int, default=32)
    ap.add_argument("--box", type=float, default=1.0)
    ap.add_argument("--r-max", type=float, default=0.05)
    ap.add_argument("--n-bins", type=int, default=20)
    ap.add_argument("--temperature", type=float, default=0.05)
    ap.add_argument("--mode", choices=("hard", "soft", "both"), default="both")
    ap.add_argument("--out", default="benchmarks/vs_pyfcfc.json")
    ap.add_argument("--fig", default="figures/bench_vs_pyfcfc")
    args = ap.parse_args()

    from pyfcfc.boxes import simd_info
    import pyfcfc

    modes = ("hard", "soft") if args.mode == "both" else (args.mode,)
    threads = int(os.environ.get("OMP_NUM_THREADS", "1"))
    device = jax.devices()[0].device_kind

    print(f"device={device}  pyfcfc={pyfcfc.__version__}  "
          f"simd={simd_info()[1]}  threads={threads}", flush=True)

    cases: List[Dict[str, object]] = []
    for n in args.n:
        for mode in modes:
            t0 = time.time()
            case = bench_case(
                n, repeats=args.repeats, leaf_size=args.leaf_size,
                box=args.box, r_max=args.r_max, n_bins=args.n_bins,
                temperature=args.temperature, mode=mode,
            )
            cases.append(case)
            print(
                f"N={n:>7} {mode:4}  py={1e3*case['pyfcfc_forward_s']['median']:8.2f}ms  "
                f"jz_eager={1e3*case['jzradius_eager_forward_s']['median']:8.2f}ms  "
                f"jz_jit={1e3*case['jzradius_jit_forward_s']['median']:8.2f}ms  "
                f"speedup_jit={case['speedup_jit']:6.2f}x  "
                f"parity={case['count_max_rel_diff']:.1e}  "
                f"({time.time()-t0:.1f}s)",
                flush=True,
            )

    payload = {
        "device": device,
        "jax_version": jax.__version__,
        "pyfcfc_version": pyfcfc.__version__,
        "pyfcfc_simd": simd_info()[1],
        "threads": threads,
        "cwd": os.getcwd(),
        "repeats": args.repeats,
        "box": args.box,
        "r_max": args.r_max,
        "n_bins": args.n_bins,
        "temperature": args.temperature,
        "cases": cases,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"wrote {args.out}")
    if args.fig:
        os.makedirs(os.path.dirname(os.path.abspath(args.fig)) or ".", exist_ok=True)
        make_plots(payload, args.fig)


if __name__ == "__main__":
    main()
