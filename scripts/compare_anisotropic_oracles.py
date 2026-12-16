#!/usr/bin/env python
"""Compare jzradius multipoles and theta counts against external oracles.

Oracle matrix (``PLAN_MULTIPOLES.md`` section 3): cucount serves hard and soft
s-axis poles for every line of sight; pyfcfc serves even *hard* poles for a
periodic box with a z line of sight, by integrating its ``(s, mu)`` counts,
and hard ``w(theta)`` via :func:`pyfcfc.utils.compute_wtheta` (the unit-sphere
chord reduction).  pyfcfc's soft kernel is softmax-normalised, so it is not an
oracle for jzradius's width-scaled ``mode='gaussian'``, nor for soft theta
(M7).  Anything outside that matrix is printed as ``n/a`` instead of being
skipped silently.

Run it on a GPU node (jzradius builds its own tree; cucount is the oracle)::

    srun -p gpu --gpus=l40s:1 -w gn01 -n1 -c8 -t 0:20:00 --mem=16G \\
        env CUCOUNT_ROOT=/home/dforero/coder/cucount_dev \\
        PYFCFC=/home/dforero/coder/jzradius_dev/.pyfcfc_simd_lto \\
        PYTHONPATH=/home/dforero/coder/jzradius_dev/jzradius \\
        .venv/bin/python scripts/compare_anisotropic_oracles.py --ells 0,2,4

``--binning theta`` switches to the angular axis (unit-sphere positions,
theta edges in degrees, hard counts; pyfcfc is the only oracle)::

    ... compare_anisotropic_oracles.py --binning theta --rmin 1 --rmax 20
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

# A source checkout of cucount must win over an older editable install.
_ROOT = os.environ.get("CUCOUNT_ROOT")
if _ROOT:
    sys.meta_path[:] = [
        f for f in sys.meta_path
        if "ScikitBuildRedirectingFinder" not in type(f).__name__
    ]
    sys.path.insert(0, os.path.join(_ROOT, ".devlib"))
    sys.path.insert(0, _ROOT)
if os.environ.get("PYFCFC"):
    sys.path.insert(0, os.environ["PYFCFC"])

import numpy as np

import jax
import jax.numpy as jnp

from jzradius.histogram import radius_softmax_histogram


def _rel(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    scale = np.max(np.abs(b))
    return float(np.max(np.abs(a - b)) / scale) if scale else float("nan")


def _jz(pos, edges, args, weights):
    return np.asarray(
        radius_softmax_histogram(
            jnp.asarray(pos),
            bin_edges=edges,
            boxsize=args.box,
            r_max=float(edges[-1]),
            mode=args.mode,
            soft_alpha=args.soft_alpha,
            weights_query=jnp.asarray(weights),
            weights_source=jnp.asarray(weights),
            self_query=True,
            pair_convention="unique",
            ells=tuple(args.ells),
            los=args.los,
            max_work_items=int(args.max_work_items),
            leaf_size=int(args.leaf_size),
        )
    )


def _load_catalog(path, n, box, weighted=True):
    """Read a FITS catalogue, wrapping it into ``[0, box)``.

    Only a rigid translation is applied (the counts are periodic, so the
    absolute origin is not physical); ``--n`` subsamples, ``None``/0 keeps
    every row.  Coordinates are the first three of ``X``, ``Y``, ``Z`` and the
    weight is ``W``/``Weight``/``weights`` when the catalogue carries one.
    """
    from astropy.io import fits

    with fits.open(path, memmap=True) as h:
        d = h[1].data
        m = len(d)
        if not n or n >= m:
            idx = slice(None)
        else:
            idx = np.sort(np.random.default_rng(0).choice(m, n, replace=False))
        cols = [np.asarray(d[c][idx], dtype=np.float64) for c in ("X", "Y", "Z")]
        weight = None
        if weighted:
            names = {c.upper(): c for c in d.columns.names}
            for cand in ("W", "WEIGHT", "WEIGHTS"):
                if cand in names:
                    weight = np.asarray(d[names[cand]][idx], dtype=np.float64)
                    break
    pos = np.column_stack(cols)
    pos -= pos.min(axis=0)
    pos %= float(box)
    if weight is None:
        weight = np.ones(len(pos), dtype=np.float64)
    return (np.ascontiguousarray(pos), np.ascontiguousarray(weight))


def _cucount(pos, edges, args, weights):
    import cucount.jax as cj

    p = cj.Particles(positions=jnp.asarray(pos), weights=jnp.asarray(weights))
    battrs = cj.BinAttrs(s=edges, pole=(tuple(args.ells), args.los))
    mattrs = cj.MeshAttrs(p, p, boxsize=args.box, battrs=battrs, periodic=True)
    if args.mode == "hard":
        out = cj.count2(p, p, battrs=battrs, mattrs=mattrs)["weight"]
    else:
        out = cj.count2_soft(
            p, p, battrs=battrs, mattrs=mattrs, soft_norm="gaussian",
            soft_accum="float64", soft_pad=0.0,
        )["weight"]
    return np.asarray(out)


def _jz_theta(pos, edges, args, weights):
    """Atomic hard theta counts (unique pairs; the caller doubles)."""
    return np.asarray(
        radius_softmax_histogram(
            jnp.asarray(pos),
            bin_edges=edges,
            binning="theta",
            mode="hard",
            weights_query=jnp.asarray(weights),
            weights_source=jnp.asarray(weights),
            self_query=True,
            pair_convention="unique",
            max_work_items=int(args.max_work_items),
            leaf_size=int(args.leaf_size),
        )
    )


def _jz_rp_pi(pos, rp_edges, pi_edges, args, weights):
    """Atomic hard (s_perp, pi) counts (unique pairs; the caller doubles)."""
    return radius_softmax_histogram(
        pos, bin_edges=rp_edges, bin_edges2=pi_edges, binning="rp_pi",
        boxsize=args.box, mode="hard", los=args.los,
        weights_query=weights, weights_source=weights, self_query=True,
        pair_convention="unique",
        max_work_items=int(args.max_work_items),
            leaf_size=int(args.leaf_size),
    )


def _cucount_rp_pi(pos, rp_edges, pi_edges, args, weights):
    import cucount.jax as cj

    p = cj.Particles(positions=pos, weights=weights)
    battrs = cj.BinAttrs(rp=(rp_edges, args.los), pi=(pi_edges, args.los))
    mattrs = cj.MeshAttrs(p, p, boxsize=args.box, battrs=battrs,
                          periodic=True)
    return np.asarray(cj.count2(p, p, battrs=battrs, mattrs=mattrs)["weight"])


def _pyfcfc_theta(pos, edges, weights):
    """Ordered hard theta counts from pyfcfc's unit-sphere chord reduction."""
    from pyfcfc.utils import compute_wtheta

    pos = np.asarray(pos, dtype=np.float64)
    ra = np.degrees(np.arctan2(pos[:, 1], pos[:, 0])) % 360.0
    dec = np.degrees(np.arcsin(np.clip(pos[:, 2], -1.0, 1.0)))
    res = compute_wtheta(
        [np.stack([ra, dec], axis=1)],
        [np.asarray(weights, dtype=np.float64)],
        np.asarray(edges, dtype=np.float64),
        degrees=True,
    )
    # `pairs['AA']` are fractions of the normalisation (= ordered pairs for a
    # single unweighted catalogue), exactly as in the (s, mu) oracle above.
    norm = float(np.asarray(res["normalization"]["AA"]))
    return np.asarray(res["pairs"]["AA"], dtype=np.float64) * norm


def _pyfcfc(pos, edges, args, weights):
    """Even hard multipoles from pyfcfc's ``(s, mu)`` counts, z LOS only.

    FCFC bins pairs by ``|mu|`` in ``[0, 1)`` and counts both orderings, so
    for even ``l`` the signed-mu integral is just ``sum_j C_j P_l(mu_j)``
    (no extra factor of two), evaluated as a finite-mu quadrature.  Odd
    moments cannot be recovered from the folded ``|mu|`` axis.
    """
    if args.los != "z" or args.mode != "hard":
        return None
    from numpy.polynomial.legendre import Legendre
    from pyfcfc.boxes import py_compute_cf

    n_mu = int(args.nmu)
    res = py_compute_cf(
        [np.asarray(pos, dtype=np.float64)],
        [np.asarray(weights, dtype=np.float64)],
        np.asarray(edges, dtype=np.float64),
        None,
        n_mu,
        label=["A"],
        bin=1,
        pair=["AA"],
        box=float(args.box),
        verbose=False,
    )
    # `pairs` carries the normalisation; the raw counts are their product.
    raw = np.asarray(res["pairs"]["AA"]) * np.asarray(
        res["normalization"]["AA"]
    )
    mu = 0.5 * (
        np.asarray(res["pairs"]["mumin"][0])
        + np.asarray(res["pairs"]["mumax"][0])
    )
    out = np.full((len(edges) - 1, len(args.ells)), np.nan)
    for ill, ell in enumerate(args.ells):
        if ell % 2:
            continue
        out[:, ill] = (2 * ell + 1) * (raw @ Legendre.basis(ell)(mu))
    return out


def _time(fn, *a, repeats=3):
    out = fn(*a)
    if hasattr(out, "block_until_ready"):
        out.block_until_ready()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn(*a)
        if hasattr(out, "block_until_ready"):
            out.block_until_ready()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=200_000,
                    help="catalogue size; with --catalog this is a subsample "
                         "(0 or >= the row count keeps every row)")
    ap.add_argument("--catalog", default=os.environ.get("JZRADIUS_CATALOG"),
                    help="FITS catalogue (X,Y,Z[,W]); default: a random box")
    ap.add_argument("--box", type=float, default=2000.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--binning", choices=("s", "theta", "rp_pi"), default="s",
                    help="theta: unit-sphere angular counts (pyfcfc only); "
                         "rp_pi: hard Cartesian projections vs cucount")
    ap.add_argument("--pi-rmax", type=float, default=None,
                    help="rp_pi: |pi| upper edge (default --rmax); pi bins are "
                         "symmetric, --nbins applies to rp")
    ap.add_argument("--rmin", type=float, default=None,
                    help="default 0.01*box (s) or 1 deg (theta)")
    ap.add_argument("--rmax", type=float, default=None,
                    help="default 0.10*box (s) or 20 deg (theta)")
    ap.add_argument("--nbins", type=int, default=12)
    ap.add_argument("--ells", type=lambda s: [int(x) for x in s.split(",")],
                    default=[0, 2, 4])
    ap.add_argument("--los", default="z")
    ap.add_argument("--mode", choices=("hard", "gaussian"), default="hard")
    ap.add_argument("--soft-alpha", type=float, default=0.5)
    ap.add_argument("--nmu", type=int, default=200,
                    help="|mu| bins for the pyfcfc quadrature (even hard poles); "
                         "FCFC returns empty counts above ~200")
    ap.add_argument("--float32", action="store_true",
                    help="run jzradius in float32 (cucount oracle stays float64)")
    ap.add_argument("--clustered", action="store_true",
                    help="20 Gaussian clusters (sigma=6) instead of uniform; "
                         "the pyfcfc column needs a non-zero signal to be "
                         "meaningful")
    ap.add_argument("--time", action="store_true",
                    help="time jzradius/cucount/pyfcfc")
    ap.add_argument("--repeats", type=int, default=3,
                    help="timed repetitions (median reported)")
    ap.add_argument("--leaf-size", type=int, default=128,
                    help="tree leaf size; the API default (32) has 4x as many "
                         "leaves and overflows the traversal frontier on "
                         "multi-million-point catalogues (bench_real_catalog_"
                         "2pcf.py also uses 128)")
    ap.add_argument("--max-work-items", type=int, default=1 << 26,
                    help="traversal work-item cap (the 7.2M-point catalogue "
                         "needs more than the old 1<<22 default; the eager "
                         "list grows on demand up to this cap, so small runs "
                         "do not pay for it)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    jax.config.update("jax_enable_x64", not args.float32)
    if args.binning == "theta":
        rmin = 1.0 if args.rmin is None else args.rmin
        rmax = 20.0 if args.rmax is None else args.rmax
    elif args.binning == "rp_pi":
        rmin = 0.0 if args.rmin is None else args.rmin
        rmax = 0.10 * args.box if args.rmax is None else args.rmax
    else:
        rmin = 0.01 * args.box if args.rmin is None else args.rmin
        rmax = 0.10 * args.box if args.rmax is None else args.rmax
    edges = np.linspace(rmin, rmax, args.nbins + 1)

    rng = np.random.default_rng(args.seed)
    if args.catalog:
        if args.binning == "theta":
            raise SystemExit("--catalog is not meaningful for theta (unit sphere)")
        pos, weights = _load_catalog(args.catalog, args.n, args.box)
        args.n = len(pos)
    elif args.binning == "theta":
        if args.clustered:
            centres = rng.normal(size=(20, 3))
            centres /= np.linalg.norm(centres, axis=1, keepdims=True)
            per = max(1, args.n // 20)
            pos = np.concatenate(
                [c + rng.normal(0.0, 0.02, size=(per, 3)) for c in centres]
            )
        else:
            pos = rng.normal(size=(args.n, 3))
        pos /= np.linalg.norm(pos, axis=1, keepdims=True)
        weights = rng.uniform(0.5, 1.5, size=(len(pos),))
    elif args.clustered:
        centres = rng.uniform(0.0, args.box, size=(20, 3))
        per = max(1, args.n // 20)
        pos = np.concatenate(
            [c + rng.normal(0.0, 6.0, size=(per, 3)) for c in centres]
        ) % args.box
        weights = rng.uniform(0.5, 1.5, size=(len(pos),))
    else:
        pos = rng.uniform(0.0, args.box, size=(args.n, 3))
        weights = rng.uniform(0.5, 1.5, size=(args.n,))
    dtype = jnp.float32 if args.float32 else jnp.float64
    pos_j = jnp.asarray(pos, dtype=dtype)
    w_j = jnp.asarray(weights, dtype=dtype)

    if args.binning == "rp_pi":
        rp_edges = np.linspace(rmin, rmax, args.nbins + 1)
        pi_max = rmax if args.pi_rmax is None else args.pi_rmax
        pi_edges = np.linspace(-pi_max, pi_max, 2 * args.nbins + 1)
        ours = 2.0 * np.asarray(
            _jz_rp_pi(pos_j, rp_edges, pi_edges, args, w_j)
        )
        ref = _cucount_rp_pi(pos, rp_edges, pi_edges, args, weights)
        rel = _rel(ours, ref)
        worst = np.unravel_index(int(np.argmax(np.abs(ours - ref))),
                                 ours.shape)
        row = {
            "binning": "rp_pi",
            "los": args.los,
            "mode": "hard",
            "oracle": "cucount.jax.count2",
            "max_rel": rel,
            "worst_bin": [int(worst[0]), int(worst[1])],
        }
        if args.time:
            jz_fn = jax.jit(
                lambda x, w: radius_softmax_histogram(
                    x, bin_edges=rp_edges, bin_edges2=pi_edges,
                    binning="rp_pi", boxsize=args.box, mode="hard",
                    los=args.los, weights_query=w, weights_source=w,
                    self_query=True, pair_convention="unique",
                    max_work_items=int(args.max_work_items),
            leaf_size=int(args.leaf_size),
                )
            )
            cc_fn = lambda: _cucount_rp_pi(
                pos, rp_edges, pi_edges, args, weights
            )
            jz_fn(pos_j, w_j).block_until_ready()
            cc_fn()
            row["jz_seconds"] = _time(jz_fn, pos_j, w_j)
            row["cucount_seconds"] = _time(cc_fn)
        if args.json:
            print(json.dumps({"config": vars(args), "rows": [row]}, indent=2))
            return 0
        print(f"n={args.n} binning=rp_pi rp_bins={args.nbins} "
              f"pi_bins={pi_edges.size - 1} los={args.los} "
              f"dtype={'float32' if args.float32 else 'float64'}")
        print(f"max rel diff vs cucount: {rel:.3e} (bin {worst})")
        if args.time:
            print(f"jz {row['jz_seconds']:.4f} s   "
                  f"cucount {row['cucount_seconds']:.4f} s")
        return 0

    if args.binning == "theta":
        ours = 2.0 * np.asarray(_jz_theta(pos_j, edges, args, w_j))
        pf = _pyfcfc_theta(pos, edges, weights)
        rel = _rel(ours, pf)
        worst = int(np.argmax(np.abs(ours - pf)))
        row = {
            "binning": "theta",
            "oracle": "pyfcfc.utils.compute_wtheta",
            "max_rel": rel,
            "worst_bin": worst,
        }
        if args.time:
            jz_fn = jax.jit(
                lambda x, w: radius_softmax_histogram(
                    x, bin_edges=edges, binning="theta", mode="hard",
                    weights_query=w, weights_source=w, self_query=True,
                    pair_convention="unique",
                    max_work_items=int(args.max_work_items),
            leaf_size=int(args.leaf_size),
                )
            )
            row["jz_seconds"] = _time(jz_fn, pos_j, w_j)
            row["pyfcfc_seconds"] = _time(_pyfcfc_theta, pos, edges, weights)
        if args.json:
            print(json.dumps({"config": vars(args), "rows": [row]}, indent=2))
            return 0
        print(f"n={args.n} binning=theta bins={args.nbins} "
              f"dtype={'float32' if args.float32 else 'float64'}")
        print(f"max rel diff vs pyfcfc.compute_wtheta: {rel:.3e} (bin {worst})")
        if args.time:
            print(f"jz {row['jz_seconds']:.4f} s   "
                  f"pyfcfc {row['pyfcfc_seconds']:.4f} s")
        return 0

    ours = np.asarray(_jz(pos_j, edges, args, w_j))
    # cucount reports an autocorrelation as ordered pairs; our unique
    # enumeration doubles into it.
    ours = 2.0 * ours

    cc = _cucount(pos, edges, args, weights)
    pf = None
    need_pf = (args.mode == "hard" and args.los == "z" and
               any(ell % 2 == 0 for ell in args.ells))
    if need_pf:
        pf = _pyfcfc(pos, edges, args, weights)
    rows = []
    for ill, ell in enumerate(args.ells):
        row = {
            "ell": ell,
            "los": args.los,
            "mode": args.mode,
            "vs_cucount": _rel(ours[:, ill], cc[:, ill]),
            "vs_pyfcfc": None,
            "pyfcfc_note": "",
        }
        if ell % 2:
            row["pyfcfc_note"] = "odd ell: no pyfcfc oracle"
        elif args.los != "z":
            row["pyfcfc_note"] = f"los={args.los}: pyfcfc boxes are z only"
        elif args.mode != "hard":
            row["pyfcfc_note"] = (
                f"mode={args.mode}: pyfcfc's soft kernel is softmax-normalised"
            )
        elif pf is None:
            row["pyfcfc_note"] = "no pyfcfc oracle"
        else:
            # The (s, mu) integration is a finite-mu approximation.
            row["vs_pyfcfc"] = _rel(ours[:, ill], pf[:, ill])
        rows.append(row)

    if args.time:
        import cucount.jax as cj

        p = cj.Particles(positions=pos_j, weights=w_j)
        battrs = cj.BinAttrs(s=edges, pole=(tuple(args.ells), args.los))
        mattrs = cj.MeshAttrs(p, p, boxsize=args.box, battrs=battrs,
                              periodic=True)
        if args.mode == "hard":
            cc_fn = lambda: cj.count2(p, p, battrs=battrs, mattrs=mattrs)["weight"]
        else:
            cc_fn = lambda: cj.count2_soft(
                p, p, battrs=battrs, mattrs=mattrs, soft_norm="gaussian",
                soft_accum="float64", soft_pad=0.0,
            )["weight"]
        jz_raw = lambda x, w: radius_softmax_histogram(
            x, bin_edges=edges, boxsize=args.box, r_max=float(edges[-1]),
            mode=args.mode, soft_alpha=args.soft_alpha,
            weights_query=w, weights_source=w, self_query=True,
            pair_convention="unique", ells=tuple(args.ells), los=args.los,
            max_work_items=int(args.max_work_items),
            leaf_size=int(args.leaf_size),
        )
        jz_fn = jz_raw if jax.default_backend() == "cpu" else jax.jit(jz_raw)
        jz_fn(pos_j, w_j).block_until_ready()
        cc_fn().block_until_ready()
        jz_seconds = _time(jz_fn, pos_j, w_j)
        cc_seconds = _time(cc_fn)
        # pyfcfc has no GPU path: this is the CPU baseline on the strongest
        # build (PYFCFC_WITH_SIMD=1 + LTO, OMP_NUM_THREADS pinned by the caller).
        pf_seconds = None
        if pf is not None:
            _time(lambda: _pyfcfc(pos, edges, args, weights), repeats=1)
            pf_seconds = _time(
                lambda: _pyfcfc(pos, edges, args, weights), repeats=args.repeats
            )
        for row in rows:
            row["jz_seconds"] = jz_seconds
            row["cucount_seconds"] = cc_seconds
            if pf_seconds is not None:
                row["pyfcfc_seconds"] = pf_seconds
                row["speedup_vs_cucount"] = cc_seconds / jz_seconds
                row["speedup_vs_pyfcfc"] = pf_seconds / jz_seconds

    if args.json:
        print(json.dumps({"config": vars(args), "rows": rows}, indent=2))
        return 0

    print(f"n={args.n} box={args.box} mode={args.mode} los={args.los} "
          f"dtype={'float32' if args.float32 else 'float64'}")
    header = f"{'ell':>3} {'vs cucount':>12} {'vs pyfcfc':>12}"
    if args.time:
        header += f" {'jz (s)':>9} {'cucount (s)':>12} {'pyfcfc (s)':>11}"
        header += f" {'cc/jz':>7} {'pfc/jz':>7}"
    print(header)
    for row in rows:
        cc_s = f"{row['vs_cucount']:.3e}"
        pf_s = ("n/a" if row["vs_pyfcfc"] is None
                else f"{row['vs_pyfcfc']:.3e}")
        line = f"{row['ell']:>3} {cc_s:>12} {pf_s:>12}"
        if args.time:
            line += f" {row['jz_seconds']:>9.4f} {row['cucount_seconds']:>12.4f}"
            pf_t = row.get("pyfcfc_seconds")
            line += " " + ("      n/a" if pf_t is None else f"{pf_t:>11.3f}")
            line += f" {row['speedup_vs_cucount']:>7.2f}"
            line += (" " * 7 if pf_t is None
                     else f" {row['speedup_vs_pyfcfc']:>7.2f}")
        if row["pyfcfc_note"]:
            line += f"   # {row['pyfcfc_note']}"
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
