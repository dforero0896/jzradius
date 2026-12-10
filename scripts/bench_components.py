"""Component-level benchmark of the Rev 4 production path (C3, Gate A/B).

Every performance claim about the plane-native path must cite
``benchmarks/components.json``; this script produces it.  It measures the path
``jzradius.histogram`` actually runs on a GPU -- device tree build, one plane
traversal op, the shared-memory kernels, and the public call eager vs jitted --
and reports the host share of the forward call.

Stages (median/min/max over ``--repeats`` runs):

    tree_build_s        jztree zsort + build_tree_hierarchy, eager standalone
    traverse_s          ffi.traverse: the whole dual-tree walk in one FFI op
    forward_kernel_s    ffi.forward over the n_work real rows (Gate B number)
    forward_kernel_padded_s  the same call on the padded capacity (production
                        launches grid(work_cap) and early-exits on sentinels, so
                        this column is the padding waste, not the leaf loop)
    backward_kernel_s   ffi.backward over the real rows
    jit_tree_s          jitted tree build only
    jit_tree_traverse_s jitted tree build + traversal op
    jit_fwd_s           jitted public forward (one dispatch, whole pipeline)
    wall_fwd_s          public forward call, eager
    wall_fwd_bwd_s      public value_and_grad call, eager
    jit_fwd_s           jax.jit(forward)   -- steady state, no retrace
    jit_fwd_bwd_s       jax.jit(value_and_grad)
    python_overhead_s   wall_fwd_s - (tree_build + traverse + forward_kernel)
    host_frac           python_overhead_s / wall_fwd_s  (Rev 4 target <= 0.05)

plus the invariants that make the numbers meaningful: ``n_work``/``work_cap``
(the interaction list the traversal produced), ``n_nodes_bound`` (the static
capacity the packed planes imply), ``traverse_status`` (0 = clean), and
``tree_fallbacks`` (must stay 0 on a GPU run, otherwise a host tree crept in).

Timing method: host segments use ``time.perf_counter``; every device segment is
closed with ``block_until_ready`` (JAX is asynchronous), the first call is
discarded as warm-up, and the median of ``--repeats`` steady runs is reported.
Run from node-local scratch, never NFS (D003): ``cwd`` is recorded.

Usage
-----
    python scripts/bench_components.py --n 10000 100000 --out benchmarks/components.json
    python scripts/bench_components.py --n 1000000 --allow-large   # needs PLAN 2.6 approval

Refuses ``N > 1e5`` unless ``--allow-large`` is passed (PLAN.md 2.6 / 5.1).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402  (after the x64 flag)

from jzradius import cpu_path, ffi  # noqa: E402
from jzradius.histogram import (  # noqa: E402
    jztree_planes,
    radius_softmax_histogram,
)


def _sync():
    jax.block_until_ready(jnp.zeros(1, dtype=jnp.float32))


def _median_run(fn, repeats: int) -> Dict[str, float]:
    """Warm up once, then time ``repeats`` runs; return median/min/max."""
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


def bench_case(
    n: int,
    *,
    repeats: int,
    leaf_size: int,
    boxsize: float,
    r_max: float,
    centers_np: np.ndarray,
    temperature: float,
) -> Dict[str, object]:
    rng = np.random.default_rng(0)
    pos = rng.random((n, 3))
    pos_j = jnp.asarray(pos)
    centers_j = jnp.asarray(centers_np, dtype=jnp.float64)
    fallbacks_before = cpu_path.tree_fallback_count()

    # --- device tree build (production: packed planes, no host flatten) ----
    def build():
        return jztree_planes(pos_j, leaf_size=leaf_size)

    tree_build = _median_run(build, repeats)
    posz, idz, th = build()
    n_nodes_bound = int(th.ispl_n2n.data.shape[0])
    work_cap = min(max(1024, 16 * n_nodes_bound), 1 << 22)
    prune_tol = 8.0 * np.finfo(np.float64).eps * boxsize

    def traverse():
        return ffi.traverse(
            th.ispl_n2n.data, th.ispl_n2n.ispl,
            th.ispl_n2l.data, th.ispl_n2l.ispl, posz,
            work_cap=work_cap, self_query=True, unique_pairs=True,
            r_max=r_max, prune_tol=prune_tol, boxsize=boxsize,
        )

    traverse_t = _median_run(traverse, repeats)
    work_j, status_j = traverse()
    jax.block_until_ready(work_j)
    status = [int(v) for v in np.asarray(status_j)]

    # --- shared-memory kernels on the produced interaction list -------------
    params = ffi.build_params(
        n_q=n, n_s=n, n_bins=int(centers_np.size), n_work=int(work_j.shape[0]),
        self_query=True, triangular=True, mode="softmax", r_max=r_max,
        boxsize=boxsize, temperature=temperature, eps=1e-60,
        r_safe=1e-12 * boxsize, pair_scale=1.0, max_leaf_size=leaf_size,
    )
    w = jnp.ones((n,), dtype=jnp.float64)
    perm = idz.astype(jnp.int32)

    # Gate B compares kernel *cost*, so time it over the rows that carry work.
    # The production kernels launch grid(work_cap) and return early on sentinel
    # rows, so timing the padded list measures empty blocks, not the leaf loop:
    # at N=1e5 that inflated 2.7 ms (M9.1) into 34.5 ms and made the shared-memory
    # change look like a 13x regression.  `fwd_kernel_padded_s` keeps the padding
    # waste visible as its own number.
    n_work_actual = status[0]
    assert 0 < n_work_actual <= int(work_j.shape[0])
    work_used = work_j[:n_work_actual]
    params_used = dict(params, n_work=int(n_work_actual))
    work_padded = work_j
    params_padded = params

    def fwd_kernel():
        return ffi.forward(posz, posz, centers_j, work_used, w, w, perm,
                           params_used)

    hist = jax.block_until_ready(fwd_kernel())
    fwd_k = _median_run(fwd_kernel, repeats)

    cot = jnp.full((centers_np.size,), 0.1, dtype=jnp.float64)

    def bwd_kernel():
        return ffi.backward(
            posz, posz, centers_j, work_used, w, w, perm, cot, params_used
        )

    bwd_k = _median_run(bwd_kernel, repeats)
    fwd_pad_k = _median_run(
        lambda: ffi.forward(posz, posz, centers_j, work_padded, w, w, perm,
                            params_padded),
        repeats,
    )

    # --- end to end: eager vs jit ------------------------------------------
    # Every timing wrapper must be a ZERO-ARG callable (_median_run calls fn()),
    # and the differentiated function must actually use its argument: closing
    # over pos_j and differentiating w.r.t. an unused parameter yields either a
    # TypeError or a meaningless zero gradient.
    def hist_of(p):
        return radius_softmax_histogram(
            p, bin_centers=centers_j, temperature=temperature,
            boxsize=boxsize, r_max=r_max, self_query=True, leaf_size=leaf_size,
            max_work_items=1 << 22,
        )

    def loss(p):
        return jnp.sum(hist_of(p) ** 2)

    jhist = jax.jit(hist_of)
    jgrad = jax.jit(jax.grad(loss))
    # Staged jitted programs. Their differences isolate how much of the traced
    # pipeline is device work versus dispatch overhead, which a single "host
    # fraction" cannot express once the whole call is one XLA program:
    #   jit_tree_only  zsort + build_tree_hierarchy, traced
    #   jit_tree_trav  the above plus the plane traversal op
    #   jit_fwd        the full public forward
    def _traced_traverse(q):
        posz_q, idz_q, th_q = jztree_planes(q, leaf_size=leaf_size)
        cap = min(max(1024, 16 * int(th_q.ispl_n2n.data.shape[0])), 1 << 22)
        return ffi.traverse(
            th_q.ispl_n2n.data, th_q.ispl_n2n.ispl,
            th_q.ispl_n2l.data, th_q.ispl_n2l.ispl, posz_q,
            work_cap=cap, self_query=True, unique_pairs=True,
            r_max=r_max, prune_tol=prune_tol, boxsize=boxsize,
        )

    jit_tree_only = jax.jit(lambda q: jztree_planes(q, leaf_size=leaf_size)[0])
    jit_tree_trav = jax.jit(lambda q: _traced_traverse(q)[0])
    jeager_vg = jax.value_and_grad(loss)
    jvg = jax.jit(jax.value_and_grad(loss))

    wall_fwd = _median_run(lambda: hist_of(pos_j), repeats)
    wall_grad = _median_run(lambda: jeager_vg(pos_j), repeats)
    if jax.default_backend() == "gpu":
        jit_fwd = _median_run(lambda: jhist(pos_j), repeats)
        jit_grad = _median_run(lambda: jgrad(pos_j), repeats)
        jit_vg = _median_run(lambda: jvg(pos_j), repeats)
        jit_tree = _median_run(lambda: jit_tree_only(pos_j), repeats)
        jit_trav = _median_run(lambda: jit_tree_trav(pos_j), repeats)
    else:
        # The CPU mirror builds its trees on the host and is eager-only (D019),
        # so the jit columns do not exist there. Record that instead of crashing,
        # which keeps the script runnable for CPU CI parity.
        jit_fwd = jit_grad = jit_vg = jit_tree = jit_trav = None

    device = {
        k: tree_build[k] + traverse_t[k] + fwd_k[k] for k in ("median", "min", "max")
    }
    host = {k: wall_fwd[k] - device[k] for k in ("median", "min", "max")}
    return {
        "N": n,
        "leaf_size": leaf_size,
        "dtype": "float64",
        "r_max": r_max,
        "backend": jax.default_backend(),
        "device": jax.devices()[0].device_kind,
        "n_work": status[0],
        "traverse_status": status[1],
        "traverse_steps": status[2],
        "work_cap": int(work_j.shape[0]),
        "n_nodes_bound": n_nodes_bound,
        "hist_sum": float(np.asarray(hist).sum()),
        "tree_build_s": tree_build,
        "traverse_s": traverse_t,
        "forward_kernel_s": fwd_k,
        "forward_kernel_padded_s": fwd_pad_k,
        "padding_waste_s": fwd_pad_k["median"] - fwd_k["median"],
        "backward_kernel_s": bwd_k,
        "wall_fwd_s": wall_fwd,
        "wall_fwd_bwd_s": wall_grad,
        "jit_fwd_s": jit_fwd,
        "jit_fwd_bwd_s": jit_grad,
        "jit_value_and_grad_s": jit_vg,
        "jit_tree_s": jit_tree,
        "jit_tree_traverse_s": jit_trav,
        "python_overhead_s": host,
        # Superseded metric, kept for continuity with the M9.1 table only.  It
        # subtracts standalone *eager* stage times from a wall time, and those
        # stage times carry their own Python dispatch, so the result is not a
        # host fraction -- measured -81% at N=1e5.
        "host_frac_legacy": host["median"] / wall_fwd["median"],
        # Fraction of the traced forward not accounted for by the staged device
        # programs. This is the number to read against the Rev 4 <=5% target.
        "host_frac_jit": (max(0.0, 1.0 - (jit_trav["median"] + fwd_k["median"])
                              / jit_fwd["median"]) if jit_fwd else None),
        "eager_dispatch_overhead_s": (wall_fwd["median"] - jit_fwd["median"]
                                      if jit_fwd else None),
        "jit_speedup_fwd": (wall_fwd["median"] / jit_fwd["median"]
                            if jit_fwd else None),
        "bwd_over_fwd": wall_grad["median"] / wall_fwd["median"],
        "tree_fallbacks": cpu_path.tree_fallback_count() - fallbacks_before,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, nargs="+", default=[10000, 100000])
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--leaf-size", type=int, default=32)
    ap.add_argument("--boxsize", type=float, default=1.0)
    ap.add_argument("--r-max", type=float, default=0.05)
    ap.add_argument("--temperature", type=float, default=0.05)
    ap.add_argument("--bins", type=int, default=20)
    ap.add_argument("--out", type=Path, default=Path("benchmarks/components.json"))
    ap.add_argument("--allow-large", action="store_true",
                    help="allow N > 1e5 (requires PLAN.md 2.6 approval)")
    args = ap.parse_args(argv)

    too_large = [n for n in args.n if n > 100000]
    if too_large and not args.allow_large:
        raise SystemExit(
            f"refusing N={too_large} without --allow-large (PLAN.md 2.6)"
        )

    centers = np.linspace(1e-3, args.r_max * 0.9, args.bins)
    payload = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": os.popen("git rev-parse HEAD 2>/dev/null").read().strip(),
        "git_describe": os.popen(
            "git describe --tags --always --dirty 2>/dev/null").read().strip(),
        "jax_version": jax.__version__,
        "host": platform.node(),
        "cwd": os.getcwd(),
        "repeats": args.repeats,
        "temperature": args.temperature,
        "bins": args.bins,
        "path": "plane-native traverse + shared-memory kernels (Rev 4)",
        "cases": [],
    }
    for n in args.n:
        case = bench_case(
            n, repeats=args.repeats, leaf_size=args.leaf_size,
            boxsize=args.boxsize, r_max=args.r_max, centers_np=centers,
            temperature=args.temperature,
        )
        payload["cases"].append(case)
        print(
            f"N={n:>8}  tree={1e3*case['tree_build_s']['median']:7.1f}ms "
            f"traverse={1e3*case['traverse_s']['median']:7.1f}ms "
            f"fwd={1e3*case['forward_kernel_s']['median']:6.1f}ms "
            f"bwd={1e3*case['backward_kernel_s']['median']:6.1f}ms "
            f"wall_fwd={case['wall_fwd_s']['median']:6.3f}s "
            f"jit_fwd={(case['jit_fwd_s']['median'] if case['jit_fwd_s'] else float('nan')):6.3f}s "
            f"wall_grad={case['wall_fwd_bwd_s']['median']:6.3f}s "
            f"hostfrac_jit={(100.0*case['host_frac_jit'] if case['host_frac_jit'] is not None else float('nan')):5.1f}% "
            f"pad={1e3*case['padding_waste_s']:6.1f}ms "
            f"items={case['n_work']} status={case['traverse_status']} "
            f"fallbacks={case['tree_fallbacks']}"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
