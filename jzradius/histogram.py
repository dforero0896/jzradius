"""Public differentiable radius-histogram API (PLAN.md 7, 11; Rev 4 A5).

``radius_softmax_histogram`` is a ``jax.custom_vjp`` function whose forward and
backward rules are device programs on a GPU backend:

1. validation is static (dtype, shape, config); no device data is read,
2. ``jztree.zsort`` + ``jztree.build_tree_hierarchy`` build the Morton
   hierarchy on device (:func:`jztree_planes`),
3. one typed-FFI call (:func:`jzradius.ffi.traverse` / ``traverse_cross``)
   walks the packed planes and returns the padded interaction list plus a
   device status vector -- no Python level loop, no per-level host sync,
4. the shared-memory forward/backward kernels produce the histogram and its
   analytic VJP.

Because all four steps trace, ``jax.jit``, ``jax.grad`` and
``jit(value_and_grad)`` all work on a GPU (Rev 4 G5; the eager-only deviation
D008 is closed by D016).  Tracing requires an explicit ``r_max``: the
median-spacing default and the value-dependent bin checks need a host read
(:mod:`jzradius.cpu_path`, eager/CPU only).

A traced program cannot raise, so a violation of something that would be an
exception eagerly -- interaction-list overflow (``max_work_items``) or hard
edges beyond ``r_max`` -- poisons the histogram with ``NaN`` instead of
silently returning an under-counted result.  Eager calls raise.  The CPU
backend keeps the host-side mirror and remains eager-only.
"""

from __future__ import annotations

import contextlib
import os
from functools import partial
from typing import Optional

import jax
import jax.numpy as jnp
import numpy as np

from . import cpu_path, ffi
from .config import (
    LOS_BY_CODE,
    LOS_CODES,
    RadiusHistogramConfig,
    normalize_boxsize_lengths,
    r_safe as _r_safe,
    validate_config,
    validate_ells,
    validate_los,
)
from .cpu_path import build_radius_trees  # re-export: legacy tests/scripts
from .cpu_path import _TREE_FALLBACKS  # re-export: scratch/plane_validate.py
from .errors import JzRadiusError, RadiusConfigError, WorkQueueOverflow

__all__ = ["radius_softmax_histogram", "build_radius_trees", "jztree_planes"]

# M11.2 static traversal mode switch.  "fused" (default) runs the GPU
# traversal with leaf rectangles processed from a shared-memory queue and never
# materialises the interaction list; "legacy"/"bfs"/"0"/"off"/"false" keeps the
# original BFS traversal + flat work-list path for A/B comparison and rollback.
_FUSED_TRAVERSAL = os.environ.get("JZRADIUS_TRAVERSAL_MODE", "fused").strip().lower() not in (
    "legacy", "bfs", "0", "off", "false"
)

_MODES = ("softmax", "gaussian", "hard")
# Taps (softmax: bins) one soft axis may spread over.  The kernels hold
# the window in fixed-size stack arrays; wider grids are refused here
# rather than silently truncated there.
_SOFT_AXIS_MAX_BINS = 128


def _is_tracer(x) -> bool:
    return isinstance(x, jax.core.Tracer)


@contextlib.contextmanager
def _set_skip_checks_scope(checks):
    """Disable jztree's checks through ``set_skip_checks`` and restore the flag."""
    old = bool(getattr(checks, "_skip_checks", False))
    checks.set_skip_checks(True)
    try:
        yield
    finally:
        checks.set_skip_checks(old)


def _jztree_check_scope():
    """Context manager that makes jztree's runtime checks inert for one trace.

    ``raise_if`` guards are unnecessary for jzradius -- traversal overflow and
    hard edges beyond ``r_max`` are reported through our own device status --
    and a guard that aborts inside a traced program is exactly what the traced
    path must avoid (D015).  Which switch exists depends on the jztree build:

    * ``jztree.checks.skip_checks()`` (scoped; jztree >= 1.2 with the fork's
      context manager),
    * ``jztree.checks.set_skip_checks()`` (jztree >= 1.2, process-wide; the
      previous value is restored here),
    * ``jztree.jax_ext.disabled_raise_if()`` (the 39eea8e revision plus
      ``patches/jztree-disabled_raise_if.patch``).
    """
    try:
        from jztree.checks import skip_checks
    except ImportError:
        pass
    else:
        return skip_checks()

    try:
        import jztree.checks as checks
    except ImportError:
        checks = None
    if checks is not None and hasattr(checks, "set_skip_checks"):
        return _set_skip_checks_scope(checks)

    try:
        from jztree.jax_ext import disabled_raise_if
    except ImportError:
        pass
    else:
        return disabled_raise_if()

    raise JzRadiusError(
        "jax.jit needs a jztree whose runtime checks can be switched off, which "
        "neither this jztree nor the bundled patch provides. Install the fork "
        "with `pip install \"jzradius[cuda13]\"` (it pulls jztree >= 1.2), or "
        "apply `patches/jztree-disabled_raise_if.patch` to the 39eea8e "
        "checkout (see docs/installation.md); eager calls work without it."
    )


def jztree_planes(pos, *, leaf_size: int, num_total: Optional[int] = None):
    """Morton sort + a balanced jztree hierarchy, entirely on the device.

    Returns ``(posz, idz, hierarchy)``.  The depth comes from jztree's own
    configuration (``coarse_fac=4``, ``stop_coarsen=1``) so the packed planes
    are already a balanced multi-level tree: no host-side re-balancing pass is
    needed (this replaces the ``add_balancing_levels`` host fix of D014).  The
    allocation factor is retried eagerly because jztree's node-count estimate
    can come up short on irregular inputs (D011); under tracing there is no
    retry, so a single conservative factor is used and jztree's runtime checks
    are switched off (:func:`_jztree_check_scope`) to keep the whole program
    device-resident.

    ``num_total`` is the *global* particle count the hierarchy is sized from.
    Outside a mesh it is ``None`` and jztree falls back to the local length;
    inside ``shard_map`` jztree refuses a bare array (``tree.py`` calls
    ``get_num_total(..., default_to_length=not in_shard_map_context())``), so
    the sharded path must pass ``shard_length * n_devices`` here.
    """
    import os

    os.environ.setdefault("JZTREE_SKIP_JAX_CUDA_CHECK", "1")
    from jztree.tree import TreeConfig, build_tree_hierarchy, zsort

    posz, idz = zsort(pos)
    if num_total is not None:
        from jztree.data import Pos

        posz_for_tree = Pos(pos=posz, num_total=int(num_total))
    else:
        posz_for_tree = posz
    if _is_tracer(pos):
        # Under jit there is no retry: use a static, conservative allocation
        # factor and switch off jztree's error guards so the whole program
        # remains device-resident.  jzradius reports traversal overflow through
        # its own device status (see `_hist_core_fwd`).
        with _jztree_check_scope():
            th = build_tree_hierarchy(
                posz_for_tree,
                TreeConfig(
                    max_leaf_size=int(leaf_size),
                    coarse_fac=4.0,
                    stop_coarsen=1,
                    alloc_fac_nodes=4.0,
                ),
            )
        return posz, idz.astype(jnp.int32), th

    last_error = None
    for fac in (2.0, 4.0, 1.0):
        try:
            th = build_tree_hierarchy(
                posz_for_tree,
                TreeConfig(
                    max_leaf_size=int(leaf_size),
                    coarse_fac=4.0,
                    stop_coarsen=1,
                    alloc_fac_nodes=fac,
                ),
            )
            return posz, idz.astype(jnp.int32), th
        except RuntimeError as exc:  # allocation too small: retry larger
            last_error = exc
    raise JzRadiusError(f"jztree hierarchy build failed: {last_error}")


class _PlaneUnavailable(JzRadiusError):
    """The device plane hierarchy could not be built (carries the cause)."""

    def __init__(self, side: str, cause: BaseException):
        super().__init__(
            f"GPU plane traversal unavailable for the {side} tree: {cause!r}"
        )
        self.side = side
        self.cause = cause


def _try_planes(pos, *, leaf_size: int, side: str, num_total: Optional[int] = None):
    """Plane hierarchy for the production device path, or the failure cause."""
    try:
        return jztree_planes(pos, leaf_size=leaf_size, num_total=num_total), None
    except Exception as exc:  # keep the cause: the caller must not mask it
        _TREE_FALLBACKS.append(1)
        return None, _PlaneUnavailable(side, exc)


def _float_array_eager(value):
    """Host-materialise a *concrete* array (the only host-read point here).

    ``tests/test_production_hygiene.py`` allows device->host reads only inside
    ``*_eager`` functions; every ``np.asarray`` in this module goes through
    this one, which is only ever reached with validated, concrete inputs.
    """
    return np.asarray(value, dtype=np.float64)


def _check_theta_positions_eager(pos, name):
    """Reject a Cartesian catalogue passed by mistake to ``binning='theta'``."""
    arr = _float_array_eager(pos)
    if arr.size == 0:
        return
    norms = np.linalg.norm(arr.astype(np.float64, copy=False), axis=-1)
    if not np.all(np.abs(norms - 1.0) <= 1e-3):
        raise RadiusConfigError(
            f"{name} must be unit vectors for binning='theta' (tolerance 1e-3); "
            f"got |x| in [{float(np.min(norms)):.6g}, {float(np.max(norms)):.6g}]"
        )


def _resolve_centers_and_rmax(
    pos, centers, r_max, temperature, boxsize, mode="softmax"
):
    """Dispatch bin/``r_max`` resolution onto the traced or eager branch."""
    if _is_tracer(pos):
        return _resolve_centers_and_rmax_traced(centers, r_max, mode, pos.dtype)
    return cpu_path.resolve_centers_and_rmax_eager(
        pos, centers, r_max, temperature, boxsize, mode
    )


def _soft_continuation_edges_eager(edges, soft_pad, soft_alpha, boxsize):
    """Buffer bins beyond both edges, cucount ``soft_pad`` style.

    ``soft_pad=z`` extends the counting range by ``z`` kernel widths beyond the
    outermost edges.  The extension follows the natural continuation of the
    grid -- geometric for a log-uniform grid, the local spacing otherwise --
    and is quantised to whole buffer bins.  Returns ``(extended_edges,
    n_lower)``; the real bins are ``extended_edges[n_lower:n_lower+n_bins+1]``.
    """
    edges = _float_array_eager(edges)
    if soft_pad <= 0.0 or edges.size < 2:
        return edges, 0
    ds_lo = edges[1] - edges[0]
    ds_hi = edges[-1] - edges[-2]
    sigma_lo = float(soft_alpha) * ds_lo
    sigma_hi = float(soft_alpha) * ds_hi
    n_lo = int(np.ceil(soft_pad * sigma_lo / ds_lo)) if ds_lo > 0.0 else 0
    n_hi = int(np.ceil(soft_pad * sigma_hi / ds_hi)) if ds_hi > 0.0 else 0

    positive = bool(np.all(edges > 0.0))
    log_uniform = False
    dlog = None
    if positive:
        dlog = np.diff(np.log(edges))
        log_uniform = bool(np.allclose(dlog, dlog[0], rtol=1e-9, atol=1e-14))

    lower = []
    if log_uniform:
        lower = [edges[0] * np.exp(-k * dlog[0]) for k in range(1, n_lo + 1)]
    else:
        lower = [edges[0] - k * ds_lo for k in range(1, n_lo + 1)]
    # Separations are non-negative: a pad that reaches below zero cannot hold a
    # pair, so drop those buffer bins instead of putting negative edges in front.
    lower = [e for e in lower if e > 0.0]
    upper = []
    if log_uniform:
        upper = [edges[-1] * np.exp(k * dlog[-1]) for k in range(1, n_hi + 1)]
    else:
        upper = [edges[-1] + k * ds_hi for k in range(1, n_hi + 1)]

    if boxsize is not None:
        sides = np.asarray(boxsize, dtype=np.float64).reshape(-1)
        positive_sides = sides[sides > 0.0]
        if positive_sides.size:
            # cucount clamps the soft-pad extension below half the smallest
            # box side even though hard minimum-image separations can reach
            # the box half-diagonal (D033); drop buffer edges beyond it.
            limit = 0.5 * float(np.min(positive_sides))
            upper = [e for e in upper if e < limit]

    if not lower and not upper:
        return edges, 0
    extended = np.concatenate(
        [np.asarray(lower[::-1], dtype=np.float64), edges,
         np.asarray(upper, dtype=np.float64)]
    )
    return extended, len(lower)


def _resolve_centers_and_rmax_traced(centers, r_max, mode, dtype):
    """Trace-safe bin resolution: static shapes only, explicit ``r_max``.

    Returns ``(bins, r_max, config_ok)``.  ``config_ok`` is a *device* scalar:
    the one value-dependent check that can be cheaply evaluated on device (hard
    edges must not exceed ``r_max``, otherwise the last bins are unreachable and
    the pair set silently shrinks) is folded into the caller's loud-failure
    flag instead of raising, because a traced program cannot raise.
    """
    if r_max is None:
        raise RadiusConfigError(
            "r_max must be provided explicitly when tracing; the "
            "median-spacing default needs host access"
        )
    r_max = float(r_max)
    # Bin values are held in the particle dtype so the kernels receive one
    # scalar type for positions, weights and centres.  In a float32 script the
    # edge/centre checks must tolerate the float32 rounding of a decimal edge
    # (e.g. 0.05 -> 0.0500000007), otherwise a valid request aborts.
    eps = np.finfo(np.float32).eps if dtype == jnp.float32 else 1e-12
    tol = 8.0 * float(eps) * max(1.0, abs(r_max))
    if mode in ("hard", "gaussian"):
        if centers is None:
            raise RadiusConfigError(f"{mode} mode requires bin_edges")
        edges = jnp.asarray(centers, dtype=dtype)
        if edges.ndim != 1 or edges.shape[0] < 2:
            raise RadiusConfigError(
                "bin_edges must be a 1-D array with at least two edges"
            )
        return edges, r_max, jnp.all(edges <= r_max + tol)
    if centers is None:
        centers_j = jnp.linspace(0.0, r_max, 32, dtype=dtype)
        return centers_j, r_max, jnp.array(True)
    centers_j = jnp.asarray(centers, dtype=dtype)
    if centers_j.ndim != 1 or centers_j.shape[0] < 1:
        raise RadiusConfigError("bin_centers must be a non-empty 1-D array")
    return centers_j, r_max, jnp.all(centers_j <= r_max + tol)


def _n_work_eager(status) -> int:
    """Eager-only: read the row count from the device traversal status word."""
    return int(np.asarray(status)[0])


def _validate_split_labels_eager(arr, size: int, n_splits: int, name: str):
    """Eager-only integer split-label validation.

    Split labels are static validation data, not part of the traced kernel
    inputs.  The helper exists so the host read stays in an ``_eager`` scope and
    the production module keeps passing the Rev 4 hygiene gate.
    """
    if arr.shape != (size,):
        raise RadiusConfigError(
            f"{name} must have shape ({size},), got {arr.shape}"
        )
    if not jnp.issubdtype(arr.dtype, jnp.integer):
        raise RadiusConfigError(f"{name} must be an integer array")
    if not _is_tracer(arr):
        arr_np = np.asarray(arr)
        if np.any(arr_np < 0) or np.any(arr_np >= n_splits):
            raise RadiusConfigError(
                f"{name} labels must lie in [0, {n_splits})"
            )


def _check_status_eager(counts, max_work_items: int) -> None:
    """Eager-only: read the traversal status word once and raise on trouble.

    ``counts = [n_work, status, steps]`` comes back from the traversal op on
    device.  Status 1 is an interaction-list overflow, status 2 means the
    packed planes are inconsistent.  This is the only kind of device-to-host
    read in the production call, and it never runs inside a trace (Rev 4 G3).
    ``max_work_items`` names the caller's hard limit; the per-call capacity that
    actually tripped is reported by :func:`_traverse_plane_eager`.
    """
    status = int(np.asarray(counts)[1])
    if status == 4:
        raise JzRadiusError(
            "device traversal exhausted its kernel-launch budget with pairs "
            "still on the frontier; the interaction list is truncated (D025)"
        )
    if status == 2:
        raise JzRadiusError(
            "device traversal rejected inconsistent packed tree planes "
            "(empty plane below the root, or offsets that do not describe a "
            "dense packed hierarchy)"
        )
    if status:
        raise WorkQueueOverflow(
            "device traversal interaction list overflowed "
            f"(max_work_items={int(max_work_items)})"
        )


def _traverse_fused_eager(run, frontier_cap: int, max_work_items: int, *,
                          growth: int = 4, retries: int = 4):
    """Eager fused traversal grow-and-retry on frontier overflow only.

    The fused walk never emits a work list, so the only capacity that can
    overflow is the frontier.  A trace cannot retry (the status becomes NaN),
    so the caller runs this helper only eagerly.
    """
    frontier_cap = int(frontier_cap)
    for attempt in range(int(retries) + 1):
        hist, status = run(frontier_cap)
        word = int(np.asarray(status)[1])
        if word == 2:
            raise JzRadiusError(
                "device traversal rejected inconsistent packed tree planes "
                "(empty plane below the root, or offsets that do not describe "
                "a dense packed hierarchy)"
            )
        if word == 4:
            raise JzRadiusError(
                "device fused traversal ran out of its fixed kernel-launch "
                f"budget with pairs still on the frontier (frontier_cap="
                f"{frontier_cap})"
            )
        if word == 5:
            raise WorkQueueOverflow(
                "device fused traversal exceeded "
                f"max_work_items={int(max_work_items)}"
            )
        if word == 0:
            return hist, status, frontier_cap
        bigger = min(1 << 26, frontier_cap * int(growth))
        if bigger <= frontier_cap:
            raise WorkQueueOverflow(
                f"device fused traversal exceeded frontier_cap={frontier_cap} "
                f"and cannot grow further (attempt {attempt + 1}, "
                f"max_work_items={int(max_work_items)})"
            )
        frontier_cap = bigger
    raise WorkQueueOverflow(
        f"device fused traversal still overflowed after growing to "
        f"frontier_cap={frontier_cap} (attempts={int(retries) + 1})"
    )


def _traverse_plane_eager(run, work_cap: int, frontier_cap: int,
                          max_work_items: int, *, growth: int = 4,
                          retries: int = 3):
    """Eager plane traversal with Rev 4's grow-and-retry overflow fallback.

    A2 sizes the interaction list from static shapes only.  That is an
    *estimate*, not a bound, and there are two independent device resources that
    can be exhausted: the interaction list (rows emitted) and the frontier
    (node pairs held simultaneously).  Both are grown here and reported back so
    the caller can cache a good size.  Rev 4 §6 prescribes exactly this remedy
    for the "static work_cap wastes memory or overflows" risk; a trace cannot
    retry, so it poisons instead (D016).

    Retrying is safe: the compaction is prefix-sum based, so a larger capacity
    yields the same list plus the rows that did not fit before, never a
    different pair set.
    """
    work_cap, frontier_cap = int(work_cap), int(frontier_cap)
    for attempt in range(int(retries) + 1):
        work, status = run(work_cap, frontier_cap)
        word = int(np.asarray(status)[1])
        if word == 2:
            raise JzRadiusError(
                "device traversal rejected inconsistent packed tree planes "
                "(empty plane below the root, or offsets that do not describe "
                "a dense packed hierarchy)"
            )
        if word == 4:
            raise JzRadiusError(
                "device traversal ran out of its fixed kernel-launch budget "
                f"(2*nlevels+1 steps) with pairs still on the frontier: the "
                f"interaction list would be truncated at work_cap={work_cap}. "
                "This indicates a packed hierarchy whose depth does not match "
                "its plane count (D025)."
            )
        if word == 0:
            return work, status, work_cap, frontier_cap
        bigger_work = min(int(max_work_items), work_cap * int(growth))
        # 1 << 26 is the self-traversal handler's own frontier clamp
        # (`kFrontierMax`, the same ceiling `_caps` uses for a dense traced
        # call).  A 1 << 24 ceiling here was below what a 5-7 M-point
        # catalogue needs with the default leaf size (leaf 64 wants more),
        # so the grow-and-retry loop stalled before the walk could finish.
        bigger_front = min(1 << 26, frontier_cap * int(growth))
        if bigger_work <= work_cap and bigger_front <= frontier_cap:
            raise WorkQueueOverflow(
                f"device traversal exceeded work_cap={work_cap} / "
                f"frontier_cap={frontier_cap} and cannot grow further "
                f"(max_work_items={int(max_work_items)}, frontier ceiling "
                f"1<<26; attempt {attempt + 1})"
            )
        work_cap, frontier_cap = bigger_work, bigger_front
    raise WorkQueueOverflow(
        f"device traversal still overflowed after growing to work_cap="
        f"{work_cap} frontier_cap={frontier_cap} "
        f"(max_work_items={int(max_work_items)})"
    )


def _sharded_hist_core(
    q, s, wq, ws, centers, *, self_query, pair_convention, temperature,
    soft_alpha, boxsize,
    r_max, leaf_size, mode, max_work_items, has_wq, has_ws, mesh, exchange,
    ells=(0,), los=6, centers2=None, soft_axes=1, theta_soft=0,
    s_mu=0, k_axis=0, sattrs=0, sel_s_min=0.0, sel_s_max=0.0,
    sel_cos_lo=-1.0, sel_cos_hi=1.0,
):
    """Two-point counts over a device mesh (plan Phases 1-2).

    **Cross** (``self_query=False``): the query catalogue is split along the
    mesh axis and the source is replicated.  Each device walks its own shard
    against the full source and the per-shard histograms are summed with
    ``psum``.  Every ordered pair ``(i in shard k, j in source)`` is visited on
    exactly one device.

    **Self** (``self_query=True``): the source is the query itself, laid out as
    a per-device *suffix* starting at the shard (device ``k`` sees rows
    ``[kL, kL + N_pad)`` of the padded catalogue).  With the kernel's
    global-index unordered rule (``unique_cross``) that visits each unordered
    pair exactly once, so the total work stays at the usual ``N^2 / 2`` instead
    of the ``N^2`` a full-source cross walk would spend.  Pair identity is the
    *global input index*: both arrays' ``orig`` share the same ``kL`` origin, so
    comparing their local values is the global comparison.  Only
    ``pair_convention="unique"`` is implemented; ``directed_half`` would need an
    "exclude i == j" rule that is not written yet and is refused.

    Anisotropic axes (``ells``/``los`` multipoles, ``theta``, ``(rp, pi)``)
    ride the same walk: the histogram is a flat output of whatever length the
    kernel produces, so a pole axis or a second binning axis only changes the
    per-shard histogram size.  ``centers2`` (the angular or ``pi`` axis) is
    replicated like ``centers``.  For a sharded *self* correlation the
    unordered rule is still the global input index, so every unordered pair is
    visited on exactly one device and the counts are the unsharded ones.

    Capacities are per shard: ``max_work_items`` and the frontier ceiling
    ``_caps`` derives from it both describe *one device's* buffers, because
    ``_caps`` reads the static plane shapes of the shard it runs on.
    """
    try:
        from jax import shard_map            # jax >= 0.8
    except ImportError:                      # pragma: no cover - older jax
        from jax.experimental.shard_map import shard_map
    from jax.sharding import PartitionSpec as P

    from .mesh import mesh_size, pad_for_sharding, shard_leading_axis

    axis = mesh.axis_names[0]
    ndev = mesh_size(mesh)

    if exchange:
        raise NotImplementedError(
            "exchange=True (input already split across processes) is Phase 5 "
            "of docs/multidevice-plan.md; Phase 1 shards one process's arrays "
            "over its devices"
        )
    if self_query and pair_convention != "unique":
        raise RadiusConfigError(
            "sharded self-correlation implements pair_convention='unique' "
            "only; 'directed_half' needs a distinct global i != j rule "
            "(docs/multidevice-plan.md, Phase 2)"
        )
    if jax.default_backend() != "gpu":
        raise NotImplementedError(
            "the sharded path needs the device traversal; the CPU mirror is "
            "eager-only and cannot run under shard_map (D019)"
        )

    if centers is None:
        # Resolve the default bins here so every shard_map operand is a real
        # array: `None` is an empty pytree leaf and would desynchronise the
        # in_specs tuple from the argument list.
        centers, r_max, _ = _resolve_centers_and_rmax(
            q, None, r_max, temperature, boxsize, mode
        )

    q_pad, wq_pad, nq_pad = pad_for_sharding(q, wq, ndev)
    sharded_q = shard_leading_axis(q_pad, mesh, axis)
    sharded_wq = shard_leading_axis(wq_pad, mesh, axis)
    shard_len = nq_pad // ndev

    # jztree sizes each device's hierarchy from `num_total // ndev`, so each
    # side gets the global count that would put its own local length on a
    # device: the padded query count, and the source count times the device
    # count (the source operand is replicated, so its "global" count is the
    # local length on every device).
    if self_query:
        ws_pad = pad_for_sharding(q, ws, ndev)[1]
        # One extra padded-catalogue's worth of rows lets every device take a
        # fixed-size N_pad window [kL, kL + N_pad) of the *suffix* source.
        # Device k only needs the real suffix [kL, N_pad); the last kL rows of
        # its window are a wrap-around copy of the head of the catalogue.  Do
        # NOT pad with identical filler positions (the column mean): millions
        # of coincident points build a degenerate tree and make the walk ~6x
        # slower at D=2-3 (measured).  The wrap copy reuses real positions with
        # zero weight, so it is spatially ordinary and contributes nothing.
        s_ext = jnp.concatenate([q_pad, q_pad], axis=0)
        ws_ext = jnp.concatenate(
            [ws_pad, jnp.zeros((nq_pad,), dtype=q.dtype)], axis=0
        )
        plane_num_totals = (int(nq_pad), int(nq_pad) * int(ndev))
    else:
        s_ext = s
        ws_ext = ws
        plane_num_totals = (int(nq_pad), int(s.shape[0]) * int(ndev))

    # `centers2` must stay a *concrete* NumPy constant: `_hist_core` takes it
    # in a `custom_vjp` nondiff slot, and a `shard_map` operand is a tracer
    # inside the mapped function (JAX rejects tracers there).  It is a static
    # grid anyway, so it travels in the closure.
    empty_splits = jnp.zeros((0,), dtype=jnp.int32)

    def _per_device(q_, s_, wq_, ws_, c_, spq_, sps_):
        if self_query:
            k = jax.lax.axis_index(axis)
            s_ = jax.lax.dynamic_slice_in_dim(s_, k * shard_len, nq_pad, axis=0)
            ws_ = jax.lax.dynamic_slice_in_dim(ws_, k * shard_len, nq_pad, axis=0)
        counts = _hist_core(
            q_, s_, wq_, ws_, c_,
            # The traversal is a cross walk in both cases: for a sharded self
            # correlation the source is a different tree over the same
            # catalogue, and the unordered rule is applied per particle below.
            False, pair_convention, temperature, soft_alpha, boxsize, r_max,
            leaf_size, mode, max_work_items,
            # the padded weights are explicit now, so the "absent weight"
            # folding must stay off: its zeros are what makes padding harmless
            True, True, False, False,
            plane_num_totals,
            bool(self_query),
            ells, los,
            # `_hist_core` decides `rp_pi` from this array being present, so a
            # placeholder zeros(0) operand must never reach it.
            centers2,
            int(soft_axes), int(theta_soft),
            int(s_mu), int(k_axis), int(sattrs), float(sel_s_min),
            float(sel_s_max), float(sel_cos_lo), float(sel_cos_hi),
            0, spq_, sps_,
        )
        return jax.lax.psum(counts, axis)

    return shard_map(
        _per_device,
        mesh=mesh,
        in_specs=(P(axis), P(None), P(axis), P(None), P(None), P(), P()),
        out_specs=P(None),
    )(sharded_q, s_ext, sharded_wq, ws_ext, centers, empty_splits,
      empty_splits)


def _radius_softmax_histogram_impl(
    pos_query,
    pos_source=None,
    bin_centers=None,
    *,
    bin_edges=None,
    bin_edges2=None,
    temperature: float = 0.05,
    soft_alpha: float = 0.5,
    boxsize: float | tuple[float, float, float] | None = None,
    r_max: Optional[float] = None,
    weights_query=None,
    weights_source=None,
    self_query: Optional[bool] = None,
    pair_convention: str = "unique",
    leaf_size: int = 32,
    deterministic: bool = False,
    mode: str = "softmax",
    max_work_items: int = 1 << 22,
    sharding_mesh=None,
    exchange: bool = False,
    periodic: bool = True,
    ells=None,
    los: str = "z",
    binning: str = "s",
    soft_axes: int = 1,
    theta_soft: int = 0,
    sattrs: int = 0,
    sel_s_min: float = 0.0,
    sel_s_max: float = 0.0,
    sel_cos_lo: float = -1.0,
    sel_cos_hi: float = 1.0,
    n_splits: int = 0,
    splits_query=None,
    splits_source=None,
):
    """Internal implementation; use :func:`radius_softmax_histogram`."""
    if mode not in _MODES:
        raise RadiusConfigError(f"mode must be one of {_MODES}, got {mode!r}")
    if pair_convention not in ("unique", "directed_half"):
        raise RadiusConfigError(f"unknown pair_convention {pair_convention!r}")
    boxsize = tuple(float(v) for v in normalize_boxsize_lengths(boxsize, periodic))
    ells_t = validate_ells(ells)
    los = validate_los(los)
    if binning not in ("s", "theta", "rp_pi", "s_mu", "s_k"):
        raise RadiusConfigError(f"unknown binning {binning!r}")
    # Theta's angular axis travels in `bin_edges2` too, so the two-axis flags
    # come from `binning` (set by the public entry point), not merely from an
    # array being present.
    s_mu = binning == "s_mu"
    k_axis = binning == "s_k"
    rp_pi = (bin_edges2 is not None and not theta_soft and not s_mu
             and not k_axis)
    if rp_pi:
        if ells_t:
            raise NotImplementedError(
                "binning='rp_pi' is isotropic; multipoles need binning='s'"
            )
        softmax_axes = mode == "softmax"
        if softmax_axes:
            # Softmax takes the axis *centres*, exactly like the s axis.
            if bin_centers is None:
                raise RadiusConfigError(
                    "binning='rp_pi' with mode='softmax' requires bin_centers (rp)"
                )
            rp_e = _float_array_eager(bin_centers)
            pi_e = _float_array_eager(bin_edges2)
            for name, e in (("rp centres", rp_e), ("pi centres", pi_e)):
                if (e.ndim != 1 or e.size < 1 or not np.all(np.isfinite(e))
                        or np.any(np.diff(e) <= 0)):
                    raise RadiusConfigError(
                        f"{name} must be a finite, strictly increasing 1-D array"
                    )
            if r_max is None:
                # Half a bin of slack so the outermost window is not clipped.
                drp = 0.5 * float(np.max(np.diff(rp_e))) if rp_e.size > 1 else 0.0
                dpi = 0.5 * float(np.max(np.diff(pi_e))) if pi_e.size > 1 else 0.0
                r_max = float(np.hypot(
                    rp_e[-1] + drp, max(abs(pi_e[0]), abs(pi_e[-1])) + dpi))
        else:
            if bin_edges is None:
                raise RadiusConfigError("binning='rp_pi' requires bin_edges (rp)")
            rp_e = _float_array_eager(bin_edges)
            pi_e = _float_array_eager(bin_edges2)
            for name, e in (("rp", rp_e), ("pi", pi_e)):
                if (e.ndim != 1 or e.size < 2 or not np.all(np.isfinite(e))
                        or np.any(np.diff(e) <= 0)):
                    raise RadiusConfigError(
                        f"{name} edges must be a finite, strictly increasing 1-D array"
                    )
            if rp_e[0] < 0.0:
                raise RadiusConfigError("rp edges must be non-negative")
            if r_max is None:
                r_max = float(np.hypot(
                    rp_e[-1], max(abs(pi_e[0]), abs(pi_e[-1]))))
    if s_mu:
        if mode != "hard":
            raise NotImplementedError(
                "binning='s_mu' supports mode='hard' only; the soft kernel is "
                "one-dimensional in the separation"
            )
        if bin_edges is None or bin_edges2 is None:
            raise RadiusConfigError(
                "binning='s_mu' requires bin_edges (s) and bin_edges2 (mu)"
            )
        s_e = _float_array_eager(bin_edges)
        mu_e = _float_array_eager(bin_edges2)
        for name, e in (("s", s_e), ("mu", mu_e)):
            if (e.ndim != 1 or e.size < 2 or not np.all(np.isfinite(e))
                    or np.any(np.diff(e) <= 0)):
                raise RadiusConfigError(
                    f"{name} edges must be a finite, strictly increasing 1-D "
                    "array"
                )
        if s_e[0] < 0.0:
            raise RadiusConfigError("s edges must be non-negative")
        if mu_e[0] < -1.0 or mu_e[-1] > 1.0:
            raise RadiusConfigError("mu edges must lie in [-1, 1]")
        bin_edges = s_e
        bin_edges2 = mu_e
        if r_max is None:
            r_max = float(s_e[-1])
    if k_axis:
        if mode != "hard":
            raise NotImplementedError(
                "binning='s_k' supports mode='hard' only"
            )
        if bin_edges is None or bin_edges2 is None:
            raise RadiusConfigError(
                "binning='s_k' requires bin_edges (s) and bin_edges2 (k values)"
            )
        s_e = _float_array_eager(bin_edges)
        k_v = _float_array_eager(bin_edges2)
        if (s_e.ndim != 1 or s_e.size < 2 or not np.all(np.isfinite(s_e))
                or np.any(np.diff(s_e) <= 0)):
            raise RadiusConfigError(
                "s edges must be a finite, strictly increasing 1-D array"
            )
        if (k_v.ndim != 1 or k_v.size < 1 or not np.all(np.isfinite(k_v))
                or np.any(np.diff(k_v) <= 0)):
            raise RadiusConfigError(
                "k values must be a finite, strictly increasing 1-D array"
            )
        if s_e[0] < 0.0:
            raise RadiusConfigError("s edges must be non-negative")
        if k_v[0] < 0.0:
            raise RadiusConfigError("k values must be non-negative")
        bin_edges = s_e
        bin_edges2 = k_v
        if r_max is None:
            r_max = float(s_e[-1])

    q = jnp.asarray(pos_query)
    if q.ndim != 2 or q.shape[1] != 3:
        raise RadiusConfigError(f"pos_query must have shape (N, 3), got {q.shape}")
    if q.dtype not in (jnp.float32, jnp.float64):
        raise RadiusConfigError(f"only float32/float64 are supported, got {q.dtype}")
    if q.shape[0] == 0:
        raise RadiusConfigError("pos_query must contain at least one particle")

    inferred_self = pos_source is None
    if self_query is None:
        self_query = inferred_self
    self_query = bool(self_query)
    if self_query:
        if pos_source is not None and jnp.asarray(pos_source).shape != q.shape:
            raise RadiusConfigError(
                "self_query=True requires pos_source to match pos_query"
            )
        s = q
    else:
        if pos_source is None:
            raise RadiusConfigError(
                "pos_source is required unless self_query is True / implied"
            )
        s = jnp.asarray(pos_source)
        if s.ndim != 2 or s.shape[1] != 3:
            raise RadiusConfigError(f"pos_source must have shape (N, 3), got {s.shape}")
        if s.dtype != q.dtype:
            raise RadiusConfigError("query and source positions must share a dtype")
        if s.shape[0] == 0:
            raise RadiusConfigError("pos_source must contain at least one particle")

    if pair_convention == "directed_half" and not self_query:
        raise RadiusConfigError("directed_half is only defined for self_query=True")
    if deterministic:
        raise JzRadiusError(
            "deterministic=True is not implemented for the FFI path yet: the "
            "kernels accumulate with atomics (PLAN.md 6.7 allows this; see "
            "docs/limitations.md and deviation D007)"
        )

    has_wq = weights_query is not None
    has_ws = weights_source is not None
    nq, ns = int(q.shape[0]), int(s.shape[0])
    wq = (
        jnp.asarray(weights_query, dtype=q.dtype)
        if has_wq
        else jnp.ones((nq,), dtype=q.dtype)
    )
    if has_wq and wq.shape != (nq,):
        raise RadiusConfigError("weights_query must have shape (N_query,)")
    ws = (
        jnp.asarray(weights_source, dtype=s.dtype)
        if has_ws
        else jnp.ones((ns,), dtype=s.dtype)
    )
    if has_ws and ws.shape != (ns,):
        raise RadiusConfigError("weights_source must have shape (N_source,)")

    n_splits = int(n_splits)
    if n_splits < 0:
        raise RadiusConfigError(f"n_splits must be >= 0, got {n_splits}")
    if n_splits > 0:
        if mode != "hard":
            raise NotImplementedError(
                "split/jackknife counts support mode='hard' only"
            )
        if sharding_mesh is not None:
            raise NotImplementedError(
                "split/jackknife counts do not support sharding_mesh yet"
            )
        if splits_query is None or splits_source is None:
            raise RadiusConfigError(
                "n_splits > 0 requires splits_query and splits_source"
            )
        splits_q = jnp.asarray(splits_query)
        splits_s = jnp.asarray(splits_source)
        _validate_split_labels_eager(splits_q, nq, int(n_splits), "splits_query")
        _validate_split_labels_eager(splits_s, ns, int(n_splits), "splits_source")
        splits_q = splits_q.astype(jnp.int32)
        splits_s = splits_s.astype(jnp.int32)
    else:
        if splits_query is not None or splits_source is not None:
            raise RadiusConfigError(
                "splits_query/splits_source require n_splits > 0"
            )
        splits_q = jnp.zeros((0,), dtype=jnp.int32)
        splits_s = jnp.zeros((0,), dtype=jnp.int32)

    # Self-query: a single weight array plays both roles.  When only one of the
    # two weight arguments is supplied the trailing weight gradient has to be
    # folded into it, because the other cotangent is None externally.
    # Self-query: the pair weight is a_ij = wq_i * ws_j (PLAN.md 6.5), so a
    # missing weight array contributes ones -- it must NOT be replaced by the
    # other array (that would silently square the weights and change the
    # value).  The fold flags below only decide which weight cotangent is
    # returned; the unused one is dropped in the backward pass.
    fold_ws_into_wq = self_query and has_wq and not has_ws
    fold_wq_into_ws = self_query and has_ws and not has_wq

    if mode == "hard":
        if bin_edges is None:
            raise RadiusConfigError("mode='hard' requires bin_edges")
        if bin_centers is not None:
            raise RadiusConfigError(
                "pass bin_edges for mode='hard', not bin_centers"
            )
        centers = jnp.asarray(bin_edges, dtype=q.dtype)
    elif mode == "gaussian":
        # Gaussian mode is width-scaled (pyfcfc/cucount semantics): it needs the
        # edges, because sigma_b = soft_alpha * (e_{b+1} - e_b) is derived from
        # them.  `bin_centers` would lose the widths, so it is refused.
        if bin_edges is None:
            raise RadiusConfigError("mode='gaussian' requires bin_edges")
        if bin_centers is not None:
            raise RadiusConfigError(
                "pass bin_edges for mode='gaussian', not bin_centers"
            )
        centers = jnp.asarray(bin_edges, dtype=q.dtype)
    else:
        if bin_edges is not None:
            raise RadiusConfigError(
                "bin_edges is only valid with mode='hard' or mode='gaussian'"
            )
        centers = (
            None
            if bin_centers is None
            else jnp.asarray(bin_centers, dtype=q.dtype)
        )
    # Nondifferentiable, and must stay a *concrete* array: a jnp array built
    # inside a traced call becomes a tracer, which custom_vjp rejects in a
    # nondiff_argnums position.  `bin_edges2` is validated to be concrete.
    centers2 = (
        None if bin_edges2 is None
        else _float_array_eager(bin_edges2).astype(np.dtype(q.dtype))
    )
    if sharding_mesh is not None and sharding_mesh.axis_names:
        return _sharded_hist_core(
            q, s, wq, ws, centers,
            self_query=self_query, pair_convention=pair_convention,
            temperature=float(temperature), soft_alpha=float(soft_alpha),
            boxsize=boxsize,
            r_max=None if r_max is None else float(r_max),
            leaf_size=int(leaf_size), mode=mode,
            max_work_items=int(max_work_items), has_wq=has_wq, has_ws=has_ws,
            mesh=sharding_mesh, exchange=exchange,
            ells=ells_t or (0,), los=LOS_CODES[los], centers2=centers2,
            soft_axes=int(soft_axes), theta_soft=int(theta_soft),
            s_mu=int(s_mu), k_axis=int(k_axis), sattrs=int(sattrs),
            sel_s_min=float(sel_s_min),
            sel_s_max=float(sel_s_max), sel_cos_lo=float(sel_cos_lo),
            sel_cos_hi=float(sel_cos_hi),
        )
    return _hist_core(
        q,
        s,
        wq,
        ws,
        centers,
        self_query,
        pair_convention,
        float(temperature),
        float(soft_alpha),
        boxsize,
        None if r_max is None else float(r_max),
        int(leaf_size),
        mode,
        int(max_work_items),
        has_wq,
        has_ws,
        fold_ws_into_wq,
        fold_wq_into_ws,
        (None, None),
        False,
        ells_t or (0,),
        LOS_CODES[los],
        centers2,
        int(soft_axes),
        int(theta_soft),
        int(s_mu),
        int(k_axis),
        int(sattrs),
        float(sel_s_min),
        float(sel_s_max),
        float(sel_cos_lo),
        float(sel_cos_hi),
        int(n_splits),
        splits_q,
        splits_s,
    )


def radius_softmax_histogram(
    pos_query,
    pos_source=None,
    bin_centers=None,
    *,
    bin_edges=None,
    bin_edges2=None,
    temperature: float = 0.05,
    soft_alpha: float = 0.5,
    boxsize: float | tuple[float, float, float] | None = None,
    r_max: Optional[float] = None,
    weights_query=None,
    weights_source=None,
    self_query: Optional[bool] = None,
    pair_convention: str = "unique",
    leaf_size: int = 32,
    deterministic: bool = False,
    mode: str = "softmax",
    max_work_items: int = 1 << 22,
    sharding_mesh=None,
    exchange: bool = False,
    periodic: bool = True,
    ells=None,
    los: str = "z",
    soft_pad: float = 0.0,
    binning: str = "s",
    soft_axes: str = "both",
    selection_s=None,
    selection_theta=None,
    n_splits: int = 0,
    splits_query=None,
    splits_source=None,
):
    """Differentiable soft histogram of periodic two-point distances.

    Parameters follow PLAN.md 7.2.  ``bin_centers`` defaults to 32 bins spanning
    ``(0, r_max)``.  ``mode="hard"`` instead requires ``bin_edges`` and counts
    each accepted pair in the half-open bin ``[edge_k, edge_{k+1})``: its
    coordinate derivative is zero (the bin assignment is piecewise constant in
    ``r``) while the weight derivative is the exact count derivative
    ``dL/dwq_i = pair_scale * sum_j w_s_j g_[k(r_ij)]``.

    ``mode="gaussian"`` also requires ``bin_edges`` and implements the
    width-scaled quadrature Gaussian shared with pyfcfc/cucount:
    ``sigma_b = soft_alpha * (edge_{b+1} - edge_b)`` (default
    ``soft_alpha=0.5``, half a bin), centres at the bin midpoints and
    ``W_b = A_b exp(-(r-c_b)^2/(2 sigma_b^2))`` with
    ``A_b = ds_b/(sqrt(2 pi) sigma_b)``.  It is truncated to
    ``[edge_0, edge_{-1})``, so pairs below the first edge contribute nothing.
    ``soft_pad=z`` (``mode="gaussian"`` only) extends the counting range by
    ``z`` kernel widths beyond each edge with buffer bins, following cucount's
    ``soft_pad``: the outermost real bins then receive the kernel tails of pairs
    just outside the requested range, and the buffer bins are trimmed from the
    result.  ``soft_pad=0`` (the default here) keeps the exact requested range;
    ``jzradius.types`` defaults to cucount's ``2.0`` instead.
    ``temperature`` is unused in this mode.  ``mode="softmax"`` keeps the
    categorical softmax over ``bin_centers`` with kernel width
    ``temperature``.

    ``ells`` requests anisotropic multipoles in any mode: for ``hard``,
    ``H[b, l] = sum a_ij (2l+1) P_l(mu)`` over the pairs in bin ``b``; for the
    soft modes the same projection uses the renormalised mu quadrature profile
    (``M_0 == 1``), so ``ells=0`` remains the isotropic soft count.  Orders
    must be strictly increasing and at most 8; ``mu`` is defined by ``los``,
    one of ``"x"``, ``"y"``, ``"z"`` (global axes), ``"midpoint"``,
    ``"firstpoint"`` or ``"endpoint"`` (local, following cucount: the stored
    positions are normalised to unit vectors even in a periodic box, while the
    wrap applies to the separation).  The result has shape
    ``(n_bins, len(ells))``, squeezed to ``(n_bins,)`` for a single order.  The
    default ``ells=None`` is exactly the isotropic count.  ``periodic=False``
    disables the minimum-image wrap; ``boxsize`` may then be omitted.

    ``self_query`` defaults to ``pos_source is None``; with ``self_query=True``
    and ``pair_convention="unique"`` each unordered pair is counted once
    (orientation fixed in input-index space, PLAN.md D006/D010).

    ``binning="theta"`` (``mode="hard"`` only) changes the binned axis to the
    angular separation between sky directions: ``pos_query``/``pos_source``
    must then be unit vectors and ``bin_edges`` are theta edges *in degrees*.
    The pair search uses the chord ``r = 2 sin(theta/2)``, which is monotone on
    ``[0, 180]``, so the theta bins are exactly the corresponding chord bins and
    the counts (and their weight gradients) are the hard-s counts relabelled.
    ``boxsize``/``periodic``/``ells``/``los`` do not apply.  Soft theta binning
    is a separate kernel (M7) and raises.

    ``binning="s_mu"`` (``mode="hard"`` only) adds a signed ``mu`` second axis
    to the separation: ``bin_edges`` are the ``s`` edges and ``bin_edges2`` the
    ``mu`` edges in ``[-1, 1]``; the result has shape ``(n_s, n_mu)`` with
    ``slot = i_s * n_mu + i_mu`` and ``r_max = bin_edges[-1]``.  For a
    self-correlation an unordered pair stores half in each orientation's
    ``mu`` bin, exactly like ``rp_pi``'s ``pi`` split.  Supplying ``ells``
    adds the hard pole axis and returns ``(n_s, n_mu, len(ells))`` (squeezed
    to ``(n_s, n_mu)`` for one order), with each pair contributing
    ``(2l+1) P_l(mu)``; only weight gradients are non-zero.

    ``selection_s=(min, max)`` and ``selection_theta=(min, max)`` (degrees)
    restrict which pairs are counted, before any binning and in every mode:
    ``s`` is the wrapped pair separation and ``theta`` the opening angle
    between the two *stored* positions (not wrapped).  Both bounds are
    inclusive; ``min <= 0`` disables the lower angular cut.  Pairs outside a
    selection contribute nothing to the histogram or its gradients.

    ``binning="rp_pi"`` (``mode="hard"`` only) bins by the Cartesian
    projections of the separation: ``bin_edges`` are the non-negative
    ``s_perp`` edges and ``bin_edges2`` the (signed) ``pi`` edges.  ``pi`` is
    measured along ``los`` and keeps cucount's sign; ``r_max`` is derived as
    ``hypot(s_perp_max, max|pi|)``.  The result has shape
    ``(n_bins, n_bins2)`` with ``slot = i1 * n_bins2 + i2``.  The bin
    assignment is piecewise constant, so only the weight gradients are
    non-zero.  For a self-correlation an unordered pair whose two orientations
    fall in different ``pi`` bins is stored as half in each, so the usual
    autocorrelation doubling reproduces cucount's ordered counts.

    Positions, weights and bin centres may be float32 or float64, all in the
    same dtype, and the histogram comes back in that dtype.  jzradius does
    **not** require ``jax_enable_x64``: the kernels stage positions and the
    pair arithmetic in double precision, so a float32 script computes the same
    pair set and only stores the result in float32.

    On a GPU backend the whole call is a device program: tree construction,
    plane traversal and pair counting, forward and backward.  It is therefore
    ``jax.jit``-able, and ``jax.grad``/``value_and_grad`` use the analytic
    kernel VJP.  Tracing requires an explicit ``r_max`` and a conservative
    ``max_work_items``: inside a trace a violation (overflow, or hard edges
    beyond ``r_max``) turns the histogram into ``NaN`` rather than raising,
    while eager calls raise :class:`~jzradius.errors.WorkQueueOverflow` /
    :class:`~jzradius.errors.JzRadiusError`.  ``leaf_size`` sizes both the
    jztree leaves and the CUDA shared-memory staging buffer.  The CPU backend
    uses the host mirror and stays eager-only (docs/limitations.md).

    ``sharding_mesh`` distributes the *query* catalogue over the devices of a
    mesh (``jzradius.create_sharding_mesh()``) and replicates the source,
    summing the per-device histograms.  Phase 1 of ``docs/multidevice-plan.md``
    covers cross correlations only: a sharded self-correlation is refused, and
    so are ``exchange=True`` (multi-node) and the CPU backend.  With a mesh the
    call is traced, so ``r_max`` must be explicit, and ``max_work_items`` and
    the derived frontier ceiling describe **one device**.
    """
    if binning not in ("s", "theta", "rp_pi", "s_mu", "s_k"):
        raise RadiusConfigError(f"unknown binning {binning!r}")
    sattrs_code = 0
    sel_s_min = sel_s_max = 0.0
    sel_cos_lo, sel_cos_hi = -1.0, 1.0
    if selection_s is not None:
        try:
            lo, hi = (float(v) for v in selection_s)
        except (TypeError, ValueError) as exc:
            raise RadiusConfigError(
                f"selection_s must be (min, max), got {selection_s!r}"
            ) from exc
        if not (np.isfinite(lo) and np.isfinite(hi) and 0.0 <= lo <= hi):
            raise RadiusConfigError(
                f"selection_s must satisfy 0 <= min <= max, got {selection_s!r}"
            )
        sattrs_code |= 1
        sel_s_min, sel_s_max = lo, hi
    if selection_theta is not None:
        try:
            lo, hi = (float(v) for v in selection_theta)
        except (TypeError, ValueError) as exc:
            raise RadiusConfigError(
                f"selection_theta must be (min, max) in degrees, got "
                f"{selection_theta!r}"
            ) from exc
        if not (np.isfinite(lo) and np.isfinite(hi)
                and 0.0 <= lo <= hi <= 180.0):
            raise RadiusConfigError(
                "selection_theta must satisfy 0 <= min <= max <= 180 degrees, "
                f"got {selection_theta!r}"
            )
        sattrs_code |= 2
        sel_cos_lo = float(np.cos(np.radians(hi)))
        sel_cos_hi = 2.0 if lo <= 0.0 else float(np.cos(np.radians(lo)))
    # The theta path derives its own angular axis below; only `rp_pi`/`s_mu`/
    # `s_k` take a user-supplied second axis array.
    user_edges2 = bin_edges2
    soft_axes_code = 1
    theta_soft = 0
    if binning == "rp_pi":
        if mode not in ("hard", "gaussian", "softmax"):
            raise RadiusConfigError(f"unknown mode {mode!r}")
        if ells is not None:
            raise NotImplementedError(
                "binning='rp_pi' is isotropic; multipoles need binning='s'"
            )
        if bin_edges2 is None:
            raise RadiusConfigError(
                "binning='rp_pi' requires bin_edges2 (pi edges)"
            )
        if mode == "softmax":
            if bin_centers is None or bin_edges is not None:
                raise RadiusConfigError(
                    "binning='rp_pi' with mode='softmax' takes bin_centers (rp "
                    "midpoints), not bin_edges"
                )
        elif bin_edges is None:
            raise RadiusConfigError(
                "binning='rp_pi' requires bin_edges (rp edges)"
            )
        if _is_tracer(bin_edges) or _is_tracer(bin_centers) or _is_tracer(
                bin_edges2):
            raise RadiusConfigError(
                "binning='rp_pi' needs concrete edges/centres for the r_max bound"
            )
        rp_e = _float_array_eager(
            bin_centers if mode == "softmax" else bin_edges)
        pi_e = _float_array_eager(bin_edges2)
        for name, e in (("rp", rp_e), ("pi", pi_e)):
            if (e.ndim != 1 or e.size < 2 or not np.all(np.isfinite(e))
                    or np.any(np.diff(e) <= 0)):
                raise RadiusConfigError(
                    f"{name} edges must be a finite, strictly increasing 1-D array"
                )
        if rp_e[0] < 0.0:
            raise RadiusConfigError("rp edges must be non-negative")
        if mode == "softmax":
            # The centres stop half a bin inside the estimator's support.
            drp = 0.5 * float(np.max(np.diff(rp_e)))
            dpi = 0.5 * float(np.max(np.diff(pi_e)))
            r_max = float(np.hypot(rp_e[-1] + drp,
                                   max(abs(pi_e[0]), abs(pi_e[-1])) + dpi))
        else:
            r_max = float(np.hypot(rp_e[-1], max(abs(pi_e[0]), abs(pi_e[-1]))))
        if soft_pad:
            raise NotImplementedError("soft_pad does not apply to rp/pi binning")
        # Which axes are soft: rp, pi or both (ignored in hard mode).
        axes_code = {"rp": 1, "pi": 2, "both": 3}
        if soft_axes not in axes_code:
            raise RadiusConfigError(
                "soft_axes must be 'rp', 'pi' or 'both' for binning='rp_pi', "
                f"got {soft_axes!r}"
            )
        rp_pi_axes = axes_code[soft_axes]
        n_axis = (lambda e: e.size) if mode == "softmax" else (
            lambda e: e.size - 1)
        if n_axis(rp_e) > _SOFT_AXIS_MAX_BINS or (
                n_axis(pi_e) > _SOFT_AXIS_MAX_BINS):
            raise RadiusConfigError(
                f"soft rp/pi supports at most {_SOFT_AXIS_MAX_BINS} bins per axis"
            )
        if mode == "softmax" and soft_axes != "both":
            # Softmax needs the axis centres as its geometry, so an axis that
            # is *not* soft would have no edges to assign hard bins with.
            raise NotImplementedError(
                "mode='softmax' needs soft_axes='both' for binning='rp_pi'; "
                "use mode='gaussian' for a hard axis next to a soft one"
            )
        if mode == "softmax":
            # Softmax takes centres on both axes, exactly like the s axis;
            # gaussian/hard keep the edges (the kernel derives widths from
            # them).  These stay host arrays: `_impl` casts to the particle
            # dtype once, and a jnp array built inside a trace would reach the
            # custom_vjp as a tracer.
            bin_centers = rp_e
            bin_edges = None
            bin_edges2 = pi_e
        else:
            bin_edges = rp_e
            bin_edges2 = pi_e
        soft_axes_code = rp_pi_axes if mode != "hard" else 1
        theta_soft = 0
    if binning == "theta":
        if user_edges2 is not None:
            raise RadiusConfigError(
                "bin_edges2 is only valid with binning='rp_pi'"
            )
        if mode not in ("hard", "gaussian", "softmax"):
            raise RadiusConfigError(f"unknown mode {mode!r}")
        if ells is not None:
            raise NotImplementedError(
                "binning='theta' is isotropic; multipoles need binning='s'"
            )
        if bin_edges is None:
            raise RadiusConfigError("binning='theta' requires bin_edges in degrees")
        if _is_tracer(bin_edges):
            raise RadiusConfigError(
                "binning='theta' needs concrete bin_edges (degrees to chord map)"
            )
        if boxsize is not None:
            raise RadiusConfigError(
                "binning='theta' takes unit-vector positions; boxsize does not apply"
            )
        theta_edges = _float_array_eager(bin_edges)
        if (theta_edges.ndim != 1 or theta_edges.size < 2
                or not np.all(np.isfinite(theta_edges))
                or np.any(np.diff(theta_edges) <= 0)):
            raise RadiusConfigError(
                "theta edges must be a finite, strictly increasing 1-D array"
            )
        if theta_edges[0] < 0.0 or theta_edges[-1] > 180.0:
            raise RadiusConfigError("theta edges must lie in [0, 180] degrees")
        if not _is_tracer(pos_query):
            _check_theta_positions_eager(pos_query, "pos_query")
            if pos_source is not None:
                _check_theta_positions_eager(pos_source, "pos_source")
        if theta_edges.size - 1 > _SOFT_AXIS_MAX_BINS:
            raise RadiusConfigError(
                f"soft theta supports at most {_SOFT_AXIS_MAX_BINS} bins"
            )
        if soft_pad:
            # Padding is a 1-D continuation of the separation grid; the angular
            # axis has its own window and a fixed [0, 180] domain.
            raise NotImplementedError(
                "soft_pad does not apply to binning='theta'"
            )
        # theta -> chord: r = 2 sin(theta/2), monotone on [0, pi].
        theta_rad = np.radians(theta_edges)
        chord = 2.0 * np.sin(0.5 * theta_rad)
        r_max = float(chord[-1])
        boxsize = None
        periodic = False
        soft_pad = 0.0
        soft_axes_code = 1
        theta_soft = 0 if mode == "hard" else 1
        if mode == "softmax":
            # Softmax needs centres on the *angular* axis (radians, the
            # kernel's unit) while the traversal still uses chord centres.
            theta_mid = 0.5 * (theta_rad[:-1] + theta_rad[1:])
            bin_centers = 2.0 * np.sin(0.5 * theta_mid)
            bin_edges = None
            bin_edges2 = theta_mid
        else:
            bin_edges = chord
            bin_edges2 = theta_rad if mode == "gaussian" else None

    if binning == "s_mu":
        if user_edges2 is None:
            raise RadiusConfigError(
                "binning='s_mu' requires bin_edges2 (signed mu edges)"
            )
        if mode != "hard":
            raise NotImplementedError(
                "binning='s_mu' supports mode='hard' only; the soft kernel is "
                "one-dimensional in the separation"
            )
        if bin_edges is None:
            raise RadiusConfigError("binning='s_mu' requires bin_edges (s edges)")
        if _is_tracer(bin_edges) or _is_tracer(bin_edges2):
            raise RadiusConfigError(
                "binning='s_mu' needs concrete edges for the r_max bound"
            )
        s_e = _float_array_eager(bin_edges)
        mu_e = _float_array_eager(bin_edges2)
        for name, e in (("s", s_e), ("mu", mu_e)):
            if (e.ndim != 1 or e.size < 2 or not np.all(np.isfinite(e))
                    or np.any(np.diff(e) <= 0)):
                raise RadiusConfigError(
                    f"{name} edges must be a finite, strictly increasing 1-D "
                    "array"
                )
        if s_e[0] < 0.0:
            raise RadiusConfigError("s edges must be non-negative")
        if mu_e[0] < -1.0 or mu_e[-1] > 1.0:
            raise RadiusConfigError("mu edges must lie in [-1, 1]")
        bin_edges = s_e
        bin_edges2 = mu_e
        r_max = float(s_e[-1])
        if soft_pad:
            raise NotImplementedError("soft_pad does not apply to s/mu binning")
        soft_axes_code = 1
        theta_soft = 0

    if binning == "s_k":
        if user_edges2 is None:
            raise RadiusConfigError(
                "binning='s_k' requires bin_edges2 (k values)"
            )
        if mode != "hard":
            raise NotImplementedError("binning='s_k' supports mode='hard' only")
        if bin_edges is None:
            raise RadiusConfigError("binning='s_k' requires bin_edges (s edges)")
        if _is_tracer(bin_edges) or _is_tracer(bin_edges2):
            raise RadiusConfigError(
                "binning='s_k' needs concrete edges for the r_max bound"
            )
        s_e = _float_array_eager(bin_edges)
        k_v = _float_array_eager(bin_edges2)
        if (s_e.ndim != 1 or s_e.size < 2 or not np.all(np.isfinite(s_e))
                or np.any(np.diff(s_e) <= 0)):
            raise RadiusConfigError(
                "s edges must be a finite, strictly increasing 1-D array"
            )
        if (k_v.ndim != 1 or k_v.size < 1 or not np.all(np.isfinite(k_v))
                or np.any(np.diff(k_v) <= 0)):
            raise RadiusConfigError(
                "k values must be a finite, strictly increasing 1-D array"
            )
        if s_e[0] < 0.0:
            raise RadiusConfigError("s edges must be non-negative")
        if k_v[0] < 0.0:
            raise RadiusConfigError("k values must be non-negative")
        bin_edges = s_e
        bin_edges2 = k_v
        r_max = float(s_e[-1])
        if soft_pad:
            raise NotImplementedError("soft_pad does not apply to s/k binning")
        soft_axes_code = 1
        theta_soft = 0

    pad = float(soft_pad)
    n_low = 0
    n_bins_requested = None
    if pad < 0.0 or not np.isfinite(pad):
        raise RadiusConfigError(f"soft_pad must be finite and >= 0, got {soft_pad!r}")
    if pad > 0.0:
        if mode != "gaussian":
            raise NotImplementedError(
                "soft_pad is implemented for mode='gaussian' only"
            )
        if bin_edges is None:
            raise RadiusConfigError("soft_pad requires bin_edges")
        if _is_tracer(bin_edges):
            raise RadiusConfigError(
                "soft_pad needs concrete bin_edges (it extends the grid on the "
                "host); keep the edge array out of the traced computation"
            )
        edges_np = _float_array_eager(bin_edges)
        if r_max is not None and not np.isclose(
            float(r_max), edges_np[-1], rtol=1e-9, atol=0.0
        ):
            raise RadiusConfigError(
                "soft_pad extends r_max to the padded top edge; pass r_max=None "
                "or r_max=bin_edges[-1]"
            )
        extended, n_low = _soft_continuation_edges_eager(
            edges_np, pad, float(soft_alpha), boxsize
        )
        if extended.size > edges_np.size:
            n_bins_requested = edges_np.size - 1
            bin_edges = extended
            r_max = float(extended[-1])
        else:
            n_low = 0

    if binning not in ("rp_pi", "theta", "s_mu", "s_k") and user_edges2 is not None:
        raise RadiusConfigError(
            "bin_edges2 is only valid with binning='rp_pi', 's_mu' or 's_k'"
        )
    result = _radius_softmax_histogram_impl(
        pos_query,
        pos_source,
        bin_centers,
        bin_edges=bin_edges,
        bin_edges2=bin_edges2,
        temperature=temperature,
        soft_alpha=soft_alpha,
        boxsize=boxsize,
        r_max=r_max,
        weights_query=weights_query,
        weights_source=weights_source,
        self_query=self_query,
        pair_convention=pair_convention,
        leaf_size=leaf_size,
        deterministic=deterministic,
        mode=mode,
        max_work_items=max_work_items,
        sharding_mesh=sharding_mesh,
        exchange=exchange,
        periodic=periodic,
        ells=ells,
        los=los,
        binning=binning,
        soft_axes=soft_axes_code,
        theta_soft=theta_soft,
        sattrs=sattrs_code,
        sel_s_min=sel_s_min,
        sel_s_max=sel_s_max,
        sel_cos_lo=sel_cos_lo,
        sel_cos_hi=sel_cos_hi,
        n_splits=n_splits,
        splits_query=splits_query,
        splits_source=splits_source,
    )
    if n_bins_requested is not None:
        result = result[n_low:n_low + n_bins_requested]
    return result


@partial(
    jax.custom_vjp,
    nondiff_argnums=tuple(range(5, 33)),
)
def _hist_core(
    pos_q,
    pos_s,
    wq,
    ws,
    centers,
    self_query,
    pair_convention,
    temperature,
    soft_alpha,
    boxsize,
    r_max,
    leaf_size,
    mode,
    max_work_items,
    has_wq,
    has_ws,
    fold_ws_into_wq,
    fold_wq_into_ws,
    plane_num_totals=(None, None),
    unique_cross=False,
    ells=(0,),
    los=6,
    edges2=None,
    soft_axes=1,
    theta_soft=0,
    s_mu=0,
    k_axis=0,
    sattrs=0,
    sel_s_min=0.0,
    sel_s_max=0.0,
    sel_cos_lo=-1.0,
    sel_cos_hi=1.0,
    n_splits=0,
    splits_q=None,
    splits_s=None,
):
    return _hist_core_fwd(
        pos_q, pos_s, wq, ws, centers, self_query, pair_convention, temperature,
        soft_alpha, boxsize, r_max, leaf_size, mode, max_work_items, has_wq,
        has_ws, fold_ws_into_wq, fold_wq_into_ws, plane_num_totals,
        unique_cross, ells, los, edges2, soft_axes, theta_soft, s_mu, k_axis,
        sattrs, sel_s_min, sel_s_max, sel_cos_lo, sel_cos_hi, n_splits,
        splits_q, splits_s,
    )[0]


def _hist_core_fwd(
    pos_q,
    pos_s,
    wq,
    ws,
    centers,
    self_query,
    pair_convention,
    temperature,
    soft_alpha,
    boxsize,
    r_max,
    leaf_size,
    mode,
    max_work_items,
    has_wq,
    has_ws,
    fold_ws_into_wq,
    fold_wq_into_ws,
    plane_num_totals=(None, None),
    unique_cross=False,
    ells=(0,),
    los=6,
    edges2=None,
    soft_axes=1,
    theta_soft=0,
    s_mu=0,
    k_axis=0,
    sattrs=0,
    sel_s_min=0.0,
    sel_s_max=0.0,
    sel_cos_lo=-1.0,
    sel_cos_hi=1.0,
    n_splits=0,
    splits_q=None,
    splits_s=None,
):
    traced = _is_tracer(pos_q) or _is_tracer(pos_s)
    centers_j, r_max, config_ok = _resolve_centers_and_rmax(
        pos_q, centers, r_max, temperature, boxsize, mode
    )
    dtype_name = pos_q.dtype.name

    # Effective leaf size.  jztree returns a *zero-leaf* hierarchy when the
    # catalogue is no larger than max_leaf_size (measured on device: N=20,
    # leaf_size=32 gives ispl_n2n = [0, 0] and n_top = 0), which the traversal
    # can only reject.  Clamping to at most N//2 guarantees at least two leaves
    # and keeps the shared-memory staging bound (max_leaf_size) consistent with
    # the tree that was actually built.
    n_min = (int(pos_q.shape[0]) if self_query
             else min(int(pos_q.shape[0]), int(pos_s.shape[0])))
    leaf_eff = max(1, min(int(leaf_size), n_min // 2))

    cfg = RadiusHistogramConfig(
        boxsize=boxsize,
        r_max=float(r_max),
        temperature=float(temperature),
        soft_alpha=float(soft_alpha),
        mode=mode,
        self_query=bool(self_query),
        pair_convention=pair_convention,
        leaf_size=leaf_eff,
        dtype=dtype_name,
        deterministic=False,
        max_work_items=int(max_work_items),
        periodic=(boxsize[0] > 0.0 or boxsize[1] > 0.0 or boxsize[2] > 0.0),
        ells=tuple(ells),
        los=LOS_BY_CODE[los],
    )
    validate_config(cfg)

    # Only `unique` enumerates unordered pairs once; `directed_half` walks all
    # ordered i != j pairs and halves the contribution (PLAN.md 6.5).
    triangular = pair_convention == "unique"
    eps = 1e-30 if dtype_name == "float32" else 1e-60
    r_safe_val = _r_safe(boxsize, dtype_name)
    pair_scale = 0.5 if pair_convention == "directed_half" else 1.0

    n_splits = int(n_splits)
    n_blocks = 3 * n_splits if n_splits > 0 else 1
    n_bins = int(centers_j.shape[0]) - (1 if mode in ("hard", "gaussian") else 0)
    n_ells = len(ells)
    ell_max = int(max(ells))
    s_mu_b = bool(s_mu)
    k_axis_b = bool(k_axis)
    rp_pi = (edges2 is not None and not theta_soft and not s_mu_b
             and not k_axis_b)
    two_axis = rp_pi or s_mu_b or k_axis_b
    if two_axis:
        edges2 = jnp.asarray(edges2, dtype=pos_q.dtype)
        # Edges for hard/gaussian, centres for softmax (see `_impl`).  The k
        # axis carries explicit wavenumber values, so its length is n_bins2.
        if k_axis_b:
            n_bins2 = int(edges2.shape[0])
        else:
            n_bins2 = int(edges2.shape[0]) - (
                0 if mode == "softmax" and rp_pi else 1)
    else:
        n_bins2 = 0

    # Production path on the GPU: one device op walks the packed planes and
    # returns the interaction list (Rev 4 G1/G2/G3).  There is no Python level
    # loop here and no device data touches the host: the walk, its scan
    # compaction and the box pass all run in kernels.
    planes_q = None
    planes_s = None
    failure = None
    ntot_q, ntot_s = plane_num_totals
    if jax.default_backend() == "gpu":
        planes_q, failure = _try_planes(pos_q, leaf_size=leaf_eff,
                                        side="query", num_total=ntot_q)
        if planes_q is not None and not self_query:
            planes_s, source_failure = _try_planes(
                pos_s, leaf_size=leaf_eff, side="source", num_total=ntot_s)
            failure = failure or source_failure

    status = None
    fused_meta = None
    hist_fused = None
    if planes_q is not None and (self_query or planes_s is not None):
        posz_q, idz_q, th_q = planes_q
        # The packed node buffer is a static upper bound on the live node
        # count.  Using its shape avoids a device-to-host read of `ispl`
        # before the traversal; `max_work_items` still bounds the allocation.
        # jztree may over-allocate this buffer, so the bound is conservative.
        n_nodes_q = int(th_q.ispl_n2n.data.shape[0])
        n_nodes_s = (n_nodes_q if self_query
                     else int(planes_s[2].ispl_n2n.data.shape[0]))
        n_nodes_bound = n_nodes_q + (0 if self_query else n_nodes_s)
        max_side = max(boxsize)
        prune_tol = (
            8.0 * np.finfo(np.float64).eps * max_side if max_side > 0.0 else 0.0
        )

        def _caps():
            # Static estimates only (Rev 4 A2): derived from packed-buffer
            # shapes, never from device data.  Two resources are sized: the
            # interaction list and the frontier.  For a cross walk the frontier
            # holds pairs from *two* trees, so its natural scale is the product
            # of the node counts -- a multiple of max(q, s) cannot represent it
            # (measured: N=1e4, r_max=0.3L needed ~2.3e5 pairs against a 64x
            # bound of 8e4, which aborted the walk before any leaf was emitted).
            if self_query:
                work = min(max(1024, 16 * n_nodes_bound), int(max_work_items))
                front = min(1 << 22, max(4096, 64 * n_nodes_bound))
            else:
                product = n_nodes_q * n_nodes_s
                work = min(max(1024, product), int(max_work_items))
                front = min(1 << 22, max(4096, product))
            # A traced call cannot grow and retry, so the static node-count
            # hint must not silently cap an explicitly larger request: dense
            # radii need more work rows than 16 * n_nodes.  A cap in the dense
            # regime (>= 1 << 27) is read as the caller's requested capacity;
            # ordinary caps keep the static estimate, so small problems do not
            # allocate the cap.
            if traced and int(max_work_items) >= (1 << 27):
                work = int(max_work_items)
                # The frontier is a *separate* resource from the interaction
                # list: a dense walk holds more simultaneous node pairs than it
                # ever emits leaf rows.  The traversal handler allows up to
                # kFrontierMax (1 << 26), so the same dense request raises the
                # Python ceiling to match -- otherwise the walk aborts before it
                # reaches the leaves (measured: leaf 128 at s_max = 149 Mpc/h
                # needed ~14M frontier pairs and returned NaN under the 1 << 22
                # default; leaf 64 on the same request needs more than 1 << 24).
                front = min(1 << 26, max(front, 64 * n_nodes_bound))
            return work, front

        if _FUSED_TRAVERSAL:
            # M11.2: one fused op expands the frontier and immediately counts
            # leaf rectangles from a shared-memory queue; no work list exists.
            if self_query:
                perm_q = idz_q
                perm_s = idz_q
                q_sorted = posz_q
                s_sorted = posz_q
                qp = (th_q.ispl_n2n.data, th_q.ispl_n2n.ispl,
                      th_q.ispl_n2l.data, th_q.ispl_n2l.ispl)
                sp = qp
            else:
                posz_s, idz_s, th_s = planes_s
                perm_q = idz_q
                perm_s = idz_s
                q_sorted = posz_q
                s_sorted = posz_s
                qp = (th_q.ispl_n2n.data, th_q.ispl_n2n.ispl,
                      th_q.ispl_n2l.data, th_q.ispl_n2l.ispl)
                sp = (th_s.ispl_n2n.data, th_s.ispl_n2n.ispl,
                      th_s.ispl_n2l.data, th_s.ispl_n2l.ispl)
            wq_sorted = jnp.take(wq, perm_q, axis=0)
            ws_sorted = jnp.take(ws, perm_s, axis=0)
            if n_splits > 0:
                f_q_splits = jnp.take(
                    jnp.asarray(splits_q, dtype=jnp.int32), perm_q, axis=0
                )
                f_s_splits = jnp.take(
                    jnp.asarray(splits_s, dtype=jnp.int32), perm_s, axis=0
                )
            else:
                f_q_splits = jnp.zeros((0,), dtype=jnp.int32)
                f_s_splits = jnp.zeros((0,), dtype=jnp.int32)
            ells_arr = jnp.asarray(ells, dtype=jnp.int32)
            params_f = ffi.build_params(
                n_q=int(pos_q.shape[0]),
                n_s=int(pos_s.shape[0]),
                n_bins=n_bins,
                n_work=0,
                self_query=bool(self_query),
                triangular=triangular,
                mode=mode,
                r_max=float(r_max),
                boxsize=boxsize,
                temperature=float(temperature),
                soft_alpha=float(soft_alpha),
                eps=eps,
                r_safe=r_safe_val,
                pair_scale=pair_scale,
                max_leaf_size=leaf_eff,
                unique_cross=bool(unique_cross),
                n_splits=n_splits,
                n_ells=n_ells,
                ell_max=ell_max,
                los=int(los),
                n_bins2=n_bins2,
                rp_pi=int(rp_pi),
                soft_axes=int(soft_axes),
                soft_theta=int(theta_soft),
                s_mu=int(s_mu_b),
                k_axis=int(k_axis_b),
                sattrs=int(sattrs),
                sel_s_min=float(sel_s_min),
                sel_s_max=float(sel_s_max),
                sel_cos_lo=float(sel_cos_lo),
                sel_cos_hi=float(sel_cos_hi),
            )

            def run_fused(fcap):
                return ffi.fused_forward(
                    qp[0], qp[1], qp[2], qp[3], q_sorted,
                    sp[0], sp[1], sp[2], sp[3], s_sorted,
                    centers_j, wq_sorted, ws_sorted, perm_q, params_f,
                    orig_s=perm_s, splits_q=f_q_splits, splits_s=f_s_splits,
                    ells=ells_arr, edges2=edges2, frontier_cap=int(fcap),
                    prune_tol=float(prune_tol),
                    max_work_items=int(max_work_items),
                )

            if traced:
                fcap_used = int(_caps()[1])
                hist_fused, status = run_fused(fcap_used)
            else:
                hist_fused, status, fcap_used = _traverse_fused_eager(
                    run_fused, int(_caps()[1]), int(max_work_items)
                )
            params = params_f
            n_work = 0
            work_j = jnp.zeros((0, 2), dtype=jnp.int32)
            fused_meta = (
                qp[0], qp[1], qp[2], qp[3],
                sp[0], sp[1], sp[2], sp[3],
                int(fcap_used), float(prune_tol), 1,
            )
        else:
            pad_tail = bool(traced)
            if self_query:
                def run(cap, fcap):
                    return ffi.traverse(
                        th_q.ispl_n2n.data,
                        th_q.ispl_n2n.ispl,
                        th_q.ispl_n2l.data,
                        th_q.ispl_n2l.ispl,
                        posz_q,
                        work_cap=cap,
                        frontier_cap=fcap,
                        self_query=True,
                        unique_pairs=triangular,
                        r_max=float(r_max),
                        prune_tol=prune_tol,
                        boxsize=boxsize,
                        pad_tail=pad_tail,
                    )
                perm_q = idz_q
                perm_s = idz_q
                q_sorted = posz_q
                s_sorted = posz_q
            else:
                posz_s, idz_s, th_s = planes_s

                def run(cap, fcap):
                    return ffi.traverse_cross(
                        th_q.ispl_n2n.data,
                        th_q.ispl_n2n.ispl,
                        th_q.ispl_n2l.data,
                        th_q.ispl_n2l.ispl,
                        posz_q,
                        th_s.ispl_n2n.data,
                        th_s.ispl_n2n.ispl,
                        th_s.ispl_n2l.data,
                        th_s.ispl_n2l.ispl,
                        posz_s,
                        work_cap=cap,
                        frontier_cap=fcap,
                        unique_pairs=False,
                        r_max=float(r_max),
                        prune_tol=prune_tol,
                        boxsize=boxsize,
                        pad_tail=pad_tail,
                    )
                perm_q = idz_q
                perm_s = idz_s
                q_sorted = posz_q
                s_sorted = posz_s

            if traced:
                # No host read inside a trace: one attempt at the static capacity,
                # and the status word becomes the NaN flag below (D016).
                work_cap, frontier_cap = _caps()
                work_j, status = run(work_cap, frontier_cap)
                n_work = work_cap
            else:
                # Eager: the single status read G3 allows, plus the grow-and-retry
                # that makes the static estimate safe for dense radii (D021).
                work_j, status, work_cap, frontier_cap = _traverse_plane_eager(
                    run, *_caps(), int(max_work_items)
                )
                n_work = _n_work_eager(status)
                if n_work < work_cap:
                    work_j = work_j[:n_work]
            wq_sorted = jnp.take(wq, perm_q, axis=0)
            ws_sorted = jnp.take(ws, perm_s, axis=0)
    elif jax.default_backend() == "gpu":
        # The GPU production path is the plane traversal.  Do not silently
        # fall back to the old host-flattened work queue: that reintroduces
        # the exact host work this phase removes.  The original cause is kept
        # so a jztree allocation failure is not mistaken for a platform gap.
        raise failure or JzRadiusError(
            "GPU plane traversal unavailable; refusing to fall back to the "
            "legacy host-tree GPU path"
        )
    else:
        if traced:
            raise JzRadiusError(
                "jax.jit currently supports the GPU plane traversal only; "
                "the CPU mirror still builds trees on the host "
                "(jzradius.cpu_path)"
            )
        host = cpu_path.host_work_items(
            pos_q,
            pos_s,
            wq,
            ws,
            self_query=bool(self_query),
            triangular=triangular,
            boxsize=boxsize,
            r_max=float(r_max),
            leaf_size=leaf_eff,
            max_work_items=int(max_work_items),
        )
        work_j = host["work"]
        n_work = host["n_work"]
        perm_q = host["perm_q"]
        perm_s = host["perm_s"]
        q_sorted = host["q_sorted"]
        s_sorted = host["s_sorted"]
        wq_sorted = host["wq_sorted"]
        ws_sorted = host["ws_sorted"]
    if n_splits > 0:
        splits_q_sorted = jnp.take(
            jnp.asarray(splits_q, dtype=jnp.int32), perm_q, axis=0
        )
        splits_s_sorted = jnp.take(
            jnp.asarray(splits_s, dtype=jnp.int32), perm_s, axis=0
        )
    else:
        splits_q_sorted = jnp.zeros((0,), dtype=jnp.int32)
        splits_s_sorted = jnp.zeros((0,), dtype=jnp.int32)
    params = ffi.build_params(
        n_q=int(pos_q.shape[0]),
        n_s=int(pos_s.shape[0]),
        n_bins=n_bins,
        n_work=n_work,
        self_query=bool(self_query),
        triangular=triangular,
        mode=mode,
        r_max=float(r_max),
        boxsize=boxsize,
        temperature=float(temperature),
        soft_alpha=float(soft_alpha),
        eps=eps,
        r_safe=r_safe_val,
        pair_scale=pair_scale,
        max_leaf_size=leaf_eff,
        unique_cross=bool(unique_cross),
        n_splits=n_splits,
        n_ells=n_ells,
        ell_max=ell_max,
        los=int(los),
        n_bins2=n_bins2,
        rp_pi=int(rp_pi),
        soft_axes=int(soft_axes),
        soft_theta=int(theta_soft),
        s_mu=int(s_mu_b),
        k_axis=int(k_axis_b),
        sattrs=int(sattrs),
        sel_s_min=float(sel_s_min),
        sel_s_max=float(sel_s_max),
        sel_cos_lo=float(sel_cos_lo),
        sel_cos_hi=float(sel_cos_hi),
    )

    # `perm_q`/`perm_s` orient unordered pairs by *input* index: the plain
    # self path uses perm_q for both sides (identical array), and the sharded
    # self cross walk needs the source's own permutation to apply the global
    # index rule across shard boundaries (Phase 2).  Both are unused for
    # cross-correlation.
    if fused_meta is None:
        hist = ffi.forward(
            q_sorted, s_sorted, centers_j, work_j, wq_sorted, ws_sorted,
            perm_q, params, orig_s=perm_s,
            ells=jnp.asarray(ells, dtype=jnp.int32), edges2=edges2,
            splits_q=splits_q_sorted, splits_s=splits_s_sorted,
        )
    else:
        hist = hist_fused
    if two_axis:
        if (s_mu_b or k_axis_b) and (ell_max > 0 or n_ells > 1):
            hist = hist.reshape(n_blocks, n_bins, n_bins2, n_ells)
            if n_ells == 1:
                hist = hist[..., 0]
        else:
            hist = hist.reshape(n_blocks, n_bins, n_bins2)
    else:
        hist = hist.reshape(n_blocks, n_bins, n_ells)
        if n_ells == 1:
            # A single multipole keeps the pre-multipole `(n_bins,)` shape.
            hist = hist[..., 0]
    if n_splits == 0:
        hist = hist[0]
    bad = None
    if traced and status is not None:
        # A trace cannot raise: overflow would leave the interaction list
        # truncated (sentinel-padded) and the kernels would quietly skip the
        # missing rectangles, i.e. an under-count that looks like a number.
        # Fold it -- plus the one value-dependent bin check that has a device
        # form -- into NaN so the failure is loud (Rev 4 overflow gate).  The
        # eager branches already raise (see `cpu_path`, `_check_status_eager`).
        bad = (status[1] != 0) | ~config_ok
        hist = jnp.where(bad, jnp.full_like(hist, jnp.nan), hist)
    res = (
        perm_q,
        perm_s,
        centers_j,
        work_j,
        params,
        q_sorted,
        s_sorted,
        wq_sorted,
        ws_sorted,
        bad,
        splits_q_sorted,
        splits_s_sorted,
        fused_meta,
    )
    return hist, res


def _hist_core_bwd(
    self_query,
    pair_convention,
    temperature,
    soft_alpha,
    boxsize,
    r_max,
    leaf_size,
    mode,
    max_work_items,
    has_wq,
    has_ws,
    fold_ws_into_wq,
    fold_wq_into_ws,
    plane_num_totals,
    unique_cross,
    ells,
    los,
    edges2,
    soft_axes,
    theta_soft,
    s_mu,
    k_axis,
    sattrs,
    sel_s_min,
    sel_s_max,
    sel_cos_lo,
    sel_cos_hi,
    n_splits,
    res,
    g,
):
    (
        perm_q, perm_s, centers_j, work_j, params, q_sorted, s_sorted,
        wq_sorted, ws_sorted, bad, splits_q_sorted, splits_s_sorted,
        fused_meta,
    ) = res
    g = jnp.asarray(g, dtype=q_sorted.dtype).reshape(-1)
    # Hard mode goes through the same kernel: `pair_statistics` returns
    # B = C = 0 there, so coordinate cotangents vanish while the weight
    # cotangents stay the exact derivative of a count (D017).
    if fused_meta is not None:
        (
            qp0, qp1, qp2, qp3, sp0, sp1, sp2, sp3,
            fcap_bwd, prune_tol_bwd, _fused_flag,
        ) = fused_meta
        gq_s, gs_s, gwq_s, gws_s, _counts = ffi.fused_backward(
            qp0, qp1, qp2, qp3, q_sorted,
            sp0, sp1, sp2, sp3, s_sorted,
            centers_j, wq_sorted, ws_sorted, perm_q, g, params,
            orig_s=perm_s, splits_q=splits_q_sorted,
            splits_s=splits_s_sorted, ells=jnp.asarray(ells, dtype=jnp.int32),
            edges2=edges2, frontier_cap=int(fcap_bwd),
            prune_tol=float(prune_tol_bwd),
        )
    else:
        gq_s, gs_s, gwq_s, gws_s = ffi.backward(
            q_sorted, s_sorted, centers_j, work_j, wq_sorted, ws_sorted,
            perm_q, g, params, orig_s=perm_s,
            ells=jnp.asarray(ells, dtype=jnp.int32), edges2=edges2,
            splits_q=splits_q_sorted, splits_s=splits_s_sorted,
        )
    gq = jnp.zeros_like(q_sorted).at[perm_q].add(gq_s).astype(q_sorted.dtype)
    gs = jnp.zeros_like(s_sorted).at[perm_s].add(gs_s).astype(s_sorted.dtype)
    gwq = jnp.zeros_like(wq_sorted).at[perm_q].add(gwq_s)
    gws = jnp.zeros_like(ws_sorted).at[perm_s].add(gws_s)

    if bad is not None:
        # Carry the forward NaN channel into every cotangent, so a traced call
        # whose pair list overflowed cannot yield finite gradients.
        gq = jnp.where(bad, jnp.full_like(gq, jnp.nan), gq)
        gs = jnp.where(bad, jnp.full_like(gs, jnp.nan), gs)
        if gwq is not None:
            gwq = jnp.where(bad, jnp.full_like(gwq, jnp.nan), gwq)
        if gws is not None:
            gws = jnp.where(bad, jnp.full_like(gws, jnp.nan), gws)

    if fold_ws_into_wq:
        # ws was ones, so gws is the cotangent wrt a constant: drop it.
        gws = None
    elif fold_wq_into_ws:
        gwq = None
    else:
        if not has_wq:
            gwq = None
        if not has_ws:
            gws = None
    return gq, gs, gwq, gws, None, None, None


_hist_core.defvjp(_hist_core_fwd, _hist_core_bwd)
