"""Host-side tree/defect path: the CPU *mirror*, never the GPU production path.

PLAN_ADDENDUM_REV4 G8 keeps a CPU implementation of the pipeline for parity
tests and for CI on machines without a GPU, and G1 forbids it from being
selected there.  Everything that touches device data from Python lives here:

* :func:`median_spacing` -- an O(256*N) NumPy nearest-neighbour estimate used
  only for the eager ``r_max=None`` convenience default,
* :func:`build_radius_trees` -- jztree-with-host-flatten or median-split trees,
* :func:`host_work_items` -- the interpreted level loop in
  :func:`jzradius.traversal.build_work_items`,
* :func:`resolve_centers_and_rmax_eager` -- the value-dependent validation that
  cannot run while tracing.

``jzradius.histogram`` imports these only under ``jax.default_backend() !=
"gpu"``, and ``tests/test_production_hygiene.py`` locks in that the traced
production modules (``histogram.py``, ``ffi.py``) contain none of them.
"""

from __future__ import annotations

from typing import Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from .config import (
    default_r_max,
    validate_bin_centers,
    validate_bin_edges,
)
from .errors import JzRadiusError, RadiusConfigError
from .traversal import build_work_items
from .tree_adapter import (
    RadiusTree,
    box_sides,
    build_naive_radius_tree,
    build_radius_tree_from_jztree,
)

__all__ = [
    "build_radius_trees",
    "host_work_items",
    "median_spacing",
    "resolve_centers_and_rmax_eager",
    "tree_fallback_count",
]

# Every entry is one silent downgrade from jztree to the in-house median-split
# tree (D011).  `scratch/plane_validate.py` asserts it stays empty on GPU.
_TREE_FALLBACKS: list = []


def tree_fallback_count() -> int:
    """Number of host-tree fallbacks taken so far in this process (D011)."""
    return len(_TREE_FALLBACKS)


def median_spacing(
    pos: np.ndarray, boxsize, max_samples: int = 256
) -> float:
    """Median nearest-neighbour spacing, estimated on a deterministic subsample."""
    n = pos.shape[0]
    sides = box_sides(boxsize)
    fallback = float(sides.max()) if np.any(sides > 0.0) else 0.0
    if n < 2:
        return fallback
    rng = np.random.default_rng(0)
    idx = np.arange(n)
    if n > max_samples:
        idx = np.sort(rng.choice(n, size=max_samples, replace=False))
    sample = pos[idx]
    best = np.full(sample.shape[0], np.inf)
    chunk = 2048
    for start in range(0, n, chunk):
        block = pos[start:start + chunk]
        d = sample[:, None, :] - block[None, :, :]
        if np.any(sides > 0.0):
            safe = np.where(sides > 0.0, sides, 1.0)
            d = np.where(sides > 0.0, d - sides * np.round(d / safe), d)
        r = np.sqrt(np.sum(d * d, axis=-1))
        if block.shape[0] == sample.shape[0] and start == 0:
            np.fill_diagonal(r, np.inf)
        best = np.minimum(best, r.min(axis=1))
    finite = best[np.isfinite(best)]
    if finite.size == 0:
        return fallback
    return float(np.median(finite))


def build_radius_trees(
    pos_query: np.ndarray,
    pos_source: Optional[np.ndarray],
    *,
    boxsize,
    leaf_size: int,
    prefer_jztree: bool = True,
) -> Tuple[RadiusTree, RadiusTree, bool]:
    """Build the query/source trees in sorted space (host arrays in, out).

    Returns ``(tree_q, tree_s, self_query)``.  On a GPU backend the trees come
    from jztree (``zsort`` + ``build_tree_hierarchy`` plus the host flatten of
    :func:`jzradius.tree_adapter.build_radius_tree_from_jztree`); otherwise the
    median-split scaffold is used so the whole pipeline is testable on CPU.
    Neither variant belongs to the traced production path, which consumes
    jztree's packed planes directly (:func:`jzradius.histogram.jztree_planes`).
    """
    self_query = pos_source is None
    if self_query:
        pos_source = pos_query

    use_jztree = prefer_jztree and jax.default_backend() == "gpu"
    if use_jztree:
        return _build_jztree_trees(pos_query, pos_source, boxsize, leaf_size)
    tree_q = build_naive_radius_tree(pos_query, boxsize=boxsize, leaf_size=leaf_size)
    tree_s = tree_q if self_query else build_naive_radius_tree(
        pos_source, boxsize=boxsize, leaf_size=leaf_size
    )
    return tree_q, tree_s, self_query


def _build_jztree_trees(pos_query, pos_source, boxsize, leaf_size):
    import os

    os.environ.setdefault("JZTREE_SKIP_JAX_CUDA_CHECK", "1")
    import jztree
    from jztree.tree import TreeConfig, zsort, build_tree_hierarchy

    def one(pos):
        pos_j = jnp.asarray(pos)
        posz, idz = zsort(pos_j)
        th = None
        # jztree sizes its leaf buffer as ``alloc_fac_nodes * npart`` and can
        # come up a few entries short for small/irregular inputs
        # ("Tree-Leaf allocation too small", see D011). Retry with a larger
        # allocation factor before giving up.
        for fac in (1.0, 1.5, 2.5):
            try:
                th = build_tree_hierarchy(
                    posz, TreeConfig(max_leaf_size=leaf_size, alloc_fac_nodes=fac)
                )
                break
            except RuntimeError:
                if fac == 2.5:
                    raise
        tree = build_radius_tree_from_jztree(
            th,
            np.asarray(posz),
            np.asarray(idz),
            boxsize=boxsize,
            leaf_size=leaf_size,
        )
        return tree

    def one_or_scaffold(pos):
        # jztree's leaf-buffer estimate can be a few entries short for very
        # small or oddly shaped inputs ("Tree-Leaf allocation too small").
        # The in-house median-split tree is exact as well (same traversal and
        # same kernels), only slower to build, so use it as a fallback (D011).
        try:
            return one(pos)
        except Exception:
            _TREE_FALLBACKS.append(1)
            return build_naive_radius_tree(pos, boxsize=boxsize, leaf_size=leaf_size)

    tree_q = one_or_scaffold(pos_query)
    tree_s = tree_q if pos_source is pos_query else None
    if tree_s is None:
        tree_s = one_or_scaffold(pos_source)
    return tree_q, tree_s, pos_source is pos_query


def resolve_centers_and_rmax_eager(
    pos, centers, r_max, temperature, boxsize, mode="softmax"
):
    """Eager-only bin/``r_max`` resolution: value-dependent validation on host.

    Returns ``(bins, r_max, config_ok)``; ``config_ok`` is the eager
    counterpart of the traced device flag and is ``True`` here because every
    violation raises.  Under tracing this cannot run at all (it needs a device
    read for the median spacing and for the ``bins <= r_max`` check), so
    :func:`jzradius.histogram._resolve_centers_and_rmax` uses the static
    branch there and requires an explicit ``r_max``.
    """
    boxsize = box_sides(boxsize)
    out_dtype = pos.dtype if pos.dtype in (jnp.float32, jnp.float64) else jnp.float64
    # A decimal edge such as 0.05 rounds up when stored in float32; tolerate a
    # few ulps so a valid float32 request is not rejected on the host.
    tol_scale = (
        8.0 * float(np.finfo(np.float32).eps)
        if out_dtype == jnp.float32
        else 1e-12
    )
    if mode in ("hard", "gaussian"):
        if centers is None:
            raise RadiusConfigError(f"{mode} mode requires bin_edges")
        edges_np = validate_bin_edges(centers)
        if r_max is None:
            r_max = float(edges_np[-1])
        r_max = float(r_max)
        if edges_np[-1] > r_max + tol_scale * max(1.0, abs(r_max)):
            raise RadiusConfigError(
                f"largest bin edge {edges_np[-1]} exceeds r_max={r_max}"
            )
        return jnp.asarray(edges_np, dtype=out_dtype), r_max, True

    if r_max is None:
        if centers is None:
            raise RadiusConfigError("provide bin_centers or r_max")
        centers_np = validate_bin_centers(centers)
        r_max = default_r_max(
            centers_np,
            temperature,
            median_spacing(np.asarray(pos), boxsize),
        )
    r_max = float(r_max)
    centers_np = (
        np.linspace(0.0, r_max, 32, dtype=np.float64)
        if centers is None
        else validate_bin_centers(centers)
    )
    if centers_np[-1] > r_max + tol_scale * max(1.0, abs(r_max)):
        raise RadiusConfigError(
            f"largest bin center {centers_np[-1]} exceeds r_max={r_max}"
        )
    return jnp.asarray(centers_np, dtype=out_dtype), r_max, True


def host_work_items(
    pos_q,
    pos_s,
    wq,
    ws,
    *,
    self_query: bool,
    triangular: bool,
    boxsize,
    r_max: float,
    leaf_size: int,
    max_work_items: int,
) -> dict:
    """Build work items with the interpreted CPU descent (mirror only).

    Returns the arrays the histogram kernels need in tree-sorted order.  This
    is the last host-side construction left in the package and it is reachable
    only when ``jax.default_backend()`` is not ``gpu``; the GPU path raises
    instead of falling back here (Rev 4 G1/G8).
    """
    q_np = np.asarray(pos_q, dtype=np.float64)
    s_np = q_np if self_query else np.asarray(pos_s, dtype=np.float64)
    tree_q, tree_s, derived_self = build_radius_trees(
        q_np, None if self_query else s_np, boxsize=boxsize,
        leaf_size=int(leaf_size),
    )
    if derived_self != bool(self_query):
        raise JzRadiusError("internal error: tree self-query mismatch")
    work = build_work_items(
        tree_q,
        tree_s,
        r_max=float(r_max),
        boxsize=box_sides(boxsize),
        max_work_items=int(max_work_items),
        unique_pairs=triangular,
    )
    work_j = jnp.asarray(work, dtype=jnp.int32)
    perm_q = jnp.asarray(tree_q.sorted_to_orig, dtype=jnp.int32)
    perm_s = jnp.asarray(tree_s.sorted_to_orig, dtype=jnp.int32)
    return {
        "work": work_j,
        "n_work": int(work_j.shape[0]),
        "perm_q": perm_q,
        "perm_s": perm_s,
        "q_sorted": jnp.take(pos_q, perm_q, axis=0),
        "s_sorted": jnp.take(pos_s, perm_s, axis=0),
        "wq_sorted": jnp.take(wq, perm_q, axis=0),
        "ws_sorted": jnp.take(ws, perm_s, axis=0),
        "status": None,
    }
