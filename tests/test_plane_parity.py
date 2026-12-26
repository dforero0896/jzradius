"""Rev 4 traversal gate on *real* jztree planes (GPU).

`docs/benchmarks.md`/`test_traverse_planes.py` exercise the plane-native
traversal on synthetic hierarchies and check the histogram it feeds.  This file
checks the two claims the gate actually makes, against the tree the production
path really builds:

1. jztree's packed planes satisfy the invariants the CUDA handler validates
   (dense bottom-up packing, no empty plane below the root, roots tiling the
   particle array) -- so the device-side rejection cannot fire on good input;
2. the interaction list induces exactly the same **accepted particle-pair set**
   as the reference host descent and as brute force, i.e. the single-op walk
   did not change which pairs are counted, only how fast they are found;
3. the list is byte-identical across repeats (deterministic compaction).

Marked ``gpu`` + ``integration``: it needs ``jztree``, which is a device program.
"""

from __future__ import annotations

import numpy as np
import pytest

import jax
import jax.numpy as jnp

from jzradius import ffi
from jzradius.histogram import jztree_planes
from jzradius.reference import reference_pairs
from jzradius.traversal import unpack_work_items

pytestmark = [pytest.mark.integration, pytest.mark.gpu]

BOX = 1.0
LEAF = 16
R_MAX = 0.09
MARGIN = 1e-12  # keeps the r == r_max knife-edge out of every comparison


def _positions(n=400, seed=101):
    return jax.random.uniform(
        jax.random.PRNGKey(seed), (n, 3), dtype=jnp.float64,
        minval=0.0, maxval=BOX,
    )


def _planes(pos):
    posz, idz, th = jztree_planes(pos, leaf_size=LEAF)
    return posz, np.asarray(idz), th


def _traverse(posz, th, *, unique_pairs=True):
    n_nodes_bound = int(th.ispl_n2n.data.shape[0])
    work_cap = min(max(1024, 16 * n_nodes_bound), 1 << 22)
    prune_tol = 8.0 * np.finfo(np.float64).eps * BOX
    work, counts = ffi.traverse(
        th.ispl_n2n.data, th.ispl_n2n.ispl,
        th.ispl_n2l.data, th.ispl_n2l.ispl, posz,
        work_cap=work_cap, self_query=True, unique_pairs=unique_pairs,
        r_max=R_MAX, prune_tol=prune_tol, boxsize=BOX,
    )
    return np.asarray(work), np.asarray(counts), work_cap


def test_jztree_planes_satisfy_the_handler_invariants():
    """The packed layout must pass what `plane_meta_kernel` checks on device."""
    pos = _positions()
    _, _, th = _planes(pos)
    n2n_ispl = np.asarray(th.ispl_n2n.ispl)
    n2l_ispl = np.asarray(th.ispl_n2l.ispl)
    nlevels = n2n_ispl.size - 1
    assert 2 <= nlevels <= 32, "must fit the handler's static plane bound"
    assert n2n_ispl[0] == 0 and n2l_ispl[0] == 0
    assert np.all(np.diff(n2n_ispl) >= 0) and np.all(np.diff(n2l_ispl) >= 0)

    nodes = np.maximum(np.diff(n2n_ispl) - 1, 0)
    leaves = np.maximum(np.diff(n2l_ispl) - 1, 0)
    # n2n and n2l describe the same nodes, plane by plane
    np.testing.assert_array_equal(nodes, leaves)
    root = int(np.nonzero(nodes)[0].max())
    # no empty plane below the root: this is the rule the CUDA check adds
    assert np.all(nodes[: root + 1] > 0), nodes


def test_jztree_roots_tile_the_particle_array():
    """`roots_tile_particles` (CPU mirror) must hold for real jztree planes."""
    pos = _positions()
    posz, _, th = _planes(pos)
    n = int(posz.shape[0])
    n2n = np.asarray(th.ispl_n2n.data)
    n2n_ispl = np.asarray(th.ispl_n2n.ispl)
    n2l = np.asarray(th.ispl_n2l.data)
    n2l_ispl = np.asarray(th.ispl_n2l.ispl)
    nodes = np.maximum(np.diff(n2n_ispl) - 1, 0)
    root = int(np.nonzero(nodes)[0].max())

    s0 = n2n[n2n_ispl[0]: n2n_ispl[1]]          # plane 0 = leaf -> particle splits
    n_leaf = int(nodes[0])
    top = n2l[n2l_ispl[root]: n2l_ispl[root + 1]]
    expect = 0
    for i in range(int(nodes[root])):
        l0, l1 = int(top[i]), int(top[i + 1])
        assert 0 <= l0 <= l1 <= n_leaf, (i, l0, l1, n_leaf)
        start, count = int(s0[l0]), int(s0[l1] - s0[l0])
        assert start == expect, (i, start, expect)
        expect += count
    assert expect == n, (expect, n)


def test_traversal_matches_reference_pair_set():
    """Plane traversal == host descent == brute force, on the accepted pairs."""
    from jzradius.cpu_path import build_radius_trees
    from jzradius.traversal import build_work_items

    pos = _positions()
    posz, idz, th = _planes(pos)
    work, counts, _ = _traverse(posz, th)
    assert int(counts[1]) == 0, f"device traversal reported status {counts[1]}"
    n_work = int(counts[0])
    assert 0 < n_work, "expected a non-empty interaction list"

    ours = _accepted_pairs(
        unpack_work_items(work[:n_work], int(posz.shape[0])),
        idz, np.asarray(posz)
    )

    # reference host descent on the flattened (adapter) tree
    from jzradius.cpu_path import build_radius_trees
    from jzradius.traversal import build_work_items

    base = np.asarray(posz)
    tree_q, _, _ = build_radius_trees(base, None, boxsize=BOX, leaf_size=LEAF)
    ref_work = build_work_items(
        tree_q, None, r_max=R_MAX, boxsize=BOX, max_work_items=1 << 22,
        unique_pairs=True,
    )
    # `sorted_to_orig` maps the adapter's sorted space back onto the array it
    # was handed (the Morton-sorted `posz`), so compose it with `idz` to reach
    # the caller's input indices -- the same space `ours` lives in.
    to_base = np.asarray(tree_q.sorted_to_orig)
    ref = _accepted_pairs(
        unpack_work_items(np.asarray(ref_work), int(base.shape[0])),
        idz[to_base], base[to_base]
    )

    # brute force in input space
    i, j, r = reference_pairs(
        pos, pos, BOX, R_MAX, self_query=True, pair_convention="unique"
    )
    r = np.asarray(r)
    keep = r <= R_MAX - MARGIN
    brute = set(map(tuple, np.stack([np.asarray(i)[keep], np.asarray(j)[keep]], 1)))

    assert ours == ref, (len(ours), len(ref), _symdiff(ours, ref))
    assert ours == brute, (len(ours), len(brute), _symdiff(ours, brute))


def test_traversal_is_byte_identical_across_repeats():
    pos = _positions()
    posz, _, th = _planes(pos)
    a, ca, _ = _traverse(posz, th)
    b, cb, _ = _traverse(posz, th)
    assert np.array_equal(a, b)
    assert np.array_equal(ca, cb)
    # the unused tail is sentinel-padded, so a repeated call cannot leak rows
    assert (a[int(ca[0]):] == -1).all()


def test_dense_radius_needs_the_retry_and_stays_exact():
    """D021: the static capacity is an estimate, so eager must grow and retry.

    ``work_cap = 16 * n_nodes_bound`` scales with the node count, but the rows it
    has to hold are leaf *pairs within range*, which scale with density.  At
    ``r_max = 0.3 L`` a few hundred leaves already exceed the estimate; before
    D021 that appeared as ``WorkQueueOverflow`` on GPU inside
    ``tests/test_phase_o_gate.py`` while the CPU host descent fit comfortably.

    Pinned here: the eager call succeeds whatever the estimate is; when the
    estimate was short the retry really grew it; and the hard counts still equal
    a brute-force bin count, i.e. growing the list cannot change *which* pairs
    are found.
    """
    from jzradius.histogram import _traverse_plane_eager

    n, box, r_max = 1500, 1.0, 0.3
    pos = _positions(n, seed=202)
    posz, idz, th = jztree_planes(pos, leaf_size=32)
    est = min(max(1024, 16 * int(th.ispl_n2n.data.shape[0])), 1 << 22)
    fcap = min(1 << 22, max(4096, 64 * int(th.ispl_n2n.data.shape[0])))
    tol = 8.0 * np.finfo(np.float64).eps * box

    def run(cap, f=fcap):
        return ffi.traverse(
            th.ispl_n2n.data, th.ispl_n2n.ispl,
            th.ispl_n2l.data, th.ispl_n2l.ispl, posz,
            work_cap=cap, frontier_cap=f, self_query=True, unique_pairs=True,
            r_max=r_max, prune_tol=tol, boxsize=box,
        )

    _w0, status0 = run(est)
    over_estimate = int(np.asarray(status0)[1]) != 0

    work, status, cap, _fc = _traverse_plane_eager(run, est, fcap, 1 << 22)
    assert int(np.asarray(status)[1]) == 0
    n_work = int(np.asarray(status)[0])
    assert 0 < n_work <= cap
    if over_estimate:
        assert cap > est, f"retry did not grow: est={est} cap={cap}"

    # Brute-force hard bin counts over the same pair set (test-only O(N^2)).
    p = np.asarray(pos, dtype=np.float64)
    d = p[:, None, :] - p[None, :, :]
    d -= box * np.round(d / box)
    r = np.sqrt((d * d).sum(-1))
    iu = np.triu_indices(n, k=1)
    edges = np.array([0.0, 0.1, 0.2, 0.3])
    want = np.histogram(r[iu][r[iu] <= r_max], bins=edges)[0].astype(np.float64)

    got = _hard_from_work(np.asarray(work)[:n_work], np.asarray(idz),
                          np.asarray(posz), edges, r_max, box)
    assert want.sum() > 0
    np.testing.assert_array_equal(got, want)


def _hard_from_work(work, idz, pos_sorted, edges, r_max, box):
    """Hard-bin the pairs inside each interaction rectangle (test-only).

    The walk canonicalizes in **sorted** index space: off-diagonal rectangles
    have disjoint, ordered ranges, and a diagonal rectangle enumerates its upper
    triangle (`j > i`).  The kernel's input-index rule (D010) only decides which
    *weight slot* a pair uses -- it does not change which pairs are enumerated --
    so the emulation must skip `i >= j`, not `idz[i] >= idz[j]`.  Filtering by
    input index instead silently drops roughly half of every rectangle's pairs,
    which is what looked like a traversal under-count here (coverage
    0.81 / 0.64 / 0.53, worst for far pairs).
    """
    out = np.zeros(edges.size - 1, dtype=np.float64)
    work = unpack_work_items(work, int(pos_sorted.shape[0]))
    for q0, q1, s0, s1 in work.astype(np.int64):
        if q0 < 0:
            continue
        for i in range(int(q0), int(q1)):
            for j in range(int(s0), int(s1)):
                if i >= j:
                    continue  # the walk counts each unordered pair once, sorted
                d = pos_sorted[i] - pos_sorted[j]
                d = d - box * np.round(d / box)
                rr = float(np.sqrt(np.dot(d, d)))
                if rr > r_max or rr < edges[0] or rr >= edges[-1]:
                    continue
                out[int(np.searchsorted(edges, rr, side="right") - 1)] += 1.0
    return out


def _symdiff(x, y, limit=8):
    d = list(x ^ y)[:limit]
    return f"first differing pairs: {d}"


def _accepted_pairs(work_np, perm, posz_sorted):
    """Canonical (min, max) *input*-index pairs of accepted pairs per rectangle.

    ``perm`` maps the sorted indices used by the interaction list back to input
    indices; the distance filter reproduces the kernel's
    ``r <= r_max`` / ``r > r_safe`` acceptance.
    """
    accepted = set()
    pos = np.asarray(posz_sorted, dtype=np.float64)
    for q0, q1, s0, s1 in work_np.astype(np.int64):
        if q0 < 0:
            continue
        for i in range(int(q0), int(q1)):
            for j in range(int(s0), int(s1)):
                if i == j:
                    continue
                d = pos[i] - pos[j]
                d = d - BOX * np.round(d / BOX)
                r = float(np.sqrt(np.dot(d, d)))
                if r > R_MAX - MARGIN or r < 1e-12 * BOX:
                    continue
                a, b = int(perm[i]), int(perm[j])
                accepted.add((a, b) if a < b else (b, a))
    return accepted
