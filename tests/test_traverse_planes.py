"""Plane-native traversal op (`ffi.traverse`) on the CPU mirror.

Production runs the walk inside one device op driven by C++ over jztree's
packed planes (PLAN_ADDENDUM Rev 3).  jztree's hierarchy can only be built on a
GPU, so here we build a *synthetic* levelised hierarchy straight from particle
order: plane 0 chunks the particles into leaves, and each higher plane groups
``fanout`` consecutive nodes of the plane below it.  The op must not care where
the planes came from -- it only needs a conservative hierarchy -- so this
exercises the real code path (node materialisation, bottom-up boxes,
refine/scan/scatter, sentinel padding, capacity-sized launches) on CPU.
"""

from __future__ import annotations

import numpy as np
import pytest

import jax
import jax.numpy as jnp

from jzradius import ffi
from jzradius.errors import JzRadiusError
from jzradius.reference import reference_histogram

pytestmark = pytest.mark.unit

BOX = 1.0
LEAF = 8
FANOUT = 4


def grouped_planes(
    n_particles: int,
    *,
    leaf_size: int = LEAF,
    fanout: int = FANOUT,
    min_roots: int = 1,
):
    """Levelised packed planes: leaves chunk particles, parents group children.

    ``min_roots`` stops the grouping early, producing a top-plane forest.  This
    is what jztree does when it stops coarsening before a single root.
    """
    split0 = np.arange(0, n_particles + 1, leaf_size, dtype=np.int32)
    if split0[-1] != n_particles:
        split0 = np.concatenate([split0, np.array([n_particles], np.int32)])
    planes = [split0]  # plane 0: leaf -> particle splits
    while len(planes[-1]) - 1 > min_roots:
        child = planes[-1]
        n_child = child.size - 1
        starts = list(range(0, n_child, fanout))
        splits = np.array(starts + [n_child], dtype=np.int32)
        planes.append(splits)
    # Packed n2n: plane p>0 holds child *indices* into plane p-1.
    n2n_chunks = [planes[0]]
    for split in planes[1:]:
        n2n_chunks.append(split.astype(np.int32))
    n2n = np.concatenate(n2n_chunks)
    n2n_ispl = np.concatenate(
        [[0], np.cumsum([c.size for c in n2n_chunks])]
    ).astype(np.int32)

    # n2l: node -> leaf range.  Leaves are their own range.
    n_lv = len(planes)
    n_leaves = planes[0].size - 1
    n2l_chunks = []
    leaf_lo = np.arange(n_leaves, dtype=np.int32)
    n2l_chunks.append(np.concatenate([leaf_lo, [n_leaves]]).astype(np.int32))
    for p in range(1, n_lv):
        child_ispl = planes[p - 1] - 1  # unused; child leaf ranges are contiguous
        prev = n2l_chunks[-1]
        split = planes[p]
        out = np.empty(split.size, dtype=np.int32)
        for i in range(split.size - 1):
            out[i] = prev[int(split[i])]
        out[-1] = n_leaves
        n2l_chunks.append(out)
    n2l = np.concatenate(n2l_chunks)
    n2l_ispl = n2n_ispl.copy()
    return {
        "n2n": jnp.asarray(n2n, dtype=jnp.int32),
        "n2n_ispl": jnp.asarray(n2n_ispl, dtype=jnp.int32),
        "n2l": jnp.asarray(n2l, dtype=jnp.int32),
        "n2l_ispl": jnp.asarray(n2l_ispl, dtype=jnp.int32),
        "n_nodes": int(n2n.size - n_lv),
        "nlevels": n_lv,
    }


def _traverse(pos, planes, *, r_max=0.15, boxsize=BOX, unique_pairs=True, cap=None):
    cap = cap or min(max(1024, 16 * planes["n_nodes"]), 1 << 22)
    prune_tol = 8.0 * np.finfo(np.float64).eps * boxsize
    work, counts = ffi.traverse(
        planes["n2n"],
        planes["n2n_ispl"],
        planes["n2l"],
        planes["n2l_ispl"],
        pos,
        work_cap=cap,
        self_query=True,
        unique_pairs=unique_pairs,
        r_max=r_max,
        prune_tol=prune_tol,
        boxsize=boxsize,
    )
    return work, counts, cap


def _forward(pos, work, cap, *, centers, r_max, temperature, mode="softmax",
             pair_scale=1.0, unique_pairs=True):
    n = pos.shape[0]
    perm = jnp.arange(n, dtype=jnp.int32)
    params = ffi.build_params(
        n_q=n,
        n_s=n,
        n_bins=int(centers.size) - (1 if mode == "gaussian" else 0),
        n_work=cap,
        self_query=True,
        triangular=unique_pairs,
        mode=mode,
        r_max=r_max,
        boxsize=BOX,
        temperature=temperature,
        eps=1e-60,
        r_safe=1e-12 * BOX,
        pair_scale=pair_scale,
    )
    w = jnp.ones(n, dtype=jnp.float64)
    return ffi.forward(
        pos, pos, jnp.asarray(centers), work, w, w, perm, params
    )


def _reference(pos_np, centers, r_max, temperature, *, mode="softmax",
               pair_convention="unique"):
    n = pos_np.shape[0]
    return reference_histogram(
        pos_np,
        pos_np,
        jnp.asarray(centers),
        temperature,
        BOX,
        r_max=r_max,
        weights_query=jnp.ones(n),
        weights_source=jnp.ones(n),
        self_query=True,
        pair_convention=pair_convention,
        mode=mode,
    )


@pytest.mark.parametrize("n", [17, 64, 257])
@pytest.mark.parametrize("r_max", [0.08, 0.2])
def test_traverse_forward_matches_reference(n, r_max):
    rng = np.random.default_rng(3 * n + int(r_max * 1000))
    pos_np = rng.uniform(0.0, BOX, size=(n, 3))
    pos = jnp.asarray(pos_np)
    centers = np.linspace(0.005, r_max * 0.95, 6)
    planes = grouped_planes(n)

    work, counts, cap = _traverse(pos, planes, r_max=r_max)
    counts_np = np.asarray(counts)
    assert counts_np[1] == 0
    assert counts_np[2] >= 1  # at least one level of C++-driven plane walk

    got = _forward(pos, work, cap, centers=centers, r_max=r_max,
                   temperature=0.05)
    want = _reference(pos_np, centers, r_max, 0.05)
    np.testing.assert_allclose(np.asarray(got), np.asarray(want),
                               rtol=1e-10, atol=1e-12)


def test_traverse_multi_root_forest_matches_reference():
    """jztree can stop coarsening with a forest; cross-root pairs must count."""
    n, r_max = 64, 0.2
    rng = np.random.default_rng(17)
    pos_np = rng.uniform(0.0, BOX, size=(n, 3))
    pos = jnp.asarray(pos_np)
    centers = np.linspace(0.01, r_max * 0.9, 5)
    planes = grouped_planes(n, min_roots=2)
    assert planes["n2n"].shape[0] >= 2  # top plane really is a forest

    for unique_pairs, pair_scale, convention in (
        (True, 1.0, "unique"),
        (False, 0.5, "directed_half"),
    ):
        work, counts, cap = _traverse(
            pos, planes, r_max=r_max, unique_pairs=unique_pairs
        )
        assert int(np.asarray(counts)[1]) == 0
        got = _forward(
            pos,
            work,
            cap,
            centers=centers,
            r_max=r_max,
            temperature=0.05,
            pair_scale=pair_scale,
            unique_pairs=unique_pairs,
        )
        want = _reference(
            pos_np, centers, r_max, 0.05, pair_convention=convention
        )
        np.testing.assert_allclose(
            np.asarray(got), np.asarray(want), rtol=1e-10, atol=1e-12
        )


def test_traverse_gaussian_matches_reference():
    n, r_max = 120, 0.2
    rng = np.random.default_rng(11)
    pos_np = rng.uniform(0.0, BOX, size=(n, 3))
    pos = jnp.asarray(pos_np)
    centers = np.linspace(0.01, r_max * 0.9, 6)  # edges for width-scaled gaussian
    planes = grouped_planes(n)
    work, counts, cap = _traverse(pos, planes, r_max=r_max)
    assert int(np.asarray(counts)[1]) == 0
    got = _forward(pos, work, cap, centers=centers, r_max=r_max,
                   temperature=0.05, mode="gaussian")
    want = _reference(pos_np, centers, r_max, 0.05, mode="gaussian")
    np.testing.assert_allclose(np.asarray(got), np.asarray(want),
                               rtol=1e-10, atol=1e-12)


def test_traverse_directed_half_equals_unique():
    n, r_max = 96, 0.18
    rng = np.random.default_rng(5)
    pos = jnp.asarray(rng.uniform(0.0, BOX, size=(n, 3)))
    centers = np.linspace(0.005, r_max * 0.9, 4)
    planes = grouped_planes(n)

    w_unique, c_u, cap_u = _traverse(pos, planes, r_max=r_max, unique_pairs=True)
    w_dihalf, c_d, cap_d = _traverse(pos, planes, r_max=r_max, unique_pairs=False)
    # An ordered walk mirrors every non-diagonal leaf pair, so it needs more
    # interaction rectangles than the unordered walk (diagonal rectangles are
    # shared and enumerate both orientations inside the kernel).
    assert int(np.asarray(c_d)[0]) > int(np.asarray(c_u)[0])

    got_u = _forward(pos, w_unique, cap_u, centers=centers, r_max=r_max,
                     temperature=0.05)
    got_d = _forward(pos, w_dihalf, cap_d, centers=centers, r_max=r_max,
                     temperature=0.05, pair_scale=0.5, unique_pairs=False)
    np.testing.assert_allclose(np.asarray(got_d), np.asarray(got_u),
                               rtol=1e-12, atol=0)


def test_traverse_pads_tail_with_sentinels():
    n, r_max = 40, 0.15
    rng = np.random.default_rng(2)
    pos = jnp.asarray(rng.uniform(0.0, BOX, size=(n, 3)))
    planes = grouped_planes(n)
    work, counts, cap = _traverse(pos, planes, r_max=r_max)
    n_work = int(np.asarray(counts)[0])
    assert 0 < n_work < cap
    tail = np.asarray(work)[n_work:]
    assert tail.size > 0
    assert (tail == -1).all()


def test_traverse_is_deterministic():
    n, r_max = 150, 0.12
    rng = np.random.default_rng(9)
    pos = jnp.asarray(rng.uniform(0.0, BOX, size=(n, 3)))
    planes = grouped_planes(n)
    a, _, _ = _traverse(pos, planes, r_max=r_max)
    b, _, _ = _traverse(pos, planes, r_max=r_max)
    assert np.array_equal(np.asarray(a), np.asarray(b))


def test_traverse_flags_overflow_instead_of_truncating():
    n, r_max = 120, 0.25  # large radius: many interactions
    rng = np.random.default_rng(13)
    pos = jnp.asarray(rng.uniform(0.0, BOX, size=(n, 3)))
    planes = grouped_planes(n)
    work, counts, _ = _traverse(pos, planes, r_max=r_max, cap=4)
    assert int(np.asarray(counts)[1]) == 1
    assert int(np.asarray(counts)[0]) == 0


def test_traverse_tiny_radius_yields_empty_histogram():
    """Pruning is conservative, so rectangles may survive a tiny r_max; what
    must stay exact is the histogram they produce (identically zero here)."""
    n = 60
    rng = np.random.default_rng(17)
    pos_np = rng.uniform(0.0, BOX, size=(n, 3))
    pos = jnp.asarray(pos_np)
    centers = np.linspace(0.0001, 1e-6, 3)
    planes = grouped_planes(n)
    work, counts, cap = _traverse(pos, planes, r_max=1e-6)
    got = _forward(pos, work, cap, centers=centers, r_max=1e-6, temperature=1e-3)
    np.testing.assert_array_equal(np.asarray(got), np.zeros(centers.size))


def _malformed_planes(n=33, seed=19):
    rng = np.random.default_rng(seed)
    pos = jnp.asarray(rng.uniform(0.0, BOX, size=(n, 3)))
    planes = grouped_planes(n)

    def call(n2n, n2n_ispl, n2l, n2l_ispl):
        return ffi.traverse(
            n2n,
            n2n_ispl,
            n2l,
            n2l_ispl,
            pos,
            work_cap=1024,
            self_query=True,
            unique_pairs=True,
            r_max=0.15,
            prune_tol=0.0,
            boxsize=BOX,
        )

    cases = {}
    # offsets that do not increase: some plane would hold no split entries
    bad = np.asarray(planes["n2n_ispl"]).copy()
    bad[1] = bad[0]
    cases["flat_ispl"] = (planes["n2n"], jnp.asarray(bad), planes["n2l"],
                          planes["n2l_ispl"])
    # offsets that claim more entries than the packed buffer holds
    short = np.asarray(planes["n2n"])[:-8]
    cases["short_buffer"] = (jnp.asarray(short), planes["n2n_ispl"],
                             planes["n2l"], planes["n2l_ispl"])
    # n2l planes describing a different node count than n2n
    n2l_bad = np.asarray(planes["n2l_ispl"]).copy()
    n2l_bad[-1] += 1
    cases["n2l_mismatch"] = (planes["n2n"], planes["n2n_ispl"], planes["n2l"],
                             jnp.asarray(n2l_bad))
    return pos, cases, call


def _rejection_channel(call, args):
    """Return ('raised', exc) or ('flagged', (work, status)) for a bad call.

    The CPU mirror validates the layout in the handler, so the FFI call raises
    synchronously.  The CUDA handler only rejects *statically visible* shape
    errors in `describe_plane`, and an FFI error there is delivered
    asynchronously -- when the outputs are materialised, not at call time.  Its
    device-side verdicts come back as status word 2.
    """
    try:
        work, counts = call(*args)
    except Exception as exc:
        return "raised", exc
    try:
        status = np.asarray(counts)
    except Exception as exc:
        return "raised", exc
    return "flagged", (work, status)


def test_traverse_rejects_inconsistent_planes():
    """Malformed planes are always rejected -- but the channel is backend-dependent.

    See D018: the CPU op raises in-handler; the CUDA op either raises
    (asynchronously, for statically visible shape errors) or returns status word 2
    with an empty, fully sentinel-padded interaction list.  Turning the device
    verdict into an exception would need the host read A3b removed and locked out
    by `test_cuda_traverse_source_has_no_host_syncs`, so it is the *public API*
    that raises uniformly on both backends, via `_check_status_eager`.
    """
    from jzradius.errors import JzRadiusError
    from jzradius.histogram import _check_status_eager

    pos, cases, call = _malformed_planes()
    cuda = jax.default_backend() == "gpu"

    for name, args in cases.items():
        kind, payload = _rejection_channel(call, args)
        if not cuda:
            assert kind == "raised", f"{name}: CPU mirror did not raise"
            continue
        if kind == "raised":
            continue  # legitimate: shape error visible without a device read
        work, status = payload
        assert int(status[1]) == 2, f"{name}: status={status.tolist()}"
        assert int(status[0]) == 0, f"{name}: emitted {status[0]} items"
        assert bool((np.asarray(work) == -1).all()), f"{name}: tail not padded"
        with pytest.raises(JzRadiusError):
            _check_status_eager(status, 1024)


def _reference_hard(pos_np, edges, r_max):
    """Brute-force hard bin counts (unique pairs, half-open bins)."""
    n = pos_np.shape[0]
    i, j = np.triu_indices(n, k=1)
    d = pos_np[i] - pos_np[j]
    d -= BOX * np.round(d / BOX)
    r = np.sqrt((d * d).sum(-1))
    keep = (r <= r_max) & (r >= edges[0]) & (r < edges[-1])
    out = np.zeros(edges.size - 1)
    for b in np.searchsorted(edges, r[keep], side="right") - 1:
        out[b] += 1.0
    return out


def test_childless_internal_node_counts_as_leaf():
    """D025: a plane > 0 node with an empty child range must not lose pairs.

    jztree can give an internal node the child range ``[i, i)``.  Expanding it
    yields zero children, so the walk silently drops that node *and every particle
    pair below it* -- on the GPU this appeared as brute-force coverage of
    0.81 / 0.64 / 0.53, worst in the widest bins, because coarse nodes own the
    far pairs.

    Hand-built hierarchy: 16 particles, 4 leaves, top plane with node 0 ->
    children [0,2) and node 1 -> children [2,2) (empty) that nevertheless owns
    leaves [2,4) through ``n2l``.  Particles 8..15 live under that node, so the
    8x8 cross-block between the two clusters disappears without the fix.
    """
    n2n = np.array([0, 4, 8, 12, 16,   # plane 0: 5 entries -> 4 leaves
                    0, 2, 2],          # plane 1: 3 entries -> 2 nodes, one childless
                   dtype=np.int32)
    n2n_ispl = np.array([0, 5, 8], dtype=np.int32)
    n2l = np.array([0, 1, 2, 3, 4,     # plane 0: leaf i -> leaves [i, i+1)
                    0, 2, 4],          # plane 1: node 0 -> [0,2), node 1 -> [2,4)
                   dtype=np.int32)
    n2l_ispl = np.array([0, 5, 8], dtype=np.int32)
    assert n2n.size == n2l.size

    n = 16
    pos_np = np.zeros((n, 3), dtype=np.float64)
    pos_np[:8] = np.array([0.05, 0.05, 0.05]) + 0.004 * np.arange(8)[:, None]
    pos_np[8:] = np.array([0.20, 0.05, 0.05]) + 0.004 * np.arange(8)[:, None]
    pos = jnp.asarray(pos_np)

    r_max = 0.3
    edges = np.array([0.0, 0.1, 0.2, 0.3])
    work, counts = ffi.traverse(
        jnp.asarray(n2n), jnp.asarray(n2n_ispl), jnp.asarray(n2l),
        jnp.asarray(n2l_ispl), pos, work_cap=4096, self_query=True,
        unique_pairs=True, r_max=r_max, prune_tol=0.0, boxsize=BOX,
    )
    status = np.asarray(counts)
    assert int(status[1]) == 0, f"traversal reported status {status.tolist()}"
    n_work = int(status[0])
    assert n_work > 0

    got = np.asarray(_forward(pos, work, work.shape[0], centers=edges,
                              r_max=r_max, temperature=1e-3, mode="hard",
                              unique_pairs=True))
    want = _reference_hard(pos_np, edges, r_max)
    assert want.sum() >= 64.0, "cross-cluster block must exist in the oracle"
    np.testing.assert_array_equal(got, want)


def test_traverse_accepts_consistent_planes():
    """The complement of the previous test: good planes report status 0."""
    _pos, _cases, call = _malformed_planes(n=48, seed=29)
    planes = grouped_planes(48)
    work, counts = call(planes["n2n"], planes["n2n_ispl"], planes["n2l"],
                        planes["n2l_ispl"])
    status = np.asarray(counts)
    assert int(status[1]) == 0, status.tolist()
    assert int(status[0]) > 0


def test_traverse_accepts_over_allocated_plane_buffers():
    """jztree allocates packed planes with ``alloc_fac_nodes`` slack: only the
    prefix ``[0, ispl[nlevels])`` is live and the tail is uninitialised. The
    handler must validate capacity, not an exact buffer length (this is what a
    real ``build_tree_hierarchy`` hands over)."""
    n = 96
    rng = np.random.default_rng(23)
    pos = jnp.asarray(rng.uniform(0.0, BOX, size=(n, 3)))
    centers = np.linspace(0.05, 0.9, 4)
    planes = grouped_planes(n)

    ref_work, ref_counts, ref_cap = _traverse(pos, planes, r_max=0.2)
    ref = _forward(pos, ref_work, ref_cap, centers=centers, r_max=0.2,
                   temperature=0.05)

    padded = dict(planes)
    for key in ("n2n", "n2l"):
        filler = np.full(64, -999999, dtype=np.int32)
        padded[key] = jnp.asarray(np.concatenate([np.asarray(planes[key]), filler]))
    work, counts, cap = _traverse(pos, padded, r_max=0.2)
    got = _forward(pos, work, cap, centers=centers, r_max=0.2, temperature=0.05)

    assert cap == ref_cap, "capacity must be derived from ispl, not the buffer"
    assert int(counts[0]) == int(ref_counts[0])
    np.testing.assert_array_equal(np.asarray(work), np.asarray(ref_work))
    np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=1e-12,
                               atol=0.0)


def test_cuda_traverse_source_has_no_host_syncs():
    """A3b gate: the CUDA traversal must stay GPU-resident.

    The plane metadata, node counts and root plane are derived by a device
    kernel, so the handler must not contain a device-to-host copy or a stream
    synchronisation.  It also must not advertise command-buffer compatibility
    while it allocates per-call scratch with ``cudaMallocAsync`` (JAX cannot
    capture that yet).
    """
    from pathlib import Path

    src = Path(__file__).resolve().parents[1] / "src" / "cuda" / "jzradius_traverse.cu"
    text = src.read_text()
    assert "cudaMemcpyDeviceToHost" not in text
    assert "cudaStreamSynchronize" not in text
    assert "kCmdBufferCompatible" not in text


def _rect_mic(delta, box):
    box = np.asarray(box, dtype=np.float64)
    d = np.asarray(delta, dtype=np.float64)
    out = d.copy()
    for k in range(3):
        if box[k] > 0.0:
            out[..., k] = d[..., k] - box[k] * np.round(d[..., k] / box[k])
    return out


def _rect_covered_pairs(work, counts, n_max):
    from jzradius.traversal import unpack_work_items

    n_work = int(np.asarray(counts)[0])
    rects = unpack_work_items(np.asarray(work)[:n_work], n_max)
    covered = np.zeros((n_max, n_max), dtype=bool)
    for q0, q1, s0, s1 in rects:
        covered[int(q0):int(q1), int(s0):int(s1)] = True
    return covered


def test_traverse_rectangular_box_prunes_per_axis():
    """Rectangular periodic lower bounds must wrap each axis independently."""
    box = np.array([1.0, 0.7, 0.4], dtype=np.float64)
    r_max = 0.06
    # 16 leaves of 4 particles.  Leaf 0 and leaf 15 are across the periodic
    # boundary in x and z, so a kernel using one scalar side misses them.
    centers = []
    for ix in range(4):
        for iy in range(2):
            for iz in range(2):
                centers.append(
                    np.array([
                        (ix + 0.5) / 4.0 * box[0],
                        (iy + 0.5) / 2.0 * box[1],
                        (iz + 0.5) / 2.0 * box[2],
                    ])
                )
    centers[0] = np.array([0.01, 0.01, 0.01])
    centers[-1] = np.array([0.99, 0.01, 0.39])
    rng = np.random.default_rng(23)
    pos_np = np.concatenate(
        [c + rng.normal(scale=0.003, size=(4, 3)) for c in centers], axis=0
    ) % box
    n = pos_np.shape[0]
    planes = grouped_planes(n, leaf_size=4, fanout=4)
    prune_tol = 16.0 * np.finfo(np.float64).eps * float(np.max(box))
    work, counts = ffi.traverse(
        planes["n2n"],
        planes["n2n_ispl"],
        planes["n2l"],
        planes["n2l_ispl"],
        jnp.asarray(pos_np),
        work_cap=max(4096, 32 * planes["n_nodes"]),
        self_query=True,
        unique_pairs=True,
        r_max=r_max,
        prune_tol=prune_tol,
        boxsize=box,
    )
    counts_np = np.asarray(counts)
    assert int(counts_np[1]) == 0  # no overflow
    covered = _rect_covered_pairs(work, counts, n)
    assert covered.shape == (n, n)
    # The boundary pair is wrapped in both x and z by a short distance.
    d = _rect_mic(pos_np[0] - pos_np[-1], box)
    assert np.linalg.norm(d) < r_max
    assert covered[0, n - 1] or covered[n - 1, 0]
    # Every pair whose per-axis minimum-image distance is within r_max must
    # be inside at least one emitted leaf rectangle.
    for i in range(n):
        for j in range(i + 1, n):
            dij = np.linalg.norm(_rect_mic(pos_np[i] - pos_np[j], box))
            if dij < r_max:
                assert covered[i, j] or covered[j, i], (i, j, dij)


def test_traverse_rectangular_box_accepts_aperiodic_axis():
    box = np.array([1.0, 0.7, 0.0], dtype=np.float64)  # z is not periodic
    n = 32
    pos_np = np.random.default_rng(29).uniform(0.0, [1.0, 0.7, 0.0], size=(n, 3))
    pos_np[:, 2] = np.linspace(0.0, 0.9, n)
    r_max = 0.12
    planes = grouped_planes(n, leaf_size=4, fanout=4)
    work, counts = ffi.traverse(
        planes["n2n"],
        planes["n2n_ispl"],
        planes["n2l"],
        planes["n2l_ispl"],
        jnp.asarray(pos_np),
        work_cap=4096,
        self_query=True,
        unique_pairs=True,
        r_max=r_max,
        prune_tol=1e-12,
        boxsize=box,
    )
    assert int(np.asarray(counts)[1]) == 0
    covered = _rect_covered_pairs(work, counts, n)
    for i in range(n):
        for j in range(i + 1, n):
            d = _rect_mic(pos_np[i] - pos_np[j], box)
            if np.linalg.norm(d) < r_max:
                assert covered[i, j] or covered[j, i], (i, j)
