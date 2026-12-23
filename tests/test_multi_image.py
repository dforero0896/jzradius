"""Minimum-image convention beyond ``r_max >= L/2`` (M9.4-M9.5).

The cucount probe recorded in ``docs/discrepancies.md`` (D033) established the
oracle convention: every ordered pair contributes exactly once, at its
minimum-image separation, and no extra lattice images are enumerated even when
``r_max >= L/2``.  Self-correlations use cucount's ordered count; jzradius's
``pair_convention="unique"`` returns half of it.
"""

from __future__ import annotations

import numpy as np
import pytest
import jax.numpy as jnp

from jzradius import radius_softmax_histogram

pytestmark = pytest.mark.unit

GLOBAL_BOX = 2.0
RECT_BOX = (2.0, 1.4, 3.0)
BOXES = [GLOBAL_BOX, RECT_BOX]
# Cubic L=2 has half-diagonal sqrt(3) ~= 1.732; rectangular (2,1.4,3) has
# sqrt(1 + 0.49 + 2.25) ~= 1.934.  These edges reach past both half-diagonals
# (and well past the smallest half-side 0.7), exercising the whole regime.
EDGES = np.array([0.05, 0.4, 0.8, 1.2, 1.55, 1.9, 2.2])


def _cucount():
    pytest.importorskip("cucount.jax")
    import cucount.jax as cj

    return cj


def _pos(n, box, seed):
    box_arr = np.asarray(box, dtype=np.float64)
    if box_arr.ndim == 0:
        box_arr = np.full(3, float(box_arr), dtype=np.float64)
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0.0, box_arr, size=(n, 3))
    w = rng.uniform(0.5, 1.5, size=n)
    return pos, w


def _ours(pos, pos_s, edges, wq, ws, box, *, self_query, los="z", ells=None,
          periodic=True):
    kw = dict(
        bin_edges=edges,
        boxsize=box,
        periodic=periodic,
        r_max=float(edges[-1]),
        weights_query=jnp.asarray(wq),
        weights_source=jnp.asarray(ws),
        self_query=self_query,
        mode="hard",
        los=los,
        leaf_size=8,
    )
    if ells is not None:
        kw["ells"] = ells
    return np.asarray(
        radius_softmax_histogram(jnp.asarray(pos), jnp.asarray(pos_s), **kw)
    )


def _cucount_count2(pos, pos_s, edges, wq, ws, box, *, battrs=None,
                    periodic=True):
    cj = _cucount()
    q = cj.Particles(positions=jnp.asarray(pos), weights=jnp.asarray(wq))
    s = cj.Particles(positions=jnp.asarray(pos_s), weights=jnp.asarray(ws))
    if battrs is None:
        battrs = cj.BinAttrs(s=np.asarray(edges))
    m = cj.MeshAttrs(
        q, s, boxsize=np.asarray(box, dtype=np.float64), battrs=battrs,
        periodic=periodic,
    )
    return np.asarray(cj.count2(q, s, battrs=battrs, mattrs=m)["weight"])


def _half_side(box):
    box_arr = np.asarray(box, dtype=np.float64)
    if box_arr.ndim == 0:
        box_arr = np.full(3, float(box_arr), dtype=np.float64)
    return 0.5 * float(np.min(box_arr))


@pytest.mark.parametrize("box", BOXES)
def test_hard_s_above_half_box_cross_matches_cucount(box):
    pos, w = _pos(80, box, 31)
    pos_s, ws = _pos(70, box, 32)
    got = _ours(pos, pos_s, EDGES, w, ws, box, self_query=False)
    ref = _cucount_count2(pos, pos_s, EDGES, w, ws, box)
    assert np.any(ref[0.5 * (EDGES[:-1] + EDGES[1:]) > _half_side(box)] != 0.0)
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-10)


@pytest.mark.parametrize("box", BOXES)
def test_hard_s_above_half_box_self_ordered_factor_matches_cucount(box):
    pos, w = _pos(80, box, 33)
    got = _ours(pos, pos, EDGES, w, w, box, self_query=True)
    ref = _cucount_count2(pos, pos, EDGES, w, w, box)
    assert np.any(ref[0.5 * (EDGES[:-1] + EDGES[1:]) > _half_side(box)] != 0.0)
    np.testing.assert_allclose(2.0 * got, ref, rtol=1e-12, atol=1e-10)


def test_self_only_minimum_image_and_no_extra_images():
    # Two particles at separation 0.6 in an L=2 box: only the minimum image
    # (0.6) is counted.  The next images (1.4, 2.6) and self-images i == i+nL
    # (2.0, ...) are not enumerated even though r_max = 3.1 exceeds them all.
    edges = np.array([0.05, 0.5, 0.9, 1.3, 1.7, 2.1, 2.5, 3.1])
    pos = np.array([[0.1, 0.1, 0.1], [0.7, 0.1, 0.1]])
    w = np.ones(2)
    got = _ours(pos, pos, edges, w, w, 2.0, self_query=True)
    ref = _cucount_count2(pos, pos, edges, w, w, 2.0)
    np.testing.assert_allclose(2.0 * got, ref, rtol=0, atol=1e-12)
    expected = np.zeros(edges.size - 1)
    expected[1] = 1.0  # unique pair at r=0.6 in [0.5, 0.9)
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("box", BOXES)
@pytest.mark.parametrize("los", ["z", "midpoint"])
def test_multipoles_above_half_box_match_cucount(box, los):
    pos, w = _pos(75, box, 34)
    ells = (0, 1, 2)
    got = _ours(pos, pos, EDGES, w, w, box, self_query=True, los=los,
                ells=ells)
    battrs = _cucount().BinAttrs(s=EDGES, pole=(ells, los))
    ref = _cucount_count2(pos, pos, EDGES, w, w, box, battrs=battrs)
    np.testing.assert_allclose(2.0 * got, ref, rtol=1e-11, atol=1e-9)


def test_float32_above_half_box_parity():
    pos, w = _pos(70, RECT_BOX, 35)
    pos32 = np.asarray(pos, dtype=np.float32)
    w32 = np.asarray(w, dtype=np.float32)
    got = np.asarray(
        radius_softmax_histogram(
            jnp.asarray(pos32), bin_edges=EDGES, boxsize=RECT_BOX,
            r_max=float(EDGES[-1]), mode="hard",
            weights_query=jnp.asarray(w32), weights_source=jnp.asarray(w32),
            self_query=True, leaf_size=8,
        ),
        dtype=np.float64,
    )
    ref = _cucount_count2(
        np.asarray(pos32, dtype=np.float64), np.asarray(pos32, dtype=np.float64),
        EDGES, np.asarray(w32, dtype=np.float64),
        np.asarray(w32, dtype=np.float64), RECT_BOX,
    )
    np.testing.assert_allclose(2.0 * got, ref, rtol=1e-5, atol=1e-5)
