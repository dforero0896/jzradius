"""Rectangular periodic boxes (PLAN_NEXT_STEPS M9.3).

The oracle is cucount only.  Every kernel test uses the same C++/CUDA math, so
this module runs on either the CPU mirror or a GPU.
"""

from __future__ import annotations

import numpy as np
import pytest
import jax
import jax.numpy as jnp

from jzradius import radius_softmax_histogram
from jzradius.types import BinAttrs, MeshAttrs, Particles, count2

pytestmark = pytest.mark.unit

BOX = (100.0, 60.0, 40.0)


def _cucount():
    pytest.importorskip("cucount.jax")
    import cucount.jax as cj

    return cj


def _pos(n, box, seed):
    rng = np.random.default_rng(seed)
    return rng.uniform(0.0, np.asarray(box, dtype=np.float64), size=(n, 3)), \
        rng.uniform(0.5, 1.5, size=(n,))


def _ours_s(pos, pos_s, edges, wq, ws, *, los="z", boxsize=BOX,
            self_query=True, periodic=True, ells=None, leaf_size=8):
    kw = dict(
        bin_edges=edges,
        boxsize=boxsize,
        periodic=periodic,
        r_max=float(edges[-1]),
        weights_query=jnp.asarray(wq),
        weights_source=jnp.asarray(ws),
        self_query=self_query,
        mode="hard",
        los=los,
        leaf_size=leaf_size,
    )
    if ells is not None:
        kw["ells"] = ells
    return np.asarray(
        radius_softmax_histogram(
            jnp.asarray(pos), jnp.asarray(pos_s), **kw
        )
    )


def _cucount_count2(pos, pos_s, battrs, wq, ws, boxsize=BOX, periodic=True):
    cj = _cucount()
    q = cj.Particles(positions=jnp.asarray(pos), weights=jnp.asarray(wq))
    s = cj.Particles(positions=jnp.asarray(pos_s), weights=jnp.asarray(ws))
    m = cj.MeshAttrs(q, s, boxsize=np.asarray(boxsize, dtype=np.float64),
                     battrs=battrs, periodic=periodic)
    return np.asarray(cj.count2(q, s, battrs=battrs, mattrs=m)["weight"])


@pytest.mark.parametrize("los", ["z", "midpoint", "endpoint"])
def test_hard_s_rectangular_matches_cucount(los):
    pos, w = _pos(150, BOX, 11)
    edges = np.linspace(0.5, 15.0, 8)
    got = _ours_s(pos, pos, edges, w, w, los=los)
    ref = _cucount_count2(pos, pos, _cucount().BinAttrs(s=edges), w, w)
    assert got.shape == (edges.size - 1,)
    np.testing.assert_allclose(2.0 * got, ref, rtol=1e-12, atol=1e-10)


@pytest.mark.parametrize("los", ["x", "y", "midpoint"])
def test_hard_multipoles_rectangular_matches_cucount(los):
    pos, w = _pos(140, BOX, 12)
    edges = np.linspace(0.5, 15.0, 7)
    got = _ours_s(pos, pos, edges, w, w, los=los, ells=(0, 2, 4))
    ref = _cucount_count2(
        pos, pos,
        _cucount().BinAttrs(s=edges, pole=((0, 2, 4), los)), w, w,
    )
    np.testing.assert_allclose(2.0 * got, ref, rtol=1e-11, atol=1e-9)


def test_hard_cross_rectangular_matches_cucount():
    pos, w = _pos(110, BOX, 13)
    pos_s, ws = _pos(125, BOX, 14)
    edges = np.linspace(0.5, 15.0, 7)
    got = _ours_s(pos, pos_s, edges, w, ws, self_query=False)
    ref = _cucount_count2(pos, pos_s, _cucount().BinAttrs(s=edges), w, ws)
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-10)


def test_hard_s_nonperiodic_rectangular_matches_cucount():
    pos, w = _pos(120, BOX, 15)
    edges = np.linspace(0.5, 20.0, 7)
    got = _ours_s(pos, pos, edges, w, w, periodic=False, boxsize=BOX)
    ref = _cucount_count2(pos, pos, _cucount().BinAttrs(s=edges), w, w, periodic=False)
    np.testing.assert_allclose(2.0 * got, ref, rtol=1e-12, atol=1e-10)


@pytest.mark.parametrize("los", ["z", "midpoint"])
def test_rp_pi_rectangular_matches_cucount(los):
    pos, w = _pos(120, BOX, 16)
    rp = np.linspace(0.5, 10.0, 6)
    pi = np.linspace(-16.0, 16.0, 11)
    got = np.asarray(
        radius_softmax_histogram(
            jnp.asarray(pos), bin_edges=rp, bin_edges2=pi,
            binning="rp_pi", boxsize=BOX, mode="hard", los=los,
            weights_query=jnp.asarray(w), weights_source=jnp.asarray(w),
            self_query=True, pair_convention="unique", leaf_size=8,
        )
    )
    b = _cucount().BinAttrs(rp=(rp, los), pi=(pi, los))
    ref = _cucount_count2(pos, pos, b, w, w)
    assert got.shape == (rp.size - 1, pi.size - 1)
    np.testing.assert_allclose(2.0 * got, ref, rtol=1e-11, atol=1e-9)


def test_s_mu_rectangular_matches_cucount():
    pos, w = _pos(110, BOX, 17)
    s = np.linspace(0.5, 15.0, 6)
    mu = np.linspace(-1.0, 1.0, 7)
    got = np.asarray(
        radius_softmax_histogram(
            jnp.asarray(pos), bin_edges=s, bin_edges2=mu,
            binning="s_mu", boxsize=BOX, mode="hard", los="z",
            weights_query=jnp.asarray(w), weights_source=jnp.asarray(w),
            self_query=True, pair_convention="unique", leaf_size=8,
        )
    )
    ref = _cucount_count2(
        pos, pos, _cucount().BinAttrs(s=s, mu=(mu, "z")), w, w
    )
    np.testing.assert_allclose(2.0 * got, ref, rtol=1e-11, atol=1e-9)


def test_soft_gaussian_rectangular_weight_and_position_gradients():
    pos, w = _pos(30, BOX, 18)
    edges = np.linspace(1.0, 12.0, 5)
    w = jnp.asarray(w)

    def loss(x, ww):
        h = radius_softmax_histogram(
            x, bin_edges=edges, boxsize=BOX, mode="gaussian",
            temperature=2.0, weights_query=ww, weights_source=ww,
            self_query=True, pair_convention="unique", leaf_size=8,
        )
        return jnp.sum(h * h)

    gx, gw = jax.grad(loss, argnums=(0, 1))(jnp.asarray(pos), w)
    eps = 1e-6
    rng = np.random.default_rng(19)
    d = rng.normal(size=pos.shape)
    fd = (
        float(loss(jnp.asarray(pos + eps * d), w))
        - float(loss(jnp.asarray(pos - eps * d), w))
    ) / (2 * eps)
    assert np.isclose(float(jnp.sum(gx * d)), fd, rtol=1e-5, atol=1e-5)
    gwp = rng.normal(size=w.shape)
    fw = (
        float(loss(jnp.asarray(pos), w + eps * gwp))
        - float(loss(jnp.asarray(pos), w - eps * gwp))
    ) / (2 * eps)
    assert np.isclose(float(jnp.sum(gw * gwp)), fw, rtol=1e-5, atol=1e-5)


def test_float32_rectangular_parity():
    pos, w = _pos(100, BOX, 20)
    edges = np.linspace(0.5, 15.0, 6)
    pos32 = jnp.asarray(pos, dtype=jnp.float32)
    w32 = jnp.asarray(w, dtype=jnp.float32)
    got = np.asarray(
        radius_softmax_histogram(
            pos32, bin_edges=edges, boxsize=BOX, mode="hard",
            weights_query=w32, weights_source=w32, self_query=True,
            leaf_size=8,
        ),
        dtype=np.float64,
    )
    ref = _cucount_count2(
        np.asarray(pos32, dtype=np.float64), np.asarray(pos32, dtype=np.float64),
        _cucount().BinAttrs(s=edges), np.asarray(w32, dtype=np.float64),
        np.asarray(w32, dtype=np.float64),
    ) / 2.0
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)


def test_rectangular_box_validation_and_frontend():
    pos, _ = _pos(40, BOX, 21)
    # r_max >= min(boxsize)/2 is valid: cucount always uses the minimum-image
    # separation per ordered pair and never enumerates extra lattice images.
    h = radius_softmax_histogram(
        jnp.asarray(pos), bin_edges=np.array([0.5, 20.5]),
        boxsize=BOX, mode="hard",
    )
    assert np.asarray(h).shape == (1,)
    # non-periodic: no wrap, also accepted
    h = radius_softmax_histogram(
        jnp.asarray(pos), bin_edges=np.array([0.5, 20.5]),
        boxsize=BOX, periodic=False, mode="hard",
    )
    assert np.asarray(h).shape == (1,)
    # types frontend accepts and forwards the rectangular geometry
    p = Particles(positions=jnp.asarray(pos))
    b = BinAttrs(s=np.linspace(0.5, 10.0, 5))
    c = count2(p, battrs=b, mattrs=MeshAttrs(boxsize=BOX))["weight"]
    assert np.asarray(c.values("counts")).shape == (4,)
