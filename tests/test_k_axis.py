"""Hard ``(s, k) + pole`` counts (M10.2).

The oracle is cucount's raw ``count2`` kernel (``cucount.types.count2`` does
not subtract self pairs for a ``k`` axis).  The ``k`` axis uses cucount's
spherical-Bessel convention: an explicit array of wavenumber values, the
``(-1)**(ell/2)`` factor, and even orders ``0, 2, 4``.
"""

from __future__ import annotations

import numpy as np
import pytest
import jax
import jax.numpy as jnp

from jzradius import radius_softmax_histogram
from jzradius.errors import RadiusConfigError
from jzradius.types import BinAttrs, MeshAttrs, Particles, count2, count2_soft

pytestmark = pytest.mark.unit

BOX = (100.0, 80.0, 60.0)
S_EDGES = np.linspace(0.5, 18.0, 7)
K_VALUES = np.linspace(0.01, 0.35, 5)


def _cucount():
    pytest.importorskip("cucount.jax")
    import cucount.jax as cj

    return cj


def _pos(n, seed, *, clustered=False, box=BOX, dtype=np.float64):
    rng = np.random.default_rng(seed)
    if clustered:
        centers = rng.uniform(0.0, np.asarray(box), size=(max(1, n // 24), 3))
        labels = rng.integers(0, centers.shape[0], size=n)
        pos = np.mod(centers[labels] + rng.normal(scale=0.03 * np.asarray(box),
                                                   size=(n, 3)),
                     np.asarray(box))
    else:
        pos = rng.uniform(0.0, np.asarray(box), size=(n, 3))
    w = rng.uniform(0.5, 1.5, size=n)
    return np.asarray(pos, dtype=dtype), np.asarray(w, dtype=dtype)


def _ours(pos, pos_s, *, wq, ws, self_query, los="z", ells=(0, 2, 4),
          k=K_VALUES, edges=S_EDGES):
    kw = dict(
        bin_edges=edges,
        bin_edges2=k,
        binning="s_k",
        mode="hard",
        ells=ells,
        los=los,
        boxsize=BOX,
        r_max=float(edges[-1]),
        weights_query=jnp.asarray(wq),
        weights_source=jnp.asarray(ws),
        self_query=self_query,
        pair_convention="unique",
        leaf_size=8,
    )
    return np.asarray(radius_softmax_histogram(
        jnp.asarray(pos), jnp.asarray(pos_s), **kw
    ))


def _cucount_raw(pos, pos_s, *, wq, ws, los="z", ells=(0, 2, 4), k=K_VALUES,
                 edges=S_EDGES, periodic=True):
    cj = _cucount()
    q = cj.Particles(positions=jnp.asarray(pos), weights=jnp.asarray(wq))
    s = cj.Particles(positions=jnp.asarray(pos_s), weights=jnp.asarray(ws))
    battrs = cj.BinAttrs(s=np.asarray(edges), k=np.asarray(k),
                         pole=(np.asarray(ells), los))
    m = cj.MeshAttrs(q, s, boxsize=np.asarray(BOX, dtype=np.float64),
                     battrs=battrs, periodic=periodic)
    return np.asarray(cj.count2(q, s, battrs=battrs, mattrs=m)["weight"])


@pytest.mark.parametrize("clustered", [False, True])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_cross_s_k_matches_cucount(clustered, dtype):
    pos, w = _pos(45, 51, clustered=clustered, dtype=dtype)
    pos_s, ws = _pos(38, 52, clustered=clustered, dtype=dtype)
    got = _ours(pos, pos_s, wq=w, ws=ws, self_query=False)
    ref = _cucount_raw(pos.astype(np.float64), pos_s.astype(np.float64),
                       wq=w.astype(np.float64), ws=ws.astype(np.float64))
    # cucount's j2 closed form loses precision near its x = 0.1 series cutoff;
    # summed multipoles that cancel to ~1e-6 carry ~1e-8 oracle noise.
    atol = 1e-4 if dtype is np.float32 else 5e-8
    rtol = 2e-4 if dtype is np.float32 else 1e-8
    assert got.shape == (S_EDGES.size - 1, K_VALUES.size, 3)
    np.testing.assert_allclose(got, ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize("los", ["x", "y", "z", "midpoint", "firstpoint",
                                 "endpoint"])
def test_self_s_k_all_los_matches_cucount(los):
    pos, w = _pos(42, 53, clustered=True)
    got = _ours(pos, pos, wq=w, ws=w, self_query=True, los=los)
    ref = _cucount_raw(pos, pos, wq=w, ws=w, los=los)
    # jzradius counts unordered self pairs once; cucount reports ordered pairs.
    # Same j2 closed-form cancellation tolerance as the cross test;
    # the raw binned multipoles cancel to tiny values at small k.
    np.testing.assert_allclose(2.0 * got, ref, rtol=1e-8, atol=5e-8)


def test_single_pole_k_shape_and_squeeze():
    pos, w = _pos(35, 54)
    got = _ours(pos, pos, wq=w, ws=w, self_query=True, ells=(2,))
    ref = _cucount_raw(pos, pos, wq=w, ws=w, ells=(2,))[..., 0]
    assert got.shape == (S_EDGES.size - 1, K_VALUES.size)
    np.testing.assert_allclose(2.0 * got, ref, rtol=1e-8, atol=5e-8)


def test_float32_self_matches_cucount():
    pos, w = _pos(40, 55, dtype=np.float32)
    got = _ours(pos, pos, wq=w, ws=w, self_query=True)
    ref = _cucount_raw(pos.astype(np.float64), pos.astype(np.float64),
                       wq=w.astype(np.float64), ws=w.astype(np.float64))
    np.testing.assert_allclose(2.0 * got.astype(np.float64), ref,
                               rtol=2e-4, atol=2e-4)


def test_boundary_zero_and_large_kr_cover_bessel_branches():
    # Tiny separations hit the x < 0.1 series; large k*r hits the closed forms.
    # Cross counts keep every pair non-diagonal, so no zero-separation pair
    # needs a self-profile subtraction.
    pos = np.array([[10.0, 10.0, 10.0], [10.02, 10.0, 10.0],
                    [49.0, 40.0, 30.0]])
    pos_s = np.array([[10.001, 10.0, 10.0], [10.03, 10.0, 10.0],
                      [49.001, 40.0, 30.0]])
    w = np.array([2.0, 0.5, 1.25])
    k = np.array([0.0, 0.001, 0.1, 5.0, 40.0])
    edges = np.array([0.0, 0.005, 0.035, 20.0, 80.0])
    got = _ours(pos, pos_s, wq=w, ws=w, self_query=False, k=k, edges=edges)
    ref = _cucount_raw(pos, pos_s, wq=w, ws=w, k=k, edges=edges)
    np.testing.assert_allclose(got, ref, rtol=1e-9, atol=1e-10)


def test_frontend_count2_s_k_is_count2poles():
    lsstypes = pytest.importorskip("lsstypes")
    pos, w = _pos(30, 56)
    # Minimum edge above zero avoids self pairs, so raw cucount is the exact
    # ordered-count oracle for the frontend wrapper too.
    p = Particles(positions=pos, weights=w)
    b = BinAttrs(s=S_EDGES, k=K_VALUES, pole=((0, 2, 4), "z"))
    m = MeshAttrs(boxsize=BOX, battrs=b)
    c = count2(p, battrs=b, mattrs=m)["weight"]
    assert isinstance(c, lsstypes.Count2Poles)
    assert len(c.ells) == 3
    ref = _cucount_raw(pos, pos, wq=w, ws=w)
    for ill, ell in enumerate(c.ells):
        pole = c.get(ells=ell)
        np.testing.assert_allclose(np.asarray(pole.values("counts")),
                                   ref[:, :, ill], rtol=1e-9, atol=1e-9)
    pole0 = c.get(ells=0)
    np.testing.assert_allclose(pole0.attrs["wsum"][0], np.sum(w), rtol=1e-12)
    assert list(pole0.coords()) == ["s", "k"]
    np.testing.assert_allclose(pole0.coords("k"), K_VALUES)
    np.testing.assert_allclose(pole0.k, K_VALUES)
    np.testing.assert_allclose(
        pole0.edges("s"),
        np.stack([S_EDGES[:-1], S_EDGES[1:]], axis=-1),
    )


def test_k_weight_and_position_gradients_match_finite_difference():
    pos, w = _pos(12, 57)
    x = jnp.asarray(pos)
    ww = jnp.asarray(w)

    def loss(x_, w_):
        h = radius_softmax_histogram(
            x_, bin_centers=None, bin_edges=S_EDGES, bin_edges2=K_VALUES,
            binning="s_k", mode="hard", ells=(0, 2, 4), los="z",
            boxsize=BOX, r_max=float(S_EDGES[-1]),
            weights_query=w_, weights_source=w_, self_query=True,
            pair_convention="unique", leaf_size=8,
        )
        return jnp.sum(h * h)

    gx, gw = jax.grad(loss, argnums=(0, 1))(x, ww)
    rng = np.random.default_rng(58)
    dx = rng.normal(size=pos.shape)
    dw = rng.normal(size=w.shape)
    eps = 1e-6
    fdx = (float(loss(x + eps * dx, ww)) -
           float(loss(x - eps * dx, ww))) / (2 * eps)
    fdw = (float(loss(x, ww + eps * dw)) -
           float(loss(x, ww - eps * dw))) / (2 * eps)
    assert np.isclose(float(jnp.sum(gx * dx)), fdx, rtol=2e-5, atol=1e-5)
    assert np.isclose(float(jnp.sum(gw * dw)), fdw, rtol=2e-5, atol=1e-5)


def test_k_validation_and_unsupported_orders():
    edge = np.array([0.5, 1.0, 2.0])
    k = np.array([0.1, 0.2])
    with pytest.raises(RadiusConfigError, match="requires pole"):
        BinAttrs(s=edge, k=k)
    with pytest.raises(RadiusConfigError, match="second axis"):
        BinAttrs(k=k, pole=((0, 2), "z"))
    with pytest.raises(RadiusConfigError, match="strictly increasing"):
        BinAttrs(s=edge, k=np.array([0.2, 0.1]), pole=((0, 2), "z"))
    with pytest.raises(RadiusConfigError, match="non-negative"):
        BinAttrs(s=edge, k=np.array([-0.1, 0.2]), pole=((0, 2), "z"))
    with pytest.raises(NotImplementedError, match="0, 2 and 4"):
        BinAttrs(s=edge, k=k, pole=((0, 6), "z"))
    with pytest.raises(RadiusConfigError, match="cannot be combined"):
        BinAttrs(s=edge, k=k, mu=(edge, "z"), pole=((0, 2), "z"))

    pos, w = _pos(20, 59)
    p = Particles(positions=pos, weights=w)
    b = BinAttrs(s=edge, k=k, pole=((0, 2), "z"))
    m = MeshAttrs(boxsize=BOX, battrs=b)
    with pytest.raises(NotImplementedError):
        count2_soft(p, battrs=b, mattrs=m)
    with pytest.raises(NotImplementedError):
        radius_softmax_histogram(
            jnp.asarray(pos), bin_edges=edge, bin_edges2=k, binning="s_k",
            mode="gaussian", ells=(0, 2), boxsize=BOX,
        )
    with pytest.raises(RadiusConfigError, match="k values"):
        radius_softmax_histogram(
            jnp.asarray(pos), bin_edges=edge, bin_edges2=np.array([0.2, 0.1]),
            binning="s_k", mode="hard", ells=(0, 2), boxsize=BOX,
        )
    with pytest.raises(RadiusConfigError, match="bin_edges2"):
        radius_softmax_histogram(
            jnp.asarray(pos), bin_edges=edge, binning="s_k", mode="hard",
            ells=(0, 2), boxsize=BOX,
        )
