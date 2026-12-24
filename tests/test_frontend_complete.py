"""Frontend completion (PLAN_MULTIPOLES.md M8): ``(s, mu)``, selections, sky.

Numeric validation uses cucount as the only external oracle (brute force is
never an oracle); the FAST/frontend checks additionally compare the shim with
the raw jzradius call it wraps.  The same C++ source backs the CUDA and CPU
targets, so this module runs on either backend.
"""

import numpy as np
import pytest
import jax
import jax.numpy as jnp

from jzradius import radius_softmax_histogram
from jzradius.config import RadiusConfigError
from jzradius.types import (
    BinAttrs,
    MeshAttrs,
    Particles,
    SelectionAttrs,
    count2,
    count2_soft,
)

pytestmark = pytest.mark.unit

LOS = ("x", "y", "z", "midpoint", "firstpoint", "endpoint")


def _cucount():
    pytest.importorskip("cucount.jax")
    import cucount.jax as cj

    return cj


def _setup(n, boxsize, seed, cross=False, unit=False):
    rng = np.random.default_rng(seed)
    if unit:
        pos = rng.normal(size=(n, 3))
        pos /= np.linalg.norm(pos, axis=1, keepdims=True)
    else:
        pos = rng.uniform(0.0, boxsize, size=(n, 3))
    w = rng.uniform(0.5, 1.5, size=(n,))
    s_edges = np.linspace(0.02 * boxsize, 0.35 * boxsize, 7)
    mu_edges = np.linspace(-1.0, 1.0, 9)
    if not cross:
        return pos, pos, s_edges, mu_edges, w, w
    if unit:
        pos_s = rng.normal(size=(n + 5, 3))
        pos_s /= np.linalg.norm(pos_s, axis=1, keepdims=True)
    else:
        pos_s = rng.uniform(0.0, boxsize, size=(n + 5, 3))
    w_s = rng.uniform(0.5, 1.5, size=(n + 5,))
    return pos, pos_s, s_edges, mu_edges, w, w_s


def _ours_smu(pos, pos_s, s_edges, mu_edges, wq, ws, los, boxsize,
              self_query=True, periodic=True):
    return np.asarray(
        radius_softmax_histogram(
            jnp.asarray(pos),
            jnp.asarray(pos_s),
            bin_edges=s_edges,
            bin_edges2=mu_edges,
            binning="s_mu",
            boxsize=boxsize,
            periodic=periodic,
            weights_query=jnp.asarray(wq),
            weights_source=jnp.asarray(ws),
            self_query=self_query,
            mode="hard",
            los=los,
            leaf_size=8,
        )
    )


def _cucount_smu(pos, pos_s, s_edges, mu_edges, wq, ws, los, boxsize,
                 periodic=True):
    cj = _cucount()
    q = cj.Particles(positions=jnp.asarray(pos), weights=jnp.asarray(wq))
    s = cj.Particles(positions=jnp.asarray(pos_s), weights=jnp.asarray(ws))
    battrs = cj.BinAttrs(s=s_edges, mu=(mu_edges, los))
    mattrs = cj.MeshAttrs(q, s, boxsize=boxsize, battrs=battrs,
                          periodic=periodic)
    return np.asarray(cj.count2(q, s, battrs=battrs, mattrs=mattrs)["weight"])


@pytest.mark.parametrize("los", LOS)
def test_self_s_mu_matches_cucount(los):
    boxsize = 100.0
    pos, _, s_edges, mu_edges, w, _ = _setup(140, boxsize, 31)
    got = _ours_smu(pos, pos, s_edges, mu_edges, w, w, los, boxsize)
    assert got.shape == (s_edges.size - 1, mu_edges.size - 1)
    ref = _cucount_smu(pos, pos, s_edges, mu_edges, w, w, los, boxsize)
    np.testing.assert_allclose(2.0 * got, ref, rtol=1e-12, atol=1e-9)


@pytest.mark.parametrize("los", ("z", "midpoint", "endpoint"))
def test_cross_s_mu_matches_cucount(los):
    boxsize = 90.0
    pos, pos_s, s_edges, mu_edges, w, w_s = _setup(110, boxsize, 32,
                                                    cross=True)
    got = _ours_smu(pos, pos_s, s_edges, mu_edges, w, w_s, los, boxsize,
                    self_query=False)
    ref = _cucount_smu(pos, pos_s, s_edges, mu_edges, w, w_s, los, boxsize)
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-9)


def test_s_mu_nonperiodic_matches_cucount():
    boxsize = 100.0
    pos, _, s_edges, mu_edges, w, _ = _setup(120, boxsize, 33)
    got = _ours_smu(pos, pos, s_edges, mu_edges, w, w, "midpoint", boxsize,
                    periodic=False)
    ref = _cucount_smu(pos, pos, s_edges, mu_edges, w, w, "midpoint",
                       boxsize, periodic=False)
    np.testing.assert_allclose(2.0 * got, ref, rtol=1e-12, atol=1e-9)


@pytest.mark.parametrize("self_query", (True, False))
def test_s_mu_marginal_is_the_hard_s_count(self_query):
    boxsize = 80.0
    pos, pos_s, s_edges, mu_edges, w, w_s = _setup(
        100, boxsize, 34, cross=not self_query
    )
    smu = _ours_smu(pos, pos_s, s_edges, mu_edges, w, w_s, "z", boxsize,
                    self_query=self_query)
    hard = np.asarray(
        radius_softmax_histogram(
            jnp.asarray(pos),
            jnp.asarray(pos_s),
            bin_edges=s_edges,
            boxsize=boxsize,
            weights_query=jnp.asarray(w),
            weights_source=jnp.asarray(w_s),
            self_query=self_query,
            mode="hard",
            leaf_size=8,
        )
    )
    np.testing.assert_allclose(smu.sum(axis=1), hard, rtol=1e-13, atol=1e-10)


def test_s_mu_weight_gradients_match_finite_differences():
    boxsize = 70.0
    pos, pos_s, s_edges, mu_edges, w, w_s = _setup(70, boxsize, 35,
                                                    cross=True)
    rng = np.random.default_rng(36)
    coeff = rng.normal(size=(s_edges.size - 1, mu_edges.size - 1))
    dq = rng.normal(size=w.shape)
    ds = rng.normal(size=w_s.shape)

    def loss(wq, ws):
        h = radius_softmax_histogram(
            jnp.asarray(pos),
            jnp.asarray(pos_s),
            bin_edges=s_edges,
            bin_edges2=mu_edges,
            binning="s_mu",
            boxsize=boxsize,
            weights_query=wq,
            weights_source=ws,
            self_query=False,
            mode="hard",
            los="midpoint",
            leaf_size=8,
        )
        return jnp.sum(h * coeff)

    wq, ws = jnp.asarray(w), jnp.asarray(w_s)
    gq, gs = jax.grad(loss, argnums=(0, 1))(wq, ws)
    eps = 1e-6
    fd_q = (loss(wq + eps * dq, ws) - loss(wq - eps * dq, ws)) / (2 * eps)
    fd_s = (loss(wq, ws + eps * ds) - loss(wq, ws - eps * ds)) / (2 * eps)
    np.testing.assert_allclose(float(jnp.sum(gq * dq)), float(fd_q),
                               rtol=1e-6, atol=1e-5)
    np.testing.assert_allclose(float(jnp.sum(gs * ds)), float(fd_s),
                               rtol=1e-6, atol=1e-5)


def test_s_mu_has_zero_position_cotangent():
    boxsize = 70.0
    pos, pos_s, s_edges, mu_edges, w, w_s = _setup(60, boxsize, 37,
                                                    cross=True)
    coeff = np.random.default_rng(38).normal(
        size=(s_edges.size - 1, mu_edges.size - 1)
    )

    def loss(p, q):
        h = radius_softmax_histogram(
            p, q, bin_edges=s_edges, bin_edges2=mu_edges, binning="s_mu",
            boxsize=boxsize, weights_query=jnp.asarray(w),
            weights_source=jnp.asarray(w_s), self_query=False, mode="hard",
            leaf_size=8,
        )
        return jnp.sum(h * coeff)

    gp, gq = jax.grad(loss, argnums=(0, 1))(
        jnp.asarray(pos), jnp.asarray(pos_s)
    )
    np.testing.assert_allclose(np.asarray(gp), 0.0, atol=1e-14)
    np.testing.assert_allclose(np.asarray(gq), 0.0, atol=1e-14)


def _ours_selection(pos, pos_s, s_edges, wq, ws, selection, los, boxsize,
                    self_query=True, periodic=True):
    kw = {}
    if selection.s is not None:
        kw["selection_s"] = selection.s
    if selection.theta is not None:
        kw["selection_theta"] = selection.theta
    return np.asarray(
        radius_softmax_histogram(
            jnp.asarray(pos),
            jnp.asarray(pos_s),
            bin_edges=s_edges,
            boxsize=boxsize,
            periodic=periodic,
            weights_query=jnp.asarray(wq),
            weights_source=jnp.asarray(ws),
            self_query=self_query,
            mode="hard",
            los=los,
            leaf_size=8,
            **kw,
        )
    )


def _cucount_selection(pos, pos_s, s_edges, wq, ws, selection, los, boxsize,
                       periodic=True):
    cj = _cucount()
    q = cj.Particles(positions=jnp.asarray(pos), weights=jnp.asarray(wq))
    s = cj.Particles(positions=jnp.asarray(pos_s), weights=jnp.asarray(ws))
    battrs = cj.BinAttrs(s=s_edges)
    skw = {}
    if selection.theta is not None:
        skw["theta"] = selection.theta
    if selection.s is not None:
        skw["s"] = selection.s
    sattrs = cj.SelectionAttrs(**skw)
    mattrs = cj.MeshAttrs(q, s, boxsize=boxsize, battrs=battrs,
                          periodic=periodic)
    return np.asarray(cj.count2(q, s, battrs=battrs, sattrs=sattrs,
                                mattrs=mattrs)["weight"])


@pytest.mark.parametrize("selection", [
    SelectionAttrs(s=(0.05, 0.30)),
    SelectionAttrs(s=(0.0, 0.0)),
])
def test_s_selection_matches_cucount(selection):
    boxsize = 1.0
    pos, _, s_edges, _, w, _ = _setup(130, boxsize, 41)
    got = _ours_selection(pos, pos, s_edges, w, w, selection, "z", boxsize)
    ref = _cucount_selection(pos, pos, s_edges, w, w, selection, "z", boxsize)
    np.testing.assert_allclose(2.0 * got, ref, rtol=1e-12, atol=1e-12)


def test_theta_selection_matches_cucount_on_sky_vectors():
    boxsize = 1.0
    pos, pos_s, s_edges, _, w, w_s = _setup(120, boxsize, 42, cross=True,
                                            unit=True)
    # s edges are chord distances in [0, 2] for unit vectors.
    s_edges = np.linspace(0.05, 1.2, 6)
    sel = SelectionAttrs(theta=(20.0, 85.0))
    got = _ours_selection(pos, pos_s, s_edges, w, w_s, sel, "midpoint",
                          boxsize, self_query=False, periodic=False)
    ref = _cucount_selection(pos, pos_s, s_edges, w, w_s, sel, "midpoint",
                             boxsize, periodic=False)
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)


def test_combined_selection_matches_cucount():
    boxsize = 1.0
    pos, pos_s, _, _, w, w_s = _setup(120, boxsize, 43, cross=True, unit=True)
    s_edges = np.linspace(0.05, 1.2, 6)
    sel = SelectionAttrs(theta=(10.0, 70.0), s=(0.10, 0.80))
    got = _ours_selection(pos, pos_s, s_edges, w, w_s, sel, "z", boxsize,
                          self_query=False, periodic=False)
    ref = _cucount_selection(pos, pos_s, s_edges, w, w_s, sel, "z", boxsize,
                             periodic=False)
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)


def test_selection_is_monotone_and_nonempty():
    boxsize = 1.0
    pos, _, s_edges, _, w, _ = _setup(140, boxsize, 44)
    all_pairs = _ours_selection(pos, pos, s_edges, w, w, SelectionAttrs(),
                                "z", boxsize)
    sel = SelectionAttrs(s=(0.10, 0.40))
    some = _ours_selection(pos, pos, s_edges, w, w, sel, "z", boxsize)
    assert all_pairs.sum() > 0.0
    assert 0.0 <= some.sum() <= all_pairs.sum() + 1e-12
    # s selection with a lower bound above the bin range removes everything.
    none = _ours_selection(pos, pos, s_edges, w, w,
                           SelectionAttrs(s=(2.0, 3.0)), "z", boxsize)
    np.testing.assert_allclose(none, 0.0, atol=0.0)


def test_selection_weight_gradient_matches_finite_differences():
    boxsize = 1.0
    pos, pos_s, s_edges, _, w, w_s = _setup(80, boxsize, 45, cross=True,
                                            unit=True)
    s_edges = np.linspace(0.05, 1.2, 6)
    sel = SelectionAttrs(theta=(15.0, 80.0), s=(0.1, 0.9))
    coeff = np.random.default_rng(46).normal(size=s_edges.size - 1)
    dw = np.random.default_rng(47).normal(size=w.shape)

    def loss(wq):
        kw = {"selection_s": sel.s, "selection_theta": sel.theta}
        h = radius_softmax_histogram(
            jnp.asarray(pos), jnp.asarray(pos_s), bin_edges=s_edges,
            boxsize=boxsize, periodic=False, weights_query=wq,
            weights_source=jnp.asarray(w_s), self_query=False, mode="hard",
            leaf_size=8, **kw,
        )
        return jnp.sum(h * coeff)

    wq = jnp.asarray(w)
    g = jax.grad(loss)(wq)
    eps = 1e-6
    fd = (loss(wq + eps * jnp.asarray(dw)) - loss(wq - eps * jnp.asarray(dw))) / (2 * eps)
    np.testing.assert_allclose(float(jnp.sum(g * jnp.asarray(dw))),
                               float(fd), rtol=1e-6, atol=1e-5)


def test_sky_positions_convert_like_cucount():
    rng = np.random.default_rng(51)
    n = 40
    ra = rng.uniform(0.0, 360.0, size=n)
    dec = rng.uniform(-90.0, 90.0, size=n)
    dist = rng.uniform(100.0, 500.0, size=n)
    conv = np.pi / 180.0
    want = np.stack([
        dist * np.cos(dec * conv) * np.cos(ra * conv),
        dist * np.cos(dec * conv) * np.sin(ra * conv),
        dist * np.sin(dec * conv),
    ], axis=-1)

    p = Particles(positions=(ra, dec, dist), positions_type="rdd")
    np.testing.assert_allclose(np.asarray(p.positions), want, rtol=1e-12,
                               atol=1e-9)

    # (3, N) array form, as cucount documents.
    p2 = Particles(positions=np.stack([ra, dec, dist]), positions_type="rdd")
    np.testing.assert_allclose(np.asarray(p2.positions), want, rtol=1e-12,
                               atol=1e-9)

    # `rd` puts unit vectors on the sphere.
    u = Particles(positions=(ra, dec), positions_type="rd")
    unit = want / dist[:, None]
    np.testing.assert_allclose(np.asarray(u.positions), unit, rtol=1e-12,
                               atol=1e-12)
    np.testing.assert_allclose(
        np.linalg.norm(np.asarray(u.positions), axis=1), 1.0, rtol=1e-12
    )

    # Cartesian forms pass through (xyz converts a list of 3 columns).
    xyz = rng.uniform(size=(5, 3))
    np.testing.assert_allclose(
        np.asarray(Particles(positions=xyz).positions), xyz
    )
    np.testing.assert_allclose(
        np.asarray(Particles(positions=list(xyz.T), positions_type="xyz").positions),
        xyz,
    )

    with pytest.raises(RadiusConfigError):
        Particles(positions=(ra, dec), positions_type="bogus")


def test_sky_frontend_count_matches_cartesian_path():
    rng = np.random.default_rng(52)
    n = 80
    ra = rng.uniform(0.0, 360.0, size=n)
    dec = rng.uniform(-80.0, 80.0, size=n)
    conv = np.pi / 180.0
    cart = np.stack([
        np.cos(dec * conv) * np.cos(ra * conv),
        np.cos(dec * conv) * np.sin(ra * conv),
        np.sin(dec * conv),
    ], axis=-1)
    edges = np.linspace(1.0, 30.0, 7)
    p_sky = Particles(positions=(ra, dec), positions_type="rd")
    p_cart = Particles(positions=cart)
    c_sky = count2(p_sky, battrs=BinAttrs(theta=edges))["weight"]
    c_cart = count2(p_cart, battrs=BinAttrs(theta=edges))["weight"]
    np.testing.assert_allclose(
        np.asarray(c_sky.values("counts")),
        np.asarray(c_cart.values("counts")),
        rtol=1e-13, atol=0.0,
    )


def test_types_s_mu_count2():
    pytest.importorskip("lsstypes")
    boxsize = 100.0
    pos, _, s_edges, mu_edges, w, _ = _setup(150, boxsize, 61)
    p = Particles(positions=pos, weights=w)
    battrs = BinAttrs(s=s_edges, mu=(mu_edges, "z"))
    mattrs = MeshAttrs(boxsize=boxsize, battrs=battrs)
    c = count2(p, battrs=battrs, mattrs=mattrs)["weight"]
    raw = _ours_smu(pos, pos, s_edges, mu_edges, w, w, "z", boxsize)
    np.testing.assert_allclose(
        np.asarray(c.values("counts")), 2.0 * raw, rtol=1e-13, atol=1e-10
    )
    assert np.shape(c.values("counts")) == (s_edges.size - 1, mu_edges.size - 1)
    np.testing.assert_allclose(c.coords("s"), 0.5 * (s_edges[:-1] + s_edges[1:]))
    np.testing.assert_allclose(c.coords("mu"), 0.5 * (mu_edges[:-1] + mu_edges[1:]))
    np.testing.assert_allclose(
        c.edges("s"), np.stack([s_edges[:-1], s_edges[1:]], axis=-1)
    )
    assert c.attrs["wsum"][0] == pytest.approx(float(np.sum(w)))


def test_types_selection_attrs_match_raw_call():
    pytest.importorskip("lsstypes")
    boxsize = 100.0
    pos, pos_s, s_edges, _, w, w_s = _setup(100, boxsize, 62, cross=True)
    q = Particles(positions=pos, weights=w)
    s = Particles(positions=pos_s, weights=w_s)
    battrs = BinAttrs(s=s_edges)
    mattrs = MeshAttrs(boxsize=boxsize, battrs=battrs)
    sel = SelectionAttrs(s=(4.0, 25.0))
    c = count2(q, s, battrs=battrs, mattrs=mattrs, sattrs=sel)["weight"]
    raw = _ours_selection(pos, pos_s, s_edges, w, w_s, sel, "z", boxsize,
                          self_query=False)
    np.testing.assert_allclose(np.asarray(c.values("counts")), raw,
                               rtol=1e-13, atol=1e-10)


def test_s_mu_validation():
    boxsize = 50.0
    pos, _, s_edges, mu_edges, w, _ = _setup(40, boxsize, 71)
    # multipoles are served; soft modes and padding are refused loudly.
    with pytest.raises(NotImplementedError):
        radius_softmax_histogram(
            pos, bin_edges=s_edges, bin_edges2=mu_edges, binning="s_mu",
            boxsize=boxsize, mode="gaussian",
        )
    with_poles = radius_softmax_histogram(
        pos, bin_edges=s_edges, bin_edges2=mu_edges, binning="s_mu",
        boxsize=boxsize, mode="hard", ells=(0, 2),
    )
    assert with_poles.shape == (s_edges.size - 1, mu_edges.size - 1, 2)
    with pytest.raises(NotImplementedError):
        radius_softmax_histogram(
            pos, bin_edges=s_edges, bin_edges2=mu_edges, binning="s_mu",
            boxsize=boxsize, mode="hard", soft_pad=2.0,
        )
    with pytest.raises(RadiusConfigError):
        radius_softmax_histogram(
            pos, bin_edges=s_edges, bin_edges2=np.linspace(-1.5, 1.0, 6),
            binning="s_mu", boxsize=boxsize, mode="hard",
        )
    with pytest.raises(RadiusConfigError):
        radius_softmax_histogram(
            pos, bin_edges=np.linspace(-1.0, 20.0, 6), bin_edges2=mu_edges,
            binning="s_mu", boxsize=boxsize, mode="hard",
        )
    with pytest.raises(RadiusConfigError):
        radius_softmax_histogram(
            pos, bin_edges=s_edges, binning="s_mu", boxsize=boxsize,
            mode="hard",
        )
    # types frontend rejections
    with pytest.raises(RadiusConfigError):
        BinAttrs(mu=(mu_edges, "z"))
    with pytest.raises(RadiusConfigError):
        BinAttrs(s=s_edges, mu=(np.linspace(-2.0, 1.0, 6), "z"))
    # (s, mu, pole) shares one line of sight.
    b_mu_pole = BinAttrs(s=s_edges, mu=(mu_edges, "z"),
                         pole=((0, 2), "z"))
    assert b_mu_pole.axis == "s_mu"
    assert b_mu_pole.pole == ((0, 2), "z")
    with pytest.raises(RadiusConfigError, match="share one line of sight"):
        BinAttrs(s=s_edges, mu=(mu_edges, "z"), pole=((0, 2), "y"))
    p = Particles(positions=pos, weights=w)
    b = BinAttrs(s=s_edges, mu=(mu_edges, "z"))
    m = MeshAttrs(boxsize=boxsize, battrs=b)
    with pytest.raises(NotImplementedError):
        count2_soft(p, battrs=b, mattrs=m)
    with pytest.raises(NotImplementedError):
        count2(p, battrs=BinAttrs(s=s_edges, mu=(mu_edges, "z")),
               mattrs=m, wattrs=object())


def test_selection_validation():
    boxsize = 50.0
    pos, _, s_edges, _, w, _ = _setup(40, boxsize, 72)
    with pytest.raises(RadiusConfigError):
        radius_softmax_histogram(
            pos, bin_edges=s_edges, boxsize=boxsize, mode="hard",
            selection_s=(10.0, 5.0),
        )
    with pytest.raises(RadiusConfigError):
        radius_softmax_histogram(
            pos, bin_edges=s_edges, boxsize=boxsize, mode="hard",
            selection_theta=(-1.0, 20.0),
        )
    with pytest.raises(RadiusConfigError):
        radius_softmax_histogram(
            pos, bin_edges=s_edges, boxsize=boxsize, mode="hard",
            selection_theta=(10.0, 190.0),
        )
    with pytest.raises(RadiusConfigError):
        SelectionAttrs(theta=(20.0, 10.0))
    with pytest.raises(RadiusConfigError):
        SelectionAttrs(s=(-1.0, 2.0))
    with pytest.raises(NotImplementedError):
        SelectionAttrs(k=(0.0, 1.0))
