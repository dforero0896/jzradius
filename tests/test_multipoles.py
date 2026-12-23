"""Anisotropic hard multipoles (PLAN_MULTIPOLES.md M1/M2).

Numeric validation uses **cucount only**; per PLAN_MULTIPOLES.md §3 brute
force is never an oracle.  The same C++ source is compiled for the CUDA and
CPU targets, so this module runs on either backend.
"""

import numpy as np
import pytest
import jax
import jax.numpy as jnp

from jzradius import radius_softmax_histogram
from jzradius.config import RadiusConfigError

pytestmark = pytest.mark.unit

LOS = ("x", "y", "z", "midpoint", "firstpoint", "endpoint")


def _cucount():
    pytest.importorskip("cucount.jax")
    import cucount.jax as cj

    return cj


def _setup(n, boxsize, seed, cross=False):
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0.0, boxsize, size=(n, 3))
    w = rng.uniform(0.5, 1.5, size=(n,))
    edges = np.linspace(0.02 * boxsize, 0.35 * boxsize, 9)
    if not cross:
        return pos, pos, edges, w, w
    pos_s = rng.uniform(0.0, boxsize, size=(n + 7, 3))
    w_s = rng.uniform(0.5, 1.5, size=(n + 7,))
    return pos, pos_s, edges, w, w_s


def _ours(pos, pos_s, edges, wq, ws, ells, los, boxsize, self_query=True,
          periodic=True):
    return np.asarray(
        radius_softmax_histogram(
            jnp.asarray(pos),
            jnp.asarray(pos_s),
            bin_edges=edges,
            boxsize=boxsize,
            periodic=periodic,
            r_max=float(edges[-1]),
            weights_query=jnp.asarray(wq),
            weights_source=jnp.asarray(ws),
            self_query=self_query,
            mode="hard",
            ells=ells,
            los=los,
            leaf_size=8,
        )
    )


def _cucount_poles(pos, pos_s, edges, wq, ws, ells, los, boxsize, periodic):
    cj = _cucount()
    q = cj.Particles(positions=jnp.asarray(pos), weights=jnp.asarray(wq))
    s = cj.Particles(positions=jnp.asarray(pos_s), weights=jnp.asarray(ws))
    battrs = cj.BinAttrs(s=edges, pole=(tuple(ells), los))
    mattrs = cj.MeshAttrs(q, s, boxsize=boxsize, battrs=battrs,
                          periodic=periodic)
    return np.asarray(cj.count2(q, s, battrs=battrs, mattrs=mattrs)["weight"])


@pytest.mark.parametrize("los", LOS)
@pytest.mark.parametrize("ells", [(0, 2), (0, 2, 4)])
def test_self_multipoles_match_cucount(los, ells):
    boxsize = 100.0
    pos, _, edges, w, _ = _setup(120, boxsize, 5)
    got = _ours(pos, pos, edges, w, w, ells, los, boxsize)
    # cucount reports an autocorrelation as ordered pairs (each unique pair
    # twice); jzradius counts it once.  Scale *our* result up to the oracle.
    ref = _cucount_poles(pos, pos, edges, w, w, ells, los, boxsize, True)
    assert got.shape == (len(edges) - 1, len(ells))
    np.testing.assert_allclose(2.0 * got, ref, rtol=1e-12, atol=1e-9)


@pytest.mark.parametrize("los", ["z", "midpoint", "firstpoint", "endpoint"])
def test_cross_odd_poles_match_cucount(los):
    boxsize = 90.0
    pos, pos_s, edges, w, w_s = _setup(90, boxsize, 9, cross=True)
    ells = (0, 1, 2, 3)
    got = _ours(pos, pos_s, edges, w, w_s, ells, los, boxsize,
                self_query=False)
    ref = _cucount_poles(pos, pos_s, edges, w, w_s, ells, los, boxsize, True)
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-9)


@pytest.mark.parametrize("los", ["z", "midpoint", "endpoint"])
def test_cross_multipoles_match_cucount(los):
    boxsize = 80.0
    pos, pos_s, edges, w, w_s = _setup(90, boxsize, 9, cross=True)
    ells = (0, 2)
    got = _ours(pos, pos_s, edges, w, w_s, ells, los, boxsize,
                self_query=False)
    # Cross-correlation: every (query, source) pair once on both sides.
    ref = _cucount_poles(pos, pos_s, edges, w, w_s, ells, los, boxsize, True)
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-9)


def test_single_ell_squeezes_to_one_dimension():
    boxsize = 40.0
    pos, _, edges, w, _ = _setup(40, boxsize, 3)
    got = _ours(pos, pos, edges, w, w, (2,), "z", boxsize)
    assert got.shape == (len(edges) - 1,)
    ref = _cucount_poles(pos, pos, edges, w, w, (2,), "z", boxsize, True)
    np.testing.assert_allclose(2.0 * got, ref[:, 0], rtol=1e-12, atol=1e-9)


def test_ell_zero_is_the_isotropic_count():
    boxsize = 40.0
    pos, _, edges, w, _ = _setup(40, boxsize, 3)
    base = np.asarray(
        radius_softmax_histogram(
            jnp.asarray(pos),
            bin_edges=edges,
            boxsize=boxsize,
            r_max=float(edges[-1]),
            weights_query=jnp.asarray(w),
            weights_source=jnp.asarray(w),
            self_query=True,
            mode="hard",
            leaf_size=8,
        )
    )
    ell0 = _ours(pos, pos, edges, w, w, (0,), "z", boxsize)
    assert ell0.shape == base.shape
    # The two paths accumulate the same terms in a different order through the
    # device atomics, so float64 rounding can differ by ~1 ulp; the counts are
    # identical up to that.
    np.testing.assert_allclose(ell0, base, rtol=1e-14, atol=1e-13)


@pytest.mark.parametrize("los", ["z", "midpoint"])
def test_float32_close_to_float64(los):
    boxsize = 60.0
    pos, _, edges, w, _ = _setup(60, boxsize, 13)
    ells = (0, 2)
    f64 = _ours(pos, pos, edges, w, w, ells, los, boxsize)
    f32 = np.asarray(
        radius_softmax_histogram(
            jnp.asarray(pos, dtype=jnp.float32),
            bin_edges=edges,
            boxsize=boxsize,
            r_max=float(edges[-1]),
            weights_query=jnp.asarray(w, dtype=jnp.float32),
            weights_source=jnp.asarray(w, dtype=jnp.float32),
            self_query=True,
            mode="hard",
            ells=ells,
            los=los,
            leaf_size=8,
        )
    )
    scale = np.max(np.abs(f64)) + 1e-30
    np.testing.assert_allclose(f32, f64, rtol=0.0, atol=1e-4 * scale)


@pytest.mark.parametrize("los", ["z", "midpoint"])
def test_non_periodic_matches_cucount(los):
    rng = np.random.default_rng(21)
    pos = rng.uniform(-5.0, 5.0, size=(60, 3))
    w = rng.uniform(0.5, 1.5, size=(60,))
    edges = np.linspace(0.5, 8.0, 6)
    ells = (0, 2)
    got = _ours(
        pos, pos, edges, w, w, ells, los, boxsize=None, periodic=False
    )
    box = 20.0
    ref = _cucount_poles(pos, pos, edges, w, w, ells, los, box, False)
    np.testing.assert_allclose(2.0 * got, ref, rtol=1e-12, atol=1e-9)


def test_multipole_gradients_match_finite_differences():
    boxsize = 20.0
    pos, _, edges, w, _ = _setup(14, boxsize, 11)
    ells = (0, 2)

    def loss(p):
        hist = radius_softmax_histogram(
            p,
            bin_edges=edges,
            boxsize=boxsize,
            r_max=float(edges[-1]),
            weights_query=jnp.asarray(w),
            weights_source=jnp.asarray(w),
            self_query=True,
            mode="hard",
            ells=ells,
            los="midpoint",
            leaf_size=8,
        )
        return jnp.sum(
            hist * jnp.arange(1.0, hist.size + 1.0).reshape(hist.shape)
        )

    grad = np.asarray(jax.grad(loss)(jnp.asarray(pos)))
    h = 1e-5
    coords = [(0, 0), (3, 1), (7, 2), (9, 0), (12, 1)]
    for i, k in coords:
        plus = pos.copy()
        minus = pos.copy()
        plus[i, k] += h
        minus[i, k] -= h
        fd = (float(loss(jnp.asarray(plus))) -
              float(loss(jnp.asarray(minus)))) / (2.0 * h)
        assert abs(grad[i, k] - fd) <= 1e-6 * (1.0 + abs(fd))


def _ours_soft(pos, pos_s, edges, wq, ws, ells, los, boxsize, mode="gaussian",
               self_query=True):
    return np.asarray(
        radius_softmax_histogram(
            jnp.asarray(pos),
            jnp.asarray(pos_s),
            bin_edges=edges,
            boxsize=boxsize,
            r_max=float(edges[-1]),
            weights_query=jnp.asarray(wq),
            weights_source=jnp.asarray(ws),
            self_query=self_query,
            mode=mode,
            ells=ells,
            los=los,
            leaf_size=8,
        )
    )


def _cucount_soft_poles(pos, pos_s, edges, wq, ws, ells, los, boxsize):
    cj = _cucount()
    q = cj.Particles(positions=jnp.asarray(pos), weights=jnp.asarray(wq))
    s = cj.Particles(positions=jnp.asarray(pos_s), weights=jnp.asarray(ws))
    battrs = cj.BinAttrs(s=edges, pole=(tuple(ells), los))
    mattrs = cj.MeshAttrs(q, s, boxsize=boxsize, battrs=battrs,
                          periodic=True)
    return np.asarray(
        cj.count2_soft(
            q, s, battrs=battrs, mattrs=mattrs, soft_norm="gaussian",
            soft_accum="float64", soft_pad=0.0,
        )["weight"]
    )


@pytest.mark.parametrize("los", LOS)
@pytest.mark.parametrize("ells", [(0, 2), (0, 2, 4)])
def test_self_soft_multipoles_match_cucount(los, ells):
    boxsize = 100.0
    pos, _, edges, w, _ = _setup(120, boxsize, 7)
    got = _ours_soft(pos, pos, edges, w, w, ells, los, boxsize)
    ref = _cucount_soft_poles(pos, pos, edges, w, w, ells, los, boxsize)
    assert got.shape == (len(edges) - 1, len(ells))
    # cucount autocorrelates as ordered pairs; our symmetrised unique-pair
    # result doubles into it.
    np.testing.assert_allclose(2.0 * got, ref, rtol=1e-11, atol=1e-8)


@pytest.mark.parametrize("los", ["z", "midpoint", "endpoint"])
def test_cross_soft_multipoles_match_cucount(los):
    boxsize = 80.0
    pos, pos_s, edges, w, w_s = _setup(90, boxsize, 17, cross=True)
    ells = (0, 2)
    got = _ours_soft(pos, pos_s, edges, w, w_s, ells, los, boxsize,
                     self_query=False)
    ref = _cucount_soft_poles(pos, pos_s, edges, w, w_s, ells, los, boxsize)
    np.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-8)


@pytest.mark.parametrize("mode", ["gaussian", "softmax"])
def test_soft_ell_zero_is_bit_identical(mode):
    boxsize = 40.0
    pos, _, edges, w, _ = _setup(50, boxsize, 23)
    centers = 0.5 * (edges[1:] + edges[:-1])
    kw = dict(
        boxsize=boxsize,
        r_max=float(edges[-1]),
        weights_query=jnp.asarray(w),
        weights_source=jnp.asarray(w),
        self_query=True,
        leaf_size=8,
    )
    if mode == "gaussian":
        kw["bin_edges"] = edges
        kw["soft_alpha"] = 0.5
    else:
        kw["bin_centers"] = centers
        kw["temperature"] = 0.5 * (edges[1] - edges[0]) * np.sqrt(2.0)
    base = np.asarray(radius_softmax_histogram(jnp.asarray(pos), mode=mode, **kw))
    ell0 = np.asarray(
        radius_softmax_histogram(jnp.asarray(pos), mode=mode, ells=(0,), **kw)
    )
    # The mu profile writes M_0 == 1 exactly, so the only difference is the
    # floating-point association of pair_weight * pair_scale * W (1 ulp).
    np.testing.assert_allclose(ell0, base, rtol=1e-14, atol=0.0)


@pytest.mark.parametrize("mode", ["gaussian", "softmax"])
def test_soft_multipoles_float32(mode):
    """jzradius must not require jax_enable_x64, multipoles included."""
    boxsize = 60.0
    pos, _, edges, w, _ = _setup(60, boxsize, 31)
    centers = 0.5 * (edges[1:] + edges[:-1])
    ells = (0, 2)
    los = "midpoint"

    def run(dtype):
        kw = dict(
            boxsize=boxsize,
            r_max=float(edges[-1]),
            self_query=True,
            leaf_size=8,
            ells=ells,
            los=los,
        )
        if mode == "gaussian":
            kw["bin_edges"] = edges
        else:
            kw["bin_centers"] = centers
            kw["temperature"] = 0.5 * (edges[1] - edges[0]) * np.sqrt(2.0)
        return np.asarray(
            radius_softmax_histogram(
                jnp.asarray(pos, dtype=dtype),
                weights_query=jnp.asarray(w, dtype=dtype),
                weights_source=jnp.asarray(w, dtype=dtype),
                mode=mode,
                **kw,
            )
        )

    f64 = run(jnp.float64)
    # Exercise the actual no-x64 path, not just float32 arrays under x64.
    old = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", False)
    try:
        f32 = run(jnp.float32)
    finally:
        jax.config.update("jax_enable_x64", old)
    scale = np.max(np.abs(f64)) + 1e-30
    np.testing.assert_allclose(f32, f64, rtol=0.0, atol=1e-4 * scale)


def test_soft_multipole_gradients_match_finite_differences():
    boxsize = 20.0
    pos, _, edges, w, _ = _setup(14, boxsize, 29)
    ells = (0, 2)

    def loss(p):
        hist = radius_softmax_histogram(
            p,
            bin_edges=edges,
            boxsize=boxsize,
            r_max=float(edges[-1]),
            weights_query=jnp.asarray(w),
            weights_source=jnp.asarray(w),
            self_query=True,
            mode="gaussian",
            ells=ells,
            los="midpoint",
            leaf_size=8,
        )
        return jnp.sum(
            hist * jnp.arange(1.0, hist.size + 1.0).reshape(hist.shape)
        )

    grad = np.asarray(jax.grad(loss)(jnp.asarray(pos)))
    h = 1e-5
    coords = [(0, 0), (3, 1), (7, 2), (9, 0), (12, 1)]
    for i, k in coords:
        plus = pos.copy()
        minus = pos.copy()
        plus[i, k] += h
        minus[i, k] -= h
        fd = (float(loss(jnp.asarray(plus))) -
              float(loss(jnp.asarray(minus)))) / (2.0 * h)
        assert abs(grad[i, k] - fd) <= 2e-6 * (1.0 + abs(fd))


def test_multipole_validation():
    pos = jnp.zeros((8, 3))
    edges = np.linspace(0.1, 1.0, 4)
    with pytest.raises(RadiusConfigError):
        radius_softmax_histogram(
            pos, bin_edges=edges, boxsize=10.0, r_max=1.0, self_query=True,
            mode="hard", ells=(2, 0),
        )
    with pytest.raises(RadiusConfigError):
        radius_softmax_histogram(
            pos, bin_edges=edges, boxsize=10.0, r_max=1.0, self_query=True,
            mode="hard", ells=(10,),
        )
    with pytest.raises(RadiusConfigError):
        radius_softmax_histogram(
            pos, bin_edges=edges, boxsize=10.0, r_max=1.0, self_query=True,
            mode="hard", los="bogus",
        )
    with pytest.raises(RadiusConfigError):
        radius_softmax_histogram(
            pos, bin_edges=edges, boxsize=(10.0, -1.0, 12.0), r_max=1.0,
            self_query=True, mode="hard", ells=(2,),
        )
