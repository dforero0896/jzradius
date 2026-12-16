"""Cartesian projections (PLAN_MULTIPOLES.md M6): hard ``(s_perp, pi)``.

Numeric validation uses **cucount only** (PLAN_MULTIPOLES.md §3: brute force
is never an oracle).  The same C++ source backs the CUDA and CPU targets, so
this module runs on either backend.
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
    rp = np.linspace(0.01 * boxsize, 0.30 * boxsize, 5)
    pi = np.linspace(-0.12 * boxsize, 0.12 * boxsize, 7)
    if not cross:
        return pos, pos, rp, pi, w, w
    pos_s = rng.uniform(0.0, boxsize, size=(n + 7, 3))
    w_s = rng.uniform(0.5, 1.5, size=(n + 7,))
    return pos, pos_s, rp, pi, w, w_s


def _ours(pos, pos_s, rp, pi, wq, ws, los, boxsize, self_query=True,
          periodic=True):
    return np.asarray(
        radius_softmax_histogram(
            jnp.asarray(pos),
            jnp.asarray(pos_s),
            bin_edges=rp,
            bin_edges2=pi,
            binning="rp_pi",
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


def _cucount_rp_pi(pos, pos_s, rp, pi, wq, ws, los, boxsize, periodic):
    cj = _cucount()
    q = cj.Particles(positions=jnp.asarray(pos), weights=jnp.asarray(wq))
    s = cj.Particles(positions=jnp.asarray(pos_s), weights=jnp.asarray(ws))
    battrs = cj.BinAttrs(rp=(rp, los), pi=(pi, los))
    mattrs = cj.MeshAttrs(q, s, boxsize=boxsize, battrs=battrs,
                          periodic=periodic)
    return np.asarray(cj.count2(q, s, battrs=battrs, mattrs=mattrs)["weight"])


@pytest.mark.parametrize("los", LOS)
def test_self_rp_pi_matches_cucount(los):
    boxsize = 100.0
    pos, _, rp, pi, w, _ = _setup(140, boxsize, 11)
    got = _ours(pos, pos, rp, pi, w, w, los, boxsize)
    assert got.shape == (rp.size - 1, pi.size - 1)
    ref = _cucount_rp_pi(pos, pos, rp, pi, w, w, los, boxsize, True)
    np.testing.assert_allclose(2.0 * got, ref, rtol=1e-12, atol=1e-9)


@pytest.mark.parametrize("los", ("z", "midpoint", "firstpoint"))
def test_cross_rp_pi_matches_cucount(los):
    boxsize = 100.0
    pos, pos_s, rp, pi, w, w_s = _setup(120, boxsize, 12, cross=True)
    got = _ours(pos, pos_s, rp, pi, w, w_s, los, boxsize, self_query=False)
    ref = _cucount_rp_pi(pos, pos_s, rp, pi, w, w_s, los, boxsize, True)
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-9)


def test_non_periodic_box():
    boxsize = 100.0
    pos, _, rp, pi, w, _ = _setup(120, boxsize, 13)
    got = _ours(pos, pos, rp, pi, w, w, "z", None, periodic=False)
    ref = _cucount_rp_pi(pos, pos, rp, pi, w, w, "z", boxsize, False)
    np.testing.assert_allclose(2.0 * got, ref, rtol=1e-12, atol=1e-9)


def test_signed_pi_splits_the_two_orientations():
    """A self pair contributes half to each pi sign; doubling recovers both."""
    boxsize = 200.0
    pos, _, rp, pi, w, _ = _setup(150, boxsize, 14)
    got = _ours(pos, pos, rp, pi, w, w, "z", boxsize)
    # pi and -pi bins mirror each other for a statistically isotropic field
    # only in expectation, but the total over pi must equal the 2-D count.
    ref = _cucount_rp_pi(pos, pos, rp, pi, w, w, "z", boxsize, True)
    assert ref.sum() > 0
    np.testing.assert_allclose(2.0 * got.sum(), ref.sum(), rtol=1e-12)


def test_cross_weight_gradient_matches_fd():
    """Hard counts are linear in the weights, so a central difference is exact."""
    boxsize = 100.0
    pos, pos_s, rp, pi, w, w_s = _setup(80, boxsize, 15, cross=True)
    q = jnp.asarray(pos)
    s = jnp.asarray(pos_s)
    weights = jnp.asarray(w)
    weights_s = jnp.asarray(w_s)
    g = jnp.asarray(
        np.random.default_rng(16).normal(size=(rp.size - 1, pi.size - 1))
    )

    def loss(wq, ws):
        h = radius_softmax_histogram(
            q, s, bin_edges=rp, bin_edges2=pi, binning="rp_pi",
            boxsize=boxsize, weights_query=wq, weights_source=ws,
            self_query=False, mode="hard", los="z", leaf_size=8,
        )
        return jnp.sum(g * h)

    got = jax.grad(loss, argnums=(0, 1))(weights, weights_s)
    eps = 1e-6
    for argnum, base in ((0, w), (1, w_s)):
        fd = np.empty_like(base)
        for i in range(base.size):
            wp = np.asarray(base).copy()
            wm = wp.copy()
            wp[i] += eps
            wm[i] -= eps
            args_p = [weights, weights_s]
            args_m = [weights, weights_s]
            args_p[argnum] = jnp.asarray(wp)
            args_m[argnum] = jnp.asarray(wm)
            fd[i] = (float(loss(*args_p)) - float(loss(*args_m))) / (2.0 * eps)
        np.testing.assert_allclose(
            np.asarray(got[argnum]), fd, rtol=2e-5, atol=1e-6,
            err_msg=f"argnum {argnum}",
        )


@pytest.mark.parametrize("kwargs,error", [
    # Multipoles need a single separation axis, not a (rp, pi) grid.
    (dict(ells=(0, 2)), NotImplementedError),
    # An axis-soft request without the matching geometry is a config error.
    (dict(mode="gaussian", soft_axes="diagonal"), RadiusConfigError),
])
def test_unsupported_rp_pi_requests_raise(kwargs, error):
    pos = np.random.default_rng(17).uniform(0.0, 10.0, size=(20, 3))
    with pytest.raises(error):
        radius_softmax_histogram(
            jnp.asarray(pos),
            bin_edges=np.linspace(0.1, 2.0, 4),
            bin_edges2=np.linspace(-1.0, 1.0, 5),
            binning="rp_pi",
            boxsize=10.0,
            **kwargs,
        )


def test_edges_are_validated():
    pos = np.random.default_rng(18).uniform(0.0, 10.0, size=(20, 3))
    base = dict(binning="rp_pi", boxsize=10.0, mode="hard")
    with pytest.raises(RadiusConfigError):
        radius_softmax_histogram(
            jnp.asarray(pos), bin_edges=np.linspace(0.1, 2.0, 4), **base
        )
    with pytest.raises(RadiusConfigError):
        radius_softmax_histogram(
            jnp.asarray(pos), bin_edges=np.array([0.5, 0.1, 2.0]),
            bin_edges2=np.linspace(-1.0, 1.0, 5), **base
        )
    with pytest.raises(RadiusConfigError):
        radius_softmax_histogram(
            jnp.asarray(pos), bin_edges=np.linspace(0.1, 2.0, 4),
            bin_edges2=np.linspace(1.0, -1.0, 5), **base
        )


def test_self_weight_gradient_matches_fd():
    """Self-query (folded) weight gradient; D029 fixed the forward role order."""
    boxsize = 100.0
    pos, _, rp, pi, w, _ = _setup(80, boxsize, 17)
    q = jnp.asarray(pos)
    weights = jnp.asarray(w)
    g = jnp.asarray(
        np.random.default_rng(18).normal(size=(rp.size - 1, pi.size - 1))
    )

    def loss(wq):
        h = radius_softmax_histogram(
            q, bin_edges=rp, bin_edges2=pi, binning="rp_pi",
            boxsize=boxsize, weights_query=wq, self_query=True,
            mode="hard", los="z", leaf_size=8,
        )
        return jnp.sum(g * h)

    grad = np.asarray(jax.grad(loss)(weights))
    eps = 1e-6
    fd = np.empty_like(grad)
    for i in range(grad.size):
        wp = np.asarray(weights).copy()
        wm = wp.copy()
        wp[i] += eps
        wm[i] -= eps
        fd[i] = (float(loss(jnp.asarray(wp))) -
                 float(loss(jnp.asarray(wm)))) / (2.0 * eps)
    np.testing.assert_allclose(grad, fd, rtol=2e-5, atol=1e-6)
