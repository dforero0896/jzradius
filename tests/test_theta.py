"""Hard angular (theta) binning: chord reduction and the lsstypes frontend."""

import numpy as np
import pytest

import jax.numpy as jnp

from jzradius.errors import RadiusConfigError
from jzradius.histogram import radius_softmax_histogram
from jzradius.types import (
    BinAttrs,
    Particles,
    count2,
    count2_soft,
)

THETA = np.array([0.0, 0.5, 1.0, 2.0, 5.0, 15.0, 45.0, 120.0, 180.0])


def _sky(n, seed=0, dtype=jnp.float32):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return jnp.asarray(v, dtype=dtype)


def _chord(theta_deg):
    return 2.0 * np.sin(0.5 * np.radians(np.asarray(theta_deg, dtype=np.float64)))


def _theta_counts(pos, edges=THETA, source=None, **kwargs):
    return radius_softmax_histogram(
        pos,
        source,
        bin_edges=edges,
        mode="hard",
        binning="theta",
        **kwargs,
    )


def _chord_counts(pos, edges=THETA, source=None, **kwargs):
    chord = _chord(edges)
    return radius_softmax_histogram(
        pos,
        source,
        bin_edges=chord,
        mode="hard",
        boxsize=None,
        periodic=False,
        r_max=float(chord[-1]),
        **kwargs,
    )


def test_theta_is_the_chord_reduction():
    pos = _sky(600)
    got = _theta_counts(pos)
    want = _chord_counts(pos)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    assert np.asarray(got).sum() > 0


def test_theta_cross_with_weights_matches_the_chord_reduction():
    rng = np.random.default_rng(1)
    q, s = _sky(400, seed=2), _sky(350, seed=3)
    wq = jnp.asarray(rng.uniform(0.5, 1.5, 400), dtype=jnp.float32)
    ws = jnp.asarray(rng.uniform(0.5, 1.5, 350), dtype=jnp.float32)
    got = _theta_counts(q, source=s, weights_query=wq, weights_source=ws)
    want = _chord_counts(q, source=s, weights_query=wq, weights_source=ws)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


def test_non_unit_positions_are_rejected():
    pos = _sky(50) * 2.0
    with pytest.raises(RadiusConfigError, match="unit vectors"):
        _theta_counts(pos)


def test_theta_edges_are_validated():
    pos = _sky(50)
    with pytest.raises(RadiusConfigError, match="180"):
        _theta_counts(pos, edges=np.array([0.0, 100.0, 200.0]))
    with pytest.raises(RadiusConfigError, match="increasing"):
        _theta_counts(pos, edges=np.array([0.0, 5.0, 5.0]))


def test_soft_theta_is_not_implemented_yet():
    pos = _sky(50)
    with pytest.raises(NotImplementedError, match="M7"):
        radius_softmax_histogram(
            pos, bin_edges=THETA, mode="gaussian", binning="theta"
        )


def test_frontend_returns_a_theta_count2():
    q, s = _sky(300, seed=4), _sky(250, seed=5)
    edges = np.array([0.0, 1.0, 3.0, 10.0, 60.0, 180.0])
    out = count2(Particles(q), Particles(s), battrs=BinAttrs(theta=edges))
    c = out["weight"]
    np.testing.assert_allclose(
        np.asarray(c.coords("theta")), 0.5 * (edges[:-1] + edges[1:])
    )
    np.testing.assert_array_equal(
        np.asarray(c.values("theta_edges")),
        np.stack([edges[:-1], edges[1:]], axis=-1),
    )
    raw = _theta_counts(
        q, source=s, edges=edges, weights_query=None, weights_source=None
    )
    np.testing.assert_allclose(
        np.asarray(c.values("counts")), np.asarray(raw), rtol=1e-6
    )


def test_frontend_doubles_an_angular_autocorrelation():
    pos = _sky(300, seed=6)
    edges = np.array([0.0, 2.0, 10.0, 180.0])
    out = count2(Particles(pos), battrs=BinAttrs(theta=edges))
    raw = _theta_counts(pos, edges=edges)
    np.testing.assert_allclose(
        np.asarray(out["weight"].values("counts")),
        2.0 * np.asarray(raw),
        rtol=1e-6,
    )


def test_frontend_rejects_theta_with_a_pole_or_soft_kernel():
    pos = _sky(50)
    with pytest.raises(NotImplementedError, match="pole"):
        BinAttrs(theta=THETA, pole=((0, 2), "z"))
    with pytest.raises(RadiusConfigError, match="exactly one"):
        BinAttrs(s=np.array([0.0, 1.0]), theta=THETA)
    with pytest.raises(NotImplementedError, match="M7"):
        count2_soft(Particles(pos), battrs=BinAttrs(theta=THETA))
