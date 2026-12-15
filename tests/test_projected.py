"""Projected correlation ``w_p`` helpers and an end-to-end ``(rp, pi)`` check."""

import numpy as np
import pytest
import jax.numpy as jnp

from jzradius import landy_szalay, projected_wp, radius_softmax_histogram
from jzradius.types import BinAttrs, Particles, count2, MeshAttrs

pytestmark = pytest.mark.unit


def test_projected_wp_constant():
    pi = np.linspace(-0.5, 0.5, 6)          # five bins, dpi = 0.2
    xi = np.full((4, 5), 0.7)
    wp = projected_wp(xi, pi)
    np.testing.assert_allclose(wp, 2.0 * 0.7 * 1.0, rtol=0, atol=1e-15)

    # The pi axis can be the leading one.
    np.testing.assert_allclose(
        projected_wp(xi.T, pi, axis=0), wp, rtol=0, atol=1e-15
    )


def test_projected_wp_validates():
    with pytest.raises(ValueError):
        projected_wp(np.zeros((4, 3)), np.linspace(-1, 1, 6))
    with pytest.raises(ValueError):
        projected_wp(np.zeros((4, 5)), np.array([1.0, -1.0, 0.5]))


def test_landy_szalay_identity_and_norms():
    dd = np.array([[1.2, 1.0]])
    dr = np.array([[1.0, 1.0]])
    rr = np.array([[1.0, 1.0]])
    np.testing.assert_allclose(landy_szalay(dd, dr, rr), [[0.2, 0.0]])

    # Same ratios expressed through the total normalisations.
    np.testing.assert_allclose(
        landy_szalay(12.0 * dd, 10.0 * dr, 10.0 * rr,
                     dd_norm=12.0, dr_norm=10.0, rr_norm=10.0),
        [[0.2, 0.0]],
    )


def _paired_catalogue(n_single, n_twin, box, seed, sigma):
    rng = np.random.default_rng(seed)
    single = rng.uniform(0.0, box, size=(n_single, 3))
    twins = rng.uniform(0.0, box, size=(n_twin, 3))
    twins += rng.normal(scale=sigma, size=(n_twin, 3))
    return np.concatenate([single, twins], axis=0)


def test_wp_from_jzradius_counts_has_signal():
    box = 200.0
    rp_edges = np.linspace(1.0, 15.0, 8)
    pi_edges = np.linspace(-30.0, 30.0, 13)
    data = _paired_catalogue(600, 600, box, 3, 1.0)
    randoms = np.random.default_rng(4).uniform(0.0, box, size=(1200, 3))

    def counts(q, s=None, self_query=True):
        h = radius_softmax_histogram(
            jnp.asarray(q),
            None if s is None else jnp.asarray(s),
            bin_edges=rp_edges,
            bin_edges2=pi_edges,
            binning="rp_pi",
            boxsize=box,
            mode="hard",
            los="z",
            self_query=self_query,
            leaf_size=8,
        )
        return 2.0 * np.asarray(h) if self_query else np.asarray(h)

    nd, nr = len(data), len(randoms)
    xi = landy_szalay(
        counts(data), counts(data, randoms, False), counts(randoms),
        dd_norm=nd * (nd - 1), dr_norm=nd * nr, rr_norm=nr * (nr - 1),
    )
    wp = projected_wp(xi, pi_edges)
    assert wp.shape == (rp_edges.size - 1,)
    assert np.all(np.isfinite(wp))
    # The twins put a strong positive signal in the smallest rp bin.
    assert wp[0] > 0.0


def test_types_count2_serves_rp_pi():
    box = 100.0
    pos = np.random.default_rng(5).uniform(0.0, box, size=(200, 3))
    rp = np.linspace(0.5, 20.0, 6)
    pi = np.linspace(-10.0, 10.0, 5)
    battrs = BinAttrs(rp=(rp, "midpoint"), pi=(pi, "midpoint"))
    mattrs = MeshAttrs(boxsize=box, battrs=battrs)
    c = count2(Particles(positions=jnp.asarray(pos)), battrs=battrs,
               mattrs=mattrs)["weight"]
    assert np.shape(c.values("counts")) == (rp.size - 1, pi.size - 1)
    np.testing.assert_allclose(c.coords("rp"), 0.5 * (rp[:-1] + rp[1:]))
    np.testing.assert_allclose(c.coords("pi"), 0.5 * (pi[:-1] + pi[1:]))
    assert np.asarray(c.values("counts")).sum() > 0
