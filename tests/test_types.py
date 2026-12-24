"""The ``jzradius.types`` shim against ``cucount.types`` semantics.

``lsstypes`` and ``cucount`` are optional here: the tests skip when they are
missing, so the CPU CI keeps working.  The numeric checks compare the shim with
the raw jzradius call it wraps, plus cucount itself when it is importable and
has a CPU build.
"""

import numpy as np
import pytest


from jzradius import radius_softmax_histogram
from jzradius.errors import RadiusConfigError
from jzradius.types import (
    BinAttrs,
    MeshAttrs,
    Particles,
    compute_norm2,
    count2,
    count2_soft,
)

pytestmark = pytest.mark.unit


def _setup(n=256, n2=None, seed=0, box=100.0, n_bins=8):
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0.0, box, (n, 3))
    w = rng.uniform(0.5, 1.5, n)
    edges = np.geomspace(1.0, 0.25 * box, n_bins + 1)
    p = Particles(positions=pos, weights=w)
    b = BinAttrs(s=edges)
    m = MeshAttrs(boxsize=box, battrs=b)
    if n2 is None:
        return p, b, m, pos, w, edges
    pos2 = rng.uniform(0.0, box, (n2, 3))
    w2 = rng.uniform(0.5, 1.5, n2)
    q = Particles(positions=pos2, weights=w2)
    return p, q, b, m, pos, w, pos2, w2, edges



def test_autocorrelation_is_cucount_ordered_and_normalised():
    lsstypes = pytest.importorskip("lsstypes")
    p, b, m, pos, w, edges = _setup()
    c = count2(p, battrs=b, mattrs=m)["weight"]

    assert isinstance(c, lsstypes.Count2)
    raw = radius_softmax_histogram(
        pos, bin_edges=edges, mode="hard", boxsize=100.0, r_max=edges[-1],
        weights_query=w, weights_source=w, self_query=True,
    )
    # cucount reports an autocorrelation as ordered pairs.
    np.testing.assert_allclose(np.asarray(c.values("counts")), 2.0 * np.asarray(raw),
                               rtol=1e-14, atol=0.0)
    want_norm = float(np.sum(w) ** 2 - np.sum(w * w))
    np.testing.assert_allclose(np.asarray(c.norm), want_norm, rtol=1e-14)
    np.testing.assert_allclose(np.asarray(c.values("normalized_counts")),
                               np.asarray(c.values("counts")) / want_norm,
                               rtol=1e-14)
    assert c.attrs["wsum"][0] == pytest.approx(np.sum(w))
    assert c.attrs["wsum"][1] == pytest.approx(np.sum(w))
    np.testing.assert_allclose(c.edges("s"), np.stack([edges[:-1], edges[1:]], -1))
    np.testing.assert_allclose(c.coords("s"), 0.5 * (edges[:-1] + edges[1:]))


def test_cross_count_is_each_pair_once():
    lsstypes = pytest.importorskip("lsstypes")
    p, q, b, m, pos, w, pos2, w2, edges = _setup(n2=150)
    c = count2(p, q, battrs=b, mattrs=m)["weight"]

    raw = radius_softmax_histogram(
        pos, pos2, bin_edges=edges, mode="hard", boxsize=100.0,
        r_max=edges[-1], weights_query=w, weights_source=w2,
        self_query=False, pair_convention="unique",
    )
    np.testing.assert_allclose(np.asarray(c.values("counts")), np.asarray(raw),
                               rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(np.asarray(c.norm), np.sum(w) * np.sum(w2),
                               rtol=1e-14)
    assert isinstance(c, lsstypes.Count2)


def test_soft_counts_are_the_gaussian_kernel():
    pytest.importorskip("lsstypes")
    p, b, m, pos, w, edges = _setup()
    c = count2_soft(p, battrs=b, mattrs=m)["weight"]

    raw = radius_softmax_histogram(
        pos, bin_edges=edges, mode="gaussian", soft_alpha=0.5,
        boxsize=100.0, r_max=edges[-1], weights_query=w,
        weights_source=w, self_query=True, soft_pad=2.0,
    )
    np.testing.assert_allclose(np.asarray(c.values("counts")), 2.0 * np.asarray(raw),
                               rtol=1e-14, atol=0.0)
    assert c.attrs["soft_alpha"] == 0.5
    assert c.attrs["soft_norm"] == "gaussian"
    assert c.attrs["soft_pad"] == 2.0
    # Same normalisation as the hard count: only the binning changes.
    want_norm = float(np.sum(w) ** 2 - np.sum(w * w))
    np.testing.assert_allclose(np.asarray(c.norm), want_norm, rtol=1e-14)


def test_soft_padding_feeds_the_outer_bins():
    pytest.importorskip("lsstypes")
    # A dense small box so the first bin actually contains pairs: with the
    # default _setup geometry the [1, 1.5) shell is empty at 256 particles and
    # the lower pad has nothing to add.
    p, b, m, pos, w, edges = _setup(n=256, seed=0, box=30.0)
    assert edges[-1] < 15.0  # upper pad still below L/2
    padded = count2_soft(p, battrs=b, mattrs=m)["weight"]
    bare = count2_soft(p, battrs=b, mattrs=m, soft_pad=0)["weight"]
    cp = np.asarray(padded.values("counts"))
    cb = np.asarray(bare.values("counts"))
    assert cp.shape == cb.shape == (edges.size - 1,)
    # Pads only add pairs within ~2 kernel widths of each edge, so the deep
    # interior bins are untouched; the first/last bins gain the missing tails.
    np.testing.assert_allclose(cp[4:-2], cb[4:-2], rtol=1e-6, atol=0.0)
    assert cp[0] > cb[0]
    assert cp[-1] > cb[-1]
    assert padded.attrs["soft_pad"] == 2.0


def test_soft_pad_equals_an_explicitly_extended_grid():
    from jzradius.histogram import _soft_continuation_edges_eager

    rng = np.random.default_rng(5)
    pos = rng.uniform(0.0, 100.0, (256, 3))
    edges = np.linspace(1.0, 25.0, 9)
    ext, n_low = _soft_continuation_edges_eager(edges, 2.0, 0.5, 100.0)
    assert ext.size > edges.size  # the lower pad would cross zero and is dropped
    kwargs = dict(mode="gaussian", soft_alpha=0.5, boxsize=100.0,
                  weights_query=None, weights_source=None, self_query=True)
    padded = radius_softmax_histogram(pos, bin_edges=edges, soft_pad=2.0,
                                      **kwargs)
    manual = radius_softmax_histogram(pos, bin_edges=ext,
                                      r_max=float(ext[-1]), **kwargs)
    np.testing.assert_allclose(
        np.asarray(padded),
        np.asarray(manual)[n_low:n_low + edges.size - 1],
        rtol=1e-10, atol=0.0,
    )


def test_soft_pad_continuation_follows_a_log_grid():
    from jzradius.histogram import _soft_continuation_edges_eager

    edges = np.geomspace(1.0, 25.0, 7)
    ext, n_low = _soft_continuation_edges_eager(edges, 2.0, 0.5, 0.0)
    assert n_low >= 1
    ratios = np.exp(np.diff(np.log(ext)))
    np.testing.assert_allclose(ratios, ratios[0], rtol=1e-12)


def test_soft_padding_is_rejected_for_hard_counts():
    pos = np.zeros((8, 3))
    with pytest.raises(NotImplementedError, match="gaussian"):
        radius_softmax_histogram(
            pos, bin_edges=np.linspace(1.0, 10.0, 5), mode="hard",
            boxsize=100.0, soft_pad=2.0,
        )


def test_soft_sigma_maps_to_alpha_on_a_uniform_grid():
    pytest.importorskip("lsstypes")
    rng = np.random.default_rng(4)
    pos = rng.uniform(0.0, 100.0, (128, 3))
    edges = np.linspace(1.0, 25.0, 9)
    p = Particles(positions=pos)
    b = BinAttrs(s=edges)
    c = count2_soft(p, battrs=b, mattrs=MeshAttrs(boxsize=100.0),
                    soft_sigma=0.5 * np.diff(edges)[0] * 0.8)
    assert c["weight"].attrs["soft_alpha"] == pytest.approx(0.4)


def test_soft_sigma_that_varies_per_bin_is_rejected():
    pytest.importorskip("lsstypes")
    rng = np.random.default_rng(4)
    pos = rng.uniform(0.0, 100.0, (64, 3))
    b = BinAttrs(s=np.geomspace(1.0, 25.0, 6))
    with pytest.raises(NotImplementedError, match="fixed fraction"):
        count2_soft(Particles(positions=pos), battrs=b,
                    mattrs=MeshAttrs(boxsize=100.0), soft_sigma=0.3)


def test_unsupported_requests_raise():
    pytest.importorskip("lsstypes")
    pos = np.zeros((8, 3))
    p = Particles(positions=pos)
    b = BinAttrs(s=np.linspace(1.0, 10.0, 5))
    m = MeshAttrs(boxsize=100.0)
    with pytest.raises(RadiusConfigError, match="mu must be"):
        BinAttrs(s=np.linspace(1.0, 10.0, 5), mu=[0.0, 1.0])
    with pytest.raises(RadiusConfigError, match="mu is the second axis"):
        BinAttrs(mu=([0.0, 1.0], "z"))
    with pytest.raises(RadiusConfigError, match="k is the second axis"):
        BinAttrs(k=np.linspace(0.0, 1.0, 5))
    with pytest.raises(NotImplementedError, match="soft_norm"):
        count2_soft(p, battrs=b, mattrs=m, soft_norm="softmax")
    with pytest.raises(NotImplementedError, match="quadrature"):
        count2_soft(p, battrs=b, mattrs=m, soft_mu_bins=64)
    with pytest.raises(NotImplementedError, match="spin"):
        Particles(positions=pos, spin_values=np.zeros(8))


def test_pole_axis_is_validated():
    with pytest.raises(RadiusConfigError, match="strictly increasing"):
        BinAttrs(s=np.linspace(1.0, 10.0, 5), pole=([2, 0], "z"))
    with pytest.raises(RadiusConfigError, match="los must be"):
        BinAttrs(s=np.linspace(1.0, 10.0, 5), pole=([0, 2], "nope"))
    m_aniso = MeshAttrs(boxsize=(100.0, 100.0, 50.0))
    assert tuple(m_aniso.boxsize) == (100.0, 100.0, 50.0)
    with pytest.raises(RadiusConfigError, match="boxsize"):
        MeshAttrs(boxsize=(100.0, -50.0, 50.0))
    b = BinAttrs(s=np.linspace(1.0, 10.0, 5), pole=([0, 2, 4], "midpoint"))
    assert b.pole == ((0, 2, 4), "midpoint")


def test_hard_poles_are_count2poles():
    lsstypes = pytest.importorskip("lsstypes")
    p, _, m, pos, w, edges = _setup()
    b = BinAttrs(s=edges, pole=([0, 2], "z"))
    c = count2(p, battrs=b, mattrs=m)["weight"]

    assert isinstance(c, lsstypes.Count2Poles)
    assert list(c.ells) == [0, 2]
    raw = radius_softmax_histogram(
        pos, bin_edges=edges, mode="hard", boxsize=100.0, r_max=edges[-1],
        weights_query=w, weights_source=w, self_query=True,
        ells=(0, 2), los="z",
    )
    for ill, ell in enumerate(c.ells):
        pole = c.get(ells=ell)
        np.testing.assert_allclose(
            np.asarray(pole.values("counts")), 2.0 * np.asarray(raw)[:, ill],
            rtol=1e-14, atol=0.0,
        )
        assert pole.ell == (0, 2)[ill]
    assert pole.attrs["ells"] == [0, 2]
    assert pole.attrs["los"] == "z"


def test_soft_poles_monopole_is_the_isotropic_soft_count():
    lsstypes = pytest.importorskip("lsstypes")
    p, _, m, pos, w, edges = _setup()
    b_pole = BinAttrs(s=edges, pole=([0, 2], "midpoint"))
    poles = count2_soft(p, battrs=b_pole, mattrs=m)["weight"]
    flat = count2_soft(p, battrs=BinAttrs(s=edges), mattrs=m)["weight"]

    assert isinstance(poles, lsstypes.Count2Poles)
    np.testing.assert_allclose(
        np.asarray(poles.get(0).values("counts")),
        np.asarray(flat.values("counts")),
        rtol=1e-13, atol=1e-8,
    )


def test_non_periodic_box_is_served():
    pytest.importorskip("lsstypes")
    p, _, _, pos, w, edges = _setup()
    m = MeshAttrs(boxsize=100.0, periodic=False)
    assert m.periodic is False and m.boxsize == 0.0
    c = count2(p, battrs=BinAttrs(s=edges), mattrs=m)["weight"]
    raw = radius_softmax_histogram(
        pos, bin_edges=edges, mode="hard", boxsize=0.0, periodic=False,
        r_max=edges[-1], weights_query=w, weights_source=w, self_query=True,
    )
    np.testing.assert_allclose(np.asarray(c.values("counts")),
                               2.0 * np.asarray(raw), rtol=1e-14, atol=0.0)


def test_compute_norm2_matches_cucount_formulas():
    p, b, m, pos, w, edges = _setup()
    n_auto, wsum = compute_norm2(p, return_sum_weights=True)
    assert float(n_auto) == pytest.approx(np.sum(w) ** 2 - np.sum(w * w), rel=1e-14)
    assert [float(x) for x in wsum] == pytest.approx([np.sum(w), np.sum(w)])
    q = Particles(positions=pos[:100], weights=w[:100])
    n_cross = compute_norm2(p, q)
    assert float(n_cross) == pytest.approx(np.sum(w) * np.sum(w[:100]), rel=1e-14)


def test_matches_cucount_when_available():
    pytest.importorskip("lsstypes")
    cucount_types = pytest.importorskip("cucount.types")
    cucount_jax = pytest.importorskip("cucount.jax")

    rng = np.random.default_rng(7)
    pos = rng.uniform(0.0, 100.0, (200, 3))
    pos2 = rng.uniform(0.0, 100.0, (120, 3))
    w = rng.uniform(0.5, 1.5, 200)
    w2 = rng.uniform(0.5, 1.5, 120)
    edges = np.geomspace(1.0, 25.0, 9)

    jb, jm = BinAttrs(s=edges), MeshAttrs(boxsize=100.0)
    cp, cq = (cucount_jax.Particles(positions=pos, weights=w),
              cucount_jax.Particles(positions=pos2, weights=w2))
    cb = cucount_jax.BinAttrs(s=edges)
    cm_auto = cucount_jax.MeshAttrs(cp, boxsize=100.0, battrs=cb, periodic=True)
    cm_cross = cucount_jax.MeshAttrs(cp, cq, boxsize=100.0, battrs=cb, periodic=True)

    ours = count2(Particles(positions=pos, weights=w), battrs=jb, mattrs=jm)["weight"]
    theirs = cucount_types.count2(cp, battrs=cb, mattrs=cm_auto)["weight"]
    np.testing.assert_allclose(np.asarray(ours.values("counts")),
                               np.asarray(theirs.values("counts")),
                               rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(np.asarray(ours.norm), np.asarray(theirs.norm),
                               rtol=1e-14)

    ours = count2(Particles(positions=pos, weights=w),
                  Particles(positions=pos2, weights=w2),
                  battrs=jb, mattrs=jm)["weight"]
    theirs = cucount_types.count2(cp, cq, battrs=cb, mattrs=cm_cross)["weight"]
    np.testing.assert_allclose(np.asarray(ours.values("counts")),
                               np.asarray(theirs.values("counts")),
                               rtol=1e-14, atol=0.0)
