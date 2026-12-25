"""Jackknife split counts (M10.3): exact parity with cucount's raw/reference path.

Conventions under test
----------------------
* ``Particles(splits=labels)`` with ``spattrs=SplitAttrs(mode='jackknife',
  nsplits=N)`` returns an ``lsstypes.Count2Jackknife``.
* Raw blocks are ordered ``ii[0..N-1]``, ``ij[0..N-1]``, ``ji[0..N-1]``:
  same-split pairs in ``ii``; cross-split pairs in ``ij`` keyed by the query
  split and ``ji`` keyed by the source split.
* Norms and per-block weight sums follow cucount: autocorrelation
  ``w_s^2 - w2_s``, cross ``wq_s * ws_not`` / ``wq_not * ws_s``.
* jzradius counts each unordered pair once, so the ``ii`` raw blocks are
  already the autocorrelation/self-corrected counts (no diagonal subtraction
  needed in the wrapper).
"""

import numpy as np
import pytest

import jax
import jax.numpy as jnp

from jzradius.types import (
    BinAttrs,
    MeshAttrs,
    Particles,
    SplitAttrs,
    count2,
    count2_soft,
)

cucount_jax = pytest.importorskip("cucount.jax")
from cucount.types import count2 as oracle_count2  # noqa: E402

pytestmark = pytest.mark.unit


def _catalog(seed, n, box=100.0, n_bins=6):
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0.0, box, size=(n, 3)) if box is not None else rng.normal(
        scale=10.0, size=(n, 3)
    )
    w = rng.uniform(0.5, 1.5, size=(n,))
    edges = np.geomspace(1.0, 30.0, n_bins + 1)
    return pos, w, edges


def _oracle_particle(pos, weights, splits=None):
    kw = dict(positions=pos, weights=weights)
    if splits is not None:
        # cucount's split buffer is an int64 value column.
        kw["splits"] = np.asarray(splits, dtype=np.int64)
    return cucount_jax.Particles(**kw)


def _blocks(count):
    """Return {(realization, cross): leaf} for a Count2Jackknife."""
    out = {}
    for realization in count.realizations:
        for cross in ("ii", "ij", "ji"):
            out[(realization, cross)] = count.get(
                realization=realization, cross=cross
            )
    return out


def _assert_same_jackknife(got, want):
    gb, wb = _blocks(got), _blocks(want)
    assert gb.keys() == wb.keys()
    for key in gb:
        g, w = gb[key], wb[key]
        np.testing.assert_allclose(
            np.asarray(g.values("counts")),
            np.asarray(w.values("counts")),
            rtol=1e-13,
            atol=1e-13,
        )
        np.testing.assert_allclose(
            np.asarray(g.norm), np.asarray(w.norm), rtol=1e-13, atol=1e-13
        )
        np.testing.assert_allclose(
            np.asarray(g.attrs["wsum"]),
            np.asarray(w.attrs["wsum"]),
            rtol=1e-13,
            atol=1e-13,
        )


@pytest.mark.parametrize("nsplits", [1, 3, 4])
@pytest.mark.parametrize("periodic", [False, True])
def test_cross_jackknife_matches_cucount(nsplits, periodic):
    box = 42.0  # r_max=30 > L/2 tests the minimum-image convention too
    pos1, w1, edges = _catalog(101, 220, box=box)
    pos2, w2, _ = _catalog(102, 190, box=box)
    rng = np.random.default_rng(103)
    sp1 = rng.integers(0, nsplits, size=pos1.shape[0], dtype=np.int32)
    sp2 = rng.integers(0, nsplits, size=pos2.shape[0], dtype=np.int32)

    jp = (
        Particles(pos1, w1, splits=sp1),
        Particles(pos2, w2, splits=sp2),
    )
    cp = (_oracle_particle(pos1, w1, sp1), _oracle_particle(pos2, w2, sp2))
    battrs = BinAttrs(s=edges)
    cb = cucount_jax.BinAttrs(s=edges)
    spattrs = SplitAttrs(mode="jackknife", nsplits=nsplits)
    cspattrs = cucount_jax.SplitAttrs(mode="jackknife", nsplits=nsplits)

    mattrs = MeshAttrs(
        *jp, boxsize=box, battrs=battrs, periodic=periodic
    )
    cmattrs = cucount_jax.MeshAttrs(
        *cp, boxsize=box, battrs=cb, periodic=periodic
    )
    got = count2(
        *jp, battrs=battrs, mattrs=mattrs, spattrs=spattrs
    )["weight"]
    want = oracle_count2(
        *cp, battrs=cb, mattrs=cmattrs, spattrs=cspattrs
    )["weight"]
    _assert_same_jackknife(got, want)


@pytest.mark.parametrize("nsplits", [1, 4])
@pytest.mark.parametrize("periodic", [False, True])
def test_autocorrelation_jackknife_matches_cucount(nsplits, periodic):
    box = 42.0
    pos, w, edges = _catalog(201, 240, box=box)
    rng = np.random.default_rng(202)
    labels = rng.integers(0, nsplits, size=pos.shape[0], dtype=np.int32)

    jp = (Particles(pos, w, splits=labels),)
    cp = (_oracle_particle(pos, w, labels),)
    battrs = BinAttrs(s=edges)
    cb = cucount_jax.BinAttrs(s=edges)
    spattrs = SplitAttrs(mode="jackknife", nsplits=nsplits)
    cspattrs = cucount_jax.SplitAttrs(mode="jackknife", nsplits=nsplits)

    mattrs = MeshAttrs(
        *jp, boxsize=box, battrs=battrs, periodic=periodic
    )
    cmattrs = cucount_jax.MeshAttrs(
        *cp, boxsize=box, battrs=cb, periodic=periodic
    )
    got = count2(
        *jp, battrs=battrs, mattrs=mattrs, spattrs=spattrs
    )["weight"]
    want = oracle_count2(
        *cp, battrs=cb, mattrs=cmattrs, spattrs=cspattrs
    )["weight"]
    _assert_same_jackknife(got, want)


def test_jackknife_field_and_ell_structure():
    nsplits = 3
    pos, w, edges = _catalog(301, 80)
    rng = np.random.default_rng(302)
    labels = rng.integers(0, nsplits, size=pos.shape[0], dtype=np.int32)
    battrs = BinAttrs(s=edges, pole=([0, 2], "z"))
    mattrs = MeshAttrs(boxsize=100.0, battrs=battrs, periodic=False)
    got = count2(
        Particles(pos, w, splits=labels),
        battrs=battrs,
        mattrs=mattrs,
        spattrs=SplitAttrs(mode="jackknife", nsplits=nsplits),
    )["weight"]
    assert set(got.realizations) == set(range(nsplits))
    assert got.nrealizations == nsplits
    for realization in got.realizations:
        for cross in ("ii", "ij", "ji"):
            leaf = got.get(realization=realization, cross=cross)
            assert list(leaf.get(ells=0).coords()) == ["s"]
            assert leaf.get(ells=0).ell == 0 and leaf.get(ells=2).ell == 2
            counts = np.stack(
                [np.asarray(leaf.get(ells=ell).values("counts")) for ell in (0, 2)]
            )
            assert counts.shape == (2, len(edges) - 1)


def test_jackknife_blocks_partition_pairs():
    nsplits = 3
    pos1, w1, edges = _catalog(401, 120)
    pos2, w2, _ = _catalog(402, 100)
    rng = np.random.default_rng(403)
    sp1 = rng.integers(0, nsplits, size=pos1.shape[0], dtype=np.int32)
    sp2 = rng.integers(0, nsplits, size=pos2.shape[0], dtype=np.int32)
    p1 = Particles(pos1, w1, splits=sp1)
    p2 = Particles(pos2, w2, splits=sp2)
    battrs = BinAttrs(s=edges)
    mattrs = MeshAttrs(boxsize=100.0, battrs=battrs, periodic=False)
    spattrs = SplitAttrs(mode="jackknife", nsplits=nsplits)
    got = count2(p1, p2, battrs=battrs, mattrs=mattrs,
                 spattrs=spattrs)["weight"]
    plain = count2(
        Particles(pos1, w1), Particles(pos2, w2), battrs=battrs,
        mattrs=mattrs,
    )["weight"].values("counts")
    ii = np.stack(
        [np.asarray(got.get(realization=s, cross="ii").values("counts"))
         for s in range(nsplits)]
    )
    ij = np.stack(
        [np.asarray(got.get(realization=s, cross="ij").values("counts"))
         for s in range(nsplits)]
    )
    ji = np.stack(
        [np.asarray(got.get(realization=s, cross="ji").values("counts"))
         for s in range(nsplits)]
    )
    np.testing.assert_allclose(ii.sum(axis=0) + ij.sum(axis=0), plain,
                               rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(ij.sum(axis=0), ji.sum(axis=0),
                               rtol=1e-13, atol=1e-13)


def test_jackknife_weight_and_position_gradients_finite_difference():
    nsplits = 2
    pos1, w1, edges = _catalog(501, 36)
    pos2, w2, _ = _catalog(502, 30)
    rng = np.random.default_rng(503)
    sp1 = rng.integers(0, nsplits, size=pos1.shape[0], dtype=np.int32)
    sp2 = rng.integers(0, nsplits, size=pos2.shape[0], dtype=np.int32)
    battrs = BinAttrs(s=edges)
    mattrs = MeshAttrs(boxsize=100.0, battrs=battrs, periodic=False)
    spattrs = SplitAttrs(mode="jackknife", nsplits=nsplits)
    coeff = jnp.asarray(rng.normal(size=(3 * nsplits, len(edges) - 1)))

    def loss(q, s, wq, ws):
        p1 = Particles(q, wq, splits=sp1)
        p2 = Particles(s, ws, splits=sp2)
        out = count2(p1, p2, battrs=battrs, mattrs=mattrs,
                     spattrs=spattrs)["weight"]
        total = 0.0
        ib = 0
        for cross in ("ii", "ij", "ji"):
            for realization in range(nsplits):
                leaf = out.get(realization=realization, cross=cross)
                total = total + jnp.sum(leaf.values("counts") * coeff[ib])
                ib += 1
        return total

    gq, gs, gwq, gws = jax.grad(loss, argnums=(0, 1, 2, 3))(
        jnp.asarray(pos1), jnp.asarray(pos2), jnp.asarray(w1),
        jnp.asarray(w2),
    )
    tq = jnp.asarray(rng.normal(size=pos1.shape))
    ts = jnp.asarray(rng.normal(size=pos2.shape))
    twq = jnp.asarray(rng.normal(size=w1.shape))
    tws = jnp.asarray(rng.normal(size=w2.shape))
    analytic = (
        jnp.sum(gq * tq) + jnp.sum(gs * ts)
        + jnp.sum(gwq * twq) + jnp.sum(gws * tws)
    )
    eps = 1e-5
    plus = loss(
        jnp.asarray(pos1) + eps * tq, jnp.asarray(pos2) + eps * ts,
        jnp.asarray(w1) + eps * twq, jnp.asarray(w2) + eps * tws,
    )
    minus = loss(
        jnp.asarray(pos1) - eps * tq, jnp.asarray(pos2) - eps * ts,
        jnp.asarray(w1) - eps * twq, jnp.asarray(w2) - eps * tws,
    )
    numeric = (plus - minus) / (2.0 * eps)
    np.testing.assert_allclose(analytic, numeric, rtol=1e-5, atol=1e-7)


def test_jackknife_validation_errors():
    pos, w, edges = _catalog(601, 32)
    rng = np.random.default_rng(602)
    labels = rng.integers(0, 2, size=pos.shape[0], dtype=np.int32)
    battrs = BinAttrs(s=edges)
    mattrs = MeshAttrs(boxsize=100.0, battrs=battrs, periodic=False)
    spattrs = SplitAttrs(mode="jackknife", nsplits=2)

    # Missing split labels when spattrs requests jackknife.
    with pytest.raises(Exception):
        count2(Particles(pos, w), battrs=battrs, mattrs=mattrs,
               spattrs=spattrs)
    # Split labels without jackknife spattrs.
    with pytest.raises(Exception):
        count2(Particles(pos, w, splits=labels), battrs=battrs,
               mattrs=mattrs)
    # Labels outside [0, nsplits).
    bad = np.zeros(pos.shape[0], dtype=np.int32)
    bad[0] = 2
    with pytest.raises(Exception):
        count2(Particles(pos, w, splits=bad), battrs=battrs,
               mattrs=mattrs, spattrs=spattrs)
    # Wrong label shape.
    with pytest.raises(Exception):
        Particles(pos, w, splits=labels[:-1])
    # Soft counts reject splits (cucount's soft kernel does not serve them).
    with pytest.raises(NotImplementedError):
        count2_soft(
            Particles(pos, w, splits=labels), battrs=battrs,
            mattrs=mattrs, spattrs=spattrs,
        )


def test_split_attrs_validation():
    sp0 = SplitAttrs()
    assert sp0.nsplits == 0
    sp3 = SplitAttrs(mode="jackknife", nsplits=3)
    assert sp3.nsplits == 3 and sp3.mode == "jackknife"
    with pytest.raises(Exception):
        SplitAttrs(mode="jackknife", nsplits=0)
    with pytest.raises(NotImplementedError):
        SplitAttrs(mode="bootstrap", nsplits=2)
