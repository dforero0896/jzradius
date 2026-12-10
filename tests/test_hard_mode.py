"""Hard-count mode against pyfcfc's standard traversal.

pyfcfc's hard counts are the exactness oracle.  Self pairs are ordered in
pyfcfc, so a jzradius ``unique`` histogram is multiplied by two.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("pyfcfc", reason="optional external cross-check")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from jzradius import radius_softmax_histogram  # noqa: E402

from .oracle_pyfcfc import hard_counts  # noqa: E402

pytestmark = pytest.mark.slow

BOX = 2.0
EDGES = np.array([0.0, 0.2, 0.4, 0.6])


def _cloud(n, seed, lo=0.9, hi=1.1):
    rng = np.random.default_rng(seed)
    return rng.uniform(lo, hi, size=(n, 3))


def _ours(pos, *, weights=None, pos_s=None, weights_s=None):
    kwargs = {}
    if weights is not None:
        kwargs["weights_query"] = weights
        if pos_s is None:
            # jzradius treats a missing weight array as ones; supply both so
            # the pair weight is w_i * w_j, matching pyfcfc's auto count.
            kwargs["weights_source"] = weights
    if pos_s is not None:
        kwargs["pos_source"] = pos_s
        kwargs["self_query"] = False
        if weights_s is not None:
            kwargs["weights_source"] = weights_s
    else:
        kwargs["self_query"] = True
        kwargs["pair_convention"] = "unique"
    return np.asarray(
        radius_softmax_histogram(
            pos,
            bin_edges=EDGES,
            boxsize=BOX,
            r_max=float(EDGES[-1]),
            mode="hard",
            **kwargs,
        )
    )


def test_hard_self_matches_pyfcfc():
    pos = _cloud(60, seed=3)
    ours = 2.0 * _ours(pos)
    theirs = hard_counts(pos, edges=EDGES, box=BOX)
    np.testing.assert_allclose(ours, theirs, rtol=0, atol=0)


def test_hard_self_weighted_matches_pyfcfc():
    pos = _cloud(60, seed=4)
    weights = np.linspace(0.5, 2.0, len(pos))
    ours = 2.0 * _ours(pos, weights=weights)
    theirs = hard_counts(pos, edges=EDGES, box=BOX, weights=weights)
    np.testing.assert_allclose(ours, theirs, rtol=1e-12, atol=0)


def test_hard_cross_matches_pyfcfc():
    q = _cloud(40, seed=5)
    s = _cloud(50, seed=6)
    ours = _ours(q, pos_s=s)
    theirs = hard_counts(q, s, edges=EDGES, box=BOX)
    np.testing.assert_allclose(ours, theirs, rtol=0, atol=0)


def test_hard_cross_weighted_matches_pyfcfc():
    q = _cloud(40, seed=7)
    s = _cloud(50, seed=8)
    wq = np.linspace(0.5, 1.5, len(q))
    ws = np.linspace(2.0, 0.5, len(s))
    ours = _ours(q, weights=wq, pos_s=s, weights_s=ws)
    theirs = hard_counts(
        q, s, edges=EDGES, box=BOX, weights_q=wq, weights_s=ws
    )
    np.testing.assert_allclose(ours, theirs, rtol=1e-12, atol=0)


def test_hard_mode_has_zero_gradient():
    pos = jnp.asarray(_cloud(20, seed=9))

    def loss(p):
        return jnp.sum(
            radius_softmax_histogram(
                p,
                bin_edges=EDGES,
                boxsize=BOX,
                r_max=float(EDGES[-1]),
                mode="hard",
                self_query=True,
                pair_convention="unique",
            )
        )

    grad = jax.grad(loss)(pos)
    np.testing.assert_array_equal(np.asarray(grad), np.zeros_like(pos))
