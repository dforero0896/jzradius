"""Hard-count values and their exact weight derivative (Rev 4 O3, D017).

`mode="hard"` counts each accepted pair once in the half-open bin
``[edge_k, edge_{k+1})``, so

* the bin *assignment* is piecewise constant in the separations: the coordinate
  cotangent is identically zero,
* the count is linear in the pair weights ``a_ij = wq_i * ws_j``: the weight
  cotangent is **not** zero and equals the count of the bin the pair falls in,
  contracted with the output cotangent.

The oracle here is a brute-force bin indicator built from
:func:`jzradius.reference.reference_pairs` (tiny N, unit tier), which pins the
half-open rule and the input-index orientation of ``unique`` pairs without
needing pyfcfc.  Exactness of the same values against pyfcfc's own traversal is
covered by ``tests/test_hard_mode.py`` and ``tests/test_phase_o_gate.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

import jax
import jax.numpy as jnp

from jzradius import radius_softmax_histogram
from jzradius.reference import reference_pairs, pair_weights

pytestmark = pytest.mark.unit

BOX = 2.0
EDGES = np.array([0.0, 0.2, 0.4, 0.6])
R_MAX = float(EDGES[-1])


def _cloud(n, seed, lo=0.9, hi=1.1):
    rng = np.random.default_rng(seed)
    return rng.uniform(lo, hi, size=(n, 3))


def _hard_oracle(pos_q, pos_s, *, self_query, weights_q=None, weights_s=None,
                 pair_scale=1.0, cotangent=None):
    """Histogram (and, given a cotangent, its weight gradients) by brute force.

    ``unique`` self pairs are enumerated as ``i < j`` in *input* index space by
    :func:`jzradius.reference.reference_pairs`, which is exactly the D010
    orientation the kernels apply, so ``a_ij = wq_i * ws_j`` needs no fixing up.
    """
    i, j, r = reference_pairs(
        pos_q, pos_s, BOX, R_MAX, self_query=self_query,
        pair_convention="unique",
    )
    edges = jnp.asarray(EDGES, dtype=pos_q.dtype)
    n_bins = EDGES.size - 1
    # half-open bins: edges[k] <= r < edges[k+1]
    k = jnp.searchsorted(edges, r, side="right") - 1
    keep = (r >= edges[0]) & (r < edges[-1]) & (k >= 0) & (k < n_bins)
    k, i, j = k[keep], i[keep], j[keep]
    a = pair_weights(weights_q, weights_s, i, j, pos_q.dtype) * pair_scale
    hist = jnp.zeros(n_bins, dtype=pos_q.dtype).at[k].add(a)
    if cotangent is None:
        return hist
    g = jnp.asarray(cotangent, dtype=pos_q.dtype)
    gk = g[k]
    wq_v = (weights_q if weights_q is not None else jnp.ones(pos_q.shape[0]))
    ws_v = (weights_s if weights_s is not None else jnp.ones(pos_s.shape[0]))
    gwq = jnp.zeros(pos_q.shape[0], dtype=pos_q.dtype).at[i].add(
        gk * jnp.asarray(ws_v, dtype=pos_q.dtype)[j])
    gws = jnp.zeros(pos_s.shape[0], dtype=pos_q.dtype).at[j].add(
        gk * jnp.asarray(wq_v, dtype=pos_q.dtype)[i])
    return hist, gwq * pair_scale, gws * pair_scale


def _call(pos_q, pos_s=None, *, weights_q=None, weights_s=None, self_query=False):
    return radius_softmax_histogram(
        pos_q,
        None if self_query else pos_s,
        bin_edges=EDGES,
        boxsize=BOX,
        r_max=R_MAX,
        weights_query=weights_q,
        weights_source=weights_s,
        self_query=self_query,
        pair_convention="unique",
        mode="hard",
        leaf_size=8,
    )


def test_hard_values_match_bin_indicator_self():
    pos = jnp.asarray(_cloud(40, seed=31))
    got = np.asarray(_call(pos, self_query=True))
    want = np.asarray(_hard_oracle(pos, pos, self_query=True))
    assert want.sum() > 0
    np.testing.assert_array_equal(got, want)


def test_hard_values_match_bin_indicator_weighted_cross():
    q = jnp.asarray(_cloud(30, seed=32))
    s = jnp.asarray(_cloud(36, seed=33))
    wq = jnp.asarray(np.linspace(0.5, 1.5, q.shape[0]))
    ws = jnp.asarray(np.linspace(2.0, 0.5, s.shape[0]))
    got = np.asarray(_call(q, s, weights_q=wq, weights_s=ws))
    want = np.asarray(_hard_oracle(q, s, self_query=False, weights_q=wq,
                                   weights_s=ws))
    np.testing.assert_allclose(got, want, rtol=1e-13, atol=0.0)


def test_hard_coordinate_gradient_is_exactly_zero():
    pos = jnp.asarray(_cloud(24, seed=34))
    grad = np.asarray(jax.grad(lambda p: jnp.sum(_call(p, self_query=True)))(pos))
    np.testing.assert_array_equal(grad, np.zeros_like(grad))


def test_hard_weight_gradient_matches_finite_differences_self():
    pos = jnp.asarray(_cloud(40, seed=35))
    wq_np = np.linspace(0.5, 2.0, pos.shape[0])
    wq = jnp.asarray(wq_np)
    g = jnp.asarray(np.linspace(0.3, -0.7, EDGES.size - 1))

    def loss(w):
        return jnp.dot(g, _call(pos, weights_q=w, self_query=True))

    analytic = np.asarray(jax.grad(loss)(wq))
    assert np.abs(analytic).max() > 0.0, "hard counts must depend on the weights"
    # Hard counts are linear in the weights and the pair set does not move when
    # only weights change, so the central difference is exact to round-off.
    h = 1e-4
    fd = np.zeros_like(analytic)
    for k in range(analytic.size):
        e = np.zeros_like(wq_np)
        e[k] = h
        plus = float(loss(jnp.asarray(wq_np + e)))
        minus = float(loss(jnp.asarray(wq_np - e)))
        fd[k] = (plus - minus) / (2.0 * h)
    np.testing.assert_allclose(analytic, fd, rtol=1e-7, atol=1e-9)


def test_hard_weight_gradient_matches_oracle_cross():
    q = jnp.asarray(_cloud(28, seed=36))
    s = jnp.asarray(_cloud(34, seed=37))
    wq = jnp.asarray(np.linspace(0.5, 1.5, q.shape[0]))
    ws = jnp.asarray(np.linspace(2.0, 0.5, s.shape[0]))
    rng = np.random.default_rng(5)
    g = jnp.asarray(rng.normal(size=EDGES.size - 1))

    def loss(a, b):
        return jnp.dot(g, _call(q, s, weights_q=a, weights_s=b))

    got_q_a, got_s_a = jax.grad(loss, argnums=(0, 1))(wq, ws)
    got_q, got_s = np.asarray(got_q_a), np.asarray(got_s_a)
    _, want_q, want_s = _hard_oracle(q, s, self_query=False, weights_q=wq,
                                     weights_s=ws, cotangent=g)
    np.testing.assert_allclose(got_q, np.asarray(want_q), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(got_s, np.asarray(want_s), rtol=1e-12, atol=1e-14)
