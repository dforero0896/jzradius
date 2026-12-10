"""Convention tests for the pyfcfc oracle itself.

These are deliberately tiny (two points): they pin the ordered-count,
normalization, bin-edge, and cross-pair conventions before the oracle is used
to validate jzradius.  No jzradius call is involved here.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("pyfcfc", reason="optional external cross-check")

from .oracle_pyfcfc import (  # noqa: E402
    hard_counts,
    soft_adjoint,
    soft_counts,
)

pytestmark = pytest.mark.slow

BOX = 10.0
EDGES = np.array([0.0, 0.2, 0.4, 0.6])


def test_hard_auto_is_ordered_and_normalization_is_raw():
    pos = np.array([[0.0, 0.0, 0.0], [0.3, 0.0, 0.0]])
    counts = hard_counts(pos, edges=EDGES, box=BOX)
    # distance 0.3 lies in [0.2, 0.4); ordered auto pairs => 2
    np.testing.assert_array_equal(counts, [0.0, 2.0, 0.0])


def test_hard_auto_weighted_uses_product_weights():
    pos = np.array([[0.0, 0.0, 0.0], [0.3, 0.0, 0.0]])
    counts = hard_counts(
        pos, edges=EDGES, box=BOX, weights=np.array([2.0, 3.0])
    )
    # ordered: 2*3 + 3*2 = 12
    np.testing.assert_array_equal(counts, [0.0, 12.0, 0.0])


def test_hard_cross_is_full_ordered_product():
    q = np.array([[0.0, 0.0, 0.0]])
    s = np.array([[0.3, 0.0, 0.0]])
    counts = hard_counts(q, s, edges=EDGES, box=BOX)
    np.testing.assert_array_equal(counts, [0.0, 1.0, 0.0])


def test_hard_cross_weighted_uses_product_weights():
    q = np.array([[0.0, 0.0, 0.0]])
    s = np.array([[0.3, 0.0, 0.0]])
    counts = hard_counts(
        q, s, edges=EDGES, box=BOX,
        weights_q=np.array([2.0]), weights_s=np.array([3.0]),
    )
    np.testing.assert_array_equal(counts, [0.0, 6.0, 0.0])


def test_hard_bins_are_half_open_at_both_ends():
    # A pair exactly on an interior edge goes to the upper bin.
    pos = np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0]])
    counts = hard_counts(pos, edges=EDGES, box=BOX)
    np.testing.assert_array_equal(counts, [0.0, 2.0, 0.0])

    # A pair exactly on the last edge is dropped.
    pos = np.array([[0.0, 0.0, 0.0], [0.6, 0.0, 0.0]])
    counts = hard_counts(pos, edges=EDGES, box=BOX)
    np.testing.assert_array_equal(counts, [0.0, 0.0, 0.0])


def test_soft_adjoint_matches_finite_difference():
    pos = np.array([[0.0, 0.0, 0.0], [0.3, 0.0, 0.0]])
    weights = np.array([1.2, 0.7])
    cotangent = np.array([0.3, -0.7, 0.2])
    adj = soft_adjoint(
        pos,
        edges=EDGES,
        box=BOX,
        sigma=0.05,
        cotangent=cotangent,
        weights=weights,
    )
    grad = adj["grads"]["A"]

    def loss(p):
        return float(np.dot(cotangent, soft_counts(
            p, edges=EDGES, box=BOX, sigma=0.05, weights=weights
        )))

    eps = 1e-6
    fd = np.zeros_like(pos)
    for i in range(pos.shape[0]):
        for k in range(3):
            plus = pos.copy()
            minus = pos.copy()
            plus[i, k] += eps
            minus[i, k] -= eps
            fd[i, k] = (loss(plus) - loss(minus)) / (2.0 * eps)
    scale = max(np.abs(fd).max(), np.abs(grad).max(), 1e-30)
    assert np.abs(fd - grad).max() / scale < 1e-7


def test_soft_weight_adjoint_matches_finite_difference():
    pos = np.array([[0.0, 0.0, 0.0], [0.3, 0.0, 0.0]])
    weights = np.array([1.2, 0.7])
    cotangent = np.array([0.3, -0.7, 0.2])
    adj = soft_adjoint(
        pos,
        edges=EDGES,
        box=BOX,
        sigma=0.05,
        cotangent=cotangent,
        weights=weights,
        grad_wts=True,
    )
    grad = adj["grad_wts"]["A"]

    def loss(w):
        return float(np.dot(cotangent, soft_counts(
            pos, edges=EDGES, box=BOX, sigma=0.05, weights=w
        )))

    eps = 1e-6
    fd = np.zeros_like(weights)
    for i in range(weights.size):
        plus = weights.copy()
        minus = weights.copy()
        plus[i] += eps
        minus[i] -= eps
        fd[i] = (loss(plus) - loss(minus)) / (2.0 * eps)
    scale = max(np.abs(fd).max(), np.abs(grad).max(), 1e-30)
    assert np.abs(fd - grad).max() / scale < 1e-7


def test_soft_counts_conserve_hard_total():
    pos = np.array([[0.0, 0.0, 0.0], [0.3, 0.0, 0.0]])
    soft = soft_counts(pos, edges=EDGES, box=BOX, sigma=0.05)
    # Every pair contributes unit total weight across the bins.
    assert np.isclose(soft.sum(), 2.0, rtol=1e-12, atol=1e-12)
    assert np.all(soft >= 0.0)
