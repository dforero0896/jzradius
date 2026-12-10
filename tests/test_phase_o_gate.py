"""Gate O: hard counts match pyfcfc at the planned sizes.

Covers self/cross, weighted/unweighted, uniform/clustered catalogues, and the
N = 220 / 2 000 / 10 000 tiers from PLAN_ADDENDUM_REV4.  This replaces brute
force as the scalable exactness check.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("pyfcfc", reason="optional external cross-check")

from jzradius import radius_softmax_histogram  # noqa: E402

from .oracle_pyfcfc import hard_counts  # noqa: E402

pytestmark = pytest.mark.slow

BOX = 10.0
EDGES = np.array([0.0, 1.0, 2.0, 3.0])
SIZES = [220, 2000, 10000]
DISTRIBUTIONS = ["uniform", "clustered"]


def _cloud(kind, n, seed):
    rng = np.random.default_rng(seed)
    if kind == "uniform":
        return rng.uniform(0.0, BOX, size=(n, 3))
    centres = rng.uniform(2.0, 8.0, size=(max(1, n // 32), 3))
    labels = rng.integers(0, centres.shape[0], size=n)
    return centres[labels] + rng.normal(scale=0.2, size=(n, 3))


def _ours(pos, *, weights=None, pos_s=None, weights_s=None):
    kwargs = {}
    if weights is not None:
        kwargs["weights_query"] = weights
        if pos_s is None:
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


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("kind", DISTRIBUTIONS)
@pytest.mark.parametrize("weighted", [False, True], ids=["unit", "weighted"])
def test_hard_self_gate(n, kind, weighted):
    pos = _cloud(kind, n, seed=n + 1)
    weights = np.linspace(0.5, 2.0, n) if weighted else None
    ours = 2.0 * _ours(pos, weights=weights)
    theirs = hard_counts(pos, edges=EDGES, box=BOX, weights=weights)
    np.testing.assert_allclose(ours, theirs, rtol=1e-12, atol=0)


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("kind", DISTRIBUTIONS)
@pytest.mark.parametrize("weighted", [False, True], ids=["unit", "weighted"])
def test_hard_cross_gate(n, kind, weighted):
    q = _cloud(kind, n, seed=n + 2)
    s = _cloud(kind, n, seed=n + 3)
    wq = np.linspace(0.5, 1.5, n) if weighted else None
    ws = np.linspace(2.0, 0.5, n) if weighted else None
    ours = _ours(q, weights=wq, pos_s=s, weights_s=ws)
    theirs = hard_counts(
        q, s, edges=EDGES, box=BOX, weights_q=wq, weights_s=ws
    )
    np.testing.assert_allclose(ours, theirs, rtol=1e-12, atol=0)
