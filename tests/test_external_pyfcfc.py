"""Optional external cross-check against pyfcfc's soft-histogram adjoint.

pyfcfc (https://github.com/dforero0896/pyfcfc, branch ``main``) is an
independent implementation of soft pair counting and its reverse-mode
derivative: FCFC's tree-based pair counter plus a C adjoint.  It is not on
PyPI, so this test skips unless it is importable (see ``docs/examples.md`` for
the build recipe, including the ``PYFCFC_NO_LTO=1`` workaround and the
``.pyfcfc_site`` prefix this cluster uses).  Soft calls pass ``soft_pad=0.0``
to match jzradius' unpadded bin range.

Conventions: jzradius counts each unordered pair once
(``pair_convention="unique"``), pyfcfc counts ordered pairs, and pyfcfc's
Gaussian-style soft kernel has ``exp(-(s - c)^2 / (2 sigma^2))`` where jzradius
uses ``exp(-(r - c)^2 / T^2)``; hence ``sigma = T / sqrt(2)`` and counts
compare as ``2 * jzradius == pyfcfc``.  Self gradients use pyfcfc's cross
adjoint on two identical catalogues.  Positions are kept away from the
periodic seams and all separations stay below ``r_max`` so both codes are in
their smooth regime.

Marked ``slow``: it needs the optional dependency and is not part of the
default CPU tier.
"""

import numpy as np
import pytest

pytest.importorskip("pyfcfc", reason="optional external cross-check")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

jax.config.update("jax_enable_x64", True)

from pyfcfc.boxes import py_compute_cf  # noqa: E402

from jzradius import radius_softmax_histogram  # noqa: E402

from .oracle_pyfcfc import (  # noqa: E402
    soft_adjoint,
    soft_adjoint_self,
    soft_counts,
)

pytestmark = pytest.mark.slow

BOX = 1.0
R_MAX = 0.16
TEMPERATURE = 0.01
EDGES = np.linspace(0.0, R_MAX, 9)
CENTERS = 0.5 * (EDGES[1:] + EDGES[:-1])
SIGMA = TEMPERATURE / np.sqrt(2.0)


def _catalog(n=220, seed=7, spread=0.006):
    rng = np.random.default_rng(seed)
    centres = rng.uniform(0.3, 0.7, (18, 3))
    which = rng.integers(0, 18, n)
    return np.mod(centres[which] + rng.normal(scale=spread, size=(n, 3)), 1.0)


def _ours(x):
    return radius_softmax_histogram(
        x,
        bin_centers=CENTERS,
        temperature=TEMPERATURE,
        boxsize=BOX,
        r_max=R_MAX,
        self_query=True,
        pair_convention="unique",
    )


def test_counts_match_pyfcfc():
    pos = _catalog()
    weights = np.ones(len(pos))
    res = py_compute_cf([pos], [weights], EDGES, None, 1, label=["A"], bin=0,
                        pair=["AA"], soft_hist=True, soft_sigma=SIGMA,
                        soft_pad=0.0, box=BOX)
    theirs = res["pairs"]["AA"] * res["normalization"]["AA"]
    ours = 2.0 * np.asarray(_ours(jnp.asarray(pos)))
    rel = np.abs(ours - theirs).max() / np.abs(theirs).max()
    assert rel < 1e-12, rel


def test_coordinate_gradients_match_pyfcfc():
    pos = _catalog()
    weights = np.ones(len(pos))
    rng = np.random.default_rng(11)
    cotangent = rng.normal(size=CENTERS.size)

    # pyfcfc 0.2.0/0.3.0's auto-pair adjoint is unreliable once its tree splits;
    # use its correct cross adjoint on two identical catalogues instead.
    out = soft_adjoint_self(
        pos,
        edges=EDGES,
        box=BOX,
        sigma=SIGMA,
        cotangent=cotangent,
        weights=weights,
    )
    theirs = out["grads"]

    def loss(x):
        return jnp.dot(cotangent, _ours(x))

    ours = np.asarray(jax.grad(loss)(jnp.asarray(pos)))
    scale = max(np.abs(theirs).max(), np.abs(ours).max())
    rel = np.abs(ours - theirs).max() / scale
    assert rel < 1e-11, rel


def _soft_call(pos, *, pos_s=None, wq=None, ws=None):
    kwargs = {}
    if wq is not None:
        kwargs["weights_query"] = wq
        if pos_s is None:
            kwargs["weights_source"] = wq
    if pos_s is not None:
        kwargs["pos_source"] = pos_s
        kwargs["self_query"] = False
        if ws is not None:
            kwargs["weights_source"] = ws
    else:
        kwargs["self_query"] = True
        kwargs["pair_convention"] = "unique"
    return radius_softmax_histogram(
        pos,
        bin_centers=CENTERS,
        temperature=TEMPERATURE,
        boxsize=BOX,
        r_max=R_MAX,
        **kwargs,
    )


def test_cross_counts_match_pyfcfc():
    q = _catalog(seed=7)
    s = _catalog(seed=8)
    wq = np.linspace(0.5, 1.5, len(q))
    ws = np.linspace(2.0, 0.5, len(s))
    theirs = soft_counts(
        q, s, edges=EDGES, box=BOX, sigma=SIGMA, weights_q=wq, weights_s=ws
    )
    ours = np.asarray(_soft_call(q, pos_s=s, wq=wq, ws=ws))
    rel = np.abs(ours - theirs).max() / np.abs(theirs).max()
    assert rel < 1e-12, rel


def test_cross_coordinate_gradients_match_pyfcfc():
    q = _catalog(seed=9)
    s = _catalog(seed=10)
    wq = np.linspace(0.5, 1.5, len(q))
    ws = np.linspace(2.0, 0.5, len(s))
    rng = np.random.default_rng(12)
    cotangent = rng.normal(size=CENTERS.size)
    out = soft_adjoint(
        q, s, edges=EDGES, box=BOX, sigma=SIGMA, cotangent=cotangent,
        weights_q=wq, weights_s=ws,
    )

    def loss(pq, ps):
        return jnp.dot(cotangent, _soft_call(pq, pos_s=ps, wq=wq, ws=ws))

    gq, gs = jax.grad(loss, argnums=(0, 1))(
        jnp.asarray(q), jnp.asarray(s)
    )
    scale = max(
        np.abs(out["grads"]["A"]).max(),
        np.abs(out["grads"]["B"]).max(),
        np.abs(np.asarray(gq)).max(),
        np.abs(np.asarray(gs)).max(),
    )
    rel = max(
        np.abs(np.asarray(gq) - out["grads"]["A"]).max(),
        np.abs(np.asarray(gs) - out["grads"]["B"]).max(),
    ) / scale
    assert rel < 1e-11, rel


def test_self_weight_gradients_match_pyfcfc():
    pos = _catalog(seed=13)
    weights = np.linspace(0.5, 2.0, len(pos))
    rng = np.random.default_rng(14)
    cotangent = rng.normal(size=CENTERS.size)
    out = soft_adjoint_self(
        pos, edges=EDGES, box=BOX, sigma=SIGMA, cotangent=cotangent,
        weights=weights, grad_wts=True,
    )

    def loss(w):
        return jnp.dot(cotangent, _soft_call(pos, wq=w))

    ours = np.asarray(jax.grad(loss)(jnp.asarray(weights)))
    scale = max(np.abs(out["grad_wts"]).max(), np.abs(ours).max())
    rel = np.abs(ours - out["grad_wts"]).max() / scale
    assert rel < 1e-11, rel


def test_hard_theta_matches_pyfcfc_wtheta():
    """The chord reduction ``s = 2 sin(theta/2)`` against pyfcfc's wtheta."""
    from pyfcfc.utils import compute_wtheta

    rng = np.random.default_rng(21)
    n = 400
    pos = rng.normal(size=(n, 3))
    pos /= np.linalg.norm(pos, axis=1, keepdims=True)
    weights = rng.uniform(0.5, 1.5, size=n)
    theta_edges = np.linspace(1.0, 20.0, 10)

    ours = 2.0 * np.asarray(
        radius_softmax_histogram(
            jnp.asarray(pos),
            bin_edges=theta_edges,
            binning="theta",
            mode="hard",
            weights_query=jnp.asarray(weights),
            weights_source=jnp.asarray(weights),
            self_query=True,
            pair_convention="unique",
        )
    )
    ra = np.degrees(np.arctan2(pos[:, 1], pos[:, 0])) % 360.0
    dec = np.degrees(np.arcsin(pos[:, 2]))
    res = compute_wtheta(
        [np.stack([ra, dec], axis=1)], [weights], theta_edges, degrees=True
    )
    theirs = np.asarray(res["pairs"]["AA"]) * float(
        np.asarray(res["normalization"]["AA"])
    )
    rel = np.abs(ours - theirs).max() / np.abs(theirs).max()
    assert rel < 1e-12, rel
