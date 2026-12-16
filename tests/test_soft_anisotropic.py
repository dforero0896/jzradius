"""Soft (Gaussian / softmax) anisotropic axes: ``theta`` and ``(rp, pi)``.

There is no reference implementation to compare against (cucount has no soft
theta or soft ``(rp, pi)``; pyfcfc's soft kernel is normalised differently), so
these tests check the kernels against an explicit per-pair reference written
here in NumPy from the documented estimator:

* ``mode="gaussian"`` -- width-scaled quadrature, ``c_b`` the bin midpoint,
  ``sigma_b = soft_alpha * ds_b``, ``W_b = A_b exp(-(x-c_b)**2 / (2 sigma_b**2))``
  with ``A_b = ds_b / (sqrt(2 pi) sigma_b)``, truncated to ``[e_0, e_last)``
  and to taps ``>= 1e-13``.
* ``mode="softmax"`` -- ``W_b = exp(q_b - max) / sum exp(q_b - max)`` with
  ``q_b = -(x - c_b)**2 / temperature**2`` on the axis centres.

The reference is the *ordered* pair sum, which is what the documented doubling
of a jzradius autocorrelation produces.  Gaussian products on the two axes of
``(rp, pi)`` and the per-axis softmax normalisation are the M7 estimator.
"""

import numpy as np
import pytest
import jax
import jax.numpy as jnp

from jzradius import radius_softmax_histogram

pytestmark = pytest.mark.unit

ALPHA = 0.5
TEMPERATURE = 0.05
# Softmax is a temperature in the *axis units*: on `(rp, pi)` in Mpc a 0.05
# temperature saturates to a hard assignment, so those cases widen it.
RP_PI_TEMPERATURE = 2.0
CUTOFF = 1e-13


def _gaussian(values, edges, soft_alpha=ALPHA):
    """Reference Gaussian quadrature weights, shape ``values.shape + (B,)``."""
    values = np.asarray(values, dtype=np.float64)
    edges = np.asarray(edges, dtype=np.float64)
    lo, hi = edges[:-1], edges[1:]
    ds = hi - lo
    sigma = soft_alpha * ds
    with np.errstate(over="ignore"):
        w = (ds / (np.sqrt(2.0 * np.pi) * sigma)) * np.exp(
            -0.5 * ((values[..., None] - 0.5 * (lo + hi)) / sigma) ** 2
        )
    inside = (values >= edges[0]) & (values < edges[-1])
    w = np.where(inside[..., None], w, 0.0)
    return np.where(w >= CUTOFF, w, 0.0)


def _softmax(values, centers, temperature=TEMPERATURE):
    diff = np.asarray(values, dtype=np.float64)[..., None] - np.asarray(centers)
    q = -(diff / temperature) ** 2
    q = q - q.max(axis=-1, keepdims=True)
    e = np.exp(q)
    return e / e.sum(axis=-1, keepdims=True)


def _hard(values, edges):
    idx = np.searchsorted(edges, np.asarray(values), side="right") - 1
    ok = (idx >= 0) & (idx < edges.size - 1)
    out = np.zeros((np.size(values), edges.size - 1))
    out[np.nonzero(np.atleast_1d(ok))[0], np.atleast_1d(idx)[np.atleast_1d(ok)]] = 1.0
    return out * np.asarray(ok)[:, None]


def _ordered_pairs(pos):
    """All ordered pairs ``i != j``: ``((q_idx, s_idx), (q_pos, s_pos))``."""
    n = pos.shape[0]
    qi, si = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    mask = qi != si
    return qi[mask], si[mask]


# --------------------------------------------------------------------- theta


def _theta_setup(n=120, seed=1, box=100.0, nbins=9):
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0.0, box, size=(n, 3))
    pos /= np.linalg.norm(pos, axis=1, keepdims=True)
    theta_edges = np.linspace(2.0, 40.0, nbins + 1)  # degrees
    return pos, theta_edges


def _theta_ordered(pos, theta_edges, mode):
    qi, si = _ordered_pairs(pos)
    dots = np.clip(np.sum(pos[qi] * pos[si], axis=1), -1.0, 1.0)
    theta = np.degrees(np.arccos(dots))
    # The traversal window is the chord of the last edge, so pairs beyond it
    # never reach the kernel: softmax pairs outside the window contribute
    # nothing rather than a uniform background.
    keep = theta <= theta_edges[-1]
    theta = theta[keep]
    qi, si = qi[keep], si[keep]
    rad = np.radians(theta_edges)
    if mode == "gaussian":
        w = _gaussian(theta, theta_edges)
    else:
        w = _softmax(np.radians(theta), 0.5 * (rad[:-1] + rad[1:]))
    return w.sum(axis=0)


def _theta_counts(pos, theta_edges, mode):
    return np.asarray(
        radius_softmax_histogram(
            jnp.asarray(pos), None,
            bin_edges=theta_edges, binning="theta", mode=mode,
            temperature=TEMPERATURE, soft_alpha=ALPHA,
            weights_query=jnp.ones(len(pos)), self_query=True,
            pair_convention="unique", leaf_size=8,
        )
    )


@pytest.mark.parametrize("mode", ["gaussian", "softmax"])
def test_soft_theta_matches_reference(mode):
    pos, theta_edges = _theta_setup()
    got = 2.0 * _theta_counts(pos, theta_edges, mode)
    ref = _theta_ordered(pos, theta_edges, mode)
    np.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-12)


def test_soft_theta_softmax_is_normalised():
    pos, theta_edges = _theta_setup()
    soft = 2.0 * _theta_counts(pos, theta_edges, "softmax").sum()
    # Every softmax pair inside the traversal window deposits exactly unit
    # total weight, so the soft total is the ordered pair count in the window.
    in_window = _theta_ordered(pos, theta_edges, "hard").sum()
    assert soft == pytest.approx(in_window, rel=1e-12, abs=1e-9)


# ------------------------------------------------------------------- (rp, pi)


def _rp_pi_setup(n_q=90, n_s=70, seed=3, box=200.0, n_rp=6, n_pi=8):
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0.0, box, size=(n_q, 3))
    pos_s = rng.uniform(0.0, box, size=(n_s, 3))
    rp = np.linspace(1.0, 30.0, n_rp + 1)
    pi = np.linspace(-40.0, 40.0, n_pi + 1)
    return pos, pos_s, rp, pi


def _rp_pi_ordered(pos, pos_s, rp_edges, pi_edges, mode, soft_axes, los):
    """Ordered-pair reference on the ``(rp, pi)`` grid."""
    nq, ns = len(pos), len(pos_s)
    qi, si = np.meshgrid(np.arange(nq), np.arange(ns), indexing="ij")
    qi, si = qi.ravel(), si.ravel()
    q, s = pos[qi], pos_s[si]
    d = q - s
    if los == "z":
        u = np.tile(np.array([0.0, 0.0, 1.0]), (len(q), 1))
    else:
        v = q + s  # stored positions, not periodic images
        u = v / np.linalg.norm(v, axis=-1, keepdims=True)
    # cucount: pi = (s - q) . u
    pi = np.sum((s - q) * u, axis=-1)
    r = np.linalg.norm(d, axis=-1)
    rp = np.sqrt(np.maximum(r * r - pi * pi, 0.0))

    rp_soft = soft_axes in ("rp", "both")
    pi_soft = soft_axes in ("pi", "both")
    r_max = float(np.hypot(rp_edges[-1], max(abs(pi_edges[0]),
                                             abs(pi_edges[-1]))))
    inside = r <= r_max  # the traversal window, as the kernel applies it
    rp, pi = rp[inside], pi[inside]
    w_rp = (_gaussian(rp, rp_edges) if (mode == "gaussian" and rp_soft)
            else _softmax(rp, 0.5 * (rp_edges[:-1] + rp_edges[1:]),
                          RP_PI_TEMPERATURE)
            if (mode == "softmax" and rp_soft)
            else _hard(rp, rp_edges))
    w_pi = (_gaussian(pi, pi_edges) if (mode == "gaussian" and pi_soft)
            else _softmax(pi, 0.5 * (pi_edges[:-1] + pi_edges[1:]),
                          RP_PI_TEMPERATURE)
            if (mode == "softmax" and pi_soft)
            else _hard(pi, pi_edges))
    return np.einsum("pb,pc->bc", w_rp, w_pi)


def _rp_pi_counts(pos, pos_s, rp, pi, mode, soft_axes="both", los="z",
                  self_query=False):
    # `midpoint` is a local LOS on unit-free positions, so no periodic wrap.
    kw = dict(
        binning="rp_pi", boxsize=None, periodic=False, mode=mode, los=los,
        temperature=(RP_PI_TEMPERATURE if mode == "softmax" else TEMPERATURE),
        soft_alpha=ALPHA, soft_axes=soft_axes,
        leaf_size=8,
    )
    if self_query:
        raise AssertionError("self_query is handled by the caller")
    # The public API needs edges only for hard/gaussian; softmax takes centres.
    if mode == "softmax":
        return np.asarray(
            radius_softmax_histogram(
                jnp.asarray(pos), jnp.asarray(pos_s),
                bin_centers=0.5 * (rp[:-1] + rp[1:]),
                bin_edges2=0.5 * (pi[:-1] + pi[1:]),
                self_query=False, **kw,
            )
        )
    return np.asarray(
        radius_softmax_histogram(
            jnp.asarray(pos), jnp.asarray(pos_s),
            bin_edges=rp, bin_edges2=pi, self_query=False, **kw,
        )
    )


@pytest.mark.parametrize("mode,soft_axes", [
    ("gaussian", "both"),
    ("gaussian", "rp"),
    ("gaussian", "pi"),
    ("softmax", "both"),
])
@pytest.mark.parametrize("los", ["z", "midpoint"])
def test_soft_rp_pi_matches_reference(mode, soft_axes, los):
    pos, pos_s, rp, pi = _rp_pi_setup()
    got = _rp_pi_counts(pos, pos_s, rp, pi, mode, soft_axes, los)
    ref = _rp_pi_ordered(pos, pos_s, rp, pi, mode, soft_axes, los)
    np.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-12)


def test_soft_rp_pi_softmax_per_axis_normalisation():
    pos, pos_s, rp, pi = _rp_pi_setup()
    soft = _rp_pi_counts(pos, pos_s, rp, pi, "softmax", "both").sum()
    ref = _rp_pi_ordered(pos, pos_s, rp, pi, "softmax", "both", "z").sum()
    assert soft == pytest.approx(ref, rel=1e-10, abs=1e-6)


@pytest.mark.parametrize("binning", ["theta", "rp_pi"])
def test_soft_position_gradient_matches_fd(binning):
    if binning == "theta":
        pos, edges = _theta_setup(n=50, nbins=6)

        def count(x, y):
            return radius_softmax_histogram(
                x, y, bin_edges=edges, binning="theta", mode="gaussian",
                soft_alpha=ALPHA, self_query=False, leaf_size=8,
            )
        # A cross walk needs genuinely different point sets: offset the angles
        # by rotating about y so no pair sits at zero separation.
        ang = np.radians(3.0)
        rot = np.array([[np.cos(ang), 0.0, np.sin(ang)],
                        [0.0, 1.0, 0.0], [-np.sin(ang), 0.0, np.cos(ang)]])
        pos_s = pos @ rot.T
    else:
        pos, pos_s, rp, pi = _rp_pi_setup(n_q=40, n_s=30)

        def count(x, y):
            return radius_softmax_histogram(
                x, y, bin_edges=rp, bin_edges2=pi, binning="rp_pi",
                mode="gaussian", soft_alpha=ALPHA, self_query=False,
                los="midpoint", periodic=False, leaf_size=8,
            )
    x = jnp.asarray(pos)
    y = jnp.asarray(pos_s)
    shape = count(x, y).shape
    g = jnp.asarray(np.random.default_rng(7).normal(size=shape))

    def loss(a, b):
        return jnp.sum(g * count(a, b))

    gx, gy = jax.grad(loss, argnums=(0, 1))(x, y)
    eps = 1e-6
    for argnum, base, got in ((0, pos, gx), (1, pos_s, gy)):
        got = np.asarray(got)
        for i in range(base.shape[0]):
            for c in range(3):
                fp = np.asarray(base).copy()
                fm = fp.copy()
                fp[i, c] += eps
                fm[i, c] -= eps
                args_p = [x, y]
                args_m = [x, y]
                args_p[argnum] = jnp.asarray(fp)
                args_m[argnum] = jnp.asarray(fm)
                fd = (float(loss(*args_p)) - float(loss(*args_m))) / (2 * eps)
                assert got[i, c] == pytest.approx(fd, rel=2e-5, abs=1e-7), (
                    f"{binning} argnum={argnum} particle={i} axis={c}"
                )


def test_soft_axes_validation():
    pos, pos_s, rp, pi = _rp_pi_setup(n_q=10, n_s=8)
    with pytest.raises(NotImplementedError, match="soft_axes"):
        radius_softmax_histogram(
            jnp.asarray(pos), jnp.asarray(pos_s),
            bin_centers=0.5 * (rp[:-1] + rp[1:]),
            bin_edges2=0.5 * (pi[:-1] + pi[1:]), binning="rp_pi",
            mode="softmax", soft_axes="rp", self_query=False, leaf_size=8,
        )
    with pytest.raises(Exception, match="soft_axes"):
        radius_softmax_histogram(
            jnp.asarray(pos), jnp.asarray(pos_s), bin_edges=rp,
            bin_edges2=pi, binning="rp_pi", mode="gaussian",
            soft_axes="diagonal", self_query=False, leaf_size=8,
        )


# --------------------------------------------------------------- frontend


def test_types_count2_soft_serves_soft_theta_and_rp_pi():
    pytest.importorskip("lsstypes")
    from jzradius.types import BinAttrs, MeshAttrs, Particles, count2_soft

    # Soft theta: the frontend doubles an autocorrelation, and the soft kernel
    # is the same one `radius_softmax_histogram` runs on the angular axis.
    pos, theta_edges = _theta_setup(n=80, nbins=5)
    bt = BinAttrs(theta=theta_edges)
    ct = count2_soft(Particles(positions=jnp.asarray(pos)), battrs=bt,
                     soft_alpha=ALPHA)
    got = np.asarray(ct["weight"].values("counts"))
    ref = 2.0 * _theta_counts(pos, theta_edges, "gaussian")
    assert got.shape == ref.shape
    assert np.all(np.isfinite(got))
    assert got.sum() == pytest.approx(ref.sum(), rel=1e-6)

    # Soft (rp, pi): both axes are softened, shape (n_rp, n_pi).
    p, ps, rp, pi = _rp_pi_setup(n_q=40, n_s=30)
    b = BinAttrs(rp=(rp, "z"), pi=(pi, "z"))
    c = count2_soft(Particles(positions=jnp.asarray(p)),
                    Particles(positions=jnp.asarray(ps)), battrs=b,
                    soft_alpha=ALPHA)
    vals = np.asarray(c["weight"].values("counts"))
    assert vals.shape == (rp.size - 1, pi.size - 1)
    ref2 = _rp_pi_counts(p, ps, rp, pi, "gaussian", "both", "z")
    np.testing.assert_allclose(vals, ref2, rtol=1e-10, atol=1e-12)
