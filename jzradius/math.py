"""Differentiable math for periodic radius histograms (PLAN.md section 6).

All functions here are pure JAX and side-effect free.  They operate on the
*scalar* per-pair quantities; pair enumeration lives in :mod:`jzradius.reference`
(CPU oracle) and in the traversal/kernel layers.

Shapes
------
``r``, ``cotangent`` and ``pair_weight`` broadcast against each other.
``centers`` has shape ``(B,)`` and is the last axis of the logits.  A function
that returns bin-resolved values therefore has shape ``broadcast(r.shape) + (B,)``.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from .errors import RadiusConfigError

_MODES = ("softmax", "gaussian")

#: Absolute weight below which a gaussian tap is dropped (cucount/pyfcfc).
GAUSSIAN_CUTOFF = 1e-13


def gaussian_window_mask(r, edges, soft_alpha=0.5):
    """Boolean mask of the taps at or above ``GAUSSIAN_CUTOFF``.

    The kernel expands outwards from the peak bin and stops at the first tap
    below the cutoff.  On the monotone grids used in practice (uniform and
    geometric) the surviving set is exactly ``W_b >= cutoff``, which is what
    this mask encodes; pairs below the first edge are excluded whole.
    """
    edges = jnp.asarray(edges)
    r = jnp.asarray(r)
    w = gaussian_weights(r, edges, soft_alpha)
    keep = w >= GAUSSIAN_CUTOFF
    in_range = jnp.logical_and(r >= edges[0], r < edges[-1])
    return jnp.logical_and(keep, in_range[:, None])


def dtype_name(dtype) -> str:
    """Return ``"float32"`` / ``"float64"`` for a JAX/NumPy dtype."""
    name = np.dtype(dtype).name
    if name not in ("float32", "float64"):
        raise TypeError(f"only float32/float64 are supported, got {name!r}")
    return name


def r_epsilon(dtype) -> float:
    """PLAN.md 6.1: ``eps`` added under the square root."""
    return 1e-30 if dtype_name(dtype) == "float32" else 1e-60


def periodic_delta(delta, boxsize):
    """Minimum-image displacement, componentwise (PLAN.md 6.1).

    ``delta - L * round(delta / L)`` with round-to-nearest (ties-to-even).
    The rounding is treated as a constant in reverse mode.
    """
    delta = jnp.asarray(delta)
    boxsize = jnp.asarray(boxsize, dtype=delta.dtype)
    wrapped = delta - boxsize * jnp.round(delta / boxsize)
    # boxsize <= 0 means "no periodic wrap" (the kernels use the same rule).
    return jnp.where(boxsize > 0.0, wrapped, delta)


def periodic_distance(delta, boxsize):
    """MIC distance from an already-computed displacement."""
    d = periodic_delta(delta, boxsize)
    return jnp.sqrt(jnp.sum(d * d, axis=-1) + r_epsilon(d.dtype))


def periodic_distance_matrix(pos_i, pos_j, boxsize):
    """Pairwise MIC distances, shape ``pos_i.shape[:-1] + pos_j.shape[:-1]``."""
    pos_i = jnp.asarray(pos_i)
    pos_j = jnp.asarray(pos_j)
    delta = pos_i[..., :, None, :] - pos_j[..., None, :, :]
    return periodic_distance(delta, boxsize)


def logits(r, centers, temperature):
    """``q_b(r) = -(r - c_b)^2 / T^2`` (PLAN.md 6.2)."""
    r = jnp.asarray(r)
    centers = jnp.asarray(centers, dtype=r.dtype)
    alpha = 1.0 / (temperature * temperature)
    diff = r[..., None] - centers
    return -alpha * diff * diff


def logits_derivative(r, centers, temperature):
    """``dq_b/dr = -2 (r - c_b) / T^2`` (PLAN.md 6.2)."""
    r = jnp.asarray(r)
    centers = jnp.asarray(centers, dtype=r.dtype)
    alpha = 1.0 / (temperature * temperature)
    return -2.0 * alpha * (r[..., None] - centers)


def softmax_weights(r, centers, temperature):
    """Stable softmax over bins (PLAN.md 6.3)."""
    q = logits(r, centers, temperature)
    q = q - jnp.max(q, axis=-1, keepdims=True)
    e = jnp.exp(q)
    return e / jnp.sum(e, axis=-1, keepdims=True)


def gaussian_geometry(edges, soft_alpha):
    """Per-bin centre, inverse variance and log-prefactor of Gaussian mode.

    Gaussian mode is the width-scaled estimator shared with pyfcfc/cucount:
    ``sigma_b = soft_alpha * (edges[b+1] - edges[b])``, ``c_b`` the bin midpoint
    and the quadrature prefactor
    ``A_b = (edges[b+1] - edges[b]) / (sqrt(2 pi) sigma_b)``.  Because sigma
    tracks the width, ``A_b = 1 / (sqrt(2 pi) soft_alpha)`` is the same for
    every bin, so it enters as one additive constant in log space.
    """
    edges = jnp.asarray(edges)
    lo, hi = edges[:-1], edges[1:]
    ds = hi - lo
    centers = 0.5 * (lo + hi)
    inv2sig2 = 0.5 / (soft_alpha * soft_alpha * ds * ds)
    log_norm = -0.5 * jnp.log(jnp.asarray(2.0 * np.pi, dtype=edges.dtype)) - jnp.log(
        jnp.asarray(soft_alpha, dtype=edges.dtype)
    )
    return centers, inv2sig2, log_norm


def gaussian_logits(r, edges, soft_alpha=0.5):
    """``q_b(r) = -(r - c_b)^2 / (2 sigma_b^2)`` with ``sigma_b = alpha ds_b``."""
    r = jnp.asarray(r)
    centers, inv2sig2, _ = gaussian_geometry(edges, soft_alpha)
    diff = r[..., None] - centers
    return -inv2sig2 * diff * diff


def gaussian_logits_derivative(r, edges, soft_alpha=0.5):
    """``dq_b/dr = -(r - c_b) / sigma_b^2``."""
    r = jnp.asarray(r)
    centers, inv2sig2, _ = gaussian_geometry(edges, soft_alpha)
    return -2.0 * inv2sig2 * (r[..., None] - centers)


def gaussian_weights(r, edges, soft_alpha=0.5):
    """Quadrature Gaussian weights ``A_b exp(-(r-c_b)^2/(2 sigma_b^2))``.

    Unnormalised by design: the constant prefactor is what makes each pair
    deposit ~1 total weight, and it is the reason a non-uniform grid keeps the
    same estimator as the rivals instead of preferring narrow bins.
    """
    _, _, log_norm = gaussian_geometry(edges, soft_alpha)
    return jnp.exp(log_norm + gaussian_logits(r, edges, soft_alpha))


def soft_weights(r, edges_or_centers, temperature, mode="softmax", soft_alpha=0.5):
    """Dispatch on ``mode``; validates the mode string.

    ``softmax`` reads centres and a scalar temperature; ``gaussian`` reads the
    edges and the width fraction ``soft_alpha`` (``temperature`` is unused).
    """
    if mode == "softmax":
        return softmax_weights(r, edges_or_centers, temperature)
    if mode == "gaussian":
        return gaussian_weights(r, edges_or_centers, soft_alpha)
    raise RadiusConfigError(f"mode must be one of {_MODES}, got {mode!r}")


def softmax_logit_mean(weights, logits_deriv):
    """``B = sum_b W_b q'_b``, the softmax score-function term."""
    return jnp.sum(weights * logits_deriv, axis=-1)


def softmax_vjp_r(r, centers, temperature, cotangent):
    """``dL/dr`` per pair for softmax mode, excluding the pair weight ``a_ij``.

    Implements PLAN.md 6.6: ``C - A * B`` with
    ``A = sum g W``, ``B = sum W q'``, ``C = sum g W q'``.
    """
    w = softmax_weights(r, centers, temperature)
    qp = logits_derivative(r, centers, temperature)
    g = jnp.asarray(cotangent)
    a = jnp.sum(g * w, axis=-1)
    b = jnp.sum(w * qp, axis=-1)
    c = jnp.sum(g * w * qp, axis=-1)
    return c - a * b


def gaussian_vjp_r(r, edges, cotangent, soft_alpha=0.5):
    """``dL/dr`` per pair for Gaussian mode (PLAN.md 6.6): ``sum g W q'``."""
    w = gaussian_weights(r, edges, soft_alpha)
    qp = gaussian_logits_derivative(r, edges, soft_alpha)
    return jnp.sum(jnp.asarray(cotangent) * w * qp, axis=-1)


def histogram_vjp_r(
    r, centers, temperature, cotangent, pair_weight=1.0, mode="softmax",
    soft_alpha=0.5,
):
    """Full ``dH/dr`` for one pair, including ``a_ij`` (PLAN.md 6.6)."""
    if mode == "softmax":
        base = softmax_vjp_r(r, centers, temperature, cotangent)
    elif mode == "gaussian":
        base = gaussian_vjp_r(r, centers, cotangent, soft_alpha)
    else:
        raise RadiusConfigError(f"mode must be one of {_MODES}, got {mode!r}")
    return pair_weight * base


def softmax_A(r, centers, temperature, cotangent):
    """``A = sum_b g_b W_b``, used for weight cotangents (PLAN.md 6.6)."""
    cotangent = jnp.asarray(cotangent)
    w = softmax_weights(r, centers, temperature)
    return jnp.sum(jnp.asarray(cotangent) * w, axis=-1)


def dW_dr(r, centers, temperature):
    """Analytic ``dW_b/dr = W_b (q'_b - sum_m W_m q'_m)``; for tests."""
    w = softmax_weights(r, centers, temperature)
    qp = logits_derivative(r, centers, temperature)
    return w * (qp - jnp.sum(w * qp, axis=-1, keepdims=True))


#: cucount LOS codes (kept in sync with ``config.LOS_CODES``).
_LOS_CODES = {"x": 4, "y": 5, "z": 6, "midpoint": 3, "firstpoint": 1, "endpoint": 2}


def _unit_vectors(pos):
    norm = jnp.sqrt(jnp.sum(pos * pos, axis=-1, keepdims=True))
    return pos / jnp.where(norm > 0.0, norm, 1.0)


def pair_mu(delta, pos_query, pos_source, los="z"):
    """Pair ``mu = s_parallel / r`` with cucount's line-of-sight conventions.

    ``delta`` is the (minimum-image) separation ``q - s``; ``pos_query`` and
    ``pos_source`` are the *stored*, unwrapped positions, because cucount
    normalises the stored coordinates to unit vectors even in a periodic box.
    """
    r = jnp.sqrt(jnp.maximum(jnp.sum(delta * delta, axis=-1), 0.0))
    if los in ("x", "y", "z"):
        axis = {"x": 0, "y": 1, "z": 2}[los]
        sp = delta[..., axis]
    else:
        if los == "firstpoint":
            u = _unit_vectors(pos_query)
        elif los == "endpoint":
            u = _unit_vectors(pos_source)
        elif los == "midpoint":
            # cucount: lhat = unit(p1 + p2) on the stored positions, not the
            # sum of unit vectors.
            v = pos_query + pos_source
            vnorm = jnp.sqrt(jnp.sum(v * v, axis=-1, keepdims=True))
            u = v / jnp.where(vnorm > 0.0, vnorm, 1.0)
        else:
            raise RadiusConfigError(f"unknown los {los!r}")
        sp = jnp.sum(delta * u, axis=-1)
    return sp / jnp.where(r > 0.0, r, 1.0)


def legendre_all(mu, ell_max):
    """Legendre polynomials ``P_0 .. P_ell_max`` at ``mu`` (recurrence)."""
    P = [jnp.ones_like(mu)]
    if ell_max >= 1:
        P.append(mu)
    for l in range(2, ell_max + 1):
        P.append(((2.0 * l - 1.0) * mu * P[l - 1] - (l - 1.0) * P[l - 2]) / l)
    return P


def pair_r_safe(boxsize, dtype) -> float:
    """PLAN.md 6.6 guardrail: pairs with ``r < r_safe`` are skipped in reverse mode."""
    sides = jnp.asarray(boxsize, dtype=jnp.float64)
    if sides.ndim == 0:
        scale = float(sides)
    else:
        scale = float(jnp.min(jnp.where(sides > 0.0, sides, jnp.inf)))
        if not np.isfinite(scale):
            scale = 0.0
    return max(1e-12 * scale, r_epsilon(dtype))
