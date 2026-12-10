"""pyfcfc oracle wrappers for hard and soft pair counts.

pyfcfc's original purpose is hard pair counting; the soft-histogram path is an
additional feature.  These wrappers therefore expose both:

- :func:`hard_counts` returns *raw* hard pair counts from pyfcfc's normal
  traversal and is the exactness oracle for jzradius' hard mode.
- :func:`soft_counts` / :func:`soft_adjoint` return raw soft counts and their
  reverse-mode derivative and validate the differentiable path.

Conventions (verified against pyfcfc 0.3.0):

- ``pairs`` in pyfcfc results are *normalized*; multiply by ``normalization``
  to obtain raw counts.
- Auto counts are ordered pairs (each unordered pair is counted twice), so a
  jzradius ``unique`` self histogram compares as ``2 * ours == pyfcfc``.
- Cross counts are the full ordered A -> B product.
- Hard bins are half-open: ``[edges[k], edges[k + 1])`` for the largest ``k``
  with ``edges[k] <= s``.  Pairs with ``s < edges[0]`` or
  ``s >= edges[-1]`` are dropped by pyfcfc.
- pyfcfc soft histogramming uses a Gaussian softmax with
  ``sigma = temperature / sqrt(2)`` when matching jzradius.
- pyfcfc >= 0.3 pads the soft counting range by default (``soft_pad=2``);
  these wrappers pass ``soft_pad=0`` so the pair set matches jzradius.
"""

from __future__ import annotations

import numpy as np

from pyfcfc.boxes import py_compute_cf, soft_hist_vjp

__all__ = [
    "hard_counts",
    "raw_counts",
    "soft_adjoint",
    "soft_adjoint_self",
    "soft_counts",
]


def raw_counts(result, pair):
    """Return raw (un-normalized) pair counts from a pyfcfc result dict."""
    return np.asarray(result["pairs"][pair]) * np.asarray(
        result["normalization"][pair]
    )


def _weights(weights, n):
    if weights is None:
        return np.ones(n, dtype=np.float64)
    return np.asarray(weights, dtype=np.float64)


def _self_call_kwargs(pos_q, weights):
    q = np.asarray(pos_q, dtype=np.float64)
    return [q], [_weights(weights, len(q))], ["A"], "AA"


def _cross_call_kwargs(pos_q, pos_s, weights_q, weights_s):
    q = np.asarray(pos_q, dtype=np.float64)
    s = np.asarray(pos_s, dtype=np.float64)
    return (
        [q, s],
        [_weights(weights_q, len(q)), _weights(weights_s, len(s))],
        ["A", "B"],
        "AB",
    )


def _call_kwargs(pos_q, pos_s, weights, weights_q, weights_s):
    if pos_s is None:
        if weights_q is not None or weights_s is not None:
            if weights is not None:
                raise ValueError("pass weights or weights_q/weights_s, not both")
            if weights_q is not None and weights_s is not None:
                wq = np.asarray(weights_q, dtype=np.float64)
                ws = np.asarray(weights_s, dtype=np.float64)
                if not np.array_equal(wq, ws):
                    raise ValueError(
                        "self pairs require one weight array; "
                        "weights_q and weights_s must match"
                    )
            weights = weights_q if weights_q is not None else weights_s
        return _self_call_kwargs(pos_q, weights)
    if weights is not None:
        raise ValueError("use weights_q/weights_s for cross pairs")
    return _cross_call_kwargs(pos_q, pos_s, weights_q, weights_s)


def hard_counts(
    pos_q,
    pos_s=None,
    *,
    edges,
    box,
    weights=None,
    weights_q=None,
    weights_s=None,
):
    """Raw hard pair counts from pyfcfc's standard traversal.

    For self pairs the result is ordered and therefore twice a jzradius
    ``unique`` histogram.  For cross pairs it is the full A -> B product.
    """
    data, wts, labels, pair = _call_kwargs(
        pos_q, pos_s, weights, weights_q, weights_s
    )
    result = py_compute_cf(
        data,
        wts,
        np.asarray(edges, dtype=np.float64),
        None,
        1,
        label=labels,
        bin=0,
        pair=[pair],
        box=box,
        verbose=False,
    )
    return raw_counts(result, pair)


def soft_counts(
    pos_q,
    pos_s=None,
    *,
    edges,
    box,
    sigma,
    weights=None,
    weights_q=None,
    weights_s=None,
):
    """Raw soft-histogram counts from pyfcfc."""
    data, wts, labels, pair = _call_kwargs(
        pos_q, pos_s, weights, weights_q, weights_s
    )
    result = py_compute_cf(
        data,
        wts,
        np.asarray(edges, dtype=np.float64),
        None,
        1,
        label=labels,
        bin=0,
        pair=[pair],
        box=box,
        soft_hist=True,
        soft_sigma=sigma,
        # pyfcfc >= 0.3 pads the soft histogram by default; jzradius has no
        # padded bins, so disable it to compare the same pair set.
        soft_pad=0.0,
        verbose=False,
    )
    return raw_counts(result, pair)


def soft_adjoint(
    pos_q,
    pos_s=None,
    *,
    edges,
    box,
    sigma,
    cotangent,
    weights=None,
    weights_q=None,
    weights_s=None,
    grad_wts=False,
):
    """Raw-count VJP from pyfcfc.

    ``cotangent`` refers to raw counts by default.  The returned dictionary has
    ``grads`` keyed by catalogue label and, when requested, ``grad_wts``.
    Self-pair coordinate and weight gradients are ordered, so they are twice
    the corresponding jzradius ``unique`` gradients.
    """
    data, wts, labels, pair = _call_kwargs(
        pos_q, pos_s, weights, weights_q, weights_s
    )
    result = soft_hist_vjp(
        data,
        wts,
        np.asarray(edges, dtype=np.float64),
        None,
        1,
        pair=pair,
        cotangent=np.asarray(cotangent, dtype=np.float64),
        soft_sigma=sigma,
        soft_pad=0.0,
        bin=0,
        box=box,
        grad_wts=grad_wts,
        verbose=False,
    )
    return {
        "grads": {
            label: np.asarray(result["grads"][label]) for label in labels
        },
        "grad_wts": (
            {label: np.asarray(result["grad_wts"][label]) for label in labels}
            if grad_wts
            else None
        ),
    }


def soft_adjoint_self(
    pos,
    *,
    edges,
    box,
    sigma,
    cotangent,
    weights=None,
    grad_wts=False,
):
    """Raw-count VJP for a self pair count, via pyfcfc's cross adjoint.

    pyfcfc 0.2.0/0.3.0's auto-pair adjoint is unreliable once its index-preserving
    tree splits (it can disagree with pyfcfc's own finite-difference counts).
    Its cross-pair adjoint is correct, so evaluate ``AB`` on two identical
    catalogues instead:

    - the coordinate cotangent of catalogue ``A`` equals the unique self
      cotangent (no factor of two);
    - the weight cotangent of catalogue ``A`` includes the diagonal ``(i, i)``
      pair, which must be removed before comparing with the unique self count.

    Returns a dictionary with ``grads`` as an ``(N, 3)`` array and
    ``grad_wts`` as an ``(N,)`` array or ``None``.
    """
    q = np.asarray(pos, dtype=np.float64)
    w = _weights(weights, len(q))
    result = soft_hist_vjp(
        [q, q],
        [w, w],
        np.asarray(edges, dtype=np.float64),
        None,
        1,
        pair="AB",
        cotangent=np.asarray(cotangent, dtype=np.float64),
        soft_sigma=sigma,
        soft_pad=0.0,
        bin=0,
        box=box,
        grad_wts=grad_wts,
        verbose=False,
    )
    out = {
        "grads": np.asarray(result["grads"]["A"]),
        "grad_wts": None,
    }
    if grad_wts:
        # Total soft weight of a zero-separation pair, for this cotangent.
        # The unique self count excludes the diagonal pair; the cross count
        # used above includes it, contributing f0 * w_i to d/dw_i.
        f0 = float(
            np.dot(
                np.asarray(cotangent, dtype=np.float64),
                soft_counts(
                    np.zeros((1, 3)),
                    np.zeros((1, 3)),
                    edges=edges,
                    box=box,
                    sigma=sigma,
                ),
            )
        )
        out["grad_wts"] = np.asarray(result["grad_wts"]["A"]) - f0 * w
    return out
