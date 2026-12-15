"""Projected correlation function ``w_p(r_p)`` from ``(r_p, pi)`` counts.

The standard decomposition is

    xi(r_p, pi) = DD - 2 DR + RR  (Landy-Szalay, normalised)
    w_p(r_p)    = 2 * sum_i xi(r_p, pi_i) * dpi_i

with ``pi`` summed over the line-of-sight range of the survey.  Both helpers
work on plain arrays: the counts come from
:func:`jzradius.radius_softmax_histogram` with ``binning="rp_pi"``.

``pi`` is *signed* in jzradius (cucount's convention), so the sum covers the
negative and positive halves of the grid.  An oracle or catalogue that folds
``|pi|`` must be unfolded before calling :func:`projected_wp`, or the sum must
be restricted to one sign and doubled.
"""

from __future__ import annotations

import numpy as np

__all__ = ["landy_szalay", "projected_wp"]


def landy_szalay(dd, dr, rr, *, dd_norm=1.0, dr_norm=1.0, rr_norm=1.0):
    """Landy-Szalay ``xi = (DD/nDD - 2 DR/nDR + RR/nRR) / (RR/nRR)``.

    ``dd``/``dr``/``rr`` are raw pair counts on the same grid; the ``*_norm``
    arguments are the corresponding total pair normalisations (for unit
    weights: ``N(N-1)`` for an autocorrelation, ``N_q N_s`` for a cross count,
    matching :func:`jzradius.types.compute_norm2`).
    """
    dd = np.asarray(dd, dtype=np.float64)
    dr = np.asarray(dr, dtype=np.float64)
    rr = np.asarray(rr, dtype=np.float64)
    if dd.shape != dr.shape or dd.shape != rr.shape:
        raise ValueError(
            f"dd/dr/rr must share a shape, got {dd.shape}, {dr.shape}, {rr.shape}"
        )
    fdd = dd / float(dd_norm)
    fdr = dr / float(dr_norm)
    frr = rr / float(rr_norm)
    return (fdd - 2.0 * fdr + frr) / frr


def projected_wp(xi, pi_edges, axis=-1):
    """Integrate ``2 * xi`` over ``pi`` with rectangle weights ``dpi``.

    ``pi_edges`` are the (signed) bin edges along ``axis``; the return value
    drops that axis (e.g. ``(n_rp, n_pi) -> (n_rp,)``).
    """
    xi = np.asarray(xi, dtype=np.float64)
    edges = np.asarray(pi_edges, dtype=np.float64)
    if edges.ndim != 1 or edges.size < 2:
        raise ValueError("pi_edges must be a 1-D array of at least 2 edges")
    if not np.all(np.diff(edges) > 0):
        raise ValueError("pi_edges must be strictly increasing")
    if xi.shape[axis] != edges.size - 1:
        raise ValueError(
            f"xi has {xi.shape[axis]} bins along axis {axis}, but pi_edges "
            f"defines {edges.size - 1}"
        )
    dpi = np.diff(edges)
    shape = [1] * xi.ndim
    shape[axis] = dpi.size
    return 2.0 * np.sum(xi * dpi.reshape(shape), axis=axis)
