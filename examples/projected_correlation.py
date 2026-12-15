"""Projected correlation function ``w_p(r_p)`` from jzradius ``(r_p, pi)`` counts.

Builds a toy clustered catalogue (a fraction of the points get a close
companion), counts ``DD``, ``DR`` and ``RR`` on a signed ``(r_p, pi)`` grid with
``binning="rp_pi"``, forms the Landy-Szalay estimator and integrates over
``pi``:

    w_p(r_p) = 2 * sum_i xi(r_p, pi_i) * dpi.

Everything runs on the GPU backend when one is available (the CPU mirror has
the same kernels) and in float32 — jzradius never forces ``jax_enable_x64``.

Run from the repository root:

    python examples/projected_correlation.py
"""

from __future__ import annotations

import numpy as np

from jzradius import landy_szalay, projected_wp, radius_softmax_histogram

BOX = 500.0
N_DATA = 20_000
N_RANDOM = 40_000
N_TWIN = 8_000          # points that get a close companion
SIGMA_TWIN = 3.0        # Mpc
RP_EDGES = np.linspace(2.0, 30.0, 15)
PI_EDGES = np.linspace(-60.0, 60.0, 25)


def _counts(pos_q, pos_s=None, self_query=True, weights_q=None,
            weights_s=None):
    """Raw hard counts; an autocorrelation is doubled to ordered pairs."""
    hist = radius_softmax_histogram(
        pos_q,
        pos_s,
        bin_edges=RP_EDGES,
        bin_edges2=PI_EDGES,
        binning="rp_pi",
        boxsize=BOX,
        mode="hard",
        los="z",
        weights_query=weights_q,
        weights_source=weights_s,
        self_query=self_query,
    )
    return 2.0 * np.asarray(hist) if self_query else np.asarray(hist)


def main():
    rng = np.random.default_rng(7)

    randoms = rng.uniform(0.0, BOX, size=(N_RANDOM, 3))
    data = rng.uniform(0.0, BOX, size=(N_DATA - N_TWIN, 3))
    twins = rng.uniform(0.0, BOX, size=(N_TWIN, 3))
    twins += rng.normal(scale=SIGMA_TWIN, size=(N_TWIN, 3))
    data = np.concatenate([data, twins], axis=0)

    wq = np.ones(len(data))
    wr = np.ones(len(randoms))

    dd = _counts(data, weights_q=wq)
    rr = _counts(randoms, weights_q=wr)
    dr = _counts(data, randoms, self_query=False, weights_q=wq, weights_s=wr)

    # Ordered-pair normalisations (unit weights), as in types.compute_norm2.
    xi = landy_szalay(
        dd, dr, rr,
        dd_norm=len(data) * (len(data) - 1),
        dr_norm=len(data) * len(randoms),
        rr_norm=len(randoms) * (len(randoms) - 1),
    )
    wp = projected_wp(xi, PI_EDGES)

    rp_mid = 0.5 * (RP_EDGES[:-1] + RP_EDGES[1:])
    print(f"{'r_p [Mpc]':>12} {'w_p':>12}")
    for r, value in zip(rp_mid, wp):
        print(f"{r:12.2f} {value:12.4f}")
    print(f"\nDD pairs: {dd.sum():.0f}  DR: {dr.sum():.0f}  RR: {rr.sum():.0f}")


if __name__ == "__main__":
    main()
