"""Minimal self-contained example: the pair counter inside a loss.

A catalogue is stretched isotropically about the box centre by an unknown
scale ``s``; the soft two-point histogram of the stretched catalogue is
compared with the histogram of the true (unscaled measurement) catalogue, and
``s`` is recovered by gradient descent.  Everything goes through
``jax.value_and_grad``: jzradius ships the reverse-mode derivative of the pair
counts as a ``custom_vjp``, so no extra primitive is needed.

The loss is ``jax.jit``-wrapped: the pair counter and its adjoint are one
compiled program (an XLA FFI ``custom_vjp``), so the per-step host overhead
disappears.  The Adam update is scalar and stays in Python/NumPy.

jzradius does not force ``jax_enable_x64``; this example runs in float32 on a
GPU or on the CPU.

Run from the repository root:

    python examples/gradient_descent.py

The same pattern works for any differentiable quantity built on the histogram
(per-particle weights, coordinates, a physical parameter).  For the adjoint
checked against finite differences and a two-parameter fit, see
``examples/example_soft_hist_jax.py``.
"""

from __future__ import annotations

import numpy as np

import jax
import jax.numpy as jnp

from jzradius import radius_softmax_histogram

BOX = 100.0
N = 256
EDGES = np.geomspace(2.0, 30.0, 12)   # 11 log bins, 2-30 Mpc (box units)
SOFT_ALPHA = 0.5
TRUE_SCALE = 1.08
LR = 0.03
STEPS = 80


def histogram(pos):
    """Width-scaled Gaussian pair histogram (differentiable)."""
    return radius_softmax_histogram(
        pos,
        bin_edges=EDGES,
        mode="gaussian",
        soft_alpha=SOFT_ALPHA,
        boxsize=BOX,
        r_max=float(EDGES[-1]),
    )


def main() -> None:
    rng = np.random.default_rng(0)
    # Keep the stretched catalogue inside the box.
    base = rng.uniform(0.15 * BOX, 0.85 * BOX, size=(N, 3))
    centre = 0.5 * BOX
    pos0 = jnp.asarray(base, dtype=jnp.float32)

    def stretch(theta):
        return centre + jnp.exp(theta) * (pos0 - centre)

    # The "measurement": histogram of the truly stretched catalogue.
    target = jax.block_until_ready(histogram(stretch(jnp.log(TRUE_SCALE))))
    norm = jnp.mean(target * target)

    def loss(theta):
        h = histogram(stretch(theta))
        return jnp.mean((h - target) ** 2) / norm

    # Compile the loss, not the loop: everything expensive (tree traversal,
    # pair kernel, adjoint) is inside loss; Adam is three scalar operations.
    # The CPU mirror builds trees on the host and cannot be traced, so there we
    # stay eager.
    if jax.default_backend() != "cpu":
        loss = jax.jit(loss)

    def step(theta, m, v, t):
        value, grad = jax.value_and_grad(loss)(theta)
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad * grad
        mhat = m / (1.0 - 0.9 ** t)
        vhat = v / (1.0 - 0.999 ** t)
        theta = theta - LR * mhat / (jnp.sqrt(vhat) + 1e-8)
        return theta, m, v, value

    theta = jnp.zeros((), dtype=jnp.float32)
    m = jnp.zeros((), dtype=jnp.float32)
    v = jnp.zeros((), dtype=jnp.float32)
    print(f"true scale = {TRUE_SCALE:.4f}, start = {float(jnp.exp(theta)):.4f}")
    for t in range(1, STEPS + 1):
        theta, m, v, value = step(theta, m, v, jnp.asarray(t, dtype=jnp.float32))
        if t == 1 or t % 10 == 0:
            print(f"step {t:3d}  loss {float(value):.3e}  "
                  f"scale {float(jnp.exp(theta)):.5f}")

    recovered = float(jnp.exp(theta))
    print(f"recovered scale = {recovered:.5f} "
          f"(true {TRUE_SCALE:.5f}, error {abs(recovered - TRUE_SCALE):.1e})")


if __name__ == "__main__":
    main()
