"""jzradius must work in a float32 script with ``jax_enable_x64`` unset.

The conftest enables x64 for the rest of the suite, so this module flips the
flag off for the duration of each test and restores it afterwards.  Positions,
weights and bin centres stay float32; the kernels widen them for the pair
arithmetic and only the stored histogram is float32.
"""

import numpy as np
import pytest

import jax
import jax.numpy as jnp

from jzradius.histogram import radius_softmax_histogram


def _setup(n=2000, box=1.0, r_max=0.05):
    rng = np.random.default_rng(0)
    pos = rng.uniform(0.0, box, (n, 3))
    w = rng.uniform(0.5, 1.5, n)
    edges = np.linspace(0.0, r_max, 21)
    centers = 0.5 * (edges[1:] + edges[:-1])
    return pos, w, edges, centers, box, r_max


def _weighted_reference(pos, w, edges, box):
    d = pos[:, None, :] - pos[None, :, :]
    d -= box * np.round(d / box)
    r = np.sqrt((d * d).sum(-1))
    iu = np.triu_indices(len(pos), 1)
    return np.histogram(r[iu], bins=edges, weights=w[iu[0]] * w[iu[1]])[0]


def _call(pos, w, centres, box, r_max, *, soft):
    p = jnp.asarray(pos, jnp.float32)
    ww = jnp.asarray(w, jnp.float32)
    kw = (
        dict(bin_centers=centres) if soft else dict(bin_edges=centres, mode="hard")
    )
    return radius_softmax_histogram(
        p, weights_query=ww, weights_source=ww, boxsize=box, r_max=r_max, **kw
    )


def test_float32_without_x64_hard_and_soft():
    pos, w, edges, centers, box, r_max = _setup()
    old = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", False)
    try:
        h = _call(pos, w, edges, box, r_max, soft=False)
        assert h.dtype == jnp.float32
        ref = _weighted_reference(pos, w, edges, box)
        np.testing.assert_allclose(
            np.asarray(h), ref, rtol=2e-6, atol=1e-6
        )

        s = _call(pos, w, centers, box, r_max, soft=True)
        assert s.dtype == jnp.float32
        # softmax conserves each pair's weight, so the totals agree.
        np.testing.assert_allclose(
            float(s.sum()), float(h.sum()), rtol=2e-6
        )

        def soft_hist(p):
            ww = jnp.asarray(w, jnp.float32)
            return radius_softmax_histogram(
                p, weights_query=ww, weights_source=ww, boxsize=box,
                r_max=r_max, bin_centers=centers,
            )

        def loss(p):
            return jnp.sum(
                soft_hist(p) * jnp.arange(centers.size, dtype=p.dtype)
            )

        g = jax.grad(loss)(jnp.asarray(pos, jnp.float32))
        assert g.dtype == jnp.float32
        assert np.isfinite(np.asarray(g)).all()
        assert float(jnp.abs(g).sum()) > 0.0
    finally:
        jax.config.update("jax_enable_x64", old)


@pytest.mark.skipif(
    jax.default_backend() != "gpu", reason="jit path is GPU-only"
)
def test_float32_without_x64_jit_and_grad():
    pos, w, edges, centers, box, r_max = _setup(n=3000)
    old = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", False)
    try:
        p = jnp.asarray(pos, jnp.float32)
        ww = jnp.asarray(w, jnp.float32)

        def hard(p, ww):
            return radius_softmax_histogram(
                p, weights_query=ww, weights_source=ww, boxsize=box,
                r_max=r_max, bin_edges=edges, mode="hard",
            )

        def soft(p, ww):
            return radius_softmax_histogram(
                p, weights_query=ww, weights_source=ww, boxsize=box,
                r_max=r_max, bin_centers=centers,
            )

        h = jax.jit(hard)(p, ww)
        h.block_until_ready()
        assert h.dtype == jnp.float32
        np.testing.assert_allclose(
            np.asarray(h), _weighted_reference(pos, w, edges, box),
            rtol=5e-6, atol=1e-6,
        )

        def loss(p, ww):
            return jnp.sum(soft(p, ww) * jnp.arange(centers.size, dtype=p.dtype))

        g = jax.jit(jax.grad(loss, argnums=(0, 1)))(p, ww)
        assert g[0].dtype == jnp.float32 and g[1].dtype == jnp.float32
        assert np.isfinite(np.asarray(g[0])).all()
        assert np.isfinite(np.asarray(g[1])).all()
    finally:
        jax.config.update("jax_enable_x64", old)
