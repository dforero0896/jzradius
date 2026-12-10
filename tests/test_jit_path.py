"""A2 gate: the GPU plane path must be traceable and jit-able.

These tests exercise the production path only.  They are GPU-marked because
the plane hierarchy (jztree) is a device program; the CPU fallback is
deliberately not used here.
"""

import numpy as np
import pytest

import jax
import jax.numpy as jnp

from jzradius import radius_softmax_histogram

pytestmark = [pytest.mark.integration, pytest.mark.gpu]

BOX = 1.0
R_MAX = 0.08
TEMPERATURE = 0.05
CENTERS = jnp.linspace(0.004, 0.076, 12)
COEFF = jnp.linspace(0.5, 1.5, 12)


def _hist(pos):
    return radius_softmax_histogram(
        pos,
        bin_centers=CENTERS,
        temperature=TEMPERATURE,
        boxsize=BOX,
        r_max=R_MAX,
        self_query=True,
        pair_convention="unique",
    )


def _loss(pos):
    return jnp.sum(_hist(pos) * COEFF)


def _positions(n=512, seed=11):
    return jax.random.uniform(
        jax.random.PRNGKey(seed), (n, 3), dtype=jnp.float64, minval=0.0, maxval=BOX
    )


def test_jit_forward_matches_eager():
    pos = _positions()
    expected = _hist(pos)
    got = jax.jit(_hist)(pos)
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-14)
    assert np.all(np.isfinite(np.asarray(got)))


def test_jit_grad_matches_eager():
    pos = _positions()
    expected = jax.grad(_loss)(pos)
    got = jax.jit(jax.grad(_loss))(pos)
    np.testing.assert_allclose(got, expected, rtol=1e-11, atol=1e-13)
    assert np.all(np.isfinite(np.asarray(got)))


def test_jit_value_and_grad_matches_eager():
    pos = _positions()
    expected = jax.value_and_grad(_loss)(pos)
    got = jax.jit(jax.value_and_grad(_loss))(pos)
    np.testing.assert_allclose(got[0], expected[0], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(got[1], expected[1], rtol=1e-11, atol=1e-13)


def test_eager_overflow_raises():
    from jzradius.errors import WorkQueueOverflow

    pos = _positions(512)
    with pytest.raises(WorkQueueOverflow):
        radius_softmax_histogram(
            pos,
            bin_centers=CENTERS,
            temperature=TEMPERATURE,
            boxsize=BOX,
            r_max=R_MAX,
            self_query=True,
            max_work_items=1,
        )


def test_jitted_path_has_no_host_callbacks():
    """The compiled program must not contain a host-callback primitive."""
    pos = _positions()
    jaxpr = jax.make_jaxpr(jax.jit(_loss))(pos)
    text = str(jaxpr)
    assert "callback" not in text.lower()
    assert "host" not in text.lower()


def _hist_cross(q, s):
    return radius_softmax_histogram(
        q,
        s,
        bin_centers=CENTERS,
        temperature=TEMPERATURE,
        boxsize=BOX,
        r_max=R_MAX,
        weights_source=jnp.ones((s.shape[0],), dtype=s.dtype),
    )


def _loss_cross(q, s):
    return jnp.sum(_hist_cross(q, s) * COEFF)


def test_jit_cross_forward_matches_eager():
    q = _positions(384, seed=21)
    s = _positions(512, seed=22)
    expected = _hist_cross(q, s)
    got = jax.jit(_hist_cross)(q, s)
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-14)
    assert np.all(np.isfinite(np.asarray(got)))


def test_jit_cross_grad_matches_eager():
    q = _positions(384, seed=31)
    s = _positions(512, seed=32)
    expected = jax.grad(_loss_cross, argnums=(0, 1))(q, s)
    got = jax.jit(jax.grad(_loss_cross, argnums=(0, 1)))(q, s)
    for e, g in zip(expected, got):
        np.testing.assert_allclose(g, e, rtol=1e-11, atol=1e-13)
        assert np.all(np.isfinite(np.asarray(g)))


def test_jitted_cross_has_no_host_callbacks():
    q = _positions(384, seed=41)
    s = _positions(512, seed=42)
    text = str(jax.make_jaxpr(jax.jit(_loss_cross))(q, s)).lower()
    assert "callback" not in text
    assert "host" not in text


def test_cross_plane_path_matches_bruteforce():
    from jzradius.reference import reference_histogram

    q = _positions(96, seed=51)
    s = _positions(128, seed=52)
    wq = jax.random.uniform(jax.random.PRNGKey(53), (q.shape[0],), dtype=q.dtype)
    ws = jax.random.uniform(jax.random.PRNGKey(54), (s.shape[0],), dtype=s.dtype)
    got = radius_softmax_histogram(
        q,
        s,
        bin_centers=CENTERS,
        temperature=TEMPERATURE,
        boxsize=BOX,
        r_max=R_MAX,
        weights_query=wq,
        weights_source=ws,
    )
    ref = reference_histogram(
        q,
        s,
        CENTERS,
        TEMPERATURE,
        BOX,
        r_max=R_MAX,
        weights_query=wq,
        weights_source=ws,
    )
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-13)


# --- D016: a traced program cannot raise, so it must fail loudly -------------


def test_jit_overflow_poisons_instead_of_undercounting():
    """A too-small ``max_work_items`` must yield NaN, never a plausible count.

    The traversal stops at the level that does not fit and sentinel-pads the
    rest of the interaction list, so without the status channel the kernels
    would return the histogram of a *subset* of the pairs.
    """
    pos = _positions()

    def tiny(p):
        return radius_softmax_histogram(
            p,
            bin_centers=CENTERS,
            temperature=TEMPERATURE,
            boxsize=BOX,
            r_max=R_MAX,
            self_query=True,
            max_work_items=8,
        )

    got = np.asarray(jax.jit(tiny)(pos))
    assert np.all(np.isnan(got)), got


def test_jit_overflow_poisons_gradients():
    pos = _positions()

    def tiny(p):
        return jnp.sum(
            radius_softmax_histogram(
                p,
                bin_centers=CENTERS,
                temperature=TEMPERATURE,
                boxsize=BOX,
                r_max=R_MAX,
                self_query=True,
                max_work_items=8,
            )
        )

    grad = np.asarray(jax.jit(jax.grad(tiny))(pos))
    assert np.all(np.isnan(grad))


def test_jit_hard_edges_beyond_rmax_poison():
    """Traced hard mode cannot raise on ``edges[-1] > r_max``; it must be NaN."""
    pos = _positions()
    edges = jnp.array([0.0, 0.04, 0.08, 0.20])  # last edge beyond R_MAX

    def loss(p):
        return radius_softmax_histogram(
            p,
            bin_edges=edges,
            boxsize=BOX,
            r_max=R_MAX,
            self_query=True,
            mode="hard",
        )

    got = np.asarray(jax.jit(loss)(pos))
    assert np.all(np.isnan(got)), got


def test_eager_hard_edges_beyond_rmax_raises():
    from jzradius.errors import RadiusConfigError

    pos = _positions()
    edges = jnp.array([0.0, 0.04, 0.08, 0.20])
    with pytest.raises(RadiusConfigError):
        radius_softmax_histogram(
            pos,
            bin_edges=edges,
            boxsize=BOX,
            r_max=R_MAX,
            self_query=True,
            mode="hard",
        )
