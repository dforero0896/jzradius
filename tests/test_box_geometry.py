"""Rectangular periodic geometry primitives (M9).

The kernels still assume a cubic box until M9.3; these tests cover the
configuration/math helpers that the rectangular traversal and kernels will use.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jzradius.config import (
    normalize_boxsize,
    normalize_boxsize_lengths,
    r_safe,
    validate_r_max,
)
from jzradius.errors import RadiusConfigError
from jzradius.math import pair_r_safe, periodic_delta, periodic_distance

pytestmark = pytest.mark.unit


def test_normalize_boxsize_lengths_scalar_and_vector():
    np.testing.assert_array_equal(normalize_boxsize_lengths(10.0), [10.0, 10.0, 10.0])
    np.testing.assert_array_equal(
        normalize_boxsize_lengths((10.0, 20.0, 30.0)), [10.0, 20.0, 30.0]
    )
    np.testing.assert_array_equal(normalize_boxsize_lengths(None, periodic=False),
                                  [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(normalize_boxsize_lengths((10.0, 20.0, 30.0),
                                                            periodic=False),
                                  [0.0, 0.0, 0.0])


@pytest.mark.parametrize("boxsize", [0.0, -1.0, np.nan, np.inf])
def test_normalize_boxsize_rejects_non_positive_or_non_finite(boxsize):
    with pytest.raises(RadiusConfigError):
        normalize_boxsize_lengths((10.0, boxsize, 30.0), periodic=True)


def test_normalize_boxsize_keeps_the_cubic_contract():
    assert normalize_boxsize((10.0, 10.0, 10.0)) == 10.0
    with pytest.raises(RadiusConfigError, match="anisotropic boxsize"):
        normalize_boxsize((10.0, 20.0, 30.0))
    with pytest.raises(RadiusConfigError):
        normalize_boxsize((10.0, 20.0), periodic=True)


def test_validate_r_max_has_no_upper_bound_in_a_periodic_box():
    validate_r_max(4.9, (10.0, 20.0, 30.0))
    validate_r_max(5.0, (10.0, 20.0, 30.0))
    validate_r_max(1000.0, (10.0, 20.0, 30.0))
    validate_r_max(4.0, 10.0)
    validate_r_max(5.0, 10.0)
    for bad in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(RadiusConfigError):
            validate_r_max(bad, 10.0)
    with pytest.raises(RadiusConfigError):
        validate_r_max(1.0, (10.0, 20.0))


def test_r_safe_uses_the_smallest_positive_side():
    assert r_safe((1.0, 2.0, 4.0), "float64") == pytest.approx(1e-12)
    assert r_safe((0.0, 2.0, 4.0), "float32") == pytest.approx(2e-12)
    assert pair_r_safe((1.0, 2.0, 4.0), "float64") == pytest.approx(1e-12)
    assert pair_r_safe((0.0, 2.0, 4.0), "float32") == pytest.approx(2e-12)


def test_periodic_delta_and_distance_accept_rectangular_box():
    box = np.array([10.0, 20.0, 30.0])
    delta = np.array([[9.0, 19.0, 29.0], [-11.0, -21.0, 4.0], [1.0, 2.0, 3.0]])
    got = np.asarray(periodic_delta(jnp.asarray(delta), jnp.asarray(box)))
    expected = delta - box * np.round(delta / box)
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-15)

    r = np.asarray(periodic_distance(jnp.asarray(delta), jnp.asarray(box)))
    np.testing.assert_allclose(
        r, np.sqrt(np.sum(expected * expected, axis=-1)), rtol=1e-12, atol=1e-14
    )


def test_periodic_delta_gradient_with_rectangular_box():
    box = jnp.array([10.0, 20.0, 30.0])
    delta = jnp.array([1.3, 2.7, -0.4])
    d = periodic_delta(delta, box)
    r = periodic_distance(delta, box)
    grad = jax.grad(lambda x: periodic_distance(x, box))(delta)
    np.testing.assert_allclose(np.asarray(grad), np.asarray(d / r),
                               rtol=1e-12, atol=1e-14)


def test_float32_rectangular_wrap_matches_numpy():
    box = np.array([10.0, 20.0, 30.0], dtype=np.float32)
    delta = np.array([[8.5, -18.0, 14.0]], dtype=np.float32)
    got = np.asarray(periodic_delta(jnp.asarray(delta), jnp.asarray(box)))
    expected = delta - box * np.round(delta / box)
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-5)
