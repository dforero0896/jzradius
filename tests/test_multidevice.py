"""Phases 1-2 of `docs/multidevice-plan.md`: sharded two-point counts.

The sharded path splits the query catalogue over a device mesh, replicates the
source, and sums the per-device histograms.  Two things are checked here:

* a **1-device mesh must reproduce the plain call exactly** -- that validates
  the `shard_map` plumbing, the padding and jztree's `num_total` sizing without
  needing several GPUs, so it runs on any GPU node;
* a **multi-device mesh must reproduce it too** -- the actual distribution
  claim, skipped below two GPU devices.

Cross correlations and `pair_convention="unique"` self-correlations are
covered.  A sharded self-correlation is a cross walk over per-device *suffixes*
of the catalogue, with the unordered rule applied to the global input indices;
its correctness at a shard boundary is the point of the mismatch-shaped sizes
(1001 is divisible by neither 2 nor 3).

Unit-weight hard counts are integers held exactly in float64, so they are
compared with `array_equal`: a mis-partitioned pair set shows up as a different
count, not as a tolerance.  Weighted and soft counts are real sums whose
per-shard partial additions reorder, so they get a tight relative tolerance
instead.
"""

from __future__ import annotations

import numpy as np
import pytest

import jax
import jax.numpy as jnp

from jzradius import create_sharding_mesh, radius_softmax_histogram
from jzradius.errors import RadiusConfigError

pytestmark = [pytest.mark.integration, pytest.mark.gpu]

BOX = 1.0
R_MAX = 0.08
EDGES = np.linspace(0.0, R_MAX, 13)


def _gpu_devices():
    """CUDA devices as jax sees them.

    jax labels a GPU device `platform == "gpu"` (the XLA client is called
    "cuda"); matching on "cuda" alone silently reports zero devices and skips
    every multi-device test on a node that has three (measured on gn01).
    """
    return [d for d in jax.devices() if d.platform in ("gpu", "cuda")]


needs_multi_gpu = pytest.mark.skipif(
    len(_gpu_devices()) < 2,
    reason=f"sharding test needs >= 2 GPU devices, found {len(_gpu_devices())}",
)


def _catalogues(nq: int, ns: int, seed: int = 11):
    rng = np.random.default_rng(seed)
    return (
        jnp.asarray(rng.uniform(0.0, BOX, (nq, 3))),
        jnp.asarray(rng.uniform(0.0, BOX, (ns, 3))),
        jnp.asarray(rng.uniform(0.5, 1.5, (nq,))),
        jnp.asarray(rng.uniform(0.5, 1.5, (ns,))),
    )


def _cross(q, s, wq, ws, *, mesh=None, weights=False, mode="hard", leaf=32):
    kw = dict(boxsize=BOX, r_max=R_MAX, mode=mode, leaf_size=leaf,
              sharding_mesh=mesh)
    if weights:
        kw.update(weights_query=wq, weights_source=ws)
    if mode == "hard":
        kw["bin_edges"] = EDGES
    else:
        kw["temperature"] = 0.01
    return radius_softmax_histogram(q, s, **kw)


def _run(nq, ns, **kw):
    return _cross(*_catalogues(nq, ns), **kw)


@pytest.mark.parametrize("nq,ns", [(1000, 500), (1001, 500), (999, 517)])
def test_one_device_mesh_matches_plain_call(nq, ns):
    """The mesh plumbing, padding and num_total sizing must be a no-op at D=1."""
    plain = _run(nq, ns)
    with_shard = _run(nq, ns, mesh=create_sharding_mesh((1,)))
    a, b = np.asarray(plain), np.asarray(with_shard)
    assert np.array_equal(a, b), (
        f"1-device mesh changed the counts at nq={nq}, ns={ns}: "
        f"max rel {np.max(np.abs(a - b) / np.maximum(np.abs(a), 1.0)):.3e}"
    )


@needs_multi_gpu
@pytest.mark.parametrize("weights", [False, True], ids=["unit", "weighted"])
@pytest.mark.parametrize("mode", ["hard", "softmax"])
def test_multi_device_matches_single_device(mode, weights):
    nq, ns = 1001, 500  # nq is not divisible by 2 or 3: exercises padding
    single = _run(nq, ns, mode=mode, weights=weights)
    mesh = create_sharding_mesh((len(_gpu_devices()),))
    sharded = _run(nq, ns, mesh=mesh, mode=mode, weights=weights)

    a = np.asarray(single, dtype=np.float64)
    b = np.asarray(sharded, dtype=np.float64)
    rel = np.max(np.abs(a - b) / np.maximum(np.abs(a), 1e-30))
    # Exactness is only expected for unit weights: there every bin is an
    # integer below 2**53, so summation order cannot matter.  With random
    # weights -- including "hard" mode, which sums weights, not counts -- the
    # per-shard partial sums reorder the addition, and ulp-level differences
    # are the correct answer (measured: 4.5e-16 on 3 devices).
    if mode == "hard" and not weights:
        assert np.array_equal(a, b), f"unit-weight hard counts differ, max rel {rel:.3e}"
    else:
        assert rel < 1e-12, f"{mode}/{weights} counts differ, max rel {rel:.3e}"


@needs_multi_gpu
def test_sharded_total_pairs_equals_single():
    """A coarse invariant that catches any pair dropped by the partition."""
    nq, ns = 2000, 1000
    single = np.asarray(_run(nq, ns), dtype=np.float64).sum()
    mesh = create_sharding_mesh((len(_gpu_devices()),))
    sharded = np.asarray(_run(nq, ns, mesh=mesh), dtype=np.float64).sum()
    assert single == sharded


# ---------------------------------------------------------------------------
# Phase 2: sharded self-correlation.
# ---------------------------------------------------------------------------


def _self(n, *, mesh=None, weights=False, mode="hard", leaf=32, seed=11):
    q, _, wq, _ = _catalogues(n, n, seed)
    kw = dict(boxsize=BOX, r_max=R_MAX, mode=mode, leaf_size=leaf,
              sharding_mesh=mesh)
    if weights:
        kw["weights_query"] = wq
    if mode == "hard":
        kw["bin_edges"] = EDGES
    else:
        kw["temperature"] = 0.01
    return radius_softmax_histogram(q, **kw)


@pytest.mark.parametrize("n", [1000, 1001, 999])
def test_one_device_mesh_matches_plain_self(n):
    """D=1 must be a no-op for self-correlation too (padding included)."""
    plain = np.asarray(_self(n))
    sharded = np.asarray(_self(n, mesh=create_sharding_mesh((1,))))
    assert np.array_equal(plain, sharded), (
        f"1-device mesh changed self counts at n={n}"
    )


@needs_multi_gpu
@pytest.mark.parametrize("weights", [False, True], ids=["unit", "weighted"])
@pytest.mark.parametrize("mode", ["hard", "softmax"])
def test_sharded_self_matches_single_device(mode, weights):
    """The global-index unordered rule must survive the shard boundary.

    n=1001 is deliberately not divisible by 2 or 3, so the shards are uneven
    and the padded filler rows are exercised.
    """
    n = 1001
    single = np.asarray(_self(n, mode=mode, weights=weights), dtype=np.float64)
    mesh = create_sharding_mesh((len(_gpu_devices()),))
    sharded = np.asarray(
        _self(n, mesh=mesh, mode=mode, weights=weights), dtype=np.float64
    )
    rel = np.max(np.abs(single - sharded) / np.maximum(np.abs(single), 1e-30))
    if mode == "hard" and not weights:
        assert np.array_equal(single, sharded), (
            f"unit-weight hard self counts differ, max rel {rel:.3e}"
        )
    else:
        assert rel < 1e-12, (
            f"self {mode}/{weights} counts differ, max rel {rel:.3e}"
        )


@needs_multi_gpu
def test_sharded_self_total_pairs_never_exceeds_unique():
    """Guard the unordered rule: a full-source cross walk would double this."""
    n = 2000
    single = np.asarray(_self(n), dtype=np.float64)
    mesh = create_sharding_mesh((len(_gpu_devices()),))
    sharded = np.asarray(_self(n, mesh=mesh), dtype=np.float64)
    assert np.array_equal(single, sharded)
    # Sanity: fewer than n*(n-1)/2 pairs (only the ones inside r_max).
    assert sharded.sum() < 0.5 * n * (n - 1)


def test_sharded_self_directed_half_is_refused():
    """Only `unique` has a global-index rule in Phase 2."""
    q = _catalogues(500, 500)[0]
    with pytest.raises(RadiusConfigError, match="directed_half"):
        radius_softmax_histogram(
            q, bin_edges=EDGES, boxsize=BOX, r_max=R_MAX, mode="hard",
            pair_convention="directed_half",
            sharding_mesh=create_sharding_mesh((1,)),
        )


def test_exchange_is_refused_for_now():
    q, s, _, _ = _catalogues(500, 500)
    with pytest.raises(NotImplementedError, match="Phase 5"):
        radius_softmax_histogram(
            q, s, bin_edges=EDGES, boxsize=BOX, r_max=R_MAX, mode="hard",
            sharding_mesh=create_sharding_mesh((1,)), exchange=True,
        )


# ---------------------------------------------------------------------------
# Anisotropic axes on the sharded path (multipoles, theta, (rp, pi)).
# ---------------------------------------------------------------------------
THETA = np.linspace(1.0, 20.0, 9)          # degrees
# The box in this file is 1.0, so the projected grid has to stay well inside
# the single-image regime (r_max < box/2).
RP_EDGES = np.linspace(0.01, 0.10, 7)
PI_EDGES = np.linspace(-0.15, 0.15, 13)


def _aniso(kind, *, mesh=None, mode="hard", ells=(0, 2), los="z", n=1001,
           seed=17):
    rng = np.random.default_rng(seed)
    if kind == "theta":
        v = rng.normal(size=(n, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        kw = dict(bin_edges=THETA, binning="theta", mode=mode,
                  sharding_mesh=mesh, self_query=True,
                  pair_convention="unique", leaf_size=32)
        if mode != "hard":
            kw["temperature"] = 0.05
        return radius_softmax_histogram(jnp.asarray(v), **kw)
    pos = jnp.asarray(rng.uniform(0.0, BOX, (n, 3)))
    if kind == "multipoles":
        kw = dict(bin_edges=EDGES, binning="s", ells=ells, los=los,
                  r_max=R_MAX)
    elif mode == "softmax":
        # Softmax takes the rp centres, not edges (the pi axis keeps edges).
        kw = dict(bin_centers=0.5 * (RP_EDGES[:-1] + RP_EDGES[1:]),
                  bin_edges2=PI_EDGES, binning="rp_pi", los=los)
    else:
        kw = dict(bin_edges=RP_EDGES, bin_edges2=PI_EDGES, binning="rp_pi",
                  los=los)
    return radius_softmax_histogram(
        pos, boxsize=BOX, mode=mode, self_query=True, pair_convention="unique",
        sharding_mesh=mesh, leaf_size=32, **kw,
    )


def _assert_same(plain, sharded, label, scale=None):
    a = np.asarray(plain, dtype=np.float64)
    b = np.asarray(sharded, dtype=np.float64)
    assert a.shape == b.shape, f"{label}: shape {a.shape} vs {b.shape}"
    # L-infinity error relative to the *largest* bin, not to each bin: an odd
    # multipole of a uniform catalogue is ~1e-16 in every bin, and dividing by
    # that scales pure round-off up to O(1e14).
    if scale is None:
        scale = max(np.abs(a).max(), np.abs(b).max())
    rel = np.max(np.abs(a - b)) / scale if scale else 0.0
    # float32 sums reorder across shards; float64 must stay at round-off.
    tol = 1e-12 if a.dtype == np.float64 else 5e-5
    assert rel <= tol, f"{label}: counts differ, max rel {rel:.3e}"


@pytest.mark.parametrize("kind,mode", [
    ("multipoles", "hard"), ("multipoles", "gaussian"),
    ("theta", "hard"), ("theta", "gaussian"), ("theta", "softmax"),
    ("rp_pi", "hard"), ("rp_pi", "gaussian"), ("rp_pi", "softmax"),
])
def test_one_device_mesh_matches_plain_anisotropic(kind, mode):
    """D=1 must be a no-op for every anisotropic axis."""
    plain = _aniso(kind, mode=mode)
    sharded = _aniso(kind, mode=mode, mesh=create_sharding_mesh((1,)))
    _assert_same(plain, sharded, f"{kind}/{mode} D=1")


@pytest.mark.parametrize("ells", [(0,), (0, 2), (1,), (1, 3)])
def test_one_device_mesh_matches_plain_multipole_ells(ells):
    """Odd ells exercise the self-pair symmetrisation on the sharded walk.

    An odd pole of an isotropic catalogue cancels to round-off, so the error
    is measured against the monopole counts, not against the pole itself.
    """
    mono = np.abs(np.asarray(_aniso("multipoles", ells=(0,)))).max()
    plain = _aniso("multipoles", ells=ells)
    sharded = _aniso("multipoles", ells=ells,
                     mesh=create_sharding_mesh((1,)))
    _assert_same(plain, sharded, f"multipoles{ells} D=1", scale=mono)


@pytest.mark.parametrize("los", ["z", "midpoint", "endpoint"])
def test_one_device_mesh_matches_plain_local_los(los):
    """A local line of sight normalises the stored positions per pair."""
    plain = _aniso("multipoles", los=los)
    sharded = _aniso("multipoles", los=los,
                     mesh=create_sharding_mesh((1,)))
    _assert_same(plain, sharded, f"multipoles los={los} D=1")


@needs_multi_gpu
@pytest.mark.parametrize("kind,mode", [
    ("multipoles", "hard"), ("multipoles", "gaussian"),
    ("theta", "hard"), ("theta", "softmax"),
    ("rp_pi", "hard"), ("rp_pi", "gaussian"),
])
def test_sharded_anisotropic_matches_single_device(kind, mode):
    """The anisotropic axes must be in the shard_map operands, not dropped."""
    mesh = create_sharding_mesh((len(_gpu_devices()),))
    plain = _aniso(kind, mode=mode)
    sharded = _aniso(kind, mode=mode, mesh=mesh)
    _assert_same(plain, sharded, f"{kind}/{mode} sharded")
