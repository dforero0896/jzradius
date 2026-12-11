"""lsstypes frontend, mirroring :mod:`cucount.types`.

The point of this module is a *drop-in* switch from ``cucount.types``::

    # before
    from cucount.types import count2, count2_soft
    from cucount.jax import Particles, BinAttrs, MeshAttrs

    # after
    from jzradius.types import count2, count2_soft
    from jzradius.types import Particles, BinAttrs, MeshAttrs

The constructor shapes, the ``count2(particles, battrs=..., mattrs=...)``
signature and the returned ``{name: lsstypes.Count2}`` mapping follow cucount.
Only the isotropic separation axis is served: ``BinAttrs(s=edges)`` for hard
and soft Gaussian counts.  Multipoles (``mu``/``pole``), jackknife splits,
spin/bitwise weights, selections and ``count3`` are not implemented and raise
``NotImplementedError`` rather than being silently ignored; the multipole
design is in ``PLAN_MULTIPOLES.md``.

Conventions, so the numbers mean the same as cucount's:

* jzradius enumerates each unordered pair once.  cucount reports an
  autocorrelation as ordered pairs, so the autocorrelation counts here are
  multiplied by two; a cross count is each (query, source) pair once in both
  libraries.  Both conventions were checked against ``cucount.types`` on the
  CPU mirror.
* ``Count2.norm`` is cucount's normalisation: ``(sum w)^2 - sum w^2`` for an
  autocorrelation, ``sum w1 * sum w2`` for a cross count.  The diagonal pairs
  are absent from jzradius's unique enumeration, so no self-pair subtraction
  is needed (cucount does that subtraction explicitly).
* ``attrs['wsum']`` is ``[sum w1, sum w2]`` as in cucount.

``lsstypes`` is imported lazily, so importing this module only needs JAX.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

import jax.numpy as jnp

from .errors import RadiusConfigError
from .histogram import radius_softmax_histogram


class Particles:
    """Positions and optional weights, with cucount's constructor shape.

    ``spin_values``, ``splits``, ``bitwise`` and ``exchange`` are accepted so
    existing calls parse, but any non-empty value raises: jzradius counts
    scalar-weighted particles only.
    """

    def __init__(
        self,
        positions,
        weights=None,
        spin_values=None,
        splits=None,
        positions_type="pos",
        index_value=None,
        exchange=False,
        sharding_mesh=None,
    ):
        if spin_values is not None:
            raise NotImplementedError("jzradius does not support spin weights")
        if splits is not None:
            raise NotImplementedError("jzradius does not support split/jackknife")
        if index_value is not None or exchange or sharding_mesh is not None:
            raise NotImplementedError(
                "jzradius does not support index_value/exchange/sharding_mesh"
            )
        if positions_type not in ("pos",):
            raise NotImplementedError(
                f"positions_type={positions_type!r} is not supported"
            )
        pos = jnp.asarray(positions)
        if pos.ndim != 2 or pos.shape[1] != 3:
            raise RadiusConfigError(f"positions must be (N, 3), got {pos.shape}")
        if weights is not None:
            weights = jnp.asarray(weights)
            if weights.shape != (pos.shape[0],):
                raise RadiusConfigError(
                    f"weights must have shape ({pos.shape[0]},), "
                    f"got {weights.shape}"
                )
        self.positions = pos
        self.weights = weights

    def __len__(self):
        return int(self.positions.shape[0])

    def __repr__(self):
        return f"Particles(n={len(self)}, weights={self.weights is not None})"


class BinAttrs:
    """Isotropic separation bins: ``BinAttrs(s=edges)``.

    ``mu``, ``pole``, ``theta`` and ``k`` are rejected: jzradius has no
    angular/multipole binning.  ``s`` must be strictly increasing, as in
    cucount.
    """

    def __init__(self, s=None, mu=None, pole=None, theta=None, k=None, **kwargs):
        unsupported = {
            name: value
            for name, value in
            (("mu", mu), ("pole", pole), ("theta", theta), ("k", k))
            if value is not None
        }
        if unsupported:
            raise NotImplementedError(
                "jzradius is isotropic: only BinAttrs(s=edges) is supported, "
                f"got {sorted(unsupported)}"
            )
        if kwargs:
            raise NotImplementedError(
                f"unsupported BinAttrs arguments: {sorted(kwargs)}"
            )
        if s is None:
            raise RadiusConfigError("BinAttrs requires s=edges")
        edges = np.asarray(s, dtype=np.float64)
        if edges.ndim != 1 or edges.size < 2:
            raise RadiusConfigError("s must be a 1-D array of at least 2 edges")
        if not np.all(np.isfinite(edges)) or np.any(np.diff(edges) <= 0):
            raise RadiusConfigError("s edges must be finite and strictly increasing")
        self.s = edges

    def edges(self, name="s"):
        if name != "s":
            raise KeyError(name)
        return np.stack([self.s[:-1], self.s[1:]], axis=-1)

    def coords(self, names=None):
        centres = 0.5 * (self.s[:-1] + self.s[1:])
        if names is None:
            return {"s": centres}
        return [centres if name == "s" else self._missing(name) for name in names]

    @staticmethod
    def _missing(name):
        raise KeyError(name)

    @property
    def n_bins(self) -> int:
        return int(self.s.size - 1)


class MeshAttrs:
    """Periodic box geometry.  jzradius needs ``boxsize``; ``cellsize`` is ignored.

    Accepts cucount's shape ``MeshAttrs(*particles, boxsize=..., battrs=...)``
    as well as the shorter ``MeshAttrs(boxsize=...)``.
    """

    def __init__(
        self,
        *particles,
        boxsize=None,
        battrs=None,
        periodic=True,
        cellsize=None,
        backend=None,
        **kwargs,
    ):
        if kwargs:
            raise NotImplementedError(
                f"unsupported MeshAttrs arguments: {sorted(kwargs)}"
            )
        if not periodic:
            raise NotImplementedError("jzradius only supports periodic boxes")
        if boxsize is None:
            raise RadiusConfigError(
                "MeshAttrs requires boxsize; jzradius does not infer it"
            )
        if np.ndim(boxsize) != 0:
            raise RadiusConfigError(f"boxsize must be a scalar, got {boxsize!r}")
        self.boxsize = float(boxsize)
        if not np.isfinite(self.boxsize) or self.boxsize <= 0:
            raise RadiusConfigError(f"boxsize must be positive, got {boxsize}")
        self.battrs = battrs
        self.periodic = True
        # Kept for signature compatibility; jzradius builds its own tree.
        self.cellsize = cellsize
        self.backend = backend


def _weights_of(particle):
    if particle.weights is None:
        return jnp.ones((len(particle),), dtype=particle.positions.dtype)
    return jnp.asarray(particle.weights, dtype=particle.positions.dtype)


def compute_norm2(*particles, return_sum_weights=False):
    """cucount's normalisation, including the autocorrelation self term."""
    if len(particles) not in (1, 2):
        raise ValueError("pass one (autocorrelation) or two Particles")
    w1 = _weights_of(particles[0])
    w2 = w1 if len(particles) == 1 else _weights_of(particles[1])
    s1, s2 = jnp.sum(w1), jnp.sum(w2)
    norm = s1 * s2
    if len(particles) == 1:
        norm = norm - jnp.sum(w1 * w2)
    if return_sum_weights:
        return norm, [s1, s2]
    return norm


def _check_kwargs(kwargs, allowed):
    unknown = set(kwargs) - set(allowed)
    if unknown:
        raise TypeError(
            f"unexpected keyword arguments: {sorted(unknown)}; "
            f"supported: {sorted(allowed)}"
        )


def _to_count2(*, counts, norm, battrs, attrs):
    """Wrap raw counts in ``lsstypes.Count2`` exactly as cucount does."""
    import lsstypes as types

    edges = battrs.s
    centres = 0.5 * (edges[:-1] + edges[1:])
    norm = norm * jnp.ones_like(counts)
    return types.Count2(
        counts=counts,
        norm=norm,
        s=centres,
        s_edges=np.stack([edges[:-1], edges[1:]], axis=-1),
        coords=["s"],
        attrs=attrs,
    )


def _prepare(particles):
    if len(particles) == 0:
        raise ValueError("pass at least one Particles instance")
    for particle in particles:
        if not isinstance(particle, Particles):
            raise TypeError(
                "jzradius.types.count2 takes jzradius.types.Particles "
                f"instances, got {type(particle).__name__}"
            )
    return list(particles)


def _counts_and_norm(particles, battrs, mattrs, mode, soft_alpha, norm):
    if battrs is None:
        raise RadiusConfigError("battrs is required")
    if mattrs is None:
        raise RadiusConfigError("mattrs is required (with boxsize)")
    if len(particles) == 1:
        q = s = particles[0].positions
        wq = ws = _weights_of(particles[0])
        self_query = True
    else:
        q, s = particles[0].positions, particles[1].positions
        wq, ws = _weights_of(particles[0]), _weights_of(particles[1])
        self_query = False

    edges = battrs.s
    raw = radius_softmax_histogram(
        q,
        s if not self_query else None,
        bin_edges=edges,
        mode=mode,
        soft_alpha=soft_alpha,
        boxsize=mattrs.boxsize,
        r_max=float(edges[-1]),
        weights_query=wq,
        weights_source=ws,
        self_query=self_query,
        pair_convention="unique",
    )
    # cucount reports an autocorrelation as ordered pairs (2x the unique
    # enumeration) and a cross count as each (query, source) pair once, which
    # is already what jzradius's "unique" cross enumeration does.
    counts = 2.0 * raw if self_query else raw
    norm_value, wsum = compute_norm2(*particles, return_sum_weights=True)
    if norm is not None:
        norm_value = jnp.asarray(norm)
    return counts, norm_value, {"wsum": wsum}


def count2(*particles, battrs=None, mattrs=None, wattrs=None, sattrs=None,
           spattrs=None, norm=None, backend=None, **kwargs):
    """Hard-binned pair counts in ``lsstypes.Count2`` form.

    Mirrors :func:`cucount.types.count2` for the isotropic separation axis.
    ``wattrs``/``sattrs``/``spattrs``/``backend`` are accepted for signature
    compatibility; non-default values raise ``NotImplementedError``.
    """
    _check_kwargs(kwargs, ())
    if wattrs is not None:
        raise NotImplementedError("jzradius supports plain weights only")
    if sattrs is not None:
        raise NotImplementedError("jzradius does not implement selections")
    if spattrs is not None and getattr(spattrs, "nsplits", 0):
        raise NotImplementedError("jzradius does not implement jackknife splits")
    if backend not in (None, "cuda", "gpu", "cpu"):
        raise NotImplementedError(f"unknown backend {backend!r}")
    particles = _prepare(particles)
    counts, norm_value, attrs = _counts_and_norm(
        particles, battrs, mattrs, mode="hard", soft_alpha=0.5, norm=norm
    )
    return {"weight": _to_count2(
        counts=counts, norm=norm_value, battrs=battrs, attrs=attrs
    )}


def _resolve_soft_alpha(battrs, soft_sigma, soft_alpha):
    if soft_alpha is not None:
        if soft_sigma is not None:
            raise ValueError("pass soft_alpha or soft_sigma, not both")
        return float(soft_alpha)
    edges = battrs.s
    ds = np.diff(edges)
    if soft_sigma is None:
        # cucount's None is half a bin; the fraction is the same on a
        # non-uniform grid, which is exactly jzradius's soft_alpha.
        return 0.5
    sigma = np.asarray(soft_sigma, dtype=np.float64)
    if sigma.ndim == 0:
        sigma = np.full(ds.shape, float(sigma))
    if sigma.shape != ds.shape:
        raise RadiusConfigError(
            f"soft_sigma must be scalar or have {ds.size} entries, "
            f"got {sigma.shape}"
        )
    ratio = sigma / ds
    if not np.allclose(ratio, ratio[0], rtol=1e-12, atol=0.0):
        raise NotImplementedError(
            "jzradius's Gaussian width is a fixed fraction of the bin width; "
            "a soft_sigma that varies per bin cannot be represented"
        )
    return float(ratio[0])


def count2_soft(*particles, battrs=None, mattrs=None, wattrs=None, sattrs=None,
                spattrs=None, norm=None, soft_sigma=None, soft_cutoff=1e-13,
                soft_taps="exact", soft_accum="float32", soft_pad=None,
                soft_norm="gaussian", soft_mu_sigma=None, soft_mu_bins=0,
                soft_mu_edges=None, soft_alpha=None, backend=None, **kwargs):
    """Soft (width-scaled Gaussian) pair counts in ``lsstypes.Count2`` form.

    Drop-in for :func:`cucount.types.count2_soft` on the isotropic axis.  The
    estimator is cucount's ``soft_norm='gaussian'`` quadrature kernel with
    ``soft_pad=0``: ``W_b(r) = A_b exp(-(r-c_b)^2 / (2 sigma_b^2))`` with
    ``sigma_b = soft_alpha * ds_b``.  ``soft_sigma=None`` means half a bin,
    matching cucount; a scalar or per-bin array with a constant
    ``sigma_b / ds_b`` is translated to ``soft_alpha``.

    ``soft_cutoff``/``soft_taps``/``soft_accum`` are speed/precision knobs of
    cucount's kernel; jzradius's kernel has its own (already validated) taps.
    A non-default ``soft_cutoff`` or a ``soft_norm`` other than ``'gaussian'``
    would change the numbers, so they raise.
    """
    _check_kwargs(kwargs, ())
    if wattrs is not None:
        raise NotImplementedError("jzradius supports plain weights only")
    if sattrs is not None:
        raise NotImplementedError("jzradius does not implement selections")
    if spattrs is not None and getattr(spattrs, "nsplits", 0):
        raise NotImplementedError("jzradius does not implement jackknife splits")
    if soft_norm != "gaussian":
        raise NotImplementedError(
            "jzradius implements cucount's soft_norm='gaussian' quadrature "
            f"kernel only, got {soft_norm!r}"
        )
    if soft_pad not in (None, 0, 0.0):
        raise NotImplementedError(
            "jzradius has no buffer bins; only soft_pad=0 (the estimator that "
            "matches cucount with soft_pad=0) is supported"
        )
    if not np.isclose(float(soft_cutoff), 1e-13, rtol=0.0, atol=0.0):
        raise NotImplementedError(
            "jzradius's tap window is fixed at soft_cutoff=1e-13"
        )
    if soft_mu_sigma is not None or soft_mu_bins or soft_mu_edges is not None:
        raise NotImplementedError("jzradius has no mu/pole axis")
    if backend not in (None, "cuda", "gpu", "cpu"):
        raise NotImplementedError(f"unknown backend {backend!r}")
    particles = _prepare(particles)
    alpha = _resolve_soft_alpha(battrs, soft_sigma, soft_alpha)
    counts, norm_value, attrs = _counts_and_norm(
        particles, battrs, mattrs, mode="gaussian", soft_alpha=alpha, norm=norm
    )
    attrs = dict(attrs, soft_alpha=alpha, soft_sigma=(
        None if soft_sigma is None else np.asarray(soft_sigma).tolist()
    ), soft_norm="gaussian")
    return {"weight": _to_count2(
        counts=counts, norm=norm_value, battrs=battrs, attrs=attrs
    )}
