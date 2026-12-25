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
The separation axis, the multipole axis and (hard) angular axis are served:
``BinAttrs(s=edges)`` returns ``Count2`` and ``BinAttrs(s=edges,
pole=(ells, los))`` returns ``Count2Poles``, for both hard counts and the soft
Gaussian estimator; ``BinAttrs(theta=edges)`` returns a hard ``Count2`` with
``coords=['theta']`` for unit-vector sky positions.  ``mu`` as a *binning* axis,
``(rp, pi)``, soft angular binning, soft jackknife splits, spin/bitwise
weights, selections and ``count3`` are not implemented and raise
``NotImplementedError`` rather than being silently ignored; the design is in
``PLAN_MULTIPOLES.md``.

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

import jax
import jax.numpy as jnp

from .config import validate_ells, validate_los
from .errors import RadiusConfigError
from .histogram import radius_softmax_histogram


def _sky_to_cartesian(ra, dec, dist=None):
    """RA, Dec (degrees) and distance -> Cartesian columns (cucount)."""
    ra = jnp.asarray(ra)
    dec = jnp.asarray(dec)
    conv = np.pi / 180.0
    if dist is None:
        dist = jnp.ones_like(ra)
    dist = jnp.asarray(dist)
    cos_dec = jnp.cos(dec * conv)
    return (
        dist * cos_dec * jnp.cos(ra * conv),
        dist * cos_dec * jnp.sin(ra * conv),
        dist * jnp.sin(dec * conv),
    )


def _format_positions(positions, positions_type="pos"):
    """Convert ``positions`` to an ``(N, 3)`` Cartesian array.

    ``positions_type`` follows cucount's :func:`cucount.numpy._format_positions`:
    ``'pos'``/``'xyz'`` are Cartesian; ``'rdd'`` is ``(RA, Dec, distance)``
    (RA/Dec in degrees) and ``'rd'`` is ``(RA, Dec)`` on the unit sphere.
    """
    if positions_type in ("pos", "xyz"):
        pos = jnp.asarray(positions)
        # cucount's 'xyz' is a sequence of three coordinate columns (each of
        # length N), passed to column_stack unconditionally.
        return jnp.column_stack(pos) if positions_type == "xyz" else pos
    if positions_type in ("rdd", "rd"):
        try:
            if positions_type == "rdd":
                ra, dec, dist = positions
            else:
                ra, dec = positions
                dist = None
        except (TypeError, ValueError) as exc:
            shape = "3" if positions_type == "rdd" else "2"
            raise RadiusConfigError(
                f"positions_type={positions_type!r} expects {shape} columns "
                "(RA, Dec[, distance])"
            ) from exc
        return jnp.column_stack(_sky_to_cartesian(ra, dec, dist))
    raise RadiusConfigError(
        f"unknown positions_type {positions_type!r}; expected 'pos', 'xyz', "
        "'rdd' or 'rd'"
    )


class Particles:
    """Positions and optional weights, with cucount's constructor shape.

    ``positions_type`` is one of ``'pos'`` (Cartesian, the default), ``'xyz'``,
    ``'rdd'`` (RA, Dec in degrees, distance; shape ``(3, N)`` or three arrays)
    or ``'rd'`` (RA, Dec on the unit sphere); sky positions are converted to
    Cartesian columns.  ``splits`` holds optional integer jackknife split
    labels of shape ``(N,)``.  ``spin_values``, ``index_value`` and
    ``exchange``/``sharding_mesh`` still raise: jzradius counts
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
        if index_value is not None or exchange or sharding_mesh is not None:
            raise NotImplementedError(
                "jzradius does not support index_value/exchange/sharding_mesh"
            )
        pos = _format_positions(positions, positions_type)
        if pos.ndim != 2 or pos.shape[1] != 3:
            raise RadiusConfigError(f"positions must be (N, 3), got {pos.shape}")
        if weights is not None:
            weights = jnp.asarray(weights)
            if weights.shape != (pos.shape[0],):
                raise RadiusConfigError(
                    f"weights must have shape ({pos.shape[0]},), "
                    f"got {weights.shape}"
                )
        if splits is not None:
            splits = jnp.asarray(splits)
            if splits.shape != (pos.shape[0],):
                raise RadiusConfigError(
                    f"splits must have shape ({pos.shape[0]},), "
                    f"got {splits.shape}"
                )
            if not jnp.issubdtype(splits.dtype, jnp.integer):
                raise RadiusConfigError(
                    f"splits must be an integer array, got {splits.dtype}"
                )
            splits = splits.astype(jnp.int32)
        self.positions = pos
        self.weights = weights
        self.splits = splits

    def __len__(self):
        return int(self.positions.shape[0])

    def __repr__(self):
        return (
            f"Particles(n={len(self)}, weights={self.weights is not None}, "
            f"splits={self.splits is not None})"
        )


class SplitAttrs:
    """Split attributes, mirroring cucount's ``SplitAttrs``.

    Only no-splits (``SplitAttrs()``; ``mode=None``/``nsplits=0``) and
    jackknife (``SplitAttrs(mode='jackknife', nsplits=N)``, ``N >= 1``) are
    supported.
    """

    def __init__(self, mode=None, nsplits=0, **kwargs):
        if kwargs:
            raise NotImplementedError(
                f"unsupported SplitAttrs arguments: {sorted(kwargs)}"
            )
        n = int(nsplits)
        if mode in (None, "none") and n == 0:
            self.mode = None
            self.nsplits = 0
            return
        if mode != "jackknife":
            raise NotImplementedError(
                f"jzradius supports SplitAttrs(mode='jackknife') only, "
                f"got mode={mode!r}"
            )
        if n < 1:
            raise RadiusConfigError(
                f"SplitAttrs nsplits must be >= 1 for mode='jackknife', got {n}"
            )
        self.mode = "jackknife"
        self.nsplits = n


class BinAttrs:
    """Binning attributes: separation, angular bins, projections, poles.

    Exactly one axis family is required: ``s=edges`` (separation),
    ``theta=edges`` (degrees, unit-vector sky positions) or
    ``rp=(edges, los), pi=(edges, los)`` (Cartesian projections).  The ``los``
    of the two projection axes must agree.
    ``BinAttrs(s=edges, mu=(mu_edges, los))`` adds cucount's signed ``mu``
    second axis (edges in ``[-1, 1]``; hard counts only), returning a ``Count2``
    with ``coords=['s', 'mu']``.
    ``BinAttrs(s=edges, pole=(ells, los))`` adds cucount's pole axis: ``ells``
    must be strictly increasing orders in ``[0, 8]`` and ``los`` one of
    ``'x'``, ``'y'``, ``'z'``, ``'midpoint'``, ``'firstpoint'``, ``'endpoint'``.
    A pole axis can be combined with ``mu`` (``(s, mu, pole)``); it needs the
    separation axis.  ``BinAttrs(s=edges, k=values, pole=(ells, los))`` adds
    cucount's wavenumber second axis: ``k`` holds explicit, strictly increasing
    non-negative wavenumbers and requires a pole axis, with ``ells`` limited to
    cucount's supported even orders ``{0, 2, 4}``.  The ``tree`` output has
    shape ``(n_s, n_k, n_ells)`` (squeezed for one order).  ``k`` cannot be
    combined with ``mu``, ``theta`` or ``(rp, pi)``.  Edges must be finite and
    strictly increasing, as in cucount.
    """

    def __init__(self, s=None, mu=None, pole=None, theta=None, rp=None, pi=None,
                 k=None, **kwargs):
        if kwargs:
            raise NotImplementedError(
                f"unsupported BinAttrs arguments: {sorted(kwargs)}"
            )
        if mu is not None and s is None:
            raise RadiusConfigError(
                "mu is the second axis of the s binning: pass "
                "BinAttrs(s=edges, mu=(mu_edges, los))"
            )
        has_rp = rp is not None or pi is not None
        if k is not None and s is None:
            raise RadiusConfigError(
                "k is the second axis of the s binning: pass "
                "BinAttrs(s=edges, k=values, pole=(ells, los))"
            )
        if k is not None and (mu is not None or theta is not None or has_rp):
            raise RadiusConfigError(
                "k cannot be combined with mu, theta or (rp, pi)"
            )
        if k is not None and pole is None:
            raise RadiusConfigError(
                "k binning requires pole=(ells, los)"
            )
        if has_rp and (rp is None or pi is None):
            raise RadiusConfigError("rp and pi must be given together")
        if mu is not None and (theta is not None or has_rp):
            raise RadiusConfigError("mu cannot be combined with theta or (rp, pi)")
        n_axes = int(s is not None) + int(theta is not None) + int(has_rp)
        if n_axes != 1:
            raise RadiusConfigError(
                "BinAttrs requires exactly one of s=edges, theta=edges, or "
                "(rp=edges, pi=edges)"
            )
        self.s = None
        self.theta = None
        self.rp = None
        self.pi = None
        self.mu = None
        self.k = None
        self.los = None
        if s is not None:
            self.s = self._edges_array(s, "s")
            if mu is not None:
                mu_edges, mu_los = self._projection_axis(mu, "mu")
                if mu_edges[0] < -1.0 or mu_edges[-1] > 1.0:
                    raise RadiusConfigError("mu edges must lie in [-1, 1]")
                self.mu = mu_edges
                self.los = validate_los(mu_los)
            if k is not None:
                self.k = self._k_values_array(k)
        elif theta is not None:
            edges = self._edges_array(theta, "theta")
            if edges[0] < 0.0 or edges[-1] > 180.0:
                raise RadiusConfigError("theta edges must lie in [0, 180] degrees")
            if pole is not None:
                raise NotImplementedError(
                    "a pole axis needs the separation axis; theta is isotropic"
                )
            self.theta = edges
        else:
            rp_edges, rp_los = self._projection_axis(rp, "rp")
            pi_edges, pi_los = self._projection_axis(pi, "pi")
            if rp_edges[0] < 0.0:
                raise RadiusConfigError("rp edges must be non-negative")
            los = validate_los(rp_los)
            if validate_los(pi_los) != los:
                raise RadiusConfigError("rp and pi must share one line of sight")
            if pole is not None:
                raise NotImplementedError(
                    "a pole axis needs the separation axis; rp/pi is isotropic"
                )
            self.rp = rp_edges
            self.pi = pi_edges
            self.los = los
        self.pole = None
        if pole is not None:
            try:
                ells, los = pole
            except (TypeError, ValueError) as exc:
                raise RadiusConfigError(
                    f"pole must be (ells, los), got {pole!r}"
                ) from exc
            pole_ells = validate_ells(ells)
            pole_los = validate_los(los)
            if self.mu is not None and pole_los != self.los:
                raise RadiusConfigError(
                    "mu and pole must share one line of sight, got "
                    f"{self.los!r} and {pole_los!r}"
                )
            if self.k is not None:
                unsupported = [int(e) for e in pole_ells if int(e) not in (0, 2, 4)]
                if unsupported:
                    raise NotImplementedError(
                        "k binning supports cucount's even pole orders "
                        f"0, 2 and 4 only; got {unsupported}"
                    )
            self.pole = (pole_ells, pole_los)

    @staticmethod
    def _edges_array(value, name):
        edges = np.asarray(value, dtype=np.float64)
        if edges.ndim != 1 or edges.size < 2:
            raise RadiusConfigError(
                f"{name} must be a 1-D array of at least 2 edges"
            )
        if not np.all(np.isfinite(edges)) or np.any(np.diff(edges) <= 0):
            raise RadiusConfigError(
                f"{name} edges must be finite and strictly increasing"
            )
        return edges

    @staticmethod
    def _k_values_array(value):
        k_arr = np.asarray(value, dtype=np.float64)
        if k_arr.ndim != 1 or k_arr.size < 1:
            raise RadiusConfigError(
                "k must be a 1-D array of explicit wavenumber values"
            )
        if not np.all(np.isfinite(k_arr)) or np.any(np.diff(k_arr) <= 0):
            raise RadiusConfigError(
                "k values must be finite and strictly increasing"
            )
        if k_arr[0] < 0.0:
            raise RadiusConfigError("k values must be non-negative")
        return k_arr

    @classmethod
    def _projection_axis(cls, value, name):
        try:
            edges, los = value
        except (TypeError, ValueError) as exc:
            raise RadiusConfigError(
                f"{name} must be (edges, los), got {value!r}"
            ) from exc
        return cls._edges_array(edges, name), los

    @property
    def axis(self) -> str:
        if self.s is not None:
            if self.k is not None:
                return "s_k"
            return "s_mu" if self.mu is not None else "s"
        return "theta" if self.theta is not None else "rp_pi"

    @property
    def _edges(self):
        if self.axis == "rp_pi":
            return (self.rp, self.pi)
        if self.axis == "s_mu":
            return (self.s, self.mu)
        if self.axis == "s_k":
            return self.s
        return self.s if self.s is not None else self.theta

    def _two_axis(self):
        if self.axis == "rp_pi":
            return ("rp", self.rp, "pi", self.pi)
        if self.axis == "s_mu":
            return ("s", self.s, "mu", self.mu)
        return None

    def edges(self, name=None):
        if self.axis == "s_k":
            pairs = {
                "s": np.stack([self.s[:-1], self.s[1:]], axis=-1),
                "k": self.k,
            }
            if name is None:
                return pairs
            if name not in pairs:
                raise KeyError(name)
            return pairs[name]
        two = self._two_axis()
        if two is not None:
            n1, e1, n2, e2 = two
            pairs = {
                n1: np.stack([e1[:-1], e1[1:]], axis=-1),
                n2: np.stack([e2[:-1], e2[1:]], axis=-1),
            }
            if name is None:
                return pairs
            if name not in pairs:
                raise KeyError(name)
            return pairs[name]
        if name is None:
            name = self.axis
        if name != self.axis:
            raise KeyError(name)
        edges = self._edges
        return np.stack([edges[:-1], edges[1:]], axis=-1)

    def coords(self, names=None):
        if self.axis == "s_k":
            centres = {
                "s": 0.5 * (self.s[:-1] + self.s[1:]),
                "k": self.k,
            }
            if names is None:
                return centres
            return [centres[name] for name in names]
        two = self._two_axis()
        if two is not None:
            n1, e1, n2, e2 = two
            centres = {
                n1: 0.5 * (e1[:-1] + e1[1:]),
                n2: 0.5 * (e2[:-1] + e2[1:]),
            }
            if names is None:
                return centres
            return [centres[name] for name in names]
        edges = self._edges
        centres = 0.5 * (edges[:-1] + edges[1:])
        if names is None:
            return {self.axis: centres}
        return [centres if name == self.axis else self._missing(name)
                for name in names]

    @staticmethod
    def _missing(name):
        raise KeyError(name)

    @property
    def n_bins(self) -> int:
        edges = self._edges
        return int((edges[0] if isinstance(edges, tuple) else edges).size - 1)

    @property
    def n_bins2(self) -> int:
        """Second-axis bins for ``rp_pi``/``s_mu``/``s_k`` (0 for 1-D axes)."""
        if self.axis == "rp_pi":
            return int(self.pi.size - 1)
        if self.axis == "s_mu":
            return int(self.mu.size - 1)
        if self.axis == "s_k":
            return int(self.k.size)
        return 0


class SelectionAttrs:
    """Pair selection, mirroring cucount's ``SelectionAttrs``.

    Supported cuts (inclusive, both optional and combined with AND):

    * ``theta=(min, max)`` -- opening angle between the two *stored* unit
      direction vectors (degrees; bounds in ``[0, 180]``).
    * ``s=(min, max)`` -- wrapped pair separation.

    An empty ``SelectionAttrs()`` selects everything.  Any other variable name
    raises ``NotImplementedError`` rather than being ignored.
    """

    def __init__(self, theta=None, s=None, **kwargs):
        if kwargs:
            raise NotImplementedError(
                f"unsupported SelectionAttrs arguments: {sorted(kwargs)}; "
                "jzradius serves theta and s"
            )
        self.theta = None if theta is None else self._range(theta, "theta")
        self.s = None if s is None else self._range(s, "s")

    @staticmethod
    def _range(value, name):
        try:
            lo, hi = (float(v) for v in value)
        except (TypeError, ValueError) as exc:
            raise RadiusConfigError(
                f"SelectionAttrs.{name} must be (min, max), got {value!r}"
            ) from exc
        if not (np.isfinite(lo) and np.isfinite(hi) and 0.0 <= lo <= hi):
            raise RadiusConfigError(
                f"SelectionAttrs.{name} must satisfy 0 <= min <= max, got "
                f"{value!r}"
            )
        if name == "theta" and hi > 180.0:
            raise RadiusConfigError(
                f"SelectionAttrs.theta must lie in [0, 180] degrees, got {value!r}"
            )
        return (lo, hi)


def _selection_kwargs(sattrs):
    """Turn a SelectionAttrs into ``radius_softmax_histogram`` kwargs."""
    if sattrs is None:
        return {}
    if not isinstance(sattrs, SelectionAttrs):
        raise TypeError(
            "sattrs must be a jzradius.types.SelectionAttrs, got "
            f"{type(sattrs).__name__}"
        )
    kw = {}
    if sattrs.theta is not None:
        kw["selection_theta"] = sattrs.theta
    if sattrs.s is not None:
        kw["selection_s"] = sattrs.s
    return kw


class MeshAttrs:
    """Box geometry.  jzradius needs ``boxsize``; ``cellsize`` is ignored.

    Accepts cucount's shape ``MeshAttrs(*particles, boxsize=..., battrs=...)``
    as well as the shorter ``MeshAttrs(boxsize=...)``.  ``boxsize`` may be a
    scalar or a length-3 vector (rectangular periodic box);
    ``periodic=False`` disables the wrap and drops the ``r_max <= L/2`` rule.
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
        if boxsize is None:
            raise RadiusConfigError(
                "MeshAttrs requires boxsize; jzradius does not infer it"
            )
        box = np.asarray(boxsize, dtype=np.float64)
        if box.ndim == 0:
            side = float(box)
            if not np.isfinite(side) or side <= 0:
                raise RadiusConfigError(f"boxsize must be positive, got {boxsize}")
            stored = side
        elif box.shape == (3,):
            if not np.all(np.isfinite(box)) or np.any(box <= 0):
                raise RadiusConfigError(
                    f"boxsize sides must be finite and positive, got {tuple(box)}"
                )
            stored = tuple(float(v) for v in box)
        else:
            raise RadiusConfigError(
                f"boxsize must be a scalar or a 3-vector, got {boxsize!r}"
            )
        self.boxsize = stored if periodic else 0.0
        self.battrs = battrs
        self.periodic = bool(periodic)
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


def _to_count2(*, counts, norm, battrs, attrs, ells=None):
    """Wrap raw counts in ``lsstypes.Count2``/``Count2Poles`` as cucount does."""
    import lsstypes as types

    axis = getattr(battrs, "axis", "s")
    ells_t = None if ells is None else tuple(int(e) for e in ells)
    if ells_t is not None and len(ells_t) > 1:
        if counts.shape[-1] != len(ells_t):
            raise RadiusConfigError(
                f"pole axis has {len(ells_t)} orders but counts end in "
                f"{counts.shape[-1]}"
            )
        base_shape = counts.shape[:-1]
        poles_counts = [counts[..., ill] for ill in range(len(ells_t))]
    elif ells_t is not None:
        base_shape = counts.shape
        poles_counts = [counts]
    else:
        base_shape = counts.shape
        poles_counts = None
    norm = norm * jnp.ones(base_shape, dtype=jnp.asarray(counts).dtype)
    if axis == "rp_pi":
        rp_c = 0.5 * (battrs.rp[:-1] + battrs.rp[1:])
        pi_c = 0.5 * (battrs.pi[:-1] + battrs.pi[1:])
        return types.Count2(
            counts=counts,
            norm=norm,
            rp=rp_c,
            pi=pi_c,
            rp_edges=np.stack([battrs.rp[:-1], battrs.rp[1:]], axis=-1),
            pi_edges=np.stack([battrs.pi[:-1], battrs.pi[1:]], axis=-1),
            coords=["rp", "pi"],
            attrs=attrs,
        )
    if axis == "s_mu":
        s_c = 0.5 * (battrs.s[:-1] + battrs.s[1:])
        mu_c = 0.5 * (battrs.mu[:-1] + battrs.mu[1:])
        kw = dict(
            s=s_c,
            mu=mu_c,
            s_edges=np.stack([battrs.s[:-1], battrs.s[1:]], axis=-1),
            mu_edges=np.stack([battrs.mu[:-1], battrs.mu[1:]], axis=-1),
            coords=["s", "mu"],
            attrs=attrs,
        )
        if ells_t is None:
            return types.Count2(counts=counts, norm=norm, **kw)
        poles = [
            types.Count2Pole(
                counts=poles_counts[ill],
                norm=norm,
                ell=ell,
                **kw,
            )
            for ill, ell in enumerate(ells_t)
        ]
        return types.Count2Poles(poles)
    if axis == "s_k":
        s_c = 0.5 * (battrs.s[:-1] + battrs.s[1:])
        kw = dict(
            s=s_c,
            k=battrs.k,
            s_edges=np.stack([battrs.s[:-1], battrs.s[1:]], axis=-1),
            coords=["s", "k"],
            attrs=attrs,
        )
        if ells_t is None:
            return types.Count2(counts=counts, norm=norm, **kw)
        poles = [
            types.Count2Pole(
                counts=poles_counts[ill],
                norm=norm,
                ell=ell,
                **kw,
            )
            for ill, ell in enumerate(ells_t)
        ]
        return types.Count2Poles(poles)
    edges = battrs._edges
    centres = 0.5 * (edges[:-1] + edges[1:])
    edge_pairs = np.stack([edges[:-1], edges[1:]], axis=-1)
    if axis == "theta":
        kw = dict(theta=centres, theta_edges=edge_pairs, coords=["theta"],
                  attrs=attrs)
    else:
        kw = dict(s=centres, s_edges=edge_pairs, coords=["s"], attrs=attrs)
    if ells_t is not None:
        poles = [
            types.Count2Pole(
                counts=poles_counts[ill],
                norm=norm,
                ell=int(ell),
                **kw,
            )
            for ill, ell in enumerate(ells_t)
        ]
        return types.Count2Poles(poles)
    return types.Count2(counts=counts, norm=norm, **kw)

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


def _pole_of(battrs):
    pole = getattr(battrs, "pole", None) if battrs is not None else None
    if pole is None:
        return None, "z"
    return pole


def _counts_and_norm(particles, battrs, mattrs, mode, soft_alpha, norm,
                     ells=None, los="z", soft_pad=0.0, selection=None,
                     n_splits=0, splits_query=None, splits_source=None):
    if battrs is None:
        raise RadiusConfigError("battrs is required")
    theta_axis = getattr(battrs, "theta", None) is not None
    axis = getattr(battrs, "axis", "s")
    rp_pi_axis = axis == "rp_pi"
    s_mu_axis = axis == "s_mu"
    s_k_axis = axis == "s_k"
    if not theta_axis and not rp_pi_axis and mattrs is None:
        raise RadiusConfigError("mattrs is required (with boxsize)")
    if len(particles) == 1:
        q = s = particles[0].positions
        wq = ws = _weights_of(particles[0])
        self_query = True
    else:
        q, s = particles[0].positions, particles[1].positions
        wq, ws = _weights_of(particles[0]), _weights_of(particles[1])
        self_query = False

    if theta_axis:
        edges = battrs.theta
        edges2 = None
        boxsize = None
        periodic = False
        r_max = float(2.0 * np.sin(0.5 * np.radians(edges[-1])))
        binning = "theta"
        soft_pad = 0.0
        soft_axes = "both"
    elif s_mu_axis:
        edges = battrs.s
        edges2 = battrs.mu
        boxsize = None if mattrs is None else mattrs.boxsize
        periodic = False if mattrs is None else mattrs.periodic
        r_max = float(edges[-1])
        binning = "s_mu"
        los = battrs.los
        soft_pad = 0.0
        soft_axes = "both"
    elif s_k_axis:
        edges = battrs.s
        edges2 = battrs.k
        boxsize = None if mattrs is None else mattrs.boxsize
        periodic = False if mattrs is None else mattrs.periodic
        r_max = float(edges[-1])
        binning = "s_k"
        los = battrs.pole[1] if battrs.pole is not None else los
        soft_pad = 0.0
        soft_axes = "both"
    elif rp_pi_axis:
        edges = battrs.rp
        edges2 = battrs.pi
        boxsize = None if mattrs is None else mattrs.boxsize
        periodic = False if mattrs is None else mattrs.periodic
        r_max = float(np.hypot(edges[-1], max(abs(edges2[0]), abs(edges2[-1]))))
        binning = "rp_pi"
        los = battrs.los
        soft_pad = 0.0
        # The projected soft kernel is separable; cucount softens both axes.
        soft_axes = "both"
    else:
        edges = battrs.s
        edges2 = None
        boxsize = mattrs.boxsize
        periodic = mattrs.periodic
        r_max = float(edges[-1])
        binning = "s"
        soft_axes = "both"
    raw = radius_softmax_histogram(
        q,
        s if not self_query else None,
        bin_edges=edges,
        bin_edges2=edges2,
        mode=mode,
        soft_alpha=soft_alpha,
        boxsize=boxsize,
        periodic=periodic,
        r_max=r_max,
        weights_query=wq,
        weights_source=ws,
        self_query=self_query,
        pair_convention="unique",
        ells=ells,
        los=los,
        soft_pad=soft_pad,
        binning=binning,
        soft_axes=soft_axes,
        n_splits=n_splits,
        splits_query=splits_query,
        splits_source=splits_source,
        **(selection or {}),
    )
    # cucount reports an autocorrelation as ordered pairs (2x the unique
    # enumeration) and a cross count as each (query, source) pair once, which
    # is already what jzradius's "unique" cross enumeration does.  Raw
    # jackknife blocks already carry the ordered autocorrelation contributions
    # (both orientations per unordered pair), so they are not doubled.
    counts = 2.0 * raw if (self_query and n_splits == 0) else raw
    norm_value, wsum = compute_norm2(*particles, return_sum_weights=True)
    if norm is not None:
        norm_value = jnp.asarray(norm)
    return counts, norm_value, {"wsum": wsum}


def _split_sums(particle, nsplits):
    """Per-split weight, squared-weight and total sums for one Particles."""
    w = _weights_of(particle)
    labels = jnp.asarray(particle.splits, dtype=jnp.int32)
    zero = jnp.zeros((), dtype=w.dtype)
    sums, w2s = [], []
    for s in range(nsplits):
        mask = labels == s
        ws = jnp.where(mask, w, zero)
        sums.append(jnp.sum(ws))
        w2s.append(jnp.sum(ws * ws))
    return sums, w2s, jnp.sum(w)


def _to_jackknife(*, particles, counts, battrs, attrs, ells, norm, nsplits):
    """Wrap raw ``3*nsplits`` blocks as ``lsstypes.Count2Jackknife``."""
    import lsstypes as types

    def wrap(idx, norm_val, wsum):
        if norm is not None:
            norm_val = jnp.asarray(norm)
        b_attrs = dict(attrs, wsum=wsum)
        return _to_count2(
            counts=counts[idx], norm=norm_val, battrs=battrs, attrs=b_attrs,
            ells=ells,
        )

    ii_counts, ij_counts, ji_counts = {}, {}, {}
    if len(particles) == 1:
        p = particles[0]
        sums, w2s, total = _split_sums(p, nsplits)
        for s in range(nsplits):
            w_s, w_not = sums[s], total - sums[s]
            ii_counts[s] = wrap(s, w_s * w_s - w2s[s], [w_s, w_s])
            ij_counts[s] = wrap(nsplits + s, w_s * w_not, [w_s, w_not])
            ji_counts[s] = wrap(2 * nsplits + s, w_not * w_s, [w_not, w_s])
    else:
        q_sums, _, q_total = _split_sums(particles[0], nsplits)
        s_sums, _, s_total = _split_sums(particles[1], nsplits)
        for s in range(nsplits):
            wq_s, ws_s = q_sums[s], s_sums[s]
            wq_not, ws_not = q_total - wq_s, s_total - ws_s
            ii_counts[s] = wrap(s, wq_s * ws_s, [wq_s, ws_s])
            ij_counts[s] = wrap(nsplits + s, wq_s * ws_not, [wq_s, ws_not])
            ji_counts[s] = wrap(2 * nsplits + s, wq_not * ws_s, [wq_not, ws_s])
    return types.Count2Jackknife(ii_counts, ij_counts, ji_counts)


def count2(*particles, battrs=None, mattrs=None, wattrs=None, sattrs=None,
           spattrs=None, norm=None, backend=None, **kwargs):
    """Hard-binned pair counts in ``lsstypes.Count2`` form.

    Mirrors :func:`cucount.types.count2`.  With ``BinAttrs(s=edges, pole=...)``
    the result is a ``Count2Poles`` whose poles are the hard multipoles
    ``(2l+1) P_l(mu)`` of cucount; without a pole axis it is a ``Count2``.
    ``BinAttrs(theta=edges)`` instead bins the angular separation between
    unit-vector sky positions (degrees, hard only) and returns a ``Count2``
    with ``coords=['theta']``; ``mattrs`` is then optional and ignored.
    ``BinAttrs(s=edges, mu=(mu_edges, los))`` adds a signed ``mu`` second axis
    and returns a ``Count2`` with ``coords=['s', 'mu']`` (hard only).
    ``sattrs=SelectionAttrs(theta=(min, max), s=(min, max))`` selects pairs
    before binning (both modes).
    ``BinAttrs(rp=(edges, los), pi=(edges, los))`` bins the Cartesian
    projections with signed ``pi`` and returns a ``Count2`` with
    ``coords=['rp', 'pi']``; ``mattrs`` may be omitted for a non-periodic box.
    ``wattrs``/``backend`` are accepted for signature compatibility;
    non-default values raise ``NotImplementedError``.  With
    ``spattrs=SplitAttrs(mode='jackknife', nsplits=N)`` and integer split
    labels on every ``Particles``, returns a ``lsstypes.Count2Jackknife``
    with raw blocks ``ii/isplit``, ``ij/isplit`` and ``ji/isplit`` matching
    cucount's jackknife convention (auto blocks include both orientations of
    each unordered pair; ``ij`` counts query in split ``s`` against source
    outside it, ``ji`` the reverse).
    """
    _check_kwargs(kwargs, ())
    if wattrs is not None:
        raise NotImplementedError("jzradius supports plain weights only")
    selection = _selection_kwargs(sattrs)
    nsplits = 0
    if spattrs is not None:
        nsplits = int(getattr(spattrs, "nsplits", 0))
        if nsplits > 0 and getattr(spattrs, "mode", "jackknife") not in (
            "jackknife", None
        ):
            raise NotImplementedError(
                f"jzradius supports jackknife splits only, got {spattrs.mode!r}"
            )
    if backend not in (None, "cuda", "gpu", "cpu"):
        raise NotImplementedError(f"unknown backend {backend!r}")
    particles = _prepare(particles)
    has_splits = [p.splits is not None for p in particles]
    if nsplits > 0:
        if not all(has_splits):
            raise RadiusConfigError(
                "spattrs requests jackknife splits but Particles has no splits"
            )
        splits_q = particles[0].splits
        splits_s = particles[0].splits if len(particles) == 1 else particles[1].splits
        for name, labels in (("query", splits_q), ("source", splits_s)):
            if not isinstance(labels, jax.core.Tracer):
                np_labels = np.asarray(labels)
                if np.any(np_labels < 0) or np.any(np_labels >= nsplits):
                    raise RadiusConfigError(
                        f"{name} split labels must lie in [0, {nsplits})"
                    )
    else:
        if any(has_splits):
            raise RadiusConfigError(
                "Particles carries split labels but spattrs requests no splits"
            )
        splits_q = splits_s = None
    ells, los = _pole_of(battrs)
    counts, norm_value, attrs = _counts_and_norm(
        particles, battrs, mattrs, mode="hard", soft_alpha=0.5, norm=norm,
        ells=ells, los=los, selection=selection, n_splits=nsplits,
        splits_query=splits_q, splits_source=splits_s,
    )
    if ells is not None:
        attrs = dict(attrs, ells=list(ells), los=los)
    if nsplits > 0:
        return {"weight": _to_jackknife(
            particles=particles, counts=counts, battrs=battrs, attrs=attrs,
            ells=ells, norm=norm, nsplits=nsplits,
        )}
    return {"weight": _to_count2(
        counts=counts, norm=norm_value, battrs=battrs, attrs=attrs, ells=ells
    )}


def _resolve_soft_alpha(battrs, soft_sigma, soft_alpha):
    if soft_alpha is not None:
        if soft_sigma is not None:
            raise ValueError("pass soft_alpha or soft_sigma, not both")
        return float(soft_alpha)
    edges = battrs.s
    if edges is None:
        edges = getattr(battrs, "theta", None)
    if edges is None:
        rp = getattr(battrs, "rp", None)
        edges = None if rp is None else rp[0]
    if edges is None:
        raise RadiusConfigError(
            "soft_sigma needs an axis with bin edges (s, theta or rp)"
        )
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

    Drop-in for :func:`cucount.types.count2_soft` on the s axis, with or
    without a pole axis.  The estimator is cucount's ``soft_norm='gaussian'``
    quadrature kernel: ``W_b(r) = A_b exp(-(r-c_b)^2 /
    (2 sigma_b^2))`` with ``sigma_b = soft_alpha * ds_b``.  ``soft_sigma=None``
    means half a bin, matching cucount; a scalar or per-bin array with a
    constant ``sigma_b / ds_b`` is translated to ``soft_alpha``.  With
    ``BinAttrs(s=edges, pole=(ells, los))`` the separation window is multiplied
    by the renormalised mu-quadrature profile ``M_l(mu)`` (``M_0 == 1``) and a
    ``Count2Poles`` is returned.

    ``soft_pad=None`` is cucount's default ``2.0`` kernel widths of buffer bins:
    the outermost bins receive the tails of pairs just outside the requested
    range, and the buffer bins are discarded.  ``soft_pad=0`` reproduces the
    bare-range estimator (and every pre-M5 comparison).

    ``soft_cutoff``/``soft_taps``/``soft_accum`` are speed/precision knobs of
    cucount's kernel; jzradius's kernel has its own (already validated) taps.
    A non-default ``soft_cutoff``, a non-default mu quadrature, or a
    ``soft_norm`` other than ``'gaussian'`` would change the numbers, so they
    raise.
    """
    _check_kwargs(kwargs, ())
    if wattrs is not None:
        raise NotImplementedError("jzradius supports plain weights only")
    selection = _selection_kwargs(sattrs)
    if spattrs is not None and getattr(spattrs, "nsplits", 0):
        raise NotImplementedError("jzradius does not implement jackknife splits")
    if soft_norm != "gaussian":
        raise NotImplementedError(
            "jzradius implements cucount's soft_norm='gaussian' quadrature "
            f"kernel only, got {soft_norm!r}"
        )
    if soft_pad is None:
        pad = 2.0  # cucount's SOFT_PAD_DEFAULT
    else:
        pad = float(soft_pad)
        if not np.isfinite(pad) or pad < 0.0:
            raise ValueError(f"soft_pad must be finite and >= 0, got {soft_pad!r}")
    if not np.isclose(float(soft_cutoff), 1e-13, rtol=0.0, atol=0.0):
        raise NotImplementedError(
            "jzradius's tap window is fixed at soft_cutoff=1e-13"
        )
    if soft_mu_edges is not None or soft_mu_sigma is not None or soft_mu_bins not in (0, 40):
        raise NotImplementedError(
            "jzradius's multipole quadrature is fixed at cucount's defaults: "
            "40 mu cells over [-1, 1] with sigma_mu = half a cell"
        )
    if backend not in (None, "cuda", "gpu", "cpu"):
        raise NotImplementedError(f"unknown backend {backend!r}")
    particles = _prepare(particles)
    if any(p.splits is not None for p in particles):
        raise NotImplementedError(
            "jackknife splits are not supported by the soft kernel"
        )
    ells, los = _pole_of(battrs)
    alpha = _resolve_soft_alpha(battrs, soft_sigma, soft_alpha)
    counts, norm_value, attrs = _counts_and_norm(
        particles, battrs, mattrs, mode="gaussian", soft_alpha=alpha, norm=norm,
        ells=ells, los=los, soft_pad=pad, selection=selection,
    )
    attrs = dict(attrs, soft_alpha=alpha, soft_sigma=(
        None if soft_sigma is None else np.asarray(soft_sigma).tolist()
    ), soft_norm="gaussian", soft_pad=pad)
    if ells is not None:
        attrs = dict(attrs, ells=list(ells), los=los)
    return {"weight": _to_count2(
        counts=counts, norm=norm_value, battrs=battrs, attrs=attrs, ells=ells
    )}
