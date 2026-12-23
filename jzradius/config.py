"""Configuration objects and validation for :mod:`jzradius`."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .errors import RadiusConfigError

_MODES = ("softmax", "gaussian", "hard")
_PAIR_CONVENTIONS = ("unique", "directed_half")
_DTYPES = ("float32", "float64")
LOS_NAMES = ("x", "y", "z", "midpoint", "firstpoint", "endpoint")
#: cucount's LOS_TYPE values, so kernel and oracle speak the same code.
LOS_CODES = {"x": 4, "y": 5, "z": 6, "midpoint": 3, "firstpoint": 1, "endpoint": 2}
LOS_BY_CODE = {v: k for k, v in LOS_CODES.items()}
#: Highest multipole order supported by the Legendre kernel (cucount's ELLMAX).
MAX_ELL = 8


@dataclass(frozen=True)
class RadiusHistogramConfig:
    """Static configuration for a radius histogram call.

    Fields match PLAN.md section 7.1.  ``temperature``, ``boxsize`` and
    ``r_max`` are kept here for convenience, but the public function also
    accepts them as dynamic arguments.
    """

    boxsize: float | tuple[float, float, float] | None
    r_max: float | None = None
    temperature: float = 0.05
    soft_alpha: float = 0.5
    mode: str = "softmax"
    self_query: bool = False
    pair_convention: str = "unique"
    leaf_size: int = 32
    dtype: str = "float64"
    deterministic: bool = False
    block_size: int = 256
    max_work_items: int = 1 << 22
    max_queue_growth_factor: int = 4
    periodic: bool = True
    ells: tuple[int, ...] = ()
    los: str = "z"

    def __post_init__(self) -> None:
        validate_config(self)


def normalize_boxsize_lengths(
    boxsize: float | tuple[float, float, float] | None, periodic: bool = True
) -> np.ndarray:
    """Return the three box sides as a ``(3,)`` float64 array.

    A scalar is expanded to a cube.  ``periodic=False`` disables the wrap and
    yields three zeros, which the kernels already read as "no minimum image".
    This is the geometry primitive used by the rectangular-box kernels; the
    legacy :func:`normalize_boxsize` keeps returning a scalar for callers that
    still assume a cubic box.
    """
    if boxsize is None:
        if periodic:
            raise RadiusConfigError("boxsize is required when periodic=True")
        return np.zeros(3, dtype=np.float64)
    arr = np.asarray(boxsize, dtype=np.float64)
    if arr.ndim == 0:
        sides = np.full(3, float(arr), dtype=np.float64)
    elif arr.shape == (3,):
        sides = arr.copy()
    else:
        raise RadiusConfigError(
            f"boxsize must be a scalar or a length-3 sequence, got shape {arr.shape}"
        )
    if not periodic:
        return np.zeros(3, dtype=np.float64)
    for axis, side in enumerate(sides):
        _require_positive_finite(f"boxsize[{axis}]", side)
    return sides


def normalize_boxsize(
    boxsize: float | tuple[float, float, float] | None, periodic: bool = True
) -> float:
    """Return the scalar box side for legacy scalar-box callers.

    A 3-vector is accepted only when all three sides are equal; rectangular
    boxes use :func:`normalize_boxsize_lengths`.  ``periodic=False`` disables
    the wrap and yields ``0.0``.
    """
    sides = normalize_boxsize_lengths(boxsize, periodic)
    if not periodic:
        return 0.0
    if not (sides[0] == sides[1] == sides[2]):
        raise RadiusConfigError(
            "normalize_boxsize does not support anisotropic boxsize; it "
            "requires a cubic box.  Use normalize_boxsize_lengths for "
            "rectangular boxes; "
            f"got {tuple(sides.tolist())}"
        )
    return float(sides[0])


def validate_ells(ells) -> tuple[int, ...]:
    """Validate and return strictly increasing multipole orders ``0 <= l <= 8``."""
    if ells is None:
        return ()
    try:
        values = tuple(int(l) for l in np.atleast_1d(ells))
    except (TypeError, ValueError) as exc:
        raise RadiusConfigError(f"ells must be a sequence of integers, got {ells!r}") from exc
    if not values:
        raise RadiusConfigError("ells must contain at least one multipole order")
    for l in values:
        if l < 0 or l > MAX_ELL:
            raise RadiusConfigError(f"ells entries must be in [0, {MAX_ELL}], got {l}")
    if any(b <= a for a, b in zip(values, values[1:])):
        raise RadiusConfigError(f"ells must be strictly increasing, got {values}")
    return values


def validate_los(los: str) -> str:
    if los not in LOS_CODES:
        raise RadiusConfigError(f"los must be one of {LOS_NAMES}, got {los!r}")
    return los


def validate_config(cfg: RadiusHistogramConfig) -> None:
    """Raise :class:`RadiusConfigError` on an invalid configuration."""
    sides = normalize_boxsize_lengths(cfg.boxsize, cfg.periodic)
    if cfg.mode not in _MODES:
        raise RadiusConfigError(f"mode must be one of {_MODES}, got {cfg.mode!r}")
    if cfg.pair_convention not in _PAIR_CONVENTIONS:
        raise RadiusConfigError(
            f"pair_convention must be one of {_PAIR_CONVENTIONS}, "
            f"got {cfg.pair_convention!r}"
        )
    if cfg.dtype not in _DTYPES:
        raise RadiusConfigError(f"dtype must be one of {_DTYPES}, got {cfg.dtype!r}")
    if cfg.leaf_size < 1:
        raise RadiusConfigError(f"leaf_size must be >= 1, got {cfg.leaf_size}")
    if cfg.block_size < 1:
        raise RadiusConfigError(f"block_size must be >= 1, got {cfg.block_size}")
    if cfg.max_work_items < 1:
        raise RadiusConfigError("max_work_items must be >= 1")
    if cfg.max_queue_growth_factor < 1:
        raise RadiusConfigError("max_queue_growth_factor must be >= 1")
    validate_temperature(cfg.temperature)
    validate_soft_alpha(cfg.soft_alpha)
    validate_ells(cfg.ells)
    validate_los(cfg.los)
    if cfg.r_max is not None:
        validate_r_max(cfg.r_max, sides, cfg.periodic)


def validate_soft_alpha(soft_alpha: float) -> None:
    """Gaussian mode's width fraction ``sigma_b / ds_b`` (pyfcfc default 0.5)."""
    _require_positive_finite("soft_alpha", soft_alpha)


def validate_temperature(temperature: float) -> None:
    _require_positive_finite("temperature", temperature)
    # PLAN.md 6.2: reject temperatures that make alpha = 1/T^2 overflow.
    if temperature < 1e-6:
        raise RadiusConfigError(
            f"temperature must be >= 1e-6 for numerical safety, got {temperature}"
        )


def validate_r_max(
    r_max: float,
    boxsize: float | tuple[float, float, float] | np.ndarray,
    periodic: bool = True,
) -> None:
    """Require a positive finite ``r_max``.

    Periodic boxes do not impose an upper bound: cucount always uses the
    minimum-image separation per ordered pair and never enumerates extra
    lattice images, so ``r_max >= L/2`` is valid and simply admits the
    minimum-image distances up to ``r_max`` (at most the box half-diagonal).
    ``boxsize`` and ``periodic`` remain in the signature for callers and
    validation sites that share the geometry contract.
    """
    _require_positive_finite("r_max", r_max)
    if not periodic:
        return
    sides = np.asarray(boxsize, dtype=np.float64)
    if sides.ndim == 0:
        return
    if sides.shape != (3,):
        raise RadiusConfigError(
            f"boxsize must be a scalar or a length-3 sequence, got shape {sides.shape}"
        )


def validate_bin_centers(bin_centers) -> np.ndarray:
    """Validate and return bin centers as a 1-D float64 numpy array."""
    centers = np.asarray(bin_centers, dtype=np.float64)
    if centers.ndim != 1 or centers.size < 1:
        raise RadiusConfigError(
            f"bin_centers must be a non-empty 1-D array, got shape {centers.shape}"
        )
    if not np.all(np.isfinite(centers)):
        raise RadiusConfigError("bin_centers must be finite")
    if centers.size > 1 and not np.all(np.diff(centers) > 0):
        raise RadiusConfigError("bin_centers must be strictly increasing")
    if np.any(centers < 0):
        raise RadiusConfigError("bin_centers must be non-negative")
    return centers


def validate_bin_edges(bin_edges) -> np.ndarray:
    """Validate hard-histogram edges as a 1-D, strictly increasing float64 array."""
    edges = np.asarray(bin_edges, dtype=np.float64)
    if edges.ndim != 1 or edges.size < 2:
        raise RadiusConfigError(
            f"bin_edges must be a 1-D array with at least two edges, "
            f"got shape {edges.shape}"
        )
    if not np.all(np.isfinite(edges)):
        raise RadiusConfigError("bin_edges must be finite")
    if not np.all(np.diff(edges) > 0):
        raise RadiusConfigError("bin_edges must be strictly increasing")
    if np.any(edges < 0):
        raise RadiusConfigError("bin_edges must be non-negative")
    return edges


def default_r_max(
    bin_centers, temperature: float, median_spacing: float | None = None
) -> float:
    """PLAN.md 7.2: ``max(c) + max(6*T, 0.1 * median_spacing)``.

    ``median_spacing`` is the median inter-particle spacing; when omitted (for
    backward compatibility) the median bin spacing is used instead.
    """
    centers = np.asarray(bin_centers, dtype=np.float64)
    if median_spacing is None:
        spacing = np.median(np.diff(centers)) if centers.size > 1 else 0.0
    else:
        spacing = float(median_spacing)
    return float(centers.max() + max(6.0 * temperature, 0.1 * spacing))


def r_safe(boxsize: float | tuple[float, float, float] | np.ndarray,
           dtype: str = "float64") -> float:
    """PLAN.md 6.6: minimum separation below which the pair is skipped.

    For a rectangular box the smallest positive side sets the scale (the guard
    is only a numerical floor, so using the smallest side is conservative).
    """
    sides = np.asarray(boxsize, dtype=np.float64)
    if sides.ndim == 0:
        scale = float(sides)
    else:
        positive = sides[sides > 0.0]
        scale = float(np.min(positive)) if positive.size else 0.0
    if dtype == "float32":
        return max(1e-12 * scale, 1e-30)
    return max(1e-12 * scale, 1e-60)


def _require_positive_finite(name: str, value: float) -> None:
    try:
        ok = math.isfinite(float(value)) and float(value) > 0.0
    except (TypeError, ValueError):
        ok = False
    if not ok:
        raise RadiusConfigError(f"{name} must be a positive finite number, got {value!r}")
