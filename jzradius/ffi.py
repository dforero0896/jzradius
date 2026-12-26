"""Typed XLA FFI bindings for the jzradius kernels (PLAN.md 1.5, M5).

The compiled artifacts live in ``jzradius/_libs``:

* ``libjzradius_cpu.so``  (CPU mirror, used when no GPU is present),
* ``libjzradius_cuda.so`` (CUDA kernels, registered for platform ``"CUDA"``).

Both export the same three typed-FFI entry points:

``jzradius_forward``      histogram of accepted pairs
``jzradius_backward``     VJP wrt positions and pair weights
``jzradius_node_bounds``  periodic node-node distance lower bounds

The Python wrappers call ``jax.ffi.ffi_call`` directly.  They are *not*
differentiable by themselves; :mod:`jzradius.histogram` wraps them in
``jax.custom_vjp`` and supplies the residual arrays.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Dict, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from .errors import JzRadiusError

__all__ = [
    "active_platform",
    "build_params",
    "ffi_available",
    "forward",
    "backward",
    "node_bounds",
]

_LIB_DIR = Path(__file__).resolve().parent / "_libs"
_LIB_NAMES = {"cpu": "libjzradius_cpu.so", "CUDA": "libjzradius_cuda.so"}
_TARGETS = {
    "forward": "jzradius_forward",
    "backward": "jzradius_backward",
    "node_bounds": "jzradius_node_bounds",
    "work_items": "jzradius_work_items",
    "traverse": "jzradius_traverse",
    "traverse_cross": "jzradius_traverse_cross",
    "traverse_forward": "jzradius_traverse_forward",
    "traverse_backward": "jzradius_traverse_backward",
}
_SYMBOLS = {
    "cpu": {
        "forward": "JzRadiusForwardCpu",
        "backward": "JzRadiusBackwardCpu",
        "node_bounds": "JzRadiusNodeBoundsCpu",
        "work_items": "JzRadiusWorkCpu",
        "traverse": "JzRadiusTraverseCpu",
    },
    "CUDA": {
        "forward": "JzRadiusForward",
        "backward": "JzRadiusBackward",
        "node_bounds": "JzRadiusNodeBounds",
        "work_items": "JzRadiusWork",
        "traverse": "JzRadiusTraverse",
        "traverse_cross": "JzRadiusTraverseCross",
        "traverse_forward": "JzRadiusTraverseForward",
        "traverse_backward": "JzRadiusTraverseBackward",
    },
}

_REGISTERED: Dict[str, ctypes.CDLL] = {}


class FfiUnavailable(JzRadiusError):
    """Raised when the compiled FFI library for the active platform is missing."""


def active_platform() -> str:
    """Return the FFI platform name matching the active JAX backend."""
    return "CUDA" if jax.default_backend() == "gpu" else "cpu"


def _load(platform: str) -> ctypes.CDLL:
    if platform in _REGISTERED:
        return _REGISTERED[platform]
    path = _LIB_DIR / _LIB_NAMES[platform]
    if not path.exists():
        hint = (
            "rebuild them with `python scripts/build_ext.py` (from a source "
            "checkout), or reinstall jzradius without JZRADIUS_SKIP_NATIVE=1; "
            "the CUDA library additionally requires nvcc"
            if platform == "cpu"
            else "the CUDA library is built by `python scripts/build_ext.py` "
            "on a machine with nvcc (JZRADIUS_BUILD_CUDA=1 when installing), "
            "and it must match the installed JAX's CUDA major version"
        )
        raise FfiUnavailable(
            f"jzradius FFI library for platform {platform!r} not found at {path}; "
            f"{hint}"
        )
    lib = ctypes.CDLL(os.fspath(path))
    for kind, symbol in _SYMBOLS[platform].items():
        func = getattr(lib, symbol)
        func.restype = ctypes.c_void_p
        jax.ffi.register_ffi_target(
            _TARGETS[kind], jax.ffi.pycapsule(func), platform=platform
        )
    _REGISTERED[platform] = lib
    return lib


def ffi_available(platform: str | None = None) -> bool:
    """Return True when the FFI artifact for ``platform`` can be loaded."""
    platform = platform or active_platform()
    try:
        _load(platform)
        return True
    except (FfiUnavailable, OSError):
        return False


def build_params(
    *,
    n_q: int,
    n_s: int,
    n_bins: int,
    n_work: int,
    self_query: bool,
    triangular: bool,
    mode: str,
    r_max: float,
    boxsize: float,
    temperature: float,
    eps: float,
    r_safe: float,
    pair_scale: float,
    max_leaf_size: int = 32,
    unique_cross: bool = False,
    n_splits: int = 0,
    soft_alpha: float = 0.5,
    n_ells: int = 1,
    ell_max: int = 0,
    los: int = 6,
    n_bins2: int = 0,
    rp_pi: int = 0,
    soft_axes: int = 1,
    soft_theta: int = 0,
    s_mu: int = 0,
    k_axis: int = 0,
    sattrs: int = 0,
    sel_s_min: float = 0.0,
    sel_s_max: float = 0.0,
    sel_cos_lo: float = -1.0,
    sel_cos_hi: float = 1.0,
) -> Dict[str, object]:
    """Build the attribute dictionary for the typed FFI calls.

    ``unique_cross`` asks the kernels for the sharded self-correlation rule: a
    *cross* walk (``self_query=0``) that still keeps each unordered pair once by
    comparing the global input indices in ``orig``.  The plain cross path leaves
    it false, so its "every ordered pair" semantics are unchanged.
    """
    if mode not in ("softmax", "gaussian", "hard"):
        raise JzRadiusError(f"unknown weight mode {mode!r}")
    if self_query and n_q != n_s:
        raise JzRadiusError("self_query requires equally sized query/source arrays")
    bx, by, bz = _box_triplet_eager(boxsize)
    return {
        "self_query": 1 if self_query else 0,
        "unique_pairs": 1 if ((self_query and triangular) or unique_cross) else 0,
        "n_splits": int(n_splits),
        "mode": {"softmax": 0, "gaussian": 1, "hard": 2}[mode],
        "r_max": float(r_max),
        "boxsize_x": bx,
        "boxsize_y": by,
        "boxsize_z": bz,
        "temperature": float(temperature),
        "soft_alpha": float(soft_alpha),
        "eps": float(eps),
        "r_safe": float(r_safe),
        "pair_scale": float(pair_scale),
        "max_leaf_size": int(max_leaf_size),
        "n_ells": int(n_ells),
        "ell_max": int(ell_max),
        "los": int(los),
        "n_bins2": int(n_bins2),
        "rp_pi": int(rp_pi),
        # bit0 = first axis (s / theta / rp) is soft, bit1 = the pi axis is
        # soft; only meaningful with binning="rp_pi".  `soft_theta` switches
        # the angular axis to its soft window (binning="theta").
        "soft_axes": int(soft_axes),
        "soft_theta": int(soft_theta),
        # (s, mu) second axis: `s_mu=1` makes `edges2` the signed mu edges.
        "s_mu": int(s_mu),
        # Hard (s, k) + pole axis: `edges2` holds the explicit k values.
        "k_axis": int(k_axis),
        # Pair selection (cucount's SelectionAttrs): bit 0 = s range,
        # bit 1 = cos(theta) range between the two stored position vectors.
        "sattrs": int(sattrs),
        "sel_s_min": float(sel_s_min),
        "sel_s_max": float(sel_s_max),
        "sel_cos_lo": float(sel_cos_lo),
        "sel_cos_hi": float(sel_cos_hi),
    }


def _attrs(params: Dict[str, object]) -> Dict[str, object]:
    return {
        "self_query": np.int32(params["self_query"]),
        "unique_pairs": np.int32(params["unique_pairs"]),
        "n_splits": np.int32(params.get("n_splits", 0)),
        "mode": np.int32(params["mode"]),
        "r_max": np.float64(params["r_max"]),
        "boxsize_x": np.float64(params["boxsize_x"]),
        "boxsize_y": np.float64(params["boxsize_y"]),
        "boxsize_z": np.float64(params["boxsize_z"]),
        "temperature": np.float64(params["temperature"]),
        "soft_alpha": np.float64(params["soft_alpha"]),
        "eps": np.float64(params["eps"]),
        "r_safe": np.float64(params["r_safe"]),
        "pair_scale": np.float64(params["pair_scale"]),
        "max_leaf_size": np.int32(params["max_leaf_size"]),
        "n_ells": np.int32(params.get("n_ells", 1)),
        "ell_max": np.int32(params.get("ell_max", 0)),
        "los": np.int32(params.get("los", 6)),
        "n_bins2": np.int32(params.get("n_bins2", 0)),
        "rp_pi": np.int32(params.get("rp_pi", 0)),
        "soft_axes": np.int32(params.get("soft_axes", 1)),
        "soft_theta": np.int32(params.get("soft_theta", 0)),
        "s_mu": np.int32(params.get("s_mu", 0)),
        "k_axis": np.int32(params.get("k_axis", 0)),
        "sattrs": np.int32(params.get("sattrs", 0)),
        "sel_s_min": np.float64(params.get("sel_s_min", 0.0)),
        "sel_s_max": np.float64(params.get("sel_s_max", 0.0)),
        "sel_cos_lo": np.float64(params.get("sel_cos_lo", -1.0)),
        "sel_cos_hi": np.float64(params.get("sel_cos_hi", 1.0)),
    }


def _check_inputs(qpos, spos, centers, work, wq, ws, orig=None, orig_s=None) -> None:
    if qpos.dtype != spos.dtype or qpos.dtype != wq.dtype or qpos.dtype != ws.dtype:
        raise JzRadiusError("positions and weights must share one dtype")
    if qpos.dtype not in (jnp.float32, jnp.float64):
        raise JzRadiusError("only float32/float64 are supported")
    if qpos.ndim != 2 or qpos.shape[1] != 3:
        raise JzRadiusError(f"qpos must have shape (N, 3), got {qpos.shape}")
    if spos.ndim != 2 or spos.shape[1] != 3:
        raise JzRadiusError(f"spos must have shape (N, 3), got {spos.shape}")
    if work.ndim != 2 or work.shape[1] != 2 or work.dtype != jnp.int32:
        raise JzRadiusError(
            f"work must be int32 with shape (W, 2), got {work.shape}/{work.dtype}"
        )
    if centers.ndim != 1 or centers.dtype != qpos.dtype:
        raise JzRadiusError(
            "bin centers must be a 1-D vector in the particle dtype "
            f"({qpos.dtype}), got {centers.dtype}"
        )
    if orig is not None:
        if orig.ndim != 1 or orig.dtype != jnp.int32:
            raise JzRadiusError("orig must be an int32 vector")
        if orig.shape[0] != qpos.shape[0]:
            raise JzRadiusError(
                f"orig must have one entry per query particle, got {orig.shape[0]}"
            )
    if orig_s is not None:
        if orig_s.ndim != 1 or orig_s.dtype != jnp.int32:
            raise JzRadiusError("orig_s must be an int32 vector")
        if orig_s.shape[0] != spos.shape[0]:
            raise JzRadiusError(
                f"orig_s must have one entry per source particle, got {orig_s.shape[0]}"
            )


def forward(
    qpos,
    spos,
    centers,
    work,
    wq,
    ws,
    orig,
    params: Dict[str, object],
    *,
    orig_s=None,
    splits_q=None,
    splits_s=None,
    ells=None,
    edges2=None,
    platform: str | None = None,
):
    """Histogram of accepted pairs via the typed FFI forward kernel.

    ``orig`` / ``orig_s`` map sorted query / source positions back to caller
    indices.  They orient unordered self-pairs by input index (D010) and the
    sharded-self unordered rule across a cross walk (Phase 2).  ``orig_s``
    defaults to ``orig``, which is exact whenever both sides share one
    permutation (the plain self-query path).
    """
    platform = platform or active_platform()
    _load(platform)
    if orig_s is None:
        orig_s = orig
    _check_inputs(qpos, spos, centers, work, wq, ws, orig, orig_s)
    n_splits = int(params.get("n_splits", 0))
    if n_splits > 0:
        splits_q = _split_array(splits_q, qpos.shape[0], "splits_q")
        splits_s = _split_array(splits_s, spos.shape[0], "splits_s")
    else:
        splits_q = jnp.zeros((0,), dtype=jnp.int32)
        splits_s = jnp.zeros((0,), dtype=jnp.int32)
    # Mode 1 = gaussian and 2 = hard both carry n_bins + 1 edges; only softmax
    # (mode 0) carries centres.
    n_bins = (
        centers.shape[0] - 1
        if params["mode"] in (1, 2)
        else centers.shape[0]
    )
    n_ells = int(params.get("n_ells", 1))
    if ells is None:
        ells = jnp.zeros((n_ells,), dtype=jnp.int32)
    else:
        ells = jnp.asarray(ells, dtype=jnp.int32)
    if ells.shape != (n_ells,):
        raise JzRadiusError(
            f"ells must have shape ({n_ells},) to match params, got {ells.shape}"
        )
    n_bins2 = int(params.get("n_bins2", 0))
    rp_pi = bool(params.get("rp_pi", 0))
    s_mu = bool(params.get("s_mu", 0))
    k_axis = bool(params.get("k_axis", 0))
    if edges2 is None:
        edges2 = jnp.zeros(
            (n_bins2 if k_axis else (n_bins2 + 1 if (rp_pi or s_mu) else 1),),
            dtype=centers.dtype,
        )
    else:
        edges2 = jnp.asarray(edges2, dtype=centers.dtype)
    # The second axis carries edges (hard/gaussian) or centres (softmax), the
    # same convention as `centers` on the first axis.
    n2_ok = (n_bins2, n_bins2 + 1) if params.get("mode") == 0 else (n_bins2 + 1,)
    if rp_pi and edges2.shape[0] not in n2_ok:
        raise JzRadiusError(
            f"edges2 must have {n2_ok[0] if len(n2_ok) == 1 else ' or '.join(map(str, n2_ok))}"
            f" entries for rp_pi, got {edges2.shape[0]}"
        )
    if s_mu and edges2.shape[0] != n_bins2 + 1:
        raise JzRadiusError(
            f"edges2 must have {n_bins2 + 1} mu edges for s_mu, "
            f"got {edges2.shape[0]}"
        )
    if k_axis and edges2.shape[0] != n_bins2:
        raise JzRadiusError(
            f"edges2 must have {n_bins2} k values for k_axis, "
            f"got {edges2.shape[0]}"
        )
    n_out = n_bins * (
        n_bins2 * n_ells if (s_mu or k_axis) else (n_bins2 if rp_pi else n_ells)
    )
    n_blocks = 3 * n_splits if n_splits > 0 else 1
    n_out *= n_blocks
    result = jax.ffi.ffi_call(
        _TARGETS["forward"],
        jax.ShapeDtypeStruct((n_out,), qpos.dtype),
        vmap_method="sequential",
    )(qpos, spos, centers, work, wq, ws, orig, orig_s, splits_q, splits_s,
      ells, edges2, **_attrs(params))
    return result


def _split_array(values, n, name):
    if values is None:
        raise JzRadiusError(f"{name} is required when n_splits > 0")
    values = jnp.asarray(values, dtype=jnp.int32)
    if values.shape != (n,):
        raise JzRadiusError(
            f"{name} must have shape ({n},), got {values.shape}"
        )
    return values


def backward(
    qpos,
    spos,
    centers,
    work,
    wq,
    ws,
    orig,
    cotangent,
    params: Dict[str, object],
    *,
    orig_s=None,
    splits_q=None,
    splits_s=None,
    ells=None,
    edges2=None,
    platform: str | None = None,
) -> Tuple[object, object, object, object]:
    """VJP wrt positions and pair weights (device-side analytic backward)."""
    platform = platform or active_platform()
    _load(platform)
    if orig_s is None:
        orig_s = orig
    _check_inputs(qpos, spos, centers, work, wq, ws, orig, orig_s)
    n_q, n_s = qpos.shape[0], spos.shape[0]
    n_splits = int(params.get("n_splits", 0))
    if n_splits > 0:
        splits_q = _split_array(splits_q, n_q, "splits_q")
        splits_s = _split_array(splits_s, n_s, "splits_s")
    else:
        splits_q = jnp.zeros((0,), dtype=jnp.int32)
        splits_s = jnp.zeros((0,), dtype=jnp.int32)
    n_ells = int(params.get("n_ells", 1))
    if ells is None:
        ells = jnp.zeros((n_ells,), dtype=jnp.int32)
    else:
        ells = jnp.asarray(ells, dtype=jnp.int32)
    if ells.shape != (n_ells,):
        raise JzRadiusError(
            f"ells must have shape ({n_ells},) to match params, got {ells.shape}"
        )
    n_bins2 = int(params.get("n_bins2", 0))
    rp_pi = bool(params.get("rp_pi", 0))
    s_mu = bool(params.get("s_mu", 0))
    k_axis = bool(params.get("k_axis", 0))
    if edges2 is None:
        edges2 = jnp.zeros(
            (n_bins2 if k_axis else (n_bins2 + 1 if (rp_pi or s_mu) else 1),),
            dtype=centers.dtype,
        )
    else:
        edges2 = jnp.asarray(edges2, dtype=centers.dtype)
    # The second axis carries edges (hard/gaussian) or centres (softmax), the
    # same convention as `centers` on the first axis.
    n2_ok = (n_bins2, n_bins2 + 1) if params.get("mode") == 0 else (n_bins2 + 1,)
    if rp_pi and edges2.shape[0] not in n2_ok:
        raise JzRadiusError(
            f"edges2 must have {n2_ok[0] if len(n2_ok) == 1 else ' or '.join(map(str, n2_ok))}"
            f" entries for rp_pi, got {edges2.shape[0]}"
        )
    if s_mu and edges2.shape[0] != n_bins2 + 1:
        raise JzRadiusError(
            f"edges2 must have {n_bins2 + 1} mu edges for s_mu, "
            f"got {edges2.shape[0]}"
        )
    if k_axis and edges2.shape[0] != n_bins2:
        raise JzRadiusError(
            f"edges2 must have {n_bins2} k values for k_axis, "
            f"got {edges2.shape[0]}"
        )
    result = jax.ffi.ffi_call(
        _TARGETS["backward"],
        (
            jax.ShapeDtypeStruct(qpos.shape, qpos.dtype),
            jax.ShapeDtypeStruct(spos.shape, spos.dtype),
            jax.ShapeDtypeStruct((n_q,), qpos.dtype),
            jax.ShapeDtypeStruct((n_s,), qpos.dtype),
        ),
        vmap_method="sequential",
    )(qpos, spos, centers, work, wq, ws, orig, orig_s, splits_q, splits_s,
      ells, edges2, cotangent, **_attrs(params))
    return tuple(result)




def _fused_edges2(centers, params: Dict[str, object], edges2):
    """Normalise the second-axis array for the fused traversal wrappers."""
    n_bins2 = int(params.get("n_bins2", 0))
    rp_pi = bool(params.get("rp_pi", 0))
    s_mu = bool(params.get("s_mu", 0))
    k_axis = bool(params.get("k_axis", 0))
    if edges2 is None:
        edges2 = jnp.zeros(
            (n_bins2 if k_axis else (n_bins2 + 1 if (rp_pi or s_mu) else 1),),
            dtype=centers.dtype,
        )
    else:
        edges2 = jnp.asarray(edges2, dtype=centers.dtype)
    n2_ok = (n_bins2, n_bins2 + 1) if params.get("mode") == 0 else (n_bins2 + 1,)
    if rp_pi and edges2.shape[0] not in n2_ok:
        raise JzRadiusError(
            f"edges2 must have {n2_ok[0] if len(n2_ok) == 1 else ' or '.join(map(str, n2_ok))}"
            f" entries for rp_pi, got {edges2.shape[0]}"
        )
    if s_mu and edges2.shape[0] != n_bins2 + 1:
        raise JzRadiusError(
            f"edges2 must have {n_bins2 + 1} mu edges for s_mu, "
            f"got {edges2.shape[0]}"
        )
    if k_axis and edges2.shape[0] != n_bins2:
        raise JzRadiusError(
            f"edges2 must have {n_bins2} k values for k_axis, "
            f"got {edges2.shape[0]}"
        )
    return edges2


def _fused_ells(ells, params: Dict[str, object]):
    n_ells = int(params.get("n_ells", 1))
    if ells is None:
        return jnp.zeros((n_ells,), dtype=jnp.int32)
    ells = jnp.asarray(ells, dtype=jnp.int32)
    if ells.shape != (n_ells,):
        raise JzRadiusError(
            f"ells must have shape ({n_ells},) to match params, got {ells.shape}"
        )
    return ells


def _fused_hist_size(centers, params: Dict[str, object]) -> int:
    n_bins = (
        centers.shape[0] - 1
        if params["mode"] in (1, 2)
        else centers.shape[0]
    )
    n_ells = int(params.get("n_ells", 1))
    n_bins2 = int(params.get("n_bins2", 0))
    rp_pi = bool(params.get("rp_pi", 0))
    s_mu = bool(params.get("s_mu", 0))
    k_axis = bool(params.get("k_axis", 0))
    n_out = n_bins * (
        n_bins2 * n_ells if (s_mu or k_axis) else (n_bins2 if rp_pi else n_ells)
    )
    n_splits = int(params.get("n_splits", 0))
    n_blocks = 3 * n_splits if n_splits > 0 else 1
    return n_out * n_blocks


def _fused_attrs(params: Dict[str, object], frontier_cap: int, prune_tol: float):
    attrs = _attrs(params)
    attrs["frontier_cap"] = np.int32(int(frontier_cap))
    attrs["prune_tol"] = np.float64(float(prune_tol))
    return attrs


def fused_forward(
    q_n2n,
    q_n2n_ispl,
    q_n2l,
    q_n2l_ispl,
    qpos,
    s_n2n,
    s_n2n_ispl,
    s_n2l,
    s_n2l_ispl,
    spos,
    centers,
    wq,
    ws,
    orig,
    params: Dict[str, object],
    *,
    orig_s=None,
    splits_q=None,
    splits_s=None,
    ells=None,
    edges2=None,
    frontier_cap: int = 0,
    prune_tol: float = 0.0,
    max_work_items: int = 1 << 22,
    platform: str | None = None,
):
    """Fused traversal + leaf forward: no interaction-list materialisation.

    CUDA-only.  The traversal blocks append leaf rectangles to a shared-memory
    queue and process them immediately with the same leaf kernels as
    ``ffi.forward``.  Returns ``(hist, counts)`` with
    ``counts = [0, overflow_status, steps]``; the work list is never allocated.
    """
    platform = platform or active_platform()
    if platform != "CUDA":
        raise JzRadiusError(
            "ffi.fused_forward requires the CUDA backend; use ffi.forward on CPU"
        )
    _load(platform)
    if orig_s is None:
        orig_s = orig
    if qpos.ndim != 2 or qpos.shape[1] != 3 or spos.ndim != 2 or spos.shape[1] != 3:
        raise JzRadiusError("positions must have shape (N, 3)")
    if qpos.dtype != spos.dtype or qpos.dtype not in (jnp.float32, jnp.float64):
        raise JzRadiusError("query/source positions must share float32/float64 dtype")
    n_q, n_s = qpos.shape[0], spos.shape[0]
    n_splits = int(params.get("n_splits", 0))
    if n_splits > 0:
        splits_q = _split_array(splits_q, n_q, "splits_q")
        splits_s = _split_array(splits_s, n_s, "splits_s")
    else:
        splits_q = jnp.zeros((0,), dtype=jnp.int32)
        splits_s = jnp.zeros((0,), dtype=jnp.int32)
    ells = _fused_ells(ells, params)
    edges2 = _fused_edges2(centers, params, edges2)
    n_out = _fused_hist_size(centers, params)
    result = jax.ffi.ffi_call(
        _TARGETS["traverse_forward"],
        (
            jax.ShapeDtypeStruct((n_out,), qpos.dtype),
            jax.ShapeDtypeStruct((3,), jnp.int32),
        ),
        vmap_method="sequential",
    )(
        q_n2n, q_n2n_ispl, q_n2l, q_n2l_ispl, qpos,
        s_n2n, s_n2n_ispl, s_n2l, s_n2l_ispl, spos,
        centers, wq, ws, orig, orig_s, splits_q, splits_s, ells, edges2,
        **{
            **_fused_attrs(params, frontier_cap, prune_tol),
            "max_work_items": np.int32(int(max_work_items)),
        },
    )
    return result[0], result[1]


def fused_backward(
    q_n2n,
    q_n2n_ispl,
    q_n2l,
    q_n2l_ispl,
    qpos,
    s_n2n,
    s_n2n_ispl,
    s_n2l,
    s_n2l_ispl,
    spos,
    centers,
    wq,
    ws,
    orig,
    cotangent,
    params: Dict[str, object],
    *,
    orig_s=None,
    splits_q=None,
    splits_s=None,
    ells=None,
    edges2=None,
    frontier_cap: int = 0,
    prune_tol: float = 0.0,
    platform: str | None = None,
):
    """Fused traversal + leaf backward (adjoint of :func:`fused_forward`).

    CUDA-only.  Returns ``(gpos_q, gpos_s, gwq, gws, counts)``.
    """
    platform = platform or active_platform()
    if platform != "CUDA":
        raise JzRadiusError(
            "ffi.fused_backward requires the CUDA backend; use ffi.backward on CPU"
        )
    _load(platform)
    if orig_s is None:
        orig_s = orig
    if qpos.ndim != 2 or qpos.shape[1] != 3 or spos.ndim != 2 or spos.shape[1] != 3:
        raise JzRadiusError("positions must have shape (N, 3)")
    if qpos.dtype != spos.dtype or qpos.dtype not in (jnp.float32, jnp.float64):
        raise JzRadiusError("query/source positions must share float32/float64 dtype")
    n_q, n_s = qpos.shape[0], spos.shape[0]
    n_splits = int(params.get("n_splits", 0))
    if n_splits > 0:
        splits_q = _split_array(splits_q, n_q, "splits_q")
        splits_s = _split_array(splits_s, n_s, "splits_s")
    else:
        splits_q = jnp.zeros((0,), dtype=jnp.int32)
        splits_s = jnp.zeros((0,), dtype=jnp.int32)
    ells = _fused_ells(ells, params)
    edges2 = _fused_edges2(centers, params, edges2)
    result = jax.ffi.ffi_call(
        _TARGETS["traverse_backward"],
        (
            jax.ShapeDtypeStruct(qpos.shape, qpos.dtype),
            jax.ShapeDtypeStruct(spos.shape, spos.dtype),
            jax.ShapeDtypeStruct((n_q,), qpos.dtype),
            jax.ShapeDtypeStruct((n_s,), qpos.dtype),
            jax.ShapeDtypeStruct((3,), jnp.int32),
        ),
        vmap_method="sequential",
    )(
        q_n2n, q_n2n_ispl, q_n2l, q_n2l_ispl, qpos,
        s_n2n, s_n2n_ispl, s_n2l, s_n2l_ispl, spos,
        centers, wq, ws, orig, orig_s, splits_q, splits_s, ells, edges2,
        cotangent,
        **_fused_attrs(params, frontier_cap, prune_tol),
    )
    return tuple(result)


def _box_triplet_eager(boxsize) -> Tuple[float, float, float]:
    """Normalise a scalar or length-3 box size to three per-axis lengths."""
    arr = np.asarray(boxsize, dtype=np.float64)
    if arr.ndim == 0:
        value = float(arr)
        return (value, value, value)
    if arr.shape != (3,):
        raise JzRadiusError(
            f"boxsize must be a scalar or length-3 sequence, got shape {arr.shape}"
        )
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def node_bounds(
    qlo, qhi, slo, shi, boxsize, *, platform: str | None = None
):
    """Periodic node-node lower bounds (PLAN.md 10.3) evaluated on device."""
    platform = platform or active_platform()
    _load(platform)
    bx, by, bz = _box_triplet_eager(boxsize)
    result = jax.ffi.ffi_call(
        _TARGETS["node_bounds"],
        jax.ShapeDtypeStruct((qlo.shape[0],), jnp.float64),
        vmap_method="sequential",
    )(
        qlo, qhi, slo, shi,
        boxsize_x=np.float64(bx),
        boxsize_y=np.float64(by),
        boxsize_z=np.float64(bz),
    )
    return result


def work_items(
    qstart,
    qcount,
    qleft,
    qright,
    qlo,
    qhi,
    sstart,
    scount,
    sleft,
    sright,
    slo,
    shi,
    frontier,
    *,
    next_cap: int,
    work_cap: int,
    self_query: bool,
    unique_pairs: bool,
    r_max: float,
    prune_tol: float,
    boxsize: float,
    n_q_particles: int | None = None,
    n_s_particles: int | None = None,
    platform: str | None = None,
):
    """One device-side BFS level of the dual-tree descent.

    Returns ``(next_frontier, work, counts)`` with ``counts = [n_next, n_work,
    overflow]``.  The caller loops over levels and grows the buffers when
    ``overflow`` is set (see :mod:`jzradius.work_queue`).
    """
    platform = platform or active_platform()
    _load(platform)
    bx, by, bz = _box_triplet_eager(boxsize)
    result = jax.ffi.ffi_call(
        _TARGETS["work_items"],
        (
            jax.ShapeDtypeStruct((next_cap, 2), jnp.int32),
            jax.ShapeDtypeStruct((work_cap, 2), jnp.int32),
            jax.ShapeDtypeStruct((3,), jnp.int32),
        ),
        vmap_method="sequential",
    )(
        qstart,
        qcount,
        qleft,
        qright,
        qlo,
        qhi,
        sstart,
        scount,
        sleft,
        sright,
        slo,
        shi,
        frontier,
        self_query=np.int32(1 if self_query else 0),
        unique_pairs=np.int32(1 if unique_pairs else 0),
        r_max=np.float64(r_max),
        prune_tol=np.float64(prune_tol),
        boxsize_x=np.float64(bx),
        boxsize_y=np.float64(by),
        boxsize_z=np.float64(bz),
        n_q_particles=np.int32(
            qstart.shape[0] if n_q_particles is None else n_q_particles
        ),
        n_s_particles=np.int32(
            sstart.shape[0] if n_s_particles is None else n_s_particles
        ),
    )
    return tuple(result)


def traverse(
    n2n,
    n2n_ispl,
    n2l,
    n2l_ispl,
    pos,
    *,
    work_cap: int,
    self_query: bool,
    unique_pairs: bool,
    r_max: float,
    prune_tol: float,
    boxsize: float,
    frontier_cap: int = 0,
    pad_tail: bool = True,
    platform: str | None = None,
):
    """Single-op dual-tree traversal over jztree's packed planes.

    Drives the whole walk inside one typed-FFI call: the C++ handler loops over
    the planes, compacts with prefix sums and returns

        work   (work_cap, 2) int32  compact interaction list; tail is
                                     sentinel -1 unless ``pad_tail=False``
        counts (3,) int32           [n_work, overflow, steps]

    No Python loop and no per-level device read is involved; the traversal
    driver keeps its frontier/work counters on device and writes ``counts``
    from a final kernel.
    """
    platform = platform or active_platform()
    _load(platform)
    if n2n.dtype != jnp.int32 or n2n_ispl.dtype != jnp.int32:
        raise JzRadiusError("n2n planes must be int32")
    if n2l.dtype != jnp.int32 or n2l_ispl.dtype != jnp.int32:
        raise JzRadiusError("n2l planes must be int32")
    if work_cap <= 0:
        raise JzRadiusError("work_cap must be positive")
    bx, by, bz = _box_triplet_eager(boxsize)
    result = jax.ffi.ffi_call(
        _TARGETS["traverse"],
        (
            jax.ShapeDtypeStruct((work_cap, 2), jnp.int32),
            jax.ShapeDtypeStruct((3,), jnp.int32),
        ),
        vmap_method="sequential",
    )(
        n2n,
        n2n_ispl,
        n2l,
        n2l_ispl,
        pos,
        self_query=np.int32(1 if self_query else 0),
        unique_pairs=np.int32(1 if unique_pairs else 0),
        r_max=np.float64(r_max),
        prune_tol=np.float64(prune_tol),
        boxsize_x=np.float64(bx),
        boxsize_y=np.float64(by),
        boxsize_z=np.float64(bz),
        frontier_cap=np.int32(int(frontier_cap)),
        pad_tail=np.int32(1 if pad_tail else 0),
    )
    work, counts = result
    return work, counts


def traverse_cross(
    q_n2n,
    q_n2n_ispl,
    q_n2l,
    q_n2l_ispl,
    q_pos,
    s_n2n,
    s_n2n_ispl,
    s_n2l,
    s_n2l_ispl,
    s_pos,
    *,
    work_cap: int,
    unique_pairs: bool,
    r_max: float,
    prune_tol: float,
    boxsize: float,
    frontier_cap: int = 0,
    pad_tail: bool = True,
):
    """Cross-correlation traversal over two independent packed plane sets.

    CUDA-only for now: the CPU mirror still uses the legacy flat-tree path.
    """
    platform = active_platform()
    if platform != "CUDA":
        raise JzRadiusError(
            "ffi.traverse_cross requires the CUDA backend; use the eager "
            "flat-tree fallback on CPU"
        )
    _load(platform)
    for arr in (q_n2n, q_n2n_ispl, q_n2l, q_n2l_ispl,
                s_n2n, s_n2n_ispl, s_n2l, s_n2l_ispl):
        if arr.dtype != jnp.int32:
            raise JzRadiusError("cross-correlation planes must be int32")
    if q_pos.dtype != s_pos.dtype:
        raise JzRadiusError("query/source positions must share a dtype")
    if work_cap <= 0:
        raise JzRadiusError("work_cap must be positive")
    bx, by, bz = _box_triplet_eager(boxsize)
    result = jax.ffi.ffi_call(
        _TARGETS["traverse_cross"],
        (
            jax.ShapeDtypeStruct((work_cap, 2), jnp.int32),
            jax.ShapeDtypeStruct((3,), jnp.int32),
        ),
        vmap_method="sequential",
    )(
        q_n2n,
        q_n2n_ispl,
        q_n2l,
        q_n2l_ispl,
        q_pos,
        s_n2n,
        s_n2n_ispl,
        s_n2l,
        s_n2l_ispl,
        s_pos,
        unique_pairs=np.int32(1 if unique_pairs else 0),
        r_max=np.float64(r_max),
        prune_tol=np.float64(prune_tol),
        boxsize_x=np.float64(bx),
        boxsize_y=np.float64(by),
        boxsize_z=np.float64(bz),
        frontier_cap=np.int32(int(frontier_cap)),
        pad_tail=np.int32(1 if pad_tail else 0),
    )
    work, counts = result
    return work, counts
