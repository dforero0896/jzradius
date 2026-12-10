"""Multi-device helpers: mesh construction and shard-safe padding.

Part of the sharded-counter implementation (``docs/multidevice-plan.md``,
Phase 0).  The public entry point stays
:func:`jzradius.histogram.radius_softmax_histogram`, which takes a
``sharding_mesh=`` keyword; this module holds the pieces that keyword needs.

Padding rules, and why they are what they are:

* **positions are padded with the column mean**, i.e. a *valid* coordinate.  A
  NaN pad row would produce NaN separations, and ``0 * NaN`` is NaN, so a
  single filler particle would poison every bin it touched.  jztree's own
  multi-GPU convention tolerates NaN rows because it counts them out through
  ``num``; jzradius does not rely on that (see ``docs/multidevice-plan.md``
  blocker B2).
* **weights are padded with zeros**, so a filler row contributes exactly
  nothing to every bin.  This is why the sharded path materialises the weight
  arrays even when the caller passed none: the zero channel is what makes
  padding harmless, and the unsharded path's "fold absent weights into ones"
  optimisation would erase it.
"""
from __future__ import annotations

from typing import Optional, Tuple

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P

from .errors import RadiusConfigError

__all__ = [
    "create_sharding_mesh",
    "mesh_axis",
    "mesh_size",
    "pad_for_sharding",
    "shard_leading_axis",
]


def create_sharding_mesh(shape=None, axis_names: Tuple[str, ...] = ("x",)):
    """A 1-D device mesh over the visible devices, named ``'x'`` by default.

    ``shape=None`` uses every device jax sees, which on a single-process job is
    every GPU on the node (``srun -p gpu --gpus=l40s:3 -n1`` gives three).
    Multi-node meshes exist but need ``jax.distributed.initialize()`` *before*
    jax starts; that is Phase 5 of the plan and not exercised here.
    """
    if shape is None:
        shape = (len(jax.devices()),)
    shape = tuple(int(s) for s in shape)
    if len(shape) != 1:
        raise RadiusConfigError(
            "jzradius sharding supports a single mesh axis (Phase 1); got "
            f"shape {shape}"
        )
    if shape[0] < 1:
        raise RadiusConfigError(f"mesh shape must be positive, got {shape}")
    return jax.make_mesh(shape, tuple(axis_names[: len(shape)]))


def mesh_axis(mesh) -> Optional[str]:
    """The sharding axis name, or ``None`` for an empty/no mesh."""
    if mesh is None or not getattr(mesh, "axis_names", ()):
        return None
    return mesh.axis_names[0]


def mesh_size(mesh) -> int:
    """Devices along the first axis (1 for an empty mesh)."""
    if mesh is None or not getattr(mesh, "axis_names", ()):
        return 1
    return int(mesh.shape[mesh.axis_names[0]])


def pad_for_sharding(
    pos: jax.Array, weights: Optional[jax.Array], ndev: int
) -> Tuple[jax.Array, jax.Array, int]:
    """Pad ``pos``/``weights`` so axis 0 is a multiple of ``ndev``.

    Returns ``(pos, weights, length)``: ``weights`` is always materialised
    (ones where the caller gave none) and carries zeros in the pad rows, and
    ``length`` is the padded global count -- the value jztree needs as
    ``num_total`` so that its per-device estimate ``length // ndev`` matches the
    shard the device actually receives.
    """
    n = int(pos.shape[0])
    dtype = pos.dtype
    if weights is None:
        w = jnp.ones((n,), dtype=dtype)
    else:
        w = jnp.asarray(weights, dtype=dtype)
        if w.shape != (n,):
            raise RadiusConfigError(
                f"weights must have shape ({n},), got {w.shape}"
            )
    rem = (-n) % int(ndev)
    if rem:
        # stop_gradient on the pad value: the filler rows are a device-layout
        # detail and must not leak a gradient into the real particles.
        centre = jax.lax.stop_gradient(jnp.mean(pos, axis=0, keepdims=True))
        pad_pos = jnp.repeat(centre.astype(dtype), rem, axis=0)
        pos = jnp.concatenate([pos, pad_pos], axis=0)
        w = jnp.concatenate([w, jnp.zeros((rem,), dtype=dtype)], axis=0)
    return pos, w, int(pos.shape[0])


def shard_leading_axis(arr: jax.Array, mesh, axis: str) -> jax.Array:
    """Distribute ``arr`` along the mesh axis (its leading dimension)."""
    return jax.device_put(arr, NamedSharding(mesh, P(axis)))


def replicate(arr: jax.Array, mesh) -> jax.Array:
    """Mark ``arr`` as replicated over the mesh (used for the source side)."""
    return jax.device_put(arr, NamedSharding(mesh, P()))
