"""GPU probe: jzradius in a float32 script, with JAX x64 left disabled."""
import numpy as np, jax, jax.numpy as jnp
from jzradius.histogram import radius_softmax_histogram

print("x64 initial", jax.config.read("jax_enable_x64"), "devices", jax.devices(), flush=True)
n = 20000
rng = np.random.default_rng(0)
pos32 = jnp.asarray(rng.uniform(0, 1, (n, 3)).astype(np.float32))
w32 = jnp.asarray(rng.uniform(0.5, 1.5, n).astype(np.float32))
edges = np.linspace(0, 0.05, 21)
centers = 0.5 * (edges[1:] + edges[:-1])


def hist_hard(p, w):
    return radius_softmax_histogram(p, bin_edges=edges, boxsize=1.0, r_max=0.05,
                                    mode="hard", weights_query=w)


def hist_soft(p, w):
    return radius_softmax_histogram(p, bin_centers=centers, temperature=0.05,
                                    boxsize=1.0, r_max=0.05, weights_query=w)


def loss_hard(p, w):
    return jnp.sum(hist_hard(p, w) ** 2)


def loss_soft(p, w):
    return jnp.sum(hist_soft(p, w) ** 2)


for name, loss in (("hard", loss_hard), ("soft", loss_soft)):
    val32, grads32 = jax.jit(jax.value_and_grad(loss, argnums=(0, 1)))(pos32, w32)
    print(name, "jit value dtype", val32.dtype,
          "grad dtypes", grads32[0].dtype, grads32[1].dtype,
          "x64 now", jax.config.read("jax_enable_x64"), flush=True)

    jax.config.update("jax_enable_x64", True)
    pos64 = jnp.asarray(np.asarray(pos32), dtype=jnp.float64)
    w64 = jnp.asarray(np.asarray(w32), dtype=jnp.float64)
    val64, grads64 = jax.jit(jax.value_and_grad(loss, argnums=(0, 1)))(pos64, w64)
    dv = float(jnp.abs(val64 - val32.astype(jnp.float64)))
    dg0 = float(jnp.max(jnp.abs(grads64[0] - grads32[0].astype(jnp.float64))))
    dg1 = float(jnp.max(jnp.abs(grads64[1] - grads32[1].astype(jnp.float64))))
    scale = float(jnp.max(jnp.abs(grads64[0])))
    jax.config.update("jax_enable_x64", False)
    print(f"{name} vs f64: dvalue={dv:.3e} dgrad_pos={dg0:.3e} "
          f"dgrad_w={dg1:.3e} grad_pos_scale={scale:.3e}", flush=True)

# A float32 hard count must agree with the float64 count exactly (counts are
# integers at unit weights).
h32 = jax.jit(lambda p: radius_softmax_histogram(
    p, bin_edges=edges, boxsize=1.0, r_max=0.05, mode="hard"))(pos32)
jax.config.update("jax_enable_x64", True)
h64 = jax.jit(lambda p: radius_softmax_histogram(
    p, bin_edges=edges, boxsize=1.0, r_max=0.05, mode="hard"))(
        jnp.asarray(np.asarray(pos32), dtype=jnp.float64))
print("hard count parity exact:", bool(jnp.all(h32.astype(jnp.float64) == h64)),
      "sum", float(h32.sum()), flush=True)
jax.config.update("jax_enable_x64", False)
print("x64 final", jax.config.read("jax_enable_x64"), flush=True)
