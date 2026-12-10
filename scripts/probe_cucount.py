"""Small GPU probe: cucount (no tree) vs jzradius, same problem."""
import sys, os, time

# Use the freshly built cucount extensions, not the editable-install snapshot.
sys.meta_path[:] = [f for f in sys.meta_path
                    if 'ScikitBuildRedirectingFinder' not in type(f).__name__]
CU = '/home/dforero/coder/cucount_dev'
sys.path.insert(0, CU + '/.devlib')
sys.path.insert(0, CU)

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from cucount.jax import count2, count2_soft, Particles, BinAttrs, MeshAttrs
from jzradius.histogram import radius_softmax_histogram

print("jax", jax.__version__, "devices", jax.devices(), flush=True)

N = int(os.environ.get("PROBE_N", "5000"))
BOX, RMAX, NB = 1.0, 0.05, 20
DS = RMAX / NB
edges = np.linspace(DS, RMAX, NB + 1)
edges0 = np.linspace(0.0, RMAX, NB + 1)
centers = 0.5 * (edges0[1:] + edges0[:-1])
rng = np.random.default_rng(0)
pos = jnp.asarray(rng.uniform(0, BOX, (N, 3)))

battrs = BinAttrs(s=edges)
battrs0 = BinAttrs(s=edges0)
mattrs = MeshAttrs(pos, pos, boxsize=BOX, battrs=battrs, periodic=True)
print("N", N, "meshsize", mattrs.meshsize, flush=True)

def cc(p):
    return count2(Particles(p), Particles(p), battrs=battrs, mattrs=mattrs)["weight"]

def jz(p):
    return radius_softmax_histogram(
        p, boxsize=BOX, r_max=RMAX, bin_edges=edges, mode="hard"
    )

def cc_auto(p):
    return count2(Particles(p), Particles(p), battrs=battrs, mattrs=mattrs)["weight"]

def cc_soft(p):
    return count2_soft(
        Particles(p), battrs=battrs0, mattrs=mattrs, soft_sigma=0.5 * DS,
        soft_norm="softmax", soft_pad=0.0, soft_accum="float64",
    )["weight"]

def cc_soft2(p):
    return count2_soft(
        Particles(p), Particles(p), battrs=battrs, mattrs=mattrs,
        soft_sigma=0.5 * DS, soft_norm="softmax", soft_pad=0.0,
        soft_accum="float64",
    )["weight"]

def jz_soft(p):
    return radius_softmax_histogram(
        p, bin_centers=centers, temperature=0.5 * DS * np.sqrt(2.0),
        boxsize=BOX, r_max=RMAX,
    )

def report(name, a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    den = np.maximum(np.abs(a), 1e-300)
    print(f"{name}: sums {a.sum():.6g} {b.sum():.6g} "
          f"max_rel {np.max(np.abs(a-b)/den):.3e}", flush=True)

def bench(fn, arg, n=5):
    fn(arg).block_until_ready()
    fn(arg).block_until_ready()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn(arg).block_until_ready()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))

cc_jit, jz_jit = jax.jit(cc), jax.jit(jz)
c_cc, c_jz = jax.block_until_ready((cc_jit(pos), jz_jit(pos)))
report("hard 2*jz vs cc", 2.0 * c_jz, c_cc)
print("hard cc ms", 1e3 * bench(cc_jit, pos), "jz ms", 1e3 * bench(jz_jit, pos), flush=True)

ccs_jit, ccs2_jit = jax.jit(cc_soft), jax.jit(cc_soft2)
jzs_jit = jax.jit(jz_soft)
s_cc, s_cc2, s_jz = jax.block_until_ready((ccs_jit(pos), ccs2_jit(pos), jzs_jit(pos)))
report("soft 2*jz vs cc(2 copies)", 2.0 * s_jz, s_cc2)
report("soft cc(auto) vs cc(2 copies)", s_cc, s_cc2)
print("soft cc ms", 1e3 * bench(ccs2_jit, pos), "jz ms", 1e3 * bench(jzs_jit, pos), flush=True)
d = np.asarray(2.0 * s_jz - s_cc2)
print("soft bin diffs", np.array2string(d, precision=4), flush=True)
