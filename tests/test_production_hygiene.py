"""Rev 4 C1: the production modules must stay device-resident and loop-free.

``PLAN_ADDENDUM_REV4`` G1/G2/G3/G5 promise that tree creation, traversal and
pair counting run as device programs with no Python-level level loop and no
host read of device data.  Those promises are cheap to break by accident -- one
``np.asarray`` added to the forward rule to size a buffer puts the host sync
back into the hot path -- so they are locked here structurally instead of only
by the GPU timing table.

Checked modules: ``jzradius/histogram.py`` (the ``custom_vjp`` rules) and
``jzradius/ffi.py`` (the typed-FFI launchers).  The convention that makes this
enforceable is a name suffix: host materialisation is legal only inside a
function whose name ends in ``_eager`` (i.e. code that provably does not run
while tracing).  Everything else that reads device data from Python belongs in
``jzradius/cpu_path.py``, the CPU mirror (G8).
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import jax
import jax.numpy as jnp

ROOT = Path(__file__).resolve().parents[1] / "jzradius"

PRODUCTION = ("histogram.py", "ffi.py")

# Expressions that materialise device data on the host.
HOST_READ_FUNS = {
    ("np", "asarray"),
    ("numpy", "asarray"),
    ("np", "array"),
    ("numpy", "array"),
    ("np", "frombuffer"),
    ("np", "ascontiguousarray"),
    ("np", "ndarray"),
    ("jax", "device_get"),
}
HOST_READ_METHODS = {"item", "block_until_ready", "to_py", "_value"}

# Host-side machinery that must never be reachable from the traced rules.
RETIRED_SYMBOLS = {
    "build_work_items",
    "build_work_items_device",
    "build_naive_radius_tree",
    "build_radius_tree_from_jztree",
    "add_balancing_levels",
    "traverse_tree_pairs",
}

HOST_CALLBACK_MODULES = {"host_callback", "io_callback", "debug_callback"}
HOST_CALLBACK_ATTRS = {("jax", "experimental"), ("jax", "debug")}


def _parse(name: str) -> ast.Module:
    path = ROOT / name
    assert path.exists(), f"production module {path} is gone"
    return ast.parse(path.read_text(), filename=str(path))


def _dotted(node: ast.AST) -> str | None:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def _functions(tree: ast.Module):
    """Yield (name, node) for every function def, qualified for nested defs."""
    def walk(node, prefix):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                yield (f"{prefix}{child.name}", child)
                yield from walk(child, f"{child.name}.")
            else:
                yield from walk(child, prefix)

    yield from walk(tree, "")


def _calls_with_scope(tree: ast.Module):
    """Yield (qualname, call_node) for every call, including module level."""
    def walk(node, qualname):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                nested = f"{qualname}/{child.name}" if qualname else child.name
                yield from walk(child, nested)
            else:
                if isinstance(child, ast.Call):
                    yield (qualname, child)
                yield from walk(child, qualname)

    yield from walk(tree, "")


@pytest.mark.parametrize("name", PRODUCTION)
def test_production_modules_have_no_untagged_host_reads(name):
    """No device->host materialisation outside an ``*_eager`` function."""
    tree = _parse(name)
    offenders = []
    for qualname, call in _calls_with_scope(tree):
        scope = qualname.split("/")[-1]
        if any(part.endswith("_eager") for part in qualname.split("/")):
            continue
        dotted = _dotted(call.func)
        key = tuple(dotted.split(".")) if dotted else None
        if key in HOST_READ_FUNS:
            offenders.append(f"{qualname or '<module>'}:{call.lineno} {dotted}()")
        elif isinstance(call.func, ast.Attribute) and (
            call.func.attr in HOST_READ_METHODS
        ):
            offenders.append(
                f"{qualname or '<module>'}:{call.lineno} "
                f".{call.func.attr}()"
            )
    assert not offenders, (
        f"{name} reads device data on the host outside an *_eager scope: "
        + ", ".join(offenders)
    )


@pytest.mark.parametrize("name", PRODUCTION)
def test_production_modules_have_no_while_loops(name):
    """A Python retry/growth loop around the traversal is a host sync in wait."""
    tree = _parse(name)
    loops = [
        f"{qualname}:{node.lineno}"
        for qualname, fn in _functions(tree)
        for node in ast.walk(fn)
        if isinstance(node, ast.While)
    ]
    assert not loops, f"{name} contains while loops: {loops}"


def test_traced_rules_contain_no_python_loops():
    """``_hist_core_fwd``/``_hist_core_bwd`` must not iterate over levels.

    The Rev 3/4 replacement for the per-level Python loop is the single
    ``ffi.traverse`` op; a loop back in here would silently reintroduce the
    per-level device read D012 was about.
    """
    tree = _parse("histogram.py")
    for qualname, fn in _functions(tree):
        if qualname not in {"_hist_core_fwd", "_hist_core_bwd"}:
            continue
        bad = [
            f"line {node.lineno}"
            for node in ast.walk(fn)
            if isinstance(node, (ast.For, ast.While, ast.comprehension))
        ]
        assert not bad, f"{qualname} loops in Python: {bad}"


@pytest.mark.parametrize("name", PRODUCTION)
def test_production_modules_do_not_import_retired_paths(name):
    tree = _parse(name)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            imported |= {alias.name for alias in node.names}
        elif isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
    offenders = sorted(imported & RETIRED_SYMBOLS)
    assert not offenders, f"{name} imports retired host-path symbols: {offenders}"


@pytest.mark.parametrize("name", PRODUCTION)
def test_production_modules_have_no_host_callback_primitives(name):
    """jit correctness (G5): no io_callback/debug.callback in the package core."""
    forbidden = {
        "jax.experimental.io_callback",
        "jax.experimental.pure_callback",
        "jax.experimental.host_callback",
        "jax.debug.callback",
        "jax.debug.error",
        "jax.debug.print",
    }
    tree = _parse(name)
    hits = []
    for qualname, call in _calls_with_scope(tree):
        dotted = _dotted(call.func)
        if dotted in forbidden:
            hits.append(f"{qualname or '<module>'}:{call.lineno} {dotted}")
    assert not hits, f"{name} leaves host callbacks in the jaxpr: {hits}"


def test_traced_tree_build_suppresses_jztree_guards():
    """A1: the traced hierarchy build must not inherit jztree's raise_if."""
    text = (ROOT / "histogram.py").read_text()
    assert "disabled_raise_if" in text, (
        "jztree_planes must build the hierarchy under "
        "`jztree.jax_ext.disabled_raise_if()` so no io_callback branch is "
        "traced into the program (Rev 4 A1/D015)"
    )


def test_cpu_mirror_is_a_separate_module():
    """G8: the host tree path is isolated in ``cpu_path`` and flagged as such."""
    tree = _parse("cpu_path.py")
    doc = ast.get_docstring(tree) or ""
    assert "mirror" in doc.lower(), "cpu_path.py must document its role"
    # It is the one module that is allowed to read device data on the host.
    assert "np.asarray" in (ROOT / "cpu_path.py").read_text()
    histogram = (ROOT / "histogram.py").read_text()
    assert "cpu_path.host_work_items(" in histogram


@pytest.mark.gpu
def test_gpu_path_never_calls_the_host_tree_builder(monkeypatch):
    """G8 on the device: with a GPU backend the CPU mirror must be unreachable."""
    import jax

    import jzradius.cpu_path as cpu_path
    from jzradius import radius_softmax_histogram

    if jax.default_backend() != "gpu":
        pytest.skip("no GPU backend")

    def boom(*args, **kwargs):
        raise AssertionError("the GPU production path must not build host trees")

    monkeypatch.setattr(cpu_path, "host_work_items", boom)
    pos = jax.random.uniform(jax.random.PRNGKey(0), (256, 3), dtype=jnp.float64)
    hist = radius_softmax_histogram(
        pos, bin_centers=jnp.linspace(0.01, 0.07, 8), boxsize=1.0, r_max=0.08,
        temperature=0.05, self_query=True,
    )
    assert jnp.all(jnp.isfinite(hist))
