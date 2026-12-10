"""Build hook for jzradius: compile the FFI libraries, then tag the wheel.

jzradius does not build a CPython extension module.  Its kernels are plain
C-ABI shared objects that are registered with ``jax.ffi.register_ffi_target``
and loaded through ``ctypes``; the only thing they need from the host language
is a path and a ``PyCapsule``.  Setuptools' compiler machinery has no idea how
to invoke nvcc or where the XLA FFI headers live, so this file delegates the
native build to ``scripts/build_ext.py`` -- the same driver the test fixtures and
the documented workflow use, so there is exactly one build recipe -- and only
teaches setuptools two things: run that driver from ``build_py`` (the one hook
reachable from both a wheel build and an editable install), and give the wheel a
platform tag instead of ``py3-none-any``
(the payload is ``linux_x86_64`` shared objects, but it does not link libpython,
so the tag stays ``py3-none-<plat>``).

Environment variables
---------------------
``JZRADIUS_SKIP_NATIVE=1``
    Install without native libraries.  ``import jzradius`` still works; the FFI
    raises ``FfiUnavailable`` until the libraries are built.
``JZRADIUS_BUILD_CUDA``
    Unset (default): compile the CUDA artifact whenever ``nvcc`` is found, so a
    ``pip install`` on a machine with a CUDA toolkit gets both libraries.
    ``=1``: require it -- a missing ``nvcc`` aborts the install instead of
    quietly producing a CPU-only tree.  ``=0``: skip the device artifact.  The
    toolkit's major version must match the installed JAX.
``JAXLIB_INCLUDE=<dir>``
    Path to the XLA FFI headers, for environments where ``jax`` is not
    importable at build time.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py as _build_py

ROOT = Path(__file__).resolve().parent
LIBS = ROOT / "jzradius" / "_libs"

try:  # wheel is declared in [build-system].requires, but stay importable without it
    from wheel.bdist_wheel import bdist_wheel as _bdist_wheel
except Exception:  # pragma: no cover - sdist/bdist only
    _bdist_wheel = None


def build_native(staging: Path, target: Path | None) -> list[Path]:
    """Compile the FFI libraries and return the artifacts produced.

    Both directories are wiped first: `build/` persists between invocations, and
    an artifact from an earlier run must never be bundled -- `build_ext.py` gets
    to decide what this build produced.  ``target`` is the package directory in
    the build tree (``None`` for an editable install); the artifacts are always
    mirrored into the source tree, because that is where both an editable
    install and the documented `scripts/build_ext.py` workflow read them from.
    """
    if target is not None:
        target.mkdir(parents=True, exist_ok=True)
        for stale in target.glob("*.so"):
            stale.unlink()

    if os.environ.get("JZRADIUS_SKIP_NATIVE") == "1":
        print(
            "jzradius: JZRADIUS_SKIP_NATIVE=1 -- installing without native "
            "libraries; the FFI will raise FfiUnavailable until they exist",
        )
        return []

    staging.mkdir(parents=True, exist_ok=True)
    for stale in staging.glob("*.so"):
        stale.unlink()
    cuda_env = os.environ.get("JZRADIUS_BUILD_CUDA", "").strip().lower()
    require_cuda = cuda_env in ("1", "true", "yes", "on")
    skip_cuda = cuda_env in ("0", "false", "no", "off")
    cmd = [sys.executable, str(ROOT / "scripts" / "build_ext.py"), "--out", str(staging)]
    if require_cuda:
        cmd.append("--cuda")
    elif skip_cuda:
        cmd.append("--no-cuda")
    print("jzradius: " + " ".join(cmd))
    try:
        subprocess.run(cmd, check=True, cwd=ROOT)
    except subprocess.CalledProcessError as exc:
        if require_cuda:
            # The caller asked for the device library; do not hand back a tree
            # without it only for the failure to surface at run time.
            raise RuntimeError(
                "JZRADIUS_BUILD_CUDA was set but the native build failed; see "
                "the compiler output above. Load a matching CUDA toolkit or "
                "unset JZRADIUS_BUILD_CUDA to install the CPU mirror only."
            ) from exc
        # A missing compiler or missing XLA headers must not make the package
        # uninstallable: the Python layer is useful on its own (reference
        # implementation, bounds, CPU traversal) and ffi.py explains what to
        # run once a toolchain is available.
        print(
            "jzradius: WARNING: the native build failed; installing without the "
            "FFI libraries. Rebuild later with `python scripts/build_ext.py "
            "--force` or set JAXLIB_INCLUDE.",
            file=sys.stderr,
        )
        return []

    artifacts = sorted(staging.glob("*.so"))
    if target is not None:
        for artifact in artifacts:
            shutil.copy2(artifact, target / artifact.name)
    LIBS.mkdir(parents=True, exist_ok=True)
    for artifact in artifacts:
        shutil.copy2(artifact, LIBS / artifact.name)

    if artifacts:
        print("jzradius: bundled " + ", ".join(a.name for a in artifacts))
        if not any(a.name == "libjzradius_cuda.so" for a in artifacts):
            print(
                "jzradius: note: no libjzradius_cuda.so; the GPU path raises "
                "FfiUnavailable. Install with a CUDA toolkit on PATH (nvcc) and "
                "rebuild to get it.",
                file=sys.stderr,
            )
    else:
        print(
            "jzradius: WARNING: no native artifacts were produced; the install "
            "will raise FfiUnavailable until they are built",
            file=sys.stderr,
        )
    return artifacts


class build_py(_build_py):
    """Compile the libraries before the package is assembled.

    Hooked on `build_py` rather than `build` on purpose: a wheel build reaches
    it through `build`, but a PEP 660 editable install does not run `build` at
    all -- its wheel is just a path hook, so the libraries must already be in the
    source tree when pip returns.  That is what `pip install -e .` documents.
    """

    def run(self) -> None:  # noqa: D102 - setuptools command
        build_base = Path(self.get_finalized_command("build").build_base)
        target = Path(self.build_lib) / "jzradius" / "_libs"
        build_native(build_base / "native", target)
        super().run()


if _bdist_wheel is not None:

    class bdist_wheel(_bdist_wheel):
        """Non-pure wheel that is still ABI independent."""

        def finalize_options(self) -> None:
            super().finalize_options()
            self.root_is_pure = False

        def get_tag(self) -> tuple[str, str, str]:
            _, _, plat = super().get_tag()
            return "py3", "none", plat


class BinaryDistribution(Distribution):
    """Force the platform-specific install layout and wheel tag."""

    def has_ext_modules(self) -> bool:
        return True


cmdclass = {"build_py": build_py}
if _bdist_wheel is not None:
    cmdclass["bdist_wheel"] = bdist_wheel

setup(cmdclass=cmdclass, distclass=BinaryDistribution)
