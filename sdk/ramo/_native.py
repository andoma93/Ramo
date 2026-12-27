"""Optional local Qwen3 C++ path. Build explicitly in the installed MLX environment.

Install nanobind==3.1.0 in the same virtual environment as ramo-sdk[mlx].
With Apple Command Line Tools installed, run python -I -B -m ramo._native build.
The build uses installed headers and libraries only. Importing never compiles.
"""

from functools import lru_cache
import hashlib
from importlib import metadata
from pathlib import Path
import platform
import sys
import sysconfig


_PACKAGE = Path(__file__).resolve().parent
_SOURCE = _PACKAGE / "native" / "experts.cpp"
_MLX = "0.33.0"
_NANOBIND = "3.1.0"


def _target():
    if (sys.platform != "darwin" or platform.machine() != "arm64" or sys.implementation.name != "cpython"
            or sys.version_info[:2] != (3, 13) or sysconfig.get_config_var("Py_GIL_DISABLED")):
        raise RuntimeError("The native expert extension requires CPython 3.13 on Apple silicon.")
    if sys.prefix == sys.base_prefix or _PACKAGE != Path(sysconfig.get_path("platlib")).resolve() / "ramo":
        raise RuntimeError("Install the SDK wheel in the selected MLX virtual environment.")
    if metadata.version("mlx") != _MLX or metadata.version("mlx-metal") != _MLX:
        raise RuntimeError("The native expert extension requires MLX and MLX Metal 0.33.0.")
    return _PACKAGE / ("_ramo_native" + sysconfig.get_config_var("EXT_SUFFIX"))


def _digest():
    return hashlib.sha256(_SOURCE.read_bytes()).hexdigest()


def build():
    """Compile and atomically install one extension next to this module."""
    import os
    import subprocess
    import tempfile

    target = _target()
    if metadata.version("nanobind") != _NANOBIND:
        raise RuntimeError("Install nanobind==3.1.0 in this environment before building.")
    lib = _PACKAGE.parent
    nb = lib / "nanobind"
    mlx = lib / "mlx"
    # Use the same nanobind domain as mlx.core so MLX arrays cross by
    # reference. No library search path or extension name comes from a request.
    with tempfile.TemporaryDirectory(prefix=".ramo-build-", dir=_PACKAGE) as scratch:
        output = Path(scratch) / target.name
        subprocess.run([
            "/usr/bin/clang++", "-std=c++20", "-O3", "-fvisibility=hidden", "-fno-strict-aliasing",
            "-DNDEBUG", "-DNB_DOMAIN=mlx", f'-DRAMO_SOURCE_HASH="{_digest()}"',
            "-bundle", "-undefined", "dynamic_lookup",
            "-I", sysconfig.get_path("include"), "-I", mlx / "include",
            "-I", nb / "include", "-I", nb / "ext" / "robin_map" / "include",
            _SOURCE, nb / "src" / "nb_combined.cpp",
            "-L", mlx / "lib", "-lmlx", "-Wl,-rpath,@loader_path/../mlx/lib", "-o", output,
        ], check=True, env={"PATH": "/usr/bin:/bin", "TMPDIR": scratch})
        os.replace(output, target)


@lru_cache(maxsize=1)
def _load():
    target = _target()
    if not target.is_file() or target.is_symlink():
        raise RuntimeError("Build the native expert extension with python -I -B -m ramo._native build.")
    import mlx.core as mx
    from . import _ramo_native as native

    if (Path(native.__file__).resolve() != target or native.api != 2
            or native.mlx_version != _MLX or native.source_hash != _digest()):
        raise RuntimeError("Rebuild the native expert extension for this SDK and MLX version.")
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise RuntimeError("Native expert dispatch requires local Metal execution.")
    return native


def bind(bank):
    """Borrow the validated maps and pool until the bank is dropped or rebound."""
    from ._metal_moe import _compatible

    if not _compatible(bank.bank):
        raise ValueError("Expected a Qwen3 4-bit group-64 expert pool.")
    span = getattr(bank, "packed_span", None)
    if span is not None and type(span) is not tuple:
        raise ValueError("Expected one packed layer span.")
    source = bank.spans if span is None else span
    return _load().Bank(source, bank.pool.buffers, bank.pool.tensors, bank.count)


if __name__ == "__main__":
    if sys.argv[1:] != ["build"]:
        raise SystemExit("Usage: python -I -B -m ramo._native build")
    try:
        build()
    except metadata.PackageNotFoundError as error:
        raise SystemExit(f"Install the required package in the MLX environment: {error.name}") from None
    except (OSError, RuntimeError) as error:
        raise SystemExit(str(error)) from None
    print("Built the Ramo native expert extension for MLX 0.33.0.")
