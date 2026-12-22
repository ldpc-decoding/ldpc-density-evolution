"""ctypes + torch.autograd wrapper around the C++17 DE backend."""

import ctypes
import os
from pathlib import Path, PureWindowsPath
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import torch


def _library_extension(platform: str = sys.platform) -> str:
    if platform == "darwin":
        return ".dylib"
    if platform == "win32":
        return ".dll"
    return ".so"


_THIS_DIR = Path(__file__).resolve().parent
_SRC_PATH = _THIS_DIR / "_de_cpp.cpp"
_LIB_EXT = _library_extension()
_LIB_PATH = _THIS_DIR / f"_de_cpp{_LIB_EXT}"

_DOUBLE_PTR = ctypes.POINTER(ctypes.c_double)
_INT64_PTR = ctypes.POINTER(ctypes.c_int64)

_LIB = None
_LOAD_ATTEMPTED = False


def _configure_library(lib):
    lib.gallager_b_forward.argtypes = [
        _DOUBLE_PTR,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        _DOUBLE_PTR,
        _INT64_PTR,
        _INT64_PTR,
        _DOUBLE_PTR,
        _DOUBLE_PTR,
    ]
    lib.gallager_b_forward.restype = None

    lib.gallager_b_backward.argtypes = [
        _DOUBLE_PTR,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_int,
        _DOUBLE_PTR,
        _DOUBLE_PTR,
        _DOUBLE_PTR,
        _DOUBLE_PTR,
    ]
    lib.gallager_b_backward.restype = None

    lib.gallager_a_forward.argtypes = [
        _DOUBLE_PTR,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_int,
        _DOUBLE_PTR,
        _DOUBLE_PTR,
        _DOUBLE_PTR,
    ]
    lib.gallager_a_forward.restype = None

    lib.gallager_a_backward.argtypes = [
        _DOUBLE_PTR,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_int,
        _DOUBLE_PTR,
        _DOUBLE_PTR,
        _DOUBLE_PTR,
        _DOUBLE_PTR,
    ]
    lib.gallager_a_backward.restype = None
    return lib


def _compiler_stem(compiler: str, platform: str) -> str:
    path_cls = PureWindowsPath if platform == "win32" else Path
    return path_cls(compiler).stem.lower()


def _find_compiler(platform: str = sys.platform, which=shutil.which, env=None):
    env = os.environ if env is None else env
    cxx = env.get("CXX")
    if cxx:
        resolved = which(cxx) or (cxx if Path(cxx).is_file() else None)
        if resolved:
            kind = "msvc" if _compiler_stem(resolved, platform) == "cl" else "gnu"
            return kind, resolved

    if platform == "win32":
        candidates = (
            ("cl", "msvc"),
            ("clang++", "gnu"),
            ("g++", "gnu"),
            ("c++", "gnu"),
        )
    else:
        candidates = (
            ("clang++", "gnu"),
            ("g++", "gnu"),
            ("c++", "gnu"),
        )

    for name, kind in candidates:
        resolved = which(name)
        if resolved:
            return kind, resolved
    return None


def _build_compile_command(
    kind: str,
    compiler: str,
    src_path: Path,
    out_path: Path,
    platform: str = sys.platform,
):
    if kind == "msvc":
        return [
            compiler,
            "/nologo",
            "/O2",
            "/std:c++17",
            "/LD",
            "/EHsc",
            str(src_path),
            f"/Fe:{out_path}",
        ]

    cmd = [compiler, "-O3", "-std=c++17", "-shared"]
    if platform != "win32":
        cmd.append("-fPIC")
    stem = _compiler_stem(compiler, platform)
    if platform == "win32" and (stem == "g++" or stem.endswith("-g++")):
        cmd.extend(["-static-libgcc", "-static-libstdc++"])
    cmd.extend([str(src_path), "-o", str(out_path)])
    return cmd


def _compile_library():
    if not _SRC_PATH.is_file():
        return False
    found = _find_compiler()
    if found is None:
        return False

    kind, compiler = found
    staged_path = _THIS_DIR / f"._de_cpp.{os.getpid()}{_LIB_EXT}"
    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            built_path = Path(tmp_dir) / f"_de_cpp{_LIB_EXT}"
            cmd = _build_compile_command(kind, compiler, _SRC_PATH, built_path)
            subprocess.run(cmd, check=True, capture_output=True, cwd=tmp_dir)
            shutil.copy2(built_path, staged_path)
        try:
            os.replace(staged_path, _LIB_PATH)
            return True
        except PermissionError:
            try:
                if staged_path.exists():
                    staged_path.unlink()
            except OSError:
                pass
            return _LIB_PATH.is_file()
    except (OSError, subprocess.CalledProcessError):
        try:
            if staged_path.exists():
                staged_path.unlink()
        except OSError:
            pass
        return False


def _get_library():
    global _LIB, _LOAD_ATTEMPTED
    if _LOAD_ATTEMPTED:
        return _LIB
    _LOAD_ATTEMPTED = True

    needs_build = (not _LIB_PATH.is_file()) or (
        _SRC_PATH.is_file() and _SRC_PATH.stat().st_mtime > _LIB_PATH.stat().st_mtime
    )
    if needs_build and not _compile_library() and not _LIB_PATH.is_file():
        return None

    try:
        _LIB = _configure_library(ctypes.CDLL(str(_LIB_PATH)))
    except OSError:
        _LIB = None
    return _LIB


def is_cpp_available() -> bool:
    """Return True if the C++17 DE shared library is compiled and loaded."""
    return _get_library() is not None


def _as_double_ptr(arr):
    if arr is None:
        return ctypes.cast(None, _DOUBLE_PTR)
    return arr.ctypes.data_as(_DOUBLE_PTR)


def _as_int64_ptr(arr):
    if arr is None:
        return ctypes.cast(None, _INT64_PTR)
    return arr.ctypes.data_as(_INT64_PTR)


def _prepare_weights_array(weights: torch.Tensor) -> np.ndarray:
    return np.ascontiguousarray(weights.detach().numpy(), dtype=np.float64)


class _GallagerBFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weights, tau, iterations):
        lib = _get_library()
        orig_dtype = weights.dtype
        w_np = _prepare_weights_array(weights)
        m, n = w_np.shape
        ber_np = np.empty(iterations + 1, dtype=np.float64)
        need_grad = ctx.needs_input_grad[0] and iterations > 0
        if need_grad:
            v_hist = np.empty((iterations, m, n), dtype=np.float64)
            q_hist = np.empty((iterations, m, n), dtype=np.float64)
        else:
            v_hist = None
            q_hist = None

        lib.gallager_b_forward(
            _as_double_ptr(w_np),
            m,
            n,
            float(tau),
            iterations,
            0,
            _as_double_ptr(ber_np),
            _as_int64_ptr(None),
            _as_int64_ptr(None),
            _as_double_ptr(v_hist),
            _as_double_ptr(q_hist),
        )

        ctx.meta = (tau, iterations, orig_dtype, w_np, v_hist, q_hist)
        out = torch.from_numpy(ber_np)
        return out if orig_dtype == torch.float64 else out.to(orig_dtype)

    @staticmethod
    def backward(ctx, grad_ber):
        if not ctx.needs_input_grad[0]:
            return None, None, None
        tau, iterations, orig_dtype, w_np, v_hist, q_hist = ctx.meta
        m, n = w_np.shape
        if iterations == 0:
            return torch.zeros((m, n), dtype=orig_dtype), None, None

        lib = _get_library()
        grad_ber_np = np.ascontiguousarray(grad_ber.detach().numpy(), dtype=np.float64)
        grad_w_np = np.empty((m, n), dtype=np.float64)
        lib.gallager_b_backward(
            _as_double_ptr(w_np),
            m,
            n,
            float(tau),
            iterations,
            _as_double_ptr(v_hist),
            _as_double_ptr(q_hist),
            _as_double_ptr(grad_ber_np),
            _as_double_ptr(grad_w_np),
        )
        grad_w = torch.from_numpy(grad_w_np)
        return (grad_w if orig_dtype == torch.float64 else grad_w.to(orig_dtype)), None, None


class _GallagerAFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weights, tau, iterations):
        lib = _get_library()
        orig_dtype = weights.dtype
        w_np = _prepare_weights_array(weights)
        m, n = w_np.shape
        ber_np = np.empty(iterations + 1, dtype=np.float64)
        need_grad = ctx.needs_input_grad[0] and iterations > 0
        if need_grad:
            v_hist = np.empty((iterations, m, n), dtype=np.float64)
            q_hist = np.empty((iterations, m, n), dtype=np.float64)
        else:
            v_hist = None
            q_hist = None

        lib.gallager_a_forward(
            _as_double_ptr(w_np),
            m,
            n,
            float(tau),
            iterations,
            _as_double_ptr(ber_np),
            _as_double_ptr(v_hist),
            _as_double_ptr(q_hist),
        )

        ctx.meta = (tau, iterations, orig_dtype, w_np, v_hist, q_hist)
        out = torch.from_numpy(ber_np)
        return out if orig_dtype == torch.float64 else out.to(orig_dtype)

    @staticmethod
    def backward(ctx, grad_ber):
        if not ctx.needs_input_grad[0]:
            return None, None, None
        tau, iterations, orig_dtype, w_np, v_hist, q_hist = ctx.meta
        m, n = w_np.shape
        if iterations == 0:
            return torch.zeros((m, n), dtype=orig_dtype), None, None

        lib = _get_library()
        grad_ber_np = np.ascontiguousarray(grad_ber.detach().numpy(), dtype=np.float64)
        grad_w_np = np.empty((m, n), dtype=np.float64)
        lib.gallager_a_backward(
            _as_double_ptr(w_np),
            m,
            n,
            float(tau),
            iterations,
            _as_double_ptr(v_hist),
            _as_double_ptr(q_hist),
            _as_double_ptr(grad_ber_np),
            _as_double_ptr(grad_w_np),
        )
        grad_w = torch.from_numpy(grad_w_np)
        return (grad_w if orig_dtype == torch.float64 else grad_w.to(orig_dtype)), None, None


def gallager_b_de(weights: torch.Tensor, tau: float, iterations: int) -> torch.Tensor:
    return _GallagerBFunction.apply(weights, float(tau), int(iterations))


def gallager_b_optimal_thresholds(weights: torch.Tensor, tau: float, iterations: int):
    lib = _get_library()
    orig_dtype = weights.dtype
    w_np = _prepare_weights_array(weights)
    m, n = w_np.shape
    ber_np = np.empty(iterations + 1, dtype=np.float64)
    dec_thr = np.empty((iterations, n), dtype=np.int64)
    msg_thr = np.empty((iterations, m, n), dtype=np.int64)

    lib.gallager_b_forward(
        _as_double_ptr(w_np),
        m,
        n,
        float(tau),
        int(iterations),
        1,
        _as_double_ptr(ber_np),
        _as_int64_ptr(dec_thr),
        _as_int64_ptr(msg_thr),
        _as_double_ptr(None),
        _as_double_ptr(None),
    )

    ber = torch.from_numpy(ber_np)
    if orig_dtype != torch.float64:
        ber = ber.to(orig_dtype)
    return ber, torch.from_numpy(dec_thr), torch.from_numpy(msg_thr)


def gallager_a_de(weights: torch.Tensor, tau: float, iterations: int) -> torch.Tensor:
    return _GallagerAFunction.apply(weights, float(tau), int(iterations))
