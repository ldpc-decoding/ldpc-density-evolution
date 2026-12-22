from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import unittest

import numpy as np
import torch

from ldpc_protograph.ldpc_de_bsc._de_backend import (
    _build_compile_command,
    _find_compiler,
    _library_extension,
    is_cpp_available,
)
from ldpc_protograph.ldpc_de_bsc.density_evolution import GallagerA, GallagerB


def _worker_de(args):
    decoder_name, matrix, tau, iterations = args
    cls = GallagerA if decoder_name == "a" else GallagerB
    w = torch.tensor(matrix, dtype=torch.float64, requires_grad=True)
    ber = cls(w, tau, iterations).de()[-1]
    ber.log().backward()
    return ber.item(), w.grad.numpy()


class DensityEvolutionBackendConfigTest(unittest.TestCase):
    def test_library_extension(self):
        self.assertEqual(_library_extension("darwin"), ".dylib")
        self.assertEqual(_library_extension("win32"), ".dll")
        self.assertEqual(_library_extension("linux"), ".so")

    def test_find_compiler_selection(self):
        def make_which(mapping):
            return lambda name: mapping.get(name)

        self.assertEqual(
            _find_compiler(
                platform="win32",
                which=make_which({"cl": r"C:\MSVC\cl.exe", "g++": r"C:\MinGW\g++.exe"}),
                env={},
            ),
            ("msvc", r"C:\MSVC\cl.exe"),
        )
        self.assertEqual(
            _find_compiler(
                platform="win32",
                which=make_which({"clang++": r"C:\LLVM\clang++.exe", "g++": r"C:\MinGW\g++.exe"}),
                env={},
            ),
            ("gnu", r"C:\LLVM\clang++.exe"),
        )
        self.assertEqual(
            _find_compiler(
                platform="win32",
                which=make_which({"g++": r"C:\MinGW\g++.exe"}),
                env={},
            ),
            ("gnu", r"C:\MinGW\g++.exe"),
        )
        self.assertEqual(
            _find_compiler(
                platform="win32",
                which=make_which({"custom-cl": r"C:\MSVC\cl.exe", "g++": r"C:\MinGW\g++.exe"}),
                env={"CXX": "custom-cl"},
            ),
            ("msvc", r"C:\MSVC\cl.exe"),
        )
        self.assertEqual(
            _find_compiler(
                platform="linux",
                which=make_which({"clang++": "/usr/bin/clang++", "g++": "/usr/bin/g++"}),
                env={},
            ),
            ("gnu", "/usr/bin/clang++"),
        )
        self.assertEqual(
            _find_compiler(
                platform="darwin",
                which=make_which({"g++": "/opt/homebrew/bin/g++", "c++": "/usr/bin/c++"}),
                env={},
            ),
            ("gnu", "/opt/homebrew/bin/g++"),
        )
        self.assertIsNone(
            _find_compiler(
                platform="linux",
                which=make_which({}),
                env={},
            )
        )

    def test_build_compile_command_flags(self):
        src = Path("_de_cpp.cpp")

        msvc_cmd = _build_compile_command("msvc", "cl", src, Path("_de_cpp.dll"), platform="win32")
        self.assertEqual(
            msvc_cmd,
            ["cl", "/nologo", "/O2", "/std:c++17", "/LD", "/EHsc", str(src), f"/Fe:{Path('_de_cpp.dll')}"],
        )

        mingw_cmd = _build_compile_command("gnu", "g++.exe", src, Path("_de_cpp.dll"), platform="win32")
        self.assertIn("-std=c++17", mingw_cmd)
        self.assertIn("-shared", mingw_cmd)
        self.assertIn("-static-libgcc", mingw_cmd)
        self.assertIn("-static-libstdc++", mingw_cmd)
        self.assertNotIn("-fPIC", mingw_cmd)
        self.assertNotIn("-ffast-math", mingw_cmd)

        win_clang_cmd = _build_compile_command("gnu", "clang++.exe", src, Path("_de_cpp.dll"), platform="win32")
        self.assertNotIn("-fPIC", win_clang_cmd)
        self.assertNotIn("-static-libgcc", win_clang_cmd)
        self.assertNotIn("-ffast-math", win_clang_cmd)

        for plat, compiler, out_name in (
            ("linux", "g++", "_de_cpp.so"),
            ("darwin", "clang++", "_de_cpp.dylib"),
        ):
            cmd = _build_compile_command("gnu", compiler, src, Path(out_name), platform=plat)
            self.assertIn("-std=c++17", cmd)
            self.assertIn("-shared", cmd)
            self.assertIn("-fPIC", cmd)
            self.assertNotIn("-ffast-math", cmd)


class DensityEvolutionCppTest(unittest.TestCase):
    def test_cpp_backend_is_available(self):
        if _find_compiler() is None:
            self.skipTest("No C++17 compiler on PATH; pure-PyTorch fallback is expected")
        self.assertTrue(is_cpp_available())

    @unittest.skipUnless(is_cpp_available(), "C++17 DE backend not available")
    def test_forward_matches_python_reference(self):
        rng = np.random.default_rng(123)
        cases = [
            ("1x1_one", np.array([[1.0]]), 0.1, 3),
            ("1x1_zero", np.array([[0.0]]), 0.125, 3),
            ("1x1_frac", np.array([[0.4]]), 0.1, 3),
            ("zero_iters", rng.random((4, 8)), 0.04, 0),
            ("one_iter", rng.random((4, 8)), 0.04, 1),
            ("boundary_mix", np.array([[0.0, 1.0, 0.5, 0.0], [1.0, 0.0, 0.7, 1.0], [0.2, 1.0, 0.0, 0.3]]), 0.06, 8),
            ("reg_5x10", np.ones((5, 10)), 0.042, 25),
            ("frac_10x20", rng.random((10, 20)), 0.04, 25),
            ("tiny_tau", np.array([[1.0, 1.0], [1.0, 1.0]]), 1e-20, 1),
            ("tiny_tau_frac", np.array([[0.8, 0.6], [0.7, 0.9]]), 1e-20, 2),
        ]
        for decoder in (GallagerA, GallagerB):
            for name, mat, tau, iters in cases:
                with self.subTest(decoder=decoder.__name__, case=name):
                    model = decoder(mat, tau, iters)
                    ber_cpp = model.de()
                    ber_py, _, _ = model._run_de_python(collect_thresholds=False)
                    torch.testing.assert_close(ber_cpp, ber_py, rtol=1e-13, atol=1e-15)

    @unittest.skipUnless(is_cpp_available(), "C++17 DE backend not available")
    def test_gallager_b_optimal_thresholds_match_python_reference(self):
        rng = np.random.default_rng(7)
        matrices = [
            np.ones((5, 10)),
            rng.random((6, 12)),
            np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]),
            np.array([[1.0]]),
        ]
        for mat in matrices:
            for iters in (0, 1, 10):
                for tau in (0.02, 0.042, 0.1):
                    with self.subTest(shape=mat.shape, iters=iters, tau=tau):
                        model = GallagerB(mat, tau, iters)
                        ber_cpp, dec_cpp, msg_cpp = model.optimal_thresholds()
                        ber_py, dec_py, msg_py = model._run_de_python(collect_thresholds=True)
                        torch.testing.assert_close(ber_cpp, ber_py, rtol=1e-13, atol=1e-15)
                        torch.testing.assert_close(dec_cpp, dec_py)
                        torch.testing.assert_close(msg_cpp, msg_py)

    @unittest.skipUnless(is_cpp_available(), "C++17 DE backend not available")
    def test_backward_matches_python_reference(self):
        rng = np.random.default_rng(99)
        matrices = [
            ("1x1", np.array([[0.4]])),
            ("zero_weight_a", np.array([[0.0, 0.7]])),
            ("tied_half", np.full((3, 5), 0.5)),
            ("boundary_mix", np.array([[0.0, 1.0, 0.5, 0.2], [1.0, 0.0, 0.7, 1.0], [0.2, 1.0, 0.0, 0.3]])),
            ("frac_6x10", rng.random((6, 10))),
            ("frac_10x20", rng.random((10, 20))),
        ]
        for decoder in (GallagerA, GallagerB):
            for name, mat in matrices:
                for iters in (0, 1, 6):
                    for mode in ("last", "log_last", "weighted"):
                        with self.subTest(decoder=decoder.__name__, case=name, iters=iters, mode=mode):
                            w_cpp = torch.tensor(mat, dtype=torch.float64, requires_grad=True)
                            w_py = torch.tensor(mat, dtype=torch.float64, requires_grad=True)
                            ber_cpp = decoder(w_cpp, 0.04, iters).de()
                            ber_py, _, _ = decoder(w_py, 0.04, iters)._run_de_python(collect_thresholds=False)

                            if mode == "last":
                                loss_cpp, loss_py = ber_cpp[-1], ber_py[-1]
                            elif mode == "log_last":
                                loss_cpp, loss_py = ber_cpp[-1].log(), ber_py[-1].log()
                            else:
                                coeffs = torch.linspace(0.5, 1.5, iters + 1, dtype=torch.float64)
                                loss_cpp = (ber_cpp * coeffs).sum()
                                loss_py = (ber_py * coeffs).sum()

                            loss_cpp.backward()
                            if iters == 0:
                                torch.testing.assert_close(w_cpp.grad, torch.zeros_like(w_cpp))
                            else:
                                loss_py.backward()
                                torch.testing.assert_close(w_cpp.grad, w_py.grad, rtol=1e-12, atol=1e-14)

    @unittest.skipUnless(is_cpp_available(), "C++17 DE backend not available")
    def test_float32_preserves_dtype(self):
        mat = torch.tensor([[0.2, 0.7, 0.4], [0.8, 0.5, 0.3]], dtype=torch.float32, requires_grad=True)
        for decoder in (GallagerA, GallagerB):
            with self.subTest(decoder=decoder.__name__):
                w = mat.detach().clone().requires_grad_(True)
                ber = decoder(w, 0.08, 3).de()
                self.assertEqual(ber.dtype, torch.float32)
                ber[-1].log().backward()
                self.assertEqual(w.grad.dtype, torch.float32)
                self.assertTrue(torch.isfinite(w.grad).all())

    @unittest.skipUnless(is_cpp_available(), "C++17 DE backend not available")
    def test_gradcheck_uses_cpp_backend(self):
        self.assertTrue(is_cpp_available())
        weights = torch.tensor(
            [[0.2, 0.7, 0.4], [0.8, 0.5, 0.3], [0.6, 0.1, 0.9]],
            dtype=torch.float64,
            requires_grad=True,
        )
        for decoder in (GallagerA, GallagerB):
            with self.subTest(decoder=decoder.__name__):
                self.assertTrue(torch.autograd.gradcheck(
                    lambda graph: decoder(graph, tau=0.13, iterations=3).de()[-1],
                    (weights,),
                ))

    @unittest.skipUnless(is_cpp_available(), "C++17 DE backend not available")
    def test_spawn_multiprocessing_with_cpp_backend(self):
        mat = np.random.default_rng(5).random((6, 12))
        tasks = [("a", mat, 0.04, 8), ("b", mat, 0.04, 8)]
        expected = [_worker_de(t) for t in tasks]
        with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as pool:
            got = list(pool.map(_worker_de, tasks))
        for (exp_ber, exp_grad), (got_ber, got_grad) in zip(expected, got):
            self.assertAlmostEqual(got_ber, exp_ber, places=15)
            np.testing.assert_allclose(got_grad, exp_grad, rtol=1e-13, atol=1e-15)
