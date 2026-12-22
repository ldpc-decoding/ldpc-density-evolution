import io
import sys
from contextlib import redirect_stdout
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from ldpc_protograph.ldpc_de_bsc.density_evolution import GallagerA
from ldpc_protograph.ldpc_de_bsc.gallager_a.optimize_protograph import (
    _optimize_for_worker,
    main as cli_main,
    optimize_protograph,
)


class GdOptimizationTest(unittest.TestCase):
    def test_projected_gd_step_clips_weights_to_unit_interval(self):
        result = optimize_protograph(
            [[0.2]], tau=0.1, iterations=1, steps=1, learning_rate=2.0,
        )

        torch.testing.assert_close(result.binary, torch.tensor([[1.0]], dtype=torch.float64))
        self.assertEqual(result.binary_ber, 0.0)
        self.assertEqual(result.best_binary_step, 1)
        self.assertEqual(result.steps_run, 1)

    def test_lr_target_epoch_reaches_and_keeps_target_lr(self):
        result = optimize_protograph(
            [[0.4, 0.6], [0.6, 0.4]],
            tau=0.1,
            iterations=2,
            steps=5,
            learning_rate=0.05,
            lr_target_epoch=3,
            target_lr=0.005,
        )

        self.assertEqual(result.steps_run, 5)
        self.assertAlmostEqual(result.last_learning_rate, 0.005, places=12)

    def test_patience_stops_when_relaxed_ber_stalls(self):
        result = optimize_protograph(
            [[0.51, 0.51], [0.51, 0.51]],
            tau=0.1,
            iterations=2,
            steps=20,
            learning_rate=1e-20,
            patience=2,
        )

        self.assertEqual(result.steps_run, 2)

    def test_worker_wrapper_returns_numpy_arrays(self):
        result = _optimize_for_worker(
            [[0.2, 0.7], [0.8, 0.3]], tau=0.1, iterations=2, steps=2, learning_rate=0.05,
        )

        self.assertIsInstance(result.binary, np.ndarray)
        self.assertIsInstance(result.relaxed, np.ndarray)
        self.assertAlmostEqual(
            result.binary_ber, GallagerA(result.binary, 0.1, 2).de()[-1].item()
        )

    def test_invalid_arguments_raise_value_error(self):
        with self.assertRaises(ValueError):
            optimize_protograph([[0.5]], tau=0.0, iterations=1, steps=1)
        with self.assertRaises(ValueError):
            optimize_protograph([[0.5]], tau=0.1, iterations=1, steps=1, lr_target_epoch=1)
        with self.assertRaises(ValueError):
            optimize_protograph(
                [[0.5]], tau=0.1, iterations=1, steps=1,
                lr_target_epoch=2, target_lr=0.1, learning_rate=0.01,
            )

    def test_cli_writes_relaxed_and_binary_outputs(self):
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            proto_path = tmp_dir / "init.txt"
            out_dir = tmp_dir / "out"
            np.savetxt(proto_path, [[0.2, 0.7], [0.8, 0.3]])

            argv = [
                "optimize_protograph.py", str(proto_path),
                "--tau", "0.1", "--iterations", "2", "--steps", "2",
                "--learning-rate", "0.05", "--output-dir", str(out_dir),
            ]
            with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
                cli_main()

            relaxed = np.loadtxt(out_dir / "relaxed.txt", ndmin=2)
            binary = np.loadtxt(out_dir / "binary.txt", dtype=int, ndmin=2)
            self.assertEqual(relaxed.shape, (2, 2))
            self.assertTrue(np.isin(binary, (0, 1)).all())
