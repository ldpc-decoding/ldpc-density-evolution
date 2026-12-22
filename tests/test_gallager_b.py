import csv
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from ldpc_protograph.ldpc_de_bsc.density_evolution import GallagerB
from ldpc_protograph.ldpc_de_bsc.gallager_b.ber_curve import main as ber_curve_cli
from ldpc_protograph.ldpc_de_bsc.gallager_b.find_thresholds import (
    find_optimal_thresholds,
    find_tau_for_target_ber,
    main as find_thresholds_cli,
)


class GallagerBOptimizationTest(unittest.TestCase):
    def test_ber_curve_cli_exports_gallager_b_values(self):
        protograph = np.array([[1, 0, 1], [0, 1, 1]])
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            proto_path = tmp_dir / "proto.txt"
            out_path = tmp_dir / "curve.tsv"
            np.savetxt(proto_path, protograph, fmt="%d")

            argv = [
                "ber_curve.py",
                str(proto_path),
                "--output",
                str(out_path),
                "--tau-range",
                "0.02",
                "0.05",
                "--points",
                "4",
                "--iterations",
                "3",
            ]
            with patch.object(sys, "argv", argv):
                ber_curve_cli()

            with out_path.open("r", encoding="utf-8", newline="") as stream:
                rows = list(csv.reader(stream, delimiter="\t"))

            self.assertEqual(rows[0], ["tau", "ber", "n_iterations"])
            self.assertEqual(len(rows), 5)
            for row, expected_tau in zip(rows[1:], np.linspace(0.02, 0.05, 4)):
                tau, ber = float(row[0]), float(row[1])
                self.assertAlmostEqual(tau, float(expected_tau))
                self.assertAlmostEqual(ber, GallagerB(protograph, expected_tau, 3).de()[-1].item())

    def test_optimal_thresholds_match_de_and_find_target_tau(self):
        protograph = np.ones((5, 10), dtype=int)
        tau_star = find_tau_for_target_ber(protograph, target_ber=1e-6, iterations=20, tol=1e-5)
        self.assertGreater(tau_star, 0.035)
        self.assertLess(tau_star, 0.05)

        result = find_optimal_thresholds(protograph, iterations=20, target_ber=1e-6, tol=1e-5)
        self.assertLessEqual(result.final_ber, 1e-6)
        self.assertGreater(
            GallagerB(protograph, result.tau + 3e-5, 20).de()[-1].item(),
            1e-6,
        )
        self.assertEqual(result.decision_thresholds.shape, (20, 10))
        self.assertEqual(result.message_thresholds.shape, (20, 5, 10))
        np.testing.assert_allclose(
            result.ber_history,
            GallagerB(protograph, result.tau, 20).de().numpy(),
        )

    def test_find_thresholds_cli_prints_tau_and_json_payload(self):
        with TemporaryDirectory() as tmp:
            proto_path = Path(tmp) / "j5_10.txt"
            np.savetxt(proto_path, np.ones((5, 10), dtype=int), fmt="%d")
            argv = [
                "find_thresholds.py",
                str(proto_path),
                "--iterations",
                "20",
                "--target-ber",
                "1e-6",
            ]
            buf = io.StringIO()
            with patch.object(sys, "argv", argv), redirect_stdout(buf):
                find_thresholds_cli()

            lines = buf.getvalue().strip().splitlines()
            self.assertTrue(lines[0].startswith("tau = "))
            self.assertTrue(lines[1].startswith("final_ber (20 iters) = "))
            payload = json.loads(lines[-1])
            self.assertEqual(np.asarray(payload["decision_thresholds"]).shape, (20, 10))
            self.assertEqual(np.asarray(payload["message_thresholds"]).shape, (20, 5, 10))
