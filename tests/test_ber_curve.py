import csv
import io
from contextlib import redirect_stderr
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from ldpc_protograph.ldpc_de_bsc.gallager_a.ber_curve import main as cli_main
from ldpc_protograph.ldpc_de_bsc.density_evolution import GallagerA


class BerCurveCliTest(unittest.TestCase):
    def test_cli_exports_expected_tsv_values(self):
        protograph = np.array([[1, 0, 1], [0, 1, 1]])
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            proto_path = tmp_dir / "proto.txt"
            out_path = tmp_dir / "curve.tsv"
            np.savetxt(proto_path, protograph, fmt="%d")

            argv = [
                "ber_curve.py", str(proto_path),
                "--output", str(out_path),
                "--tau-range", "0.02", "0.05",
                "--points", "4",
                "--iterations", "3",
            ]
            with patch.object(sys, "argv", argv):
                cli_main()

            with out_path.open("r", encoding="utf-8", newline="") as stream:
                rows = list(csv.reader(stream, delimiter="\t"))

            self.assertEqual(rows[0], ["tau", "ber", "n_iterations"])
            self.assertEqual(len(rows), 5)
            for row, expected_tau in zip(rows[1:], np.linspace(0.02, 0.05, 4)):
                tau, ber, iters = float(row[0]), float(row[1]), int(row[2])
                self.assertAlmostEqual(tau, float(expected_tau))
                self.assertEqual(iters, 3)
                self.assertAlmostEqual(ber, GallagerA(protograph, expected_tau, 3).de()[-1].item())

    def test_cli_rejects_nonbinary_protograph(self):
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            proto_path = tmp_dir / "proto.txt"
            out_path = tmp_dir / "curve.tsv"
            np.savetxt(proto_path, [[0.5, 1.0]])

            argv = [
                "ber_curve.py", str(proto_path),
                "--output", str(out_path),
                "--tau-range", "0.02", "0.05",
            ]
            with patch.object(sys, "argv", argv), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
                cli_main()
            self.assertNotEqual(ctx.exception.code, 0)

    def test_cli_rejects_same_input_and_output_path(self):
        with TemporaryDirectory() as tmp:
            proto_path = Path(tmp) / "proto.txt"
            np.savetxt(proto_path, [[1, 0], [0, 1]], fmt="%d")

            argv = [
                "ber_curve.py", str(proto_path),
                "--output", str(proto_path),
                "--tau-range", "0.02", "0.05",
            ]
            with patch.object(sys, "argv", argv), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
                cli_main()
            self.assertNotEqual(ctx.exception.code, 0)
