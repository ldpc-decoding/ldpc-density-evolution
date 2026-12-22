"""Shared CLI helper for exporting density-evolution BER curves."""

import argparse
import csv
import math
from pathlib import Path

import numpy as np
import torch


def _run_ber_curve_cli(decoder_cls, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("protograph", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tau-range", required=True, type=float, nargs=2, metavar=("START", "STOP"))
    parser.add_argument("--points", type=int, default=461)
    parser.add_argument("--iterations", type=int, default=50)
    args = parser.parse_args()

    start, stop = args.tau_range
    if (
        not math.isfinite(start)
        or not math.isfinite(stop)
        or not 0 <= start < stop <= 0.5
        or args.points < 2
        or args.iterations < 1
    ):
        parser.error("Expected finite 0 <= START < STOP <= 0.5, at least two points and positive iterations")
    if args.output.resolve() == args.protograph.resolve():
        parser.error("The output must differ from the input protograph")
    matrix = np.loadtxt(args.protograph, ndmin=2)
    if not matrix.size or not np.isin(matrix, (0, 1)).all():
        parser.error("The protograph must be a nonempty matrix of zeros and ones")
    protograph = torch.from_numpy(matrix)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream, torch.inference_mode():
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(("tau", "ber", "n_iterations"))
        for tau in np.linspace(start, stop, args.points):
            ber = decoder_cls(protograph, tau, args.iterations).de()[-1].item()
            writer.writerow((float(tau), ber, args.iterations))
