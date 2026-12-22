"""Find optimal Gallager B thresholds for a fixed binary protograph."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np
import torch

from ..density_evolution import GallagerB


@dataclass
class ThresholdResult:
    tau: float
    final_ber: float
    ber_history: np.ndarray
    decision_thresholds: np.ndarray
    message_thresholds: np.ndarray


def find_tau_for_target_ber(
    protograph, *, target_ber=1e-6, iterations=20, tol=1e-6, max_steps=60
):
    """Return the largest tau in [0, 0.5] whose final Gallager B DE BER <= target_ber."""
    if not math.isfinite(target_ber) or not 0 < target_ber < 0.5:
        raise ValueError("target_ber must be finite and in (0, 0.5)")
    if iterations < 1 or max_steps < 1:
        raise ValueError("iterations and max_steps must be positive")
    if not math.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be positive and finite")

    with torch.inference_mode():
        model = GallagerB(protograph, 0.5, iterations)
        weights = model.weights
        if model.de()[-1].item() <= target_ber:
            return 0.5

        low, high = 0.0, 0.5
        for _ in range(max_steps):
            if high - low <= tol:
                break
            mid = 0.5 * (low + high)
            ber = GallagerB(weights, mid, iterations).de()[-1].item()
            if ber <= target_ber:
                low = mid
            else:
                high = mid
    return low


def find_optimal_thresholds(
    protograph, *, iterations=20, tau=None, target_ber=1e-6, tol=1e-6
):
    """Return DE BER curve and optimal 1-based thresholds (T, N) and (T, M, N)."""
    if tau is None:
        tau = find_tau_for_target_ber(
            protograph, target_ber=target_ber, iterations=iterations, tol=tol
        )
    ber, dec_thr, msg_thr = GallagerB(protograph, tau, iterations).optimal_thresholds()
    return ThresholdResult(
        tau=float(tau),
        final_ber=float(ber[-1].item()),
        ber_history=ber.cpu().numpy(),
        decision_thresholds=dec_thr.cpu().numpy(),
        message_thresholds=msg_thr.cpu().numpy(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protograph", type=Path, help="text file with 0/1 protograph matrix")
    parser.add_argument("--iterations", type=int, default=20, help="number of DE iterations")
    parser.add_argument(
        "--target-ber",
        type=float,
        default=1e-6,
        help="target final DE BER used to locate the largest tau (ignored if --tau is set)",
    )
    parser.add_argument("--tau", type=float, help="explicit BSC crossover probability in [0, 0.5]")
    parser.add_argument("--tol", type=float, default=1e-6, help="binary search tolerance for tau")
    args = parser.parse_args()

    try:
        matrix = np.loadtxt(args.protograph, ndmin=2)
        if not matrix.size or not np.isin(matrix, (0, 1)).all():
            raise ValueError("The protograph must be a nonempty matrix of zeros and ones")
        result = find_optimal_thresholds(
            matrix,
            iterations=args.iterations,
            tau=args.tau,
            target_ber=args.target_ber,
            tol=args.tol,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    print(f"tau = {result.tau:.8f}")
    print(f"final_ber ({args.iterations} iters) = {result.final_ber:.8e}")
    payload = {
        "decision_thresholds": result.decision_thresholds.tolist(),
        "message_thresholds": result.message_thresholds.tolist(),
    }
    print(json.dumps(payload))


if __name__ == "__main__":
    main()
