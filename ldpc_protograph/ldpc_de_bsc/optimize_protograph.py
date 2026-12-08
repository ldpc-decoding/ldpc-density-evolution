"""Optimize BSC protograph edge weights with gradient descent and clipping."""

from pathlib import Path

import torch

from ._gd_optimization import (
    DECODERS as DECODERS,
    OptimizationResult as OptimizationResult,
    _numpy_result,
    _optimize_protograph,
    _round_weights as _round_weights,
    _run_cli,
)


DEFAULT_OUTPUT = Path(__file__).resolve().parent / "data" / "optimization"


def _clip_weights(weights):
    with torch.no_grad():
        weights.clamp_(0, 1)
    return weights


def optimize_protograph(protograph, **options):
    """Minimize log of final BER by projected gradient descent on edge weights."""
    return _optimize_protograph(
        protograph, initialize=torch.Tensor.clone, edge_weights=_clip_weights, **options
    )


def _optimize_for_worker(protograph, **options):
    return _numpy_result(optimize_protograph(protograph, **options))


def main():
    _run_cli(optimize_protograph, DEFAULT_OUTPUT, __doc__)


if __name__ == "__main__":
    main()
