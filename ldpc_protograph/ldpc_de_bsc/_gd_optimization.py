"""Shared optimization loop and entry-point helpers for BSC protographs."""

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .density_evolution import GallagerA, GallagerB


DECODERS = {"a": GallagerA, "b": GallagerB}


@dataclass
class OptimizationResult:
    relaxed: torch.Tensor
    binary: torch.Tensor
    initial_ber: float
    relaxed_ber: float
    binary_ber: float
    steps_run: int
    binary_source: torch.Tensor
    binary_source_ber: float
    best_binary_step: int
    relaxed_ber_history: list[float]
    binary_ber_history: list[float]
    lr_decay: float
    last_learning_rate: float | None


def _round_weights(weights):
    return (weights >= 0.5).to(weights.dtype)


def _optimize_protograph(
    protograph, *, initialize, edge_weights, tau, decoder="a", iterations=50, steps=100, learning_rate=0.01,
    patience=None, lr_decay=1.0, lr_target_epoch=None, target_lr=1e-5,
):
    if not 0 < tau <= 0.5:
        raise ValueError("tau must be in (0, 0.5]")
    if iterations < 1 or steps < 1:
        raise ValueError("iterations and steps must be positive")
    if patience is not None and (type(patience) is not int or patience < 1):
        raise ValueError("patience must be a positive integer")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning rate must be positive and finite")
    if lr_target_epoch is not None:
        if type(lr_target_epoch) is not int or lr_target_epoch < 2:
            raise ValueError("lr_target_epoch must be an integer greater than 1")
        if not 0 < target_lr <= learning_rate:
            raise ValueError("target_lr must be positive and at most the initial learning rate")
        lr_decay = math.exp(
            (math.log(target_lr) - math.log(learning_rate)) / (lr_target_epoch - 1)
        )
    if not 0 < lr_decay <= 1:
        raise ValueError("lr_decay must be in (0, 1]")

    decoder_type = DECODERS[decoder]
    initial = decoder_type(protograph, tau, iterations).weights.detach().to(torch.float64)
    best_relaxed = initial.clone()
    best_binary = _round_weights(best_relaxed)
    with torch.no_grad():
        initial_ber = decoder_type(initial, tau, iterations).de()[-1].item()
        best_binary_ber = decoder_type(best_binary, tau, iterations).de()[-1].item()
    best_relaxed_ber = initial_ber
    binary_source, binary_source_ber = best_relaxed, initial_ber
    last_binary = best_binary
    binary_score = best_binary_ber
    best_binary_step = 0
    last_binary_improvement = 0
    relaxed_ber_history = [initial_ber]
    binary_ber_history = [best_binary_ber]

    parameter = initialize(initial).requires_grad_()
    optimizer = torch.optim.SGD([parameter], lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=lr_decay)
    ber = decoder_type(edge_weights(parameter), tau, iterations).de()[-1]
    last_learning_rate = None

    for step in range(1, steps + 1):
        if initial_ber == 0 or ber.item() <= 0:
            break
        optimizer.zero_grad()
        ber.log().backward()
        if not torch.isfinite(parameter.grad).all():
            raise FloatingPointError("Gradient descent received a nonfinite log(BER) gradient")
        last_learning_rate = optimizer.param_groups[0]["lr"]
        optimizer.step()
        if lr_target_epoch is None or step < lr_target_epoch:
            scheduler.step()
            if step + 1 == lr_target_epoch:
                optimizer.param_groups[0]["lr"] = target_lr
        weights = edge_weights(parameter)
        ber = decoder_type(weights, tau, iterations).de()[-1]
        score = ber.item()
        if not math.isfinite(score):
            raise FloatingPointError("DE produced a nonfinite BER")
        with torch.no_grad():
            if score < best_relaxed_ber:
                best_relaxed, best_relaxed_ber = weights.detach().clone(), score
            binary = _round_weights(weights)
            if not torch.equal(binary, last_binary):
                binary_score = decoder_type(binary, tau, iterations).de()[-1].item()
                last_binary = binary
            if binary_score < best_binary_ber:
                last_binary_improvement = step
            if binary_score <= best_binary_ber:
                best_binary, best_binary_ber = binary, binary_score
                binary_source, binary_source_ber = weights.detach().clone(), score
                best_binary_step = step

        relaxed_ber_history.append(score)
        binary_ber_history.append(binary_score)
        stalled = patience is not None and step - last_binary_improvement >= patience
        if stalled:
            break

    return OptimizationResult(
        best_relaxed, best_binary, initial_ber, best_relaxed_ber, best_binary_ber,
        len(relaxed_ber_history) - 1,
        binary_source, binary_source_ber, best_binary_step,
        relaxed_ber_history, binary_ber_history, lr_decay, last_learning_rate,
    )


def _numpy_result(result):
    # Send matrices as NumPy arrays to avoid PyTorch shared memory across processes.
    return SimpleNamespace(**{
        name: value.cpu().numpy() if isinstance(value, torch.Tensor) else value
        for name, value in vars(result).items()
    })


def _run_cli(optimize_protograph, default_output, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("protograph", type=Path, help="text file containing weights in [0, 1]")
    parser.add_argument("--tau", type=float, required=True, help="fixed BSC crossover probability")
    parser.add_argument("--decoder", choices=DECODERS, default="a")
    parser.add_argument("--iterations", type=int, default=50, help="DE iterations per evaluation")
    parser.add_argument("--steps", type=int, default=100, help="number of gradient descent updates")
    parser.add_argument("--patience", type=int, help="stop after this many updates without better binary BER")
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--lr-decay", type=float, default=1.0, help="LR multiplier after each update")
    parser.add_argument("--lr-target-epoch", type=int, help="epoch to reach the target LR")
    parser.add_argument("--target-lr", type=float, default=1e-5)
    parser.add_argument("--output-dir", type=Path, default=default_output)
    args = parser.parse_args()

    try:
        initial = np.loadtxt(args.protograph, dtype=np.float64, ndmin=2)
        relaxed_path = args.output_dir / "relaxed.txt"
        binary_path = args.output_dir / "binary.txt"
        if args.protograph.resolve() in (relaxed_path.resolve(), binary_path.resolve()):
            parser.error("output must differ from the input protograph")
        result = optimize_protograph(
            initial, tau=args.tau, decoder=args.decoder, iterations=args.iterations,
            steps=args.steps, learning_rate=args.learning_rate, patience=args.patience,
            lr_decay=args.lr_decay, lr_target_epoch=args.lr_target_epoch, target_lr=args.target_lr,
        )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        np.savetxt(relaxed_path, result.binary_source.cpu().numpy())
        np.savetxt(binary_path, result.binary.cpu().numpy(), fmt="%d")
    except (OSError, ValueError, FloatingPointError) as exc:
        parser.error(str(exc))

    print(f"tau={args.tau:g}, DE iterations={args.iterations}, Gallager {args.decoder.upper()}")
    print(f"GD updates: {result.steps_run}/{args.steps}")
    if result.last_learning_rate is not None:
        print(f"LR decay: {result.lr_decay:.8g}, last LR used: {result.last_learning_rate:.8g}")
    print(f"Initial BER: {result.initial_ber:.8e}")
    print(f"Best binary BER: {result.binary_ber:.8e} (GD step {result.best_binary_step}, {binary_path})")
    print(f"BER of the weights used for that binary matrix: {result.binary_source_ber:.8e} ({relaxed_path})")
