"""Optimize BEC protographs for the flooding decoder in Decoder.py.

The objective is the expected BER after fair guesses on residual erasures.
Final selection evaluates every binary completion at the final channel epsilon.
"""

import argparse
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

if __package__:
    from .density_evolution import DensityEvolution
    from .trainable_density_evolution import symbol_erasure
else:
    from density_evolution import DensityEvolution
    from trainable_density_evolution import symbol_erasure


HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT = HERE / "data" / "protograph"


def read_weights(values):
    weights = np.asarray(values, dtype=np.float64)
    if weights.ndim != 2 or not weights.size:
        raise ValueError("Expected a nonempty two-dimensional initial matrix")
    if not np.isfinite(weights).all() or np.any((weights < 0) | (weights > 1)):
        raise ValueError("Every initial edge probability must be in [0, 1]")
    return weights


def train(weights, args):
    """Projected GD with channel continuation and gradient-sign LR control."""
    epsilon = args.epsilon_start
    rate = args.learning_rate
    previous = None
    best_entropy = np.inf
    stale = 0
    epoch = 0
    while epoch < args.max_epochs:
        trial = weights if previous is None else np.clip(weights - rate * previous, 0.0, 1.0)
        param = torch.tensor(trial, dtype=torch.float64, requires_grad=True)
        erasure = symbol_erasure(param, epsilon, args.iterations).mean()
        probability = erasure.item()
        if not np.isfinite(probability):
            raise FloatingPointError("DE produced a nonfinite erasure probability")
        if probability * 0.5 <= args.target_ber and epsilon < args.epsilon_max:
            # The reference scheduler retains the last accepted weights and
            # discards gradients computed at the old channel quality.
            epsilon = min(epsilon + args.epsilon_step, args.epsilon_max)
            previous = None
            rate = args.learning_rate
            continue
        if probability < np.finfo(np.float64).tiny:
            print(f"Reached the float64 training precision limit at epsilon={epsilon:g}")
            return trial, epsilon

        # log(BER) and log(mean erasure) differ by the constant -log(2).
        erasure.log().backward()
        gradient = param.grad.detach().numpy()
        if not np.isfinite(gradient).all():
            raise FloatingPointError("Nonfinite log-BER gradient")
        if previous is not None:
            flips = np.count_nonzero(np.sign(previous) != np.sign(gradient))
            if flips > 6 and rate > args.learning_rate:
                rate = args.learning_rate
                continue
            if flips > 3:
                rate = max(args.learning_rate, 0.5 * rate)
            elif flips == 0:
                rate *= 1.1

        weights, previous = trial, gradient
        fractional = weights[(weights > 0) & (weights < 1)]
        entropy = -np.sum(fractional * np.log2(fractional)
                          + (1 - fractional) * np.log1p(-fractional) / np.log(2))
        epoch += 1
        if epoch == 1 or epoch % 100 == 0:
            print(f"Epoch {epoch}: epsilon={epsilon:g}, BER={probability/2:.4e}, "
                  f"fractional={fractional.size}, entropy={entropy:.4f}", flush=True)
        if not fractional.size and np.all((1 - 2 * weights) * np.sign(gradient) == 1):
            print(f"Integer boundary reached at epoch {epoch}")
            break
        if entropy < best_entropy:
            best_entropy, stale = entropy, 0
        else:
            stale += 1
            if stale >= args.patience:
                print(f"Entropy patience reached at epoch {epoch}")
                break
    return weights, epsilon


def binary_log_ber(matrix, epsilon, iterations):
    """Count each symbol once, including isolated variables."""
    if not matrix.any():
        return np.log(epsilon) - np.log(2)
    logs, _ = DensityEvolution(epsilon, matrix, iterations).de(return_logs=True)
    column_logs = logs.max(axis=0)
    column_logs[~matrix.any(axis=0)] = np.log(epsilon)
    return float(np.logaddexp.reduce(column_logs) - np.log(2 * matrix.shape[1]))


def select(weights, epsilon, iterations, max_candidates):
    positions = (weights > 0) & (weights < 1)
    r = int(np.count_nonzero(positions))
    count = 2 ** r
    print(f"Final selection at epsilon={epsilon:g}: {r} fractional entries, "
          f"{count} binary completions", flush=True)
    if max_candidates and count > max_candidates:
        raise ValueError(f"Enumeration exceeds --max-candidates {max_candidates}. "
                         "Use --resume with the saved checkpoint and an explicit larger "
                         "limit, or --max-candidates 0 for unlimited enumeration.")
    matrix = (weights == 1).astype(np.uint8)
    best, best_score = None, np.inf
    for assignment in product((0, 1), repeat=r):
        matrix[positions] = assignment
        score = binary_log_ber(matrix, epsilon, iterations)
        if np.isnan(score):
            raise FloatingPointError("DE produced NaN during binary selection")
        if best is None or score < best_score:
            best, best_score = matrix.copy(), score
    return best, best_score


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--init", type=Path, help="Text matrix of initial edge probabilities")
    source.add_argument("--resume", type=Path, help="Run only final selection from a saved .npz")
    parser.add_argument("--rows", type=int, default=5)
    parser.add_argument("--cols", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--epsilon-start", type=float, default=0.35)
    parser.add_argument("--epsilon-max", type=float, default=0.49)
    parser.add_argument("--epsilon-step", type=float, default=0.005)
    parser.add_argument("--target-ber", type=float, default=1e-8)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--max-epochs", type=int, default=4000)
    parser.add_argument("--patience", type=int, default=1000)
    parser.add_argument("--max-candidates", type=int, default=0, help="0 allows unlimited enumeration (default)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if min(args.rows, args.cols, args.iterations, args.max_epochs, args.patience) < 1:
        parser.error("Dimensions, iterations, epochs and patience must be positive")
    if args.seed < 0 or args.max_candidates < 0:
        parser.error("Seed and candidate limit must be nonnegative")
    if not 0 < args.epsilon_start <= args.epsilon_max <= 1:
        parser.error("Expected 0 < epsilon-start <= epsilon-max <= 1")
    if not 0 < args.epsilon_step <= 1 or args.epsilon_max + args.epsilon_step == args.epsilon_max:
        parser.error("epsilon-step must advance the channel and be at most 1")
    if not 0 < args.target_ber < 0.5 or not 0 < args.learning_rate < np.inf:
        parser.error("Expected 0 < target-ber < 0.5 and finite positive learning-rate")
    return args


def main():
    args = parse_args()
    output = args.output_dir.resolve()
    for submodule in ("de-proto-trainable", "ldpc-for-flash-memory"):
        if output.is_relative_to((HERE.parents[1] / submodule).resolve()):
            raise ValueError("Choose an output directory outside the submodules")
    output.mkdir(parents=True, exist_ok=True)
    if args.resume:
        with np.load(args.resume, allow_pickle=False) as data:
            weights = read_weights(data["weights"])
            epsilon = float(data["epsilon"])
            iterations = int(data["iterations"])
        if not 0 < epsilon <= 1 or iterations < 1:
            raise ValueError("Invalid channel or iteration count in checkpoint")
    else:
        if args.init:
            weights = read_weights(np.loadtxt(args.init, ndmin=2))
        else:
            rng = np.random.default_rng(args.seed)
            weights = np.clip(rng.normal(0.5, 0.1, (args.rows, args.cols)), 0, 1)
        weights, epsilon = train(weights, args)
        iterations = args.iterations
        rows, cols = weights.shape
        # Unique checkpoint survives an interrupted or capped final search.
        with NamedTemporaryFile(dir=output, prefix=f"relaxed_{rows}x{cols}_",
                                suffix=".npz", delete=False) as stream:
            np.savez(stream, weights=weights, epsilon=epsilon, iterations=iterations)
        print(f"Final-selection checkpoint: {stream.name}", flush=True)

    matrix, score = select(weights, epsilon, iterations, args.max_candidates)
    rows, cols = matrix.shape
    final = output / f"optimaz_{rows}x{cols}.txt"
    with NamedTemporaryFile(mode="w", dir=output, delete=False) as stream:
        np.savetxt(stream, matrix, fmt="%d")
    Path(stream.name).replace(final)
    print(f"Final log10(BER)={score/np.log(10):.8g} at epsilon={epsilon:g}, "
          f"iterations={iterations}, edges={matrix.sum()}")
    print(f"Protograph: {final}")


if __name__ == "__main__":
    main()
